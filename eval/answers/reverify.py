"""Re-run LLM verification on saved answers-*.jsonl (sources are split back out of "context").

  uv run python -m eval.answers.reverify [files...] [--model qwen3.5:4b]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from eval.answers.run import summarize
from rag.verification import split_context, verify_answer

DETAILS_DIR = Path("eval/out/kiem_chung/details")
KEYS = ["citation_precision", "citation_partial_rate", "cited_claims", "unsupported_claims", "uncited_claims",
        "answers_with_wrong_facts", "invented_codes", "name_mismatch", "verified_ok_rate", "verify_failed"]


async def reverify_file(path: Path, llm: Any, *, details_dir: Path | None = DETAILS_DIR) -> dict[str, Any]:
    """Write <file>.verified.summary.json (and per-row details) and return the summary."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    out_rows = [{**r, "verification": await verify_answer(llm, r["answer"], split_context(r.get("context", "")))}
                for r in rows]
    summary = summarize(out_rows)
    out = path.with_name(path.name.replace(".jsonl", ".verified.summary.json"))
    out.write_text(json.dumps({"source": str(path).replace(os.sep, "/"), "summary": summary},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    if details_dir is not None:
        details_dir.mkdir(parents=True, exist_ok=True)
        det = details_dir / f"{path.parent.name}__{path.name.replace('.jsonl', '.verified.jsonl')}"
        with det.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps({k: r.get(k) for k in ("id", "function", "in_scope", "question", "answer",
                                                          "verification")}, ensure_ascii=False) + "\n")
    return summary


def default_files() -> list[Path]:
    return sorted(Path("eval/out").glob("model_*/answers-*.jsonl"))


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen3.5:4b"), help="model Ollama dùng để kiểm chứng")
    a = ap.parse_args()
    from agent.models import load_llm_model
    llm = load_llm_model(a.model, temperature=0, reasoning=False, num_ctx=8192)
    files = [Path(f) for f in a.files] or default_files()
    if not files:
        print("Không thấy file answers-*.jsonl nào dưới eval/out")
    for p in files:
        o = (await reverify_file(p, llm))["overall"]
        print(f"== {p} ({o['n']} câu)")
        for k in KEYS:
            if k in o:
                print(f"  {k:28s} {o[k]}")


if __name__ == "__main__":
    asyncio.run(main())
