"""Re-score saved answers-*.jsonl with the current refusal detector, without calling the LLM.

  uv run python -m eval.answers.rescore eval/out/answers-qdrant-ollama.jsonl [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from eval.common import is_refusal
from eval.answers.run import summarize

if TYPE_CHECKING:
    from eval.types import AnswerResult

KEYS = ["answered_in_scope", "refused_out_of_scope", "key_fact_recall", "correctness", "faithfulness"]


def rescore(rows: list[AnswerResult]) -> list[AnswerResult]:
    """Copies of rows with refusal/refusal_ok recomputed."""
    out: list[AnswerResult] = []
    for r in rows:
        ref = is_refusal(r["answer"], r.get("query") or r["question"])
        out.append({**r, "refusal": ref, "refusal_ok": ref if not r["in_scope"] else not ref})
    return out


def main(paths: list[str]) -> None:
    for p in map(Path, paths):
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        old, new = summarize(rows)["overall"], summarize(rescore(rows))
        out = p.with_name(p.name.replace(".jsonl", ".rescored.summary.json"))
        out.write_text(json.dumps({"source": str(p), "summary": new}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"== {p} ({len(rows)} câu) -> {out.name}")
        for k in KEYS:
            if k in old:
                print(f"  {k:22s} {old[k]} -> {new['overall'][k]}")
        flips = [r["id"] for r, n in zip(rows, rescore(rows)) if r["refusal_ok"] != n["refusal_ok"]]
        if flips:
            print("  đổi kết luận từ chối:", ", ".join(flips))


if __name__ == "__main__":
    main(sys.argv[1:] or ["eval/out/answers-qdrant-ollama.jsonl"])
