"""Chấm lại offline các file answers-*.jsonl đã lưu bằng bộ kiểm chứng rag/verification (không gọi LLM).

Mỗi dòng answers-*.jsonl đã có "context" (tin nhắn cuối gửi LLM, chứa NGỮ CẢNH đánh số [n]) nên tách lại được
từng nguồn bằng split_context rồi chạy verify_answer y như lúc chat.

Chạy:
  uv run python -m eval.reverify                                    # mọi eval/out/**/answers-*.jsonl
  uv run python -m eval.reverify eval/out/model_qwen3_5_2b/answers-qdrant-ollama.jsonl
  uv run python -m eval.reverify --nli <file>                       # LLM (Ollama) chấm lại mệnh đề "partial"

Ghi:
  <file>.verified.summary.json  cạnh file gốc: summary đầy đủ (chỉ số cũ + chỉ số kiểm chứng) theo summarize()
  eval/out/kiem_chung/details/<thư mục>__<file>.verified.jsonl   chi tiết từng câu (id, câu hỏi, câu trả lời,
                                kết quả kiểm chứng) để xem lỗi; bị .gitignore chặn như các jsonl khác.
Không sửa file gốc.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from eval.run_answers import summarize
from rag.verification import detect_cohort, split_context, verify_answer
from rag.verification.citations import nli_recheck, summarize_claims
from rag.verification.facts import is_ok

DETAILS_DIR = Path("eval/out/kiem_chung/details")
KEYS = ["citation_precision", "citation_partial_rate", "cited_claims", "unsupported_claims", "uncited_factual_claims",
        "wrong_source", "numbers_not_in_context", "answers_with_outside_numbers", "invented_codes_v2",
        "invented_codes", "name_mismatch_v2", "name_mismatch", "other_cohort_codes", "verified_ok_rate"]


def verify_row(row: dict[str, Any]) -> dict[str, Any]:
    """Bản sao dòng kèm khoá "verification" tính từ answer + context đã lưu."""
    sources = split_context(row.get("context", ""))
    cohort = row.get("cohort") or detect_cohort(row.get("query") or row["question"])
    return {**row, "verification": verify_answer(row["answer"], sources, cohort, row["question"])}


async def apply_nli(llm: Any, rows: list[dict[str, Any]]) -> int:
    """Chạy nli_recheck cho từng dòng rồi tính lại citations / ok; trả về tổng số mệnh đề đổi trạng thái."""
    changed = 0
    for r in rows:
        v = r["verification"]
        changed += await nli_recheck(llm, v["claims"], split_context(r.get("context", "")))
        v["citations"] = summarize_claims(v["claims"])
        v["ok"] = is_ok(v)
    return changed


def reverify_file(path: Path, *, llm: Any = None, details_dir: Path | None = DETAILS_DIR) -> dict[str, Any]:
    """Chấm lại một file; ghi .verified.summary.json cạnh file gốc (và chi tiết nếu details_dir); trả về summary."""
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    out_rows = [verify_row(r) for r in rows]
    changed = asyncio.run(apply_nli(llm, out_rows)) if llm is not None else None
    summary = summarize(out_rows)
    out = path.with_name(path.name.replace(".jsonl", ".verified.summary.json"))
    out.write_text(json.dumps({"source": str(path).replace(os.sep, "/"), "nli": llm is not None,
                               "nli_changed": changed, "summary": summary}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    if details_dir is not None:
        details_dir.mkdir(parents=True, exist_ok=True)
        det = details_dir / f"{path.parent.name}__{path.name.replace('.jsonl', '.verified.jsonl')}"
        with det.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps({k: r.get(k) for k in ("id", "function", "in_scope", "question", "answer",
                                                          "verification")}, ensure_ascii=False) + "\n")
    return summary


def default_files() -> list[Path]:
    """Các answers-*.jsonl của eval/out/model_*/ (3 mô hình). Không quét final148, v148, topk, so_sanh_mo_hinh:
    đó là kết quả gốc của nhóm, không ghi thêm file vào đó."""
    return sorted(Path("eval/out").glob("model_*/answers-*.jsonl"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--nli", action="store_true", help="nhờ LLM chấm lại các mệnh đề partial (chậm)")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen3.5:4b"), help="model Ollama cho --nli")
    a = ap.parse_args()
    llm = None
    if a.nli:
        from agent.models import load_llm_model
        llm = load_llm_model(a.model, temperature=0, reasoning=False, num_ctx=8192)
    files = [Path(f) for f in a.files] or default_files()
    if not files:
        print("Không thấy file answers-*.jsonl nào dưới eval/out")
    for p in files:
        o = reverify_file(p, llm=llm)["overall"]
        print(f"== {p} ({o['n']} câu)")
        for k in KEYS:
            if k in o:
                print(f"  {k:28s} {o[k]}")


if __name__ == "__main__":
    main()
