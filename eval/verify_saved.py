"""Kiểm chứng số liệu cho các câu trả lời đã lưu (answers-*.jsonl), không gọi LLM, không đụng Qdrant.

Mỗi dòng: tách trường "context" (tin nhắn gửi LLM) thành các nguồn [1], [2], ... bằng split_context, rồi chạy
rag.generation.verify_facts(answer, nguồn, câu hỏi gốc + câu hỏi đã viết lại). File gốc chỉ đọc, không sửa.

Chạy:
  uv run python -m eval.verify_saved                      # 3 mô hình mặc định (xem DEFAULTS)
  uv run python -m eval.verify_saved tên=đường/dẫn.jsonl  # file khác
Ghi:
  eval/out/verify/<tên>.json     summary (eval/fact_metrics.summarize_facts) + từng câu (dữ kiện bị gắn cờ)
  eval/out/verify/tong_hop.md    bảng so sánh các mô hình
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.fact_metrics import fact_row_metrics, summarize_facts
from rag.generation import verify_facts
from rag.generation.verify import flagged
from rag.verification.text import split_context

OUT = Path("eval/out/verify")
DEFAULTS: list[tuple[str, str]] = [
    ("qwen2_5_3b", "eval/out/model_qwen2_5_3b/answers-qdrant-ollama.jsonl"),
    ("qwen3_5_2b", "eval/out/model_qwen3_5_2b/answers-qdrant-ollama.jsonl"),
    # bản chép answers-*.jsonl từ lượt eval/out/final148 (24/11); file .jsonl không nằm trong git
    ("qwen3_5_4b", "eval/out/model_qwen3_5_4b/answers-qdrant-ollama.jsonl"),
]


def verify_row(row: dict[str, Any]) -> dict[str, Any]:
    """Kiểm chứng số liệu một dòng đã lưu; trả các trường gọn để ghi ra JSON."""
    sources = split_context(row.get("context") or "")
    question = f"{row.get('question', '')}\n{row.get('query') or ''}"
    fv = verify_facts(row.get("answer") or "", sources, question)
    return {"id": row["id"], "function": row.get("function"), "in_scope": row.get("in_scope"),
            "n_sources": len(sources), **fact_row_metrics(fv),
            "flagged": flagged(fv)}


def run_file(name: str, path: str) -> dict[str, Any]:
    """Chấm cả một file, ghi eval/out/verify/<name>.json và trả summary."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    res = [verify_row(r) for r in rows]
    summary = {"n": len(res), **summarize_facts(res)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"source": path, "summary": summary, "rows": res},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": summary, "rows": res}


def pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.1f}%".replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="tên=đường/dẫn.jsonl; bỏ trống = DEFAULTS")
    a = ap.parse_args()
    targets = [tuple(f.split("=", 1)) for f in a.files] if a.files else DEFAULTS
    md = ["# Kiểm chứng số liệu trên câu trả lời đã lưu (eval/verify_saved.py)", "",
          "Dữ kiện = số, ngày, giờ, số tiền, phần trăm, mã môn trong câu trả lời (rag/generation/verify.py). "
          "`supported`: có trong nguồn [n] của vế chứa nó (câu không ghi [n] thì so với mọi nguồn); "
          "`supported_nearby`: có ở nguồn được trích trong cùng đoạn (không tính là lỗi); "
          "`role_mismatch`: có trong nguồn nhưng vai trò khác, ví dụ ngày ban hành bị gọi là hạn nộp (cảnh báo nhẹ, "
          "vẫn tính là có nguồn); "
          "`derived`: phép tính đơn giản từ số có nguồn (không tính là lỗi); "
          "`wrong_citation`: không có ở nguồn được trích nhưng có ở nguồn khác; `unsupported`: không nguồn nào có.",
          "", "| Mô hình | Số câu | Số dữ kiện | % có nguồn (supported + nearby + role_mismatch + derived) | "
          "# supported_nearby | # role_mismatch | # derived | # unsupported | # wrong_citation | "
          "% câu có ≥1 unsupported |", "|---|---|---|---|---|---|---|---|---|---|"]
    notes: list[str] = []
    roles: list[str] = []
    for name, path in targets:
        if not Path(path).exists():
            notes.append(f"- {name}: không thấy file `{path}`, bỏ qua.")
            continue
        out = run_file(name, path)
        s = out["summary"]
        md.append(f"| {name} | {s['n']} | {s.get('facts_total', 0)} | {pct(s.get('fact_support_rate'))} | "
                  f"{s.get('facts_supported_nearby', 0)} | {s.get('facts_role_mismatch', 0)} | "
                  f"{s.get('facts_derived', 0)} | "
                  f"{s.get('facts_unsupported', 0)} | {s.get('facts_wrong_citation', 0)} | "
                  f"{pct(s.get('answers_with_unsupported_fact'))} |")
        print(name, json.dumps(s, ensure_ascii=False), flush=True)
        o05 = next((r for r in out["rows"] if r["id"] == "o05"), None)
        if o05 is not None:
            flags = ", ".join(f"`{f['text']}` ({f['status']})" for f in o05["flagged"]) or "không có"
            notes.append(f"- {name} · câu o05: {flags}")
        roles += [f"- {name} · {r['id']} · `{m['text']}`: câu trả lời \"{m['answer']}\" ({', '.join(m['answer_roles'])})"
                  f" ↔ nguồn \"{m['source'][0] if m['source'] else ''}\" ({', '.join(m['source_roles'])})"
                  for r in out["rows"] for m in r["role_mismatch_facts"]]
    md += ["", "## Câu o05 (ví dụ bịa \"350 chỗ, 4,0 điểm, 16/04–20/04\" của qwen3.5:2b)", "", *notes, "",
           "## Số đúng nhưng sai vai trò (role_mismatch)", "", *(roles or ["- không có"]), "",
           "Chi tiết từng câu: `eval/out/verify/<mô hình>.json` (trường `flagged`)."]
    (OUT / "tong_hop.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Đã ghi {OUT / 'tong_hop.md'}")


if __name__ == "__main__":
    main()
