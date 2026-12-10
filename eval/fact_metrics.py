"""Chỉ số kiểm chứng số liệu (rag/generation/verify.py) cho eval: theo từng câu và gộp cả bộ.

Dùng chung cho eval/run_answers.py (khi chạy thật) và eval/verify_saved.py (chấm lại file đã lưu, không gọi LLM).

Mỗi câu (fact_row_metrics):
  unsupported_facts     dữ kiện (số, ngày, số tiền, %, mã môn) không có trong nguồn nào của ngữ cảnh
  wrong_citation_facts  dữ kiện không có trong nguồn [n] được trích nhưng có ở nguồn khác của ngữ cảnh
  derived_facts         dữ kiện là phép tính đơn giản từ số có nguồn, kèm công thức ("24 = 8 + 16")
  role_mismatch_facts   dữ kiện có trong nguồn nhưng vai trò khác (cảnh báo nhẹ), kèm ngữ cảnh hai bên
  fact_support_rate     (supported + supported_nearby + role_mismatch + derived) / tổng dữ kiện (số có nguồn hoặc
                        tính được); None nếu câu không có dữ kiện nào
Cả bộ (summarize_facts):
  facts_total, facts_supported, facts_supported_nearby, facts_role_mismatch, facts_derived, facts_wrong_citation,
  facts_unsupported
  fact_support_rate                 Σ (supported + supported_nearby + role_mismatch + derived) / Σ dữ kiện (micro)
  answers_with_unsupported_fact     tỉ lệ câu có ≥ 1 dữ kiện unsupported (trên mọi câu có kết quả kiểm chứng)
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rag.generation.types import FactVerification


def fact_row_metrics(fv: FactVerification) -> dict[str, Any]:
    """Các trường thêm vào một dòng answers-*.jsonl từ kết quả verify_facts."""
    c = fv["counts"]
    ok = c["supported"] + c.get("supported_nearby", 0) + c.get("role_mismatch", 0) + c.get("derived", 0)
    total = sum(c.values())
    return {
        "unsupported_facts": [f["text"] for f in fv["facts"] if f["status"] == "unsupported"],
        "wrong_citation_facts": [f["text"] for f in fv["facts"] if f["status"] == "wrong_citation"],
        "derived_facts": [f.get("formula", f["text"]) for f in fv["facts"] if f["status"] == "derived"],
        "role_mismatch_facts": [{"text": f["text"], **f["role"]} for f in fv["facts"]
                                if f["status"] == "role_mismatch" and "role" in f],
        "fact_support_rate": round(ok / total, 3) if total else None,
        "fact_counts": dict(c),
    }


def summarize_facts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Gộp chỉ số số liệu của các dòng có khoá "fact_counts"; {} nếu không dòng nào có (file cũ giữ nguyên)."""
    rs = [r for r in rows if r.get("fact_counts") is not None]
    if not rs:
        return {}

    def tot(k: str) -> int:
        return sum(r["fact_counts"].get(k, 0) for r in rs)

    sup, near, der, role = tot("supported"), tot("supported_nearby"), tot("derived"), tot("role_mismatch")
    wrong, unsup = tot("wrong_citation"), tot("unsupported")
    total = sum(sum(r["fact_counts"].values()) for r in rs)
    return {
        "facts_total": total, "facts_supported": sup, "facts_supported_nearby": near, "facts_role_mismatch": role,
        "facts_derived": der, "facts_wrong_citation": wrong, "facts_unsupported": unsup,
        "fact_support_rate": round((sup + near + role + der) / total, 3) if total else None,
        "answers_with_unsupported_fact": round(sum(r["fact_counts"]["unsupported"] > 0 for r in rs) / len(rs), 3),
    }
