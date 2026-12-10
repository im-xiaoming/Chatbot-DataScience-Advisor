"""Gộp kết quả verify_answer (rag/verification) của nhiều câu thành chỉ số; dùng trong summarize() của
eval/run_answers.py, eval/reverify.py và eval/run_roadmap.py.

Chỉ số (định nghĩa chi tiết: eval/README.md, mục "Kiểm chứng"):
  citation_precision        tổng mệnh đề có trích dẫn được nguồn đỡ (kể cả supported_nearby) / tổng mệnh đề có
                            trích dẫn được chấm
                            (gộp mọi câu, "micro"; câu không có mệnh đề trích dẫn không ảnh hưởng)
  supported_nearby_claims   tổng mệnh đề chỉ đỡ được nhờ nguồn trích cùng đoạn (không phải lỗi, ghi lại để xem)
  meta_claims               tổng câu từ chối / hướng dẫn liên hệ (không chấm, không vào citation_precision)
  citation_partial_rate     tỉ lệ mệnh đề có trích dẫn chỉ được đỡ một phần
  unsupported_claims        tổng mệnh đề có trích dẫn mà nguồn không đỡ
  uncited_factual_claims    tổng mệnh đề có số liệu / mã môn mà không ghi nguồn
  wrong_source              tổng mệnh đề trích nhầm nguồn (thông tin nằm ở nguồn khác)
  numbers_not_in_context    tổng con số không có trong ngữ cảnh; answers_with_outside_numbers = số câu có ít nhất 1
  invented_codes_v2         mã môn không có trong kế hoạch khoá nào (gồm cả mã bộ cũ bỏ sót)
  name_mismatch_v2          mã ghép sai tên (bộ cũ + ca bộ cũ bỏ sót)
  other_cohort_codes        mã chỉ có ở khoá khác
  verified_ok_rate          tỉ lệ câu không có lỗi nào ở trên (trừ uncited_factual_claims, wrong_source)
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any


def summarize_verification(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Chỉ số kiểm chứng cho các dòng có khoá "verification"; {} nếu không dòng nào có (file cũ)."""
    vs = [r["verification"] for r in rows if r.get("verification")]
    if not vs:
        return {}
    cited = sum(v["citations"]["n_cited_claims"] for v in vs)
    c = [v["courses"] for v in vs]
    return {
        "verified_n": len(vs),
        "citation_precision": (round(sum(v["citations"]["supported"] + v["citations"].get("supported_nearby", 0)
                                         for v in vs) / cited, 3) if cited else None),
        "supported_nearby_claims": sum(v["citations"].get("supported_nearby", 0) for v in vs),
        "meta_claims": sum(v["citations"].get("meta_claims", 0) for v in vs),
        "citation_partial_rate": round(sum(v["citations"]["partial"] for v in vs) / cited, 3) if cited else None,
        "cited_claims": cited,
        "unsupported_claims": sum(v["citations"]["unsupported_claims"] for v in vs),
        "uncited_factual_claims": sum(v["citations"]["uncited_factual_claims"] for v in vs),
        "wrong_source": sum(v["citations"]["wrong_source"] for v in vs),
        "numbers_not_in_context": sum(len(v["numbers_not_in_context"]) for v in vs),
        "answers_with_outside_numbers": sum(bool(v["numbers_not_in_context"]) for v in vs),
        "invented_codes_v2": sum(len(x["unknown"]) for x in c),
        "name_mismatch_v2": sum(len(x["name_mismatch"]) + len(x["name_mismatch_extra"]) for x in c),
        "other_cohort_codes": sum(len(x["other_cohort"]) for x in c),
        "verified_ok_rate": round(mean(v["ok"] for v in vs), 3),
    }
