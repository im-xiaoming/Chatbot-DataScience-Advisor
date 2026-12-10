"""Kiểm chứng câu trả lời của chatbot (không dùng LLM, trừ tuỳ chọn NLI).

  citations.py  mệnh đề có [n] được nguồn [n] đỡ không (citation_precision, unsupported, wrong_source...)
  facts.py      số liệu ngoài ngữ cảnh, mã môn bịa / ghép sai tên; verify_answer gộp cả hai bước
  plan.py       đọc kế hoạch đào tạo JSON (data/structured/) của khoá 2023 và 2026
  roadmap.py    kiểm tra lộ trình học (đúng mã, đúng học kỳ, tiên quyết, tín chỉ, nhóm tự chọn)
Dùng chung cho agent (sự kiện "done") và eval (run_answers, reverify, run_roadmap).
"""
from .citations import check_citations, summarize_claims
from .facts import check_courses, detect_cohort, numbers_not_in_context, verify_answer
from .text import split_context
from .types import VerificationReport

__all__ = ["check_citations", "summarize_claims", "verify_answer", "numbers_not_in_context", "check_courses",
           "detect_cohort", "split_context", "VerificationReport"]
