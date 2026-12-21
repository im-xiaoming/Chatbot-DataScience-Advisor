"""Kiểu dữ liệu của bộ kiểm chứng (chỉ để chú thích kiểu, không có logic).

VerificationReport là kết quả verify_answer, gửi về giao diện trong khoá "verification" của sự kiện SSE "done"
và ghi vào từng dòng eval (khoá "verification").
"""
from __future__ import annotations

from typing import TypedDict

from rag.generation.types import NameMismatch, SemesterMismatch


class ClaimCheck(TypedDict):
    """Kết quả chấm một mệnh đề (câu / gạch đầu dòng / dòng bảng)."""

    text: str
    line: int                       # dòng (từ 0) trong câu trả lời
    citations: list[int]            # các [n] gắn với mệnh đề
    factual: bool                   # có con số / ngày / mã môn
    status: str                     # supported | supported_nearby | partial | unsupported | skipped | uncited | meta
    coverage: float | None          # độ phủ từ khoá trong nguồn được trích
    missing_facts: list[str]        # số liệu không có trong nguồn được trích (kể cả nguồn cùng đoạn)
    nearby_facts: list[str]         # số liệu không có trong phạm vi [n] của vế nhưng có ở nguồn trích cùng đoạn
    reason: str                     # giải thích tiếng Việt
    evidence: dict[str, str]        # "n" -> câu của nguồn [n] khớp nhất (giao diện tô sáng)
    better_source: int | None       # nguồn khác đỡ được mệnh đề (trích nhầm số)


class CitationSummary(TypedDict):
    """Chỉ số trích dẫn của một câu trả lời."""

    n_claims: int
    n_cited_claims: int             # mệnh đề có trích dẫn được chấm (không tính skipped, meta)
    supported: int
    supported_nearby: int           # đỡ nhờ nguồn trích cùng đoạn (vẫn tính vào citation_precision)
    partial: int
    unsupported_claims: int
    citation_precision: float | None
    uncited_factual_claims: int
    wrong_source: int
    meta_claims: int                # câu từ chối / hướng dẫn liên hệ: không chấm, không tính là lỗi


class ExtraNameMismatch(TypedDict):
    """Mã môn đi kèm một tên không khớp (bộ chấm cũ chỉ bắt khi tên kia là tên một môn khác trong niên giám)."""

    code: str
    said_name: str
    actual_name: str


class CourseFindings(TypedDict):
    """Kiểm tra môn học trong câu trả lời theo kế hoạch đúng khoá."""

    codes: list[str]                        # mã môn tìm thấy (kể cả mã không bắt đầu bằng 2 trong cột "Mã")
    unknown: list[str]                      # mã không có trong kế hoạch khoá nào
    other_cohort: list[str]                 # mã chỉ có ở khoá khác
    semester_mismatch: list[SemesterMismatch]
    name_mismatch: list[NameMismatch]       # bộ chấm cũ (course_check)
    name_mismatch_extra: list[ExtraNameMismatch]  # ca bộ chấm cũ bỏ sót


class VerificationReport(TypedDict):
    """Kết quả verify_answer: kiểm chứng trích dẫn + nội dung của một câu trả lời."""

    cohort: str
    claims: list[ClaimCheck]
    citations: CitationSummary
    numbers_not_in_context: list[str]
    courses: CourseFindings
    ok: bool                        # không có mệnh đề unsupported, số ngoài ngữ cảnh, mã môn sai
