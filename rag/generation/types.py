"""Kiểu dữ liệu dùng chung giữa tìm kiếm, Generation và API (chỉ để chú thích kiểu, không có logic).

Point là một chunk đã tìm được: payload Qdrant (do pipline.py của nhóm nạp) cộng điểm tìm kiếm
(api/rag_service.py trả về đúng các khoá này). Source là bản rút gọn của Point gửi về giao diện
qua sự kiện SSE "sources" và lưu kèm câu trả lời trong lịch sử hội thoại.
"""
from __future__ import annotations

from typing import NotRequired, TypedDict


class Point(TypedDict):
    """Một chunk tìm được, đưa vào NGỮ CẢNH của prompt."""

    title: str
    url: str
    category: str               # curriculum, regulation, career, market... (lọc được bằng tham số category)
    page_content: str
    section_path: NotRequired[list[str]]     # đường dẫn tiêu đề trong tài liệu gốc, ví dụ ["Quy chế", "Điều 23"]
    score: NotRequired[float | None]         # điểm tìm kiếm (RRF/cosine/BM25), hoặc điểm rerank nếu RERANK=1
    retrieval_score: NotRequired[float | None]  # điểm tìm kiếm gốc, chỉ có khi đã rerank
    published_date: NotRequired[str | None]
    valid_until: NotRequired[str | None]     # có thì ghi "hiệu lực đến ..." vào ngữ cảnh
    doc_id: NotRequired[str]
    chunk_id: NotRequired[str]


class Source(TypedDict):
    """Nguồn gửi về giao diện: đủ để hiện thẻ nguồn [n], không gửi toàn văn chunk."""

    title: str
    url: str
    category: str
    section_path: list[str]
    score: float | None
    snippet: str                # 280 ký tự đầu của page_content


class SemesterMismatch(TypedDict):
    """Câu trả lời ghi một môn ở học kỳ khác với niên giám."""

    code: str
    name: str
    said: int       # học kỳ câu trả lời ghi
    actual: int     # học kỳ trong niên giám


class NameMismatch(TypedDict):
    """Mã môn ghép với tên của một môn khác (lỗi hay gặp của LLM nhỏ khi chép bảng)."""

    code: str
    said_name: str
    actual_name: str
    said_name_code: str     # mã thật của môn mang tên mà câu trả lời đã ghi


class VerifiedFact(TypedDict):
    """Một dữ kiện số (con số, ngày, giờ, số tiền, %, mã môn) của câu trả lời và kết quả kiểm chứng (verify.py)."""

    text: str               # như câu trả lời đã viết, ví dụ "17,8 triệu", "16/04", "350"
    kind: str               # number | percent | money | date | time | code | phone
    sentence: str           # câu chứa dữ kiện (tối đa 300 ký tự)
    cited: list[int]        # các [n] trong phạm vi của vế chứa dữ kiện; rỗng = câu không ghi nguồn (so với mọi đoạn)
    status: str             # supported | supported_nearby | role_mismatch | derived | wrong_citation | unsupported
    found_in: list[int]     # các đoạn [n] thực sự chứa dữ kiện
    formula: NotRequired[str]  # chỉ ở dữ kiện derived: "24 = 8 + 16"
    role: NotRequired[RoleContext]  # chỉ ở dữ kiện role_mismatch: ngữ cảnh hai bên


class RoleContext(TypedDict):
    """Ngữ cảnh quanh một số ở câu trả lời và ở nguồn khi vai trò khác nhau (role_mismatch, verify.py)."""

    answer: str             # ~8 từ quanh số trong câu trả lời
    answer_roles: list[str]  # nhóm vai trò thấy trong đó, ví dụ ["ho_so", "bat_dau"]
    source: list[str]       # ngữ cảnh quanh số ở từng chỗ xuất hiện trong nguồn, dạng "[4] ... ngày 16/4/2026"
    source_roles: list[str]  # hợp các nhóm vai trò ở nguồn, ví dụ ["ban_hanh"]


class FactCounts(TypedDict):
    """Số dữ kiện theo kết quả kiểm chứng."""

    supported: int
    supported_nearby: int   # có ở nguồn trích cùng đoạn, không ở phạm vi [n] của vế (không phải lỗi)
    role_mismatch: int      # có trong nguồn nhưng vai trò khác (ngày ban hành bị gọi là hạn nộp...): cảnh báo nhẹ
    derived: int            # kết quả phép tính đơn giản từ số có nguồn (không phải lỗi)
    wrong_citation: int
    unsupported: int


class FactVerification(TypedDict):
    """Kết quả verify_facts: gửi trong khoá "verification" của sự kiện "done" (cùng kết quả rag/verification)."""

    facts: list[VerifiedFact]
    counts: FactCounts


class CourseCheckDict(TypedDict):
    """Kết quả CourseCheck.as_dict(), gửi trong sự kiện "done" (khoá course_check)."""

    codes: list[str]
    unknown: list[str]
    semester_mismatch: list[SemesterMismatch]
    name_mismatch: list[NameMismatch]
