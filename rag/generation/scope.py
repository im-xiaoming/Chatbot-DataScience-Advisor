"""Coarse topic gate for routing unrelated chat away from document retrieval."""
from __future__ import annotations

import unicodedata


# Topic families supported by this advisor: IUH study/admin information,
# data-science careers and market reports, and personalized study plans.
# This is intentionally category-level routing, not a list of user questions.
_DOMAIN_SIGNALS = (
    "iuh", "khoa hoc du lieu", "data science", "data analyst", "data scientist",
    "data engineer", "machine learning", "ml engineer", "business intelligence",
    "hoc", "truong", "nganh", "mon", "tin chi", "tien quyet",
    "sinh vien", "hoc phi", "hoc bong", "tot nghiep", "quy che", "dao tao",
    "tuyen sinh", "xet tuyen", "lich thi", "hoc vu", "canh bao", "thoi hoc",
    "dang ky", "chuan dau ra", "chung chi", "bao luu", "ky luat", "ngoai ngu",
    "thuc tap", "nghi hoc", "tiet hoc", "vang thi", "bo thi", "nhap hoc",
    "nghi he", "phuc khao", "diem chu", "diem trung binh", "ren luyen",
    "ky tuc xa", "mau don", "gia han", "phong dao tao", "lms", "ielts", "toeic",
    "dieu kien", "loai a", "loai b", "loai c",
    "hoc ky", "hoc phan", "lo trinh", "ho so sinh vien", "muc tieu nghe nghiep",
    "goi y mon", "nghe nghiep", "viec lam", "ky nang", "tuyen dung", "luong",
    "thi truong", "itviec", "topdev", "wef", "future of jobs", "bao cao",
    "khao sat", "nha tuyen dung", "warehousing", "specialist",
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold()).replace("đ", "d")
    return "".join(char for char in text if unicodedata.category(char) != "Mn")


def is_advisor_scope(question: str) -> bool:
    """Return whether a query mentions a supported advisor topic family.

    Call after follow-up condensation so pronouns such as "môn đó" inherit the
    topic from conversation history. Queries without a domain signal never
    reach Qdrant; the dense relevance threshold remains a second guard for
    topical queries whose evidence is weak.
    """
    normalized = _normalize(question)
    return any(signal in normalized for signal in _DOMAIN_SIGNALS)
