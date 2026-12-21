"""Kiểm chứng nội dung câu trả lời và hàm verify_answer gộp kiểm chứng trích dẫn + nội dung.

numbers_not_in_context  con số (tiền, %, điểm, tín chỉ, năm, ngày...) trong câu trả lời không có trong toàn bộ
                        ngữ cảnh (và không có trong câu hỏi). Không tính mã môn (kiểm tra riêng bên dưới) và số
                        nguyên nhỏ <= 10 không kèm đơn vị.
check_courses           gọi lại CourseCatalog.check của rag/generation/course_check.py với danh mục dựng từ JSON
                        của đúng khoá, rồi bắt thêm hai ca bộ chấm cũ bỏ sót:
                          * mã môn bịa không bắt đầu bằng 2 (bộ cũ chỉ nhận 2xxxxxx), nằm trong cột "Mã" của bảng
                            hoặc sau chữ "mã"; mã dạng chữ-số ("KHDL-13") trong cột "Mã" cũng tính là bịa
                          * mã đúng nhưng đi với tên không khớp mà tên đó không phải tên môn nào trong niên giám
                            (bộ cũ chỉ bắt khi tên sai là tên một môn khác).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from rag.generation.generator import format_point
from rag.generation.types import Point

from .citations import check_citations, summarize_claims
from .plan import COHORTS, Plan, load_plan, other_cohort
from .text import (
    extract_facts,
    fact_found,
    fact_keys,
    is_meta_claim,
    split_sentences,
    strip_md,
)
from .types import CourseFindings, ExtraNameMismatch, VerificationReport

CODE7 = r"(?<![\d.,])(\d{7})(?![\d.,]\d)"
# "mã môn 2101631"; cần chữ "môn"/"học phần" để không bắt "mã 7480201" (mã ngành tuyển sinh)
MA_CODE_RE = re.compile(r"\bmã\s+(?:môn học|môn|học phần|mh|hp)\s*(?:là|:)?\s*\**\s*" + CODE7, re.I)
CODE_LIKE_RE = re.compile(r"^[A-ZĐ]{2,6}[-_ ]?\d{1,4}$")       # "KHDL-13", "IT 01" trong cột mã
# tên trong ngoặc kép rồi tới mã: ngay sau đó ("Máy học" (2101631)) hoặc qua một đoạn ngắn kết thúc bằng chữ "mã"
# ("Rèn luyện kỹ năng mềm" trong học kỳ 2 với mã môn 2101405); đoạn giữa không chứa dấu ngoặc kép, [n], dấu phẩy
QUOTED_RE = re.compile(r"[\"“«]([^\"”»\n.]{3,80})[\"”»]\**\s*(?:[^\"“”«»\n|.,;\[\]]{0,40}?\bmã"
                       r"(?:\s+(?:môn học|môn|học phần))?\s*:?\s*|[\s(]*)\**" + CODE7, re.I)
PAREN_RE = re.compile(r"([^\n|()\[\]:;,.]{3,120}?)\s*\(\s*(?:mã(?:\s*môn)?\s*:?\s*)?" + CODE7 + r"\s*\)", re.I)
DASH_RE = re.compile(CODE7 + r"\s*\**\s*[–—:-]\s*\**([^\n|()\[\],;.*]{3,80})")
NOT_NAME_TAIL = re.compile(r"(?:\bmã(?:\s+(?:môn|học phần))?|\bmôn|\bhọc phần|\bmôn học)\W*$", re.I)
NAME_COL_SKIP = ("tiên quyết", "học trước", "song hành", "loại", "tín chỉ", "ghi chú", "nhóm", "học kỳ")
TYPE_WORDS = re.compile(r"^(?:bắt buộc|tự chọn|không|-|—)$", re.I)
NAME_FILLER = frozenset("và cho trong các môn học_phần".split())
NAME_MATCH_MIN = 0.5    # tỉ lệ âm tiết khớp (trên tên ngắn hơn) để coi là cùng tên


def detect_cohort(text: str, default: str = "2023") -> str:
    """Đoán khoá từ câu hỏi: "2026" / "K22" -> "2026", "2023" / "K19" -> "2023", không rõ -> default."""
    t = text.lower()
    if re.search(r"2026|\bk\s?22\b|khoá 22|khóa 22|163\s*tín", t):
        return "2026"
    if re.search(r"2023|\bk\s?19\b|khoá 19|khóa 19", t):
        return "2023"
    return default


def numbers_not_in_context(answer: str, sources: Sequence[str], question: str = "") -> list[str]:
    """Các con số / ngày trong câu trả lời không có ở bất kỳ nguồn nào (và không có trong câu hỏi).

    Bỏ qua câu meta (từ chối / hướng dẫn liên hệ, text.is_meta_claim): số trong đó không phải khẳng định nội dung.

    Returns:
        Chuỗi số như câu trả lời đã viết, không trùng, theo thứ tự xuất hiện.
    """
    answer = "\n".join(" ".join(s for s in split_sentences(line) if not is_meta_claim(s))
                       for line in answer.splitlines())
    keys = fact_keys(question)
    for s in sources:
        keys |= fact_keys(s)
    out: list[str] = []
    for f in extract_facts(answer):
        if f.kind != "code" and not fact_found(f, keys) and f.surface not in out:
            out.append(f.surface)
    return out


# ---------- tên môn ----------
def _syllables(name: str) -> list[str]:
    s = unicodedata.normalize("NFC", strip_md(name)).lower()
    return [w for w in re.findall(r"[^\W_]+", s) if w not in NAME_FILLER]


def _initial(w: str) -> str:
    base = unicodedata.normalize("NFD", w)[0]
    return "d" if w[0] == "đ" else base


def names_match(said: str, actual: str) -> bool:
    """Tên câu trả lời ghi có khớp tên trong kế hoạch không: tỉ lệ âm tiết chung trên tên ngắn hơn >= NAME_MATCH_MIN.

    Chữ viết tắt được tính là khớp nếu là chữ cái đầu của các âm tiết liền nhau trong tên thật ("KHDL").
    """
    a, b = _syllables(said), _syllables(actual)
    if " ".join(b) in " ".join(a):  # tên thật nằm trọn trong đoạn đã ghi
        return True
    if len(a) < 2 or not b:  # một chữ thì không đủ căn cứ kết luận sai tên
        return True
    hits = 0
    bset = set(b)
    initials = "".join(_initial(w) for w in b)
    for w in a:
        if w in bset:
            hits += 1
        elif 2 <= len(w) <= 6 and w in initials:  # viết tắt: tính như số âm tiết nó thay
            hits += len(w)
    return hits / min(len(a), len(b)) >= NAME_MATCH_MIN


def _clean_name(s: str, tail: bool = False) -> str:
    """Bỏ ký hiệu Markdown, dấu đầu dòng, ngoặc kép; tail=True (tên đứng ngay trước "(mã)") thì giữ 8 chữ cuối."""
    s = strip_md(s).strip(" -–—:*\"“”«»")
    s = re.sub(r"^(?:[-*+•]|\d+[.)])\s+", "", s)
    return " ".join(s.split()[-8:]) if tail else s


def _tables(answer: str) -> list[tuple[list[str], list[list[str]]]]:
    """Các bảng Markdown: (ô tiêu đề, các dòng dữ liệu)."""
    lines = answer.splitlines()
    out = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) \
                and re.match(r"^\|?\s*:?-{2,}", lines[i + 1].strip()):
            head = [strip_md(c).lower() for c in lines[i].strip().strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            out.append((head, rows))
            i = j
        else:
            i += 1
    return out


def find_course_mentions(answer: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Tìm mã môn (kể cả mã không theo dạng 2xxxxxx) và các cặp (mã, tên câu trả lời gán cho mã).

    Returns:
        (mã, [(mã, tên đã ghi)]); mã giữ thứ tự xuất hiện, không trùng.
    """
    codes: list[str] = []
    pairs: list[tuple[str, str]] = []

    def add(code: str, name: str | None = None, tail: bool = False) -> None:
        if code not in codes:
            codes.append(code)
        if not name:
            return
        name = _clean_name(name, tail)
        # "về mã môn (2101680)", "Bắt buộc": không phải tên môn
        if _syllables(name) and not NOT_NAME_TAIL.search(name) and not TYPE_WORDS.match(name):
            pairs.append((code, name))

    for head, rows in _tables(answer):
        code_col = next((k for k, h in enumerate(head) if "mã" in h and "ngành" not in h), None)  # bỏ cột "Mã ngành"
        cols = [k for k, h in enumerate(head) if k != code_col and not any(x in h for x in NAME_COL_SKIP)]
        name_col = next((k for k in cols if "tên" in head[k]), None)
        if name_col is None:
            name_col = next((k for k in cols if "môn" in head[k] or "học phần" in head[k]), None)
        for r in rows:
            if code_col is None or code_col >= len(r):
                continue
            cell = strip_md(r[code_col])
            found = re.findall(CODE7, cell)
            if not found and CODE_LIKE_RE.match(cell):
                add(cell)
                continue
            if len(found) != 1:
                for c in found:
                    add(c)
                continue
            nm = r[name_col] if name_col is not None and name_col < len(r) else (
                r[code_col + 1] if code_col + 1 < len(r) else None)
            add(found[0], re.sub(r"\[\d+\]", "", nm) if nm else None)

    for line in answer.splitlines():
        if line.strip().startswith("|"):
            continue
        for m in MA_CODE_RE.finditer(line):
            add(m.group(1))
        for m in QUOTED_RE.finditer(line):
            if m.group(1).strip()[:1].isupper():  # tên môn viết hoa chữ đầu; tránh ghép nhầm dấu " đóng với " mở
                add(m.group(2), m.group(1))
        for m in PAREN_RE.finditer(line):
            add(m.group(2), m.group(1), tail=True)
        for m in DASH_RE.finditer(line):
            add(m.group(1), m.group(2))
    return codes, pairs


def check_courses(answer: str, cohort: str = "2023") -> CourseFindings:
    """Kiểm tra môn học trong câu trả lời theo kế hoạch JSON của khoá (xem docstring đầu module)."""
    plan: Plan = load_plan(cohort)
    other = load_plan(other_cohort(cohort))
    legacy = plan.catalog().check(answer)
    extra_codes, pairs = find_course_mentions(answer)
    codes = list(dict.fromkeys(legacy.codes + extra_codes))
    known = set(plan.courses) | set(other.courses)
    unknown = [c for c in codes if c not in known]
    in_other = [c for c in codes if c not in plan.courses and c in other.courses]
    flagged = {m["code"] for m in legacy.name_mismatch}
    extra: list[ExtraNameMismatch] = []
    for code, said in pairs:
        course = plan.courses.get(code) or other.courses.get(code)
        if course is None or code in flagged or names_match(said, course.name):
            continue
        flagged.add(code)
        extra.append({"code": code, "said_name": said, "actual_name": course.name})
    return {"codes": codes, "unknown": unknown, "other_cohort": in_other,
            "semester_mismatch": legacy.semester_mismatch, "name_mismatch": legacy.name_mismatch,
            "name_mismatch_extra": extra}


def verify_answer(answer: str, points: Sequence[Point | str], cohort: str = "2023",
                  question: str = "") -> VerificationReport:
    """Kiểm chứng một câu trả lời: trích dẫn (citations.py) + số liệu ngoài ngữ cảnh + môn học.

    Args:
        answer: câu trả lời của chatbot.
        points: các chunk đã đưa vào NGỮ CẢNH theo đúng thứ tự [1..n] (Point), hoặc văn bản từng nguồn
            (chuỗi, ví dụ từ text.split_context khi chấm lại file eval đã lưu).
        cohort: "2023" hoặc "2026"; khoá khác thì dùng "2023".
        question: câu hỏi (số liệu sinh viên tự nêu trong câu hỏi không bị coi là ngoài ngữ cảnh).
    """
    cohort = cohort if cohort in COHORTS else "2023"
    sources = [p if isinstance(p, str) else format_point(i, p) for i, p in enumerate(points, 1)]
    claims = check_citations(answer, sources)
    cit = summarize_claims(claims)
    numbers = numbers_not_in_context(answer, sources, question)
    courses = check_courses(answer, cohort)
    report: VerificationReport = {"cohort": cohort, "claims": claims, "citations": cit,
                                  "numbers_not_in_context": numbers, "courses": courses, "ok": True}
    report["ok"] = is_ok(report)
    return report


def is_ok(report: VerificationReport) -> bool:
    """Câu trả lời không có mệnh đề unsupported, số ngoài ngữ cảnh, mã môn bịa, sai học kỳ hay ghép sai tên.

    Không tính uncited_factual_claims và wrong_source (lỗi trình bày nguồn, nội dung vẫn có trong ngữ cảnh).
    """
    c = report["courses"]
    return not (report["citations"]["unsupported_claims"] or report["numbers_not_in_context"] or c["unknown"]
                or c["semester_mismatch"] or c["name_mismatch"] or c["name_mismatch_extra"])
