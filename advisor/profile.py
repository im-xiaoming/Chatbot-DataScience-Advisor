"""Hồ sơ sinh viên (Student Profile): nhận, chuẩn hoá, kiểm tra theo kế hoạch đúng khoá, phân tích.

Ba bước:

  1. Nhận hồ sơ: dạng có cấu trúc (StudentProfile, ví dụ body của POST /recommend) hoặc trích từ câu chat tiếng Việt
     (extract_profile: "Mình vừa học xong học kỳ 4 khóa 2026, muốn làm Data Engineer, rớt môn Hệ cơ sở dữ liệu").
     merge_profile gộp thông tin qua nhiều lượt chat: thông tin mới ghi đè, danh sách được hợp lại.
  2. Chuẩn hoá: tên nghề -> id nghề (bảng mapping), tên/mã môn -> mã môn của kế hoạch đúng khoá, điểm chữ / thang 4 /
     thang 10 -> một kiểu chung (CourseResult) theo Bảng 2 của Quy chế đào tạo tín chỉ 2025.
  3. Phân tích (analyze_profile -> ProfileReport): môn đã đạt / chưa đạt / đã học (để xét "học trước"), môn được giả
     định đã học theo tiến độ, ĐTBHLTL thang 4, tín chỉ nợ, dấu hiệu cảnh báo học tập, mức thành thạo từng kỹ năng.

Quy tắc lấy từ quy chế (data/normalized/regulation/iuh-quy-che-dao-tao-tin-chi-2025.md):
  * Học phần phân mức: đạt khi điểm >= 4.0 (thang 10); quy đổi chữ / thang 4 theo Bảng 2.
  * Học phần không phân mức (GDTC, GDQP-AN, chứng chỉ): đạt (P) khi >= 5.0, không tính vào điểm trung bình.
  * "Học trước": chỉ cần đã học (kể cả chưa đạt). "Tiên quyết": phải đạt. "Song hành": học cùng kỳ hoặc sau.
  * Cảnh báo học tập (Điều 12.1): nợ quá 24 tín chỉ; ĐTBHLTL dưới 1.20 / 1.40 / 1.60 / 1.80 theo năm học.
Giả định theo tiến độ (assume_on_track, mặc định bật): khi sinh viên chỉ nói đang ở học kỳ N mà không kê môn, các môn
bắt buộc của học kỳ trước N được coi là đã đạt và nhóm tự chọn của các học kỳ đó coi như đã hoàn thành. Giả định này
luôn được ghi vào báo cáo (assumed_passed) để chatbot nói rõ "chưa xác nhận theo tiến độ cá nhân".
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from rag.verification.plan import COHORTS, Plan, load_plan

from .mapping import Mapping, load_mapping, norm

MIN_CREDITS, MAX_CREDITS = 12, 30
OWED_CREDITS_LIMIT = 24
GPA_WARNING = {1: 1.20, 2: 1.40, 3: 1.60}   # năm 4 trở đi: 1.80
GPA_WARNING_LATER = 1.80
GRADE_TABLE = [  # (điểm thang 10 tối thiểu, thang 4, chữ) — Bảng 2, Quy chế đào tạo tín chỉ 2025
    (9.0, 4.0, "A+"), (8.5, 3.8, "A"), (8.0, 3.5, "B+"), (7.0, 3.0, "B"), (6.0, 2.5, "C+"),
    (5.5, 2.0, "C"), (5.0, 1.5, "D+"), (4.0, 1.0, "D"), (0.0, 0.0, "F"),
]
LETTER_TO_10 = {letter: lo for lo, _, letter in GRADE_TABLE}
UNGRADED_PREFIXES = ("giáo dục thể chất", "giáo dục quốc phòng", "chứng chỉ")
SELF_LEVEL_MASTERY = {1: 0.3, 2: 0.5, 3: 0.7}   # sinh viên tự khai: cơ bản / khá / thành thạo


# ---------- điểm ----------
def is_ungraded(name: str) -> bool:
    """Học phần không phân mức (chỉ đạt/không đạt), không tính vào điểm trung bình."""
    return norm(name).startswith(UNGRADED_PREFIXES)


@dataclass(frozen=True)
class CourseResult:
    """Kết quả một học phần sau khi chuẩn hoá."""

    code: str
    passed: bool
    score10: float | None = None      # None khi chỉ biết đạt / không đạt
    gpa4: float | None = None
    letter: str | None = None
    graded: bool = True               # False: GDTC, GDQP, chứng chỉ


def convert_grade(value: float | str | bool | None, *, ungraded: bool = False) -> CourseResult | None:
    """Chuẩn hoá một điểm: số thang 10, chữ (A+ … F), "P"/"F", "đạt"/"không đạt", True/False; None nếu không đọc được.

    Số <= 4 có dấu thập phân hoặc ghi rõ thang 4 không được đoán: hồ sơ chỉ nhận thang 10 cho số, vì 3.5 thang 10 (F)
    và 3.5 thang 4 (B+) cho kết quả ngược nhau. Giao diện nên gửi chữ nếu sinh viên chỉ có điểm thang 4.
    """
    code = ""
    if value is None:
        return None
    if isinstance(value, bool):
        return CourseResult(code, value, graded=not ungraded)
    if isinstance(value, str):
        v = norm(value).replace(",", ".")
        if v in ("p", "đạt", "dat", "pass", "qua"):
            return CourseResult(code, True, graded=not ungraded)
        if v in ("không đạt", "khong dat", "fail", "rớt", "trượt", "nợ"):
            return CourseResult(code, False, graded=not ungraded)
        if v.upper() in LETTER_TO_10:
            value = LETTER_TO_10[v.upper()]
        else:
            try:
                value = float(v)
            except ValueError:
                return None
    score = round(float(value), 1)
    if not 0 <= score <= 10:
        return None
    if ungraded:
        return CourseResult(code, score >= 5.0, score, None, "P" if score >= 5.0 else "F", graded=False)
    for lo, g4, letter in GRADE_TABLE:
        if score >= lo:
            return CourseResult(code, letter != "F", score, g4, letter)
    return None  # pragma: no cover


# ---------- hồ sơ ----------
class StudentProfile(BaseModel):
    """Hồ sơ sinh viên. Mọi trường đều tuỳ chọn để có thể dựng dần qua nhiều lượt chat."""

    cohort: str | None = Field(default=None, description="Khoá tuyển sinh có kế hoạch: '2023' hoặc '2026'")
    current_semester: int | None = Field(default=None, ge=1, le=9, description="Học kỳ sắp học / đang học")
    career_goal: str | None = Field(default=None, description="Id nghề hoặc tên nghề, ví dụ 'Data Engineer'")
    secondary_goals: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list, description="Id kỹ năng hoặc chủ đề quan tâm")
    self_skills: dict[str, int] = Field(default_factory=dict, description="Kỹ năng tự khai -> mức 1..3")
    grades: dict[str, float | str | bool] = Field(default_factory=dict, description="Mã môn -> điểm")
    completed: list[str] = Field(default_factory=list, description="Mã môn đã đạt (không cần điểm)")
    failed: list[str] = Field(default_factory=list, description="Mã môn chưa đạt, cần học lại")
    target_semesters: list[int] = Field(default_factory=list, description="Học kỳ cần lập lộ trình")
    max_credits: int = Field(default=MAX_CREDITS, ge=MIN_CREDITS, le=MAX_CREDITS)
    assume_on_track: bool = Field(default=True, description="Coi môn bắt buộc của học kỳ trước là đã đạt")

    @field_validator("cohort", mode="before")
    @classmethod
    def _cohort(cls, v: Any) -> str | None:
        if v in (None, ""):
            return None
        v = str(v).strip()
        m = re.fullmatch(r"[Kk](\d{2})", v)
        if m:                       # K22 = khoá tuyển sinh 2026 (eval/qa_roadmap.jsonl), tức năm = 2004 + K
            v = str(2004 + int(m[1]))
        if v not in COHORTS:
            raise ValueError(f"chưa có kế hoạch đào tạo cho khoá {v}; hiện có {', '.join(COHORTS)}")
        return v

    @field_validator("target_semesters")
    @classmethod
    def _targets(cls, v: list[int]) -> list[int]:
        if any(not 1 <= s <= 9 for s in v):
            raise ValueError("học kỳ phải từ 1 đến 9")
        return sorted(set(v))

    @field_validator("self_skills")
    @classmethod
    def _levels(cls, v: dict[str, int]) -> dict[str, int]:
        return {k: min(3, max(1, int(lv))) for k, lv in v.items()}

    @model_validator(mode="after")
    def _normalize_names(self) -> "StudentProfile":
        m = load_mapping()
        if self.career_goal:
            found = m.find_career(self.career_goal)
            if not found:
                raise ValueError(f"chưa có dữ liệu cho nghề '{self.career_goal}'; hiện có: "
                                 + ", ".join(c.name for c in m.careers.values()))
            self.career_goal = found
        self.secondary_goals = [g for g in dict.fromkeys(m.find_career(x) for x in self.secondary_goals)
                                if g and g != self.career_goal]
        self.interests = list(dict.fromkeys(i if i in m.skills else s
                                            for i in self.interests for s in ([i] if i in m.skills else m.find_skills(i))))
        self.self_skills = {sid: lv for k, lv in self.self_skills.items()
                            for sid in ([k] if k in m.skills else m.find_skills(k))}
        return self


class ProfileUpdate(BaseModel):
    """Phần hồ sơ trích được từ một câu chat; trường None / rỗng nghĩa là câu không nhắc tới."""

    cohort: str | None = None
    current_semester: int | None = None
    career_goal: str | None = None
    secondary_goals: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    self_skills: dict[str, int] = Field(default_factory=dict)
    grades: dict[str, float | str | bool] = Field(default_factory=dict)
    completed: list[str] = Field(default_factory=list)
    failed: list[str] = Field(default_factory=list)
    target_semesters: list[int] = Field(default_factory=list)
    max_credits: int | None = None

    def is_empty(self) -> bool:
        return not any(v not in (None, [], {}) for v in self.model_dump().values())


def merge_profile(profile: StudentProfile | None, update: ProfileUpdate | dict[str, Any]) -> StudentProfile:
    """Gộp thông tin mới vào hồ sơ: giá trị đơn được ghi đè, danh sách được hợp, điểm mới thay điểm cũ.

    Môn vừa báo "đã đạt" được bỏ khỏi danh sách chưa đạt và ngược lại. target_semesters thay hẳn (mỗi câu hỏi hỏi
    một phạm vi học kỳ riêng).
    """
    base = (profile or StudentProfile()).model_dump()
    upd = update if isinstance(update, dict) else update.model_dump()
    for key in ("cohort", "current_semester", "career_goal", "max_credits"):
        if upd.get(key) not in (None, ""):
            base[key] = upd[key]
    if upd.get("target_semesters"):
        base["target_semesters"] = upd["target_semesters"]
    for key in ("secondary_goals", "interests"):
        base[key] = list(dict.fromkeys([*base[key], *(upd.get(key) or [])]))
    base["self_skills"] = {**base["self_skills"], **(upd.get("self_skills") or {})}
    base["grades"] = {**base["grades"], **(upd.get("grades") or {})}
    new_done, new_fail = set(upd.get("completed") or []), set(upd.get("failed") or [])
    base["completed"] = [c for c in dict.fromkeys([*base["completed"], *new_done]) if c not in new_fail]
    base["failed"] = [c for c in dict.fromkeys([*base["failed"], *new_fail]) if c not in new_done]
    return StudentProfile.model_validate(base)


# ---------- trích hồ sơ từ câu chat ----------
_NUM_WORD = {"nhất": 1, "một": 1, "hai": 2, "ba": 3, "tư": 4, "bốn": 4, "cuối": 4}
_SEM = r"(?:học\s*k[ỳì]|hk|kỳ|kì)"
_FAIL_CUE = re.compile(r"rớt|trượt|nợ|học lại|bị f\b|không đạt|chưa đạt|chưa qua|thi lại", re.I)
_DONE_CUE = re.compile(r"đã học|học xong|đã qua|qua môn|đã đạt|\bđạt\b|hoàn thành|được \d", re.I)
_KNOW_CUE = re.compile(r"biết|đã học|học qua|có kinh nghiệm|thành thạo|giỏi|rành|quen|từng làm|đã dùng|dùng được", re.I)
_LIKE_CUE = re.compile(r"thích|quan tâm|đam mê|hứng thú|muốn học|muốn tìm hiểu|yêu", re.I)
_STRONG = re.compile(r"thành thạo|giỏi|rành|chuyên sâu", re.I)
_WEAK = re.compile(r"\bchút\b|cơ bản|sơ sơ|mới học|hơi hơi|một ít", re.I)


def _clauses(text: str) -> list[str]:
    """Tách câu thành mệnh đề (dấu chấm giữa hai chữ số như "8.5" không tách), gộp khoảng trắng, giữ hoa thường."""
    parts = re.split(r"[;!?\n]+|\.(?!\d)|\bnhưng\b|\bcòn\b", text)
    return [" ".join(p.split()) for p in parts if p and p.strip()]


def _semester_numbers(chunk: str) -> list[int]:
    """Các số học kỳ trong một cụm như "học kỳ 5 và 6", "học kỳ 7, 8", "từ học kỳ 5 đến học kỳ 8"."""
    rng = re.search(rf"từ\s+{_SEM}\s*(\d)\s*(?:đến|tới|-|–)\s*(?:{_SEM}\s*)?(\d)", chunk, re.I)
    if rng:
        a, b = int(rng[1]), int(rng[2])
        return list(range(min(a, b), max(a, b) + 1))
    nums: list[int] = []
    for m in re.finditer(rf"{_SEM}\s*(\d)((?:\s*(?:,|và|&|\+)\s*(?:{_SEM}\s*)?\d(?!\d))*)", chunk, re.I):
        nums.append(int(m[1]))
        nums += [int(x) for x in re.findall(r"(?<!\d)(\d)(?!\d)", m[2])]
    return [n for n in dict.fromkeys(nums) if 1 <= n <= 9]


def _plan_course_names(cohort: str | None) -> list[tuple[str, str]]:
    """(tên đã chuẩn hoá, mã) của mọi môn, tên dài trước để "Toán cao cấp 2" không bị bắt thành "Toán cao cấp"."""
    names: dict[str, str] = {}
    for c in ([cohort] if cohort else list(COHORTS)):
        for code, pc in load_plan(c).courses.items():
            names.setdefault(norm(pc.name), code)
    return sorted(names.items(), key=lambda kv: -len(kv[0]))


def _find_courses(clause: str, cohort: str | None) -> list[tuple[str, int, int]]:
    """(mã, đầu, cuối) của các môn nhắc trong một mệnh đề, theo mã 7 chữ số hoặc tên môn trong kế hoạch."""
    low = norm(clause)
    found: list[tuple[str, int, int]] = []
    taken: list[tuple[int, int]] = []
    for m in re.finditer(r"(?<!\d)(2\d{6})(?!\d)", low):
        found.append((m[1], m.start(), m.end()))
        taken.append(m.span())
    for name, code in _plan_course_names(cohort):
        for m in re.finditer(rf"(?<!\w)(?:môn\s+)?{re.escape(name)}(?!\w)", low):
            if not any(a < m.end() and m.start() < b for a, b in taken):
                found.append((code, m.start(), m.end()))
                taken.append(m.span())
    return sorted(found, key=lambda x: x[1])


def extract_profile(text: str, mapping: Mapping | None = None, *, cohort_hint: str | None = None,
                    semester_hint: int | None = None) -> ProfileUpdate:
    """Trích hồ sơ từ một câu chat tiếng Việt bằng luật (không gọi LLM).

    Nhận ra: khoá ("khóa 2026", "K22"), học kỳ hiện tại ("sắp vào học kỳ 4" -> 4, "vừa học xong học kỳ 4" -> 5,
    "năm 3" -> 5), học kỳ cần lập lộ trình ("học kỳ 5 và 6", "từ học kỳ 5 đến học kỳ 8", "kỳ tiếp theo"), nghề mục
    tiêu, kỹ năng đã biết / quan tâm, môn đã đạt / chưa đạt kèm điểm ("Máy học 8.5", "rớt Hệ cơ sở dữ liệu"),
    giới hạn tín chỉ ("tối đa 20 tín chỉ").
    cohort_hint / semester_hint: khoá và học kỳ đã biết từ các lượt trước, dùng cho "kỳ tiếp theo", tên môn theo khoá.
    """
    m = mapping or load_mapping()
    text = unicodedata.normalize("NFC", text)
    low = norm(text)
    upd: dict[str, Any] = {}

    # khoá
    cm = re.search(r"kh[óo]a\s*(?:tuyển sinh\s*)?(20\d{2})", low) or re.search(r"(?<!\w)k\s?(\d{2})(?!\d)", low)
    if cm:
        val = cm[1] if len(cm[1]) == 4 else str(2004 + int(cm[1]))
        if val in COHORTS:
            upd["cohort"] = val
    cohort = upd.get("cohort") or cohort_hint

    # học kỳ hiện tại
    cur = None
    if (x := re.search(rf"(?:vừa|đã)\s+(?:học\s+)?(?:xong|hết|kết thúc)\s+{_SEM}\s*(\d)", low)):
        cur = int(x[1]) + 1
    elif (x := re.search(rf"(?:sắp|chuẩn bị)\s+(?:vào|lên|học|bước vào)\s+{_SEM}\s*(\d)", low)):
        cur = int(x[1])
    elif (x := re.search(rf"(?:đang|hiện)\s+(?:học\s+|ở\s+)?{_SEM}\s*(\d)", low)):
        cur = int(x[1])
    elif (x := re.search(r"(?:sinh viên|sv|đang học|là)\s+năm\s+(\d|nhất|hai|ba|tư|bốn|cuối)", low)):
        y = int(x[1]) if x[1].isdigit() else _NUM_WORD[x[1]]
        cur = 2 * y - 1
    if cur and 1 <= cur <= 9:
        upd["current_semester"] = cur

    # học kỳ cần lập lộ trình: các cụm "học kỳ ..." không phải mô tả tiến độ
    progress = re.compile(rf"(?:vừa|đã)\s+(?:học\s+)?(?:xong|hết|kết thúc)\s+{_SEM}\s*\d")
    targets = _semester_numbers(progress.sub(" ", low))
    if not targets and (yr := re.search(r"năm\s+(\d|nhất|hai|ba|tư|bốn|cuối)\s*(?:\(|$|\s)", low)) and \
            not re.search(r"(?:sinh viên|sv)\s+năm", low):
        y = int(yr[1]) if yr[1].isdigit() else _NUM_WORD[yr[1]]
        targets = [2 * y - 1, 2 * y]
    nxt_sem = cur or semester_hint
    if not targets and nxt_sem and re.search(r"kỳ (?:tiếp theo|tới|sau|này)|học kỳ (?:tiếp theo|tới|sau)", low):
        targets = [nxt_sem]
    if targets:
        upd["target_semesters"] = targets
        if "current_semester" not in upd:
            upd["current_semester"] = min(targets)

    # nghề
    careers = m.find_careers(text)
    if len(careers) > 1 and re.search(r"chưa biết|phân vân|lưỡng lự|không biết|nên chọn|so sánh|\bhay\b|hoặc", low):
        upd["secondary_goals"] = careers          # còn phân vân: để thuật toán so độ phù hợp, chưa chốt mục tiêu
    elif careers:
        upd["career_goal"] = careers[0]
        upd["secondary_goals"] = careers[1:]

    # tín chỉ tối đa
    if (x := re.search(r"(?:tối đa|không quá|chỉ học được|tầm|khoảng)\s*(\d{2})\s*(?:tín chỉ|tc)", low)):
        upd["max_credits"] = min(MAX_CREDITS, max(MIN_CREDITS, int(x[1])))

    # môn học, kỹ năng
    grades: dict[str, Any] = {}
    done: list[str] = []
    failed: list[str] = []
    skills: dict[str, int] = {}
    interests: list[str] = []
    for clause in _clauses(text):
        cl = norm(clause)
        courses = _find_courses(clause, cohort)
        used: list[tuple[str, int, int]] = []      # môn được hiểu là kết quả học tập (có điểm / đạt / rớt)
        for i, (code, start, end) in enumerate(courses):
            nxt = courses[i + 1][1] if i + 1 < len(courses) else len(cl)
            after = cl[end:nxt]
            g = re.match(r"\s*(?:được|đạt|:|-|=)?\s*(\d{1,2}(?:[.,]\d)?)(?:\s*điểm)?(?!\d)", after) or \
                re.match(r"\s*(?:được|đạt|:|-|=)?\s*\(?\s*([abcdf][+]?)(?![\w])", after)
            if g:
                grades[code] = g[1].replace(",", ".") if g[1][0].isdigit() else g[1].upper()
            elif _FAIL_CUE.search(cl):
                failed.append(code)
            elif _DONE_CUE.search(cl):
                done.append(code)
            else:
                continue
            used.append((code, start, end))
        rest = clause                              # giữ hoa thường để nhận "SQL", "DA"... (casefold không đổi độ dài)
        for _, a, b in reversed(used):             # bỏ tên môn đã học để "Máy học 8.5" không thành kỹ năng tự khai
            rest = rest[:a] + " " + rest[b:]
        state = None                               # "biết SQL cơ bản và thích dữ liệu lớn": mỗi vế một ý
        for seg in re.split(r",|\bvà\b|\bvới\b", rest):
            if _LIKE_CUE.search(seg):
                state = "like"
            elif _KNOW_CUE.search(seg):
                state = "know"
            found = m.find_skills(seg)
            if not found or state is None:
                continue
            if state == "like":
                interests += found
            else:
                lv = 3 if _STRONG.search(seg) else 1 if _WEAK.search(seg) else 2
                for sk in found:
                    skills[sk] = max(skills.get(sk, 0), lv)
    if grades:
        upd["grades"] = grades
    if done:
        upd["completed"] = list(dict.fromkeys(done))
    if failed:
        upd["failed"] = list(dict.fromkeys(failed))
    if skills:
        upd["self_skills"] = skills
    if interests:
        upd["interests"] = list(dict.fromkeys(interests))
    return ProfileUpdate(**upd)


# ---------- phân tích ----------
@dataclass
class ProfileReport:
    """Kết quả phân tích hồ sơ, dùng cho thuật toán gợi ý và để chatbot giải thích."""

    profile: StudentProfile
    plan: Plan | None
    results: dict[str, CourseResult] = field(default_factory=dict)   # môn có kết quả do sinh viên cung cấp
    passed: set[str] = field(default_factory=set)                    # đã đạt (khai báo + giả định)
    attended: set[str] = field(default_factory=set)                  # đã học, kể cả chưa đạt ("học trước")
    failed: set[str] = field(default_factory=set)                    # chưa đạt và chưa học lại đạt
    assumed_passed: set[str] = field(default_factory=set)            # giả định đạt theo tiến độ
    satisfied_groups: set[str] = field(default_factory=set)          # nhóm tự chọn đã đủ (khai báo hoặc giả định)
    gpa4: float | None = None
    credits_passed: int = 0
    credits_owed: int = 0
    mastery: dict[str, float] = field(default_factory=dict)          # kỹ năng -> 0..1
    warnings: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)                 # thông tin cần hỏi thêm

    def as_dict(self) -> dict[str, Any]:
        m = load_mapping()
        return {
            "profile": self.profile.model_dump(),
            "passed": sorted(self.passed), "failed": sorted(self.failed),
            "assumed_passed": sorted(self.assumed_passed), "satisfied_groups": sorted(self.satisfied_groups),
            "gpa4": self.gpa4, "credits_passed": self.credits_passed, "credits_owed": self.credits_owed,
            "mastery": {s: round(v, 3) for s, v in sorted(self.mastery.items(), key=lambda kv: -kv[1])},
            "mastery_named": {m.skill_name(s): round(v, 3) for s, v in sorted(self.mastery.items(), key=lambda kv: -kv[1])},
            "warnings": self.warnings, "missing": self.missing,
        }


def grade_factor(r: CourseResult | None) -> float:
    """Mức tin rằng sinh viên nắm kỹ năng của môn đã đạt, theo điểm: A/A+ 1.0, B/B+ 0.85, C/C+ 0.7, D/D+ 0.55."""
    if r is None or r.score10 is None:
        return 0.75
    s = r.score10
    return 1.0 if s >= 8.5 else 0.85 if s >= 7.0 else 0.7 if s >= 5.5 else 0.55


def analyze_profile(profile: StudentProfile, mapping: Mapping | None = None) -> ProfileReport:
    """Chuẩn hoá và phân tích hồ sơ theo kế hoạch đào tạo của khoá (không có khoá thì chỉ phân tích kỹ năng)."""
    m = mapping or load_mapping()
    plan = load_plan(profile.cohort) if profile.cohort else None
    rep = ProfileReport(profile=profile, plan=plan)
    if not profile.cohort:
        rep.missing.append("cohort")
    if not profile.current_semester and not profile.target_semesters:
        rep.missing.append("current_semester")
    if not profile.career_goal and not profile.interests:
        rep.missing.append("career_goal")

    known = set(plan.courses) if plan else set(m.courses)
    other = {c for k in COHORTS if k != profile.cohort for c in load_plan(k).courses} if plan else set()

    def check_code(code: str) -> bool:
        if code in known:
            return True
        if code in other:
            rep.warnings.append(f"Môn {code} thuộc kế hoạch khoá khác, không có trong kế hoạch khoá {profile.cohort}; "
                                "bỏ qua môn này.")
        else:
            rep.warnings.append(f"Mã môn {code} không có trong kế hoạch đào tạo; bỏ qua.")
        return False

    def course_name(code: str) -> str:
        if plan and code in plan.courses:
            return plan.courses[code].name
        return m.courses[code].name if code in m.courses else code

    # kết quả khai báo
    for code, value in profile.grades.items():
        if not check_code(code):
            continue
        r = convert_grade(value, ungraded=is_ungraded(course_name(code)))
        if r is None:
            rep.warnings.append(f"Không đọc được điểm '{value}' của môn {code}; dùng thang 10, chữ A+…F hoặc đạt/không đạt.")
            continue
        rep.results[code] = CourseResult(code, r.passed, r.score10, r.gpa4, r.letter, r.graded)
    for code in profile.completed:
        if check_code(code) and code not in rep.results:
            rep.results[code] = CourseResult(code, True, graded=not is_ungraded(course_name(code)))
    for code in profile.failed:
        if check_code(code) and code not in rep.results:
            rep.results[code] = CourseResult(code, False, graded=not is_ungraded(course_name(code)))

    rep.passed = {c for c, r in rep.results.items() if r.passed}
    rep.failed = {c for c, r in rep.results.items() if not r.passed}
    rep.attended = set(rep.results)

    # giả định theo tiến độ
    if plan and profile.assume_on_track and profile.current_semester:
        for code, pc in plan.courses.items():
            if pc.semester < profile.current_semester and pc.required and code not in rep.results:
                rep.assumed_passed.add(code)
        for gid, g in plan.groups.items():
            if g.semester < profile.current_semester:
                rep.satisfied_groups.add(gid)
        rep.passed |= rep.assumed_passed
        rep.attended |= rep.assumed_passed
    if plan:
        for gid, g in plan.groups.items():   # nhóm tự chọn đã đủ nhờ môn khai báo đạt
            done = [c for c in g.courses if c in rep.passed]
            if len(done) >= g.courses_to_select and sum(plan.courses[c].credits for c in done) >= g.credits_to_complete:
                rep.satisfied_groups.add(gid)
            elif gid in rep.satisfied_groups and any(c in rep.failed for c in g.courses) and not done:
                rep.satisfied_groups.discard(gid)   # khai báo rớt môn của nhóm: nhóm chưa đủ

    # điểm trung bình, tín chỉ
    def credits(code: str) -> int:
        if plan and code in plan.courses:
            return plan.courses[code].credits
        return 0
    graded = [(r.gpa4, credits(c)) for c, r in rep.results.items() if r.graded and r.gpa4 is not None and credits(c)]
    if graded:
        rep.gpa4 = round(sum(g * w for g, w in graded) / sum(w for _, w in graded), 2)
    rep.credits_passed = sum(credits(c) for c in rep.passed)
    rep.credits_owed = sum(credits(c) for c in rep.failed)
    if rep.credits_owed > OWED_CREDITS_LIMIT:
        rep.warnings.append(f"Đang nợ {rep.credits_owed} tín chỉ, vượt ngưỡng {OWED_CREDITS_LIMIT} tín chỉ của "
                            "Điều 12.1.a Quy chế đào tạo tín chỉ: có nguy cơ bị cảnh báo học tập.")
    if rep.gpa4 is not None and profile.current_semester:
        year = math.ceil((profile.current_semester - 1) / 2) or 1
        limit = GPA_WARNING.get(year, GPA_WARNING_LATER)
        if rep.gpa4 < limit:
            rep.warnings.append(f"ĐTBHLTL (tính trên các môn đã khai báo điểm) là {rep.gpa4}, dưới mức {limit} của "
                                f"sinh viên năm {year} (Điều 12.1.c): có nguy cơ bị cảnh báo học tập.")
    if rep.assumed_passed:
        rep.warnings.append(f"Chưa có bảng điểm đầy đủ: giả định {len(rep.assumed_passed)} môn bắt buộc trước học kỳ "
                            f"{profile.current_semester} đã đạt. Lộ trình cần đối chiếu tiến độ cá nhân.")

    # mức thành thạo kỹ năng: 1 - Π(1 - mức liên kết x căn cứ x hệ số điểm) trên các môn đã đạt, rồi gộp phần tự khai
    remain: dict[str, float] = {}
    for code in rep.passed:
        info = m.courses.get(code)
        if not info:
            continue
        gf = grade_factor(rep.results.get(code))
        for link in info.links:
            remain[link.skill] = remain.get(link.skill, 1.0) * (1 - min(1.0, link.weight * gf))
    for sid, lv in profile.self_skills.items():
        remain[sid] = remain.get(sid, 1.0) * (1 - SELF_LEVEL_MASTERY[lv])
    rep.mastery = {s: 1 - r for s, r in remain.items() if 1 - r > 0}
    return rep
