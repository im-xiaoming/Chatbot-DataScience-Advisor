"""Validate a study roadmap against the cohort's curriculum plan (plan.py).

Roadmap format:

    {"cohort": "2026", "goal": "Data Engineer",
     "semesters": [{"semester": 5, "courses": ["2101566", "2101419"]}, {"semester": 6, "courses": [...]}]}

A roadmap is valid when it has no error-level violation (ERROR_CODES); the rest are warnings.
The 12-30 credit range per main semester (except the last) comes from the credit regulation, Article 6.1.b.
A missing dependency counts as taken if the plan puts it before the roadmap's first semester.

CLI: uv run python -m rag.verification.roadmap --file lo_trinh.json
     uv run python -m rag.verification.roadmap --answer cau_tra_loi.md --cohort 2026 --goal "Data Engineer"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from typing import Any, TypedDict

from .plan import COHORTS, Plan, load_plan, other_cohort


def strip_md(s: str) -> str:
    """Strip simple Markdown and extra whitespace."""
    s = re.sub(r"\*\*|__|`|<br\s*/?>", " ", s)
    s = re.sub(r"(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)", "", s)
    return re.sub(r"\s+", " ", s).strip()


MIN_CREDITS, MAX_CREDITS = 12, 30
REGULATION_SOURCE = ("Quy chế đào tạo theo hệ thống tín chỉ, Điều 6.1.b "
                     "(data/normalized/regulation/iuh-camnang-quy-che-dao-tao-tin-chi.md)")
DEP_CODES = {"prior_course": "PRIOR_COURSE_ORDER", "prerequisite": "PREREQUISITE_ORDER",
             "corequisite": "COREQUISITE_ORDER"}
DEP_LABEL = {"prior_course": "học trước", "prerequisite": "tiên quyết", "corequisite": "song hành"}
ERROR_CODES = {"INVALID_FORMAT", "INVALID_SEMESTER", "UNKNOWN_COURSE", "OTHER_COHORT_COURSE", "DUPLICATE_COURSE",
               "PRIOR_COURSE_ORDER", "PREREQUISITE_ORDER", "COREQUISITE_ORDER", "CREDITS_OVER", "ELECTIVE_TOO_MANY",
               "EMPTY_ROADMAP"}


class Violation(TypedDict):
    code: str
    severity: str           # error | warning
    semester: int | None
    course: str | None
    message: str            # Vietnamese


class RoadmapStats(TypedDict):
    n_courses: int
    valid_courses: int      # codes in this cohort's plan
    semester_ok: int        # valid courses in their planned semester
    prereq_violations: int
    credit_violations: int
    credits: dict[str, int]  # semester -> credits of valid courses


class RoadmapResult(TypedDict):
    cohort: str
    valid: bool
    violations: list[Violation]
    stats: RoadmapStats


def _v(code: str, message: str, semester: int | None = None, course: str | None = None) -> Violation:
    return {"code": code, "severity": "error" if code in ERROR_CODES else "warning", "semester": semester,
            "course": course, "message": message}


def _name(plan: Plan, code: str) -> str:
    c = plan.courses.get(code)
    return f"{c.name} ({code})" if c else code


def validate_roadmap(roadmap: dict[str, Any]) -> RoadmapResult:
    """Check a roadmap against the plan of roadmap["cohort"]."""
    cohort = str(roadmap.get("cohort", ""))
    empty: RoadmapStats = {"n_courses": 0, "valid_courses": 0, "semester_ok": 0, "prereq_violations": 0,
                           "credit_violations": 0, "credits": {}}
    if cohort not in COHORTS or not isinstance(roadmap.get("semesters"), list):
        msg = (f"khoá {cohort!r} không có kế hoạch JSON (chỉ có {', '.join(COHORTS)})" if cohort not in COHORTS
               else "thiếu danh sách semesters")
        return {"cohort": cohort, "valid": False, "violations": [_v("INVALID_FORMAT", msg)], "stats": empty}
    plan, other = load_plan(cohort), load_plan(other_cohort(cohort))
    out: list[Violation] = []
    placed: list[tuple[int, str]] = []
    for s in roadmap["semesters"]:
        sem = s.get("semester") if isinstance(s, dict) else None
        if not isinstance(sem, int) or isinstance(sem, bool) or sem < 1:
            out.append(_v("INVALID_FORMAT", f"học kỳ {sem!r} không phải số nguyên dương"))
            continue
        if sem not in plan.semester_credits:
            out.append(_v("INVALID_SEMESTER", f"học kỳ {sem} không có trong kế hoạch khoá {cohort} "
                                              f"(1-{plan.last_semester})", sem))
        placed += [(sem, str(c).strip()) for c in s.get("courses") or []]

    if not placed:
        out.append(_v("EMPTY_ROADMAP", "lộ trình không có môn nào"))
    where: dict[str, int] = {}
    counts = Counter(code for _, code in placed)
    for sem, code in placed:
        if code not in plan.courses:
            if code in other.courses:
                out.append(_v("OTHER_COHORT_COURSE", f"{_name(other, code)} chỉ có trong kế hoạch khoá "
                                                     f"{other.cohort}, không có ở khoá {cohort}", sem, code))
            else:
                out.append(_v("UNKNOWN_COURSE", f"mã {code} không có trong kế hoạch đào tạo", sem, code))
            continue
        if code in where:
            if counts[code] > 1 and where[code] != -1:
                out.append(_v("DUPLICATE_COURSE", f"{_name(plan, code)} được xếp {counts[code]} lần", sem, code))
                where[code] = -1  # report once
            continue
        where[code] = sem
        c = plan.courses[code]
        if c.semester != sem:
            what = (f"môn tự chọn nhóm {plan.groups[c.group].label} của học kỳ {c.semester}"
                    if c.group and c.group in plan.groups else f"môn của học kỳ {c.semester}")
            out.append(_v("WRONG_SEMESTER", f"{_name(plan, code)} là {what} theo kế hoạch, lộ trình xếp ở học kỳ "
                                            f"{sem}", sem, code))
    first = {code: sem for code, sem in where.items() if sem != -1}
    # duplicates use their earliest semester for order checks
    for sem, code in placed:
        if code in plan.courses and where.get(code) == -1:
            first[code] = min(first.get(code, sem), sem)

    start = min((sem for sem, _ in placed), default=0)
    prereq = 0
    for code, sem in first.items():
        for dep, kind in plan.courses[code].deps:
            dsem = first.get(dep)
            label = DEP_LABEL.get(kind, kind)
            if dsem is None:
                dplan = plan.courses.get(dep)
                if dplan is None or dplan.semester < start:
                    continue  # taken before the roadmap starts, or not in the plan
                msg = (f"{_name(plan, code)} cần môn {label} {_name(plan, dep)} (kế hoạch học kỳ {dplan.semester}) "
                       f"nhưng lộ trình không có môn này")
            elif (dsem >= sem if kind != "corequisite" else dsem > sem):
                msg = (f"{_name(plan, code)} ở học kỳ {sem} cần môn {label} {_name(plan, dep)}, "
                       f"lộ trình lại xếp môn đó ở học kỳ {dsem}")
            else:
                continue
            out.append(_v(DEP_CODES.get(kind, "PRIOR_COURSE_ORDER"), msg, sem, code))
            prereq += 1

    credits: dict[int, int] = {}
    for code, sem in first.items():
        credits[sem] = credits.get(sem, 0) + plan.courses[code].credits
    credit_v = 0
    for sem in sorted({s for s, _ in placed} | set(credits)):
        total = credits.get(sem, 0)
        if sem == plan.last_semester or sem not in plan.semester_credits:
            continue
        if total > MAX_CREDITS:
            out.append(_v("CREDITS_OVER", f"học kỳ {sem} có {total} tín chỉ, vượt mức tối đa {MAX_CREDITS} "
                                          f"({REGULATION_SOURCE})", sem))
            credit_v += 1
        elif total < MIN_CREDITS:
            out.append(_v("CREDITS_UNDER", f"học kỳ {sem} có {total} tín chỉ, dưới mức tối thiểu {MIN_CREDITS} "
                                           f"({REGULATION_SOURCE})", sem))
            credit_v += 1

    sems = {s for s, _ in placed}
    for g in plan.groups.values():
        chosen = [c for c in g.courses if c in first]
        if not chosen and g.semester not in sems:
            continue
        cr = sum(plan.courses[c].credits for c in chosen)
        names = ", ".join(_name(plan, c) for c in chosen)
        if len(chosen) > g.courses_to_select or cr > g.credits_to_complete:
            out.append(_v("ELECTIVE_TOO_MANY", f"nhóm tự chọn {g.label} học kỳ {g.semester} chỉ cần chọn "
                                               f"{g.courses_to_select} môn ({g.credits_to_complete} tín chỉ), lộ trình "
                                               f"chọn {len(chosen)}: {names}", g.semester))
        elif len(chosen) < g.courses_to_select:
            out.append(_v("ELECTIVE_TOO_FEW", f"nhóm tự chọn {g.label} học kỳ {g.semester} cần chọn "
                                              f"{g.courses_to_select} môn, lộ trình chọn {len(chosen)}", g.semester))

    valid_n = sum(1 for _, code in placed if code in plan.courses)
    sem_ok = sum(1 for sem, code in placed if code in plan.courses and plan.courses[code].semester == sem)
    stats: RoadmapStats = {"n_courses": len(placed), "valid_courses": valid_n, "semester_ok": sem_ok,
                           "prereq_violations": prereq, "credit_violations": credit_v,
                           "credits": {str(k): v for k, v in sorted(credits.items())}}
    return {"cohort": cohort, "valid": not any(v["severity"] == "error" for v in out), "violations": out,
            "stats": stats}


# ---------- extract a roadmap from an answer ----------
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}
SEM_RE = re.compile(r"(?:học\s*kỳ|học\s*kì|\bhk|\bkỳ|\bkì|semester)\s*(\d{1,2}(?!\d)|(?:ix|iv|v?i{1,3}|x|v)\b)", re.I)
RANGE_RE = re.compile(r"(?:học\s*kỳ|học\s*kì|\bhk)\s*\d{1,2}\s*(?:[-–—]|đến|tới)\s*(?:hk\s*|học\s*kỳ\s*)?\d{1,2}", re.I)
CODE_RE = re.compile(r"(?<![\d.,])(\d{7})(?![\d.,]\d)")
DEP_BEFORE = re.compile(r"(?:học trước|tiên quyết|song hành|điều kiện|sau khi|đã học|đã hoàn thành|cần học|yêu cầu)"
                        r"[^\n|.;]{0,40}$", re.I)


def _sem_value(tok: str) -> int | None:
    tok = tok.lower()
    return int(tok) if tok.isdigit() else ROMAN.get(tok)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", strip_md(s)).lower())


def _codes_in(text: str, names: list[tuple[str, str]], *, leading_only: bool = False) -> list[str]:
    """7-digit codes in text, skipping program codes (74...) and dependency mentions; else match plan names.

    leading_only matches only a name at the start, since explanations often name other courses.
    """
    found: list[str] = []
    for m in CODE_RE.finditer(text):
        code = m.group(1)
        if code.startswith("74") or DEP_BEFORE.search(text[max(0, m.start() - 60): m.start()]):
            continue
        if code not in found:
            found.append(code)
    if found or not names:
        return found
    low, taken = _norm(text), []
    if leading_only:
        low = re.sub(r"^(?:[-*+•]|\d+[.)])\s*", "", low).lstrip(" \"“")
        return [next((code for name, code in names if low.startswith(name)), "")] if any(
            low.startswith(name) for name, _ in names) else []
    for name, code in names:
        i = low.find(name)
        if i >= 0 and not any(a <= i < b for a, b in taken) and not DEP_BEFORE.search(low[max(0, i - 60): i]):
            taken.append((i, i + len(name)))
            if code not in found:
                found.append(code)
    return found


def _line_semester(line: str) -> tuple[int | None, bool]:
    """(first semester named on the line, whether it names several or a range)."""
    if RANGE_RE.search(line):
        return None, True
    sems = [v for v in (_sem_value(m.group(1)) for m in SEM_RE.finditer(line)) if v]
    return (sems[0] if sems else None), len(set(sems)) > 1


def extract_roadmap(answer: str, cohort: str = "2023", goal: str | None = None) -> dict[str, Any]:
    """Read a roadmap from an answer's Markdown tables or text.

    Headings set the current semester; a line naming its own semester overrides it. A code is kept once
    unless a later line names another semester explicitly (then validate reports DUPLICATE_COURSE).
    """
    plan = load_plan(cohort if cohort in COHORTS else "2023")
    names = sorted(((_norm(c.name), c.code) for c in plan.courses.values() if len(c.name.split()) >= 2),
                   key=lambda x: -len(x[0]))
    by_sem: dict[int, list[str]] = {}
    seen: dict[str, set[int]] = {}

    def put(sem: int | None, codes: list[str], explicit: bool) -> None:
        if sem is None:
            return
        for code in codes:
            if code in seen and (not explicit or sem in seen[code]):
                continue
            seen.setdefault(code, set()).add(sem)
            by_sem.setdefault(sem, []).append(code)

    lines = answer.splitlines()
    current: int | None = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-{2,}", lines[i + 1].strip()):
            head = [_norm(c) for c in line.strip("|").split("|")]
            sem_col = next((k for k, h in enumerate(head) if re.search(r"học kỳ|học kì|\bhk\b|kỳ", h)), None)
            code_col = next((k for k, h in enumerate(head) if "mã" in h and "ngành" not in h), None)
            skip = [k for k, h in enumerate(head) if re.search(r"tiên quyết|học trước|song hành|ghi chú|lý do|"
                                                               r"điều kiện|kỹ năng|liên hệ", h)]
            i += 2
            row_sem = current
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if sem_col is not None and sem_col < len(cells):
                    s, _ = _line_semester("học kỳ " + re.sub(r"(?i)^(học\s*kỳ|học\s*kì|hk)\s*", "", strip_md(cells[sem_col])))
                    row_sem = s or row_sem
                else:
                    s, multi = _line_semester(lines[i])
                    row_sem = s if s and not multi else row_sem
                if code_col is not None and code_col < len(cells):
                    codes = _codes_in(cells[code_col], [])
                    if not codes:
                        codes = _codes_in(" | ".join(c for k, c in enumerate(cells) if k not in skip), names)
                else:
                    codes = _codes_in(" | ".join(c for k, c in enumerate(cells) if k not in skip), names)
                put(row_sem, codes, sem_col is not None)
                i += 1
            continue
        sem, multi = _line_semester(line)
        codes = _codes_in(line, names, leading_only=True) if line else []
        if codes:
            if sem:
                put(sem, codes, True)
            else:
                put(current, codes, False)
        elif line.startswith("#"):  # a heading without a semester ("### Lưu ý") ends the roadmap part
            current = None if multi else sem
        elif re.match(r"^(\*\*[^*]+\*\*:?$|.{0,60}:$)", line) or (sem and len(line) <= 60):
            current = None if multi else (sem or current)  # "Học kỳ 5–8:" sets no semester
        i += 1
    return {"cohort": cohort, "goal": goal,
            "semesters": [{"semester": s, "courses": by_sem[s]} for s in sorted(by_sem)]}


def format_result(res: RoadmapResult) -> str:
    st = res["stats"]
    lines = [f"Khoá {res['cohort']}: {'HỢP LỆ' if res['valid'] else 'KHÔNG HỢP LỆ'} — {st['n_courses']} môn, "
             f"{st['valid_courses']} mã đúng khoá, {st['semester_ok']} đúng học kỳ; tín chỉ theo học kỳ: {st['credits']}"]
    for v in res["violations"]:
        lines.append(f"  [{v['severity']}] {v['code']}: {v['message']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra lộ trình học theo kế hoạch đào tạo JSON.")
    ap.add_argument("--file", help="roadmap JSON file (format in the module docstring)")
    ap.add_argument("--answer", help="file văn bản câu trả lời của chatbot: trích lộ trình rồi kiểm tra")
    ap.add_argument("--cohort", default="2023")
    ap.add_argument("--goal", default=None)
    ap.add_argument("--json", action="store_true", help="in kết quả dạng JSON")
    a = ap.parse_args(argv)
    if a.file:
        with open(a.file, encoding="utf-8") as f:
            roadmap = json.load(f)
    elif a.answer:
        with open(a.answer, encoding="utf-8") as f:
            roadmap = extract_roadmap(f.read(), a.cohort, a.goal)
    else:
        ap.error("cần --file hoặc --answer")
    res = validate_roadmap(roadmap)
    if a.json:
        print(json.dumps({"roadmap": roadmap, "result": res}, ensure_ascii=False, indent=2))
    else:
        if a.answer:
            print("Lộ trình trích được:", json.dumps(roadmap["semesters"], ensure_ascii=False))
        print(format_result(res))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
