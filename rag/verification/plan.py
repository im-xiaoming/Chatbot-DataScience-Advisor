"""Đọc kế hoạch đào tạo dạng JSON (data/structured/) của từng khoá: môn, học kỳ, nhóm tự chọn, quan hệ môn.

Khác rag/generation/course_check.py (chỉ đọc bảng Markdown khoá 2023): ở đây đọc thẳng JSON của khoá "2023"
và "2026" (bản 163 tín chỉ), có cả quan hệ học trước / tiên quyết / song hành và nhóm tự chọn.
Plan.catalog() dựng lại CourseCatalog của course_check từ JSON để dùng chung cách kiểm tra cũ cho đúng khoá.

Giới hạn dữ liệu: trường dependencies chỉ ghi các quan hệ có in trong bảng kế hoạch (14-15 quan hệ mỗi khoá);
không có quan hệ nào khác được suy thêm.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from rag.generation.course_check import Course, CourseCatalog

PLAN_FILES = {
    "2023": "data/structured/iuh-khdl-ke-hoach-dao-tao-2023.json",
    "2026": "data/structured/iuh-khdl-ke-hoach-dao-tao-2026-163tc.json",
}
COHORTS = tuple(PLAN_FILES)


@dataclass(frozen=True)
class PlanCourse:
    """Một học phần trong kế hoạch của một khoá."""

    code: str
    name: str
    credits: int
    semester: int
    required: bool
    group: str | None                               # id nhóm tự chọn (None nếu bắt buộc)
    deps: tuple[tuple[str, str], ...] = ()          # (mã môn, prior_course | prerequisite | corequisite)


@dataclass(frozen=True)
class ElectiveGroup:
    """Nhóm tự chọn của một học kỳ: chọn courses_to_select môn, đủ credits_to_complete tín chỉ."""

    id: str
    semester: int
    label: str
    courses_to_select: int
    credits_to_complete: int
    courses: tuple[str, ...] = ()


@dataclass
class Plan:
    """Kế hoạch đào tạo của một khoá."""

    cohort: str
    path: str
    courses: dict[str, PlanCourse]
    groups: dict[str, ElectiveGroup]
    semester_credits: dict[int, int] = field(default_factory=dict)   # planned_credits mỗi học kỳ

    @property
    def last_semester(self) -> int:
        return max(self.semester_credits)

    def required_in(self, semester: int) -> list[str]:
        """Mã các môn bắt buộc của một học kỳ, theo thứ tự trong kế hoạch."""
        return [c.code for c in self.courses.values() if c.semester == semester and c.required]

    def catalog(self) -> CourseCatalog:
        """CourseCatalog (rag/generation/course_check.py) dựng từ JSON của khoá này."""
        return CourseCatalog({c.code: Course(c.code, c.name, c.semester, c.credits, c.required)
                              for c in self.courses.values()})


def load_plan_file(path: str | Path, cohort: str | None = None) -> Plan:
    """Đọc một file JSON kế hoạch đào tạo.

    Raises:
        FileNotFoundError: không có file.
        ValueError: một mã môn xuất hiện ở hai học kỳ (bộ kiểm tra giả định mỗi mã một chỗ).
    """
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    courses: dict[str, PlanCourse] = {}
    groups: dict[str, ElectiveGroup] = {}
    sem_credits: dict[int, int] = {}
    for s in d["semesters"]:
        n = int(s["semester"])
        sem_credits[n] = int(s.get("planned_credits") or 0)
        members: dict[str, list[str]] = {}
        for c in s["courses"]:
            code = c["course_code"]
            if code in courses:
                raise ValueError(f"mã {code} có ở cả học kỳ {courses[code].semester} và {n}")
            gid = c.get("elective_group_id")
            courses[code] = PlanCourse(code, c["name"], int(c["credits"]), n, c["type"] == "required", gid,
                                       tuple((x["course_code"], x["type"]) for x in c.get("dependencies") or []))
            if gid:
                members.setdefault(gid, []).append(code)
        for g in s.get("elective_groups") or []:
            groups[g["id"]] = ElectiveGroup(g["id"], n, g.get("label", ""), int(g["courses_to_select"]),
                                            int(g["credits_to_complete"]), tuple(members.get(g["id"], [])))
    return Plan(cohort or str(d.get("cohort")), str(path), courses, groups, sem_credits)


@lru_cache(maxsize=4)
def load_plan(cohort: str) -> Plan:
    """Kế hoạch của khoá "2023" hoặc "2026" (đọc một lần, dùng lại; đường dẫn tính từ thư mục gốc repo).

    Raises:
        KeyError: khoá không có kế hoạch JSON.
    """
    return load_plan_file(PLAN_FILES[cohort], cohort)


def other_cohort(cohort: str) -> str:
    """Khoá còn lại (2023 <-> 2026)."""
    return next(c for c in COHORTS if c != cohort)
