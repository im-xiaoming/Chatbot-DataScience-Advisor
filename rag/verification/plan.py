"""Load the per-cohort curriculum JSON (data/structured/): courses, semesters, elective groups, dependencies.

dependencies holds only the relations printed in the plan tables; nothing is inferred.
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
    code: str
    name: str
    credits: int
    semester: int
    required: bool
    group: str | None                               # elective group id, None if required
    deps: tuple[tuple[str, str], ...] = ()          # (code, prior_course | prerequisite | corequisite)


@dataclass(frozen=True)
class ElectiveGroup:
    """Pick courses_to_select courses totalling credits_to_complete credits."""

    id: str
    semester: int
    label: str
    courses_to_select: int
    credits_to_complete: int
    courses: tuple[str, ...] = ()


@dataclass
class Plan:
    cohort: str
    path: str
    courses: dict[str, PlanCourse]
    groups: dict[str, ElectiveGroup]
    semester_credits: dict[int, int] = field(default_factory=dict)   # planned credits per semester

    @property
    def last_semester(self) -> int:
        return max(self.semester_credits)

    def required_in(self, semester: int) -> list[str]:
        """Required course codes of a semester, in plan order."""
        return [c.code for c in self.courses.values() if c.semester == semester and c.required]

    def catalog(self) -> CourseCatalog:
        """This plan as a legacy CourseCatalog."""
        return CourseCatalog({c.code: Course(c.code, c.name, c.semester, c.credits, c.required)
                              for c in self.courses.values()})


def load_plan_file(path: str | Path, cohort: str | None = None) -> Plan:
    """Raises ValueError if a code appears in two semesters (checks assume one place per code)."""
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
    """Cached plan for "2023" or "2026" (path relative to repo root). Raises KeyError for other cohorts."""
    return load_plan_file(PLAN_FILES[cohort], cohort)


def other_cohort(cohort: str) -> str:
    return next(c for c in COHORTS if c != cohort)
