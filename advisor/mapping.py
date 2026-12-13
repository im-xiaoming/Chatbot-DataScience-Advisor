"""Bảng liên kết nghề nghiệp – kỹ năng – học phần (data/structured/career_skill_course_map.json).

Ba lớp dữ liệu và cách nối:

    nghề (careers) --trọng số kỹ năng 0.3/0.6/1.0--> kỹ năng (skills) <--mức 0.5/1.0, căn cứ--  học phần (courses)

  * Kỹ năng của nghề lấy từ hồ sơ nghề và tin tuyển dụng mẫu (data/normalized/career_role/), nguồn ghi ở "sources".
  * Mỗi liên kết môn – kỹ năng ghi căn cứ: "iuh_goi_y" (có trong tài liệu gợi ý của IUH) hoặc "ten_mon" (suy từ tên
    môn, cần đề cương để xác nhận). Thuật toán gợi ý nhân điểm theo BASIS_FACTOR để ưu tiên liên kết có căn cứ chính
    thức, và câu giải thích nói rõ căn cứ để chatbot không khẳng định quá mức.
  * Học phần được lọc theo kế hoạch đào tạo đúng khoá (rag/verification/plan.py), nên một mã chỉ có ở khoá 2026
    không bao giờ được gợi ý cho sinh viên khoá 2023.

Dùng:
    m = load_mapping()
    m.find_career("muốn làm DA")                    # -> "data_analyst"
    m.courses_for_career("data_engineer", "2026")   # môn liên quan nhất, kèm điểm và kỹ năng đóng góp
    m.check_integrity()                             # [] nếu bảng khớp kế hoạch đào tạo
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from rag.verification.plan import COHORTS, load_plan

MAP_FILE = Path(__file__).resolve().parents[1] / "data" / "structured" / "career_skill_course_map.json"
BASIS_FACTOR = {"iuh_goi_y": 1.0, "ten_mon": 0.8}
BASIS_LABEL = {"iuh_goi_y": "theo gợi ý liên hệ môn học – nghề của IUH",
               "ten_mon": "suy từ tên học phần, cần đề cương môn để xác nhận"}


def norm(text: str) -> str:
    """Chữ thường, Unicode NFC, gộp khoảng trắng: dùng để so khớp tên và bí danh."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def find_alias(alias: str, text: str) -> int:
    """Vị trí đầu tiên của bí danh trong text như một cụm từ trọn vẹn, -1 nếu không có.

    Bí danh ngắn (<= 3 chữ cái ASCII, như "DA", "DE") phải viết hoa nguyên văn, để "de" trong câu không dấu hay "da"
    trong "da dạng" không bị hiểu thành tên nghề. Bí danh khác so không phân biệt hoa thường, sau khi chuẩn hoá NFC.
    """
    if len(alias) <= 3 and alias.isascii() and alias.isalpha():
        m = re.search(rf"(?<!\w){re.escape(alias.upper())}(?!\w)", unicodedata.normalize("NFC", text))
    else:
        m = re.search(rf"(?<!\w){re.escape(norm(alias))}(?!\w)", norm(text))
    return m.start() if m else -1


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Career:
    id: str
    name: str
    aliases: tuple[str, ...]
    summary: str
    skills: dict[str, float]          # kỹ năng -> trọng số (1.0 cốt lõi, 0.6 quan trọng, 0.3 hữu ích)
    tools: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class CourseLink:
    """Liên kết một học phần với một kỹ năng."""

    skill: str
    strength: float                   # 1.0 môn tập trung vào kỹ năng, 0.5 đóng góp một phần
    basis: str                        # iuh_goi_y | ten_mon

    @property
    def weight(self) -> float:
        return self.strength * BASIS_FACTOR[self.basis]


@dataclass(frozen=True)
class CourseInfo:
    code: str
    name: str
    links: tuple[CourseLink, ...]
    recommended_for: tuple[str, ...] = ()   # nghề mà tài liệu gợi ý của IUH nêu đích danh


@dataclass
class Mapping:
    """Toàn bộ bảng liên kết, tra cứu theo nghề / kỹ năng / môn."""

    skills: dict[str, Skill]
    careers: dict[str, Career]
    courses: dict[str, CourseInfo]
    sources: dict[str, dict[str, str]] = field(default_factory=dict)
    version: str = ""

    # ---------- tra cứu tên ----------
    def find_career(self, text: str | None) -> str | None:
        """Id nghề nhắc tới trong text (id, tên hoặc bí danh); bí danh dài nhất thắng. None nếu không thấy."""
        if not text:
            return None
        if text in self.careers:
            return text
        hits = self.find_careers(text)
        return hits[0] if hits else None

    def find_careers(self, text: str) -> list[str]:
        """Mọi nghề được nhắc tới trong text, theo thứ tự xuất hiện."""
        found: dict[str, tuple[int, int]] = {}
        for cid, c in self.careers.items():
            hits = [(pos, -len(a)) for a in {c.name, *c.aliases} if (pos := find_alias(a, text)) >= 0]
            if hits:
                found[cid] = min(hits)
        return sorted(found, key=found.__getitem__)

    def find_skills(self, text: str) -> list[str]:
        """Các kỹ năng (theo tên hoặc bí danh, kể cả tên công cụ như SQL, Power BI) nhắc tới trong text."""
        return [sid for sid, s in self.skills.items() if any(find_alias(a, text) >= 0 for a in (s.name, *s.aliases))]

    # ---------- tra cứu quan hệ ----------
    def skills_for_career(self, career: str) -> list[tuple[str, float]]:
        """(kỹ năng, trọng số) của một nghề, trọng số giảm dần."""
        return sorted(self.careers[career].skills.items(), key=lambda kv: (-kv[1], kv[0]))

    def courses_for_skill(self, skill: str, cohort: str | None = None) -> list[tuple[str, CourseLink]]:
        """(mã môn, liên kết) của các môn rèn kỹ năng; lọc theo kế hoạch của khoá nếu có cohort."""
        allowed = set(load_plan(cohort).courses) if cohort else None
        out = [(code, link) for code, info in self.courses.items() for link in info.links
               if link.skill == skill and (allowed is None or code in allowed)]
        return sorted(out, key=lambda x: (-x[1].weight, x[0]))

    def careers_for_course(self, code: str) -> list[tuple[str, float]]:
        """Mức liên quan của một môn với từng nghề: tổng (trọng số kỹ năng của nghề x mức liên kết x căn cứ)."""
        info = self.courses.get(code)
        if not info:
            return []
        scores = {cid: sum(c.skills.get(l.skill, 0.0) * l.weight for l in info.links)
                  for cid, c in self.careers.items()}
        return sorted(((k, round(v, 4)) for k, v in scores.items() if v > 0), key=lambda kv: (-kv[1], kv[0]))

    def course_relevance(self, code: str, skill_weights: dict[str, float]) -> tuple[float, list[tuple[str, float]]]:
        """Điểm liên quan của một môn với một vector trọng số kỹ năng, kèm phần đóng góp của từng kỹ năng."""
        info = self.courses.get(code)
        if not info:
            return 0.0, []
        parts = [(l.skill, skill_weights.get(l.skill, 0.0) * l.weight) for l in info.links]
        parts = [(s, round(v, 4)) for s, v in parts if v > 0]
        return round(sum(v for _, v in parts), 4), sorted(parts, key=lambda kv: -kv[1])

    def courses_for_career(self, career: str, cohort: str) -> list[dict[str, Any]]:
        """Môn trong kế hoạch của khoá, xếp theo mức liên quan với nghề (bỏ môn không liên quan)."""
        plan = load_plan(cohort)
        weights = self.careers[career].skills
        rows = []
        for code, pc in plan.courses.items():
            score, parts = self.course_relevance(code, weights)
            if score <= 0:
                continue
            rows.append({"code": code, "name": pc.name, "semester": pc.semester, "required": pc.required,
                         "group": pc.group, "score": score, "skills": parts,
                         "recommended_by_iuh": career in self.courses[code].recommended_for})
        return sorted(rows, key=lambda r: (-r["score"], r["semester"], r["code"]))

    def skill_name(self, sid: str) -> str:
        return self.skills[sid].name if sid in self.skills else sid

    def source_refs(self, career: str) -> list[dict[str, str]]:
        """Tiêu đề + URL các nguồn của một nghề (để hiển thị hoặc trích dẫn)."""
        return [self.sources[s] for s in self.careers[career].sources if s in self.sources]

    # ---------- kiểm tra ----------
    def check_integrity(self) -> list[str]:
        """Lỗi của bảng: kỹ năng/căn cứ/nghề không tồn tại, mã môn không có trong kế hoạch khoá nào, tên môn lệch
        kế hoạch, kỹ năng của nghề không có môn nào rèn. Rỗng là hợp lệ."""
        errors: list[str] = []
        plans = {c: load_plan(c) for c in COHORTS}
        for cid, c in self.careers.items():
            for s in c.skills:
                if s not in self.skills:
                    errors.append(f"nghề {cid}: kỹ năng {s} không có trong skills")
            for s in c.sources:
                if s not in self.sources:
                    errors.append(f"nghề {cid}: nguồn {s} không có trong sources")
        for code, info in self.courses.items():
            in_plans = [p for p in plans.values() if code in p.courses]
            if not in_plans:
                errors.append(f"môn {code}: không có trong kế hoạch khoá nào")
            elif all(norm(p.courses[code].name) != norm(info.name) for p in in_plans):
                errors.append(f"môn {code}: tên '{info.name}' khác kế hoạch '{in_plans[0].courses[code].name}'")
            for l in info.links:
                if l.skill not in self.skills:
                    errors.append(f"môn {code}: kỹ năng {l.skill} không có trong skills")
                if l.basis not in BASIS_FACTOR:
                    errors.append(f"môn {code}: căn cứ {l.basis} không hợp lệ")
            for cid in info.recommended_for:
                if cid not in self.careers:
                    errors.append(f"môn {code}: nghề {cid} không có trong careers")
        covered = {l.skill for info in self.courses.values() for l in info.links}
        for cid, c in self.careers.items():
            for s, w in c.skills.items():
                if w >= 0.6 and s not in covered:
                    errors.append(f"nghề {cid}: kỹ năng {s} (trọng số {w}) không có môn nào rèn")
        return errors


def parse_mapping(data: dict[str, Any]) -> Mapping:
    skills = {sid: Skill(sid, s["name"], tuple(s.get("aliases") or ())) for sid, s in data["skills"].items()}
    careers = {cid: Career(cid, c["name"], tuple(c.get("aliases") or ()), c.get("summary", ""),
                           {k: float(v) for k, v in c["skills"].items()}, tuple(c.get("tools") or ()),
                           tuple(c.get("sources") or ()))
               for cid, c in data["careers"].items()}
    courses = {code: CourseInfo(code, c["name"],
                                tuple(CourseLink(s, float(v[0]), str(v[1])) for s, v in c["skills"].items()),
                                tuple(c.get("recommended_for") or ()))
               for code, c in data["courses"].items()}
    return Mapping(skills, careers, courses, data.get("sources") or {}, str(data.get("version", "")))


@lru_cache(maxsize=2)
def load_mapping(path: str | None = None) -> Mapping:
    """Đọc bảng liên kết (mặc định data/structured/career_skill_course_map.json), cache theo đường dẫn."""
    return parse_mapping(json.loads(Path(path or MAP_FILE).read_text(encoding="utf-8")))
