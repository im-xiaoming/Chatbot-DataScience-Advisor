"""Thuật toán gợi ý (Recommendation): chọn môn và xếp lộ trình cá nhân hoá theo nghề mục tiêu và hồ sơ sinh viên.

Hai bước, đều tất định và giải thích được (không gọi LLM):

1. Chấm điểm môn (score_courses), hybrid giữa lọc theo nội dung (content-based) và luật của chương trình:

       nhu_cau[k]  = trọng_số_nghề[k] x (1 - thành_thạo[k])            khoảng trống kỹ năng k của sinh viên
       liên_quan   = Σ_k nhu_cau[k] x mức_liên_kết(môn, k) x hệ_số_căn_cứ   (chuẩn hoá về 0..1 trên toàn kế hoạch)
       điểm        = 0.55 x liên_quan + 0.20 x được_IUH_gợi_ý + 0.15 x mở_khoá + 0.10 x hợp_năng_lực

   * trọng_số_nghề: nghề mục tiêu x1.0, nghề phụ x0.5, chủ đề sinh viên quan tâm +0.5 (bảng mapping).
   * thành_thạo: từ môn đã đạt (theo điểm) và kỹ năng tự khai (advisor/profile.py).
   * được_IUH_gợi_ý: 1 nếu tài liệu gợi ý liên hệ môn – nghề của IUH nêu đích danh môn cho nghề mục tiêu.
   * mở_khoá: số môn phía sau cần môn này (học trước / tiên quyết / song hành, bắc cầu), chuẩn hoá 0..1.
   * hợp_năng_lực: điểm trung bình (hệ số điểm) các môn đã học có chung kỹ năng; 0.5 khi chưa có dữ liệu.

2. Xếp lộ trình (plan_roadmap) cho các học kỳ cần tư vấn, theo ràng buộc của kế hoạch đào tạo đúng khoá:
   * Môn bắt buộc của học kỳ luôn được xếp (thuật toán không bỏ môn bắt buộc vì điểm thấp).
   * Môn chưa đạt được xếp học lại sớm nhất có thể, ưu tiên môn đang chặn môn khác.
   * Nhóm tự chọn: chọn môn điểm cao nhất cho tới khi đủ courses_to_select môn và credits_to_complete tín chỉ;
     giữ danh sách phương án thay thế.
   * Ràng buộc môn (Quy chế đào tạo tín chỉ 2025): tiên quyết phải đã đạt ở học kỳ trước; học trước chỉ cần đã học ở
     học kỳ trước; song hành học cùng kỳ hoặc trước. Môn không xếp được thì dời sang học kỳ sau, có ghi chú.
   * Tín chỉ mỗi học kỳ chính trong [12, max_credits] (tối đa 30, Điều 6.1.b); vượt thì dời môn học lại trước,
     rồi tới môn bắt buộc có điểm thấp nhất, và cảnh báo.
   Kết quả được kiểm lại bằng rag/verification/roadmap.validate_roadmap (cùng bộ kiểm tra dùng để chấm chatbot).

Dùng:
    rec = recommend(StudentProfile(cohort="2023", current_semester=4, career_goal="Data Analyst"))
    rec.to_markdown()   # bảng lộ trình kèm lý do
    rec.as_dict()       # JSON cho API / giao diện
CLI: uv run python -m advisor.recommend --text "Mình vừa học xong học kỳ 4 khóa 2026, muốn làm Data Engineer"
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from typing import Any

from rag.verification.plan import Plan
from rag.verification.roadmap import validate_roadmap

from .mapping import BASIS_LABEL, Mapping, load_mapping
from .profile import (
    MIN_CREDITS, ProfileReport, StudentProfile, analyze_profile, extract_profile, grade_factor, merge_profile,
)

W_RELEVANCE, W_ENDORSED, W_UNLOCK, W_AFFINITY = 0.55, 0.20, 0.15, 0.10
SECONDARY_FACTOR, INTEREST_BONUS = 0.5, 0.5
DEP_LABEL = {"prior_course": "học trước", "prerequisite": "tiên quyết", "corequisite": "song hành"}
WEIGHT_LABEL = {1.0: "cốt lõi", 0.6: "quan trọng", 0.3: "hữu ích"}


@dataclass
class CourseScore:
    """Điểm của một môn và các thành phần để giải thích."""

    code: str
    name: str
    semester: int
    credits: int
    required: bool
    group: str | None
    score: float
    relevance: float
    endorsed: bool
    unlock: float
    affinity: float
    skills: list[tuple[str, float]] = field(default_factory=list)   # kỹ năng -> phần đóng góp vào liên_quan

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "name": self.name, "semester": self.semester, "credits": self.credits,
                "required": self.required, "group": self.group, "score": round(self.score, 4),
                "components": {"relevance": round(self.relevance, 4), "endorsed_by_iuh": self.endorsed,
                               "unlock": round(self.unlock, 4), "affinity": round(self.affinity, 4)},
                "skills": [{"skill": s, "contribution": v} for s, v in self.skills]}


@dataclass
class PlannedCourse:
    code: str
    name: str
    credits: int
    kind: str                      # required | elective | retake
    score: float
    reasons: list[str]
    deps: list[str] = field(default_factory=list)   # điều kiện học phần dạng chữ, ví dụ "2101436 (học trước)"
    group: str | None = None


@dataclass
class SemesterPlan:
    semester: int
    courses: list[PlannedCourse] = field(default_factory=list)
    alternatives: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # nhóm tự chọn -> phương án khác
    notes: list[str] = field(default_factory=list)

    @property
    def credits(self) -> int:
        return sum(c.credits for c in self.courses)


@dataclass
class Recommendation:
    profile: StudentProfile
    report: ProfileReport
    career: str | None
    semesters: list[SemesterPlan]
    career_fit: list[dict[str, Any]]
    skill_coverage: list[dict[str, Any]]
    self_study: list[dict[str, Any]]
    top_courses: list[CourseScore]
    validation: dict[str, Any] | None
    warnings: list[str]

    # ---------- xuất ----------
    def roadmap(self) -> dict[str, Any]:
        """Lộ trình theo định dạng của rag/verification/roadmap.py."""
        m = load_mapping()
        return {"cohort": self.profile.cohort, "goal": m.careers[self.career].name if self.career else None,
                "semesters": [{"semester": s.semester, "courses": [c.code for c in s.courses]} for s in self.semesters]}

    def as_dict(self) -> dict[str, Any]:
        m = load_mapping()
        return {
            "career": {"id": self.career, "name": m.careers[self.career].name,
                       "sources": m.source_refs(self.career)} if self.career else None,
            "profile": self.report.as_dict(),
            "roadmap": [{"semester": s.semester, "credits": s.credits, "notes": s.notes,
                         "courses": [{"code": c.code, "name": c.name, "credits": c.credits, "kind": c.kind,
                                      "group": c.group, "score": round(c.score, 4), "conditions": c.deps,
                                      "reasons": c.reasons} for c in s.courses],
                         "alternatives": s.alternatives} for s in self.semesters],
            "career_fit": self.career_fit, "skill_coverage": self.skill_coverage, "self_study": self.self_study,
            "top_courses": [c.as_dict() for c in self.top_courses],
            "validation": self.validation, "warnings": self.warnings,
        }

    def to_markdown(self, *, reasons: bool = True) -> str:
        """Lộ trình dạng Markdown tiếng Việt (bảng theo học kỳ như INTENT_RULES["course_plan"] của chatbot)."""
        m = load_mapping()
        out: list[str] = []
        if self.career:
            out.append(f"### Lộ trình gợi ý cho mục tiêu {m.careers[self.career].name} "
                       f"(khoá {self.profile.cohort})")
        elif self.career_fit:
            out.append("### Mức phù hợp với các nghề dữ liệu")
            for f in self.career_fit[:3]:
                out.append(f"- {f['name']}: {round(f['fit'] * 100)}% — kỹ năng khớp: {', '.join(f['matching']) or 'chưa có'}")
        if self.semesters:
            out.append("")
            out.append("| Học kỳ | Mã môn | Tên học phần | Tín chỉ | Điều kiện học phần | Ghi chú |")
            out.append("|---|---|---|---|---|---|")
            for s in self.semesters:
                for c in s.courses:
                    kind = {"required": "Bắt buộc", "elective": f"Tự chọn ({c.group})", "retake": "Học lại"}[c.kind]
                    useful = [r for r in c.reasons if not r.startswith("Môn bắt buộc học kỳ")]
                    note = kind + (": " + " ".join(useful[:2]) if reasons and useful else "")
                    out.append(f"| {s.semester} | {c.code} | {c.name} | {c.credits} | {', '.join(c.deps) or '—'} | {note} |")
            for s in self.semesters:
                extra = [f"Học kỳ {s.semester}: tổng {s.credits} tín chỉ."] + s.notes
                for gid, alts in s.alternatives.items():
                    if alts:
                        extra.append(f"Phương án khác cho {gid}: " + ", ".join(f"{a['code']} {a['name']}" for a in alts))
                out += ["", *[f"- {x}" for x in extra]]
        if self.self_study:
            out += ["", "**Kỹ năng nên bổ sung ngoài chương trình:**"]
            for item in self.self_study:
                out.append(f"- {item['skill_name']}: {item['note']}")
        if self.warnings:
            out += ["", "**Lưu ý:**", *[f"- {w}" for w in self.warnings]]
        out += ["", "_Đây là lộ trình gợi ý, chưa phải lịch đăng ký chính thức; đối chiếu kế hoạch mở lớp và cố vấn học tập._"]
        return "\n".join(out)


# ---------- bước 1: nhu cầu kỹ năng và điểm môn ----------
def skill_needs(report: ProfileReport, m: Mapping, career: str | None) -> tuple[dict[str, float], dict[str, float]]:
    """(trọng số kỹ năng mục tiêu, nhu cầu = trọng số x (1 - thành thạo))."""
    p = report.profile
    weights: dict[str, float] = {}
    if career:
        for s, w in m.careers[career].skills.items():
            weights[s] = max(weights.get(s, 0.0), w)
    for g in p.secondary_goals:
        if g != career:
            for s, w in m.careers[g].skills.items():
                weights[s] = max(weights.get(s, 0.0), w * SECONDARY_FACTOR)
    for s in p.interests:
        weights[s] = min(1.0, weights.get(s, 0.0) + INTEREST_BONUS)
    if not weights:   # chưa có mục tiêu: coi mọi kỹ năng như nhau để vẫn xếp được môn tự chọn
        weights = {s: 0.5 for s in m.skills}
    needs = {s: w * (1 - report.mastery.get(s, 0.0)) for s, w in weights.items()}
    return weights, needs


def _descendants(plan: Plan) -> dict[str, set[str]]:
    """Mã môn -> mọi môn phía sau cần nó (bắc cầu)."""
    children: dict[str, set[str]] = {}
    for code, pc in plan.courses.items():
        for dep, _ in pc.deps:
            children.setdefault(dep, set()).add(code)
    memo: dict[str, set[str]] = {}

    def walk(c: str, seen: frozenset[str] = frozenset()) -> set[str]:
        if c in memo:
            return memo[c]
        out: set[str] = set()
        for ch in children.get(c, ()):
            if ch not in seen:
                out |= {ch} | walk(ch, seen | {c})
        memo[c] = out
        return out
    return {c: walk(c) for c in plan.courses}


def score_courses(report: ProfileReport, m: Mapping, career: str | None) -> dict[str, CourseScore]:
    """Điểm mọi môn trong kế hoạch của khoá (xem công thức ở đầu file)."""
    plan = report.plan
    if plan is None:
        return {}
    _, needs = skill_needs(report, m, career)
    desc = _descendants(plan)
    max_unlock = max((len(v) for v in desc.values()), default=0) or 1
    raw = {code: m.course_relevance(code, needs) for code in plan.courses}
    max_rel = max((r for r, _ in raw.values()), default=0.0) or 1.0
    # hợp năng lực: hệ số điểm trung bình của các môn đã đạt có chung kỹ năng
    skill_grades: dict[str, list[float]] = {}
    for code, res in report.results.items():
        if res.passed and code in m.courses and res.score10 is not None:
            for link in m.courses[code].links:
                skill_grades.setdefault(link.skill, []).append(grade_factor(res))
    out: dict[str, CourseScore] = {}
    for code, pc in plan.courses.items():
        rel, parts = raw[code]
        info = m.courses.get(code)
        endorsed = bool(career and info and career in info.recommended_for)
        unlock = len(desc[code]) / max_unlock
        gs = [g for l in (info.links if info else ()) for g in skill_grades.get(l.skill, [])]
        affinity = sum(gs) / len(gs) if gs else 0.5
        rel_n = rel / max_rel
        score = W_RELEVANCE * rel_n + W_ENDORSED * endorsed + W_UNLOCK * unlock + W_AFFINITY * affinity
        out[code] = CourseScore(code, pc.name, pc.semester, pc.credits, pc.required, pc.group, round(score, 4),
                                round(rel_n, 4), endorsed, round(unlock, 4), round(affinity, 4), parts)
    return out


def career_fit(report: ProfileReport, m: Mapping) -> list[dict[str, Any]]:
    """Mức phù hợp với từng nghề: Σ trọng_số x (0.6 x thành_thạo + 0.4 x quan_tâm) / Σ trọng_số."""
    p = report.profile
    rows: list[dict[str, Any]] = []
    for cid, c in m.careers.items():
        total = sum(c.skills.values())
        val = sum(w * (0.6 * report.mastery.get(s, 0.0) + 0.4 * (s in p.interests)) for s, w in c.skills.items())
        matching = [m.skill_name(s) for s, w in sorted(c.skills.items(), key=lambda kv: -kv[1])
                    if report.mastery.get(s, 0) >= 0.3 or s in p.interests]
        rows.append({"career": cid, "name": c.name, "fit": round(val / total, 4), "matching": matching,
                     "summary": c.summary})
    if p.secondary_goals:   # còn phân vân giữa vài nghề: các nghề đó đứng đầu
        rows.sort(key=lambda r: (r["career"] not in p.secondary_goals, -r["fit"], r["name"]))
    else:
        rows.sort(key=lambda r: (-r["fit"], r["name"]))
    return rows


# ---------- bước 2: xếp lộ trình ----------
def _skill_reason(cs: CourseScore, m: Mapping, career: str | None, weights: dict[str, float]) -> str | None:
    if not cs.skills:
        return None
    info = m.courses.get(cs.code)
    bits = []
    for sid, _ in cs.skills[:2]:
        w = weights.get(sid, 0.0)
        label = WEIGHT_LABEL.get(round(w, 1), "liên quan")
        link = next((l for l in info.links if l.skill == sid), None) if info else None
        basis = f"; {BASIS_LABEL[link.basis]}" if link else ""
        who = f" của {m.careers[career].name}" if career else ""
        bits.append(f"{m.skill_name(sid)} (kỹ năng {label}{who}{basis})")
    return "Rèn " + "; ".join(bits) + "."


def plan_roadmap(report: ProfileReport, scores: dict[str, CourseScore], m: Mapping, career: str | None,
                 semesters: list[int]) -> tuple[list[SemesterPlan], list[str]]:
    """Xếp môn cho từng học kỳ trong `semesters` (giữ thứ tự tăng dần). Trả (các học kỳ, cảnh báo)."""
    plan = report.plan
    assert plan is not None
    p = report.profile
    weights, _ = skill_needs(report, m, career)
    warnings: list[str] = []
    passed = set(report.passed) - report.failed
    attended = set(report.attended)
    satisfied = set(report.satisfied_groups)
    placed_at: dict[str, int] = {}
    carry: list[tuple[str, str]] = [(c, "retake") for c in sorted(report.failed, key=lambda c: plan.courses[c].semester)]
    desc = _descendants(plan)
    out: list[SemesterPlan] = []

    def dep_problem(code: str, sem: int) -> str | None:
        """Lý do chưa học được môn ở học kỳ sem (None = học được)."""
        for dep, kind in plan.courses[code].deps:
            before = placed_at.get(dep, 99) < sem
            if kind == "prerequisite" and not (dep in passed or before):
                return f"cần đạt môn tiên quyết {dep} {plan.courses[dep].name}" if dep in plan.courses else f"cần đạt {dep}"
            if kind == "prior_course" and not (dep in attended or before):
                return f"cần học trước môn {dep} {plan.courses[dep].name}" if dep in plan.courses else f"cần học trước {dep}"
            if kind == "corequisite" and not (dep in attended or placed_at.get(dep, 99) <= sem):
                return f"cần học song hành môn {dep}"
        return None

    def dep_text(code: str) -> list[str]:
        return [f"{d} ({DEP_LABEL.get(k, k)})" for d, k in plan.courses[code].deps]

    for sem in sorted(set(semesters)):
        sp = SemesterPlan(sem)
        chosen: list[PlannedCourse] = []

        def add(code: str, kind: str, reasons: list[str]) -> bool:
            prob = dep_problem(code, sem)
            if prob:
                return False
            cs = scores[code]
            chosen.append(PlannedCourse(code, cs.name, cs.credits, kind, cs.score, reasons, dep_text(code), cs.group))
            placed_at[code] = sem
            return True

        # 1) học lại / môn dời từ học kỳ trước: môn đang chặn nhiều môn khác lên trước
        still: list[tuple[str, str]] = []
        for code, why in sorted(carry, key=lambda x: -len(desc[x[0]])):
            if code in placed_at or code in passed:
                continue
            reasons = (["Học lại vì chưa đạt (Quy chế: môn bắt buộc bị F phải học lại cho tới khi đạt)."]
                       if why == "retake" else [f"Dời từ học kỳ {plan.courses[code].semester}: {why}."])
            if desc[code]:
                reasons.append("Là điều kiện của " + ", ".join(sorted(scores[c].name for c in desc[code])[:3]) + ".")
            if not add(code, "retake" if why == "retake" else "required", reasons):
                still.append((code, why))
        carry = still

        # 2) môn bắt buộc của học kỳ
        for code in plan.required_in(sem):
            if code in passed or code in placed_at:
                continue
            cs = scores[code]
            reasons = [f"Môn bắt buộc học kỳ {sem} của kế hoạch khoá {p.cohort}."]
            if (r := _skill_reason(cs, m, career, weights)):
                reasons.append(r)
            if cs.endorsed and career:
                reasons.append(f"Tài liệu gợi ý của IUH nêu môn này cho {m.careers[career].name}.")
            if desc[code]:
                reasons.append("Là điều kiện của " + ", ".join(sorted(scores[c].name for c in desc[code])[:3]) + ".")
            if not add(code, "required", reasons):
                prob = dep_problem(code, sem)
                sp.notes.append(f"Chưa xếp {code} {cs.name}: {prob}; dời sang học kỳ sau.")
                carry.append((code, prob or "chưa đủ điều kiện"))

        # 3) nhóm tự chọn
        for gid, g in plan.groups.items():
            if g.semester != sem or gid in satisfied:
                continue
            ranked = sorted((c for c in g.courses if c not in passed),
                            key=lambda c: (c in report.failed, -scores[c].score, c))
            picked: list[str] = []
            for code in ranked:
                if len(picked) >= g.courses_to_select and sum(scores[c].credits for c in picked) >= g.credits_to_complete:
                    break
                cs = scores[code]
                head = f"Tự chọn {gid} (chọn {g.courses_to_select} môn, {g.credits_to_complete} tín chỉ): "
                reasons = [head + (f"phù hợp nhất với mục tiêu trong nhóm (điểm {cs.score:.2f})." if cs.relevance > 0
                                   else "không môn nào trong nhóm liên quan trực tiếp tới mục tiêu theo bảng mapping; "
                                        "chọn theo sở thích cá nhân, đây chỉ là gợi ý mặc định.")]
                if (r := _skill_reason(cs, m, career, weights)):
                    reasons.append(r)
                if cs.endorsed and career:
                    reasons.append(f"Tài liệu gợi ý của IUH nêu môn này cho {m.careers[career].name}.")
                if add(code, "elective", reasons):
                    picked.append(code)
            if len(picked) < g.courses_to_select:
                sp.notes.append(f"Nhóm {gid} chưa chọn đủ môn do điều kiện học phần.")
            sp.alternatives[gid] = [{"code": c, "name": scores[c].name, "score": scores[c].score}
                                    for c in ranked if c not in picked and dep_problem(c, sem) is None][:3]
            satisfied.add(gid)

        # 4) tín chỉ
        limit = p.max_credits
        total = sum(c.credits for c in chosen)
        if total > limit:
            # dời môn không chặn môn nào phía sau và có điểm thấp trước; môn học lại đang chặn môn khác giữ lại
            order = sorted((c for c in chosen if c.kind != "elective"),
                           key=lambda c: (bool(desc[c.code]), c.score, c.code))
            for c in order:
                if total <= limit:
                    break
                if any(placed_at.get(x) == sem for x in desc[c.code]):
                    continue   # đang là điều kiện của môn khác cùng kỳ: giữ lại
                chosen.remove(c)
                del placed_at[c.code]
                total -= c.credits
                carry.append((c.code, "retake" if c.kind == "retake" else f"vượt giới hạn {limit} tín chỉ"))
                sp.notes.append(f"Dời {c.code} {c.name} sang học kỳ sau để không vượt {limit} tín chỉ.")
            if total > limit:
                warnings.append(f"Học kỳ {sem} có {total} tín chỉ, vượt giới hạn {limit}.")
        if total < MIN_CREDITS and sem != plan.last_semester and chosen:
            sp.notes.append(f"Học kỳ {sem} chỉ có {total} tín chỉ, dưới mức tối thiểu {MIN_CREDITS} (Điều 6.1.b): "
                            "nên đăng ký thêm môn học lại hoặc môn của học kỳ sau nếu đủ điều kiện.")
        for c in chosen:
            attended.add(c.code)
            passed.add(c.code)   # giả định học đạt để xét các học kỳ sau
        sp.courses = sorted(chosen, key=lambda c: ({"retake": 0, "required": 1, "elective": 2}[c.kind], c.code))
        out.append(sp)

    for code, why in carry:
        if code not in placed_at:
            warnings.append(f"Chưa xếp được {code} {plan.courses[code].name} trong các học kỳ được hỏi ({why}).")
    return out, warnings


def coverage(report: ProfileReport, m: Mapping, career: str, semesters: list[SemesterPlan]) -> list[dict[str, Any]]:
    """Mức thành thạo từng kỹ năng của nghề: hiện tại, sau lộ trình được hỏi, và sau toàn bộ chương trình."""
    plan = report.plan
    assert plan is not None
    planned = {c.code for s in semesters for c in s.courses}
    remaining = {c for c, pc in plan.courses.items() if pc.required and c not in report.passed}

    def mastery_with(extra: set[str]) -> dict[str, float]:
        remain = {s: 1 - v for s, v in report.mastery.items()}
        for code in extra:
            for link in (m.courses[code].links if code in m.courses else ()):
                remain[link.skill] = remain.get(link.skill, 1.0) * (1 - link.weight * 0.75)
        return {s: 1 - r for s, r in remain.items()}

    after = mastery_with(planned)
    full = mastery_with(planned | remaining)
    rows = []
    for sid, w in m.skills_for_career(career):
        rows.append({"skill": sid, "skill_name": m.skill_name(sid), "weight": w,
                     "now": round(report.mastery.get(sid, 0.0), 3), "after": round(after.get(sid, 0.0), 3),
                     "end_of_program": round(full.get(sid, 0.0), 3),
                     "courses": [c.code for s in semesters for c in s.courses
                                 if c.code in m.courses and any(l.skill == sid for l in m.courses[c.code].links)]})
    return rows


def self_study(report: ProfileReport, m: Mapping, career: str, cov: list[dict[str, Any]],
               planned: set[str]) -> list[dict[str, Any]]:
    """Kỹ năng quan trọng của nghề mà môn bắt buộc chưa phủ đủ (kèm môn tự chọn còn chọn được), và công cụ trong
    tin tuyển dụng mẫu nên tự thực hành."""
    plan = report.plan
    assert plan is not None
    c = m.careers[career]
    start = report.profile.current_semester or 1
    out = []
    for row in cov:
        if row["weight"] < 0.6 or row["end_of_program"] >= 0.5:
            continue
        electives = [code for code, pc in plan.courses.items()
                     if not pc.required and pc.semester >= start and code not in planned and code not in report.passed
                     and code in m.courses and any(l.skill == row["skill"] and l.strength >= 1.0
                                                   for l in m.courses[code].links)]
        note = "môn bắt buộc chưa rèn đủ kỹ năng này (theo bảng mapping)"
        earlier = [code for code, pc in plan.courses.items()
                   if not pc.required and pc.semester < start and pc.group in report.satisfied_groups
                   and code not in report.passed and code in m.courses
                   and any(l.skill == row["skill"] and l.strength >= 1.0 for l in m.courses[code].links)]
        if electives:
            note += "; có thể chọn tự chọn " + ", ".join(
                f"{e} {plan.courses[e].name} (HK{plan.courses[e].semester})" for e in electives)
        elif earlier:
            note += ("; nếu ở học kỳ trước bạn chưa chọn " + ", ".join(
                f"{e} {plan.courses[e].name} (tự chọn HK{plan.courses[e].semester})" for e in earlier)
                + " thì nên tự học bù")
        else:
            note += "; nên tự học qua khoá ngắn hạn hoặc dự án cá nhân"
        out.append({"skill": row["skill"], "skill_name": row["skill_name"], "electives": electives, "note": note + "."})
    tools = [t for t in c.tools if t.lower() not in {"sql", "python", "pandas", "excel", "scikit-learn"}]
    if tools:
        out.append({"skill": None, "skill_name": "Công cụ trong tin tuyển dụng mẫu", "electives": [],
                    "tools": tools, "note": f"{', '.join(tools)}: nên tự thực hành qua dự án cá nhân "
                                            f"(nguồn: hồ sơ nghề {c.name}); chương trình không có môn riêng cho công cụ."})
    return out


# ---------- hàm chính ----------
def recommend(profile: StudentProfile, *, mapping: Mapping | None = None, top_n: int = 10) -> Recommendation:
    """Phân tích hồ sơ, chấm điểm môn, xếp lộ trình, đối chiếu kỹ năng và kiểm tra lộ trình."""
    m = mapping or load_mapping()
    rep = analyze_profile(profile, m)
    warnings = list(rep.warnings)
    career = profile.career_goal
    fit = career_fit(rep, m)
    if rep.plan is None:
        warnings.append("Cần biết khoá tuyển sinh (2023 hoặc 2026) để xếp lộ trình theo đúng kế hoạch đào tạo.")
        return Recommendation(profile, rep, career, [], fit, [], [], [], None, warnings)
    scores = score_courses(rep, m, career)
    if profile.target_semesters:
        start = min(profile.current_semester or min(profile.target_semesters), min(profile.target_semesters))
        sems = list(range(start, max(profile.target_semesters) + 1))
    elif profile.current_semester:
        sems = list(range(profile.current_semester, rep.plan.last_semester + 1))
    else:
        sems = []
        warnings.append("Cần biết học kỳ hiện tại để xếp lộ trình; dưới đây chỉ có danh sách môn phù hợp nhất.")
    plans, w2 = plan_roadmap(rep, scores, m, career, sems) if sems else ([], [])
    warnings += w2
    if profile.target_semesters:   # học kỳ trung gian chỉ dùng để mô phỏng, không trả ra
        plans = [s for s in plans if s.semester in profile.target_semesters]
    cov = coverage(rep, m, career, plans) if career else []
    study = self_study(rep, m, career, cov, {c.code for sp in plans for c in sp.courses}) if career else []
    top = sorted((s for s in scores.values() if s.code not in rep.passed and s.relevance > 0),
                 key=lambda s: (-s.score, s.semester))[:top_n]
    validation = None
    if plans:
        rm = {"cohort": profile.cohort, "goal": m.careers[career].name if career else None,
              "semesters": [{"semester": s.semester, "courses": [c.code for c in s.courses]} for s in plans]}
        validation = dict(validate_roadmap(rm))
    return Recommendation(profile, rep, career, plans, fit, cov, study, top, validation, warnings)


def recommend_from_text(text: str, profile: StudentProfile | None = None) -> Recommendation:
    """Trích hồ sơ từ câu chat, gộp với hồ sơ đang có, rồi gợi ý."""
    return recommend(merge_profile(profile, extract_profile(text, cohort_hint=profile.cohort if profile else None)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gợi ý lộ trình học theo nghề mục tiêu và hồ sơ sinh viên.")
    ap.add_argument("--text", help="Câu mô tả bằng tiếng Việt (trích hồ sơ tự động)")
    ap.add_argument("--cohort")
    ap.add_argument("--semester", type=int, help="Học kỳ sắp học")
    ap.add_argument("--targets", help="Học kỳ cần lập lộ trình, ví dụ 5,6")
    ap.add_argument("--goal")
    ap.add_argument("--completed", default="", help="Mã môn đã đạt, cách nhau dấu phẩy")
    ap.add_argument("--failed", default="", help="Mã môn chưa đạt")
    ap.add_argument("--max-credits", type=int, default=30)
    ap.add_argument("--json", action="store_true", help="In JSON thay vì Markdown")
    a = ap.parse_args(argv)
    base = StudentProfile(cohort=a.cohort, current_semester=a.semester, career_goal=a.goal,
                          target_semesters=[int(x) for x in a.targets.split(",")] if a.targets else [],
                          completed=[x for x in a.completed.split(",") if x],
                          failed=[x for x in a.failed.split(",") if x], max_credits=a.max_credits)
    rec = recommend_from_text(a.text, base) if a.text else recommend(base)
    if hasattr(sys.stdout, "reconfigure"):   # Windows PowerShell: in tiếng Việt không lỗi mã hoá
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(rec.as_dict(), ensure_ascii=False, indent=2) if a.json else rec.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
