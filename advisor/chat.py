"""Nối thuật toán gợi ý vào chatbot: dựng hồ sơ từ hội thoại và đưa lộ trình tính sẵn vào NGỮ CẢNH của RAG.

Eval lộ trình (eval/out/roadmap/roadmap-qwen3_5_4b.summary.json) cho thấy model 4B tự xếp lộ trình từ chunk niên
giám chỉ đủ 22% môn bắt buộc và 33% lộ trình hợp lệ, trong khi advisor/recommend.py tính tất định đạt 100% trên cùng bộ
đề (eval/run_recommender.py). Vì vậy với câu hỏi lộ trình, agent có thể đặt lộ trình tính sẵn làm nguồn [1]; LLM
chỉ cần trình bày lại và trích dẫn.

Bật bằng ADVISOR_IN_CHAT=1 (config.APIConfig.advisor_in_chat, mặc định tắt cho tới khi chạy lại eval.run_roadmap với
cờ này để đo trên LLM thật).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from rag.generation.types import Point

from .mapping import load_mapping
from .profile import StudentProfile, extract_profile, merge_profile
from .recommend import Recommendation, recommend

ROADMAP_REQUEST = re.compile(
    r"lộ trình|nên (?:học|đăng ký|chọn)\s+(?:những\s+|các\s+)?(?:môn|học phần)|chọn môn|môn tự chọn|"
    r"(?:đăng ký|học) (?:những |các )?môn (?:nào|gì)|kỳ (?:tiếp theo|tới|sau) (?:nên|học)|học (?:những )?gì",
    re.I)
PLAN_URLS = {
    "2023": "https://fit.iuh.edu.vn/upload/files/Chuong%20trinh%20khung%20_%202023(1).pdf",
    "2026": "https://ctdt.iuh.edu.vn/",
}


def wants_roadmap(text: str) -> bool:
    """Câu hỏi có đang xin gợi ý chọn môn / lộ trình không."""
    return bool(ROADMAP_REQUEST.search(text))


def profile_from_chat(question: str, history: Sequence[tuple[str, str]] = (), goal: str | None = None,
                      base: StudentProfile | None = None) -> StudentProfile:
    """Gộp hồ sơ từ các câu của sinh viên trong lịch sử (cũ -> mới) rồi câu hiện tại.

    Mục tiêu nghề chọn trên giao diện (goal) dùng khi hội thoại không nhắc nghề nào. Học kỳ cần lập lộ trình chỉ lấy
    từ câu hiện tại (câu cũ hỏi phạm vi khác).
    """
    m = load_mapping()
    prof = base or StudentProfile()
    for role, content in history:
        if role == "human":
            upd = extract_profile(content, m, cohort_hint=prof.cohort)
            prof = merge_profile(prof, upd.model_copy(update={"target_semesters": []}))
    prof = merge_profile(prof, extract_profile(question, m, cohort_hint=prof.cohort,
                                               semester_hint=prof.current_semester))
    if not prof.career_goal and goal and m.find_career(goal):
        prof = merge_profile(prof, {"career_goal": m.find_career(goal)})
    return prof


def recommendation_point(rec: Recommendation) -> Point | None:
    """Lộ trình tính sẵn dưới dạng một chunk NGỮ CẢNH (None nếu chưa xếp được học kỳ nào)."""
    if not rec.semesters or not rec.profile.cohort:
        return None
    m = load_mapping()
    lines = [
        "Lộ trình dưới đây do bộ gợi ý của hệ thống tính từ kế hoạch đào tạo đúng khoá (môn bắt buộc, nhóm tự chọn, "
        "điều kiện học trước / tiên quyết / song hành, giới hạn tín chỉ) và bảng liên kết nghề – kỹ năng – môn học.",
        rec.to_markdown(reasons=True),
    ]
    if rec.career and rec.skill_coverage:
        core = [c["skill_name"] for c in rec.skill_coverage if c["weight"] >= 1.0]
        lines.append(f"Kỹ năng cốt lõi của {m.careers[rec.career].name} theo hồ sơ nghề: {', '.join(core)}.")
    return {
        "title": f"Lộ trình gợi ý khoá {rec.profile.cohort}"
                 + (f" – {m.careers[rec.career].name}" if rec.career else ""),
        "url": PLAN_URLS.get(rec.profile.cohort, ""),
        "category": "curriculum",
        "section_path": ["Bộ gợi ý lộ trình", "Học kỳ " + ", ".join(str(s.semester) for s in rec.semesters)],
        "page_content": "\n\n".join(lines),
        "score": None,
        "doc_id": "advisor-recommendation",
    }


def advisor_context(question: str, history: Sequence[tuple[str, str]] = (), goal: str | None = None
                    ) -> tuple[Point | None, dict[str, Any] | None]:
    """(chunk lộ trình, tóm tắt cho sự kiện SSE) nếu câu hỏi xin lộ trình và hồ sơ đủ khoá + học kỳ; ngược lại (None, None)."""
    if not wants_roadmap(question):
        return None, None
    prof = profile_from_chat(question, history, goal)
    if not prof.cohort or not (prof.current_semester or prof.target_semesters):
        return None, {"profile": prof.model_dump(), "missing": [k for k, v in
                      (("cohort", prof.cohort), ("current_semester", prof.current_semester or prof.target_semesters))
                      if not v]}
    rec = recommend(prof)
    point = recommendation_point(rec)
    return point, {"profile": prof.model_dump(), "roadmap": rec.roadmap(),
                   "valid": (rec.validation or {}).get("valid"), "warnings": rec.warnings}
