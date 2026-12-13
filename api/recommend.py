"""API tư vấn cá nhân hoá: danh sách nghề, phân tích hồ sơ sinh viên, gợi ý lộ trình (advisor/).

  GET  /careers            nghề, kỹ năng (kèm trọng số) và nguồn của bảng mapping
  GET  /careers/{id}       một nghề + các môn liên quan nhất theo khoá (?cohort=2023|2026)
  POST /profile/parse      câu chat -> phần hồ sơ trích được + hồ sơ sau khi gộp + phân tích (GPA, nợ tín chỉ...)
  POST /recommend          hồ sơ (có cấu trúc và/hoặc câu mô tả) -> lộ trình, lý do, độ phủ kỹ năng, kiểm tra

Không cần Ollama/Qdrant; không đăng nhập (dữ liệu hồ sơ không được lưu ở máy chủ).
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ValidationError

from advisor.mapping import load_mapping
from advisor.profile import StudentProfile, analyze_profile, extract_profile, merge_profile
from advisor.recommend import recommend

router = APIRouter(tags=["advisor"])


class ParseRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    profile: StudentProfile | None = None          # hồ sơ đang có (giao diện giữ qua các lượt)


class RecommendRequest(BaseModel):
    profile: StudentProfile | None = None
    text: str | None = Field(default=None, max_length=4000)   # câu mô tả thêm, trích tự động rồi gộp vào profile
    top_n: int = Field(default=10, ge=1, le=50)


def _merge(profile: StudentProfile | None, text: str | None) -> StudentProfile:
    if not text:
        return profile or StudentProfile()
    try:
        return merge_profile(profile, extract_profile(text, cohort_hint=profile.cohort if profile else None))
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False)) from e


@router.get("/careers")
def careers() -> dict[str, Any]:
    m = load_mapping()
    return {"version": m.version, "careers": [
        {"id": c.id, "name": c.name, "summary": c.summary, "tools": list(c.tools),
         "skills": [{"id": s, "name": m.skill_name(s), "weight": w} for s, w in m.skills_for_career(c.id)],
         "sources": m.source_refs(c.id)} for c in m.careers.values()]}


@router.get("/careers/{career}")
def career_detail(career: str, cohort: str = "2023", limit: int = 15) -> dict[str, Any]:
    m = load_mapping()
    cid = m.find_career(career)
    if not cid:
        raise HTTPException(404, "Không có nghề này trong bảng mapping")
    if cohort not in ("2023", "2026"):
        raise HTTPException(422, "cohort phải là 2023 hoặc 2026")
    return {"id": cid, "name": m.careers[cid].name, "cohort": cohort,
            "courses": m.courses_for_career(cid, cohort)[:max(1, min(limit, 60))]}


@router.post("/profile/parse")
def parse_profile(req: ParseRequest) -> dict[str, Any]:
    upd = extract_profile(req.text, cohort_hint=req.profile.cohort if req.profile else None)
    prof = _merge(req.profile, req.text)
    return {"extracted": upd.model_dump(exclude_defaults=True), "analysis": analyze_profile(prof).as_dict()}


@router.post("/recommend")
def recommend_route(req: RecommendRequest) -> dict[str, Any]:
    prof = _merge(req.profile, req.text)
    rec = recommend(prof, top_n=req.top_n)
    return {**rec.as_dict(), "markdown": rec.to_markdown()}
