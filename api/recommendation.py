"""REST API contract for curriculum based recommendations.

Curriculum identifiers and course facts come from data/structured/*.json. The
recommendation algorithm is supplied by the separate recommendation component.
"""
from __future__ import annotations

from typing import Any, Protocol

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


class StudentProfile(BaseModel):
    completed_course_codes: list[str] = Field(default_factory=list)
    current_semester: int | None = Field(default=None, ge=1, le=20)
    target_role: str | None = None
    max_credits: int | None = Field(default=None, ge=1, le=40)


class RecommendationRequest(BaseModel):
    program_id: str = Field(description="doc_id của chương trình trong data/structured")
    profile: StudentProfile
    question: str | None = None


class CourseRecommendation(BaseModel):
    course_code: str
    name: str
    semester: int
    credits: int
    course_type: str
    rationale: str
    unmet_dependencies: list[str] = Field(default_factory=list)
    source_page: int | None = None


class RecommendationResponse(BaseModel):
    program_id: str
    cohort: str
    recommendations: list[CourseRecommendation]
    rationale: str
    warnings: list[str] = Field(default_factory=list)
    source: dict[str, Any]
    career_source: dict[str, Any] = Field(default_factory=dict)
    ai_used: bool = False


class RecommendationEngine(Protocol):
    async def recommend(self, request: RecommendationRequest) -> RecommendationResponse: ...


router = APIRouter(prefix="/api/v1", tags=["recommendations"])
_engine: RecommendationEngine | None = None


def set_recommendation_engine(engine: RecommendationEngine | None) -> None:
    """Register the recommendation component during application startup."""
    global _engine
    _engine = engine


@router.post("/recommendations/study-plan", response_model=RecommendationResponse)
async def recommend_study_plan(request: RecommendationRequest) -> RecommendationResponse:
    """Recommend courses for a student using the selected source curriculum."""
    if _engine is None:
        raise HTTPException(503, "Recommendation Engine chưa được kết nối")
    try:
        return await _engine.recommend(request)
    except KeyError as exc:
        raise HTTPException(404, f"Không tìm thấy chương trình: {exc.args[0]}") from exc
