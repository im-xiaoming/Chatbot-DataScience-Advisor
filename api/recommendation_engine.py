"""Curriculum-safe course recommendations with an optional AI ranking step.

The structured curriculum remains authoritative for course codes, semesters,
credits, prerequisites and elective-group requirements. The LLM may rank only
the eligible elective candidates and provide a short selection summary.
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel

from api.recommendation import (
    CourseRecommendation,
    RecommendationRequest,
    RecommendationResponse,
)

logger = logging.getLogger(__name__)


class _AIStudyPlanSelection(BaseModel):
    summary: str
    elective_rankings: dict[str, list[str]]


class CurriculumRecommendationEngine:
    def __init__(
        self,
        data_dir: Path | None = None,
        llm: Any | None = None,
        career_data_dir: Path | None = None,
    ) -> None:
        self.data_dir = data_dir or Path("data/structured")
        self.career_data_dir = career_data_dir or Path("data/normalized/career_role")
        self.llm = llm
        self.programs: dict[str, dict[str, Any]] = {}
        for path in sorted(self.data_dir.glob("*.json")):
            program = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(program, dict) and "doc_id" in program and "semesters" in program:
                self.programs[program["doc_id"]] = program

    async def recommend(self, request: RecommendationRequest) -> RecommendationResponse:
        program = self.programs.get(request.program_id)
        if program is None:
            raise KeyError(request.program_id)

        completed = set(request.profile.completed_course_codes)
        all_semesters = sorted(program["semesters"], key=lambda row: row["semester"])
        target_semester = request.profile.current_semester
        if target_semester is None:
            target_semester = next((
                row["semester"] for row in all_semesters
                if any(course["course_code"] not in completed for course in row["courses"]
                       if course.get("type") == "required")
            ), None)
        if target_semester is None:
            return RecommendationResponse(
                program_id=program["doc_id"], cohort=str(program["cohort"]),
                recommendations=[],
                rationale="Không còn học phần bắt buộc chưa hoàn thành trong chương trình.",
                warnings=[], source=self._source(program),
            )

        semester = next((row for row in all_semesters if row["semester"] == target_semester), None)
        if semester is None:
            raise HTTPException(422, f"Chương trình không có học kỳ {target_semester}")

        courses = semester["courses"]
        semester_codes = {course["course_code"] for course in courses}

        def unmet(course: dict[str, Any]) -> list[str]:
            missing: list[str] = []
            for dependency in course.get("dependencies") or []:
                code, kind = dependency["course_code"], dependency["type"]
                if kind in {"prior_course", "prerequisite"} and code not in completed:
                    missing.append(code)
                elif kind == "corequisite" and code not in completed and code not in semester_codes:
                    missing.append(code)
            return missing

        warnings: list[str] = []
        recommendations: list[CourseRecommendation] = []
        required = [course for course in courses if course.get("type") == "required"]
        required_credits = sum(
            int(course["credits"]) for course in required if course["course_code"] not in completed
        )
        max_credits = request.profile.max_credits
        if max_credits is not None and required_credits > max_credits:
            warnings.append(
                f"Các môn bắt buộc của học kỳ cần {required_credits} tín chỉ, vượt giới hạn {max_credits} tín chỉ đã nhập."
            )

        eligible_required: list[dict[str, Any]] = []
        for course in required:
            code = course["course_code"]
            if code in completed:
                continue
            missing = unmet(course)
            if missing:
                warnings.append(f"Chưa đề xuất {code} vì thiếu điều kiện: {', '.join(missing)}.")
                continue
            eligible_required.append(course)

        group_rules = {group["id"]: group for group in semester.get("elective_groups", [])}
        elective_groups: dict[str, list[dict[str, Any]]] = {}
        for course in courses:
            if course.get("type") != "elective" or course["course_code"] in completed:
                continue
            group_id = course.get("elective_group_id")
            if group_id and not unmet(course):
                elective_groups.setdefault(group_id, []).append(course)

        career_context, career_source, mapped_course_codes = self._career_context(
            program=program,
            role=request.profile.target_role,
            courses=[*eligible_required, *(c for group in elective_groups.values() for c in group)],
        )
        elective_codes = {c["course_code"] for group in elective_groups.values() for c in group}
        mapped_elective_codes = elective_codes.intersection(mapped_course_codes)
        preference_matches = self._preference_matches_courses(
            request.question,
            [course for group in elective_groups.values() for course in group],
        )
        can_use_ai = (
            self.llm is not None
            and bool(elective_groups)
            and (not request.profile.target_role or bool(mapped_elective_codes) or preference_matches)
        )
        ai_result: dict[str, Any] | None = None
        if can_use_ai:
            ai_result = await self._personalize(
                role=request.profile.target_role,
                question=request.question,
                semester=target_semester,
                elective_groups=elective_groups,
                group_rules=group_rules,
                career_context=career_context,
                max_credits=max_credits,
                required_credits=required_credits,
            )

        ai_used = ai_result is not None
        summary = ai_result.get("summary") if ai_result else None
        for course in eligible_required:
            recommendations.append(self._course(
                course, target_semester, "Môn bắt buộc trong chương trình của học kỳ này."
            ))

        elective_budget = max(0, (max_credits - required_credits)) if max_credits is not None else None
        ranked_groups = ai_result.get("elective_rankings", {}) if ai_result else {}
        ai_selected_codes: set[str] = set()
        for group_id, options in elective_groups.items():
            rule = group_rules.get(group_id, {})
            count_needed = int(rule.get("courses_to_select", 1))
            credits_needed = int(rule.get("credits_to_complete", 0))
            by_code = {course["course_code"]: course for course in options}
            ai_order = ranked_groups.get(group_id, [])
            if request.profile.target_role and mapped_elective_codes:
                role_codes = set(by_code).intersection(mapped_elective_codes)
                ai_order = [code for code in ai_order if code in role_codes]
                ordered_codes = ai_order + [code for code in sorted(role_codes) if code not in ai_order]
                ordered_codes.extend(code for code in sorted(by_code) if code not in ordered_codes)
            else:
                ordered_codes = [code for code in ai_order if code in by_code]
                ordered_codes.extend(code for code in sorted(by_code) if code not in ordered_codes)

            selected: list[dict[str, Any]] = []
            selected_credits = 0
            for code in ordered_codes:
                option = by_code[code]
                credits = int(option["credits"])
                if elective_budget is not None and credits > elective_budget:
                    continue
                selected.append(option)
                selected_credits += credits
                if elective_budget is not None:
                    elective_budget -= credits
                if len(selected) >= count_needed and selected_credits >= credits_needed:
                    break

            ai_selected_codes.update(
                course["course_code"] for course in selected if course["course_code"] in ai_order
            )
            for course in selected:
                code = course["course_code"]
                if code in ai_selected_codes and request.profile.target_role and code in mapped_elective_codes and request.question:
                    rationale = f"AI ưu tiên môn này theo mục tiêu {request.profile.target_role} và ưu tiên bạn mô tả."
                elif code in ai_selected_codes and request.profile.target_role and code in mapped_elective_codes:
                    rationale = f"AI ưu tiên môn này theo mục tiêu {request.profile.target_role}; hãy đối chiếu đề cương trước khi đăng ký."
                elif code in ai_selected_codes and request.question:
                    rationale = "AI ưu tiên môn này theo mong muốn bạn mô tả; hãy đối chiếu đề cương trước khi đăng ký."
                elif code in ai_selected_codes:
                    rationale = "AI xếp hạng môn này trong nhóm tự chọn dựa trên dữ liệu chương trình."
                else:
                    rationale = f"Phương án tự chọn thuộc nhóm {group_id} theo yêu cầu của chương trình."
                recommendations.append(self._course(course, target_semester, rationale))
            if selected_credits < credits_needed or len(selected) < count_needed:
                warnings.append(f"Chưa đủ phương án khả dụng để hoàn thành nhóm tự chọn {group_id}.")

        if request.profile.target_role and not mapped_course_codes:
            warnings.append(
                f"Học kỳ {target_semester} chưa có môn nào đối chiếu được với bảng ánh xạ môn học–nghề nghiệp "
                f"cho mục tiêu {request.profile.target_role}; hệ thống không gắn nhãn phù hợp chỉ dựa trên tên môn."
            )
        elif request.profile.target_role and elective_groups and not mapped_elective_codes and not preference_matches:
            warnings.append(
                f"Học kỳ {target_semester} không có môn tự chọn được ánh xạ trực tiếp với mục tiêu {request.profile.target_role}; "
                "danh sách tự chọn giữ theo quy tắc của chương trình."
            )
        if self.llm is None:
            warnings.append("Mô hình AI chưa được kết nối; danh sách tự chọn được xếp theo quy tắc của chương trình.")
        elif can_use_ai and not ai_used:
            warnings.append("AI không trả về kết quả có cấu trúc; backend dùng phương án hợp lệ theo quy tắc chương trình.")
        if not recommendations:
            warnings.append("Không tìm thấy môn phù hợp trong học kỳ với trạng thái môn đã hoàn thành và điều kiện đã cung cấp.")

        return RecommendationResponse(
            program_id=program["doc_id"],
            cohort=str(program["cohort"]),
            recommendations=recommendations,
            rationale=summary or f"Đề xuất cho học kỳ {target_semester}, đã đối chiếu với chương trình gốc và hồ sơ môn đã hoàn thành.",
            warnings=warnings,
            source=self._source(program),
            career_source=career_source,
            ai_used=ai_used,
        )

    async def _personalize(
        self,
        *,
        role: str | None,
        question: str | None,
        semester: int,
        elective_groups: dict[str, list[dict[str, Any]]],
        group_rules: dict[str, dict[str, Any]],
        career_context: str,
        max_credits: int | None,
        required_credits: int,
    ) -> dict[str, Any] | None:
        options = {
            group_id: [
                {"course_code": course["course_code"], "name": course["name"], "credits": course["credits"]}
                for course in sorted(group, key=lambda row: row["course_code"])
            ]
            for group_id, group in elective_groups.items()
        }
        if not options:
            return None
        prompt = f"""Bạn là trợ lý tư vấn môn học ngành Khoa học Dữ liệu.
Hãy cá nhân hóa lựa chọn trong học kỳ {semester} dựa trên mục tiêu nghề, mong muốn của sinh viên và dữ liệu nghề nghiệp được cung cấp.

RÀNG BUỘC:
- Chỉ xếp hạng mã môn nằm trong danh sách ứng viên bên dưới. Không tạo mã môn hoặc tên môn mới.
- Không loại bỏ môn bắt buộc; chỉ xếp hạng các môn tự chọn trong từng nhóm.
- Với mỗi nhóm tự chọn, trả về danh sách mã môn theo thứ tự phù hợp nhất; backend sẽ áp dụng số môn, tín chỉ và giới hạn tín chỉ.
- Không suy diễn nội dung đề cương hoặc kết quả học tập từ tên môn.
- Nếu dữ liệu không cho thấy môn nào phù hợp rõ với mục tiêu, hãy xếp hạng trung tính và nói rõ giới hạn đó trong phần summary.
- Trả về đúng một JSON object, không có Markdown hay lời dẫn.

Mục tiêu nghề nghiệp: {role or 'Chưa chọn'}
Ưu tiên/mong muốn của sinh viên: {question or 'Chưa cung cấp'}
Tín chỉ bắt buộc hiện tại: {required_credits}; giới hạn tín chỉ: {max_credits or 'không đặt'}
Dữ liệu nghề nghiệp và ánh xạ môn đã thu thập:
{career_context or 'Không có dữ liệu ánh xạ trực tiếp cho hồ sơ này.'}

Các nhóm và môn tự chọn đủ điều kiện:
{json.dumps({gid: {'rule': group_rules.get(gid, {}), 'courses': rows} for gid, rows in options.items()}, ensure_ascii=False)}

Schema JSON:
{{"summary":"tối đa 35 từ; nêu mức độ phù hợp và giới hạn dữ liệu","elective_rankings":{{"group_id":["course_code"]}}}}
Hãy xếp hạng đầy đủ mã môn trong từng nhóm. Chỉ dùng mã môn được cung cấp."""
        try:
            if hasattr(self.llm, "with_structured_output"):
                model = self.llm.with_structured_output(_AIStudyPlanSelection, method="json_schema")
                result = await model.ainvoke([("human", prompt)])
                payload = result.model_dump() if hasattr(result, "model_dump") else result
            else:
                model = self.llm.bind(format="json", num_predict=300) if hasattr(self.llm, "bind") else self.llm
                result = await model.ainvoke([("human", prompt)])
                raw_content = getattr(result, "content", result)
                if isinstance(raw_content, list):
                    content = "".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in raw_content
                    )
                else:
                    content = str(raw_content)
                start, end = content.find("{"), content.rfind("}")
                if start < 0 or end <= start:
                    return None
                payload = json.loads(content[start:end + 1])
            if not isinstance(payload, dict):
                return None

            rankings: dict[str, list[str]] = {}
            raw_rankings = payload.get("elective_rankings", {})
            if isinstance(raw_rankings, dict):
                for group_id, codes in raw_rankings.items():
                    allowed = {course["course_code"] for course in elective_groups.get(group_id, [])}
                    if isinstance(codes, list):
                        rankings[group_id] = list(dict.fromkeys(
                            code for code in codes if isinstance(code, str) and code in allowed
                        ))
            if any(not rankings.get(group_id) for group_id in options):
                logger.warning(
                    "AI did not rank all elective groups. expected=%s received=%s",
                    sorted(options), sorted(rankings),
                )
                return None
            return {
                "summary": self._safe_text(payload.get("summary"), "")[:350],
                "elective_rankings": rankings,
            }
        except Exception:
            logger.exception("AI recommendation ranking failed; using curriculum rule fallback")
            return None

    def _career_context(
        self,
        *,
        program: dict[str, Any],
        role: str | None,
        courses: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any], set[str]]:
        if not role:
            return "", {}, set()

        context_parts: list[str] = []
        career_source: dict[str, Any] = {}
        role_slug = {
            "Data Analyst": "data-analyst",
            "Data Scientist": "data-scientist",
            "ML Engineer": "ml-engineer",
            "Data Engineer": "data-engineer",
        }.get(role)
        if role_slug:
            role_path = self.career_data_dir / f"ext-{role_slug}-ho-so-va-tin-mau-2026.md"
            if role_path.exists():
                role_text = role_path.read_text(encoding="utf-8")
                body = role_text.split("\n---\n", 1)[-1]
                context_parts.append(f"Hồ sơ nghề {role} (dữ liệu thu thập):\n{body[:1600]}")
                career_source = self._markdown_source(role_text, role_path)

        mapped_codes: set[str] = set()
        mapping_path = self.career_data_dir / "iuh-khdl-goi-y-lien-he-mon-hoc-ky-nang-nghe-2023.md"
        if mapping_path.exists():
            mapping_text = mapping_path.read_text(encoding="utf-8")
            mapped = self._matching_course_mappings(mapping_text, role, courses)
            if mapped:
                mapped_codes = {code for code, _ in mapped}
                context_parts.append("Ánh xạ môn–nghề đã thu thập (chỉ dùng khi tên và mã môn khớp chương trình):\n" + "\n".join(text for _, text in mapped))
                career_source = self._markdown_source(mapping_text, mapping_path)

        return "\n\n".join(context_parts), career_source, mapped_codes

    @staticmethod
    def _matching_course_mappings(
        text: str, role: str, courses: list[dict[str, Any]]
    ) -> list[tuple[str, str]]:
        aliases = {"ML Engineer": {"ml engineer", "machine learning engineer"}}
        target_roles = {CurriculumRecommendationEngine._normalize(r) for r in aliases.get(role, {role})}
        course_by_code = {c["course_code"]: c for c in courses}
        matches: list[tuple[str, str]] = []
        headings = list(re.finditer(r"(?m)^##\s+(.+?)\s+\((\d+)\)\s*[–-]\s*gợi ý cho ([^\n]+)", text, re.I))
        for index, match in enumerate(headings):
            title, code = match.group(1).strip(), match.group(2)
            roles = {CurriculumRecommendationEngine._normalize(part) for part in match.group(3).split(",")}
            course = course_by_code.get(code)
            if not course or CurriculumRecommendationEngine._normalize(title) != CurriculumRecommendationEngine._normalize(course["name"]):
                continue
            if not roles.intersection(target_roles):
                continue
            stop = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            section = text[match.start():stop].strip()
            matches.append((code, section[:700]))
        return matches

    @staticmethod
    def _normalize(text: str) -> str:
        decomposed = unicodedata.normalize("NFD", text.casefold())
        return re.sub(r"[^a-z0-9]+", " ", "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")).strip()

    @classmethod
    def _preference_matches_courses(cls, preference: str | None, courses: list[dict[str, Any]]) -> bool:
        if not preference:
            return False
        normalized_preference = f" {cls._normalize(preference)} "
        return any(
            f" {cls._normalize(course['name'])} " in normalized_preference
            or normalized_preference.strip() in cls._normalize(course["name"])
            for course in courses
        )

    @staticmethod
    def _markdown_source(text: str, path: Path) -> dict[str, Any]:
        frontmatter = text.split("\n---\n", 1)[0]
        def value(key: str) -> str | None:
            match = re.search(rf"(?m)^{key}:\s*['\"]?([^\n'\"]+)", frontmatter)
            return match.group(1).strip() if match else None
        return {"title": value("title") or path.stem, "publisher": value("publisher"), "url": value("url")}

    @staticmethod
    def _safe_text(value: Any, fallback: str) -> str:
        if not isinstance(value, str):
            return fallback
        text = re.sub(r"\s+", " ", value).strip()
        return text[:500] if text else fallback

    @staticmethod
    def _course(course: dict[str, Any], semester: int, rationale: str) -> CourseRecommendation:
        return CourseRecommendation(
            course_code=course["course_code"],
            name=course["name"],
            semester=semester,
            credits=int(course["credits"]),
            course_type=course.get("type", "unknown"),
            rationale=rationale,
            unmet_dependencies=[],
            source_page=course.get("source_page"),
        )

    @staticmethod
    def _source(program: dict[str, Any]) -> dict[str, Any]:
        source = program.get("source") or {}
        return {
            "publisher": source.get("publisher"),
            "url": source.get("url") or source.get("detail_url") or source.get("portal_url"),
            "evidence": source.get("evidence"),
        }
