"""advisor/: bảng nghề – kỹ năng – môn học, hồ sơ sinh viên, thuật toán gợi ý lộ trình (không cần Ollama/Qdrant)."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from advisor.chat import advisor_context, profile_from_chat, wants_roadmap
from advisor.mapping import load_mapping
from advisor.profile import (
    StudentProfile, analyze_profile, convert_grade, extract_profile, merge_profile,
)
from advisor.recommend import career_fit, recommend
from rag.verification.plan import load_plan
from rag.verification.roadmap import validate_roadmap

M = load_mapping()


# ---------- mapping ----------
def test_mapping_matches_both_curricula():
    assert M.check_integrity() == []


def test_every_link_has_a_known_basis_and_iuh_links_follow_the_iuh_document():
    iuh = {code for code, c in M.courses.items() if any(l.basis == "iuh_goi_y" for l in c.links)}
    # 8 môn trong "Gợi ý liên hệ học phần IUH khóa 2023 với kỹ năng nghề dữ liệu"
    assert iuh == {"2101436", "2101678", "2101683", "2101861", "2101864", "2101631", "2101650", "2101724"}
    assert set(M.courses["2101678"].recommended_for) == {"data_analyst"}
    assert set(M.courses["2101650"].recommended_for) == {"data_scientist", "ml_engineer"}


@pytest.mark.parametrize("text,career", [
    ("mình muốn làm Data Analyst", "data_analyst"), ("định hướng DE", "data_engineer"),
    ("muốn thành kỹ sư học máy", "ml_engineer"), ("Business Intelligence Analyst", "bi_analyst"),
    ("ngành Khoa học dữ liệu khóa 2023", None),        # tên ngành không phải tên nghề
    ("de thi kho qua", None), ("da dạng môn học", None),  # bí danh ngắn chỉ nhận khi viết hoa
])
def test_find_career(text, career):
    assert M.find_career(text) == career


def test_courses_for_career_are_filtered_by_cohort():
    de_2023 = [r["code"] for r in M.courses_for_career("data_engineer", "2023")]
    de_2026 = [r["code"] for r in M.courses_for_career("data_engineer", "2026")]
    assert "2101566" in de_2026 and "2101566" not in de_2023       # Kiến trúc lưu trữ phân tán chỉ có ở 2026
    assert de_2023[:3] == ["2101436", "2101683", "2101861"] or set(de_2023[:4]) >= {"2101436", "2101861"}


def test_careers_for_course():
    top = [c for c, _ in M.careers_for_course("2101678")]
    assert top[0] in {"data_analyst", "bi_analyst"}
    assert M.careers_for_course("0000000") == []


# ---------- điểm ----------
@pytest.mark.parametrize("value,passed,letter,gpa4", [
    (9.2, True, "A+", 4.0), ("8,5", True, "A", 3.8), (7.0, True, "B", 3.0), (4.0, True, "D", 1.0),
    (3.9, False, "F", 0.0), ("B+", True, "B+", 3.5), ("F", False, "F", 0.0),
])
def test_convert_grade_follows_regulation_table(value, passed, letter, gpa4):
    r = convert_grade(value)
    assert (r.passed, r.letter, r.gpa4) == (passed, letter, gpa4)


def test_ungraded_course_passes_from_5():
    assert convert_grade(4.5, ungraded=True).passed is False
    assert convert_grade(5.0, ungraded=True).passed is True
    assert convert_grade("đạt").passed is True and convert_grade("abc") is None and convert_grade(11) is None


# ---------- hồ sơ ----------
def test_extract_profile_reads_all_roadmap_questions():
    rows = [json.loads(line) for line in open("eval/qa_roadmap.jsonl", encoding="utf-8")]
    for r in rows:
        u = extract_profile(r["question"])
        assert (u.cohort, u.target_semesters, u.career_goal) == (r["cohort"], r["semesters"], M.find_career(r["goal"])), r["id"]


def test_extract_profile_rich_sentence():
    u = extract_profile("Mình K19 đang học kỳ 5, muốn làm Data Engineer, biết SQL cơ bản và thích dữ liệu lớn. "
                        "Mình rớt môn Hệ cơ sở dữ liệu, Máy học 8.5, Kỹ thuật lập trình được 6,5. Tối đa 20 tín chỉ thôi.")
    assert u.cohort == "2023" and u.current_semester == 5 and u.career_goal == "data_engineer"
    assert u.self_skills == {"truy_van_sql": 1} and u.interests == ["du_lieu_lon"]
    assert u.failed == ["2101436"] and u.grades == {"2101631": "8.5", "2101405": "6.5"} and u.max_credits == 20


def test_undecided_student_gets_candidates_not_a_goal():
    u = extract_profile("em là sinh viên năm 2 khóa 2026, chưa biết nên làm DA hay DE, em thành thạo Python")
    assert u.career_goal is None and u.secondary_goals == ["data_analyst", "data_engineer"]
    assert u.current_semester == 3 and u.self_skills == {"python": 3}


def test_merge_profile_overrides_and_moves_courses():
    p = merge_profile(None, {"cohort": "2023", "failed": ["2101436"], "career_goal": "DA"})
    p = merge_profile(p, {"completed": ["2101436"], "current_semester": 6})
    assert p.failed == [] and p.completed == ["2101436"] and p.career_goal == "data_analyst"
    assert p.cohort == "2023" and p.current_semester == 6


def test_profile_validation():
    assert StudentProfile(cohort="K22").cohort == "2026"
    with pytest.raises(ValidationError):
        StudentProfile(cohort="2019")
    with pytest.raises(ValidationError):
        StudentProfile(career_goal="Phi công")
    with pytest.raises(ValidationError):
        StudentProfile(target_semesters=[10])


def test_analyze_profile_gpa_debt_assumptions_and_other_cohort_codes():
    p = StudentProfile(cohort="2023", current_semester=5, grades={"2101631": 8.5, "2101405": "6.5", "2101436": 3},
                       completed=["2101566"])
    rep = analyze_profile(p)
    assert rep.failed == {"2101436"} and "2101436" not in rep.passed
    assert rep.gpa4 == round((3.8 * 3 + 2.5 * 3 + 0 * 4) / 10, 2)
    assert rep.credits_owed == 4
    assert "2101402" in rep.assumed_passed and "2101436" not in rep.assumed_passed
    assert any("2101566" in w and "khoá khác" in w for w in rep.warnings)
    assert rep.mastery["hoc_may"] > 0.8 and rep.mastery.get("co_so_du_lieu", 0) < 0.5


def test_debt_over_24_credits_is_flagged():
    fails = [c for c, pc in load_plan("2023").courses.items() if pc.semester <= 4 and pc.credits >= 3][:9]
    rep = analyze_profile(StudentProfile(cohort="2023", current_semester=5, failed=fails))
    assert rep.credits_owed > 24 and any("24 tín chỉ" in w for w in rep.warnings)


# ---------- gợi ý ----------
@pytest.mark.parametrize("cohort", ["2023", "2026"])
@pytest.mark.parametrize("career", ["data_analyst", "data_engineer", "data_scientist", "ml_engineer", "bi_analyst"])
def test_full_roadmap_is_valid_for_every_career(cohort, career):
    rec = recommend(StudentProfile(cohort=cohort, current_semester=1, career_goal=career))
    assert [s.semester for s in rec.semesters] == list(range(1, 10))
    assert rec.validation["valid"], rec.validation["violations"]
    plan = load_plan(cohort)
    placed = {c.code for s in rec.semesters for c in s.courses}
    assert {c for c, pc in plan.courses.items() if pc.required} <= placed      # không bỏ môn bắt buộc nào
    for s in rec.semesters:                                                    # mỗi nhóm tự chọn đủ số môn
        for g in plan.groups.values():
            if g.semester == s.semester:
                assert sum(c.group == g.id for c in s.courses) == g.courses_to_select


def test_electives_follow_the_career():
    da = recommend(StudentProfile(cohort="2023", current_semester=4, target_semesters=[4], career_goal="DA"))
    ds = recommend(StudentProfile(cohort="2023", current_semester=4, target_semesters=[4], career_goal="Data Scientist"))
    da4 = {c.code for c in da.semesters[0].courses if c.kind == "elective"}
    ds4 = {c.code for c in ds.semesters[0].courses if c.kind == "elective"}
    assert da4 == {"2101678", "2101683"}                    # Trực quan hoá + Ngôn ngữ truy vấn (IUH gợi ý cho DA)
    assert "2101679" in ds4 or "2101682" in ds4             # DS nghiêng về toán / xác suất
    reasons = " ".join(r for c in da.semesters[0].courses for r in c.reasons)
    assert "gợi ý của IUH" in reasons


def test_retake_is_scheduled_first_and_respects_prerequisite_types():
    # 2026: Nhập môn dữ liệu lớn (2101582) có tiên quyết Hệ CSDL (2101436); Khai thác dữ liệu (2101627) chỉ cần học trước
    p = StudentProfile(cohort="2026", current_semester=6, target_semesters=[6, 7], failed=["2101436"],
                       career_goal="Data Engineer")
    rec = recommend(p)
    by = {c.code: s.semester for s in rec.semesters for c in s.courses}
    assert by["2101436"] == 6 and by["2101627"] == 6       # học trước: đã học (dù chưa đạt) là đủ
    assert by["2101582"] == 7                               # tiên quyết: phải đạt ở học kỳ trước
    retake = next(c for s in rec.semesters for c in s.courses if c.code == "2101436")
    assert retake.kind == "retake"


def test_credit_cap_defers_non_blocking_courses():
    p = StudentProfile(cohort="2023", current_semester=5, target_semesters=[5, 6], failed=["2101436"],
                       career_goal="Data Engineer", max_credits=20)
    rec = recommend(p)
    assert all(s.credits <= 20 for s in rec.semesters)
    hk5 = {c.code for c in rec.semesters[0].courses}
    assert "2101436" in hk5                                  # môn học lại đang chặn 4 môn khác được giữ lại
    assert any("Dời" in n for s in rec.semesters for n in s.notes)


def test_without_goal_returns_career_fit():
    p = StudentProfile(cohort="2026", current_semester=3, secondary_goals=["DA", "DE"],
                       self_skills={"python": 3}, interests=["truc_quan_hoa"])
    fit = career_fit(analyze_profile(p), M)
    assert {f["career"] for f in fit[:2]} == {"data_analyst", "data_engineer"}   # nghề đang phân vân đứng đầu
    assert all(0 <= f["fit"] <= 1 for f in fit) and "Python cho phân tích dữ liệu" in fit[0]["matching"]
    rec = recommend(p)
    assert rec.career is None and rec.semesters and "Mức phù hợp" in rec.to_markdown()


def test_missing_cohort_asks_for_it():
    rec = recommend(StudentProfile(current_semester=4, career_goal="DA"))
    assert rec.semesters == [] and any("khoá tuyển sinh" in w for w in rec.warnings)


def test_markdown_and_dict_outputs():
    rec = recommend(StudentProfile(cohort="2026", current_semester=5, target_semesters=[5], career_goal="DE"))
    md = rec.to_markdown()
    assert "| Học kỳ | Mã môn |" in md and "2101566" in md and "lộ trình gợi ý" in md.lower()
    d = rec.as_dict()
    assert d["career"]["id"] == "data_engineer" and d["validation"]["valid"]
    assert validate_roadmap(rec.roadmap())["valid"]
    assert any(s["skill"] is None and "PySpark" in s["tools"] for s in d["self_study"])


def test_recommender_beats_chatbot_baseline_on_roadmap_eval():
    from eval.run_recommender import score_case, summarize
    rows = [json.loads(line) for line in open("eval/qa_roadmap.jsonl", encoding="utf-8")]
    ov = summarize([score_case(r) for r in rows])["overall"]
    assert ov["profile_ok_rate"] == 1 and ov["roadmap_valid_rate"] == 1 and ov["must_include_recall"] == 1.0
    assert ov["should_include_hit"] == 1.0 and ov["must_not_include_hits"] == 0 and ov["prereq_violations"] == 0


# ---------- nối vào chatbot ----------
def test_wants_roadmap():
    assert wants_roadmap("Học kỳ 5 nên học những môn nào?") and wants_roadmap("lập lộ trình cho mình")
    assert not wants_roadmap("Học phí học kỳ 2 bao nhiêu?")


def test_profile_from_chat_uses_history_and_ui_goal():
    hist = [("human", "Mình học khóa 2026, vừa học xong học kỳ 4"), ("ai", "Chào bạn")]
    p = profile_from_chat("Kỳ tiếp theo nên đăng ký môn nào?", hist, goal="Data Analyst")
    assert (p.cohort, p.current_semester, p.target_semesters, p.career_goal) == ("2026", 5, [5], "data_analyst")


def test_advisor_context_builds_a_citable_point():
    point, info = advisor_context("Mình khóa 2023 sắp vào học kỳ 4, muốn làm Data Engineer. Nên học môn nào?")
    assert point["category"] == "curriculum" and "2101683" in point["page_content"]
    assert info["valid"] is True and info["roadmap"]["semesters"][0]["semester"] == 4
    none_point, missing = advisor_context("Học kỳ 4 nên học môn nào?")   # thiếu khoá
    assert none_point is None and "cohort" in missing["missing"]
    assert advisor_context("Học phí bao nhiêu?") == (None, None)


class _LLM:
    """LLM giả: luôn gọi search_documents, stream câu trả lời trích [1]."""

    def __init__(self):
        self.prompts = []

    def bind_tools(self, tools):
        async def decide(messages):
            return SimpleNamespace(content="", tool_calls=[{"name": "search_documents",
                                                           "args": {"query": messages[-1][1]}, "id": "1"}])
        return SimpleNamespace(ainvoke=decide)

    async def ainvoke(self, messages):
        return SimpleNamespace(content="")

    async def astream(self, messages):
        self.prompts.append(messages)
        yield SimpleNamespace(content="Theo lộ trình gợi ý [1].")


@pytest.mark.parametrize("enabled", [True, False])
def test_agent_puts_recommendation_first_when_enabled(enabled):
    from agent.agent import Agent
    from rag.generation import Generator

    async def retrieve(q, filters, k=8):
        return [{"title": "Kế hoạch đào tạo", "url": "https://x", "category": "curriculum", "page_content": "Bảng môn."}]

    llm = _LLM()
    agent = Agent(Generator(llm), retrieve, advisor=enabled)
    q = "Mình khóa 2023 vừa học xong học kỳ 4, muốn làm Data Analyst. Kỳ tiếp theo nên học môn nào?"

    async def go():
        return [e async for e in agent.run(q, [])]
    events = asyncio.run(go())
    names = [n for n, _ in events]
    sources = next(d for n, d in events if n == "sources")["sources"]
    if enabled:
        assert "advisor" in names and sources[0]["title"].startswith("Lộ trình gợi ý khoá 2023")
        assert "2101681" in llm.prompts[0][-1][1]               # lộ trình nằm trong NGỮ CẢNH gửi LLM
    else:
        assert "advisor" not in names and sources[0]["title"] == "Kế hoạch đào tạo"
