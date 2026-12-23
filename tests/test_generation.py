from types import SimpleNamespace

import pytest

from rag.generation import NO_CONTEXT_ANSWER, Generator, ThinkFilter, detect_intent, extract_citations
from rag.generation.scope import is_advisor_scope
from rag.retrieval.relevance import passes_dense_relevance


class ScriptedLLM:
    """LLM giả: stream đúng các mẩu cho trước, ghi lại messages nhận được."""
    def __init__(self, pieces=(), reply="", fail=False):
        self.pieces, self.reply, self.fail, self.seen = pieces, reply, fail, []

    async def astream(self, messages):
        self.seen.append(messages)
        for p in self.pieces:
            yield SimpleNamespace(content=p)

    async def ainvoke(self, messages):
        if self.fail:
            raise RuntimeError("ollama down")
        self.seen.append(messages)
        return SimpleNamespace(content=self.reply)


def pt(n, content="nội dung", **kw):
    return {"title": f"Tài liệu {n}", "url": f"https://x/{n}", "category": "regulation",
            "section_path": ["A", "B"], "page_content": content, **kw}


@pytest.mark.parametrize("q, intent", [
    ("Gợi ý chọn môn cho từng học kỳ", "course_plan"),
    ("Data Analyst cần kỹ năng gì, lương bao nhiêu?", "career"),
    ("Điều kiện tốt nghiệp và chuẩn ngoại ngữ?", "graduation"),
    ("Xu hướng tuyển dụng ngành dữ liệu", "market"),
    ("Trường có mấy cơ sở?", "general"),
    ("Data Scientist khác Business Analyst ở điểm nào?", "career"),
    ("Theo khảo sát ITviec, Data Engineer lương bao nhiêu?", "market"),
    ("Data Engineer mới vào nghề lương bao nhiêu?", "career"),
    ("Hạn đóng học phí HK2 là khi nào?", "general"),
    ("Môn thực tập học ở học kỳ mấy?", "course_plan"),
    ("Cần học những môn gì trước khi được học Máy học?", "course_plan"),
    ("Thực tập có bắt buộc để tốt nghiệp không?", "graduation"),
])
def test_detect_intent(q, intent):
    assert detect_intent(q) == intent


@pytest.mark.parametrize("question", [
    "Môn học kỳ này cần tiên quyết gì?",
    "Lộ trình nghề Data Scientist cần kỹ năng nào?",
    "Điều kiện tốt nghiệp ở IUH là gì?",
])
def test_scope_router_keeps_advisor_topics(question):
    assert is_advisor_scope(question)


@pytest.mark.parametrize("question", [
    "Ê biết tao là ai không?",
    "Thời tiết ngày mai thế nào?",
    "Cách nấu bánh flan ra sao?",
])
def test_scope_router_skips_unrelated_topics(question):
    assert not is_advisor_scope(question)


@pytest.mark.parametrize("score, threshold, expected", [
    (0.70, 0.70, True), (0.6999, 0.70, False), (None, 0.70, False),
])
def test_dense_relevance_gate(score, threshold, expected):
    assert passes_dense_relevance(score, threshold) is expected


def test_think_filter_handles_tags_split_across_tokens():
    f = ThinkFilter()
    out = "".join(f.feed(x) for x in ["Xin <th", "ink>nháp nháp</th", "ink>chào [1]"]) + f.flush()
    assert out == "Xin chào [1]"


def test_think_filter_keeps_normal_angle_brackets():
    f = ThinkFilter()
    assert f.feed("a < b và <b>đậm</b>") + f.flush() == "a < b và <b>đậm</b>"


def test_extract_citations_flags_unknown_numbers():
    assert extract_citations("Ý A [1][3], ý B [7].", n_sources=3) == ([1, 3], [7])


async def test_general_chat_uses_llm_without_retrieval():
    llm = ScriptedLLM(pieces=["Mình không ", "biết tên bạn."])
    generator = Generator(llm)
    history = [("human", "Mình chưa nói tên."), ("ai", "Đúng vậy.")]
    answer = "".join([part async for part in generator.stream_general("Ba tôi tên gì?", history)])
    assert answer == "Mình không biết tên bạn."
    messages = llm.seen[0]
    assert messages[0][0] == "system" and "không dùng tài liệu truy xuất" in messages[0][1]
    assert messages[-1] == ("human", "Ba tôi tên gì?") and messages[1:-1] == history


def test_recent_history_keeps_more_turns_with_a_character_budget():
    history = [("human", f"Tin nhắn {i}") for i in range(25)]
    generator = Generator(ScriptedLLM(), max_history_messages=20, max_history_chars=1000)
    kept = generator.recent_history(history)
    assert len(kept) == 20
    assert kept[0] == ("human", "Tin nhắn 5") and kept[-1] == ("human", "Tin nhắn 24")
    bounded = Generator(ScriptedLLM(), max_history_messages=20, max_history_chars=10)
    short = bounded.recent_history([("human", "tên là A"), ("ai", "đã nhớ"), ("human", "vâng")])
    assert sum(len(content) for _, content in short) <= 10


def test_select_points_dedupes_and_respects_budget():
    g = Generator(ScriptedLLM(), max_context_chars=1000)
    pts = [pt(1, "x" * 600), pt(2, "x" * 600), pt(3, "y" * 600), pt(4, "z" * 600)]
    chosen = g.select_points(pts)
    assert [p["title"] for p in chosen] == ["Tài liệu 1", "Tài liệu 3"]  # bỏ bản trùng, cắt bớt cái thứ hai
    assert sum(len(p["page_content"]) for p in chosen) <= 1000 + 2


def test_build_messages_numbers_context_and_adds_rules():
    g = Generator(ScriptedLLM())
    msgs = g.build_messages("Gợi ý chọn môn học kỳ 1", [pt(1, valid_until="2027-06-30"), pt(2)],
                            goal="Data Engineer", history=[("human", "hi"), ("ai", "chào")])
    system, *hist, last = msgs
    assert "CHỌN MÔN THEO HỌC KỲ" in system[1]
    assert hist == [("human", "hi"), ("ai", "chào")]
    assert "[1] Tài liệu 1 — A › B (hiệu lực đến 2027-06-30)" in last[1]
    assert "[2] Tài liệu 2" in last[1] and "Data Engineer" in last[1]



def test_build_messages_includes_saved_profile():
    g = Generator(ScriptedLLM())
    last = g.build_messages("Điều kiện tốt nghiệp?", [pt(1)], goal="Data Engineer",
                            profile={"goal": "Data Engineer", "cohort": "2026", "notes": "đã học xong Python"})[-1][1]
    assert "Khoá (năm chương trình đào tạo): 2026." in last and "đã học xong Python" in last
    assert "Data Engineer" not in last  # mục tiêu chỉ thêm cho câu nghề nghiệp/chọn môn
    assert "THÔNG TIN ƯU TIÊN" not in g.build_messages("Điều kiện tốt nghiệp?", [pt(1)])[-1][1]

def test_system_prompt_has_anti_hallucination_rules():
    # lỗi thật từ eval 23/11: ghép mã 2101685 với tên môn khác, làm tròn 17,8 -> ~18 triệu,
    # và thêm cả mục "không có dữ liệu" khiến câu trả lời đúng bị coi là từ chối
    system = Generator(ScriptedLLM()).build_messages("Data Engineer lương bao nhiêu?", [pt(1)])[0][1]
    assert "CÙNG MỘT DÒNG" in system
    assert "không làm tròn" in system
    assert "Bỏ hẳn những mục NGỮ CẢNH không có" in system
    assert "chỉ hỏi lương thì chỉ trả lời mục lương" in system  # hướng dẫn riêng cho intent career
    # lỗi eval 24/11 (bộ 148 câu): đọc nhầm cột bảng TOEIC, trả lời ngược câu có/không, thay báo cáo được hỏi bằng báo cáo khác
    assert "đúng tiêu đề cột" in system
    assert "câu đầu tiên là một câu kết luận đầy đủ" in system
    assert "không thay bằng số liệu của nguồn" in system


async def test_condense_prompt_keeps_new_question_focus():
    llm = ScriptedLLM(reply="Khi nào sinh viên bị cảnh báo kết quả học tập?")
    await Generator(llm).condense("Thế khi nào thì bị cảnh báo?", [("human", "Khi nào bị buộc thôi học?"), ("ai", "...")])
    prompt = llm.seen[0][0][1]
    assert "Giữ đúng điều sinh viên đang hỏi" in prompt and "Không hỏi lại câu hỏi cũ" in prompt
    assert "Thế khi nào thì bị cảnh báo?" in prompt
    assert "giữ nguyên điều đã hỏi ở lượt trước" in prompt  # "Thế còn Data Engineer?" phải giữ ý "kỹ năng" của lượt trước


def test_search_query_adds_goal_once():
    assert Generator.search_query("kỹ năng cần có", "Data Analyst") == "kỹ năng cần có (Data Analyst)"
    assert Generator.search_query("Data Analyst làm gì", "Data Analyst") == "Data Analyst làm gì"
    assert Generator.search_query("Điều kiện bị buộc thôi học?", "Data Analyst") == "Điều kiện bị buộc thôi học?"


async def test_condense_skips_llm_without_history():
    llm = ScriptedLLM(reply="không dùng")
    assert await Generator(llm).condense("học phí bao nhiêu?", []) == "học phí bao nhiêu?"
    assert llm.seen == []


async def test_condense_rewrites_follow_up():
    llm = ScriptedLLM(reply='"Học phí ngành Khoa học Dữ liệu học kỳ 1 năm 2026-2027 là bao nhiêu?"')
    out = await Generator(llm).condense("còn học phí thì sao?", [("human", "ngành KHDL học gì học kỳ 1 năm 2026-2027?")])
    assert out.startswith("Học phí ngành Khoa học Dữ liệu")


async def test_condense_rejects_invented_year():
    llm = ScriptedLLM(reply="Học phí ngành Khoa học Dữ liệu năm 2027 bao nhiêu?")
    out = await Generator(llm).condense("còn học phí thì sao?", [("human", "ngành KHDL học gì?")])
    assert out == "còn học phí thì sao?"


async def test_rewrite_preserves_semester_and_ignores_citation_numbers():
    gen = Generator(ScriptedLLM(reply="Học kỳ 2 năm 2027 học môn nào?"))
    question = "HK II học môn nào?"
    valid = await gen.standalone_query(question, "Học kỳ 2 học môn nào?", [])
    assert valid == "Học kỳ 2 học môn nào?"
    invalid = await gen.standalone_query(
        question, "Học kỳ 3 học môn nào?", [("ai", "Xem chương trình [3].")]
    )
    assert invalid == "học kỳ II học môn nào?"


async def test_calendar_followup_keeps_previous_semester_unless_student_changes_it():
    gen = Generator(ScriptedLLM())
    history = [("human", "HK2 đăng ký học phần khi nào?"), ("ai", "Trong tháng 11.")]
    same = await gen.standalone_query("Vậy hạn đóng học phí?", "Hạn đóng học phí?", history)
    assert "học kỳ 2" in same
    changed = await gen.standalone_query("Còn học phí HK3?", "Học phí HK3?", history)
    assert "học kỳ 3" in changed and "học kỳ 2" not in changed


async def test_condense_falls_back_when_llm_fails():
    out = await Generator(ScriptedLLM(fail=True)).condense("còn học phí?", [("human", "a")])
    assert out == "còn học phí?"


async def test_stream_without_sources_does_not_call_llm():
    llm = ScriptedLLM(pieces=["không được gọi"])
    out = [t async for t in Generator(llm).stream([("human", "q")], n_sources=0)]
    assert out == [NO_CONTEXT_ANSWER] and llm.seen == []


async def test_stream_removes_thinking():
    llm = ScriptedLLM(pieces=["<think>", "suy nghĩ", "</think>", "Trả lời [1]"])
    out = "".join([t async for t in Generator(llm).stream([("human", "q")], n_sources=1)])
    assert out == "Trả lời [1]"


def test_remember_extracts_validated_profile_updates():
    import asyncio
    from agent.memory import extract_updates
    empty = {"goal": None, "cohort": None, "notes": None}
    llm = ScriptedLLM(reply='<think>x</think>{"goal": "Data Engineer", "cohort": "2023", "notes": "Tên Lan; đã học Python"}')
    got = asyncio.run(extract_updates(llm, "Mình tên Lan, khoá 2023, muốn làm Data Engineer", empty))
    assert got == {"goal": "Data Engineer", "cohort": "2023", "notes": "Tên Lan; đã học Python"}
    # không nói về bản thân thì không gọi LLM
    quiet = ScriptedLLM(reply='{"goal": "X"}')
    assert asyncio.run(extract_updates(quiet, "Học phí bao nhiêu?", empty)) == {} and quiet.seen == []
    # khoá lạ, trả về rác, LLM lỗi, hay giá trị không đổi: không ghi gì
    bad = ScriptedLLM(reply='{"goal": null, "cohort": "2019", "notes": null}')
    assert asyncio.run(extract_updates(bad, "mình học K15", empty)) == {}
    assert asyncio.run(extract_updates(ScriptedLLM(reply="không biết"), "tôi là ai", empty)) == {}
    assert asyncio.run(extract_updates(ScriptedLLM(fail=True), "tôi là Lan", empty)) == {}
    same = ScriptedLLM(reply='{"goal": "Data Engineer", "cohort": null, "notes": null}')
    assert asyncio.run(extract_updates(same, "em vẫn muốn làm Data Engineer", {**empty, "goal": "Data Engineer"})) == {}


def test_general_chat_sees_saved_profile():
    import asyncio
    llm = ScriptedLLM(pieces=["ok"])

    async def go():
        return [t async for t in Generator(llm).stream_general(
            "Mình tên gì?", profile={"cohort": "2023", "notes": "Tên Lan"}, goal="Data Engineer")]
    asyncio.run(go())
    system = llm.seen[0][0][1]
    assert "Tên Lan" in system and "2023" in system and "Data Engineer" in system
