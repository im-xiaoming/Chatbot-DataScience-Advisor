"""Agent LangGraph (agent/agent.py): LLM tự quyết gọi RAG, hỏi lại người dùng (interrupt) hay trả lời thẳng."""
import asyncio
from types import SimpleNamespace

import pytest

from agent.agent import MAX_CLARIFY, Agent
from rag.generation import Generator


class FakeLLM:
    """Chat model giả.

    bind_tools().ainvoke -> lần lượt theo `script`, mỗi phần tử là ("search", query) | ("ask", câu hỏi lại) |
    ("reply", câu trả lời qua tool reply) | ("text", câu trả lời bằng chữ thường, không gọi tool);
    hết kịch bản thì lặp lại phần tử cuối. Mỗi lần gọi ghi lại tên các tool đã bind.
    ainvoke (bước condense, hoặc LLM kiểm chứng) -> câu cố định; astream (bước RAG) -> câu trả lời có thẻ think và trích dẫn [1].
    """

    def __init__(self, *script, fail=False):
        self.script = list(script) or [("text", "<think>x</think>Chào bạn!")]
        self.fail, self.calls, self.bound = fail, [], []

    def bind_tools(self, tools):
        self.bound.append(tools)
        names = [t.name for t in tools]
        return SimpleNamespace(ainvoke=lambda messages: self._decide(messages, names))

    async def _decide(self, messages, tools):
        self.calls.append(("decide", messages, tools))
        if self.fail:
            raise RuntimeError("Ollama tắt")
        kind, text = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if kind == "text":
            return SimpleNamespace(content=text, tool_calls=[])
        name, arg = {"search": ("search_documents", "query"), "ask": ("ask_user", "question"),
                     "reply": ("reply", "answer"), "web": ("search_web", "query")}[kind]
        return SimpleNamespace(content="", tool_calls=[{"name": name, "args": {arg: text}, "id": "1"}])

    async def ainvoke(self, messages):
        kind = "verify" if messages[-1][1].startswith("Bạn kiểm chứng") else "condense"
        self.calls.append((kind, messages, None))
        return SimpleNamespace(content="câu hỏi viết lại")

    async def astream(self, messages):
        self.calls.append(("answer", messages, None))
        for t in ["<think>nghĩ</think>", "Theo quy chế ", "[1]"]:
            yield SimpleNamespace(content=t)


async def fake_retrieve(q, filters, k=8):
    fake_retrieve.calls.append((q, filters, k))
    return [{"title": "Quy chế", "url": "https://x", "category": "regulation", "page_content": "Nội dung quy chế."}]


def collect(agent, question, history=(), thread_id=None):
    async def go():
        return [e async for e in agent.run(question, list(history), thread_id=thread_id)]
    return asyncio.run(go())


def decisions(llm):
    return [c for c in llm.calls if c[0] == "decide"]


@pytest.fixture(autouse=True)
def _reset():
    fake_retrieve.calls = []


def test_agent_exposes_tools():
    llm = FakeLLM()
    Agent(Generator(llm), fake_retrieve)
    assert [[t.name for t in tools] for tools in llm.bound] == [["search_documents", "ask_user", "reply"],
                                                                 ["search_documents", "reply"]]
    assert ("query", "question", "answer") == tuple(next(iter(t.args)) for t in llm.bound[0])


def test_graph_nodes_and_edges():
    agent = Agent(Generator(FakeLLM()), fake_retrieve)
    g = agent.graph.get_graph()
    assert set(g.nodes) == {"__start__", "input_guard", "supervisor", "chat_agent", "rag_agent", "clarify",
                            "output_guard", "__end__"}
    edges = {(e.source, e.target) for e in g.edges}
    assert edges == {("__start__", "input_guard"), ("input_guard", "supervisor"),
                     ("supervisor", "chat_agent"), ("supervisor", "rag_agent"), ("supervisor", "clarify"),
                     ("clarify", "input_guard"), ("chat_agent", "output_guard"), ("rag_agent", "output_guard"),
                     ("output_guard", "__end__")}
    rag_edges = {(e.source, e.target) for e in agent.rag_agent.graph.get_graph().edges}
    assert rag_edges == {("__start__", "search_documents"), ("search_documents", "generate"), ("generate", "__end__")}


def test_general_chat_answers_from_history_without_search(monkeypatch):
    llm = FakeLLM()
    agent = Agent(Generator(llm), fake_retrieve)
    history = [("human", "Mình là Minh."), ("ai", "Chào Minh!")]
    seen = []

    async def general(question, messages, *, max_tokens=512, **_):
        seen.append((question, messages))
        yield "Bạn đã nói tên là Minh."

    monkeypatch.setattr(agent.generator, "stream_general", general)
    evs = collect(agent, "tên mình là gì", history)
    assert [n for n, _ in evs] == ["route", "token", "done"] and evs[0][1] == {"route": "small_talk"}
    assert evs[1][1] == {"token": "Bạn đã nói tên là Minh."}
    assert evs[-1][1]["cited"] == [] and "total_ms" in evs[-1][1]
    assert fake_retrieve.calls == []
    assert seen == [("tên mình là gì", history)]


def test_tool_call_runs_rag_with_tool_query():
    llm = FakeLLM(("search", "Điều kiện buộc thôi học là gì?"))
    evs = collect(Agent(Generator(llm), fake_retrieve, top_k=5), "khi nào bị đuổi học?")
    names = [n for n, _ in evs]
    assert names[:3] == ["route", "query", "sources"] and evs[0][1] == {"route": "rag"}
    assert evs[1][1] == {"query": "Điều kiện buộc thôi học là gì?"}
    assert fake_retrieve.calls == [("Điều kiện buộc thôi học là gì?", None, 5)]
    assert "condense" not in [c[0] for c in llm.calls]  # query của tool thay bước viết lại câu hỏi
    done = evs[-2][1]
    assert names[-2:] == ["done", "verification"] and done["cited"] == [1] and "first_token_ms" in done
    assert evs[-1][1] is None  # the fake LLM returns no JSON, so the check is skipped


@pytest.mark.parametrize("llm", [FakeLLM(fail=True), FakeLLM(("text", "<think>x</think>"))])
def test_falls_back_to_rag_with_condense(llm):
    evs = collect(Agent(Generator(llm), fake_retrieve), "học phí?", [("human", "hi"), ("ai", "chào")])
    assert evs[0][1] == {"route": "rag"} and [n for n, _ in evs[-2:]] == ["done", "verification"]
    assert fake_retrieve.calls == [("học phí?", None, 8)]


ASK = "Bạn hỏi điều kiện của việc gì: nhận học bổng hay xét tốt nghiệp?"


def test_rewrite_keeps_report_and_cohort_without_chat_history():
    question = "Theo TopDev 2025, lương Data Engineer là bao nhiêu?"
    agent = Agent(Generator(FakeLLM(("search", "Theo ITviec 2024, lương Data Engineer là bao nhiêu?"))),
                  fake_retrieve)
    collect(agent, question)
    assert fake_retrieve.calls == [(question, None, 8)]


def test_query_expands_student_abbreviations():
    question = "HK2 K22 ngành KHDL có môn nào?"
    collect(Agent(Generator(FakeLLM(("search", question))), fake_retrieve), question)
    assert fake_retrieve.calls == [("học kỳ 2 K22 ngành Khoa học dữ liệu có môn nào?", None, 8)]


def test_same_reference_depends_on_history():
    agent = Agent(Generator(FakeLLM(("search", "Môn Máy học cần học trước môn gì?"))), fake_retrieve)
    question = "Môn đó cần học trước môn gì?"
    assert dict(collect(agent, question))["route"]["route"] == "clarify"
    assert dict(collect(agent, question, [("human", "Mình muốn học Máy học.")]))["route"]["route"] == "rag"


def test_plain_model_text_cannot_answer_a_tuition_question_without_retrieval():
    agent = Agent(Generator(FakeLLM(("text", "Học phí là 10 triệu."))), fake_retrieve)
    assert dict(collect(agent, "Học phí bao nhiêu?"))["route"]["route"] == "rag"


def test_unclear_question_interrupts_and_asks_back():
    llm = FakeLLM(("ask", ASK))
    agent = Agent(Generator(llm), fake_retrieve)
    evs = collect(agent, "điều kiện là gì?", thread_id="conv-1")
    assert [n for n, _ in evs] == ["route", "token", "clarify", "done"] and evs[0][1] == {"route": "clarify"}
    assert evs[1][1] == {"token": ASK} and evs[2][1] == {"question": ASK, "thread_id": "conv-1"}
    assert fake_retrieve.calls == []
    state = asyncio.run(agent.graph.aget_state({"configurable": {"thread_id": "conv-1"}}))
    assert state.next == ("clarify",) and state.interrupts  # graph đang dừng, chờ trả lời


def test_answer_resumes_graph_with_clarified_history():
    llm = FakeLLM(("ask", ASK), ("search", "Điều kiện nhận học bổng khuyến khích là gì?"))
    agent = Agent(Generator(llm), fake_retrieve)
    collect(agent, "điều kiện là gì?", [("human", "chào"), ("ai", "chào bạn")], thread_id="conv-1")
    evs = collect(agent, "học bổng", [("human", "bị bỏ qua khi resume")], thread_id="conv-1")

    assert evs[0][1] == {"route": "rag"} and evs[-2][0] == "done" and evs[-2][1]["cited"] == [1]
    assert fake_retrieve.calls == [("Điều kiện nhận học bổng khuyến khích là gì?", None, 8)]
    sent = decisions(llm)[1][1]  # lượt agent sau khi resume: hội thoại đã có câu hỏi gốc và câu hỏi lại
    assert sent[1:] == [("human", "chào"), ("ai", "chào bạn"), ("human", "điều kiện là gì?"), ("ai", ASK),
                        ("human", "học bổng")]
    state = asyncio.run(agent.graph.aget_state({"configurable": {"thread_id": "conv-1"}}))
    assert not state.values and not state.interrupts  # xong lượt thì thread bị xoá


def test_stops_asking_after_max_clarify():
    llm = FakeLLM(("ask", ASK))  # LLM lúc nào cũng muốn hỏi lại
    async def condense_to_domain(messages):
        return SimpleNamespace(content="Điều kiện xét học bổng IUH là gì?")
    llm.ainvoke = condense_to_domain
    agent = Agent(Generator(llm), fake_retrieve)
    for answer in ["điều kiện là gì?", "cái đó", "học phí thì sao?"][:MAX_CLARIFY + 1]:
        evs = collect(agent, answer, thread_id="conv-1")
    assert evs[0][1] == {"route": "rag"}  # lần thứ MAX_CLARIFY + 1 không còn tool ask_user
    assert [c[2] for c in decisions(llm)][-1] == ["search_documents", "reply"]
    assert len(fake_retrieve.calls) == 1


def test_new_thread_per_run_leaves_no_checkpoint():
    agent = Agent(Generator(FakeLLM(("search", "q"))), fake_retrieve)
    collect(agent, "học phí?")
    assert not agent.checkpointer.storage


def test_web_route_answers_from_google_results_with_checks(monkeypatch):
    import agent.agent as agent_module
    searched = []

    async def fake_web(q, filters=None, k=5):
        searched.append((q, k))
        return [{"title": "Python 3.14", "url": "https://python.org", "category": "web", "page_content": "Có JIT."}]

    monkeypatch.setattr(agent_module, "web_retrieve", fake_web)
    llm = FakeLLM(("web", "khoá học Machine Learning Coursera"))
    agent = Agent(Generator(llm), fake_retrieve, web=True)
    assert [t.name for t in llm.bound[0]] == ["search_documents", "search_web", "ask_user", "reply"]

    evs = collect(agent, "Khoá học Machine Learning trên Coursera nào tốt?")
    assert evs[0] == ("route", {"route": "web"})
    assert searched == [("khoá học Machine Learning Coursera", 5)] and fake_retrieve.calls == []
    assert dict(evs)["sources"]["sources"][0]["url"] == "https://python.org"
    assert [e for e, _ in evs[-2:]] == ["done", "verification"]


def test_web_retrieve_maps_mcp_results_to_points(monkeypatch):
    import asyncio
    import json
    from agent import mcp_gateway

    async def fake_call(server, tool, args, **_):
        assert (server, tool, args) == ("google-search", "google-search", {"query": "q", "limit": 2})
        return "⚠️ warning first\n\n" + json.dumps({"results": [
            {"title": "A", "link": "https://a", "snippet": "aa"},
            {"title": "B", "link": "https://b", "snippet": ""},  # no snippet: nothing to cite
        ]})

    monkeypatch.setattr(mcp_gateway, "call_tool", fake_call)
    assert asyncio.run(mcp_gateway.web_retrieve("q", k=2)) == [
        {"title": "A", "url": "https://a", "category": "web", "page_content": "aa", "score": None}]

    async def broken(*a, **k):
        raise RuntimeError("server down")
    monkeypatch.setattr(mcp_gateway, "call_tool", broken)
    assert asyncio.run(mcp_gateway.web_retrieve("q")) == []


def test_chat_prompt_lists_exactly_the_search_tools_the_agent_has():
    from agent.agent import capabilities
    from agent.tools import search_documents, search_web

    with_web = capabilities([search_documents, search_web])
    assert "Google" in with_web and "IUH" in with_web and "\n- " in with_web
    assert "Google" not in capabilities([search_documents])
