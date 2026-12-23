from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent.guardrails import NO_CHECKS, answer_checks, input_guard
from agent.mcp_gateway import web_retrieve, web_search_enabled
from agent.prompt.prompt import CAPABILITIES_PROMPT
from agent.router import decide
from agent.state import MAX_CLARIFY, Event, Retrieve, State
from agent.subagents import ChatAgent, RagAgent, send
from agent.tools import ask_user, reply, search_documents, search_web
from rag.generation import Generator
from rag.generation.generator import Message, profile_text
from rag.verification import verify_answer

__all__ = ["Agent", "MAX_CLARIFY"]


def _elapsed_ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)



def capabilities(tools: Sequence[Any]) -> str:
    """The chat prompt's list of what the system can do: first sentence of each tool's description."""
    lines = [f"- {' '.join(t.description.split('.')[0].split())}." for t in tools]
    return CAPABILITIES_PROMPT.format(tools="\n".join(lines))

class Agent:
    """Supervisor: one chat turn, run as a LangGraph graph that hands the work to a sub-agent.

    Args:
        generator: shared Generator; generator.llm needs bind_tools (a LangChain chat model).
        retrieve, top_k, reranker: passed to RagAgent.
        web: offer search_web (Google over MCP, agent/mcp_gateway.py); default: on if mcp.json configures it.
    """

    def __init__(self, generator: Generator, retrieve: Retrieve, *, top_k: int = 8, reranker: Any = None,
                 web: bool | None = None) -> None:
        self.generator = generator
        self.web = web_search_enabled() if web is None else web
        self.rag_agent = RagAgent(generator, retrieve, top_k=top_k, reranker=reranker)
        # same search -> cited answer path, but over Google results instead of our documents
        self.web_agent = RagAgent(generator, web_retrieve, top_k=5)
        search = [search_documents, search_web] if self.web else [search_documents]
        self.chat_agent = ChatAgent(generator, capabilities(search))
        self.tool_llm = generator.llm.bind_tools([*search, ask_user, reply])
        # used after MAX_CLARIFY clarifying questions, so the agent cannot keep asking back
        self.no_ask_llm = generator.llm.bind_tools([*search, reply])
        # keeps graphs paused at clarify until the student answers; lost on API restart
        self.checkpointer = InMemorySaver()
        self.graph = self._build_graph()

    # ---------- graph ----------
    def _build_graph(self) -> Any:
        g = StateGraph(State)
        g.add_node("input_guard", self._input_guard)
        g.add_node("supervisor", self._supervisor)
        g.add_node("chat_agent", self.chat_agent.graph)
        g.add_node("rag_agent", self.rag_agent.graph)
        if self.web:
            g.add_node("web_agent", self.web_agent.graph)
            g.add_edge("web_agent", "output_guard")
        g.add_node("clarify", self._clarify)
        g.add_node("output_guard", self._output_guard)

        g.add_edge(START, "input_guard")
        g.add_edge("input_guard", "supervisor")
        targets = ["chat_agent", "rag_agent", "clarify"] + (["web_agent"] if self.web else [])
        g.add_conditional_edges("supervisor", self._after_supervisor, targets)
        g.add_edge("chat_agent", "output_guard")
        g.add_edge("rag_agent", "output_guard")
        g.add_edge("clarify", "input_guard")
        g.add_edge("output_guard", END)
        return g.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _after_supervisor(state: State) -> str:
        return {"small_talk": "chat_agent", "rag": "rag_agent", "web": "web_agent", "clarify": "clarify"}[state["route"]]

    # ---------- entry point ----------
    async def run(self, question: str, history: Sequence[Message], *, goal: str | None = None, thread_id: str | None = None,
                  profile: dict[str, str | None] | None = None) -> AsyncIterator[Event]:
        """Run the graph and yield node events; adds first_token_ms and total_ms to done.

        Args:
            thread_id: conversation thread (api/main.py uses "conv-<id>"). If that thread waits on a clarifying
                question, question is the answer and the graph resumes at clarify (history, goal are
                ignored; the saved state is used). None = a new thread for this turn only.
        """
        started = time.perf_counter()
        first_token_ms: int | None = None
        thread_id = thread_id or uuid.uuid4().hex
        config: Any = {"configurable": {"thread_id": thread_id}}

        paused = (await self.graph.aget_state(config)).interrupts
        if paused:
            graph_input: Any = Command(resume=question)
        else:
            graph_input = State(question=question, history=list(history),
                                goal=goal, profile=profile, clarify_rounds=0)

        # subgraphs=True: events sent inside chat_agent / rag_agent come as (namespace, event)
        async for _, (event, data) in self.graph.astream(graph_input, config, stream_mode="custom", subgraphs=True):
            if event == "token" and first_token_ms is None:
                first_token_ms = _elapsed_ms(started)
            if event == "done":
                total_ms = _elapsed_ms(started)
                data = {**data, "first_token_ms": total_ms if first_token_ms is None else first_token_ms,
                        "total_ms": total_ms}
            yield event, data

        paused = (await self.graph.aget_state(config)).interrupts
        if not paused:  # turn finished: drop the thread so the next turn starts clean
            await self.checkpointer.adelete_thread(thread_id)
            return

        # paused at clarify: the clarifying question is this turn's answer
        ask_back = paused[0].value["question"]
        ms = _elapsed_ms(started)
        yield "token", {"token": ask_back}
        yield "clarify", {"question": ask_back, "thread_id": thread_id}
        yield "done", {**NO_CHECKS, "first_token_ms": ms, "total_ms": ms}

    # ---------- nodes ----------
    async def _input_guard(self, state: State) -> State:
        """Condense the question and mark off-topic ones; the supervisor still picks the route for every question,
        and a direct reply to an off-topic question streams as a full general-chat answer."""
        on_topic, question = await input_guard(self.generator, state["question"], state["history"])
        return {"query": question, "general_chat": not on_topic}

    async def _supervisor(self, state: State) -> State:
        """The LLM picks: rag_agent (search documents), web_agent (search Google), ask back, or chat_agent."""
        allow_clarify = state.get("clarify_rounds", 0) < MAX_CLARIFY
        llm = self.tool_llm if allow_clarify else self.no_ask_llm
        profile_facts = profile_text(state.get("profile"), state.get("goal"))
        route, text = await decide(llm, self.generator, state["query"], state["history"],
                                   allow_clarify=allow_clarify, profile_facts=profile_facts, web=self.web)
        send("route", {"route": route})

        if route == "small_talk":
            return {"route": route, "reply": text}
        if route == "clarify":
            return {"route": route, "clarify_question": text}
        return {"route": route, "query": text}

    async def _clarify(self, state: State) -> State:
        """Pause for the student's answer to the clarifying question, then add both to the history.

        The first interrupt() pauses the graph; on resume the node reruns and interrupt() returns the answer.
        """
        answer = interrupt({"question": state["clarify_question"]})
        # the checkpointer turns tuples into lists: rebuild (role, content) pairs
        history: list[Message] = [(role, content) for role, content in state["history"]]
        history.append(("human", state["question"]))
        history.append(("ai", state["clarify_question"]))
        return {"question": str(answer), "history": history, "clarify_rounds": state.get("clarify_rounds", 0) + 1}

    async def _output_guard(self, state: State) -> State:
        """Check RAG and web answers; direct answers have no sources to check."""
        if state.get("route") not in ("rag", "web"):
            send("done", NO_CHECKS)
            return {}

        answer, points = state["answer"], state["points"]
        send("done", answer_checks(answer, points))
        # the LLM fact check is slow, so it comes after done: the student sees the answer first
        send("verification", await verify_answer(self.generator.llm, answer, points))
        return {}
