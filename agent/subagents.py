"""Sub-agents the supervisor (agent/agent.py) hands a turn to. Each is its own compiled LangGraph sub-graph.

    chat_agent: respond                        answer directly, no documents
    rag_agent:  search_documents -> generate   answer from the official documents, with [n] citations

Both read and write the supervisor's State, and stream (event, data) pairs through send().
"""
from __future__ import annotations

import asyncio
from typing import Any

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from agent.state import Retrieve, State
from rag.generation import Generator, detect_intent
from rag.generation.types import Point
from rag.retrieval import MetadataFilter

# Default categories for graduation questions when the student set no filter.
_GRADUATION_CATEGORIES = ["regulation", "academic_notice", "curriculum"]


def send(event: str, data: Any) -> None:
    """Send one (event, data) pair to Agent.run(), which turns it into SSE."""
    get_stream_writer()((event, data))


def _single_path(*nodes: tuple[str, Any]) -> Any:
    """Compile a sub-graph that runs the nodes in order."""
    g = StateGraph(State)
    previous = START
    for name, fn in nodes:
        g.add_node(name, fn)
        g.add_edge(previous, name)
        previous = name
    g.add_edge(previous, END)
    return g.compile()


class ChatAgent:
    """Small talk and off-topic chat: no search, no citations."""

    def __init__(self, generator: Generator, extra: str = "") -> None:
        self.generator = generator
        self.extra = extra  # added to the chat prompt, e.g. that Google search is available
        self.graph = _single_path(("respond", self._respond))

    async def _respond(self, state: State) -> State:
        if not state.get("general_chat"):  # the supervisor already wrote the reply
            send("token", {"token": state["reply"]})
            return {"answer": state["reply"]}

        question = state.get("query") or state["question"]
        tokens = self.generator.stream_general(question, state["history"],
                                               profile=state.get("profile"), goal=state.get("goal"),
                                               extra=self.extra)
        answer = ""
        async for token in tokens:
            answer += token
            send("token", {"token": token})
        return {"answer": answer}


class RagAgent:
    """Academic questions: search (+ rerank) the official documents, then stream a cited answer.

    Args:
        retrieve: async search, called as retrieve(query, filters, k=k).
        top_k: chunks fetched per question.
        reranker: if set, fetch 2 x top_k and let the cross-encoder keep top_k.
    """

    def __init__(self, generator: Generator, retrieve: Retrieve, *, top_k: int = 8, reranker: Any = None) -> None:
        self.generator = generator
        self.retrieve = retrieve
        self.top_k = top_k
        self.reranker = reranker
        self.graph = _single_path(("search_documents", self._search_documents), ("generate", self._generate))

    async def _search_documents(self, state: State) -> State:
        """Search (+ rerank), pick chunks that fit the context, send the source list."""
        gen = self.generator
        query = await gen.standalone_query(state["question"], state.get("query", ""), state["history"])
        if query != state["question"]:
            send("query", {"query": query})

        topic = detect_intent(query)
        search_text = gen.search_query(query, state.get("goal"), topic=topic)
        found = await self._retrieve(query, search_text, self._filters(topic))
        points = gen.select_points(found)

        send("sources", {"intent": topic, "sources": [_source_info(p) for p in points]})
        return {"query": query, "points": points, "topic": topic}

    async def _generate(self, state: State) -> State:
        """Stream the answer grounded in the chunks, with [n] citations."""
        gen, points = self.generator, state["points"]
        messages = gen.build_messages(state["query"], points, goal=state.get("goal"), history=state["history"],
                                      topic=state["topic"], profile=state.get("profile"))
        answer = ""
        async for text in gen.stream(messages, n_sources=len(points)):
            answer += text
            send("token", {"token": text})
        return {"answer": answer}

    @staticmethod
    def _filters(topic: str) -> MetadataFilter | None:
        """Graduation questions search only rule and curriculum documents."""
        if topic == "graduation":
            return MetadataFilter(category=_GRADUATION_CATEGORIES)
        return None

    async def _retrieve(self, query: str, search_text: str, filters: MetadataFilter | None) -> list[Point]:
        """Without a reranker fetch top_k; with one fetch 2 x top_k and let the cross-encoder keep top_k."""
        if not self.reranker:
            return await self.retrieve(search_text, filters, k=self.top_k)
        found = await self.retrieve(search_text, filters, k=self.top_k * 2)
        # the cross-encoder is CPU/GPU heavy: run it in a thread
        return await asyncio.to_thread(self.reranker.rerank, query, found, self.top_k)


def _source_info(point: Point) -> dict[str, Any]:
    """What the frontend shows for one source."""
    return {
        "title": point["title"],
        "url": point["url"],
        "category": point["category"],
        "section_path": point.get("section_path") or [],
        "score": point.get("score"),
        "snippet": point["page_content"][:280],
    }
