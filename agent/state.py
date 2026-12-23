"""Graph state and shared types of the agent."""
from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any, Literal, TypedDict

from rag.generation.generator import Message
from rag.generation.types import Point

Event = tuple[str, dict[str, Any]]
Route = Literal["small_talk", "rag", "web", "clarify"]
Retrieve = Callable[..., Coroutine[Any, Any, list[Point]]]  # retrieve(query, filters, k=...)
MAX_CLARIFY = 2  # max clarifying questions per user question


class State(TypedDict, total=False):
    """State passed between graph nodes."""

    question: str                 # the student's message
    history: list[Message]        # (role, content) pairs
    goal: str | None              # career goal
    profile: dict[str, str | None] | None  # saved profile (cohort, notes), kept across conversations
    route: Route                  # chosen by the agent node
    reply: str                    # direct answer (small_talk route)
    answer: str                   # streamed answer, for output_guard
    general_chat: bool            # off-topic: answer with the model, no tools
    query: str                    # standalone question used for search (rag and web routes)
    points: list[Point]           # chunks picked for the RAG prompt
    topic: str                    # intent of the standalone question, before the goal is added
    clarify_question: str         # clarifying question (clarify route)
    clarify_rounds: int           # clarifying questions asked so far
