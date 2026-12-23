"""Agent guardrails: input_guard is the first graph node, output_guard the last.

input_guard   topic gate before the LLM agent: off-topic questions skip tools and retrieval.
output_guard  checks a RAG answer after it is streamed: citations and course codes (in done), then the LLM
              fact check rag.verification.verify_answer (its own event, after done).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rag.generation import Generator, default_catalog, extract_citations
from rag.generation.generator import Message
from rag.generation.scope import is_advisor_scope
from rag.generation.types import Point

NO_CHECKS: dict[str, Any] = {"cited": [], "invalid_citations": [], "course_check": None}


async def input_guard(generator: Generator, question: str, history: Sequence[Message]) -> tuple[bool, str]:
    """Return (on_topic, question). The question is condensed with history when needed, so "môn đó" finds its topic."""
    if is_advisor_scope(question):
        return True, question
    question = await generator.condense(question, history)
    return is_advisor_scope(question), question


def answer_checks(answer: str, points: Sequence[Point]) -> dict[str, Any]:
    """Fast rule checks sent in the done event: cited/invalid [n] and course codes vs the curriculum."""
    cited, invalid = extract_citations(answer, len(points))
    catalog = default_catalog()
    return {"cited": cited, "invalid_citations": invalid,
            "course_check": catalog.check(answer).as_dict() if catalog else None}

