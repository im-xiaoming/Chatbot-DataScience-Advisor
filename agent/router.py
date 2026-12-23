"""Route choice for the agent node: one tool-calling LLM turn, plus rule fallbacks for a small model.

Steps in decide():
  1. A short question with no subject at the start of a chat -> ask back, no LLM call.
  2. Ask the LLM to call one tool.
  3. Turn the tool call into a route. If the LLM fails or answers oddly, fall back to RAG.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from agent.prompt import AGENT_PROMPT
from agent.prompt.prompt import WEB_PROMPT
from agent.state import Route
from agent.tools import ask_user, reply, search_documents, search_web
from rag.generation import Generator
from rag.generation.generator import Message, normalize_query

logger = logging.getLogger(__name__)

# Short questions with no subject, e.g. "môn đó học kỳ mấy". With history, the LLM resolves the reference instead.
_MISSING_SUBJECT = re.compile(
    r"(?:điều kiện (?:là gì|thế nào)|(?:môn|học phần) (?:đó|này) "
    r"(?:cần học trước môn gì|học (?:ở )?học kỳ mấy|bao nhiêu tín chỉ)|"
    r"nộp (?:cái đó|cái này) ở đâu|(?:khi nào hết hạn|hạn chót là khi nào))"
)
# If the LLM calls no tool but the question has one of these words, search anyway.
_ACADEMIC_TERMS = re.compile(
    r"\b(?:học phí|học bổng|học phần|học kỳ|tốt nghiệp|tuyển sinh|thôi học|chuẩn đầu ra|"
    r"quy chế|môn học|tiên quyết|tuyển dụng)\b", re.I
)
_PROFILE_HEADER = "HỒ SƠ SINH VIÊN (sinh viên tự kể ở các lần trò chuyện trước):"


async def decide(llm: Any, generator: Generator, question: str, history: Sequence[Message], *,
                 allow_clarify: bool = True, profile_facts: str = "", web: bool = False) -> tuple[Route, str]:
    """Return ("small_talk", answer), ("rag", search query), ("web", search query) or ("clarify", question).

    The rag query is empty when the LLM failed; the search node then rewrites the question itself.
    llm must already have the tools bound (without ask_user when allow_clarify is False).
    """
    normalized = normalize_query(question).casefold().rstrip(" ?!.")

    if allow_clarify and not history:
        ask_back = _missing_subject_question(normalized)
        if ask_back:
            return "clarify", ask_back

    messages: list[Message] = [
        ("system", _system_prompt(profile_facts, web)),
        *generator.recent_history(history),
        ("human", question),
    ]
    try:
        response = await llm.ainvoke(messages)
    except Exception:
        logger.exception("Agent LLM failed; falling back to RAG.")
        return "rag", ""

    calls = {call["name"]: call["args"] for call in response.tool_calls}

    if search_documents.name in calls:
        return "rag", _arg(calls, search_documents.name, "query")

    if web and _arg(calls, search_web.name, "query"):
        return "web", _arg(calls, search_web.name, "query")

    if allow_clarify:
        ask_back = _arg(calls, ask_user.name, "question")
        if ask_back:
            return "clarify", ask_back

    if not calls and _ACADEMIC_TERMS.search(normalized):
        return "rag", ""

    # The model sometimes writes the answer as plain text instead of calling reply.
    answer = _strip_think(_arg(calls, reply.name, "answer") or str(response.content))
    if not answer:
        return "rag", ""
    return "small_talk", answer


def _missing_subject_question(normalized: str) -> str | None:
    """A fixed question to ask back when the question has no subject, else None."""
    if not _MISSING_SUBJECT.fullmatch(normalized):
        return None
    if normalized.startswith(("môn ", "học phần ")):
        return "Bạn đang hỏi về môn học nào?"
    if normalized.startswith("điều kiện"):
        return "Bạn hỏi điều kiện của việc gì: nhận học bổng hay xét tốt nghiệp?"
    return "Bạn đang hỏi về thủ tục nào?"


def _system_prompt(profile_facts: str, web: bool = False) -> str:
    prompt = f"{AGENT_PROMPT}\n\n{WEB_PROMPT}" if web else AGENT_PROMPT
    if not profile_facts:
        return prompt
    return f"{prompt}\n\n{_PROFILE_HEADER}\n{profile_facts}"


def _arg(calls: dict[str, dict[str, Any]], tool_name: str, key: str) -> str:
    """One argument of a tool call, stripped; "" if the tool was not called."""
    value = calls.get(tool_name, {}).get(key) or ""
    return str(value).strip()


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
