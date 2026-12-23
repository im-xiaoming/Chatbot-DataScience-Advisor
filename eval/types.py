"""Row types for eval datasets and answer results."""
from __future__ import annotations

from typing import NotRequired, TypedDict

from rag.generation.types import NameMismatch, SemesterMismatch
from rag.verification.types import VerificationReport


class QARow(TypedDict):
    id: str
    function: str
    question: str
    answer: str                 # reference, read by the judge only
    goal: str | None
    in_scope: bool
    gold_urls: list[str]
    key_facts: list[str]        # "a|b" = either
    history: NotRequired[list[list[str]]]       # follow-ups: [[role, text], ...]
    expected_query: NotRequired[list[str]]


class Judge(TypedDict):
    faithfulness: int
    correctness: int
    reason: str


class AnswerResult(TypedDict):
    id: str
    function: str
    in_scope: bool
    question: str
    query: str                          # after rewrite
    condense_ok: bool | None
    answer: str
    sources: list[str]
    context: str
    source_hit: bool | None
    key_fact_recall: float | None
    missing_facts: list[str]
    facts_in_context: float | None
    failure: str | None                 # "retrieval" | "generation" | None
    cited: list[int]
    invalid_citations: list[int]
    invented_codes: list[str]
    semester_mismatch: list[SemesterMismatch]
    name_mismatch: list[NameMismatch]
    refusal: bool
    refusal_ok: bool
    first_token_ms: int
    total_ms: int
    judge: NotRequired[Judge | None]
    verification: NotRequired[VerificationReport | None]
