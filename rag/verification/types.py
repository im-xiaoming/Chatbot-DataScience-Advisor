"""Result types of the LLM verifier. VerificationReport is sent in the SSE "verification" event and saved in eval rows."""
from __future__ import annotations

from typing import Literal, TypedDict


class ClaimCheck(TypedDict):
    """Verdict for one sentence, bullet or table row of the answer."""

    text: str
    citations: list[int]            # valid [n] in the sentence
    status: str                     # supported | partial | unsupported | uncited | meta
    reason: str                     # Vietnamese, shown in the UI
    evidence: dict[str, str]        # "n" -> quote from source [n]
    wrong: list[str]                # numbers, dates, codes or names of the sentence the sources lack or contradict


class CitationSummary(TypedDict):
    n_claims: int
    n_cited_claims: int             # cited claims, meta excluded
    supported: int
    partial: int
    unsupported_claims: int
    citation_precision: float | None
    uncited_claims: int
    meta_claims: int


class VerificationReport(TypedDict):
    checker: Literal["llm"]         # tells new reports from the old rule-based ones in saved eval files
    claims: list[ClaimCheck]
    citations: CitationSummary
    ok: bool                        # no unsupported claim and no wrong fact
