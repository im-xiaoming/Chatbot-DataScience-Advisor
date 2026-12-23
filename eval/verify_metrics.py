"""Aggregate LLM verification reports into metrics (shared by answers and roadmap evals)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any


def summarize_verification(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """{} if no row was LLM-verified."""
    # None = LLM failed; a dict without "checker" is an old rule-based report
    tried = [r for r in rows if "verification" in r
             and (r["verification"] is None or r["verification"].get("checker") == "llm")]
    vs = [r["verification"] for r in tried if r["verification"]]
    if not tried:
        return {}
    cited = sum(v["citations"]["n_cited_claims"] for v in vs)
    return {
        "verified_n": len(vs),
        "verify_failed": len(tried) - len(vs),
        "citation_precision": round(sum(v["citations"]["supported"] for v in vs) / cited, 3) if cited else None,
        "citation_partial_rate": round(sum(v["citations"]["partial"] for v in vs) / cited, 3) if cited else None,
        "cited_claims": cited,
        "unsupported_claims": sum(v["citations"]["unsupported_claims"] for v in vs),
        "uncited_claims": sum(v["citations"]["uncited_claims"] for v in vs),
        "meta_claims": sum(v["citations"]["meta_claims"] for v in vs),
        "answers_with_wrong_facts": sum(any(c["wrong"] for c in v["claims"]) for v in vs),
        "verified_ok_rate": round(mean(v["ok"] for v in vs), 3) if vs else None,
    }
