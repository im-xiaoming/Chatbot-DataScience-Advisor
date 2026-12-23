"""Answer checks.

verify   LLM verification of an answer against its cited sources
plan     the curriculum plans of each cohort
roadmap  rule checks of a study roadmap against the plan
"""
from .types import VerificationReport
from .verify import split_context, summarize_claims, verify_answer

__all__ = ["VerificationReport", "split_context", "summarize_claims", "verify_answer"]
