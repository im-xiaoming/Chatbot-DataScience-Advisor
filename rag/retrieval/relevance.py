"""Small helpers for deciding whether dense retrieval found usable evidence. Before cross-encoder."""
from __future__ import annotations
from config import DEFAULT_MIN_DENSE_SCORE


def passes_dense_relevance(score: float | None, minimum: float = DEFAULT_MIN_DENSE_SCORE) -> bool:
    """Return whether a Qdrant cosine score clears the configured evidence floor."""
    return score is not None and score >= minimum
