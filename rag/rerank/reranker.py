from __future__ import annotations

from collections.abc import Callable, Sequence

from rag.generation.types import Point
from rag.rerank.cross_encoder import CrossEncoder

Scorer = Callable[[list[tuple[str, str]]], Sequence[float]]


def _load_scorer() -> Scorer:
    from config import CrossEncoderConfig
    model = CrossEncoder(CrossEncoderConfig())
    return lambda pairs: model(pairs).tolist()


class Reranker:
    
    def __init__(self, scorer: Scorer | None = None, batch_size: int = 8) -> None:
        self._scorer = scorer
        self.batch_size = batch_size

    @property
    def scorer(self) -> Scorer:
        if self._scorer is None:
            self._scorer = _load_scorer()
        return self._scorer

    def rerank(self, query: str, points: list[Point], top_k: int) -> list[Point]:
        if not points:
            return []
        pairs = [(query, p.get("page_content", "")) for p in points]
        scores: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            scores.extend(float(s) for s in self.scorer(pairs[i:i + self.batch_size]))
        ranked = sorted(zip(points, scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [{**p, "retrieval_score": p.get("score"), "score": round(s, 4)} for p, s in ranked]
