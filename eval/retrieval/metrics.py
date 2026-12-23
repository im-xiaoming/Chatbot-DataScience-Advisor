"""Retrieval metrics over document urls."""


def recall_at_k(gold: set[str], got: list[str], k: int) -> float:
    return len(gold & set(got[:k])) / len(gold)


def hit_at_k(gold: set[str], got: list[str], k: int) -> float:
    return float(bool(gold & set(got[:k])))


def mrr(gold: set[str], got: list[str]) -> float:
    for rank, url in enumerate(got, 1):
        if url in gold:
            return 1 / rank
    return 0.0
