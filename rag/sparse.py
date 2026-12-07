"""Lightweight sparse-vector helpers that do not load the ML runtime."""
from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client.models import SparseVector


def sparse_query(text: str, avgdl: float = 256) -> SparseVector:
    tokens = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    counts = Counter(tokens)
    total = sum(counts.values())
    weights = {
        zlib.crc32(token.encode("utf-8")): (count * 2.25)
        / (count + 1.25 * (0.25 + 0.75 * total / avgdl))
        for token, count in counts.items()
    }
    indices = sorted(weights)
    values = [weights[index] for index in indices]
    return SparseVector(indices=indices, values=values)
