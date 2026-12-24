from __future__ import annotations

import zlib
import logging
import re
from rag.types import ChunkRecord
from collections import Counter
from qdrant_client.models import SparseVector
try:
    from underthesea import word_tokenize
except (ImportError, OSError):
    # Keep the API usable on machines where the optional native tokenizer DLL
    # is blocked by Windows policy. Full Vietnamese segmentation is still
    # preferred when underthesea loads successfully.
    def word_tokenize(text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

logger = logging.getLogger(__name__)

_AVGDL = 256

def search_avgdl(docs: list[ChunkRecord]) -> float:
    global _AVGDL
    s = [len(word_tokenize(d.page_content)) for d in docs]
    _AVGDL = sum(s) / len(s)
    logger.info("Search AVG DL = " + str(_AVGDL))
    return _AVGDL


def _to_int(x: str) -> int:
    return zlib.crc32(x.encode('utf-8'))


def _TF(d: ChunkRecord | str, k1: float = 1.25, b: float = 0.75, avgdl: float = 256):
    if isinstance(d, ChunkRecord): 
        counter = Counter(word_tokenize(d.page_content))
    else:
        counter = Counter(word_tokenize(d))
        
    tf = {
        _to_int(w): (counter[w] * (k1 + 1)) / (counter[w] + k1 * (1 - b  + b * sum(counter.values()) / avgdl))
        for w in counter
    }
    return SparseVector(
        indices=tf.keys(),
        values=tf.values()
    )
