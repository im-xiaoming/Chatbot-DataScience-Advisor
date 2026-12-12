"""Tìm kiếm thật trên Qdrant bằng code của nhóm 3 và 5 (bước "tìm kiếm" trong luồng RAG của api/main.py).

Dùng khi RETRIEVER=qdrant; cần Qdrant đang chạy và collection "QQ" đã nạp bằng pipline.py.
strategy: "hybrid" (mặc định, dense + sparse gộp RRF), "dense" hoặc "sparse" — dùng để so sánh trong eval.
Biến môi trường: EMBED_CPU (mặc định 1, xem chú thích bên dưới).
"""
from __future__ import annotations

import os
import logging

from config import EmbeddingsConfig
from db import create_qdrant_client
from rag.generation.types import Point
from rag.sparse import sparse_query
from rag.retrieval import MetadataFilter, QdrantSearch
from rag.retrieval.relevance import passes_dense_relevance

COLLECTION = "QQ"  # trùng với --collection_name khi chạy pipline.py
logger = logging.getLogger(__name__)

# EMBED_CPU=1 (mặc định): model embedding câu hỏi chạy trên CPU với ngữ cảnh nhỏ để Ollama giữ được cả
# model embedding lẫn model chat trong bộ nhớ. Không có cờ này, GPU 4 GB không chứa nổi cả hai nên mỗi câu hỏi
# Ollama phải dỡ/nạp lại 2 model (~16 s). Vector gần như trùng bản GPU (cosine 0,998). Đặt EMBED_CPU=0 để tắt.
STRATEGY = os.getenv("RETRIEVAL_STRATEGY", "hybrid")
_cfg = EmbeddingsConfig()
embedder = None
if STRATEGY != "sparse":
    from langchain_ollama import OllamaEmbeddings

    if _cfg.model_provider == "ollama":
        # Avoid importing the native underthesea CRF extension on Windows when Ollama embeddings are used.
        embed_options = {"num_gpu": 0, "num_ctx": 512} if os.getenv("EMBED_CPU", "1") == "1" else {}
        embedder = OllamaEmbeddings(model=_cfg.model_name, **embed_options)
    else:
        from rag.embeddings.embedding import ModelEmbeddings

        embedder = ModelEmbeddings(config=_cfg)
# Truyền hàm tạo client (không phải client): lớp QdrantModel của nhóm tự gọi hàm này khi tìm kiếm lần đầu.
# mypy báo sai kiểu ở dòng này vì QdrantSearch khai báo collection_name: int và client chỉ nhận AsyncQdrantClient
# (lỗi khai báo kiểu trong rag/retrieval, đã ghi ở eval/BUGS_FOR_TEAM.md).
searcher = QdrantSearch(collection_name=COLLECTION, client=create_qdrant_client)


async def retrieve(question: str, filters: MetadataFilter | None = None, k: int = 5,
    strategy: str = STRATEGY, min_dense_score: float | None = None) -> list[Point]:
    """Tìm k chunk liên quan nhất tới câu hỏi.

    Args:
        question: câu tìm kiếm (đã qua Generator.search_query).
        filters: lọc theo metadata (category, publisher, ngày ban hành, hiệu lực...); None = không lọc.
        k: số chunk trả về. API dùng TOP_K=8 (xem api/main.py).
        strategy: "hybrid" | "dense" | "sparse".

    Returns:
        Payload của từng chunk kèm "score", theo thứ tự điểm giảm dần.

    Raises:
        ValueError: strategy không hợp lệ.
        RuntimeError: QdrantSearch trả None (nó nuốt lỗi kết nối và chỉ ghi log).
    """
    flt = filters.to_qdrant() if filters else None
    sparse = sparse_query(question)
    if strategy == "hybrid":
        if embedder is None:
            raise RuntimeError("Hybrid retrieval cần model embedding")
        query_vector = (
            await embedder.aembedding_query(question)
            if hasattr(embedder, "aembedding_query")
            else await embedder.aembed_query(question)
        )
        res = await searcher.hybrid_search(
            query_vector=query_vector, sparse_vector=sparse,
            limit=k, dense_filter=flt, sparse_filter=flt,
        )
        if min_dense_score is not None:
            dense_res = await searcher.search(
                query_vector=query_vector, query_filter=flt, limit=1, mode="dense",
            )
            best_dense = dense_res.points[0].score if dense_res and dense_res.points else None
            if not passes_dense_relevance(best_dense, min_dense_score):
                logger.info("No usable evidence: best dense score is below the configured threshold.")
                return []
    elif strategy == "dense":
        if embedder is None:
            raise RuntimeError("Dense retrieval cần model embedding")
        query_vector = (
            await embedder.aembedding_query(question)
            if hasattr(embedder, "aembedding_query")
            else await embedder.aembed_query(question)
        )
        res = await searcher.search(query_vector=query_vector,
                                    query_filter=flt, limit=k, mode="dense")
        if min_dense_score is not None:
            best_dense = res.points[0].score if res and res.points else None
            if not passes_dense_relevance(best_dense, min_dense_score):
                return []
    elif strategy == "sparse":
        # QdrantSearch.search bắt buộc có query_vector; ở chế độ sparse nó chỉ dùng sparse_vector
        res = await searcher.search(query_vector=sparse, sparse_vector=sparse,
                                    query_filter=flt, limit=k, mode="sparse")
    else:
        raise ValueError(f"strategy không hợp lệ: {strategy}")
    if res is None:  # QdrantSearch nuốt lỗi và trả None
        raise RuntimeError("Qdrant search thất bại, xem log của rag.retrieval")
    return [{**p.payload, "score": p.score} for p in res.points]  # type: ignore[typeddict-item]  # payload Qdrant là dict tuỳ ý, đúng khoá của Point do pipline.py nạp
