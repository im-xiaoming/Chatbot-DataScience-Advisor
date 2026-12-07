"""Import exported dense embeddings and build sparse vectors in Qdrant.

Example: python -m rag.ingestion.import_embeddings --input data/embeddings.jsonl --collection QQ
"""
from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path

from qdrant_client import AsyncQdrantClient, models

from rag.types import ChunkRecord
from rag.sparse import sparse_query

DENSE, SPARSE = "dense", "sparse"
NAMESPACE = uuid.UUID("6a030adf-b105-467e-aebc-515b8d9c153c")


def make_point(record: ChunkRecord, dense: list[float]) -> models.PointStruct:
    point_id = uuid.uuid5(NAMESPACE, (record.chunk_id + record.page_content).encode("utf-8"))
    return models.PointStruct(
        id=point_id,
        vector={DENSE: dense, SPARSE: sparse_query(record.page_content)},
        payload=record.model_dump(mode="json"),
    )


async def import_file(input_path: Path, collection: str, url: str | None) -> int:
    records: list[ChunkRecord] = []
    vectors: list[list[float]] = []
    for line_no, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        vector = raw.pop("embedding", None)
        raw.pop("embedding_model", None)
        if not isinstance(vector, list) or not vector:
            raise ValueError(f"Dòng {line_no}: thiếu embedding")
        records.append(ChunkRecord(**raw))
        vectors.append(vector)
    if not records:
        raise ValueError("Tệp embedding không có bản ghi")
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1:
        raise ValueError(f"Vector không cùng số chiều: {sorted(dimensions)}")

    client = AsyncQdrantClient(url=url or "http://127.0.0.1:6333")
    try:
        if not await client.collection_exists(collection):
            await client.create_collection(
                collection_name=collection,
                vectors_config={DENSE: models.VectorParams(size=dimensions.pop(), distance=models.Distance.COSINE)},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            payload_fields = {
                "doc_id": models.PayloadSchemaType.KEYWORD,
                "category": models.PayloadSchemaType.KEYWORD,
                "publisher": models.PayloadSchemaType.KEYWORD,
                "authority": models.PayloadSchemaType.KEYWORD,
                "language": models.PayloadSchemaType.KEYWORD,
                "region": models.PayloadSchemaType.KEYWORD,
            }
            for field, schema in payload_fields.items():
                await client.create_payload_index(
                    collection_name=collection, field_name=field, field_schema=schema, wait=True
                )
        else:
            info = await client.get_collection(collection)
            dense = info.config.params.vectors
            if not isinstance(dense, dict) or DENSE not in dense or dense[DENSE].size not in dimensions:
                raise ValueError(f"Collection {collection} hiện có vector config không tương thích")

        points = [make_point(record, vector) for record, vector in zip(records, vectors, strict=True)]
        for offset in range(0, len(points), 100):
            await client.upsert(collection_name=collection, points=points[offset:offset + 100], wait=True)
        return len(points)
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/embeddings.jsonl"))
    parser.add_argument("--collection", default="QQ")
    parser.add_argument("--url", default="http://127.0.0.1:6333")
    args = parser.parse_args()
    count = asyncio.run(import_file(args.input, args.collection, args.url))
    print(f"Đã nạp {count} chunk vào Qdrant collection {args.collection}")


if __name__ == "__main__":
    main()
