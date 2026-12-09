import argparse
import asyncio

from config import EmbeddingsConfig, RecursiveCharacterTextSplitterConfig
from db import create_qdrant_client
from rag.embeddings import ModelEmbeddings, SparseEmbedding
from rag.ingestion.indexer import QdrantIndexer
from rag.ingestion.loaders import Splitter
from rag.types import ChunkRecord, DocRecord
from utils import save_to_db


DOCUMENTS_GLOB_PATH = "./data/normalized/"


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection_name", default="QQ")
    parser.add_argument("--review-only", action="store_true")
    args = parser.parse_args()

    splitter = Splitter(recursive_config=RecursiveCharacterTextSplitterConfig())
    documents, chunks = splitter.split_documents(
        DOCUMENTS_GLOB_PATH, review_only=args.review_only, checked_only=True
    )
    if args.review_only:
        return
    if not chunks:
        raise ValueError("No checked documents to index.")

    docs = [DocRecord(**{**d.metadata, "page_content": d.page_content}) for d in documents]
    records = [ChunkRecord(**{**c.metadata, "page_content": c.page_content}) for c in chunks]
    await save_to_db(docs=docs, chunks=records)

    embedder = ModelEmbeddings(config=EmbeddingsConfig())
    indexer = QdrantIndexer(collection_name=args.collection_name, client=create_qdrant_client)
    try:
        await indexer.create_collection()
        for start in range(0, len(records), 16):
            batch = records[start:start + 16]
            dense = await embedder.aembedding_documents([c.page_content for c in batch])
            sparse = SparseEmbedding(batch).build_sparses()
            await indexer.upsert(indexer.build_points(batch, dense, sparse))
    finally:
        if indexer.client is not None:
            await indexer.client.close()


if __name__ == "__main__":
    asyncio.run(main())
