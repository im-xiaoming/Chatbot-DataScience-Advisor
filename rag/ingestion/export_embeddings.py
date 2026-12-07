import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_ollama import OllamaEmbeddings

from rag.types import ChunkRecord


def export_embeddings(
    chunks: list[ChunkRecord], model_name: str, output: Path
) -> None:
    if not chunks:
        raise ValueError("Không có chunk để tạo embedding")

    chunk_ids = {chunk.chunk_id for chunk in chunks}
    if len(chunk_ids) != len(chunks):
        raise ValueError("Có chunk_id bị trùng")
    if any(not chunk.page_content.strip() for chunk in chunks):
        raise ValueError("Có chunk rỗng")

    model = OllamaEmbeddings(model=model_name)
    dimension = None
    temp_path = None

    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, delete=False
        ) as stream:
            temp_path = Path(stream.name)
            start = 0
            while start < len(chunks):
                batch_size = 5 if start == 0 else 16
                batch = chunks[start:start + batch_size]
                try:
                    vectors = model.embed_documents(
                        [chunk.page_content for chunk in batch]
                    )
                except Exception as error:
                    raise RuntimeError(
                        f"Ollama lỗi ở lô bắt đầu tại chunk {start + 1}"
                    ) from error

                if len(vectors) != len(batch):
                    raise ValueError(f"Sai số lượng vector ở lô tại chunk {start + 1}")

                for chunk, vector in zip(batch, vectors, strict=True):
                    if dimension is None:
                        dimension = len(vector)
                    if not vector or len(vector) != dimension or not all(
                        isfinite(value) for value in vector
                    ):
                        raise ValueError(f"Vector không hợp lệ: {chunk.chunk_id}")

                    record = chunk.model_dump(mode="json")
                    record["embedding_model"] = model_name
                    record["embedding"] = vector
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")

                start += len(batch)
                print(f"Đã tạo embedding cho {start}/{len(chunks)} chunk")

        temp_path.replace(output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    print(f"Đã xuất {len(chunks)} vector, {dimension} chiều vào {output}")
