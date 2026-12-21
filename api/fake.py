"""Demo retrieval and responses for running the web app without model services."""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace

from rag.generation.types import Point


def _build_chunks() -> list[Point]:
    from config import RecursiveCharacterTextSplitterConfig
    from rag.ingestion.loaders import Record, Splitter

    _, chunks = Splitter(recursive_config=RecursiveCharacterTextSplitterConfig()).split_documents(
        "./data/normalized/"
    )
    records = Record.build_chunk_records(chunks)
    return [json.loads(record.data.model_dump_json()) for record in records]


_CHUNKS: list[Point] | None = None


async def fake_retrieve(
    question: str,
    category: str | list[str] | None = None,
    k: int = 5,
) -> list[Point]:
    global _CHUNKS
    if _CHUNKS is None:
        _CHUNKS = _build_chunks()
    categories = set(category) if isinstance(category, list) else {category} if category else None
    words = {word for word in re.findall(r"\w+", question.lower()) if len(word) > 1}
    pool = [chunk for chunk in _CHUNKS if categories is None or chunk["category"] in categories]

    def score(chunk: Point) -> float:
        text = (chunk["title"] + " " + chunk["page_content"]).lower()
        return sum(word in text for word in words) / (len(words) or 1)

    ranked: list[Point] = []
    seen: set[str] = set()
    for chunk in sorted(pool, key=score, reverse=True):
        content = chunk["page_content"]
        if content in seen:
            continue
        seen.add(content)
        ranked.append({**chunk, "score": round(score(chunk), 3)})
        if len(ranked) >= k:
            break
    return ranked


class FakeLLM:
    async def ainvoke(self, messages: Sequence[tuple[str, str]]) -> SimpleNamespace:
        return SimpleNamespace(content=messages[-1][1].split("CÂU HỎI MỚI:")[-1].strip())

    async def astream(self, messages: Sequence[tuple[str, str]]) -> AsyncIterator[SimpleNamespace]:
        context = messages[-1][1]
        titles = re.findall(r"^\[(\d+)\] ([^\n—(]+)", context, flags=re.M)
        rows = "\n".join(f"| [{number}] | {title.strip()} |" for number, title in titles)
        answer = (
            "> *Chế độ demo: câu trả lời mẫu, chưa gọi Ollama.*\n\n"
            "### Tài liệu tìm được\n\n| Số | Tài liệu |\n|---|---|\n"
            f"{rows or '| - | Không tìm thấy tài liệu |'}\n\n"
            "Đây là bản xem thử giao diện; nội dung tư vấn thật cần bật Ollama và Qdrant."
        )
        for piece in re.findall(r".{1,8}", answer, flags=re.S):
            await asyncio.sleep(0.01)
            yield SimpleNamespace(content=piece)
