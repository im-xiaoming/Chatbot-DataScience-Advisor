"""Generate QA rows (qa.jsonl format) from data/normalized with the LLM; keep a row only if its key facts are verbatim in the passage.

  uv run python -m eval.datasets.build_qa [--per-doc 2] [--limit 5] [--model qwen3.5:4b]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from eval.common import norm

DOCS = Path("data/normalized")
OUT = Path("eval/datasets/qa_generated.jsonl")
FUNCTION = {"career_role": "Vị trí công việc", "market_trend": "Thị trường tuyển dụng",
            "curriculum": "Chọn môn theo học kỳ"}
MIN_CHARS, MAX_CHARS = 300, 3000
# questions that only make sense next to the passage
VAGUE = re.compile(r"tài liệu|bài viết|đoạn|(?:vị trí|công ty|giáo trình|chương trình|báo cáo|danh sách|tin) (?:\w+ )?này", re.I)

PROMPT = """Đây là một đoạn trong tài liệu "{title}" dành cho sinh viên ngành Khoa học dữ liệu IUH.

ĐOẠN:
{passage}

Viết MỘT câu hỏi tự nhiên mà sinh viên sẽ hỏi chatbot, trả lời được chỉ bằng đoạn trên.
Câu hỏi phải tự đủ nghĩa: nêu rõ tên đối tượng (vị trí, công ty, báo cáo, quy định...), không viết "này", "tài liệu", "đoạn".
Trả lời ngắn gọn, và chọn 1-3 ý bắt buộc: cụm từ ngắn (số, ngày, tên, điều kiện) CHÉP NGUYÊN VĂN từ đoạn.
Chỉ trả về một dòng JSON: {{"question": "...", "answer": "...", "key_facts": ["...", "..."]}}"""


def split_doc(text: str) -> tuple[dict[str, str], list[str]]:
    """Front matter and body passages: split on headings, long sections cut to MAX_CHARS, short ones dropped."""
    m = re.match(r"\A---\n(.*?)\n---\n", text, re.S)
    meta = {k: v.strip().strip("'\"") for k, v in re.findall(r"^(\w+):\s*(.+)$", m[1], re.M)} if m else {}
    body = text[m.end():] if m else text
    passages = []
    for sec in re.split(r"\n(?=#{1,3} )", body):
        sec = sec.strip()
        passages += [sec[i:i + MAX_CHARS] for i in range(0, len(sec), MAX_CHARS)]
    return meta, [p for p in passages if len(p) >= MIN_CHARS]


def parse_row(reply: str, passage: str) -> dict[str, Any] | None:
    """LLM JSON -> {question, answer, key_facts}; None unless 1-3 key facts all appear verbatim in passage and answer."""
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", reply, flags=re.S), re.S)
    try:
        d = json.loads(m[0]) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not str(d.get("question", "")).strip() or VAGUE.search(str(d["question"])):
        return None
    facts = [str(f).strip() for f in d.get("key_facts") or [] if str(f).strip()]
    text, answer = norm(passage), norm(str(d.get("answer", "")))
    if not 1 <= len(facts) <= 3 or any(len(re.findall(r"\w", f)) < 3 or len(f) > 80
                                       or norm(f) not in text or norm(f) not in answer for f in facts):
        return None
    return {"question": str(d["question"]).strip(), "answer": str(d.get("answer", "")).strip(), "key_facts": facts}


async def build(llm: Any, per_doc: int, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    paths = sorted(DOCS.rglob("*.md"))[: limit or None]
    for path in paths:
        meta, passages = split_doc(path.read_text(encoding="utf-8"))
        step = max(1, len(passages) // per_doc)  # spread picks across the document
        for i, passage in enumerate(passages[::step][:per_doc]):
            reply = await llm.ainvoke([("human", PROMPT.format(title=meta.get("title", path.stem), passage=passage))])
            row = parse_row(str(reply.content), passage)
            print(("OK " if row else "-- ") + f"{path.stem} #{i}" + (f"  {row['question'][:70]}" if row else ""), flush=True)
            if row:
                rows.append({"id": f"q-{meta.get('doc_id', path.stem)}-{i}",
                             "function": FUNCTION.get(meta.get("category", ""), "Hỏi đáp ngành học"),
                             "goal": None, "question": row["question"], "gold_urls": [meta.get("url", "")],
                             "answer": row["answer"], "key_facts": row["key_facts"], "in_scope": True})
    return rows


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-doc", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N documents only")
    ap.add_argument("--model", default="qwen3.5:4b")
    a = ap.parse_args()
    from agent.models import load_llm_model
    rows = await build(load_llm_model(a.model, temperature=0, reasoning=False, num_ctx=8192), a.per_doc, a.limit)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
