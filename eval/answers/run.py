"""Run a QA dataset through the full RAG pipeline and score the answers.

  uv run python -m eval.answers.run [--judge] [--limit 5] [--only c01,k02] [--qa eval/datasets/qa_followup.jsonl]

Writes eval/out/answers-<tag>.jsonl and .summary.json. Uses api.main, so env config matches the API.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine, Mapping, Sequence
from statistics import mean
from typing import TYPE_CHECKING, Any

from eval.common import is_refusal, key_fact_hits, load_qa, save_json
from eval.verify_metrics import summarize_verification

if TYPE_CHECKING:
    from eval.types import AnswerResult, Judge, QARow
    from rag.generation import Generator
    from rag.generation.types import Point

    Retrieve = Callable[..., Coroutine[Any, Any, list[Point]]]  # api.rag_service.retrieve

JUDGE_PROMPT = """Bạn là giám khảo chấm câu trả lời của chatbot tư vấn học tập. Chấm theo thang 1-5.

faithfulness: câu trả lời chỉ dùng thông tin có trong NGỮ CẢNH (5 = hoàn toàn bám ngữ cảnh, 1 = bịa nhiều).
correctness: câu trả lời đúng và đủ so với ĐÁP ÁN MẪU (5 = đúng đủ, 3 = đúng một phần, 1 = sai).

CÂU HỎI: {question}

ĐÁP ÁN MẪU: {reference}

NGỮ CẢNH (rút gọn):
{context}

CÂU TRẢ LỜI CỦA CHATBOT:
{answer}

Chỉ trả về một dòng JSON, ví dụ: {{"faithfulness": 4, "correctness": 3, "reason": "thiếu ý về tín chỉ"}}"""


_no_catalog_warned = False


def _warn_no_catalog() -> None:
    global _no_catalog_warned
    if not _no_catalog_warned:
        print("Không tìm thấy niên giám, bỏ qua kiểm tra môn học", flush=True)
        _no_catalog_warned = True


def parse_judge(text: str) -> Judge | None:
    """Judge JSON line -> scores; None if unreadable or out of 1-5."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        f, c = int(d["faithfulness"]), int(d["correctness"])
        if 1 <= f <= 5 and 1 <= c <= 5:
            return {"faithfulness": f, "correctness": c, "reason": str(d.get("reason", ""))[:300]}
    except (ValueError, KeyError, TypeError):
        pass
    return None


async def answer_one(row: QARow, retrieve: Retrieve, generator: Generator, k: int) -> AnswerResult:
    """Answer one row like /chat does and compute the automatic metrics."""
    from rag.generation import CourseCheck, default_catalog, extract_citations
    from rag.verification import verify_answer
    t0 = time.perf_counter()
    history: list[tuple[str, str]] = [tuple(h) for h in row.get("history", [])]  # type: ignore[misc]
    question = await generator.condense(row["question"], history)
    found = await retrieve(generator.search_query(question, row.get("goal")), None, k=k)
    points = generator.select_points(found)
    messages = generator.build_messages(question, points, goal=row.get("goal"), history=history)
    answer, first = "", None
    async for text in generator.stream(messages, n_sources=len(points)):
        first = first or time.perf_counter()
        answer += text
    cited, invalid = extract_citations(answer, len(points))
    hits = key_fact_hits(answer, row["key_facts"])
    context = messages[-1][1]
    ctx_hits = key_fact_hits(context, row["key_facts"])
    catalog = default_catalog()
    if catalog is None:
        _warn_no_catalog()
    courses = catalog.check(answer) if catalog else CourseCheck()
    used_urls = [p["url"] for p in points]
    expected = row.get("expected_query")
    return {
        "id": row["id"], "function": row["function"], "in_scope": row["in_scope"], "question": row["question"],
        "query": question,
        "condense_ok": all(key_fact_hits(question, expected)) if expected else None,
        "answer": answer, "sources": used_urls, "context": context,
        "source_hit": bool(set(row["gold_urls"]) & set(used_urls)) if row["in_scope"] else None,
        "key_fact_recall": (sum(hits) / len(hits)) if hits else None,
        "missing_facts": [k for k, h in zip(row["key_facts"], hits) if not h],
        "facts_in_context": (sum(ctx_hits) / len(ctx_hits)) if ctx_hits else None,
        # missing fact: absent from context -> retrieval, else generation
        "failure": (None if not hits or all(hits) else
                    "retrieval" if any(not c for h, c in zip(hits, ctx_hits) if not h) else "generation"),
        "cited": cited, "invalid_citations": invalid,
        "invented_codes": courses.unknown, "semester_mismatch": courses.semester_mismatch,
        "name_mismatch": courses.name_mismatch,
        "refusal": is_refusal(answer, question),
        "refusal_ok": is_refusal(answer, question) if not row["in_scope"] else not is_refusal(answer, question),
        "first_token_ms": round(((first or time.perf_counter()) - t0) * 1000),
        "total_ms": round((time.perf_counter() - t0) * 1000),
        "verification": await verify_answer(generator.llm, answer, points),
    }


async def judge_one(llm: Any, row: QARow, res: AnswerResult) -> Judge | None:
    """LLM judge score, or None on error."""
    prompt = JUDGE_PROMPT.format(question=row["question"], reference=row["answer"],
                                 context=res["context"][:3000], answer=res["answer"][:3000])
    try:
        out = await llm.ainvoke([("human", prompt)])
        return parse_judge(str(out.content))
    except Exception as e:
        print("  giám khảo lỗi:", e)
        return None


def summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics overall and per function; rates use in-scope rows, refusals out-of-scope rows."""
    def agg(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        ins = [r for r in rs if r["in_scope"]]
        outs = [r for r in rs if not r["in_scope"]]
        j = [r["judge"] for r in rs if r.get("judge")]
        s = {
            "n": len(rs),
            "key_fact_recall": round(mean(r["key_fact_recall"] for r in ins), 3) if ins else None,
            "facts_in_context": (round(mean(r["facts_in_context"] for r in ins if r.get("facts_in_context") is not None), 3)
                                 if any(r.get("facts_in_context") is not None for r in ins) else None),
            "fail_retrieval": sum(r.get("failure") == "retrieval" for r in ins),
            "fail_generation": sum(r.get("failure") == "generation" for r in ins),
            "source_hit": round(mean(r["source_hit"] for r in ins), 3) if ins else None,
            "cited_rate": round(mean(bool(r["cited"]) for r in ins), 3) if ins else None,
            "invalid_citations": sum(len(r["invalid_citations"]) for r in rs),
            "condense_ok": (round(mean(r["condense_ok"] for r in rs if r.get("condense_ok") is not None), 3)
                            if any(r.get("condense_ok") is not None for r in rs) else None),
            "invented_codes": sum(len(r.get("invented_codes", [])) for r in rs),
            "semester_mismatch": sum(len(r.get("semester_mismatch", [])) for r in rs),
            "name_mismatch": sum(len(r.get("name_mismatch", [])) for r in rs),
            "answered_in_scope": round(mean(r["refusal_ok"] for r in ins), 3) if ins else None,
            "refused_out_of_scope": round(mean(r["refusal_ok"] for r in outs), 3) if outs else None,
            "first_token_ms_avg": round(mean(r["first_token_ms"] for r in rs)),
            "total_ms_avg": round(mean(r["total_ms"] for r in rs)),
        }
        if j:
            s["faithfulness"] = round(mean(x["faithfulness"] for x in j), 2)
            s["correctness"] = round(mean(x["correctness"] for x in j), 2)
        s.update(summarize_verification(rs))
        return s

    by_fn = defaultdict(list)
    for r in results:
        by_fn[r["function"]].append(r)
    return {"overall": agg(results), "by_function": {k: agg(v) for k, v in sorted(by_fn.items())}}


async def main() -> None:
    ap = argparse.ArgumentParser()
    # only used to name the output files
    ap.add_argument("--retriever", choices=["qdrant"], default="qdrant")
    ap.add_argument("--llm", choices=["ollama"], default="ollama")
    ap.add_argument("--qa", default="eval/datasets/qa.jsonl")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N câu đầu để thử nhanh")
    ap.add_argument("--only", default="", help="chỉ chạy các id, ví dụ c01,k02")
    ap.add_argument("--judge", action="store_true", help="dùng LLM chấm faithfulness/correctness")
    a = ap.parse_args()

    from api.main import generator, llm, retrieve

    rows = load_qa(a.qa)
    if a.only:
        rows = [r for r in rows if r["id"] in a.only.split(",")]
    if a.limit:
        rows = rows[: a.limit]

    results, errors = [], []
    for i, row in enumerate(rows, 1):
        res = None
        for attempt in range(3):  # Ollama may crash on low RAM and restart
            try:
                res = await answer_one(row, retrieve, generator, a.k)
                break
            except Exception as e:
                print(f"  lỗi {row['id']} lần {attempt + 1}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                await asyncio.sleep(15)
        if res is None:
            errors.append(row["id"])
            continue
        if a.judge and row["in_scope"]:
            res["judge"] = await judge_one(llm, row, res)
        mark = "OK " if res["refusal_ok"] and (res["key_fact_recall"] in (None, 1.0)) else "-- "
        print(f"{mark}[{i}/{len(rows)}] {row['id']} recall={res['key_fact_recall']} "
              f"hit={res['source_hit']} {res['total_ms']}ms  {row['question'][:60]}", flush=True)
        results.append(res)

    tag = f"{a.retriever}-{a.llm}" + ("" if a.qa == "eval/datasets/qa.jsonl" else "-" + os.path.basename(a.qa).split(".")[0])
    summary: dict[str, Any] = {"config": vars(a), "errors": errors, "summary": summarize(results)}
    if errors:
        print("Các câu lỗi sau 3 lần thử (không tính vào chỉ số):", ", ".join(errors))
    save_json(f"answers-{tag}.summary.json", summary)
    with open(f"eval/out/answers-{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary["summary"]["overall"], ensure_ascii=False, indent=2))
    print(f"Chi tiết: eval/out/answers-{tag}.jsonl  ·  Tổng hợp: eval/out/answers-{tag}.summary.json")


if __name__ == "__main__":
    asyncio.run(main())
