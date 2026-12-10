"""Chạy bộ đề lộ trình (eval/qa_roadmap.jsonl) qua chatbot thật rồi chấm lộ trình trong câu trả lời.

Mỗi câu: Agent (agent/agent.py, dựng y như api/main.py: cùng generator, retrieve, TOP_K, reranker) trả lời ->
extract_roadmap (đọc học kỳ + mã môn) -> validate_roadmap (đúng khoá, học kỳ, tiên quyết, tín chỉ, tự chọn)
-> verify_answer (trích dẫn, số liệu, mã môn).

Chạy (cấu hình như khi đo các mô hình: embedding trên CPU để LLM có đủ VRAM):
  $env:EMBED_CPU='1'; $env:NUM_CTX='8192'; $env:TOP_K='8'; $env:RERANK='0'
  uv run python -m eval.run_roadmap --limit 3        # thử trước, in thời gian dự kiến cho cả bộ
  uv run python -m eval.run_roadmap                  # cả bộ
  uv run python -m eval.run_roadmap --only r01,r07

Chỉ số mỗi câu (gộp trong summarize_roadmap):
  (lộ trình được chấm = các học kỳ câu hỏi hỏi tới; môn nhắc ở học kỳ khác chỉ dùng cho must_include_recall)
  valid_course_rate     mã trong lộ trình có trong kế hoạch đúng khoá / số môn trích được
  semester_ok_rate      môn xếp đúng học kỳ kế hoạch / số môn hợp lệ
  prereq_violations     số vi phạm học trước / tiên quyết / song hành (chỉ theo dependencies trong JSON)
  credit_violations     số học kỳ chính ngoài [12, 30] tín chỉ (không tính học kỳ cuối)
  must_include_recall   môn bắt buộc của các học kỳ được hỏi có trong lộ trình (ở bất kỳ học kỳ nào)
  should_include_hit    môn gợi ý cho nghề (chỉ khoá 2023) có trong lộ trình; None nếu câu không có gợi ý
  must_not_include_hits số môn khoá khác / học kỳ khác bị xếp vào các học kỳ được hỏi
  roadmap_valid         validate_roadmap không có lỗi mức error
  citation_precision    như eval/verify_metrics.py (trích dẫn được nguồn đỡ)
Kết quả: eval/out/roadmap/roadmap-<model>.jsonl (từng câu) và .summary.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from eval.verify_metrics import summarize_verification
from rag.verification import verify_answer
from rag.verification.roadmap import extract_roadmap, validate_roadmap

OUT_DIR = Path("eval/out/roadmap")


def load_roadmap_qa(path: str = "eval/qa_roadmap.jsonl") -> list[dict[str, Any]]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def score_answer(row: Mapping[str, Any], answer: str, points: Sequence[Any]) -> dict[str, Any]:
    """Chấm một câu trả lời lộ trình (không gọi LLM): trích lộ trình, kiểm tra, kiểm chứng và tính chỉ số."""
    full = extract_roadmap(answer, row["cohort"], row.get("goal"))
    # chỉ chấm các học kỳ được hỏi: môn nhắc ở học kỳ khác (thường là "đã học ở HK3") không tính tín chỉ / tự chọn
    rm = {**full, "semesters": [s for s in full["semesters"] if s["semester"] in row["semesters"]]}
    res = validate_roadmap(rm)
    st = res["stats"]
    placed = [c for s in full["semesters"] for c in s["courses"]]
    in_scope = [c for s in rm["semesters"] for c in s["courses"]]
    must, should = row["must_include"], row["should_include"]
    return {
        "roadmap": rm, "roadmap_full": full, "roadmap_check": res,
        "n_courses": st["n_courses"],
        "valid_course_rate": round(st["valid_courses"] / st["n_courses"], 3) if st["n_courses"] else None,
        "semester_ok_rate": round(st["semester_ok"] / st["valid_courses"], 3) if st["valid_courses"] else None,
        "prereq_violations": st["prereq_violations"],
        "credit_violations": st["credit_violations"],
        "must_include_recall": round(sum(c in placed for c in must) / len(must), 3) if must else None,
        "missing_required": [c for c in must if c not in placed],
        "should_include_hit": round(sum(c in placed for c in should) / len(should), 3) if should else None,
        "must_not_include_hits": sorted({c for c in in_scope if c in row["must_not_include"]}),
        "roadmap_valid": res["valid"],
        "verification": verify_answer(answer, points, row["cohort"], row["question"]),
    }


def summarize_roadmap(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Trung bình các tỉ lệ (bỏ câu None), tổng các số đếm, theo toàn bộ và theo khoá."""
    def agg(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        def avg(k: str) -> float | None:
            xs = [r[k] for r in rs if r.get(k) is not None]
            return round(mean(xs), 3) if xs else None
        v = summarize_verification(rs)
        return {
            "n": len(rs),
            "extracted_rate": round(mean(r["n_courses"] > 0 for r in rs), 3) if rs else None,
            "valid_course_rate": avg("valid_course_rate"), "semester_ok_rate": avg("semester_ok_rate"),
            "prereq_violations": sum(r["prereq_violations"] for r in rs),
            "credit_violations": sum(r["credit_violations"] for r in rs),
            "must_include_recall": avg("must_include_recall"), "should_include_hit": avg("should_include_hit"),
            "must_not_include_hits": sum(len(r["must_not_include_hits"]) for r in rs),
            "roadmap_valid_rate": round(mean(r["roadmap_valid"] for r in rs), 3) if rs else None,
            "citation_precision": v.get("citation_precision"),
            "unsupported_claims": v.get("unsupported_claims"),
            "total_ms_avg": round(mean(r["total_ms"] for r in rs)) if rs and "total_ms" in rs[0] else None,
        }
    by: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault(f"cohort_{r['cohort']}", []).append(r)
    return {"overall": agg(rows), **{k: agg(v) for k, v in sorted(by.items())}}


async def ask(agent_cls: Any, generator: Any, retrieve: Any, top_k: int, reranker: Any,
              row: Mapping[str, Any]) -> tuple[str, list[Any], str, dict[str, Any]]:
    """Hỏi chatbot một câu; trả (câu trả lời, các chunk đã đưa vào ngữ cảnh, route, sự kiện done).

    Bọc hàm retrieve để giữ lại các chunk tìm được; chunk trong ngữ cảnh = generator.select_points(found)
    (đúng phép chọn mà node search_documents dùng; khi có reranker thì bọc cả bước rerank).
    """
    found: list[Any] = []

    async def spy(q: str, filters: Any, k: int = 8) -> list[Any]:
        res = await retrieve(q, filters, k=k)
        found[:] = res
        return res

    class SpyReranker:
        def rerank(self, q: str, pts: list[Any], k: int) -> list[Any]:
            res = reranker.rerank(q, pts, k)
            found[:] = res
            return res

    agent = agent_cls(generator, spy, top_k=top_k, reranker=SpyReranker() if reranker else None)
    answer, route, done = "", "", {}
    async for name, data in agent.run(row["question"], [], goal=row.get("goal")):
        if name == "token":
            answer += data["token"]
        elif name == "route":
            route = data["route"]
        elif name == "done":
            done = data
    return answer, generator.select_points(found) if route == "rag" else [], route, done


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="eval/qa_roadmap.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.environ.setdefault("EMBED_CPU", "1")
    from agent.agent import Agent
    from api.main import NUM_CTX, RERANK, TOP_K, _cfg, generator, reranker, retrieve

    rows = load_roadmap_qa(a.qa)
    if a.only:
        rows = [r for r in rows if r["id"] in a.only.split(",")]
    total_rows = len(rows)
    if a.limit:
        rows = rows[: a.limit]
    print(f"Model {_cfg.model_name} · NUM_CTX={NUM_CTX} TOP_K={TOP_K} RERANK={RERANK} · {len(rows)} câu", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = _cfg.model_name.replace(":", "_").replace(".", "_") + ("-thu" if a.limit else "")
    results, errors, t_start = [], [], time.perf_counter()
    for i, row in enumerate(rows, 1):
        res = None
        for attempt in range(3):  # Ollama đôi khi hết RAM rồi tự khởi động lại runner
            try:
                t0 = time.perf_counter()
                answer, points, route, done = await ask(Agent, generator, retrieve, TOP_K, reranker, row)
                res = {"id": row["id"], "cohort": row["cohort"], "goal": row["goal"], "semesters": row["semesters"],
                       "question": row["question"], "route": route, "answer": answer,
                       "sources": [p["url"] for p in points], **score_answer(row, answer, points),
                       "total_ms": round((time.perf_counter() - t0) * 1000)}
                break
            except Exception as e:
                print(f"  lỗi {row['id']} lần {attempt + 1}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                await asyncio.sleep(15)
        if res is None:
            errors.append(row["id"])
            continue
        results.append(res)
        print(f"[{i}/{len(rows)}] {row['id']} {row['cohort']} {row['goal'][:16]:16s} môn={res['n_courses']:2d} "
              f"recall={res['must_include_recall']} hợp_lệ={res['roadmap_valid']} "
              f"trích_dẫn={res['verification']['citations']['citation_precision']} {res['total_ms'] / 1000:.0f}s",
              flush=True)
    elapsed = time.perf_counter() - t_start
    summary = {"config": {"model": _cfg.model_name, "num_ctx": NUM_CTX, "top_k": TOP_K, "rerank": RERANK,
                          "qa": a.qa, "limit": a.limit}, "errors": errors, "elapsed_s": round(elapsed),
               "summary": summarize_roadmap(results)}
    (OUT_DIR / f"roadmap-{tag}.summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    with (OUT_DIR / f"roadmap-{tag}.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary["summary"]["overall"], ensure_ascii=False, indent=2))
    if a.limit and results:
        per = elapsed / len(results)
        print(f"Trung bình {per:.0f} s/câu -> cả bộ {total_rows} câu dự kiến ~{per * total_rows / 60:.0f} phút")
    print(f"Chi tiết: {OUT_DIR}/roadmap-{tag}.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
