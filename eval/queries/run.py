"""Score topic detection on standalone questions, or (--live) the router and rewrite with Ollama."""
import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from eval.common import key_fact_hits, load_qa
from rag.generation import detect_intent


def cases(split):
    source = {r["id"]: r for r in load_qa() + load_qa("eval/datasets/qa_followup.jsonl")}
    for label in load_qa("eval/datasets/query_cases.jsonl"):
        if label["split"] == split:
            yield {**source.get(label["id"], {}), **label}


def scores(rows, expected, actual):
    matrix = Counter((r[expected], r[actual]) for r in rows)
    labels = sorted({r[expected] for r in rows})
    f1 = []
    for label in labels:
        target = sum(v for (a, b), v in matrix.items() if a == label)
        predicted = sum(v for (a, b), v in matrix.items() if b == label)
        f1.append(2 * matrix[label, label] / (target + predicted))
    return {"n": len(rows), "correct": sum(matrix[t, t] for t in labels),
            "macro_f1": round(sum(f1) / len(f1), 3) if f1 else None,
            "matrix": {a: {b: n for (t, b), n in matrix.items() if t == a} for a in labels}}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--ids", nargs="+", help="Chọn một số ID trong tập đã chỉ định")
    parser.add_argument("--output", type=Path, help="Ghi kết quả từng câu và số đo ra JSON")
    args = parser.parse_args()
    selected = [r for r in cases(args.split) if not args.ids or r["id"] in args.ids]
    if not selected or (args.ids and set(args.ids) != {r["id"] for r in selected}):
        parser.error("Kiểm tra lại ID và tập đã chọn.")
    if args.live:
        from agent.agent import Agent
        from api.main import generator

        async def empty_retrieve(question, filters, k):
            return []

        agent = Agent(generator, empty_retrieve)
    rows = []
    for case in selected:
        route, query, topic = None, case["question"], None
        if args.live:
            async for event, data in agent.run(query, case.get("history", [])):
                if event == "route":
                    route = data["route"]
                elif event == "query":
                    query = data["query"]
                elif event == "sources":
                    topic = data["intent"]
        elif case["route"] == "rag" and not case.get("history"):
            topic = detect_intent(query)
        else:
            continue
        row = dict(id=case["id"], expected_route=case["route"], route=route,
                   expected_topic=case.get("topic"), topic=topic, query=query)
        if args.live and case["route"] == "rag":
            row["preserved"] = (route == "rag" and all(key_fact_hits(query, case["must_preserve"]))
                                and not any(key_fact_hits(query, case.get("must_drop", []))))
        rows.append(row)
    summary = {"topic": scores([r for r in rows if r["expected_topic"]], "expected_topic", "topic")}
    if args.live:
        summary["route"] = scores(rows, "expected_route", "route")
        checks = [r["preserved"] for r in rows if "preserved" in r]
        summary["preserved"] = {"correct": sum(checks), "n": len(checks)}
    print(json.dumps(summary, ensure_ascii=False))
    if args.output:
        args.output.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False,
                                         indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
