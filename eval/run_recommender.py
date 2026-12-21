"""Chấm thuật toán gợi ý (advisor/recommend.py) trên bộ đề lộ trình eval/qa_roadmap.jsonl, không cần Ollama/Qdrant.

Mỗi câu: extract_profile(câu hỏi) -> recommend -> lộ trình có cấu trúc -> validate_roadmap, cùng các chỉ số với
eval/run_roadmap.py (bản chấm chatbot LLM) để so sánh trực tiếp:

  profile_ok            trích đúng khoá, học kỳ cần lập và nghề từ câu hỏi
  valid_course_rate     mã trong lộ trình có trong kế hoạch đúng khoá
  semester_ok_rate      môn xếp đúng học kỳ kế hoạch
  prereq_violations     vi phạm học trước / tiên quyết / song hành
  credit_violations     học kỳ chính ngoài [12, 30] tín chỉ
  must_include_recall   môn bắt buộc của các học kỳ được hỏi có trong lộ trình
  should_include_hit    môn gợi ý cho nghề (tài liệu IUH, chỉ khoá 2023) có trong lộ trình
  must_not_include_hits môn khoá khác / học kỳ khác bị xếp vào các học kỳ được hỏi
  roadmap_valid         validate_roadmap không có lỗi mức error

Chạy:  uv run python -m eval.run_recommender            # in bảng, ghi eval/out/roadmap/recommender.summary.json
       uv run python -m eval.run_recommender --compare eval/out/roadmap/roadmap-qwen3_5_4b.summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from advisor.mapping import load_mapping
from advisor.profile import extract_profile, merge_profile
from advisor.recommend import recommend
from rag.verification.roadmap import validate_roadmap

OUT_DIR = Path("eval/out/roadmap")
KEYS = ["valid_course_rate", "semester_ok_rate", "prereq_violations", "credit_violations", "must_include_recall",
        "should_include_hit", "must_not_include_hits", "roadmap_valid_rate"]


def score_case(row: Mapping[str, Any]) -> dict[str, Any]:
    m = load_mapping()
    t0 = time.perf_counter()
    upd = extract_profile(row["question"])
    profile = merge_profile(None, upd)
    rec = recommend(profile)
    ms = (time.perf_counter() - t0) * 1000
    rm = rec.roadmap()
    res = validate_roadmap(rm)
    st = res["stats"]
    placed = [c for s in rm["semesters"] for c in s["courses"]]
    must, should = row["must_include"], row["should_include"]
    return {
        "id": row["id"], "cohort": row["cohort"], "goal": row["goal"], "semesters": row["semesters"],
        "profile_ok": (upd.cohort == row["cohort"] and upd.target_semesters == row["semesters"]
                       and upd.career_goal == m.find_career(row["goal"])),
        "roadmap": rm, "violations": res["violations"],
        "n_courses": st["n_courses"],
        "valid_course_rate": round(st["valid_courses"] / st["n_courses"], 3) if st["n_courses"] else None,
        "semester_ok_rate": round(st["semester_ok"] / st["valid_courses"], 3) if st["valid_courses"] else None,
        "prereq_violations": st["prereq_violations"], "credit_violations": st["credit_violations"],
        "must_include_recall": round(sum(c in placed for c in must) / len(must), 3) if must else None,
        "missing_required": [c for c in must if c not in placed],
        "should_include_hit": round(sum(c in placed for c in should) / len(should), 3) if should else None,
        "must_not_include_hits": sorted({c for c in placed if c in row["must_not_include"]}),
        "roadmap_valid": res["valid"], "ms": round(ms, 1),
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def agg(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        def avg(k: str) -> float | None:
            xs = [r[k] for r in rs if r.get(k) is not None]
            return round(mean(xs), 3) if xs else None
        return {"n": len(rs), "profile_ok_rate": round(mean(r["profile_ok"] for r in rs), 3),
                "valid_course_rate": avg("valid_course_rate"), "semester_ok_rate": avg("semester_ok_rate"),
                "prereq_violations": sum(r["prereq_violations"] for r in rs),
                "credit_violations": sum(r["credit_violations"] for r in rs),
                "must_include_recall": avg("must_include_recall"), "should_include_hit": avg("should_include_hit"),
                "must_not_include_hits": sum(len(r["must_not_include_hits"]) for r in rs),
                "roadmap_valid_rate": round(mean(r["roadmap_valid"] for r in rs), 3),
                "ms_avg": round(mean(r["ms"] for r in rs), 1)}
    by: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault(f"cohort_{r['cohort']}", []).append(r)
    return {"overall": agg(rows), **{k: agg(v) for k, v in sorted(by.items())}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="eval/qa_roadmap.jsonl")
    ap.add_argument("--compare", default="", help="summary.json của eval.run_roadmap (chatbot LLM) để so sánh")
    a = ap.parse_args(argv)
    rows = [json.loads(line) for line in open(a.qa, encoding="utf-8") if line.strip()]
    results = [score_case(r) for r in rows]
    summary = summarize(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "recommender.summary.json").write_text(
        json.dumps({"qa": a.qa, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT_DIR / "recommender.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in results:
        flag = "" if r["roadmap_valid"] and not r["missing_required"] else "  <-- " + json.dumps(
            {"missing": r["missing_required"], "violations": [v["code"] for v in r["violations"]]}, ensure_ascii=False)
        print(f"{r['id']} {r['cohort']} {r['goal'][:20]:20s} HK{r['semesters']} môn={r['n_courses']:2d} "
              f"recall={r['must_include_recall']} hợp_lệ={r['roadmap_valid']}{flag}")
    ov = summary["overall"]
    other = {}
    if a.compare:
        other = json.loads(Path(a.compare).read_text(encoding="utf-8"))["summary"]["overall"]
    print("\n| Chỉ số | Thuật toán gợi ý" + (" | Chatbot LLM |" if other else " |"))
    print("|---|---|" + ("---|" if other else ""))
    for k in ["profile_ok_rate", *KEYS, "ms_avg"]:
        print(f"| {k} | {ov.get(k)}" + (f" | {other.get(k, other.get('total_ms_avg') if k == 'ms_avg' else '–')} |"
                                         if other else " |"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
