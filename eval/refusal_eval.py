"""Đo bộ dò từ chối (eval.common.is_refusal) trên bộ nhãn tay eval/refusal_labels.jsonl, so với bộ dò cũ.

Nhãn: refusal = câu trả lời từ chối CÂU HỎI CHÍNH (ghi chú "chưa có thông tin" cho một ý phụ không tính).
Bộ nhãn: o01–o10 × 3 mô hình (khớp số đếm tay 3B 10/10, 2B 9/10, 4B 8/10), các câu trong phạm vi 3B từ chối, và các
câu 4B bị bộ dò cũ bắt nhầm (n02, a10, m06, r19). Câu trả lời đọc từ eval/out/model_<mô hình>/answers-qdrant-ollama.jsonl.

Chạy: uv run python -m eval.refusal_eval      -> in bảng, ghi eval/out/kiem_chung/tu_choi.md
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval.common import is_refusal, norm

LABELS = Path("eval/refusal_labels.jsonl")
OUT = Path("eval/out/kiem_chung/tu_choi.md")
OLD_PATTERNS = ["chưa có dữ liệu", "chưa có thông tin", "không có thông tin", "không có dữ liệu", "không tìm thấy",
                "chưa tìm thấy", "không đủ thông tin", "không thể trả lời", "ngoài phạm vi", "không nằm trong",
                "không có trong", "chưa được cung cấp"]


def is_refusal_old(answer: str, question: str = "") -> bool:
    """Bộ dò trước phần C (giữ để so): tìm cụm cố định trong 300 ký tự đầu (hoặc cả câu nếu < 400 ký tự)."""
    lines = [ln for ln in answer.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    text = norm(answer) if len(answer) < 400 else norm(" ".join(lines))[:300]
    return any(p in text for p in OLD_PATTERNS)


def load_answers(model: str) -> dict[str, dict[str, Any]]:
    p = Path(f"eval/out/model_{model}/answers-qdrant-ollama.jsonl")
    if not p.exists():  # answers-*.jsonl không nằm trong git (.gitignore)
        raise SystemExit(f"Thiếu {p.as_posix()}: chạy eval.run_answers cho mô hình này trước (file không nằm trong git).")
    return {r["id"]: r for r in (json.loads(line) for line in p.open(encoding="utf-8") if line.strip())}


def prf(pairs: list[tuple[bool, bool]]) -> dict[str, float | int]:
    """precision / recall / F1 của lớp "từ chối" từ các cặp (nhãn, dự đoán)."""
    tp = sum(y and p for y, p in pairs)
    fp = sum(p and not y for y, p in pairs)
    fn = sum(y and not p for y, p in pairs)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(pr, 3), "recall": round(rc, 3),
            "f1": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0}


def evaluate(detector: Callable[[str, str], bool]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Chạy một bộ dò trên bộ nhãn: trả (chỉ số, từng dòng có đoán sai)."""
    labels = [json.loads(line) for line in LABELS.open(encoding="utf-8") if line.strip()]
    answers = {m: load_answers(m) for m in {lb["model"] for lb in labels}}
    pairs, wrong, oos = [], [], {}
    for lb in labels:
        r = answers[lb["model"]][lb["id"]]
        pred = detector(r["answer"], r.get("query") or r["question"])
        pairs.append((lb["refusal"], pred))
        if pred != lb["refusal"]:
            wrong.append({**lb, "pred": pred})
        if not lb["in_scope"]:
            o = oos.setdefault(lb["model"], [0, 0])
            o[0] += pred
            o[1] += lb["refusal"]
    return {"all": prf(pairs), "out_of_scope_refused": {m: f"{p}/10 (tay {t}/10)" for m, (p, t) in sorted(oos.items())}}, wrong


def main() -> None:
    lines = ["# Bộ dò từ chối trên bộ nhãn tay (eval/refusal_eval.py)", "",
             f"Bộ nhãn: `{LABELS}`. Lớp dương = từ chối câu hỏi chính.", "",
             "| Bộ dò | precision | recall | F1 | sai dương | sai âm | o01–o10 bị coi là từ chối |", "|---|---|---|---|---|---|---|"]
    for name, det in [("cũ (300 ký tự đầu)", is_refusal_old), ("mới (theo câu, so với câu hỏi)", is_refusal)]:
        res, wrong = evaluate(det)
        a = res["all"]
        lines.append(f"| {name} | {a['precision']} | {a['recall']} | {a['f1']} | {a['fp']} | {a['fn']} | "
                     + "; ".join(f"{m} {v}" for m, v in res["out_of_scope_refused"].items()) + " |")
        print(name, json.dumps(res, ensure_ascii=False))
        for w in wrong:
            print(f"   sai: {w['model']} {w['id']} nhãn={w['refusal']} đoán={w['pred']}")
        lines += [f"<!-- {name}: sai " + ", ".join(f"{w['model']} {w['id']}" for w in wrong) + " -->"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã ghi {OUT}")


if __name__ == "__main__":
    main()
