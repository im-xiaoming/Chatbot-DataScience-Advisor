"""Bảng số liệu và biểu đồ cho báo cáo kiểm chứng (eval/out/kiem_chung/).

Đọc:
  eval/out/model_*/answers-qdrant-ollama[-qa_followup].verified.summary.json   (eval.reverify)
  eval/out/roadmap/roadmap-<model>.summary.json và .jsonl                        (eval.run_roadmap)
  eval/out/verify/<model>.json                                                   (eval.verify_saved, số liệu)
  eval/out/model_*/answers-qdrant-ollama.rescored.summary.json                   (eval.rescore, từ chối)
Ghi:
  eval/out/kiem_chung/so_lieu.md        bảng số liệu (để chép vào bao_cao.md)
  eval/out/kiem_chung/charts/*.png      biểu đồ (matplotlib, Arial, nền trắng, số trên cột)
Chạy: uv run python -m eval.verify_report
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("eval/out/kiem_chung")
COLORS = ["#000052", "#5170FF", "#B8C6FF"]
plt.rcParams.update({"font.family": "Arial", "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})
# qwen3.5:4b: bản chép answers-*.jsonl từ lượt eval/out/final148 (24/11); file .jsonl không nằm trong git
MODELS = [("qwen2.5:3b", "model_qwen2_5_3b"), ("qwen3.5:2b", "model_qwen3_5_2b"), ("qwen3.5:4b", "model_qwen3_5_4b")]
SETS = [("148 câu", "answers-qdrant-ollama"), ("hỏi nối tiếp", "answers-qdrant-ollama-qa_followup")]
ROADMAP_MODEL = "qwen3_5_4b"

CIT_ROWS = [("citation_precision", "Trích dẫn được nguồn đỡ (citation_precision)", "pct"),
            ("citation_partial_rate", "Trích dẫn chỉ đỡ một phần", "pct"),
            ("cited_claims", "Số mệnh đề có trích dẫn được chấm", "int"),
            ("supported_nearby_claims", "Mệnh đề đỡ bởi nguồn trích cùng đoạn (supported_nearby)", "int"),
            ("unsupported_claims", "Mệnh đề trích dẫn mà nguồn không đỡ", "int"),
            ("meta_claims", "Câu meta: từ chối / hướng dẫn liên hệ (không chấm)", "int"),
            ("wrong_source", "Trích nhầm nguồn (nguồn khác mới đúng)", "int"),
            ("uncited_factual_claims", "Mệnh đề có số liệu/mã môn không ghi nguồn", "int"),
            ("numbers_not_in_context", "Con số không có trong ngữ cảnh", "int"),
            ("answers_with_outside_numbers", "Số câu có con số ngoài ngữ cảnh", "int"),
            ("invented_codes", "Mã môn bịa — bộ chấm cũ", "int"),
            ("invented_codes_v2", "Mã môn bịa — bộ chấm mới", "int"),
            ("name_mismatch", "Mã ghép sai tên — bộ chấm cũ", "int"),
            ("name_mismatch_v2", "Mã ghép sai tên — bộ chấm mới", "int"),
            ("other_cohort_codes", "Mã của khoá khác", "int"),
            ("verified_ok_rate", "Câu không có lỗi kiểm chứng (verified_ok_rate)", "pct")]
FACT_ROWS = [("facts_total", "Số dữ kiện (số, ngày, tiền, %, mã môn)", "int"),
             ("facts_supported", "supported (có ở nguồn [n] của vế)", "int"),
             ("facts_supported_nearby", "supported_nearby (nguồn trích cùng đoạn)", "int"),
             ("facts_role_mismatch", "role_mismatch (đúng số, có thể sai vai trò)", "int"),
             ("facts_derived", "derived (phép tính đơn giản từ số có nguồn)", "int"),
             ("facts_wrong_citation", "wrong_citation (chỉ có ở nguồn không trích)", "int"),
             ("facts_unsupported", "unsupported (không nguồn nào có)", "int"),
             ("fact_support_rate", "Dữ kiện có nguồn / tính được", "pct"),
             ("answers_with_unsupported_fact", "Câu có ≥ 1 dữ kiện unsupported", "pct")]
VERIFY_NAMES = {"qwen2.5:3b": "qwen2_5_3b", "qwen3.5:2b": "qwen3_5_2b", "qwen3.5:4b": "qwen3_5_4b"}
RM_ROWS = [("extracted_rate", "Trích được lộ trình", "pct"), ("valid_course_rate", "Mã môn đúng khoá", "pct"),
           ("semester_ok_rate", "Môn xếp đúng học kỳ", "pct"), ("must_include_recall", "Có đủ môn bắt buộc", "pct"),
           ("should_include_hit", "Có môn gợi ý theo nghề (2023)", "pct"),
           ("roadmap_valid_rate", "Lộ trình hợp lệ (không lỗi mức error)", "pct"),
           ("citation_precision", "Trích dẫn được nguồn đỡ", "pct"),
           ("prereq_violations", "Vi phạm học trước/tiên quyết", "int"),
           ("credit_violations", "Vi phạm 12–30 tín chỉ", "int"),
           ("must_not_include_hits", "Môn khoá/kỳ khác lẫn vào", "int"),
           ("unsupported_claims", "Mệnh đề trích dẫn nguồn không đỡ", "int"),
           ("total_ms_avg", "Thời gian trung bình (s)", "sec")]


def fmt(v: Any, kind: str) -> str:
    if v is None:
        return "—"
    if kind == "pct":
        return f"{v * 100:.1f}%".replace(".", ",")
    if kind == "sec":
        return f"{v / 1000:.0f}"
    return str(v)


def load_reverify() -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for name, d in MODELS:
        for sname, stem in SETS:
            p = Path("eval/out") / d / f"{stem}.verified.summary.json"
            if p.exists():
                out[(name, sname)] = json.loads(p.read_text(encoding="utf-8"))["summary"]["overall"]
    return out


def bars(labels: list[str], series: list[tuple[str, list[float | None]]], title: str, fname: str, *,
         pct: bool, note: str = "") -> None:
    fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(labels) + 2), 4.6))
    w = 0.8 / len(series)
    for i, (name, ys) in enumerate(series):
        pos = [k + (i - (len(series) - 1) / 2) * w for k in range(len(labels))]
        vals = [0 if y is None else (y * 100 if pct else y) for y in ys]
        b = ax.bar(pos, vals, w * 0.95, color=COLORS[i % len(COLORS)], label=name)
        for rect, y in zip(b, ys):
            txt = "—" if y is None else (f"{y * 100:.0f}%" if pct else f"{y:g}")
            ax.annotate(txt, (rect.get_x() + rect.get_width() / 2, rect.get_height()), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    if pct:
        ax.set_ylim(0, 110)
        ax.set_ylabel("%")
    ax.set_title(title, fontsize=12, loc="left")
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=9)
    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    (OUT / "charts").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "charts" / fname, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rv = load_reverify()
    md = ["# Số liệu kiểm chứng (sinh bởi eval/verify_report.py)", ""]
    cols = [k for k in rv]
    md += ["## Chấm lại offline các câu trả lời đã lưu (eval.reverify)", "",
           "| Chỉ số | " + " | ".join(f"{m} · {s}" for m, s in cols) + " |",
           "|---|" + "---|" * len(cols)]
    for key, label, kind in CIT_ROWS:
        md.append(f"| {label} | " + " | ".join(fmt(rv[c].get(key), kind) for c in cols) + " |")
    md += ["", ("qwen3.5:4b: chấm trên bản chép answers-*.jsonl của lượt eval/out/final148 (24/11); "
                "các file .jsonl không nằm trong git, chỉ có .summary.json."), ""]

    facts = {m: json.loads(p.read_text(encoding="utf-8"))["summary"] for m, v in VERIFY_NAMES.items()
             if (p := Path("eval/out/verify") / f"{v}.json").exists()}
    if facts:
        fm = list(facts)
        md += ["## Kiểm chứng số liệu theo phạm vi trích dẫn (eval.verify_saved, bộ 148 câu)", "",
               "| Chỉ số | " + " | ".join(fm) + " |", "|---|" + "---|" * len(fm)]
        md += [f"| {label} | " + " | ".join(fmt(facts[m].get(key), kind) for m in fm) + " |"
               for key, label, kind in FACT_ROWS]
        md.append("")
        fk = [("facts_supported_nearby", "supported_nearby"), ("facts_role_mismatch", "role_mismatch"),
              ("facts_derived", "derived"), ("facts_wrong_citation", "wrong_citation"),
              ("facts_unsupported", "unsupported")]
        bars([lbl for _, lbl in fk], [(m, [facts[m].get(k, 0) for k, _ in fk]) for m in fm],
             "Trạng thái dữ kiện số (trừ supported) — bộ 148 câu", "6_so_lieu.png", pct=False,
             note="Số dữ kiện: " + ", ".join(f"{m} {facts[m]['facts_total']}" for m in fm)
                  + ". supported_nearby, derived không tính là lỗi; role_mismatch là cảnh báo nhẹ.")

    refusal = {}
    for name, d in MODELS:
        rp = Path("eval/out") / d / "answers-qdrant-ollama.rescored.summary.json"
        if rp.exists():
            refusal[name] = json.loads(rp.read_text(encoding="utf-8"))["summary"]["overall"]
    if refusal:
        rm = list(refusal)
        md += ["## Từ chối (eval.rescore với is_refusal mới, bộ 148 câu)", "",
               "| Chỉ số | " + " | ".join(rm) + " |", "|---|" + "---|" * len(rm),
               "| Trả lời câu trong phạm vi (answered_in_scope) | "
               + " | ".join(fmt(refusal[m].get("answered_in_scope"), "pct") for m in rm) + " |",
               "| Từ chối câu ngoài phạm vi (refused_out_of_scope) | "
               + " | ".join(fmt(refusal[m].get("refused_out_of_scope"), "pct") for m in rm) + " |",
               "", "Độ chính xác bộ nhận diện từ chối so với nhãn tay: eval/out/kiem_chung/tu_choi.md.", ""]
        bars(["trả lời câu\ntrong phạm vi", "từ chối câu\nngoài phạm vi"],
             [(m, [refusal[m].get("answered_in_scope"), refusal[m].get("refused_out_of_scope")]) for m in rm],
             "Trả lời / từ chối đúng — bộ 148 câu (is_refusal mới)", "7_tu_choi.png", pct=True)

    main_set = [(m, rv.get((m, "148 câu"))) for m, _ in MODELS if (m, "148 câu") in rv]
    if main_set:
        names = [m for m, _ in main_set]
        bars(["citation_precision", "đỡ một phần", "câu không lỗi"],
             [(m, [s["citation_precision"], s["citation_partial_rate"], s["verified_ok_rate"]]) for m, s in main_set],
             "Kiểm chứng trích dẫn — bộ 148 câu", "1_trich_dan.png", pct=True,
             note=f"Số mệnh đề có trích dẫn được chấm: " + ", ".join(f"{m} {s['cited_claims']}" for m, s in main_set))
        keys = [("unsupported_claims", "nguồn không đỡ"), ("wrong_source", "trích nhầm nguồn"),
                ("uncited_factual_claims", "số liệu không\nghi nguồn"), ("numbers_not_in_context", "số ngoài\nngữ cảnh")]
        bars([lbl for _, lbl in keys], [(m, [s[k] for k, _ in keys]) for m, s in main_set],
             "Số lỗi kiểm chứng — bộ 148 câu", "2_so_loi.png", pct=False)
        bars(["mã bịa\n(bộ cũ)", "mã bịa\n(bộ mới)", "ghép sai tên\n(bộ cũ)", "ghép sai tên\n(bộ mới)"],
             [(m, [s["invented_codes"], s["invented_codes_v2"], s["name_mismatch"], s["name_mismatch_v2"]])
              for m, s in main_set],
             "Lỗi mã môn: bộ chấm cũ (course_check) và bộ mới — bộ 148 câu", "3_ma_mon.png", pct=False,
             note="Bộ mới bắt thêm mã không theo dạng 2xxxxxx trong cột \"Mã\" và tên không khớp mã.")
        _ = names

    rm_sum = Path("eval/out/roadmap") / f"roadmap-{ROADMAP_MODEL}.summary.json"
    if rm_sum.exists():
        rs = json.loads(rm_sum.read_text(encoding="utf-8"))
        groups = [("Toàn bộ", rs["summary"]["overall"])] + [
            (f"Khoá {k[-4:]}", v) for k, v in rs["summary"].items() if k.startswith("cohort_")]
        md += ["## Bộ đề lộ trình (eval.run_roadmap, qwen3.5:4b)", "",
               f"Cấu hình: {json.dumps(rs['config'], ensure_ascii=False)}; lỗi: {rs['errors'] or 'không'}; "
               f"tổng thời gian {rs['elapsed_s'] // 60} phút.", "",
               "| Chỉ số | " + " | ".join(f"{g} (n={v['n']})" for g, v in groups) + " |",
               "|---|" + "---|" * len(groups)]
        for key, label, kind in RM_ROWS:
            md.append(f"| {label} | " + " | ".join(fmt(v.get(key), kind) for _, v in groups) + " |")
        pk = ["valid_course_rate", "semester_ok_rate", "must_include_recall", "should_include_hit",
              "roadmap_valid_rate", "citation_precision"]
        lbl = ["mã đúng\nkhoá", "đúng\nhọc kỳ", "đủ môn\nbắt buộc", "môn gợi ý\nnghề (2023)", "lộ trình\nhợp lệ",
               "trích dẫn\nđược đỡ"]
        bars(lbl, [(g, [v.get(k) for k in pk]) for g, v in groups], "Bộ đề lộ trình — qwen3.5:4b",
             "4_lo_trinh.png", pct=True, note="Khoá 2026 không có tài liệu gợi ý môn theo nghề nên không có cột thứ tư.")
        rm_rows = Path("eval/out/roadmap") / f"roadmap-{ROADMAP_MODEL}.jsonl"
        if not rm_rows.exists():  # .jsonl không nằm trong git (.gitignore): chỉ có bảng tổng hợp
            md += ["", f"Chi tiết từng câu cần {rm_rows.as_posix()} (chạy eval.run_roadmap; không nằm trong git)."]
            (OUT / "so_lieu.md").write_text("\n".join(md) + "\n", encoding="utf-8")
            print(f"Đã ghi {OUT / 'so_lieu.md'} và {OUT / 'charts'} (thiếu {rm_rows.as_posix()}, bỏ bảng từng câu)")
            return
        rows = [json.loads(line) for line in rm_rows.open(encoding="utf-8") if line.strip()]
        cnt = Counter(v["code"] for r in rows for v in r["roadmap_check"]["violations"])
        order = [c for c, _ in cnt.most_common()]
        if order:
            bars(order, [("số vi phạm", [cnt[c] for c in order])], "Vi phạm lộ trình theo loại — 24 câu",
                 "5_vi_pham_lo_trinh.png", pct=False)
        md += ["", "Vi phạm theo loại: " + ", ".join(f"{c} {n}" for c, n in cnt.most_common()), "",
               "| id | khoá | nghề | học kỳ | số môn | đủ bắt buộc | hợp lệ | vi phạm |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            vs = Counter(v["code"] for v in r["roadmap_check"]["violations"])
            md.append(f"| {r['id']} | {r['cohort']} | {r['goal']} | {r['semesters']} | {r['n_courses']} | "
                      f"{fmt(r['must_include_recall'], 'pct')} | {'có' if r['roadmap_valid'] else 'không'} | "
                      + ", ".join(f"{c}×{n}" for c, n in vs.items()) + " |")
    (OUT / "so_lieu.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Đã ghi {OUT / 'so_lieu.md'} và {OUT / 'charts'}")


if __name__ == "__main__":
    main()
