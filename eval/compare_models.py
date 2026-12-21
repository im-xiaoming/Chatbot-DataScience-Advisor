"""So sánh kết quả eval câu trả lời giữa các model chat (cùng code, cùng cấu hình, chỉ khác LLM_MODEL).

Chạy:
  uv run python -m eval.compare_models \
      --model "qwen3.5:4b=eval/out/final148=8" \
      --model "qwen2.5:3b=eval/out/model_qwen2_5_3b=7" \
      --model "qwen3.5:2b=eval/out/model_qwen3_5_2b=6"
Mỗi --model: <tên>=<thư mục kết quả>=<số câu o01–o10 từ chối đúng, đếm tay>. Thứ tự = thứ tự cột và màu.
Thư mục cần có answers-qdrant-ollama[.rescored].summary.json và answers-qdrant-ollama-qa_followup[.rescored].summary.json
(file .rescored ưu tiên: refusal chấm bằng is_refusal hiện tại).
Kết quả: eval/out/so_sanh_mo_hinh/so_sanh.md và charts/*.png.
Tìm kiếm không dùng LLM nên Hit@k, Recall@5, MRR giống nhau cho mọi model; không so ở đây.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("eval/out/so_sanh_mo_hinh")
COLORS = ["#000052", "#5170FF", "#B8C6FF"]
plt.rcParams.update({"font.family": "Arial", "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})

ROWS = [  # (khóa, nhãn, kiểu): pct = tỉ lệ, int = số câu, ms, score = 1-5
    ("key_fact_recall", "Đủ ý (key_fact_recall)", "pct"),
    ("facts_in_context", "Ý có trong ngữ cảnh (facts_in_context)", "pct"),
    ("fail_retrieval", "Câu thiếu ý do tìm kiếm (fail_retrieval)", "int"),
    ("fail_generation", "Câu thiếu ý do sinh câu (fail_generation)", "int"),
    ("source_hit", "Tài liệu đúng trong ngữ cảnh (source_hit)", "pct"),
    ("cited_rate", "Có ghi nguồn (cited_rate)", "pct"),
    ("invalid_citations", "Trích dẫn sai số (invalid_citations)", "int"),
    ("invented_codes", "Mã môn bịa (invented_codes)", "int"),
    ("semester_mismatch", "Sai học kỳ (semester_mismatch)", "int"),
    ("name_mismatch", "Ghép sai tên môn (name_mismatch)", "int"),
    ("answered_in_scope", "Trả lời câu trong phạm vi (answered_in_scope)", "pct"),
    ("refused_out_of_scope", "Từ chối câu ngoài phạm vi, bộ dò tự động", "pct"),
    ("refusal_manual", "Từ chối đúng o01–o10 (đếm tay)", "frac10"),
    ("fu_condense_ok", "Hội thoại: viết lại câu nối tiếp đúng (condense_ok)", "pct"),
    ("fu_key_fact_recall", "Hội thoại: đủ ý (key_fact_recall)", "pct"),
    ("first_token_ms_avg", "Chữ đầu tiên, trung bình (ms)", "ms"),
    ("total_ms_avg", "Trả lời xong, trung bình (ms)", "ms"),
    ("faithfulness", "Giám khảo: bám ngữ cảnh (1–5)*", "score"),
    ("correctness", "Giám khảo: đúng so với đáp án (1–5)*", "score"),
]


def _load(d: Path, stem: str) -> dict[str, Any]:
    """Summary của một bộ câu hỏi, ưu tiên bản rescored."""
    for name in (f"{stem}.rescored.summary.json", f"{stem}.summary.json"):
        if (d / name).exists():
            return json.loads((d / name).read_text(encoding="utf-8"))["summary"]
    raise FileNotFoundError(d / f"{stem}.summary.json")


def load_model(spec: str) -> dict[str, Any]:
    """Đọc '<tên>=<thư mục>=<số từ chối đếm tay>' thành các chỉ số tổng hợp."""
    name, folder, manual = spec.rsplit("=", 2)
    main, fu = _load(Path(folder), "answers-qdrant-ollama"), _load(Path(folder), "answers-qdrant-ollama-qa_followup")
    m = dict(main["overall"])
    m["refusal_manual"] = int(manual)
    m["fu_condense_ok"], m["fu_key_fact_recall"] = fu["overall"]["condense_ok"], fu["overall"]["key_fact_recall"]
    return {"name": name, "folder": folder, "m": m, "by_function": main["by_function"]}


def fmt(v: Any, kind: str) -> str:
    if v is None:
        return "–"
    return {"pct": lambda: f"{v * 100:.1f}%", "int": lambda: str(v), "ms": lambda: f"{v:,} ({v / 1000:.1f} s)",
            "score": lambda: f"{v:.2f}", "frac10": lambda: f"{v}/10"}[kind]()


def write_md(models: list[dict[str, Any]]) -> None:
    names = [x["name"] for x in models]
    head = "| Chỉ số | " + " | ".join(names) + " |\n|---|" + "---|" * len(names) + "\n"
    lines = ["# So sánh model chat (eval 148 câu + 12 hội thoại)", "",
             "Cùng code, cùng cấu hình EMBED_CPU=1, NUM_CTX=8192, TOP_K=8, RERANK=0; chỉ khác LLM_MODEL. Mỗi model chạy 1 lần.",
             "Nguồn: " + ", ".join(f"{x['name']} = `{x['folder']}`" for x in models) + ".", "",
             "Tìm kiếm (Hit@k, Recall@5, MRR) không dùng LLM nên giống nhau cho mọi model; xem eval/out/final148/results.md.",
             "", "## Chỉ số chính", "", head.rstrip("\n")]
    for key, label, kind in ROWS:
        lines.append(f"| {label} | " + " | ".join(fmt(x["m"].get(key), kind) for x in models) + " |")
    lines += ["", "\\* Giám khảo là chính model đang được chấm (mỗi model tự chấm), chỉ đọc 3000 ký tự ngữ cảnh: chỉ xem xu hướng.",
              "Tỉ lệ từ chối tự động dùng bộ dò is_refusal (bỏ sót nhiều cách diễn đạt), nên dựa vào số đếm tay.",
              "fail_retrieval/fail_generation đếm số câu; invented_codes, semester_mismatch, name_mismatch, "
              "invalid_citations đếm số lần (một câu có thể có nhiều lỗi).", "",
              "## Đủ ý theo chức năng (key_fact_recall)", "", head.replace("Chỉ số", "Chức năng", 1).rstrip("\n")]
    fns = sorted({f for x in models for f in x["by_function"]})
    for f in fns:
        cells = []
        for x in models:
            b = x["by_function"].get(f)
            cells.append(f"{fmt(b['key_fact_recall'], 'pct')} (n={b['n']})" if b else "–")
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "so_sanh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def grouped_bar(models: list[dict[str, Any]], labels: list[str], values: list[list[float | None]], title: str,
                ylabel: str, fname: str, fmt_v: str = "{:.0f}", ylim: float | None = None, note: str = "") -> None:
    """Cột nhóm: mỗi nhóm một chỉ số, mỗi cột một model, số ghi trên cột."""
    n = len(models)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(7.0, 1.6 * len(labels) + 2), 4.8))
    for i, x in enumerate(models):
        ys = [v[i] if v[i] is not None else 0 for v in values]
        pos = [j + (i - (n - 1) / 2) * w for j in range(len(labels))]
        bars = ax.bar(pos, ys, w * 0.95, color=COLORS[i % len(COLORS)], label=x["name"])
        for b, v in zip(bars, (v[i] for v in values)):
            ax.annotate("–" if v is None else fmt_v.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, loc="left")
    top = ylim or max((v or 0) for vs in values for v in vs) * 1.18 or 1
    ax.set_ylim(0, top)
    ax.legend(frameon=False, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    (OUT / "charts").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "charts" / fname, dpi=150)
    plt.close(fig)


def charts(models: list[dict[str, Any]]) -> None:
    def col(key: str, scale: float = 1.0) -> list[float | None]:
        return [None if x["m"].get(key) is None else x["m"][key] * scale for x in models]

    pct = [("key_fact_recall", "Đủ ý"), ("facts_in_context", "Ý có trong\nngữ cảnh"), ("cited_rate", "Ghi nguồn"),
           ("answered_in_scope", "Trả lời trong\nphạm vi"), ("refusal_manual", "Từ chối\n(đếm tay)"),
           ("fu_condense_ok", "Viết lại câu\nnối tiếp")]
    vals = [col(k, 10.0 if k == "refusal_manual" else 100.0) for k, _ in pct]
    grouped_bar(models, [l for _, l in pct], vals, "Tỉ lệ đạt (%)", "%", "1_ti_le_dat.png", "{:.0f}", 115)

    err = [("fail_retrieval", "Thiếu ý do\ntìm kiếm"), ("fail_generation", "Thiếu ý do\nsinh câu"),
           ("invented_codes", "Mã môn bịa"), ("semester_mismatch", "Sai học kỳ"),
           ("name_mismatch", "Ghép sai\ntên môn"), ("invalid_citations", "Trích dẫn sai")]
    grouped_bar(models, [l for _, l in err], [col(k) for k, _ in err], "Số lỗi trên 148 câu (thấp hơn là tốt)",
                "số lỗi", "2_so_loi.png", "{:.0f}",
                note="Thiếu ý: số câu. Mã bịa, sai học kỳ, ghép sai tên, trích dẫn sai: số lần (một câu có thể nhiều lỗi).")

    tm = [("first_token_ms_avg", "Chữ đầu tiên"), ("total_ms_avg", "Trả lời xong")]
    grouped_bar(models, [l for _, l in tm], [col(k, 0.001) for k, _ in tm], "Thời gian trung bình mỗi câu (giây)",
                "giây", "3_thoi_gian.png", "{:.1f}")

    fns = sorted({f for x in models for f in x["by_function"]})
    fv = [[(x["by_function"][f]["key_fact_recall"] * 100 if f in x["by_function"]
            and x["by_function"][f]["key_fact_recall"] is not None else None) for x in models] for f in fns]
    grouped_bar(models, [f.replace(" ", "\n", 1) for f in fns], fv, "Đủ ý theo chức năng (%)", "%",
                "4_du_y_theo_chuc_nang.png", "{:.0f}", 115)

    jd = [("faithfulness", "Bám ngữ cảnh"), ("correctness", "Đúng so với đáp án")]
    grouped_bar(models, [l for _, l in jd], [col(k) for k, _ in jd], "Giám khảo LLM (thang 1–5)", "điểm",
                "5_giam_khao.png", "{:.2f}", 5.6, note="Mỗi mô hình tự chấm, chỉ xem xu hướng.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="<tên>=<thư mục>=<số từ chối đếm tay /10>")
    models = [load_model(s) for s in ap.parse_args().model]
    write_md(models)
    charts(models)
    print(f"Đã ghi {OUT / 'so_sanh.md'} và {OUT / 'charts'}/")


if __name__ == "__main__":
    main()
