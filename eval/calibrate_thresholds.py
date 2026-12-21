"""Hiệu chỉnh hai ngưỡng độ phủ từ khoá của rag/verification/citations.py theo mệnh đề gán nhãn tay.

  SUPPORT_COVERAGE (hi, hiện 0.5)  độ phủ tối thiểu để mệnh đề là "đỡ" (supported)
  MIN_COVERAGE     (lo, hiện 0.25) dưới mức này coi như nguồn không nói về mệnh đề (unsupported)

Đọc eval/out/kiem_chung/nhan_tay_menh_de.csv (UTF-8 có BOM). Nhãn dùng để chấm: cột "nhan_cua_Dinh" nếu đã điền,
không thì cột "nhãn đề xuất" (nhãn Claude đề xuất, CHƯA phải nhãn người: kết quả khi đó chỉ để tham khảo). Nhãn:
duoc_do / do_mot_phan / khong_do, tương ứng supported (kể cả supported_nearby) / partial / unsupported.

Với mỗi cặp (lo, hi) trong 0.2-0.6 (lo < hi), mô phỏng đúng luật của check_claim (predict), rồi tính P / R / F1 từng
nhãn, macro-F1 và độ chính xác; "có trọng số" là gộp theo cột "trọng số tầng" (= số mệnh đề của tầng trong cả bộ / số
mẫu của tầng) để bù việc lấy mẫu đều 20 mệnh đề mỗi tầng (chỉ để tham khảo: mỗi mẫu tầng >= 0.5 nặng ~70 lần nên rất
dao động). Đề xuất = macro-F1 không trọng số cao nhất mà không nhãn nào có F1 = 0. Chỉ in bảng và đề xuất, KHÔNG sửa
ngưỡng trong code.

Chạy:
  uv run python -m eval.calibrate_thresholds            # ghi eval/out/kiem_chung/hieu_chinh_nguong.md
  uv run python -m eval.calibrate_thresholds --csv khac.csv --out khac.md
"""
from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

CSV_PATH = Path("eval/out/kiem_chung/nhan_tay_menh_de.csv")
OUT_PATH = Path("eval/out/kiem_chung/hieu_chinh_nguong.md")
LABELS = ("duoc_do", "do_mot_phan", "khong_do")
CURRENT = (0.25, 0.5)
GRID = [round(0.2 + 0.05 * i, 2) for i in range(9)]  # 0.2, 0.25, ..., 0.6
LABEL_SOURCE = "Claude chấm, Đỉnh duyệt"  # cách có nhãn ở cột nhan_cua_Dinh (ghi vào phần kết luận)


@dataclass(frozen=True)
class Row:
    """Một mệnh đề đã gán nhãn."""

    coverage: float
    n_facts: int          # số dữ kiện (số, ngày, mã môn) trong mệnh đề
    n_missing: int        # số dữ kiện không có trong nguồn được trích (kể cả nguồn cùng đoạn)
    label: str            # nhãn dùng để chấm
    weight: float = 1.0   # trọng số tầng
    human: bool = False   # True nếu nhãn lấy từ cột nhan_cua_Dinh


def _split(cell: str) -> list[str]:
    return [x for x in (s.strip() for s in (cell or "").split(";")) if x]


def load_rows(path: Path = CSV_PATH) -> list[Row]:
    """Đọc CSV; ưu tiên nhãn người (nhan_cua_Dinh), bỏ dòng có nhãn không hợp lệ."""
    rows: list[Row] = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            human = (r.get("nhan_cua_Dinh") or "").strip()
            label = human or (r.get("nhãn đề xuất") or "").strip()
            if label not in LABELS:
                continue
            rows.append(Row(float(r["điểm"]), len(_split(r.get("số liệu", ""))), len(_split(r.get("số liệu thiếu", ""))),
                            label, float(r.get("trọng số tầng") or 1), bool(human)))
    return rows


def predict(coverage: float, n_facts: int, n_missing: int, lo: float, hi: float) -> str:
    """Nhãn mà check_claim sẽ cho với cặp ngưỡng (lo, hi) (bỏ qua nhánh nguồn tiếng Anh, không có trong mẫu)."""
    if n_missing == 0 and coverage >= hi:
        return "duoc_do"
    if coverage < lo or (n_facts and n_missing == n_facts):
        return "khong_do"
    return "do_mot_phan"


def scores(rows: Sequence[Row], lo: float, hi: float, *, weighted: bool = False) -> dict[str, float]:
    """P / R / F1 từng nhãn ("p_duoc_do", ...), macro_f1 và accuracy cho một cặp ngưỡng."""
    pairs = [(r.label, predict(r.coverage, r.n_facts, r.n_missing, lo, hi), r.weight if weighted else 1.0)
             for r in rows]
    total = sum(w for *_, w in pairs) or 1.0
    out: dict[str, float] = {"accuracy": sum(w for g, p, w in pairs if g == p) / total}
    f1s = []
    for lab in LABELS:
        tp = sum(w for g, p, w in pairs if g == lab and p == lab)
        pp = sum(w for _, p, w in pairs if p == lab)
        gp = sum(w for g, _, w in pairs if g == lab)
        prec, rec = (tp / pp if pp else 0.0), (tp / gp if gp else 0.0)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out |= {f"p_{lab}": prec, f"r_{lab}": rec, f"f1_{lab}": f1}
        f1s.append(f1)
    out["macro_f1"] = sum(f1s) / len(f1s)
    return out


def grid(rows: Sequence[Row]) -> list[tuple[float, float, dict[str, float], dict[str, float]]]:
    """Mọi cặp (lo, hi) trong GRID với lo < hi: (lo, hi, điểm không trọng số, điểm có trọng số)."""
    return [(lo, hi, scores(rows, lo, hi), scores(rows, lo, hi, weighted=True)) for lo in GRID for hi in GRID if lo < hi]


def propose(table: Sequence[tuple[float, float, dict[str, float], dict[str, float]]]) -> tuple[float, float]:
    """Cặp có macro-F1 (không trọng số) cao nhất trong các cặp không làm nhãn nào có F1 = 0 (tránh cặp suy biến bỏ
    hẳn một nhãn); hoà thì gần cặp hiện tại nhất."""
    ok = [t for t in table if all(t[2][f"f1_{lab}"] > 0 for lab in LABELS)] or list(table)
    best = max(ok, key=lambda t: (round(t[2]["macro_f1"], 3), -abs(t[0] - CURRENT[0]) - abs(t[1] - CURRENT[1])))
    return best[0], best[1]


def _f(v: float) -> str:
    return f"{v:.2f}"


def report(rows: Sequence[Row]) -> str:
    """Bảng markdown: phân bố nhãn, từng cặp ngưỡng, đề xuất."""
    table = grid(rows)
    lo, hi = propose(table)
    n_human = sum(r.human for r in rows)
    src = (f"{n_human}/{len(rows)} nhãn của Đỉnh (cột nhan_cua_Dinh)" if n_human else
           "**nhãn đề xuất của Claude, chưa phải nhãn người** (cột nhan_cua_Dinh còn trống)")
    dist = ", ".join(f"{lab} {sum(r.label == lab for r in rows)}" for lab in LABELS)
    md = ["# Hiệu chỉnh ngưỡng độ phủ (eval/calibrate_thresholds.py)", "",
          f"Mẫu: {len(rows)} mệnh đề (`{CSV_PATH}`), nhãn dùng: {src}. Phân bố nhãn: {dist}.", "",
          ("Luật mô phỏng (giống check_claim): không thiếu số liệu và độ phủ ≥ hi → duoc_do; độ phủ < lo hoặc mọi số "
           "liệu đều thiếu → khong_do; còn lại → do_mot_phan. Cột (tr.số) là gộp theo trọng số tầng."), "",
          ("| lo | hi | acc | macro-F1 | macro-F1 (tr.số) | P duoc_do | R duoc_do | F1 duoc_do | P khong_do "
           "| R khong_do | F1 khong_do | F1 do_mot_phan |"),
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, b, s, sw in table:
        mark = " ◀ hiện tại" if (a, b) == CURRENT else " ◀ đề xuất" if (a, b) == (lo, hi) else ""
        md.append(f"| {a} | {b}{mark} | {_f(s['accuracy'])} | {_f(s['macro_f1'])} | {_f(sw['macro_f1'])} | "
                  f"{_f(s['p_duoc_do'])} | {_f(s['r_duoc_do'])} | {_f(s['f1_duoc_do'])} | {_f(s['p_khong_do'])} | "
                  f"{_f(s['r_khong_do'])} | {_f(s['f1_khong_do'])} | {_f(s['f1_do_mot_phan'])} |")
    cur = next(t for t in table if (t[0], t[1]) == CURRENT)
    best = next(t for t in table if (t[0], t[1]) == (lo, hi))
    top_p = max(t[2]["p_duoc_do"] for t in table)
    md += ["", (f"**Đề xuất:** MIN_COVERAGE = {lo}, SUPPORT_COVERAGE = {hi} (macro-F1 {_f(best[2]['macro_f1'])}, hiện "
                f"tại {_f(cur[2]['macro_f1'])}; có trọng số {_f(best[3]['macro_f1'])} so với {_f(cur[3]['macro_f1'])}; "
                f"P duoc_do {_f(best[2]['p_duoc_do'])} so với {_f(cur[2]['p_duoc_do'])})."),
           (f"P duoc_do cao nhất trên cả lưới là {_f(top_p)}: nếu con số này thấp thì ngưỡng không phải chỗ nghẽn, độ "
            "phủ từ khoá không tách được mệnh đề đúng / sai khi nguồn cùng chủ đề (cần NLI hoặc so khớp ngữ nghĩa).")]
    if n_human < len(rows):
        md.append("Chưa sửa ngưỡng trong code: chờ Đỉnh điền cột nhan_cua_Dinh rồi chạy lại.")
    else:
        md += ["", "## Kết luận", "", *conclusion(rows, (lo, hi), top_p)]
    return "\n".join(md) + "\n"


def changed_claims(rows: Sequence[Row], a: tuple[float, float], b: tuple[float, float]) -> tuple[int, int]:
    """(số mệnh đề đổi nhãn dự đoán giữa hai cặp ngưỡng, trong đó số mệnh đề chuyển từ sai sang đúng trừ đúng sang sai)."""
    moved = gain = 0
    for r in rows:
        pa = predict(r.coverage, r.n_facts, r.n_missing, *a)
        pb = predict(r.coverage, r.n_facts, r.n_missing, *b)
        if pa != pb:
            moved += 1
            gain += (pb == r.label) - (pa == r.label)
    return moved, gain


def conclusion(rows: Sequence[Row], proposed: tuple[float, float], top_p: float) -> list[str]:
    """Phần kết luận khi mọi dòng đã có nhãn ở cột nhan_cua_Dinh."""
    moved, gain = changed_claims(rows, CURRENT, proposed)
    keep = proposed == CURRENT or gain <= 1
    return [
        (f"- **Nguồn nhãn: {LABEL_SOURCE}.** Cột nhan_cua_Dinh đủ {len(rows)}/{len(rows)} dòng; nhãn là nhãn Claude "
         "chấm và Đỉnh duyệt lại, không phải hai người chấm tay độc lập, nên chưa có số đo đồng thuận."),
        (f"- **Quyết định: {'giữ' if keep else 'cân nhắc đổi sang'} ngưỡng "
         f"{CURRENT if keep else proposed} (MIN_COVERAGE, SUPPORT_COVERAGE).** Cặp đề xuất {proposed} chỉ đổi nhãn dự "
         f"đoán của {moved}/{len(rows)} mệnh đề (đúng thêm {gain}); đổi ngưỡng thì phải chấm lại toàn bộ số liệu "
         "(reverify, verify_report, báo cáo) cho cả 3 mô hình, không đáng với mức chênh này."),
        (f"- **Chỗ nghẽn là cách chấm, không phải ngưỡng.** P duoc_do cao nhất trên cả lưới 0,2–0,6 chỉ là {_f(top_p)}: "
         "độ phủ từ khoá cho điểm cao cả khi mệnh đề sai nhưng dùng chung từ với nguồn cùng chủ đề (ví dụ g01 "
         "\"Giáo dục Quốc phòng\" phủ 70% mà nguồn không nhắc)."),
        ("- **Hướng cải tiến:** so khớp theo nghĩa giữa mệnh đề và câu nguồn tốt nhất: NLI (entailment / "
         "contradiction) hoặc cross-encoder chấm cặp (mệnh đề, câu nguồn), giữ độ phủ từ khoá làm bước lọc rẻ trước. "
         "Dùng lại 60 mệnh đề này làm tập đánh giá."),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=CSV_PATH)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    a = ap.parse_args()
    md = report(load_rows(a.csv))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
