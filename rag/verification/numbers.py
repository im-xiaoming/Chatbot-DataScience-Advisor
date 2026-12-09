"""Đọc và chuẩn hoá số liệu trong văn bản: số, phần trăm, số tiền, ngày, giờ, số điện thoại, mã môn 7 chữ số.

Module lá: chỉ dùng thư viện chuẩn, không import gì trong rag.*, nên cả rag/generation/verify.py (kiểm chứng số
liệu theo [n]) và rag/verification/text.py (kiểm chứng mệnh đề) cùng import được mà không vòng import.

Chuẩn hoá (để các cách viết khác nhau của cùng một giá trị khớp nhau):
  * Unicode NFC; bỏ URL, [n], dấu **; "ngày 16 tháng 4 năm 2026" -> 16/4/2026; "3(2,2,6)" (tín chỉ) -> "3 tín chỉ".
  * Số: mỗi chuỗi số thành một tập giá trị ứng viên ("1.839" -> {1839, 1.839}; "17,8" -> {17.8}); hai số khớp khi
    hai tập khoá giao nhau. Số viết rõ phần thập phân ("4,0") có khoá riêng "x4.0", không khớp số 4 bất kỳ.
  * Tiền: "17,8 triệu" = 17.800.000 (tỷ/tỉ, triệu/tr, nghìn/ngàn/k; VND, đ, đồng, USD, $ không đổi giá trị). Trong
    câu trả lời chỉ giữ giá trị đã nhân; trong nguồn giữ cả hai.
  * Ngày: khoá d16m4y2026; khoảng "01/02 - 21/02/2027" và "01-21/02/2027" ghi năm cho cả hai đầu. Ngày trong nguồn
    còn đáp ứng khoá con (d16m4, m4y2026) và các thành phần như số thường (source_keys).
  * Giờ: 8h30 = 8:30 = 8 giờ 30 -> t8:30. Điện thoại so theo dãy chữ số. Mã môn so nguyên văn.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

# ---------- mẫu nhận dạng ----------
CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")
URL_RE = re.compile(r"https?://\S+|\]\([^)]*\)|\(<[^>]*>\)")
CREDIT_RE = re.compile(r"(\d+)\s*\(\s*\d+\s*,\s*\d+\s*(?:,\s*\d+\s*)?\)")          # 3(2,2,6)
DATE_WORDS_RE = re.compile(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+năm\s+(\d{4}))?", re.I)
MONTH_YEAR_WORDS_RE = re.compile(r"tháng\s+(\d{1,2})\s*(?:năm\s+|/\s*)(\d{4})", re.I)
# khoảng ngày chỉ ghi năm ở đầu sau: "01/02 - 21/02/2027", "01-21/02/2027" -> năm cho cả hai đầu
RANGE_DM_RE = re.compile(r"(?<![\d/])(\d{1,2}/\d{1,2})(\s*[-–—]\s*)(\d{1,2}/\d{1,2}/(\d{4}))")
RANGE_D_RE = re.compile(r"(?<![\d/.,])(\d{1,2})(\s*[-–—]\s*)(\d{1,2})/(\d{1,2})/(\d{4})")
# ngày ISO trong tiêu đề nguồn: "(ban hành 2026-04-16)" -> 16/04/2026
ISO_DATE_RE = re.compile(r"(?<![\d\-/.])(\d{4})-(\d{2})-(\d{2})(?![\d\-/])")
# danh sách ngày chỉ ghi năm ở ngày cuối: "17/05, 24/05 và 31/05/2027" -> mỗi ngày đều có năm 2027
DATE_LIST_RE = re.compile(r"(?<![\d/.,])(\d{1,2})/(\d{1,2})(?![\d/])"
                          r"(?=(?:\s*(?:,|;|và)\s*\d{1,2}/\d{1,2}(?![\d/]))*\s*(?:,|;|và)\s*\d{1,2}/\d{1,2}/(\d{4}))")
TABLE_INDEX_RE = re.compile(r"(?m)^(\s*\|\s*)(\d{1,3})(?=\s*\|)")   # ô STT đầu dòng bảng: "| 5 | 2101698 | ..."
LIST_NUM_RE = re.compile(r"(?m)^(\s*(?:#+\s*)?(?:[-*+]\s+)?)(\d{1,4}[.)])(?=\s|$)")   # "1. ", "2) ", "### 3.", "1000."
# năm 2 chữ số chỉ khi cùng dấu phân cách ("15/12/25"); "16/04-20/04" là hai ngày, không phải 16/4/2020
DATE_RE = re.compile(r"(?<![\d.,/])(\d{1,2})([/.-])(\d{1,2})(?:\2(\d{4}|\d{2}))?(?![\d/]|[.,]\d)")
MONTH_YEAR_RE = re.compile(r"(?<![\d.,/])(\d{1,2})/(\d{4})(?![\d/])")
# 8h30, 8h, 8:30, 8 giờ 30; "h" không được dính chữ cái sau ("3 học kỳ" không phải giờ)
TIME_RE = re.compile(r"(?<![\d.,:/])(\d{1,2})(?:h(?![^\W\d_])|\s*giờ|:(?=\d{2}))\s*(\d{2})?(?:\s*(?:phút|p)\b)?(?![\d/])",
                     re.I)
PHONE_RE = re.compile(r"(?<![\d.,])\(?0\d{2,3}\)?(?:[ .\-]?\d{2,4}){2,3}(?!\d)")   # 0283.894.0390, (028) 3894 0390
NUM_RE = re.compile(r"(?<![\w.,])(\$\s?)?(\d+(?:[.,]\d+)*)(?![\w])(\s*%)?")
CODE_RE = re.compile(r"^\d{7}$")
DECIMAL_RE = re.compile(r"^\d+[.,]\d{1,2}$")   # "4,0", "17.8", "3,25": viết rõ phần thập phân
MULTIPLIERS = [(r"tỷ|tỉ|billion\b", 1e9), (r"triệu|tr\b|million\b", 1e6), (r"nghìn|ngàn|k\b|thousand\b", 1e3)]
# đơn vị ghi một lần cho cả bảng / đoạn ("Mức lương (triệu VND)", "170 million jobs"): nguồn nào có thì mọi số của
# nguồn đó có thêm giá trị đã nhân, để "42,5 triệu" trong câu trả lời khớp ô "42,5" của bảng
DOC_UNIT_RE = [(re.compile(r"(?<!\w)(?:triệu|million)(?!\w)", re.I), 1e6),
               (re.compile(r"(?<!\w)(?:tỷ|tỉ|billion)(?!\w)", re.I), 1e9),
               (re.compile(r"(?<!\w)(?:nghìn|ngàn|thousand)(?!\w)", re.I), 1e3)]
MONEY_UNIT_RE = re.compile(r"^\s*(?:(?:tỷ|tỉ|triệu|tr|nghìn|ngàn|k)\b\s*)?(?:vnđ|vnd|đồng|đ|usd)\b", re.I)
SMALL_MAX = 10
# luật "context" (kiểm chứng theo [n]): số nhỏ đứng cạnh học kỳ / năm thứ / bước / nhóm thì bỏ
SMALL_CONTEXT_BEFORE = re.compile(r"(?:học\s*kỳ|học\s*kì|\bkỳ|\bkì|\bhk|\bnăm|\bbước|\bnhóm)\s*(?:thứ\s*)?"
                                  r"(?:\d{1,2}\s*(?:[-–—,]|và|đến)\s*)*$", re.I)   # cả "học kỳ 5-8", "HK 5, 6 và 7"
SMALL_CONTEXT_AFTER = re.compile(r"^\s*(?:học\s*kỳ|học\s*kì|kỳ|kì|năm|bước|nhóm)\b", re.I)
# luật "unit" (numbers_not_in_context): số nhỏ không kèm đơn vị thì bỏ ("3 bước", "2 lựa chọn")
UNIT_RE = re.compile(r"^\s*(%|tín chỉ|tc\b|điểm|triệu|tỷ|tỉ|nghìn|ngàn|năm|tháng|tuần|ngày|lần|giờ|tiết|học kỳ|kỳ)",
                     re.I)

SmallRule = Literal["context", "unit"]
UNIT_WORD_RE = re.compile(r"^\s*\(?\s*([^\W\d_]+)")
UNIT_ALIASES = {"tc": "tín", "tín": "tín", "credits": "tín", "credit": "tín", "h": "giờ", "giờ": "giờ", "hours": "giờ",
                "người": "người", "sinh": "người", "people": "người", "million": "money", "billion": "money"}
NOT_UNITS = frozenset("và hoặc đến tới là của trong cho với từ nhưng thì mà nên khi đã được tại theo the and or to of "
                      "in for by at".split())


def unit_word(phrase: str) -> str:
    """Đơn vị chuẩn hoá từ cụm chữ đứng sau số hoặc từ tiêu đề cột bảng ("Số tín chỉ" -> "tín"); "" nếu không có."""
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", nfc(phrase))]
    words = [w for w in words if w not in ("số", "tổng", "mức")] or words
    if any(w in ("triệu", "tỷ", "tỉ", "nghìn", "ngàn", "vnd", "vnđ", "đồng", "usd") for w in words[:3]):
        return "money"
    if not words or words[0] in NOT_UNITS:
        return ""
    return UNIT_ALIASES.get(words[0], words[0])


def _with_tol(v: float) -> tuple[float, float]:
    """Giá trị kèm sai số làm tròn theo số chữ số thập phân đã viết: 17.8 -> (17.8, 0.05); 24 -> (24, 0.5)."""
    d = 0 if float(v).is_integer() else len(repr(float(v)).split(".")[1])
    return (v, 0.5 * 10 ** -d)


@dataclass(frozen=True)
class Fact:
    """Một dữ kiện tìm thấy trong văn bản.

    text: chuỗi như trong văn bản ("17,8 triệu", "16/04/2026"); kind: number | percent | money | date | time | code |
    phone; keys: các giá trị đã chuẩn hoá để so khớp; start: vị trí trong văn bản đã _prepare (để sắp thứ tự).
    Chỉ có ở số / tiền / phần trăm (dùng để nhận ra số do mô hình tự tính, rag/generation/verify.py):
    unit: đơn vị ("money", "%", hoặc từ ngay sau số như "tín", "giờ", "người"; "" nếu không có);
    nums: các cách hiểu giá trị kèm sai số làm tròn ((17800000.0, 50000.0) cho "17,8 triệu");
    col: số thứ tự ô trong dòng bảng (0 = trước dấu | đầu tiên), -1 nếu không nằm trong bảng.
    """

    text: str
    kind: str
    keys: frozenset[str]
    start: int = 0
    unit: str = ""
    nums: tuple[tuple[float, float], ...] = ()
    col: int = -1

    @property
    def surface(self) -> str:
        """Tên cũ của text (rag/verification dùng)."""
        return self.text


def nfc(s: str) -> str:
    """Chuẩn hoá Unicode NFC."""
    return unicodedata.normalize("NFC", s)


def num_key(v: float) -> str:
    """Khoá của một giá trị số: đủ chữ số để 17.800.001 khác 17.800.000."""
    return f"n{round(v, 6):.15g}"


def dec_key(raw: str) -> str:
    """Khoá của số viết rõ phần thập phân: "4,0" -> "x4.0" (khác "n4"), "17,80" = "17.8" -> "x17.8"."""
    return f"x{float(raw.replace(',', '.'))!r}"


def number_values(raw: str) -> set[float]:
    """Các cách hiểu của một chuỗi số viết kiểu Việt hoặc kiểu Anh.

    "17,8" -> {17.8}; "1.839" -> {1839, 1.839}; "17.800.000" -> {17800000}; "17.800,5" -> {17800.5}.
    """
    seps = re.findall(r"[.,]", raw)
    parts = re.split(r"[.,]", raw)
    if not seps:
        return {float(raw)}
    vals: set[float] = set()
    if len(set(seps)) == 1:
        if all(len(p) == 3 for p in parts[1:]):     # phân cách hàng nghìn
            vals.add(float("".join(parts)))
        if len(seps) == 1:                          # dấu thập phân
            vals.add(float(f"{parts[0]}.{parts[1]}"))
    else:                                           # hai loại dấu: dấu cuối là thập phân
        vals.add(float(f"{''.join(parts[:-1])}.{parts[-1]}"))
    return vals


def date_key(d: int | None, m: int, y: int | None) -> str:
    """Khoá đầy đủ nhất của một ngày: d15m12y2026, d15m12 (không năm) hoặc m12y2026 (tháng/năm)."""
    if y is not None and y < 100:
        y += 2000
    return (f"d{d}" if d is not None else "") + f"m{m}" + (f"y{y}" if y is not None else "")


def date_subkeys(key: str) -> set[str]:
    """Các khoá mà một ngày trong NGUỒN đáp ứng: d15m12y2026 -> {d15m12y2026, d15m12, m12y2026}.

    Ngày trong câu trả lời chỉ dùng khoá đầy đủ, nên "15/12" khớp nguồn "15/12/2026"
    nhưng "20/12/2026" không khớp nguồn chỉ có "15/12/2026".
    """
    m = re.fullmatch(r"(?:d(\d+))?m(\d+)(?:y(\d+))?", key)
    if not m:
        return {key}
    d, mo, y = m.groups()
    return {key, f"d{d}m{mo}", f"m{mo}y{y}"} if d and y else {key}


def prepare(text: str) -> str:
    """NFC, bỏ URL, [n] và dấu **, đổi ngày viết bằng chữ và ngày ISO (2026-04-16) về dd/mm/yyyy, "3(2,2,6)" về "3 tín chỉ",
    ghi năm cho đầu trước của khoảng ngày ("01/02 - 21/02/2027" -> "01/02/2027 - 21/02/2027") và cho các ngày
    trong danh sách chỉ ghi năm ở cuối ("17/05, 24/05/2027" -> "17/05/2027, 24/05/2027")."""
    text = nfc(text)
    text = URL_RE.sub(" ", text)
    text = re.sub(r"\*\*|__", "  ", text)
    text = CITE_RE.sub(lambda m: " " * len(m.group(0)), text)   # giữ độ dài để vị trí không lệch
    text = CREDIT_RE.sub(r"\1 tín chỉ", text)
    text = ISO_DATE_RE.sub(lambda m: f"{m.group(3)}/{m.group(2)}/{m.group(1)}", text)
    text = DATE_WORDS_RE.sub(lambda m: f"{m.group(1)}/{m.group(2)}" + (f"/{m.group(3)}" if m.group(3) else ""), text)
    text = RANGE_DM_RE.sub(lambda m: f"{m.group(1)}/{m.group(4)} - {m.group(3)}", text)
    text = RANGE_D_RE.sub(lambda m: f"{m.group(1)}/{m.group(4)}/{m.group(5)} - {m.group(3)}/{m.group(4)}/{m.group(5)}", text)
    text = DATE_LIST_RE.sub(lambda m: f"{m.group(1)}/{m.group(2)}/{m.group(3)}", text)
    return MONTH_YEAR_WORDS_RE.sub(lambda m: f"{m.group(1)}/{m.group(2)}", text)


def _is_small_skip(text: str, a: int, b: int, v: float, rule: SmallRule) -> bool:
    """Số nguyên nhỏ (<= SMALL_MAX) có bị bỏ qua không, theo luật rule."""
    if not v.is_integer() or v > SMALL_MAX:
        return False
    if rule == "unit":
        return not UNIT_RE.match(text[b: b + 12])
    return bool(SMALL_CONTEXT_BEFORE.search(text[max(0, a - 15): a]) or SMALL_CONTEXT_AFTER.match(text[b: b + 12]))


def extract_facts(text: str, *, for_source: bool = False, small_rule: SmallRule = "context") -> list[Fact]:
    """Tách các dữ kiện trong một đoạn văn bản, theo thứ tự xuất hiện.

    Args:
        text: câu trả lời (một câu / mệnh đề) hoặc một đoạn nguồn.
        for_source: True khi dựng tập dữ kiện của NGUỒN: không bỏ số nhỏ / số thứ tự, số kèm triệu/nghìn/tỷ giữ cả giá
            trị gốc lẫn giá trị đã nhân, số thập phân giữ cả khoá thường lẫn khoá "x".
        small_rule: cách bỏ số nguyên nhỏ trong câu trả lời: "context" (đứng cạnh học kỳ/năm/bước/nhóm, dùng cho
            verify_facts) hoặc "unit" (không kèm đơn vị, dùng cho numbers_not_in_context).
    """
    text = prepare(text)
    if not for_source:
        text = LIST_NUM_RE.sub(lambda m: m.group(1) + " " * len(m.group(2)), text)
        text = TABLE_INDEX_RE.sub(lambda m: m.group(1) + " " * len(m.group(2)), text)
    doc_mults = [v for rx, v in DOC_UNIT_RE if rx.search(text)] if for_source else []
    facts: list[Fact] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    def add(span: tuple[int, int], f: Fact) -> None:
        taken.append(span)
        facts.append(f)

    for m in PHONE_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 10 <= len(digits) <= 11:
            add(m.span(), Fact(m.group(0).strip(), "phone", frozenset({f"p{digits}"}), m.start()))
    for m in DATE_RE.finditer(text):
        if not free(*m.span()):
            continue
        d, sep, mo = int(m.group(1)), m.group(2), int(m.group(3))
        y = int(m.group(4)) if m.group(4) else None
        # "5-8" (học kỳ 5-8) và "2.5" (số thập phân) không phải ngày khi thiếu năm
        if not (1 <= d <= 31 and 1 <= mo <= 12) or (y is None and sep != "/"):
            continue
        add(m.span(), Fact(m.group(0), "date", frozenset({date_key(d, mo, y)}), m.start()))
    for m in MONTH_YEAR_RE.finditer(text):
        if free(*m.span()) and 1 <= int(m.group(1)) <= 12:
            add(m.span(), Fact(m.group(0), "date", frozenset({date_key(None, int(m.group(1)), int(m.group(2)))}),
                               m.start()))
    for m in TIME_RE.finditer(text):
        if not free(*m.span()):
            continue
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        unit = m.group(0)[len(m.group(1)):].strip()[:1].lower()
        if h > 23 or mi > 59 or (unit == ":" and m.group(2) is None):
            continue
        add(m.span(), Fact(m.group(0).strip(), "time", frozenset({f"t{h}:{mi:02d}"}), m.start()))
    for m in NUM_RE.finditer(text):
        a, b = m.span(2)
        if not free(a, b):
            continue
        dollar, raw, pct = m.group(1), m.group(2), m.group(3)
        if CODE_RE.match(raw):
            add((a, b), Fact(raw, "code", frozenset({f"c{raw}"}), a))
            continue
        try:
            vals = number_values(raw)
        except ValueError:
            continue
        after = text[b: b + 16]
        mult = next((v for pat, v in MULTIPLIERS if re.match(rf"^\s*(?:{pat})", after, re.I)), None)
        is_money = bool(dollar or mult or MONEY_UNIT_RE.match(after))
        if mult:
            vals = vals | {v * mult for v in vals} if for_source else {v * mult for v in vals}
        elif doc_mults and not pct:
            vals = vals | {v * k for v in vals for k in doc_mults}
        if not for_source and not pct and not mult and len(vals) == 1 \
                and _is_small_skip(text, a, b, next(iter(vals)), small_rule):
            continue
        kind = "percent" if pct else "money" if is_money else "number"
        unit_txt = re.match(r"^\s*(?:tỷ|tỉ|triệu|nghìn|ngàn)", after, re.I) if mult else None
        surface = (dollar or "") + raw + (pct.strip() if pct else "") + (unit_txt.group(0) if unit_txt else "")
        base = [_with_tol(v) for v in number_values(raw)]
        mults = [mult] if mult else ([1.0] + doc_mults if for_source and not pct else [1.0])
        nums = tuple((v * k, t * k) for v, t in base for k in mults)
        if for_source and mult:
            nums += tuple(base)
        unit = "money" if is_money else "%" if pct else (unit_word(m2.group(1)) if (m2 := UNIT_WORD_RE.match(after)) else "")
        col = text[:a].count("|") if text.lstrip().startswith("|") else -1
        keys = {num_key(v) for v in vals}
        if not mult and DECIMAL_RE.match(raw):
            # câu trả lời "4,0 điểm" phải khớp số thập phân 4,0/4.0 của nguồn, không khớp số 4 bất kỳ
            keys = keys | {dec_key(raw)} if for_source else {dec_key(raw)}
        add((a, b), Fact(surface, kind, frozenset(keys), a, unit, nums, col))
    return sorted(facts, key=lambda f: f.start)


def source_keys(text: str) -> set[str]:
    """Tập khoá so khớp của một đoạn nguồn: mọi dữ kiện (kể cả số nhỏ), kèm khoá con của ngày
    (16/4/2026 -> 16/4, 4/2026) và các thành phần của ngày, giờ như số thường."""
    keys: set[str] = set()
    for f in extract_facts(text, for_source=True):
        keys |= f.keys
        for k in f.keys:
            if f.kind == "date":
                keys |= date_subkeys(k) | {num_key(float(x)) for x in re.findall(r"\d+", k)}
            elif f.kind == "time":
                keys.add(num_key(float(k[1:].split(":")[0])))
    return keys


def parse_citations(text: str) -> list[int]:
    """Các số [n] trong đoạn, theo thứ tự, không trùng (nhận cả "[1, 2]")."""
    out: list[int] = []
    for m in CITE_RE.finditer(text):
        for x in re.split(r"\s*[,;]\s*", m.group(1)):
            if int(x) not in out:
                out.append(int(x))
    return out
