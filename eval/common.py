"""Shared eval helpers: dataset loading, key-fact matching (substring) and the refusal detector."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from eval.types import QARow

OUT_DIR = Path("eval/out")


def load_qa(path: str = "eval/datasets/qa.jsonl") -> list[QARow]:
    """Read a JSONL dataset."""
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def norm(s: str) -> str:
    """NFC, lowercase, collapsed spaces."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s).lower()).strip()


def key_fact_hits(answer: str, key_facts: list[str]) -> list[bool]:
    """Per key fact: found in answer? ("a|b" = either)."""
    a = norm(answer)
    return [any(norm(alt) in a for alt in k.split("|")) for k in key_facts]


# refusal detector
REFUSAL_RES = [re.compile(p) for p in (
    r"(?:chưa|không) (?:có|tìm thấy|thấy|đủ|ghi nhận)(?: [^ .;:]+){0,4}? (?:thông tin|dữ liệu|số liệu)",
    r"(?:chưa|không) tìm thấy",
    r"không thể (?:trả lời|xác định|cung cấp)",
    r"ngoài phạm vi|không nằm trong phạm vi|không thuộc phạm vi",
    (r"(?:chưa|không) (?:có|được (?:cung cấp|đề cập|nêu)) trong (?:ngữ cảnh|tài liệu|văn bản|các nguồn|nguồn|dữ liệu"
     r"|chương trình|báo cáo|danh sách)"),
    (r"(?:ngữ cảnh|tài liệu|văn bản|nguồn|dữ liệu|báo cáo)(?: [^ .;:]+){0,6}? (?:không|chưa) (?:cung cấp|đề cập|nêu|ghi"
     r"|có số|có thông tin)"),
    r"không có (?:môn|học phần)(?: học)? nào",
    r"không (?:nêu|ghi) (?:rõ|cụ thể)",
    r"(?:tên|danh sách|chương trình)[^.;]{0,40} không bao gồm",
    r"chưa được cung cấp",
)]
ADVICE_RE = re.compile(r"liên hệ|hỏi (?:trực tiếp|thêm|phòng)|cố vấn học tập|phòng đào tạo|tham khảo thêm|nguồn tham khảo")
_WORD_RE = re.compile(r"[^\W_]+")
_Q_STOP = frozenset("""là bao nhiêu nào gì mấy khi nào thế nào có không được của và các những cho ở theo về với
trong một này đó thì như ra vào để từ tại do hay hoặc thể bạn mình em sinh viên iuh trường ngành""".split())
_GENERIC_CAPS = frozenset("khoa học dữ liệu đại môn ngành trường lập trình theo học kỳ năm".split())
OPENING_SENTENCES = 2
SHORT_ANSWER_SENTENCES = 3
# quantity/time questions: a content sentence needs a number
QUANTITY_Q_RE = re.compile(r"bao nhiêu|mấy|khi nào|lúc nào|ngày nào|bao lâu|bao giờ|thời gian nào|mức (?:lương|phí|điểm)")


def _sentences(answer: str) -> list[str]:
    """Lowercased sentences without Markdown or [n]; a table row or bullet is one sentence."""
    out: list[str] = []
    lines = answer.splitlines()
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#") or re.fullmatch(r"[-*_=|: ]{3,}", s):
            continue
        if s.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"[-|: ]{3,}", lines[i + 1].strip()):
            continue  # table header
        s = re.sub(r"\*\*|__|`|\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]", " ", s)
        s = re.sub(r"^(?:[-*+•>]|\d{1,3}[.)])\s+", "", s)
        parts = [s] if s.startswith("|") else re.split(r"(?<=[.!?…])\s+(?=\S)", s)
        out += [norm(p) for p in parts if _WORD_RE.search(p)]
    return out


def _question_weights(question: str) -> dict[str, int]:
    """Question keywords; proper nouns weigh 3."""
    words = _WORD_RE.findall(unicodedata.normalize("NFC", question))
    out: dict[str, int] = {}
    for k, w in enumerate(words):
        lw = w.lower()
        if lw in _Q_STOP or (len(lw) < 2 and not lw.isdigit()):
            continue
        proper = k > 0 and w[0].isupper() and lw not in _GENERIC_CAPS
        out[lw] = max(out.get(lw, 1), 3 if proper else 1)
    return out


def _score(sentence: str, weights: dict[str, int]) -> int:
    toks = set(_WORD_RE.findall(sentence))
    return sum(wt for w, wt in weights.items() if w in toks)


def is_refusal(answer: str, question: str = "") -> bool:
    """True if the answer refuses the main question; a side note like "no info about X" does not count.

    With a question, refusal sentences compete with content sentences on question keywords (proper nouns x3).
    """
    sents = _sentences(answer)
    refusals = [k for k, s in enumerate(sents) if any(r.search(s) for r in REFUSAL_RES)]
    if not refusals:
        return False
    content = [k for k, s in enumerate(sents) if k not in refusals and not ADVICE_RE.search(s)]
    weights = _question_weights(question) if question else {}
    proper = [w for w, wt in weights.items() if wt == 3]
    if content and proper and not any(w in set(_WORD_RE.findall(norm(answer))) for w in proper):
        return False
    if question and QUANTITY_Q_RE.search(norm(question)):
        content = [k for k in content if re.search(r"\d", sents[k])]
    first_c = min(content, default=len(sents))
    # long answer: refusals after the content are side notes
    cands = refusals if len(content) <= SHORT_ANSWER_SENTENCES else [k for k in refusals if k < first_c]
    best_r = max((_score(sents[k], weights) + (k < first_c) for k in cands), default=0)
    best_c = max((_score(sents[k], weights) for k in content), default=0)
    if weights and best_r > 1:
        return best_r > best_c
    return min(refusals) < OPENING_SENTENCES or not content


def save_json(name: str, data: Any) -> Path:
    """Write eval/out/<name> as UTF-8 JSON."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
