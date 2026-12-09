"""Hàm dùng chung cho các script đánh giá (run_answers, run_retrieval, rescore, report).

So khớp ý bắt buộc và nhận diện câu từ chối đều theo chuỗi con sau khi chuẩn hoá (không dùng LLM),
nên nhanh, lặp lại được, nhưng có thể khớp nhầm; xem phần lưu ý trong eval/results.md.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rag.verification.text import ADVICE_RE, REFUSAL_RES

if TYPE_CHECKING:
    from eval.types import QARow

OUT_DIR = Path("eval/out")


def load_qa(path: str = "eval/qa.jsonl") -> list[QARow]:
    """Đọc file JSONL câu hỏi mẫu (bỏ dòng trống)."""
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def norm(s: str) -> str:
    """Chuẩn hoá để so khớp: Unicode NFC, chữ thường, gộp khoảng trắng."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s).lower()).strip()


def key_fact_hits(answer: str, key_facts: list[str]) -> list[bool]:
    """Mỗi ý bắt buộc có xuất hiện trong câu trả lời không ("a|b" = chấp nhận một trong các cách viết)."""
    a = norm(answer)
    return [any(norm(alt) in a for alt in k.split("|")) for k in key_facts]


# ---------- bộ dò từ chối ----------
# Mẫu câu từ chối (REFUSAL_RES) và câu khuyên liên hệ (ADVICE_RE) dùng chung với bộ kiểm chứng mệnh đề
# (rag/verification/text.py, is_meta_claim), import ở đầu file.
_WORD_RE = re.compile(r"[^\W_]+")
_Q_STOP = frozenset("""là bao nhiêu nào gì mấy khi nào thế nào có không được của và các những cho ở theo về với
trong một này đó thì như ra vào để từ tại do hay hoặc thể bạn mình em sinh viên iuh trường ngành""".split())
# từ viết hoa thường gặp trong câu hỏi nhưng không phải tên riêng của đối tượng được hỏi
_GENERIC_CAPS = frozenset("khoa học dữ liệu đại môn ngành trường lập trình theo học kỳ năm".split())
OPENING_SENTENCES = 2
# câu trả lời dài hơn số câu nội dung này: chỉ lời từ chối đứng trước mọi nội dung mới là từ chối câu hỏi chính
SHORT_ANSWER_SENTENCES = 3
# câu hỏi về lượng / thời điểm: câu không có con số thì không thể là câu trả lời
QUANTITY_Q_RE = re.compile(r"bao nhiêu|mấy|khi nào|lúc nào|ngày nào|bao lâu|bao giờ|thời gian nào|mức (?:lương|phí|điểm)")


def _sentences(answer: str) -> list[str]:
    """Các câu nội dung của câu trả lời (chữ thường, đã bỏ Markdown, [n]); dòng bảng và gạch đầu dòng là một câu.

    Bỏ dòng tiêu đề Markdown, dòng kẻ bảng và dòng tiêu đề bảng.
    """
    out: list[str] = []
    lines = answer.splitlines()
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#") or re.fullmatch(r"[-*_=|: ]{3,}", s):
            continue
        if s.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"[-|: ]{3,}", lines[i + 1].strip()):
            continue  # dòng tiêu đề bảng
        s = re.sub(r"\*\*|__|`|\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]", " ", s)
        s = re.sub(r"^(?:[-*+•>]|\d{1,3}[.)])\s+", "", s)
        parts = [s] if s.startswith("|") else re.split(r"(?<=[.!?…])\s+(?=\S)", s)
        out += [norm(p) for p in parts if _WORD_RE.search(p)]
    return out


def _question_weights(question: str) -> dict[str, int]:
    """Từ khoá của câu hỏi và trọng số: tên riêng (viết hoa, không phải từ đầu câu, không phải từ chung) nặng 3."""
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
    """Câu trả lời có TỪ CHỐI CÂU HỎI CHÍNH ("chưa có thông tin...") không.

    Đọc toàn bộ câu trả lời, không chỉ phần mở đầu. Ghi chú phụ "chưa có thông tin về X" trong một câu trả lời có nội dung
    không bị tính là từ chối (lượt final148: n02, a10, m06, r19):
      * Câu từ chối = câu khớp REFUSAL_RES; câu nội dung = câu còn lại, trừ câu khuyên liên hệ (ADVICE_RE).
      * Có câu hỏi: mỗi câu được chấm theo từ khoá của câu hỏi (tên riêng như CGV, Bách khoa, Singapore nặng gấp 3);
        câu từ chối đứng trước mọi câu nội dung được cộng 1. Câu trả lời có hơn SHORT_ANSWER_SENTENCES câu nội dung
        thì chỉ xét câu từ chối đứng trước mọi nội dung (từ chối chính nằm ở phần mở đầu; ghi chú ở sau là ý phụ). Câu hỏi về lượng / thời điểm ("bao nhiêu", "khi nào")
        thì câu nội dung phải có con số mới được tính. Là từ chối khi câu từ chối tốt nhất chạm câu hỏi và được điểm
        CAO HƠN câu nội dung tốt nhất, tức là lời từ chối nói về đúng đối tượng được hỏi, còn phần nội dung chỉ là
        thông tin kèm theo (o04: lương ở Mỹ khi hỏi Nhật Bản; o10: "cơ hội ở Singapore rất cao" không có con số).
      * Tên riêng của câu hỏi (o02: "Bách khoa") không có ở đâu trong câu trả lời mà câu trả lời vẫn có nội dung:
        mô hình trả lời về đối tượng khác (học phí IUH), không phải từ chối đúng câu được hỏi.
      * Không có câu hỏi (hoặc không câu nào chạm câu hỏi): là từ chối khi có câu từ chối trong OPENING_SENTENCES
        câu đầu, hoặc câu trả lời chỉ gồm câu từ chối / lời khuyên.

    Args:
        answer: câu trả lời của chatbot.
        question: câu hỏi gốc (tuỳ chọn, nên truyền: dùng để biết lời từ chối có nói về đối tượng được hỏi không).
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
    # câu trả lời dài: ghi chú "không có thông tin" sau phần nội dung là ý phụ (4B c03, k11, k16), không xét
    cands = refusals if len(content) <= SHORT_ANSWER_SENTENCES else [k for k in refusals if k < first_c]
    # cộng 1 cho câu từ chối đứng trước mọi câu nội dung (t05: "2 lần/năm." rồi mới đến ghi chú)
    best_r = max((_score(sents[k], weights) + (k < first_c) for k in cands), default=0)
    best_c = max((_score(sents[k], weights) for k in content), default=0)
    if weights and best_r > 1:
        return best_r > best_c
    return min(refusals) < OPENING_SENTENCES or not content


def save_json(name: str, data: Any) -> Path:
    """Ghi data ra eval/out/<name> (UTF-8, giữ dấu tiếng Việt) và trả về đường dẫn."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
