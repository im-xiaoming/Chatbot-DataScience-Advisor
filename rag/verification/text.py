"""Tiện ích văn bản dùng chung cho bộ kiểm chứng: số liệu, tách từ khoá, tách mệnh đề, tách nguồn.

Không dùng LLM, không phụ thuộc mạng: chạy được offline trên các file answers-*.jsonl đã lưu.
Phần đọc và chuẩn hoá số liệu (số, tiền, ngày, giờ, mã môn) nằm ở module lá numbers.py, dùng chung với
rag/generation/verify.py; ở đây chỉ còn các hàm bọc giữ tên cũ (extract_facts, fact_keys, fact_found).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace

from .numbers import CITE_RE, URL_RE, Fact, number_values, parse_citations, source_keys
from .numbers import extract_facts as _extract

__all__ = [
    "ADVICE_RE",
    "CONTACT_RE",
    "REFUSAL_RES",
    "Claim",
    "Fact",
    "cite_scopes",
    "coverage",
    "extract_facts",
    "fact_found",
    "fact_keys",
    "is_meta_claim",
    "keywords",
    "norm_text",
    "number_values",
    "parse_citations",
    "split_claims",
    "split_context",
    "split_sentences",
    "strip_md",
    "vietnamese_ratio",
    "word_set",
]


# ---------- số liệu ----------
_OLD_SURFACE = re.compile(r"^\$\s?|\s*(?:tỷ|tỉ|triệu|nghìn|ngàn)$", re.I)


def norm_text(s: str) -> str:
    """Unicode NFC, chữ thường."""
    return unicodedata.normalize("NFC", s).lower()


def extract_facts(text: str, *, keep_trivial: bool = False) -> list[Fact]:
    """Tách con số, ngày, giờ, số tiền, mã môn trong một đoạn văn bản (numbers.extract_facts).

    Bỏ: số thứ tự đầu dòng ("1."), số trong URL và trong trích dẫn [n], số nguyên nhỏ (<= 10) không kèm đơn vị
    (trừ khi keep_trivial=True, dùng khi dựng tập số của NGUỒN).
    """
    # giữ cách hiển thị cũ: chỉ con số ("19", không "19 triệu" / "$19") trong missing_facts, numbers_not_in_context
    return [replace(f, text=_OLD_SURFACE.sub("", f.text)) if f.kind == "money" else f
            for f in _extract(text, for_source=keep_trivial, small_rule="unit")]


def fact_keys(text: str) -> set[str]:
    """Tập khoá của mọi con số/ngày/mã trong một nguồn (kể cả số nhỏ, kể cả thành phần của ngày)."""
    return source_keys(text)


def fact_found(f: Fact, keys: set[str]) -> bool:
    """Con số / ngày / mã có trong tập khoá của nguồn không."""
    return bool(f.keys & keys)


# ---------- từ khoá ----------
STOPWORDS = frozenset("""
và của các những là có được cho trong với để từ này đó thì khi một theo về như không nếu đã sẽ đang cũng
bạn sinh viên trường iuh nên cần rất hoặc nhưng mà thể vào ra lên đến tại do bởi vì hơn nhất mỗi tất cả nhiều
ít rồi lại còn chỉ vẫn đều hay gì nào sao ai đây kia ấy nó họ chúng ta tôi mình em anh chị thông tin
dựa trên ngữ cảnh tài liệu nguồn theo sau đây gồm bao như thế nhé ạ ở số việc phải cụ thể lưu ý ví dụ
the of and to in for a an is are on with by or be as at
""".split())
WORD_RE = re.compile(r"[^\W\d_]+", re.U)


def keywords(text: str) -> list[str]:
    """Từ nội dung (âm tiết) của một mệnh đề: chữ thường, bỏ stopword, bỏ âm tiết 1 ký tự, giữ thứ tự, không trùng."""
    text = norm_text(URL_RE.sub(" ", CITE_RE.sub(" ", text)))
    out: list[str] = []
    for w in WORD_RE.findall(text):
        if len(w) > 1 and w not in STOPWORDS and w not in out:
            out.append(w)
    return out


def word_set(text: str) -> set[str]:
    """Tập mọi âm tiết của nguồn (để tính độ phủ từ khoá)."""
    return set(WORD_RE.findall(norm_text(text)))


_VI_MARKS = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]")


def vietnamese_ratio(words: set[str] | list[str]) -> float:
    """Tỉ lệ âm tiết có dấu tiếng Việt; văn bản tiếng Anh gần 0, tiếng Việt thường 0,4-0,6."""
    words = list(words)
    return sum(bool(_VI_MARKS.search(w)) for w in words) / len(words) if words else 0.0


def coverage(words: list[str], source_words: set[str]) -> float:
    """Tỉ lệ từ khoá của mệnh đề có trong nguồn (0..1); mệnh đề không có từ khoá thì 0."""
    return sum(w in source_words for w in words) / len(words) if words else 0.0


# ---------- mệnh đề ----------
@dataclass
class Claim:
    """Một mệnh đề của câu trả lời: một câu, một gạch đầu dòng hoặc một dòng bảng."""

    text: str                       # văn bản đã bỏ ký hiệu Markdown (giữ [n])
    citations: list[int]            # các số [n] gắn với mệnh đề
    line: int                       # số dòng (từ 0) trong câu trả lời
    kind: str                       # "sentence" | "bullet" | "table_row"
    # mọi [n] trên cùng dòng (cùng đoạn / gạch đầu dòng / dòng bảng): nguồn "gần" để xét supported_nearby
    block_citations: list[int] = field(default_factory=list)


_CITE_GROUP = re.compile(r"(?:\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]\s*)+")


def cite_scopes(text: str) -> list[tuple[str, list[int]]]:
    """Phạm vi của từng trích dẫn trong một câu / gạch đầu dòng / dòng bảng.

    Một cụm [n] (kể cả "[1][3]") áp cho các vế đứng trước nó, tính từ sau cụm [n] liền trước trong cùng câu. Phần chữ
    sau cụm cuối cùng ("Theo [1], học phí 17,8 triệu.") lấy cụm gần nhất phía trước. Câu không có [n]: một phần, [].

    Ví dụ: "Thực tập 5 tín chỉ [7], 60 giờ [3]." -> [("Thực tập 5 tín chỉ [7]", [7]), (", 60 giờ [3]", [3]), (".", [3])].
    """
    groups = list(_CITE_GROUP.finditer(text))
    if not groups:
        return [(text, [])]
    out: list[tuple[str, list[int]]] = []
    pos = 0
    for g in groups:
        out.append((text[pos:g.end()], parse_citations(g.group(0))))
        pos = g.end()
    if text[pos:].strip():
        out.append((text[pos:], out[-1][1]))
    return out


_ABBREV_END = re.compile(r"(?:\bTP|\bTp|v\.v|\bThS|\bTS|\bPGS|\bGS|\bSt|\bNo|\bĐ/c)\.$")
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=\S)")
_ONLY_CITES = re.compile(r"^(?:\s*\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]\s*)+[.,;:]?$")
_LEAD_CITES = re.compile(r"^((?:\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]\s*)+)")
_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


# ---------- câu từ chối / câu hướng dẫn (meta) ----------
# Dùng chung với bộ dò từ chối eval/common.py (is_refusal). So trên chữ thường, đã bỏ ** và [n].
# Câu "từ chối": nói tài liệu / ngữ cảnh không có thông tin, số liệu, môn học...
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
# Câu khuyên liên hệ (is_refusal: không tính là nội dung trả lời, cũng không tính là từ chối). Rộng: khớp cả câu chỉ
# nhắc "phòng đào tạo" nên KHÔNG dùng để quyết định câu meta (xem CONTACT_RE).
ADVICE_RE = re.compile(r"liên hệ|hỏi (?:trực tiếp|thêm|phòng)|cố vấn học tập|phòng đào tạo|tham khảo thêm|nguồn tham khảo")
# Lời hướng dẫn liên hệ cho câu meta: phải có động từ (hỏi / liên hệ / xem...) và nơi cần hỏi trong vài từ sau đó,
# để câu thông tin như "Phòng Đào tạo ở tầng trệt nhà B" không bị coi là meta
CONTACT_RE = re.compile(r"(?:hỏi|liên hệ|tham khảo|kiểm tra|xem|truy cập|theo dõi)(?: [^ ,.;:]+){0,6}? "
                        r"(?:phòng|cố vấn|khoa|giáo vụ|nhà trường|trường|website|trang web|cổng thông tin|bộ phận"
                        r"|ứng dụng)")
# lời khuyên dành cho người hỏi phải có từ khuyên: "Sinh viên ... cần liên hệ Khoa Ngoại ngữ" (quy trình trong quy chế,
# 4B g01, f12) hay "Ngữ cảnh chỉ đề cập đến việc liên hệ..." (4B o07) là khẳng định nội dung, vẫn phải kiểm chứng
ADVISORY_RE = re.compile(r"\b(?:hãy|nên|vui lòng|xin|có thể)\b")
# vế từ chối của câu meta phải nói về ngữ cảnh / tài liệu: "điểm chưa hoàn thiện do chưa đủ dữ liệu - ký hiệu X"
# (4B r15) khớp REFUSAL_RES nhưng là nội dung quy chế
META_CONTEXT_RE = re.compile(r"ngữ cảnh|tài liệu|văn bản|nguồn|thông tin|phạm vi|được cung cấp|đề cập")
# vế chỉ là từ nối / lời mở đầu, không mang thông tin
_FILLER_CLAUSE = re.compile(r"^(?:tuy nhiên|hiện tại|hiện nay|ngoài ra|do đó|vì vậy|vì thế|rất tiếc|xin lỗi|thưa bạn"
                            r"|lưu ý|như vậy)?$")
# vế điều kiện / mục đích ("nếu bạn cần thông tin chi tiết...", "để biết thêm...") đi kèm lời hướng dẫn
_CONDITION_CLAUSE = re.compile(r"^(?:nếu|để|khi|trong trường hợp)\b")
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?=(?:nhưng|tuy nhiên|vì|do đó|và vui lòng|vui lòng)\s)")


def is_meta_claim(text: str) -> bool:
    """Cả câu chỉ là lời từ chối ("chưa có thông tin ... trong ngữ cảnh") hoặc hướng dẫn liên hệ ("hãy hỏi phòng Đào
    tạo"), không khẳng định sự thật nào về nội dung, nên không kiểm chứng theo nguồn.

    Tách câu thành vế (dấu phẩy, chấm phẩy, hai chấm, "nhưng", "vì"...). Câu là meta khi có ít nhất một vế meta và MỌI
    vế còn lại chỉ là từ nối hoặc vế điều kiện / mục đích không có số liệu. Vế meta là:
      * vế từ chối: khớp REFUSAL_RES và nói về ngữ cảnh / tài liệu / thông tin (META_CONTEXT_RE);
      * vế hướng dẫn: khớp CONTACT_RE, có từ khuyên (ADVISORY_RE: hãy, nên, vui lòng...) và không có số liệu
        (số điện thoại, địa chỉ có số là thông tin cần kiểm chứng).
    Câu vừa có thông tin vừa có lời khuyên liên hệ, và dòng bảng, thì không phải meta (vẫn kiểm chứng phần thông tin).
    """
    s = norm_text(strip_md(CITE_RE.sub(" ", URL_RE.sub(" ", text))))
    s = re.sub(r"^(?:[-*+•>]|\d{1,3}[.)])\s+", "", s).strip(" .!?…")
    if not s or "|" in s:
        return False
    has_meta = False
    for clause in (c.strip(" .!?…") for c in _CLAUSE_SPLIT.split(s)):
        refusal = any(r.search(clause) for r in REFUSAL_RES) and META_CONTEXT_RE.search(clause)
        advice = CONTACT_RE.search(clause) and ADVISORY_RE.search(clause) and not extract_facts(clause)
        if refusal or advice:
            has_meta = True
        elif _FILLER_CLAUSE.match(clause) or _CONDITION_CLAUSE.match(clause) and not extract_facts(clause):
            continue
        else:
            return False
    return has_meta


def strip_md(s: str) -> str:
    """Bỏ ký hiệu Markdown đơn giản (**, __, `, >) và khoảng trắng thừa."""
    s = re.sub(r"\*\*|__|`|<br\s*/?>", " ", s)
    s = re.sub(r"(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def split_sentences(text: str) -> list[str]:
    """Tách câu theo dấu . ! ? … rồi gộp lại các chỗ tách nhầm sau chữ viết tắt (TP., v.v.)."""
    pieces = _SENT_SPLIT.split(text)
    out: list[str] = []
    for p in pieces:
        if out and _ABBREV_END.search(out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def split_claims(answer: str) -> list[Claim]:
    """Tách câu trả lời thành mệnh đề.

    * Dòng bảng (trừ dòng tiêu đề và dòng ---) = một mệnh đề.
    * Gạch đầu dòng / dòng thường: tách câu; mỗi câu = một mệnh đề.
    * Bỏ dòng tiêu đề Markdown (#...), dòng trống, đường kẻ ---.
    * Trích dẫn đứng riêng sau dấu chấm ("... đăng ký. [1][2]") được gắn vào câu ngay trước nó.
    """
    lines = answer.splitlines()
    claims: list[Claim] = []
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#") or re.fullmatch(r"[-*_=]{3,}", s):
            continue
        if s.startswith("|"):
            if _TABLE_SEP.match(s):
                continue
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if _TABLE_SEP.match(nxt):  # dòng tiêu đề bảng
                continue
            cells = [strip_md(c) for c in s.strip("|").split("|")]
            text = " | ".join(c for c in cells if c)
            if text:
                claims.append(Claim(text, parse_citations(text), i, "table_row"))
            continue
        kind = "sentence"
        m = re.match(r"^(?:[-*+•]|\d+[.)])\s+", s)
        if m:
            kind, s = "bullet", s[m.end():]
        s = strip_md(s.lstrip(">").strip())
        for sent in split_sentences(s):
            lead = _LEAD_CITES.match(sent)
            if lead and not _ONLY_CITES.match(sent) and claims and claims[-1].line == i:
                # "... dữ liệu. [2] Ngoài ra ..." : [2] thuộc câu trước
                claims[-1].text += " " + lead.group(1).strip()
                claims[-1].citations += [c for c in parse_citations(lead.group(1)) if c not in claims[-1].citations]
                sent = sent[lead.end():]
            if _ONLY_CITES.match(sent) and claims and claims[-1].line == i:
                claims[-1].text += " " + sent
                claims[-1].citations += [c for c in parse_citations(sent) if c not in claims[-1].citations]
                continue
            if _ONLY_CITES.match(sent):  # trích dẫn đứng riêng một dòng: gắn vào mệnh đề trước đó
                if claims:
                    claims[-1].citations += [c for c in parse_citations(sent) if c not in claims[-1].citations]
                continue
            claims.append(Claim(sent, parse_citations(sent), i, kind))
    by_line: dict[int, list[int]] = {}
    for c in claims:
        by_line.setdefault(c.line, [])
        by_line[c.line] += [n for n in c.citations if n not in by_line[c.line]]
    for c in claims:
        c.block_citations = by_line[c.line]
    return claims


# ---------- nguồn ----------
def split_context(context: str) -> list[str]:
    """Tách NGỮ CẢNH đã dựng bằng format_point (rag/generation/generator.py) thành từng nguồn [1], [2], ...

    Nhận cả tin nhắn đầy đủ gửi LLM (trường "context" của answers-*.jsonl: "...NGỮ CẢNH:\\n...\\n\\nCÂU HỎI: ...").
    Mỗi nguồn bắt đầu bằng "[n] " ở đầu khối, các khối cách nhau một dòng trống; số n phải tăng dần từ 1,
    nên "[2]" nằm giữa nội dung một chunk không làm tách nhầm.

    Returns:
        Danh sách văn bản nguồn (gồm dòng đầu "[n] tiêu đề — mục (ban hành …)" và nội dung); phần tử i là nguồn [i+1].
    """
    start = context.find("NGỮ CẢNH:\n")
    body = context[start + len("NGỮ CẢNH:\n"):] if start >= 0 else context
    end = body.rfind("\n\nCÂU HỎI:")
    if end >= 0:
        body = body[:end]
    if not body.startswith("[1] "):
        return []
    sources: list[str] = []
    pos, k = 0, 2
    while True:
        nxt = body.find(f"\n\n[{k}] ", pos)
        if nxt < 0:
            sources.append(body[pos:].strip())
            return sources
        sources.append(body[pos:nxt].strip())
        pos, k = nxt + 2, k + 1
