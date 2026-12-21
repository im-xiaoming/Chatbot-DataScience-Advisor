"""Kiểm chứng số liệu: mọi con số, ngày, giờ, số tiền, phần trăm, mã môn trong câu trả lời phải có trong đoạn tài liệu
mà câu đó trích dẫn [n].

Vị trí trong luồng: chạy sau khi sinh xong câu trả lời RAG. agent/agent.py (node generate) gửi kết quả trong khoá
"verification" của sự kiện "done" để giao diện cảnh báo; eval/run_answers.py đếm thành chỉ số unsupported_facts,
wrong_citation_facts, fact_support_rate; eval/verify_saved.py chấm lại các file answers-*.jsonl đã lưu.

Phạm vi trích dẫn (rag.verification.text.cite_scopes): một cụm [n] áp cho các vế đứng trước nó, tính từ sau cụm [n]
liền trước trong cùng câu / gạch đầu dòng / dòng bảng; phần chữ sau cụm cuối cùng lấy cụm gần nhất phía trước.
"Cùng đoạn" là cùng một dòng của câu trả lời (đoạn văn, gạch đầu dòng hoặc dòng bảng).

Cách chấm từng dữ kiện:
  supported         có trong một nguồn [n] thuộc phạm vi của vế chứa nó; câu không ghi [n] thì so với mọi nguồn
  supported_nearby  không có trong phạm vi nhưng có ở nguồn được trích trong cùng đoạn (không tính là lỗi, vẫn ghi lại)
  role_mismatch     có trong nguồn (supported / supported_nearby) nhưng vai trò khác: ~8 từ quanh số ở câu trả lời và
                    ở nguồn thuộc các nhóm vai trò rời nhau (ROLE_GROUPS: ban hành / bắt đầu / hạn / hồ sơ / học phí /
                    lương / điểm / tín chỉ), ví dụ ngày ban hành thông báo bị gọi là ngày nộp hồ sơ. Cảnh báo nhẹ, kèm
                    "role" (ngữ cảnh hai bên). Chỉ gắn khi câu trả lời có vai trò và MỌI chỗ số đó xuất hiện trong các
                    nguồn liên quan đều có vai trò nhận ra được mà không trùng nhóm nào (chỗ không rõ vai trò thì bỏ qua).
  wrong_citation    chỉ có ở nguồn không được trích trong đoạn đó (trích nhầm số)
  derived           không có nguyên văn trong nguồn nhưng là kết quả phép tính đơn giản (không tính là lỗi, kèm
                    "formula"; giao diện chỉ hiện mức thông tin). Chỉ xét khi câu có dấu hiệu tính toán (tổng, chênh
                    lệch, tăng, gấp, tỉ lệ...) và số có đơn vị: tổng các số cùng đơn vị vừa liệt kê trong câu trả lời
                    (các số đó phải có nguồn), hoặc tổng / hiệu / tích / thương của 2 số cùng đơn vị trong nguồn được
                    trích (đích là % thì thêm a / b × 100).
  unsupported       không có ở đoạn nguồn nào và không suy ra được (bịa)

Chuẩn hoá để so (không phân biệt cách viết):
  * Unicode NFC; "ngày 16 tháng 4 năm 2026" -> 16/4/2026; "3(2,2,6)" (tín chỉ) -> 3.
  * Số: bỏ dấu phân cách hàng nghìn, thống nhất dấu thập phân. Số có hai cách hiểu thì giữ cả hai
    ("1.839" -> 1839 hoặc 1,839; "17.800" -> 17800 hoặc 17,8).
  * Đơn vị tiền: "17,8 triệu" = 17.800.000 (triệu, nghìn/ngàn, tỷ/tỉ; VND, đ, đồng, USD, $ không đổi giá trị).
    Số kèm triệu/nghìn/tỷ trong câu trả lời chỉ khớp theo giá trị đã nhân, để "18 triệu" không khớp "18 tháng".
  * Ngày so theo (ngày, tháng, năm); ngày trong câu trả lời ghi thiếu năm ("16/04") khớp ngày có năm trong nguồn,
    còn ngày có năm thì nguồn phải có đúng năm đó. Giờ so theo (giờ, phút): 8h30 = 8:30 = 8 giờ 30.
  * Số điện thoại (0 + 9-10 chữ số) so theo dãy chữ số.
Bỏ qua để tránh báo nhầm: câu meta (cả câu chỉ là lời từ chối / hướng dẫn liên hệ, text.is_meta_claim), số trong [n], số đánh danh sách đầu dòng ("1.", "2)"), số đã có trong câu hỏi, số nhỏ <= 10
đứng ngay trước/sau "học kỳ / kỳ / HK / năm / bước / nhóm" (học kỳ do course_check.py kiểm tra).
"""
from __future__ import annotations

import re
from collections.abc import Sequence

# module lá (không import rag.generation): phần đọc số dùng chung với rag/verification/text.py
from rag.verification.numbers import (
    Fact,
    extract_facts,
    nfc,
    parse_citations,
    prepare,
    source_keys,
    unit_word,
)
from rag.verification.text import cite_scopes, is_meta_claim

from .generator import format_point
from .types import FactCounts, FactVerification, Point, RoleContext, VerifiedFact

__all__ = ["Fact", "extract_facts", "flagged", "parse_citations", "source_keys", "split_sentences", "verify_facts"]


# ---------- câu ----------
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=\S)")
_ABBREV_END = re.compile(r"(?:\bTP|\bTp|v\.v|\bThS|\bTS|\bPGS|\bGS)\.$")
_ONLY_CITES = re.compile(r"^(?:\s*\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]\s*)+[.,;:]?$")
_LEAD_CITES = re.compile(r"^((?:\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]\s*)+)")
_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def split_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """Tách câu trả lời thành câu (dòng bảng và gạch đầu dòng cũng là một "câu"), kèm các [n] của câu.

    Bỏ dòng tiêu đề bảng và dòng ---. Trích dẫn đứng riêng ("... đăng ký. [1][2]") hoặc đứng đầu câu sau
    ("... dữ liệu. [2] Ngoài ra") được gắn vào câu đứng trước trên cùng dòng.
    """
    return [(t, c) for t, c, _ in _split_lines(answer)]


def _split_lines(answer: str) -> list[tuple[str, list[int], int]]:
    """Như split_sentences, kèm số dòng (từ 0) của mỗi câu."""
    lines = answer.splitlines()
    out: list[tuple[str, list[int], int]] = []
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or re.fullmatch(r"[-*_=]{3,}", s):
            continue
        if s.startswith("|"):
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if _TABLE_SEP.match(s) or _TABLE_SEP.match(nxt):
                continue
            out.append((s, parse_citations(s), i))
            continue
        parts: list[str] = []
        for p in _SENT_SPLIT.split(s):
            if parts and _ABBREV_END.search(parts[-1]):
                parts[-1] += " " + p
            else:
                parts.append(p)
        for p in parts:
            lead = _LEAD_CITES.match(p)
            if lead and out and out[-1][2] == i:
                prev, cites, ln = out[-1]
                out[-1] = (prev + " " + lead.group(1).strip(),
                           cites + [c for c in parse_citations(lead.group(1)) if c not in cites], ln)
                p = p[lead.end():]
                if not p.strip() or _ONLY_CITES.match(p):
                    continue
            if _ONLY_CITES.match(p):
                continue
            out.append((p, parse_citations(p), i))
    return out


# ---------- số do mô hình tự tính ----------
# câu phải có dấu hiệu tính toán thì mới xét "derived" (không có thì số lạ vẫn là unsupported)
CALC_CUE_RE = re.compile(r"tổng|cộng|chênh|hơn|kém|gấp|còn lại|tăng|giảm|ròng|hiệu|tỉ lệ|tỷ lệ|chiếm|trung bình|"
                         r"tất cả|toàn bộ|nhân|chia|=", re.I)
SUM_CUE_RE = re.compile(r"tổng|cộng|tất cả|toàn bộ|=", re.I)
MAX_POOL = 80             # tối đa số toán hạng cùng đơn vị lấy từ nguồn (giới hạn tổ hợp)
_TABLE_SEP_LINE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def numbers_with_units(text: str, *, for_source: bool) -> list[tuple[int, str, Fact]]:
    """Các số / tiền / phần trăm của một văn bản kèm (dòng, đơn vị); số trong bảng lấy đơn vị theo tiêu đề cột."""
    lines = text.splitlines()
    out: list[tuple[int, str, Fact]] = []
    header: list[str] = []
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("|"):
            if _TABLE_SEP_LINE.match(s):
                continue
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if _TABLE_SEP_LINE.match(nxt):  # dòng tiêu đề bảng: nhớ đơn vị từng cột
                header = [unit_word(c) for c in s.split("|")]
                continue
        else:
            header = []
        for f in extract_facts(line, for_source=for_source):
            if f.kind in ("number", "money", "percent") and f.nums:
                unit = f.unit or (header[f.col] if 0 <= f.col < len(header) else "")
                out.append((i, unit, f))
    return out


def _fmt(v: float) -> str:
    """Số gọn cho công thức: 13.0 -> "13", 17800000.0 -> "17800000", 0.125 -> "0.125"."""
    return f"{v:.10g}"


def _close(x: float, target: tuple[float, float]) -> bool:
    return abs(x - target[0]) <= target[1] + 1e-9


def find_formula(targets: Sequence[tuple[float, float]], pool: Sequence[float], listed: Sequence[float], *,
                 ops: str = "+-×/", allow_sum_list: bool = False) -> str:
    """Công thức đơn giản cho ra một giá trị trong targets (đã kèm sai số làm tròn); "" nếu không có.

    Thứ tự thử: tổng danh sách số cùng đơn vị đứng ngay trước trong câu trả lời (listed, cũ -> mới; chỉ khi
    allow_sum_list; cả danh sách rồi k >= 2 số liền trước), rồi phép tính 2 số trong pool (số cùng đơn vị của nguồn
    được trích): ops gồm "+", "-", "×", "/" và "%" (tỉ lệ a / b × 100, cho đích là phần trăm).
    """
    vals = list(dict.fromkeys(pool))[:MAX_POOL]
    for t in targets:
        if allow_sum_list and len(listed) >= 2:
            for k in range(len(listed), 1, -1):
                part = listed[-k:]
                if _close(sum(part), t):
                    return " + ".join(_fmt(x) for x in part)
        for i, a in enumerate(vals):
            for b in vals[i:]:
                if "+" in ops and _close(a + b, t):
                    return f"{_fmt(a)} + {_fmt(b)}"
                if "-" in ops and _close(abs(a - b), t):
                    return f"{_fmt(max(a, b))} - {_fmt(min(a, b))}"
                if "×" in ops and _close(a * b, t):
                    return f"{_fmt(a)} × {_fmt(b)}"
                for p, q in ((a, b), (b, a)):
                    if "/" in ops and q and _close(p / q, t):
                        return f"{_fmt(p)} / {_fmt(q)}"
                    if "%" in ops and q and _close(p / q * 100, t):
                        return f"{_fmt(p)} / {_fmt(q)} × 100"
    return ""


# ---------- vai trò của số (role_mismatch) ----------
# nhóm vai trò: một số trong câu trả lời và chính số đó trong nguồn phải có chung ít nhất một nhóm (nếu hai bên đều rõ)
ROLE_GROUPS: dict[str, re.Pattern[str]] = {name: re.compile(rx, re.I) for name, rx in {
    "ban_hanh": r"ban hành|\bký\b|\bkí\b|thông báo|công bố",
    "bat_dau": r"bắt đầu|từ ngày|\bmở\b|khai giảng|khởi điểm|\btừ\s*$",
    "han": r"\bhạn\b|kết thúc|đến ngày|chậm nhất|trước ngày|\bđến\s*$",
    "ho_so": r"hồ sơ|đăng ký|xét tuyển|nộp đơn",
    "hoc_phi": r"học phí",
    "luong": r"lương|thu nhập",
    # "điểm e)" là điểm của điều khoản; khởi điểm / thời điểm / địa điểm... không phải điểm số
    "diem": r"(?<!khởi )(?<!thời )(?<!địa )(?<!đặc )(?<!quan )(?<!ưu )\bđiểm\b(?!\s*[a-zđ]\))",
    "tin_chi": r"tín chỉ",
}.items()}
# dòng ký văn bản hành chính "Thành phố Hồ Chí Minh, ngày 16 tháng 4 năm 2026" = ngày ban hành
PLACE_DATE_RE = re.compile(r"(?:thành phố|\btp\b\.?|hà nội)[^,\n]{0,30},\s*(?:ngày\s*)?$", re.I)
ROLE_WORDS_BEFORE = 8
ROLE_WORDS_AFTER = 3
ROLE_KINDS = ("date", "money", "number", "percent")
# ban hành / bắt đầu / hạn / hồ sơ chỉ là vai trò của NGÀY ("từ 2.00 trở lên", "trong vòng 30 ngày" không phải mốc thời
# gian); học phí / lương / điểm / tín chỉ chỉ là vai trò của số, tiền, phần trăm
DATE_ROLES = frozenset({"ban_hanh", "bat_dau", "han", "ho_so"})


def role_window(text: str, start: int, end: int) -> str:
    """~8 từ trước và 3 từ sau đoạn [start, end) trong cùng dòng (đã prepare), có cả chính số đó ở giữa."""
    a = text.rfind("\n", 0, start) + 1
    b = text.find("\n", end)
    before = text[a:start].split()[-ROLE_WORDS_BEFORE:]
    after = text[end: b if b >= 0 else len(text)].split()[:ROLE_WORDS_AFTER]
    return " ".join([*before, text[start:end], *after])


def roles_of(text: str, start: int, end: int, kind: str = "date") -> set[str]:
    """Các nhóm vai trò (hợp với loại dữ kiện kind) trong cửa sổ quanh [start, end); "ban_hanh" thêm khi trước ngày
    là "<Thành phố ...>, ngày"."""
    a = text.rfind("\n", 0, start) + 1
    b = text.find("\n", end)
    before = " ".join(text[a:start].split()[-ROLE_WORDS_BEFORE:])
    after = " ".join(text[end: b if b >= 0 else len(text)].split()[:ROLE_WORDS_AFTER])
    found = {name for name, rx in ROLE_GROUPS.items() if rx.search(before)}
    found |= {name for name, rx in ROLE_GROUPS.items() if name not in ("bat_dau", "han") and rx.search(after)}
    if PLACE_DATE_RE.search(before):
        found.add("ban_hanh")
    return found & DATE_ROLES if kind == "date" else found - DATE_ROLES


def _mark_role_mismatch(texts: Sequence[str], facts: list[VerifiedFact], found: list[tuple[int, Fact, int]],
                        block: dict[int, set[int]], counts: FactCounts) -> None:
    """Đổi dữ kiện supported / supported_nearby thành "role_mismatch" khi vai trò hai bên rời nhau (sửa tại chỗ)."""
    src_cache: dict[int, tuple[str, list[Fact]]] = {}
    for ln, f, k in found:
        rec = facts[k]
        if rec["status"] not in ("supported", "supported_nearby") or f.kind not in ROLE_KINDS:
            continue
        sent = prepare(rec["sentence"])
        pos = sent.find(f.text)
        if pos < 0:
            continue
        ans_roles = roles_of(sent, pos, pos + len(f.text), f.kind)
        if not ans_roles:
            continue
        scope = rec["cited"] if rec["status"] == "supported" and rec["cited"] else sorted(block.get(ln, set()))
        srcs = [n for n in rec["found_in"] if n in scope] or rec["found_in"]
        src_roles: set[str] = set()
        contexts: list[str] = []
        unclear = False
        for n in srcs:
            if n not in src_cache:
                src_cache[n] = (prepare(texts[n - 1]), extract_facts(texts[n - 1], for_source=True))
            ptext, sfacts = src_cache[n]
            for g in sfacts:
                if g.keys & f.keys:
                    r = roles_of(ptext, g.start, g.start + len(g.text), f.kind)
                    unclear = unclear or not r
                    src_roles |= r
                    contexts.append(f"[{n}] {role_window(ptext, g.start, g.start + len(g.text))}")
        if unclear or not src_roles or ans_roles & src_roles:
            continue
        role: RoleContext = {"answer": role_window(sent, pos, pos + len(f.text)), "answer_roles": sorted(ans_roles),
                             "source": contexts[:3], "source_roles": sorted(src_roles)}
        counts[rec["status"]] -= 1  # type: ignore[literal-required]
        rec["status"], rec["role"] = "role_mismatch", role
        counts["role_mismatch"] += 1


# ---------- kiểm chứng ----------
def verify_facts(answer: str, sources: Sequence[Point | str], question: str = "") -> FactVerification:
    """Kiểm chứng từng dữ kiện số trong câu trả lời theo các đoạn nguồn (xem docstring đầu module).

    Args:
        answer: câu trả lời của chatbot.
        sources: các đoạn trong NGỮ CẢNH theo thứ tự [1..n]: Point (dựng lại bằng format_point như lúc gửi LLM)
            hoặc văn bản từng đoạn (khi chấm lại file eval đã lưu).
        question: câu hỏi; số đã có trong câu hỏi không bị kiểm tra.

    Returns:
        {"facts": [{text, kind, sentence, cited, status, found_in, (formula), (role)}], "counts": {supported,
        supported_nearby, role_mismatch, derived, wrong_citation, unsupported}}; cited là các [n] trong phạm vi của vế
        chứa dữ kiện, found_in là các [n] thực sự chứa dữ kiện, formula chỉ có ở dữ kiện derived ("24 = 8 + 16"), role
        chỉ có ở dữ kiện role_mismatch.
    """
    texts = [s if isinstance(s, str) else format_point(i, s) for i, s in enumerate(sources, 1)]
    src_keys = [source_keys(t) for t in texts]
    q_keys = source_keys(question) if question else set()
    facts: list[VerifiedFact] = []
    counts: FactCounts = {"supported": 0, "supported_nearby": 0, "role_mismatch": 0, "derived": 0, "wrong_citation": 0,
                          "unsupported": 0}
    found: list[tuple[int, Fact, int]] = []  # (dòng, dữ kiện, vị trí trong facts) để xét "derived" sau
    sentences = _split_lines(answer)
    block: dict[int, set[int]] = {}  # dòng -> mọi [n] trích trên dòng đó
    for _, cites, line in sentences:
        block.setdefault(line, set()).update(cites)
    for sentence, sent_cites, line in sentences:
        if is_meta_claim(sentence):  # câu từ chối / hướng dẫn liên hệ: số trong đó không phải khẳng định nội dung
            continue
        seen: set[str] = set()
        for seg, cited in cite_scopes(sentence):
            for f in extract_facts(seg):
                if f.keys & q_keys or f.text in seen:
                    continue
                seen.add(f.text)
                found_in = [n for n, keys in enumerate(src_keys, 1) if f.keys & keys]
                if not sent_cites:
                    status = "supported" if found_in else "unsupported"
                elif any(n in cited for n in found_in):
                    status = "supported"
                elif any(n in block[line] for n in found_in):
                    status = "supported_nearby"
                else:
                    status = "wrong_citation" if found_in else "unsupported"
                counts[status] += 1  # type: ignore[literal-required]  # status luôn là một khoá của FactCounts
                found.append((line, f, len(facts)))
                facts.append({"text": f.text, "kind": f.kind, "sentence": nfc(sentence.strip())[:300], "cited": cited,
                              "status": status, "found_in": found_in})
    _mark_derived(answer, texts, facts, found, block, counts)
    _mark_role_mismatch(texts, facts, found, block, counts)
    return {"facts": facts, "counts": counts}


def _mark_derived(answer: str, texts: Sequence[str], facts: list[VerifiedFact], found: list[tuple[int, Fact, int]],
                  block: dict[int, set[int]], counts: FactCounts) -> None:
    """Đổi các dữ kiện unsupported là kết quả phép tính đơn giản thành "derived" (sửa facts, counts tại chỗ)."""
    todo = [(ln, f, k) for ln, f, k in found if facts[k]["status"] == "unsupported" and f.kind in ("number", "money",
                                                                                                    "percent")]
    if not todo:
        return
    ans_units = {(ln, f.text): u for ln, u, f in numbers_with_units(answer, for_source=False)}
    src_pools: list[dict[str, list[float]]] = []
    for t in texts:
        pool: dict[str, list[float]] = {}
        for _, u, f in numbers_with_units(t, for_source=True):
            if u:
                pool.setdefault(u, []).extend(v for v, _ in f.nums)
        src_pools.append(pool)
    lines = answer.splitlines()
    section = [0] * (len(lines) + 1)  # mục = khối dòng tính từ tiêu đề Markdown gần nhất
    for i, raw in enumerate(lines):
        section[i] = i if raw.lstrip().startswith("#") else (section[i - 1] if i else 0)
    for ln, f, k in todo:
        rec = facts[k]
        unit = ans_units.get((ln, f.text)) or f.unit
        if not unit or not CALC_CUE_RE.search(rec["sentence"]):
            continue
        # các số cùng đơn vị đã nêu trước nó trong cùng mục, có nguồn đỡ (tổng "các môn vừa liệt kê")
        listed = [g.nums[0][0] for ln2, g, k2 in found
                  if k2 < k and section[ln2] == section[ln] and (ans_units.get((ln2, g.text)) or g.unit) == unit
                  and facts[k2]["status"] in ("supported", "supported_nearby") and g.nums]
        srcs = sorted(block.get(ln, set())) or list(range(1, len(texts) + 1))
        pools = [src_pools[n - 1] for n in srcs if 1 <= n <= len(texts)]
        same = [v for p in pools for v in p.get(unit, [])]
        formula = find_formula(f.nums, same, listed, ops="+-×/" if unit != "%" else "+-",
                               allow_sum_list=bool(SUM_CUE_RE.search(rec["sentence"])))
        if not formula and unit == "%":  # tỉ lệ: a / b × 100 với a, b cùng một đơn vị khác %
            for u in {u for p in pools for u in p if u not in ("%", "")}:
                formula = find_formula(f.nums, [v for p in pools for v in p.get(u, [])], [], ops="%")
                if formula:
                    break
        if formula:
            rec["status"], rec["formula"] = "derived", f"{f.text} = {formula}"
            counts["unsupported"] -= 1
            counts["derived"] += 1


def flagged(result: FactVerification) -> list[VerifiedFact]:
    """Các dữ kiện bị gắn cờ (unsupported, wrong_citation, và cảnh báo nhẹ role_mismatch); supported_nearby và
    derived không phải lỗi."""
    return [f for f in result["facts"] if f["status"] in ("unsupported", "wrong_citation", "role_mismatch")]
