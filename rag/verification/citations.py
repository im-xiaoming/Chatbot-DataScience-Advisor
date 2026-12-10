"""Kiểm chứng trích dẫn: mỗi mệnh đề có ghi [n] thì nguồn [n] có "đỡ" được mệnh đề đó không.

Cách chấm một mệnh đề có trích dẫn (không dùng LLM):
  (a) Số liệu: mọi con số / ngày / mã môn trong mệnh đề phải có trong nguồn được trích CHO VẾ CHỨA NÓ, sau khi chuẩn
      hoá (17,8 = 17.8; 17.800.000 = 17,8 triệu; 15/12/2025 = ngày 15 tháng 12 năm 2025). Phạm vi trích dẫn
      (text.cite_scopes): [n] áp cho các vế đứng trước nó tới [n] liền trước trong cùng câu. Số không có trong phạm vi
      nhưng có ở nguồn được trích trong CÙNG ĐOẠN (cùng dòng: đoạn văn / gạch đầu dòng / dòng bảng) thì không tính là
      thiếu, ghi vào nearby_facts.
  (b) Độ phủ từ khoá: tỉ lệ âm tiết nội dung (bỏ stopword) của mệnh đề có trong nguồn được trích.
  supported   : (a) đủ và độ phủ >= SUPPORT_COVERAGE
  supported_nearby: như supported nhưng có số chỉ khớp nguồn cùng đoạn (không tính là lỗi, vẫn ghi lại)
  unsupported : độ phủ < MIN_COVERAGE, hoặc mệnh đề có số liệu mà không số nào có trong nguồn,
                hoặc mọi [n] trỏ tới nguồn không tồn tại
  partial     : còn lại (ví dụ đủ từ khoá nhưng thiếu một con số, hay chỉ phủ một phần)
  skipped     : mệnh đề quá ngắn (< MIN_KEYWORDS từ khoá và không có số liệu) nên không đủ căn cứ chấm.
  meta        : cả câu chỉ là lời từ chối ("chưa có thông tin ... trong ngữ cảnh") hoặc hướng dẫn liên hệ ("hãy hỏi
                phòng Đào tạo"), không khẳng định sự thật nào (text.is_meta_claim): không chấm, không tính là lỗi,
                không vào citation_precision; đếm riêng ở meta_claims. Câu vừa có thông tin vừa có lời khuyên vẫn chấm.

Chỉ số (xem summarize_claims):
  citation_precision      (supported + supported_nearby) / số mệnh đề có trích dẫn được chấm (bỏ skipped, meta)
  meta_claims             số mệnh đề meta (từ chối / hướng dẫn liên hệ), có hay không có trích dẫn
  unsupported_claims      số mệnh đề có trích dẫn bị chấm unsupported
  uncited_factual_claims  số mệnh đề có số liệu / mã môn mà không ghi nguồn
  wrong_source            số mệnh đề không được nguồn đã trích đỡ nhưng một nguồn KHÁC trong ngữ cảnh đỡ đủ
                          (trích nhầm số)
Tuỳ chọn NLI (nli_recheck): nhờ LLM chấm lại các mệnh đề partial; mặc định không dùng.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from .text import (
    Claim, cite_scopes, coverage, extract_facts, fact_found, fact_keys, is_meta_claim, keywords, split_claims,
    split_sentences, vietnamese_ratio, word_set,
)
from .types import ClaimCheck, CitationSummary

logger = logging.getLogger(__name__)

SUPPORT_COVERAGE = 0.5   # độ phủ từ khoá tối thiểu để coi là "đỡ"
MIN_COVERAGE = 0.25      # dưới mức này coi như nguồn không nói về mệnh đề
MIN_KEYWORDS = 3         # mệnh đề ít từ khoá hơn (và không có số liệu) thì không chấm
EVIDENCE_CHARS = 240     # độ dài tối đa đoạn bằng chứng gửi về giao diện
ENGLISH_MAX_VI_RATIO = 0.1  # nguồn có dưới 10% âm tiết mang dấu tiếng Việt: coi là tiếng Anh


class SourceIndex:
    """Nguồn đã tiền xử lý: tập âm tiết, tập khoá số liệu, các câu (để lấy đoạn bằng chứng)."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.words = word_set(text)
        self.english = vietnamese_ratio(self.words) < ENGLISH_MAX_VI_RATIO  # tài liệu tiếng Anh (O*NET, WEF...)
        self.keys = fact_keys(text)
        body = text.split("\n", 1)[1] if "\n" in text else text  # bỏ dòng đầu "[n] tiêu đề — mục"
        self.sentences = [s for line in body.splitlines() for s in split_sentences(line.strip()) if len(s) > 15]


def _evidence(claim_words: list[str], src: SourceIndex) -> str:
    """Câu của nguồn chứa nhiều từ khoá của mệnh đề nhất (để giao diện tô sáng)."""
    best, score = "", 0.0
    for s in src.sentences:
        ws = word_set(s)
        sc = sum(w in ws for w in claim_words)
        if sc > score:
            best, score = s, sc
    return best[:EVIDENCE_CHARS]


def check_claim(claim: Claim, sources: Sequence[SourceIndex]) -> ClaimCheck:
    """Chấm một mệnh đề theo các nguồn được trích (xem docstring đầu module)."""
    words = keywords(claim.text)
    # mỗi số kèm các [n] trong phạm vi của vế chứa nó
    scoped = [(f, [n for n in cites if 1 <= n <= len(sources)])
              for seg, cites in cite_scopes(claim.text) for f in extract_facts(seg)]
    facts = [f for f, _ in scoped]
    valid = [n for n in claim.citations if 1 <= n <= len(sources)]
    res: ClaimCheck = {"text": claim.text, "line": claim.line, "citations": claim.citations,
                       "factual": bool(facts), "status": "uncited", "coverage": None,
                       "missing_facts": [], "nearby_facts": [], "reason": "", "evidence": {}, "better_source": None}
    if is_meta_claim(claim.text):
        res.update(status="meta", reason="câu từ chối / hướng dẫn liên hệ, không khẳng định nội dung nên không chấm")
        return res
    if not claim.citations:
        if facts:
            in_ctx = [f.surface for f in facts if any(fact_found(f, s.keys) for s in sources)]
            res["reason"] = ("có số liệu/mã môn nhưng không ghi nguồn"
                             + (f" (có trong ngữ cảnh: {', '.join(in_ctx)})" if in_ctx else " (không có trong ngữ cảnh)"))
        return res
    if not valid:
        res.update(status="unsupported", reason="trích dẫn nguồn không tồn tại")
        return res

    words_src = set().union(*(sources[n - 1].words for n in valid))
    cov = coverage(words, words_src)
    near = [n for n in claim.block_citations if 1 <= n <= len(sources)]

    def found_in(f: Any, ns: Sequence[int]) -> bool:
        return any(fact_found(f, sources[n - 1].keys) for n in ns)

    missing = list(dict.fromkeys(f.surface for f, sc in scoped if not found_in(f, sc) and not found_in(f, near)))
    nearby = list(dict.fromkeys(f.surface for f, sc in scoped if not found_in(f, sc) and found_in(f, near)))
    res["coverage"], res["missing_facts"], res["nearby_facts"] = round(cov, 3), missing, nearby
    res["evidence"] = {str(n): _evidence(words, sources[n - 1]) for n in valid}

    if len(words) < MIN_KEYWORDS and not facts:
        res.update(status="skipped", reason="mệnh đề quá ngắn để chấm")
        return res
    english = all(sources[n - 1].english for n in valid) and vietnamese_ratio(words) >= 0.2
    if english and not (facts and len(missing) == len(facts)):
        # câu tiếng Việt, nguồn tiếng Anh: độ phủ từ khoá vô nghĩa, chỉ so được số liệu -> để NLI chấm lại
        res.update(status="partial", reason="nguồn tiếng Anh: chỉ đối chiếu được số liệu"
                   + (f"; thiếu {', '.join(missing)}" if missing else ""))
        return res
    if not missing and cov >= SUPPORT_COVERAGE and nearby:
        res.update(status="supported_nearby", reason=f"phủ {cov:.0%} từ khoá; {', '.join(nearby)} có ở nguồn khác "
                                                     "được trích trong cùng đoạn")
    elif not missing and cov >= SUPPORT_COVERAGE:
        res.update(status="supported", reason=f"đủ số liệu, phủ {cov:.0%} từ khoá")
    elif cov < MIN_COVERAGE or (facts and len(missing) == len(facts)):
        why = [f"chỉ phủ {cov:.0%} từ khoá"] if cov < MIN_COVERAGE else []
        if missing:
            why.append("không thấy " + ", ".join(missing) + " trong nguồn được trích")
        res.update(status="unsupported", reason="; ".join(why))
    else:
        why = [f"phủ {cov:.0%} từ khoá"]
        if missing:
            why.append("thiếu " + ", ".join(missing))
        res.update(status="partial", reason="; ".join(why))

    if res["status"] not in ("supported", "supported_nearby"):  # nguồn khác đỡ đủ mà nguồn được trích không: trích nhầm
        for n, src in enumerate(sources, 1):
            if n in valid:
                continue
            if all(fact_found(f, src.keys) for f in facts) and coverage(words, src.words) >= SUPPORT_COVERAGE \
                    and coverage(words, src.words) > cov:
                res["better_source"] = n
                res["reason"] += f"; nguồn [{n}] mới chứa thông tin này"
                break
    return res


def check_citations(answer: str, sources: Sequence[str]) -> list[ClaimCheck]:
    """Tách câu trả lời thành mệnh đề rồi chấm từng mệnh đề.

    Args:
        answer: câu trả lời của chatbot.
        sources: văn bản từng nguồn theo thứ tự [1], [2], ... (format_point hoặc text.split_context).
    """
    idx = [SourceIndex(s) for s in sources]
    return [check_claim(c, idx) for c in split_claims(answer)]


def summarize_claims(claims: Sequence[ClaimCheck]) -> CitationSummary:
    """Đếm các chỉ số trích dẫn của một câu trả lời."""
    scored = [c for c in claims if c["citations"] and c["status"] not in ("skipped", "meta")]
    sup = sum(c["status"] == "supported" for c in scored)
    near = sum(c["status"] == "supported_nearby" for c in scored)
    return {
        "n_claims": len(claims),
        "n_cited_claims": len(scored),
        "supported": sup,
        "supported_nearby": near,
        "partial": sum(c["status"] == "partial" for c in scored),
        "unsupported_claims": sum(c["status"] == "unsupported" for c in scored),
        "citation_precision": round((sup + near) / len(scored), 3) if scored else None,
        "uncited_factual_claims": sum(c["status"] == "uncited" and c["factual"] for c in claims),
        "wrong_source": sum(c["better_source"] is not None for c in scored),
        "meta_claims": sum(c["status"] == "meta" for c in claims),
    }


NLI_PROMPT = """Đoạn NGUỒN dưới đây có xác nhận MỆNH ĐỀ không? Chỉ trả lời một từ: CÓ, MỘT_PHẦN hoặc KHÔNG.

NGUỒN:
{source}

MỆNH ĐỀ: {claim}"""


async def nli_recheck(llm: Any, claims: list[ClaimCheck], sources: Sequence[str], *, max_chars: int = 3000) -> int:
    """Nhờ LLM (Ollama) chấm lại các mệnh đề partial: CÓ -> supported, KHÔNG -> unsupported, còn lại giữ nguyên.

    Sửa trực tiếp các phần tử của claims; trả về số mệnh đề đã đổi trạng thái. Lỗi gọi LLM thì bỏ qua mệnh đề đó.
    """
    changed = 0
    for c in claims:
        if c["status"] != "partial":
            continue
        src = "\n\n".join(sources[n - 1][:max_chars] for n in c["citations"] if 1 <= n <= len(sources))
        try:
            out = await llm.ainvoke([("human", NLI_PROMPT.format(source=src, claim=c["text"]))])
        except Exception as e:  # LLM lỗi một câu không làm hỏng cả lượt chấm
            logger.warning("NLI lỗi: %s", e)
            continue
        verdict = re.sub(r"<think>.*?</think>", "", str(out.content), flags=re.S).strip().upper()
        if verdict.startswith("CÓ"):
            c["status"], c["reason"] = "supported", c["reason"] + "; LLM xác nhận"
            changed += 1
        elif verdict.startswith("KHÔNG"):
            c["status"], c["reason"] = "unsupported", c["reason"] + "; LLM bác bỏ"
            changed += 1
    return changed
