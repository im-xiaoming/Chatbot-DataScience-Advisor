"""Answer verification by the LLM: one call per answer judges every cited sentence against its sources."""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any

from rag.generation.generator import extract_citations, format_point
from rag.generation.types import Point

from .types import CitationSummary, ClaimCheck, VerificationReport

logger = logging.getLogger(__name__)

STATUSES = ("supported", "partial", "unsupported", "meta")  # LLM verdicts; "uncited" is set in code
EVIDENCE_CHARS = 240
# Ollama structured output: the JSON always parses and status is always one of STATUSES
SCHEMA = {"type": "object", "required": ["claims"], "properties": {"claims": {"type": "array", "items": {
    "type": "object", "required": ["id", "status", "wrong", "reason", "evidence"],
    "properties": {"id": {"type": "integer"}, "status": {"enum": list(STATUSES)},
                   "wrong": {"type": "array", "items": {"type": "string"}},
                   "reason": {"type": "string"}, "evidence": {"type": "string"}}}}}}

VERIFY_PROMPT = """Bạn kiểm chứng từng câu của một chatbot, chỉ dựa trên các NGUỒN đánh số [n] bên dưới.

Với mỗi câu trong CÁC CÂU, so với nguồn mà câu đó ghi [n] và trả về:
- "id": số thứ tự của câu
- "status": một trong
    "supported"   nguồn [n] của câu nói đúng toàn bộ nội dung (diễn đạt khác vẫn được)
    "partial"     nguồn nói đúng một phần, phần còn lại nguồn không nhắc tới
    "unsupported" nguồn không nói điều này, hoặc nói khác (sai số, sai ngày, sai tên)
    "meta"        câu chỉ từ chối, chào hỏi hoặc khuyên liên hệ, không khẳng định điều gì
- "wrong": các con số, ngày, mã môn, tên riêng chép nguyên văn từ câu mà nguồn không có hoặc ghi khác; [] nếu không có
- "reason": một câu ngắn tiếng Việt nêu lý do; "" nếu supported
- "evidence": một câu chép nguyên văn từ nguồn làm căn cứ; "" nếu không có

Không dùng hiểu biết riêng: điều gì nguồn không viết ra thì không được tính là có.

NGUỒN:
{sources}

CÁC CÂU:
{claims}"""

_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=\S)")
_ONLY_CITES = re.compile(r"^(?:\s*\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\]\s*)+[.,;:]?$")


def split_sentences(answer: str) -> list[str]:
    """Sentences of the answer; a table row or bullet is one sentence, headings and table headers are skipped."""
    lines = answer.splitlines()
    out: list[str] = []
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#") or re.fullmatch(r"[-*_=]{3,}", s) or _TABLE_SEP.match(s):
            continue
        if s.startswith("|"):
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if not _TABLE_SEP.match(nxt):  # skip the header row
                out.append(" | ".join(c.strip() for c in s.strip("|").split("|") if c.strip()))
            continue
        for p in _SENT_SPLIT.split(re.sub(r"^(?:[-*+•>]|\d+[.)])\s+", "", s)):
            if _ONLY_CITES.match(p) and out:  # "... đăng ký. [1][2]": the [n] belong to the sentence before
                out[-1] += " " + p
            else:
                out.append(p)
    return out


def split_context(context: str) -> list[str]:
    """Split a format_point context (or the whole LLM prompt) into source texts; item i is source [i+1].

    Blocks start with "[n] " after a blank line and n must count up from 1, so a "[2]" inside a chunk is safe.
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


def parse_verdicts(text: str) -> dict[int, dict[str, Any]]:
    """id -> verdict from the LLM reply; raises ValueError if it holds no JSON object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object")
    items = json.loads(m.group(0)).get("claims")
    if not isinstance(items, list):
        raise ValueError("no claims list")
    return {it["id"]: it for it in items
            if isinstance(it, dict) and isinstance(it.get("id"), int) and it.get("status") in STATUSES}


def _claim(text: str, cited: list[int], verdict: dict[str, Any] | None, sources: Sequence[str]) -> ClaimCheck:
    if verdict is None:  # no [n], or the LLM skipped the sentence
        return {"text": text, "citations": cited, "status": "uncited" if not cited else "partial",
                "reason": "" if not cited else "LLM không chấm câu này", "evidence": {}, "wrong": []}
    wrong, quote = verdict.get("wrong"), str(verdict.get("evidence") or "").strip()
    return {
        "text": text, "citations": cited, "status": verdict["status"], "reason": str(verdict.get("reason") or ""),
        # only quotes really found in a cited source
        "evidence": {str(n): quote[:EVIDENCE_CHARS] for n in cited if quote and quote in sources[n - 1]},
        # only strings really in the sentence, so the UI can highlight them
        "wrong": [w for w in wrong if isinstance(w, str) and w.strip() and w in text] if isinstance(wrong, list) else [],
    }


def summarize_claims(claims: Sequence[ClaimCheck]) -> CitationSummary:
    cited = [c for c in claims if c["citations"] and c["status"] != "meta"]
    sup = sum(c["status"] == "supported" for c in cited)
    return {
        "n_claims": len(claims),
        "n_cited_claims": len(cited),
        "supported": sup,
        "partial": sum(c["status"] == "partial" for c in cited),
        "unsupported_claims": sum(c["status"] == "unsupported" for c in cited),
        "citation_precision": round(sup / len(cited), 3) if cited else None,
        "uncited_claims": sum(c["status"] == "uncited" for c in claims),
        "meta_claims": sum(c["status"] == "meta" for c in claims),
    }


async def verify_answer(llm: Any, answer: str, points: Sequence[Point | str]) -> VerificationReport | None:
    """Ask the LLM to judge each cited sentence of answer; points are the context chunks in [1..n] order, or their texts.

    Only cited sentences and cited sources are sent; with nothing cited there is no LLM call.
    Returns None if the LLM fails or returns bad JSON.
    """
    texts = [p if isinstance(p, str) else format_point(i, p) for i, p in enumerate(points, 1)]
    sents = [(s, extract_citations(s, len(texts))[0]) for s in split_sentences(answer)]
    asked = [k for k, (_, cited) in enumerate(sents) if cited]
    verdicts: dict[int, dict[str, Any]] = {}
    if asked:
        used = sorted({n for k in asked for n in sents[k][1]})
        prompt = VERIFY_PROMPT.format(sources="\n\n".join(texts[n - 1] for n in used),
                                      claims="\n".join(f"{i}. {sents[k][0]}" for i, k in enumerate(asked, 1)))
        model = llm.bind(format=SCHEMA) if hasattr(llm, "bind") else llm
        try:
            out = await model.ainvoke([("human", prompt)])
            verdicts = {asked[i - 1]: v for i, v in parse_verdicts(str(out.content)).items() if 1 <= i <= len(asked)}
        except Exception:
            logger.exception("LLM verification failed; skipping.")
            return None
    claims = [_claim(s, cited, verdicts.get(k), texts) for k, (s, cited) in enumerate(sents)]
    summary = summarize_claims(claims)
    return {"checker": "llm", "claims": claims, "citations": summary,
            "ok": not summary["unsupported_claims"] and not any(c["wrong"] for c in claims)}
