"""Khâu Generation của RAG: từ câu hỏi + các chunk tìm được -> câu trả lời stream từng token.

Vị trí trong luồng (api/main.py, eval/run_answers.py):
  condense (viết lại câu hỏi nối tiếp) -> search_query -> [tìm kiếm, nhóm 3/5] -> select_points
  -> build_messages -> stream.
Dùng với bất kỳ chat model nào của LangChain (có .astream và .ainvoke), ví dụ ChatOllama
từ agent.models.load_llm_model; test dùng LLM giả có cùng hai phương thức này.
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from .prompts import (
    CONDENSE_PROMPT, GENERAL_CHAT_PROMPT, INTENT_KEYWORDS, INTENT_RULES,
    NO_CONTEXT_ANSWER, REMEMBER_PROMPT, SYSTEM_PROMPT,
)
from .types import Point

logger = logging.getLogger(__name__)

Message = tuple[str, str]  # ("system" | "human" | "ai", nội dung)


def normalize_query(text: str) -> str:
    text = " ".join(unicodedata.normalize("NFC", text).split())
    text = re.sub(r"\bHK\s*(\d+|[IVX]+)\b", r"học kỳ \1", text, flags=re.I)
    return re.sub(r"\bKHDL\b", "Khoa học dữ liệu", text, flags=re.I)


_ANCHORS = re.compile(
    r"\b(?:học k[ỳì] (?:\d+|[IVX]+)|K\d+|DH\d+|\d+(?:[.,]\d+)?|IELTS|TOEIC|ITviec|TopDev|WEF|O\*NET|"
    r"Data (?:Analyst|Engineer|Scientist)|Business Analyst|ML Engineer)\b", re.I
)
_ROMAN_SEMESTERS = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix")


def valid_rewrite(question: str, candidate: str, history: Sequence[Message]) -> bool:
    """Đối chiếu các chi tiết nhận diện được với câu hỏi và lịch sử."""
    def anchors(text: str) -> set[str]:
        kept = set()
        for value in _ANCHORS.findall(normalize_query(text).casefold()):
            if value.startswith(("học kỳ ", "học kì ")):
                semester = value.split()[-1]
                if semester in _ROMAN_SEMESTERS:
                    semester = str(_ROMAN_SEMESTERS.index(semester) + 1)
                value = f"học kỳ {semester}"
            kept.add(value.replace(",", "."))
        return kept

    proposed = anchors(candidate)
    required = anchors(question)
    known = required.copy()
    for role, content in history:
        if role == "ai":
            content = re.sub(r"\[\d{1,2}\]", "", content)
        known.update(anchors(content))
    return bool(candidate.strip()) and len(candidate) <= 400 and required <= proposed <= known


def detect_intent(question: str) -> str:
    """Ưu tiên cụm xác định chủ đề, rồi đếm từ khóa; mặc định là 'general'.

    Dùng từ khoá thay vì hỏi LLM để không tốn thêm một lượt gọi model (mỗi lượt ~3-10 s trên máy 4 GB VRAM).
    Hoà điểm thì lấy loại khai báo trước trong INTENT_KEYWORDS.

    Returns:
        Một khoá của INTENT_RULES: course_plan, career, graduation, market hoặc general.
    """
    q = normalize_query(question).casefold()
    if re.search(r"\b(?:itviec|topdev|wef|future of jobs|khảo sát lương|lương trung vị|"
                 r"nhu cầu nhân lực|cơ hội việc làm toàn cầu)\b", q):
        return "market"
    if re.search(r"\b(?:học phí|học bổng|xét tuyển|tuyển sinh|điểm trung bình|điểm tổng kết|"
                 r"lịch thi|thi học kỳ|mở cổng đăng ký|thời hạn đăng ký|cổng thông tin)\b", q):
        return "general"
    if re.search(r"\b(?:học trước|học ở học kỳ|môn tự chọn|môn bắt buộc|môn tiên quyết|"
                 r"học(?: [^?.,;]{1,60})? trước khi (?:được )?học)\b", q):
        return "course_plan"
    if re.search(r"\b(?:tốt nghiệp|chuẩn đầu ra|thực tập bắt buộc|bắt buộc thực tập)\b", q):
        return "graduation"
    hits = {name: sum(k in q for k in kws) for name, kws in INTENT_KEYWORDS.items()}
    best = max(hits, key=hits.get)  # type: ignore[arg-type]  # dict.get dùng làm key là hợp lệ, mypy không suy ra được overload
    return best if hits[best] else "general"


_SELF_TALK = re.compile(r"\b(?:mình|tôi|em|tớ|tui|tao)\b", re.I)  # tin nhắn có nói về bản thân thì mới trích hồ sơ


def profile_text(profile: Mapping[str, str | None] | None, goal: str | None = None) -> str:
    """Hồ sơ đã lưu thành vài dòng cho prompt; rỗng nếu chưa có gì."""
    p = profile or {}
    lines = [f"Mục tiêu nghề nghiệp: {goal}." if goal else "",
             f"Khoá (năm chương trình đào tạo): {p['cohort']}." if p.get("cohort") else "",
             f"Ghi chú về bản thân: {p['notes']}" if p.get("notes") else ""]
    return "\n".join(line for line in lines if line)


def format_point(i: int, p: Point) -> str:
    """Một tài liệu trong NGỮ CẢNH: số thứ tự, tiêu đề, mục, hiệu lực, nội dung.

    Chỉ giữ 2 cấp cuối của section_path cho gọn; ghi ngày ban hành / hiệu lực để LLM
    không lấy quy định đã hết hạn.

    Args:
        i: số thứ tự bắt đầu từ 1, chính là số LLM dùng để trích dẫn [i].
        p: chunk đã chọn.
    """
    head = f"[{i}] {p.get('title', '')}"
    section = p.get("section_path") or []
    if section:
        head += " — " + " › ".join(section[-2:])
    meta = []
    if p.get("published_date"):
        meta.append(f"ban hành {str(p['published_date'])[:10]}")
    if p.get("valid_until"):
        meta.append(f"hiệu lực đến {str(p['valid_until'])[:10]}")
    if meta:
        head += f" ({', '.join(meta)})"
    return f"{head}\n{p.get('page_content', '').strip()}"


def extract_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Tách các số trích dẫn [n] trong câu trả lời.

    Returns:
        (các số hợp lệ 1..n_sources, các số trỏ tới nguồn không tồn tại), mỗi danh sách đã sắp xếp, không trùng.
    """
    nums = sorted({int(m) for m in re.findall(r"\[(\d{1,2})\]", text)})
    return [n for n in nums if 1 <= n <= n_sources], [n for n in nums if not 1 <= n <= n_sources]


class ThinkFilter:
    """Bỏ phần <think>...</think> của model suy luận (Qwen) khỏi luồng token,
    kể cả khi thẻ bị cắt ngang giữa hai token.

    Cách dùng: gọi feed() cho từng token, cuối luồng gọi flush() để lấy phần còn giữ lại.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf, self.inside = "", False

    def feed(self, text: str) -> str:
        """Nhận một token, trả về phần chắc chắn nằm ngoài thẻ think (có thể rỗng)."""
        self.buf += text
        out = []
        while True:
            tag = self.CLOSE if self.inside else self.OPEN
            i = self.buf.find(tag)
            if i >= 0:
                if not self.inside:
                    out.append(self.buf[:i])
                self.buf, self.inside = self.buf[i + len(tag):], not self.inside
                continue
            # giữ lại đuôi có thể là phần đầu của thẻ
            keep = next((k for k in range(len(tag) - 1, 0, -1) if self.buf.endswith(tag[:k])), 0)
            if not self.inside:
                out.append(self.buf[: len(self.buf) - keep])
            self.buf = self.buf[len(self.buf) - keep:]
            return "".join(out)

    def flush(self) -> str:
        """Trả phần đuôi còn giữ lại khi hết luồng (bỏ đi nếu đang ở trong thẻ think chưa đóng)."""
        rest, self.buf = ("" if self.inside else self.buf), ""
        return rest


class Generator:
    """Gom các bước của khâu Generation quanh một chat model.

    Args:
        llm: chat model của LangChain (hoặc đồ giả) có ainvoke(messages) và astream(messages).
            Để Any vì LangChain không có kiểu chung gọn cho cả ChatOllama lẫn đồ giả trong test.
        max_context_chars: ngân sách ký tự của NGỮ CẢNH. Với 12.000 ký tự, prompt dài nhất của bộ eval
            khoảng 3.800 token, vừa NUM_CTX=8192 của api/main.py và còn chỗ cho câu trả lời.
        max_history_messages: số tin nhắn lịch sử gần nhất đưa vào prompt.
        max_history_chars: giới hạn ký tự lịch sử để giữ ngân sách context cho câu hỏi, tài liệu và câu trả lời.
    """

    def __init__(
        self,
        llm: Any,
        *,
        max_context_chars: int = 12_000,
        max_history_messages: int = 20,
        max_history_chars: int = 6_000,
    ) -> None:
        self.llm = llm
        self.max_context_chars = max_context_chars
        self.max_history_messages = max_history_messages
        self.max_history_chars = max_history_chars

    def recent_history(self, history: Sequence[Message]) -> list[Message]:
        """Keep a bounded window of recent messages and cap its total character size."""
        if self.max_history_messages <= 0 or self.max_history_chars <= 0:
            return []
        selected: list[Message] = []
        remaining = self.max_history_chars
        for role, content in reversed(history[-self.max_history_messages:]):
            if remaining <= 0:
                break
            content = content[-remaining:]
            selected.append((role, content))
            remaining -= len(content)
        selected.reverse()
        return selected

    # ---------- trước khi tìm kiếm ----------
    async def condense(self, question: str, history: Sequence[Message]) -> str:
        """Chỉ viết lại câu nối tiếp có từ chỉ trỏ/ngữ cảnh trước; câu hỏi đầy đủ dùng nguyên văn.

        LLM lỗi, trả rỗng hoặc trả quá dài (> 400 ký tự) thì dùng câu gốc để lỗi ở bước phụ
        không làm hỏng cả lượt chat.
        """
        if not history:
            return question
        lowered = question.casefold().strip()
        needs_context = bool(re.search(
            r"^(?:vậy|thế|còn)\b|\b(?:nó|cái đó|điều đó|môn đó|nghề đó|chứng chỉ đó|kỳ đó)\b",
            lowered,
        ))
        if not needs_context:
            return question
        convo = "\n".join(f"{'Sinh viên' if r == 'human' else 'Cố vấn'}: {c[:500]}"
                          for r, c in self.recent_history(history))
        try:
            res = await self.llm.ainvoke([("human", CONDENSE_PROMPT.format(history=convo, question=question))])
            text = re.sub(r"<think>.*?</think>", "", str(res.content), flags=re.S).strip().strip('"“”')
        except Exception:
            logger.exception("Condense question failed; dùng câu hỏi gốc.")
            return question
        return normalize_query(text) if valid_rewrite(question, text, self.recent_history(history)) else question

    async def standalone_query(self, question: str, proposed: str, history: Sequence[Message]) -> str:
        """Dùng query của tool nếu bảo toàn chi tiết, viết lại dự phòng khi cần."""
        question, proposed = normalize_query(question), normalize_query(proposed)
        if not valid_rewrite(question, proposed, self.recent_history(history)):
            proposed = await self.condense(question, history)
        # Lịch đăng ký, thi và học phí thường được hỏi nối tiếp cho cùng một kỳ.
        if re.match(r"^(vậy|thế|còn)\b", question, re.I) and re.search(
            r"học phí|lịch thi|đăng ký học phần", question, re.I
        ) and not re.search(r"\bhọc k[ỳì]\b|\b(?:19|20)\d{2}\b", question, re.I):
            previous = next((normalize_query(v) for role, v in reversed(history) if role == "human"), "")
            terms = re.findall(r"\bhọc k[ỳì]\s+(?:\d+|[IVX]+)\b", previous, re.I)
            if len(terms) == 1 and not re.search(r"\bhọc k[ỳì]\b", proposed, re.I):
                proposed = f"{proposed.rstrip('? ')} ({terms[0]})?"
        return proposed

    @staticmethod
    def search_query(question: str, goal: str | None, *, topic: str | None = None) -> str:
        """Thêm mục tiêu nghề nghiệp vào câu tìm kiếm khi câu hỏi liên quan tới nghề/môn học
        mà chưa nhắc tới mục tiêu. Câu hỏi chung (quy chế, học phí...) giữ nguyên, vì thêm tên nghề
        vào đó chỉ kéo về tài liệu nghề nghiệp không liên quan."""
        if goal and (topic or detect_intent(question)) in {"career", "course_plan"} and goal.lower() not in question.lower():
            return f"{question} ({goal})"
        return question

    # ---------- dựng prompt ----------
    def select_points(self, points: Sequence[Point]) -> list[Point]:
        """Bỏ chunk trùng nội dung, cắt cho vừa ngân sách ký tự của ngữ cảnh.

        Giữ thứ tự tìm kiếm (chunk tốt nhất trước). Chunk cuối bị cắt bớt kèm " …" nếu vượt ngân sách;
        còn dưới 300 ký tự thì dừng hẳn, vì một mẩu quá ngắn chỉ làm nhiễu.
        """
        chosen, seen, used = [], set(), 0
        for p in points:
            content = (p.get("page_content") or "").strip()
            if not content or content in seen:
                continue
            room = self.max_context_chars - used
            if room < 300:
                break
            if len(content) > room:
                p = {**p, "page_content": content[:room] + " …"}
            seen.add(content)
            chosen.append(p)
            used += len(p["page_content"])
        return chosen

    def build_messages(
        self,
        question: str,
        points: Sequence[Point],
        *,
        goal: str | None = None,
        history: Sequence[Message] = (),
        topic: str | None = None,
        profile: Mapping[str, str | None] | None = None,
    ) -> list[Message]:
        """Dựng danh sách tin nhắn gửi LLM: system (nguyên tắc chung + hướng dẫn theo loại câu hỏi),
        lịch sử gần nhất, rồi tin nhắn cuối chứa mục tiêu nghề nghiệp nếu liên quan, NGỮ CẢNH đánh số [1..n] và câu hỏi.

        Args:
            question: câu hỏi đã viết lại (sau condense).
            points: các chunk đã qua select_points; thứ tự quyết định số trích dẫn.
            goal: mục tiêu nghề nghiệp sinh viên chọn trên giao diện.
            history: lịch sử hội thoại dạng (vai, nội dung).
            profile: hồ sơ đã lưu của sinh viên (cohort, notes), nhớ giữa các cuộc trò chuyện.
        """
        intent = topic or detect_intent(question)
        system = SYSTEM_PROMPT + "\n\nHƯỚNG DẪN CHO CÂU HỎI NÀY:\n" + INTENT_RULES[intent]
        context = "\n\n".join(format_point(i, p) for i, p in enumerate(points, 1))
        facts = profile_text(profile, goal if intent in {"career", "course_plan"} else None)
        profile_block = (
            f"THÔNG TIN ƯU TIÊN DO SINH VIÊN CUNG CẤP (không phải nguồn dữ kiện):\n{facts}\n\n" if facts else ""
        )
        msgs: list[Message] = [("system", system)]
        msgs += self.recent_history(history)
        msgs.append(("human", f"{profile_block}NGỮ CẢNH:\n{context}\n\nCÂU HỎI: {question}"))
        return msgs

    # ---------- sinh câu trả lời ----------
    async def stream(
        self, messages: list[Message], n_sources: int, *, max_tokens: int | None = None
    ) -> AsyncIterator[str]:
        """Stream câu trả lời đã lọc phần suy nghĩ. Không có nguồn thì trả lời cố định, không gọi LLM.

        Trả lời cố định khi không có nguồn là để chặn LLM tự trả lời bằng kiến thức ngoài tài liệu
        (đề bài cấm bịa môn học, quy định).

        Yields:
            Từng mẩu văn bản theo thứ tự, ghép lại là câu trả lời đầy đủ.
        """
        if n_sources == 0:
            yield NO_CONTEXT_ANSWER
            return
        flt = ThinkFilter()
        model = self.llm.bind(options={"num_predict": max_tokens}) if max_tokens and hasattr(self.llm, "bind") else self.llm
        async for chunk in model.astream(messages):
            text = flt.feed(str(getattr(chunk, "content", "") or ""))
            if text:
                yield text
        tail = flt.flush()
        if tail:
            yield tail

    async def stream_general(
        self,
        question: str,
        history: Sequence[Message] = (),
        *,
        max_tokens: int | None = 512,
        profile: Mapping[str, str | None] | None = None,
        goal: str | None = None,
    ) -> AsyncIterator[str]:
        """Generate a conversational answer without document retrieval or citations."""
        facts = profile_text(profile, goal)
        system = GENERAL_CHAT_PROMPT + (f"\n\nHỒ SƠ SINH VIÊN (sinh viên tự kể ở các lần trò chuyện trước):\n{facts}" if facts else "")
        messages: list[Message] = [("system", system)]
        messages.extend(self.recent_history(history))
        messages.append(("human", question))
        model = self.llm.bind(options={"num_predict": max_tokens}) if max_tokens and hasattr(self.llm, "bind") else self.llm
        flt = ThinkFilter()
        async for chunk in model.astream(messages):
            text = flt.feed(str(getattr(chunk, "content", "") or ""))
            if text:
                yield text
        tail = flt.flush()
        if tail:
            yield tail

    async def remember(self, message: str, profile: Mapping[str, str | None]) -> dict[str, str]:
        """Trích điều sinh viên kể về bản thân trong tin nhắn thành các trường hồ sơ cần cập nhật.

        Chỉ gọi LLM khi tin nhắn có đại từ ngôi thứ nhất. LLM lỗi hoặc trả sai định dạng thì trả {} (không đổi gì).

        Returns:
            Các trường đổi giá trị trong goal, cohort ("2023" | "2026"), notes; {} nếu không có gì mới.
        """
        if not _SELF_TALK.search(message):
            return {}
        current = {k: profile.get(k) for k in ("goal", "cohort", "notes")}
        prompt = REMEMBER_PROMPT.format(profile=json.dumps(current, ensure_ascii=False), message=message[:1000])
        try:
            res = await self.llm.ainvoke([("human", prompt)])
            text = re.sub(r"<think>.*?</think>", "", str(res.content), flags=re.S)
            data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))  # type: ignore[union-attr]  # None -> AttributeError, bắt bên dưới
        except Exception:
            logger.exception("Remember profile failed; giữ nguyên hồ sơ.")
            return {}
        if not isinstance(data, dict):
            return {}
        out: dict[str, str] = {}
        goal, cohort, notes = data.get("goal"), data.get("cohort"), data.get("notes")
        if isinstance(goal, str) and 0 < len(goal.strip()) <= 64:
            out["goal"] = goal.strip()
        if str(cohort) in {"2023", "2026"}:
            out["cohort"] = str(cohort)
        if isinstance(notes, str) and notes.strip():
            out["notes"] = notes.strip()[:500]
        return {k: v for k, v in out.items() if v != current.get(k)}
