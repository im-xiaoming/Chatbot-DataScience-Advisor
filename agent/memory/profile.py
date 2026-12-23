"""Long-term memory: after a turn, the LLM pulls what the student said about themselves into their profile."""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .store import MemoryStore

logger = logging.getLogger(__name__)

Profile = Mapping[str, str | None]

_SELF_TALK = re.compile(r"\b(?:mình|tôi|em|tớ|tui|tao)\b", re.I)  # only first-person messages can update the profile

REMEMBER_PROMPT = """Bạn cập nhật HỒ SƠ lâu dài của một sinh viên ngành Khoa học Dữ liệu IUH từ tin nhắn mới nhất của họ.
HỒ SƠ HIỆN TẠI (JSON): {profile}
TIN NHẮN MỚI: {message}

Chỉ ghi những điều sinh viên KỂ VỀ BẢN THÂN và còn đúng lâu dài: tên, khoá học, học kỳ hiện tại, môn đã học xong,
mục tiêu nghề nghiệp, sở thích, điểm mạnh/yếu. Bỏ qua câu hỏi, lời chào và điều chỉ đúng trong lúc này.
Trả về ĐÚNG MỘT object JSON, không viết gì khác:
{{"goal": <nghề muốn làm, ví dụ "Data Engineer", hoặc null nếu tin nhắn không nói>,
 "cohort": <"2023" nếu khoá 2023 hoặc K19, "2026" nếu khoá 2026 hoặc K22, null nếu tin nhắn không nói>,
 "notes": <toàn bộ ghi chú sau khi gộp ghi chú cũ với điều mới (giữ điều cũ, sửa điều đã thay đổi), tối đa 400 ký tự;
           null nếu không có gì mới>}}"""


async def extract_updates(llm: Any, message: str, profile: Profile) -> dict[str, str]:
    """Profile fields the message changes: goal, cohort ("2023" | "2026"), notes. {} if nothing new.

    One LLM call, only for first-person messages. A failed call or malformed reply changes nothing.
    """
    if not _SELF_TALK.search(message):
        return {}
    current = {k: profile.get(k) for k in ("goal", "cohort", "notes")}
    prompt = REMEMBER_PROMPT.format(profile=json.dumps(current, ensure_ascii=False), message=message[:1000])
    try:
        res = await llm.ainvoke([("human", prompt)])
        text = re.sub(r"<think>.*?</think>", "", str(res.content), flags=re.S)
        data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))  # type: ignore[union-attr]  # None -> AttributeError, caught below
    except Exception:
        logger.exception("Remember profile failed; profile unchanged.")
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


async def remember(store: MemoryStore | None, llm: Any, user_id: int | None, question: str,
                   profile: Profile | None) -> None:
    """Save what the student said about themselves; logged-out students have no profile."""
    if store is None or user_id is None or profile is None:
        return
    updates = await extract_updates(llm, question, profile)
    if updates:
        store.update_profile(user_id, **updates)
