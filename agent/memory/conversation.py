"""Short-term memory: load the conversation before the answer, save the question and answer."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rag.generation.generator import Message

if TYPE_CHECKING:
    from .store import MemoryStore
    from api.types import Conversation, MessageMeta

Profile = dict[str, str | None]


@dataclass
class Turn:
    conversation: Conversation | None  # None when logged out
    history: list[Message]             # before this question
    profile: Profile | None            # None when logged out
    goal: str | None                   # the UI's goal, else the saved one


def start_turn(store: MemoryStore | None, user_id: int | None, conversation_id: int | None, question: str,
               goal: str | None, sent: Iterable[tuple[str, str]]) -> Turn:
    """Load history and profile, then save the question (creating the conversation if needed).

    Raises:
        LookupError: conversation_id is missing or belongs to someone else.
    """
    # without a saved conversation, use the (role, content) turns the browser sent
    browser = [("human" if role == "user" else "ai", content) for role, content in sent]
    if store is None or user_id is None:
        return Turn(None, browser, None, goal)
    conv = None
    if conversation_id:
        conv = store.get_conversation(user_id, conversation_id)
        if not conv:
            raise LookupError(conversation_id)
    history = store.history(conv["id"]) if conv else browser
    profile = store.get_profile(user_id)
    if goal and goal != profile["goal"]:  # a goal picked in the UI is saved
        profile = store.update_profile(user_id, goal=goal)
    goal = goal or profile["goal"]
    conv = conv or store.create_conversation(user_id, question, goal)
    store.add_message(conv["id"], "user", question)
    return Turn(conv, history, profile, goal)


def save_answer(store: MemoryStore | None, turn: Turn, answer: str, meta: MessageMeta) -> None:
    """Save the answer, also when the student stopped it (marked stopped) or it failed."""
    if store is None or turn.conversation is None:
        return
    if "timing" not in meta and "error" not in meta:
        meta["stopped"] = True
    store.add_message(turn.conversation["id"], "assistant", answer, meta)
