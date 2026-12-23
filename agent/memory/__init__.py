"""What the advisor remembers about a student. Used by api/main.py for both the agent and the direct chat path.

    store.py         SQLAlchemy tables in Postgres: conversations, messages, profiles (MemoryStore)
    conversation.py  short-term: this conversation's messages (or the browser's copy when logged out)
    profile.py       long-term: profile (goal, cohort, notes) kept across conversations, updated by the LLM

A turn is  start_turn -> (answer streamed) -> remember -> save_answer.

Elsewhere, on purpose:
    users and logins            api/auth.py Store (extends MemoryStore, same database)
    paused clarifying questions the agent's checkpointer (agent/agent.py)
    putting memory into prompts rag/generation/generator.py profile_text, Generator.recent_history
"""
from .conversation import Turn, save_answer, start_turn
from .profile import extract_updates, remember
from .store import MemoryStore

__all__ = ["MemoryStore", "Turn", "extract_updates", "remember", "save_answer", "start_turn"]
