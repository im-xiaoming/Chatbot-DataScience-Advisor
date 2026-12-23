"""Where memory is kept: conversations, messages and profiles tables (SQLAlchemy).

Postgres in production (DATABASE_URL); a file path or ":memory:" means SQLite (tests, quick demos).
api/auth.py adds the users table to the same Base and extends MemoryStore, so everything lives in one
database and user_id below is users.id. Every read/write of a conversation is filtered by user_id,
so one student cannot see another's conversations. Tables are created on start (create_all).
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    JSON, CheckConstraint, Float, ForeignKey, Index, Integer, String, Text, create_engine, delete, event, inspect,
    select, text, update,
)
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from rag.generation.generator import Message

if TYPE_CHECKING:
    from api.types import Conversation, MessageMeta, StoredMessage

PROFILE_FIELDS = ("goal", "cohort", "notes")

Profile = dict[str, str | None]


class Base(DeclarativeBase):
    """Tables of the app database (memory here, users in api/auth.py)."""


class ConversationRow(Base):
    __tablename__ = "conversations"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(Text)
    goal: Mapped[str | None] = mapped_column(Text)
    tokens: Mapped[int] = mapped_column(Integer, default=0, server_default="0")  # LLM tokens used so far
    created_at: Mapped[float] = mapped_column(Float)
    updated_at: Mapped[float] = mapped_column(Float)


Index("ix_conv_user", ConversationRow.user_id, ConversationRow.updated_at.desc())


class MessageRow(Base):
    __tablename__ = "messages"
    __table_args__ = (CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),)
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict[str, Any] | None] = mapped_column(JSON)  # sources, timing, error... of an answer
    created_at: Mapped[float] = mapped_column(Float)


Index("ix_msg_conv", MessageRow.conversation_id, MessageRow.id)


class ProfileRow(Base):
    __tablename__ = "profiles"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    goal: Mapped[str | None] = mapped_column(Text)
    cohort: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[float] = mapped_column(Float)


def database_url(raw: str) -> URL:
    """SQLAlchemy URL from DATABASE_URL, a SQLite file path, or ":memory:"."""
    if raw == ":memory:":
        return make_url("sqlite://")
    if "://" not in raw:
        Path(raw).parent.mkdir(parents=True, exist_ok=True)
        return make_url(f"sqlite:///{raw}")
    url = make_url(raw)
    if url.drivername == "postgresql+asyncpg":  # the store is sync; the async URL of .env is reused with psycopg
        url = url.set(drivername="postgresql+psycopg")
    return url


class MemoryStore:
    """Reads and writes conversations, messages and profiles.

    Args:
        url: DATABASE_URL (Postgres), a SQLite file path, or ":memory:" (tests).
    """

    def __init__(self, url: str) -> None:
        db = database_url(url)
        if db.get_backend_name() == "sqlite":
            # one shared connection for ":memory:" (each new one would be a different empty database)
            kw: dict[str, Any] = ({"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
                                  if db.database in (None, "", ":memory:") else {})
            self.engine = create_engine(db, **kw)
            # SQLite enforces foreign keys (and ON DELETE CASCADE) only when asked, per connection
            event.listen(self.engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys = ON"))
        else:
            self.engine = create_engine(db, pool_pre_ping=True)
        self.session = sessionmaker(self.engine, expire_on_commit=False)
        Base.metadata.create_all(self.engine)
        # shortcut: create_all never adds columns, so add the one new column by hand; move to alembic if more come
        if "tokens" not in {c["name"] for c in inspect(self.engine).get_columns("conversations")}:
            with self.engine.begin() as conn:
                conn.execute(text("ALTER TABLE conversations ADD COLUMN tokens INTEGER NOT NULL DEFAULT 0"))

    # -- long-term: profile shared by all of a student's conversations
    def get_profile(self, uid: int) -> Profile:
        """goal, cohort, notes of uid; all None if nothing is saved yet."""
        with self.session() as s:
            row = s.get(ProfileRow, uid)
        return {k: getattr(row, k) for k in PROFILE_FIELDS} if row else dict.fromkeys(PROFILE_FIELDS)

    def update_profile(self, uid: int, **fields: str | None) -> Profile:
        """Overwrite the given fields (empty string = clear), keep the others."""
        profile = {**self.get_profile(uid), **{k: (v or None) for k, v in fields.items() if k in PROFILE_FIELDS}}
        with self.session.begin() as s:
            s.merge(ProfileRow(user_id=uid, updated_at=time.time(), **profile))
        return profile

    # -- short-term: conversations and their messages
    def create_conversation(self, uid: int, title: str, goal: str | None) -> Conversation:
        """New conversation titled by the first question (whitespace collapsed, at most 80 characters)."""
        now = time.time()
        title = re.sub(r"\s+", " ", title).strip()[:80] or "Cuộc trò chuyện"
        with self.session.begin() as s:
            row = ConversationRow(user_id=uid, title=title, goal=goal, created_at=now, updated_at=now)
            s.add(row)
            s.flush()
            return {"id": row.id, "title": title, "goal": goal, "tokens": 0, "updated_at": now}

    def get_conversation(self, uid: int, cid: int) -> Conversation | None:
        """Conversation cid if it belongs to uid, else None."""
        with self.session() as s:
            row = s.scalar(select(ConversationRow).where(ConversationRow.id == cid, ConversationRow.user_id == uid))
        return _conversation(row) if row else None

    def list_conversations(self, uid: int, limit: int = 50) -> list[Conversation]:
        """uid's conversations, most recently updated first."""
        with self.session() as s:
            rows = s.scalars(select(ConversationRow).where(ConversationRow.user_id == uid)
                             .order_by(ConversationRow.updated_at.desc()).limit(limit))
            return [_conversation(r) for r in rows]

    def add_tokens(self, cid: int, n: int) -> int:
        """Add n to the conversation's token total; returns the new total."""
        with self.session.begin() as s:
            s.execute(update(ConversationRow).where(ConversationRow.id == cid)
                      .values(tokens=ConversationRow.tokens + n))
            return s.scalar(select(ConversationRow.tokens).where(ConversationRow.id == cid)) or 0

    def delete_conversation(self, uid: int, cid: int) -> bool:
        """Delete a conversation (messages go with it via ON DELETE CASCADE); False if missing or not uid's."""
        with self.session.begin() as s:
            res = s.execute(delete(ConversationRow).where(ConversationRow.id == cid, ConversationRow.user_id == uid))
            return bool(res.rowcount)  # type: ignore[attr-defined]  # DML results have rowcount

    def add_message(self, cid: int, role: str, content: str, meta: MessageMeta | None = None) -> int:
        """Save a message and move its conversation to the top of the list.

        Args:
            cid: conversation id (the caller has checked ownership).
            role: "user" | "assistant".
            content: text; a stopped answer keeps what was streamed.
            meta: data about the answer (sources, timing, error...).

        Returns:
            The message id.
        """
        now = time.time()
        with self.session.begin() as s:
            row = MessageRow(conversation_id=cid, role=role, content=content, meta=dict(meta) if meta else None,
                             created_at=now)
            s.add(row)
            s.execute(update(ConversationRow).where(ConversationRow.id == cid).values(updated_at=now))
            s.flush()
            return row.id

    def messages(self, cid: int) -> list[StoredMessage]:
        """All messages of the conversation in order, with meta's keys spread out."""
        with self.session() as s:
            rows = s.scalars(select(MessageRow).where(MessageRow.conversation_id == cid).order_by(MessageRow.id))
            # meta is the MessageMeta add_message wrote
            return [{"id": r.id, "role": r.role, "content": r.content, "created_at": r.created_at,
                     **(r.meta or {})} for r in rows]  # type: ignore[typeddict-item]

    def history(self, cid: int, max_turns: int = 10) -> list[Message]:
        """(human|ai, text) pairs for the prompt; failed or empty answers are left out."""
        msgs = [m for m in self.messages(cid) if m["content"] and not m.get("error")]
        return [("human" if m["role"] == "user" else "ai", m["content"]) for m in msgs[-max_turns:]]


def _conversation(row: ConversationRow) -> Conversation:
    return {"id": row.id, "title": row.title, "goal": row.goal, "tokens": row.tokens or 0,
            "updated_at": row.updated_at}
