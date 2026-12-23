"""Admin pages at /admin (sqladmin): browse, edit and delete users, conversations, messages and profiles.

Log in with a normal app account; only usernames listed in ADMIN_USERS (comma-separated, case-insensitive)
get in. If ADMIN_USERS is unset, nobody does.
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from sqladmin import Admin, ModelView
from sqladmin.authentication import AuthenticationBackend
from starlette.requests import Request

from agent.memory.store import ConversationRow, MessageRow, ProfileRow
from api.auth import UserRow, get_store


def admin_names() -> set[str]:
    return {n.strip().lower() for n in os.getenv("ADMIN_USERS", "").split(",") if n.strip()}


class AdminAuth(AuthenticationBackend):
    async def login(self, request: Request) -> bool:
        form = await request.form()
        username, password = str(form.get("username", "")), str(form.get("password", ""))
        user = get_store().check_login(username, password)
        if user is None or user["username"].lower() not in admin_names():
            return False
        request.session["admin"] = user["username"]
        return True

    async def logout(self, request: Request) -> bool:
        request.session.clear()
        return True

    async def authenticate(self, request: Request) -> bool:
        # Re-check the list so removing a name from ADMIN_USERS revokes open sessions.
        return str(request.session.get("admin", "")).lower() in admin_names()


class UserAdmin(ModelView, model=UserRow):
    name, name_plural, icon = "User", "Users", "fa-solid fa-user"
    column_list = [UserRow.id, UserRow.username, UserRow.display_name, UserRow.created_at]
    column_searchable_list = [UserRow.username, UserRow.display_name]
    form_excluded_columns = [UserRow.password_hash]
    column_details_exclude_list = [UserRow.password_hash]
    can_create = False  # passwords must be hashed: users sign up through the app


class ConversationAdmin(ModelView, model=ConversationRow):
    name, name_plural, icon = "Conversation", "Conversations", "fa-solid fa-comments"
    column_list = [ConversationRow.id, ConversationRow.user_id, ConversationRow.title,
                   ConversationRow.goal, ConversationRow.tokens, ConversationRow.updated_at]
    column_searchable_list = [ConversationRow.title]
    column_default_sort = (ConversationRow.updated_at, True)
    can_create = False


class MessageAdmin(ModelView, model=MessageRow):
    name, name_plural, icon = "Message", "Messages", "fa-solid fa-message"
    column_list = [MessageRow.id, MessageRow.conversation_id, MessageRow.role, MessageRow.content,
                   MessageRow.created_at]
    column_searchable_list = [MessageRow.content]
    column_default_sort = (MessageRow.id, True)
    can_create = False


class ProfileAdmin(ModelView, model=ProfileRow):
    name, name_plural, icon = "Profile", "Profiles", "fa-solid fa-id-card"
    column_list = [ProfileRow.user_id, ProfileRow.goal, ProfileRow.cohort, ProfileRow.notes]


def setup_admin(app: FastAPI) -> None:
    """Mount /admin on the app; call before the static frontend is mounted at "/"."""
    store = get_store()
    admin = Admin(app, session_maker=store.session, title="Data Science Advisor Admin",
                  authentication_backend=AdminAuth(secret_key=store.secret().hex()))
    for view in (UserAdmin, ConversationAdmin, MessageAdmin, ProfileAdmin):
        admin.add_view(view)
