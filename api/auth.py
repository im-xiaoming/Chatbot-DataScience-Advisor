"""Đăng ký / đăng nhập và lưu lịch sử trò chuyện theo từng người dùng.

Mật khẩu và token chỉ dùng thư viện chuẩn của Python:
  - Mật khẩu băm bằng scrypt (hashlib), mỗi người một salt ngẫu nhiên; không lưu mật khẩu gốc.
  - Token đăng nhập là JWT HS256 tự ký bằng hmac (hạn mặc định 7 ngày), gửi qua header
    "Authorization: Bearer <token>".
  - Dữ liệu ở Postgres (DATABASE_URL), bảng khai báo bằng SQLAlchemy và tự tạo khi khởi động.

Biến môi trường:
  DATABASE_URL=postgresql+asyncpg://...  nơi lưu người dùng và hội thoại (dùng lại URL trong .env, đổi sang psycopg)
  APP_DB=...                 ghi đè DATABASE_URL; đường dẫn file hoặc ":memory:" = SQLite (test, demo nhanh)
  AUTH_SECRET=...            khoá ký token; bỏ trống thì tự sinh một lần và lưu trong bảng meta
  AUTH_REQUIRED=1            0 = cho phép chat không cần đăng nhập (dùng khi chạy eval, demo nhanh)
  TOKEN_DAYS=7

Endpoint: POST /auth/register · POST /auth/login · GET /auth/me
          GET /conversations · GET /conversations/{id} · DELETE /conversations/{id}
          GET /profile (mục tiêu, khoá, ghi chú bot đã nhớ giữa các cuộc trò chuyện)
api/main.py dùng chat_user (bảo vệ /chat) và Store; bảng hội thoại, tin nhắn, hồ sơ ở agent/memory/store.py.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import Float, Index, String, Text, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from agent.memory.store import Base, MemoryStore
from config import AppDatabaseConfig

if TYPE_CHECKING:
    from api.types import Claims, User

router = APIRouter()

class UserRow(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(32))
    display_name: Mapped[str] = mapped_column(String(60))
    password_hash: Mapped[str] = mapped_column(Text)
    created_at: Mapped[float] = mapped_column(Float)


Index("ux_users_username", func.lower(UserRow.username), unique=True)  # tên đăng nhập không phân biệt hoa thường


class MetaRow(Base):
    """Cặp khoá/giá trị của ứng dụng (hiện chỉ có auth_secret)."""
    __tablename__ = "meta"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)


def auth_required() -> bool:
    """/chat có bắt đăng nhập không (đọc AUTH_REQUIRED mỗi lần gọi để test đổi được bằng monkeypatch)."""
    return os.getenv("AUTH_REQUIRED", "1") != "0"


# ---------------------------------------------------------------- lưu trữ
class Store(MemoryStore):
    """Người dùng và khoá ký token, cộng với bộ nhớ trò chuyện của MemoryStore (cùng một CSDL).

    Args:
        url: DATABASE_URL (Postgres), đường dẫn file SQLite hoặc ":memory:" (test).
    """

    # -- khoá ký token
    def secret(self) -> bytes:
        """Khoá ký token: AUTH_SECRET nếu có, không thì sinh một lần và lưu trong bảng meta.

        Lưu trong CSDL để khởi động lại server không làm mất hiệu lực token đang dùng.
        """
        if os.getenv("AUTH_SECRET"):
            return os.environ["AUTH_SECRET"].encode()
        if not getattr(self, "_secret", None):
            with self.session.begin() as s:
                row = s.get(MetaRow, "auth_secret")
                if not row:
                    row = MetaRow(key="auth_secret", value=secrets.token_hex(32))
                    s.add(row)
                self._secret = row.value.encode()
        return self._secret

    # -- người dùng
    def create_user(self, username: str, display_name: str, password: str) -> User:
        """Tạo người dùng mới (mật khẩu được băm trước khi lưu).

        Raises:
            HTTPException: 409 nếu tên đăng nhập đã có (không phân biệt hoa thường).
        """
        try:
            with self.session.begin() as s:
                row = UserRow(username=username, display_name=display_name,
                              password_hash=hash_password(password), created_at=time.time())
                s.add(row)
                s.flush()
                return _user(row)
        except IntegrityError:
            raise HTTPException(409, "Tên đăng nhập đã có người dùng")

    def check_login(self, username: str, password: str) -> User | None:
        """Kiểm tra tên/mật khẩu; None nếu sai. Tên không tồn tại vẫn băm thử một lần để thời gian phản hồi như nhau."""
        with self.session() as s:
            row = s.scalar(select(UserRow).where(func.lower(UserRow.username) == username.lower()))
        if row and verify_password(password, row.password_hash):
            return _user(row)
        if not row:
            verify_password(password, _DUMMY_HASH)  # tốn thời gian như nhau, không lộ tên nào đã tồn tại
        return None

    def get_user(self, uid: int) -> User | None:
        with self.session() as s:
            row = s.get(UserRow, uid)
        return _user(row) if row else None


def _user(row: UserRow) -> User:
    return {"id": row.id, "username": row.username, "display_name": row.display_name}


_stores: dict[str, Store] = {}


def get_store() -> Store:
    """Store của CSDL hiện tại: APP_DB nếu đặt (test dùng ":memory:" hoặc file SQLite tạm), không thì DATABASE_URL.

    Mỗi địa chỉ một Store, nên test đổi APP_DB là có CSDL mới.
    """
    path = os.getenv("APP_DB") or AppDatabaseConfig().DATABASE_URL
    if path not in _stores:
        _stores[path] = Store(path)
    return _stores[path]


# ---------------------------------------------------------------- mật khẩu
def hash_password(password: str, *, n: int = 2 ** 14, r: int = 8, p: int = 1) -> str:
    """Băm mật khẩu bằng scrypt với salt ngẫu nhiên 16 byte.

    Returns:
        "scrypt$n$r$p$salt_hex$hash_hex" — lưu kèm tham số để sau này tăng n vẫn kiểm tra được hash cũ.
    """
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${salt.hex()}${h.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """So mật khẩu với hash đã lưu (so sánh thời gian hằng số); hash sai định dạng thì trả False."""
    try:
        _, n, r, p, salt, h = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got.hex(), h)
    except ValueError:
        return False


_DUMMY_HASH = hash_password(secrets.token_hex(8))


# ---------------------------------------------------------------- token (JWT HS256)
def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(user: User, secret: bytes, days: float | None = None) -> str:
    """Tạo JWT HS256 cho người dùng.

    Args:
        user: cần "id" và "username".
        secret: khoá ký (Store.secret()).
        days: hạn dùng; None = TOKEN_DAYS (mặc định 7). Số âm dùng trong test để tạo token đã hết hạn.
    """
    days = days if days is not None else float(os.getenv("TOKEN_DAYS", "7"))
    now = int(time.time())
    head = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = _b64(json.dumps({"sub": str(user["id"]), "name": user["username"], "iat": now,
                            "exp": now + int(days * 86400)}).encode())
    sig = _b64(hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


def read_token(token: str, secret: bytes) -> Claims | None:
    """Kiểm tra chữ ký, thuật toán (chỉ nhận HS256, chặn kiểu tấn công "alg: none") và hạn của token.

    Returns:
        Claims nếu hợp lệ, None nếu sai chữ ký, sai định dạng hoặc đã hết hạn.
    """
    try:
        head, body, sig = token.split(".")
        want = _b64(hmac.new(secret, f"{head}.{body}".encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, want) or json.loads(_unb64(head)).get("alg") != "HS256":
            return None
        claims = json.loads(_unb64(body))
        return claims if claims.get("exp", 0) > time.time() else None
    except (ValueError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------- phụ thuộc FastAPI
def optional_user(request: Request) -> User | None:
    """Người dùng từ header Authorization; None nếu không có token hoặc token không hợp lệ."""
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    store = get_store()
    claims = read_token(auth[7:].strip(), store.secret())
    return store.get_user(int(claims["sub"])) if claims else None


def current_user(user: dict | None = Depends(optional_user)) -> User:
    """Bắt buộc đăng nhập.

    Raises:
        HTTPException: 401 kèm header WWW-Authenticate nếu chưa đăng nhập.
    """
    if not user:
        raise HTTPException(401, "Bạn cần đăng nhập", headers={"WWW-Authenticate": "Bearer"})
    return user  # type: ignore[return-value]  # là User từ optional_user; tham số ghi dict vì FastAPI đọc annotation


def chat_user(user: dict | None = Depends(optional_user)) -> User | None:
    """Dùng cho /chat: bắt buộc đăng nhập, trừ khi AUTH_REQUIRED=0."""
    if user is None and auth_required():
        raise HTTPException(401, "Bạn cần đăng nhập", headers={"WWW-Authenticate": "Bearer"})
    return user  # type: ignore[return-value]  # như current_user


# ---------------------------------------------------------------- chống dò mật khẩu (đơn giản, trong bộ nhớ)
# Mỗi (tên đăng nhập, IP) sai quá MAX_FAILS lần trong WINDOW giây thì khoá tạm. Lưu trong bộ nhớ nên
# khởi động lại server là mất; đủ cho một máy chủ demo, chạy nhiều tiến trình thì cần Redis hoặc tương tự.
_fails: dict[str, list[float]] = {}
MAX_FAILS, WINDOW = 5, 300


def _too_many(key: str) -> bool:
    now = time.time()
    _fails[key] = [t for t in _fails.get(key, []) if now - t < WINDOW]
    return len(_fails[key]) >= MAX_FAILS


# ---------------------------------------------------------------- endpoint
# Endpoint cố ý không ghi kiểu trả về: FastAPI dùng kiểu trả về làm response_model (lọc và kiểm tra dữ liệu),
# thêm vào sẽ đổi hành vi. Tham số Depends(...) giữ kiểu dict vì FastAPI đọc annotation này lúc chạy, còn
# User chỉ import khi kiểm tra kiểu. Kiểu dữ liệu thật ghi trong docstring (xem api/types.py).
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.]{3,32}$")


class RegisterIn(BaseModel):
    """Body của POST /auth/register."""

    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=1, max_length=128)  # đặt tùy ý, chỉ cần không rỗng
    display_name: str | None = Field(default=None, max_length=60)


class LoginIn(BaseModel):
    """Body của POST /auth/login."""

    username: str = Field(max_length=32)
    password: str = Field(max_length=128)


def _session(user: User) -> dict[str, Any]:
    return {"token": make_token(user, get_store().secret()), "user": user}


@router.post("/auth/register", status_code=201)
async def register(body: RegisterIn):
    """Đăng ký và đăng nhập luôn.

    Returns:
        {"token": ..., "user": User}.

    Raises:
        HTTPException: 422 tên đăng nhập/mật khẩu không hợp lệ, 409 tên đã có người dùng.
    """
    username = body.username.strip()
    if not USERNAME_RE.match(username):
        raise HTTPException(422, "Tên đăng nhập 3–32 ký tự, chỉ gồm chữ không dấu, số, dấu _ hoặc .")
    name = (body.display_name or "").strip() or username
    return _session(get_store().create_user(username, name, body.password))


@router.post("/auth/login")
async def login(body: LoginIn, request: Request):
    """Đăng nhập.

    Returns:
        {"token": ..., "user": User}.

    Raises:
        HTTPException: 401 sai tên hoặc mật khẩu (cùng một thông báo, không lộ tên nào tồn tại),
            429 sai quá 5 lần trong 5 phút.
    """
    key = f"{body.username.lower()}|{request.client.host if request.client else ''}"
    if _too_many(key):
        raise HTTPException(429, "Sai mật khẩu quá nhiều lần, thử lại sau 5 phút")
    user = get_store().check_login(body.username.strip(), body.password)
    if not user:
        _fails.setdefault(key, []).append(time.time())
        raise HTTPException(401, "Sai tên đăng nhập hoặc mật khẩu")
    _fails.pop(key, None)
    return _session(user)


@router.get("/auth/me")
async def me(user: dict = Depends(current_user)):
    """Người dùng của token hiện tại; giao diện gọi khi tải lại trang để biết token còn dùng được không."""
    return user


@router.get("/profile")
async def get_profile(user: dict = Depends(current_user)):
    """Hồ sơ dùng chung cho mọi cuộc trò chuyện của người dùng."""
    return get_store().get_profile(user["id"])


@router.get("/conversations")
async def conversations(user: dict = Depends(current_user)):
    """Danh sách cuộc trò chuyện của người dùng (tối đa 50, mới nhất trước)."""
    return get_store().list_conversations(user["id"])


@router.get("/conversations/{cid}")
async def conversation(cid: int, user: dict = Depends(current_user)):
    """Một cuộc trò chuyện kèm toàn bộ tin nhắn.

    Raises:
        HTTPException: 404 nếu không có hoặc thuộc người khác (không phân biệt hai trường hợp).
    """
    store = get_store()
    conv = store.get_conversation(user["id"], cid)
    if not conv:
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
    return {**conv, "messages": store.messages(cid)}


@router.delete("/conversations/{cid}")
async def delete_conversation(cid: int, user: dict = Depends(current_user)):
    """Xoá một cuộc trò chuyện của người dùng.

    Raises:
        HTTPException: 404 nếu không có hoặc thuộc người khác.
    """
    if not get_store().delete_conversation(user["id"], cid):
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
    return {"ok": True}
