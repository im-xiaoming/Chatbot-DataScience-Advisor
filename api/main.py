"""API chat stream từng token (SSE).

Tìm kiếm hybrid trên Qdrant, sinh câu trả lời bằng Ollama. Cấu hình bằng biến môi trường:
  RERANK=1                  sắp xếp lại bằng cross-encoder bge-reranker-v2-m3 của nhóm (tải model lần đầu)
  NUM_CTX=8192              cửa sổ ngữ cảnh gửi cho Ollama (tăng nếu máy đủ RAM/VRAM)
  LLM_MODEL=qwen3.5:4b      model chat của Ollama (mặc định qwen3.5:4b, config.LLMConfig)
  .advisor/settings.json    model và num_ctx đổi được khi API đang chạy, ghi đè hai biến trên (api/runtime.py)
  TOP_K=8                   số chunk lấy về cho mỗi câu hỏi (lý do chọn 8: xem chú thích ở dòng TOP_K)
  AUTH_REQUIRED, DATABASE_URL, APP_DB, AUTH_SECRET, TOKEN_DAYS: xem api/auth.py
Chạy:  uv run uvicorn api.main:app --reload   rồi mở http://localhost:8000

Luồng một câu hỏi (agent/agent.py):
  LLM agent có tool search_documents -> không gọi tool: trả lời thẳng (chào hỏi, chat vu vơ)
                                    -> gọi tool (RAG): tìm kiếm query -> chọn chunk -> dựng prompt -> stream token
                                    -> gọi ask_user: câu hỏi chưa rõ, dừng (interrupt) chờ người dùng trả lời
Sự kiện SSE: conversation (id hội thoại đã lưu) · route (small_talk | rag | clarify) · query (câu hỏi đã viết lại)
             · sources · token · clarify (câu hỏi lại + thread_id) · done
             · verification (LLM kiểm chứng câu trả lời RAG, sau done) · usage (token lượt này và cả phiên) · error

Đăng nhập: /chat cần header "Authorization: Bearer <token>" (lấy từ /auth/login), trừ khi AUTH_REQUIRED=0.
Người đã đăng nhập: câu hỏi và câu trả lời được lưu theo conversation_id (api/auth.py), lịch sử lấy từ máy chủ.
eval/answers/run.py import generator, llm, retrieve từ file này để chấm đúng cấu hình như API thật.
"""
import json
import logging
import os
import re
import time
import unicodedata
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.memory import remember, save_answer, start_turn
from agent.models import load_llm_model
from api.runtime import NUM_CTX_RANGE, TokenCounter, apply_settings, save_settings, start_count
from api.auth import auth_required, chat_user, get_store
from api.auth import router as auth_router
from api.rag_service import retrieve
from api.types import MessageMeta
from api.recommendation import router as recommendation_router, set_recommendation_engine
from api.recommendation_engine import CurriculumRecommendationEngine
from config import RAGConfig, LLMConfig
from rag.generation import Generator, default_catalog, detect_intent, extract_citations
from rag.generation.scope import is_advisor_scope
from rag.retrieval import MetadataFilter
from rag.retrieval.relevance import DEFAULT_MIN_DENSE_SCORE

logger = logging.getLogger(__name__)

_rag = RAGConfig()
RERANK, NUM_CTX, TOP_K = _rag.rerank, _rag.num_ctx, _rag.top_k
CHAT_MAX_OUTPUT_TOKENS = int(os.getenv("CHAT_MAX_OUTPUT_TOKENS", "1024"))
CHAT_MIN_DENSE_SCORE = float(os.getenv("CHAT_MIN_DENSE_SCORE", str(DEFAULT_MIN_DENSE_SCORE)))
CHAT_HISTORY_MESSAGES = int(os.getenv("CHAT_HISTORY_MESSAGES", "20"))
CHAT_HISTORY_CHARS = int(os.getenv("CHAT_HISTORY_CHARS", "6000"))
DIRECT_CHAT = os.getenv("DIRECT_CHAT", "0") == "1"
# Đo lại trên Qdrant (10 câu đầu, 23/11): k=6 recall ý 0,80 / tổng 39 s; k=8 recall 0,89 / tổng 51 s -> giữ 8.


async def retrieve_for_chat(
    question: str,
    filters: MetadataFilter | None = None,
    *,
    k: int = TOP_K,
):
    """Search Qdrant and discard weak matches before generation."""
    sparse = os.getenv("RETRIEVAL_STRATEGY", "hybrid") == "sparse"
    return await retrieve(question, filters, k=k, min_dense_score=None if sparse else CHAT_MIN_DENSE_SCORE)

_cfg = LLMConfig()
# Prompt dài nhất của bộ eval ~3.800 token; mặc định 32.768 của loader làm Ollama hết RAM trên máy 16 GB
llm = load_llm_model(model_name=_cfg.model_name, model_provider=_cfg.model_provider, num_ctx=NUM_CTX)
llm.callbacks = [TokenCounter()]
apply_settings(llm)

generator = Generator(llm, max_history_messages=CHAT_HISTORY_MESSAGES,
                      max_history_chars=CHAT_HISTORY_CHARS)
reranker = None
if RERANK:
    from rag.rerank import Reranker
    reranker = Reranker()
AGENT_ENABLED = False
if not DIRECT_CHAT:
    try:
        from agent.agent import Agent
        agent = Agent(generator, retrieve_for_chat, top_k=TOP_K, reranker=reranker)
        AGENT_ENABLED = True
    except (ImportError, OSError):
        logger.exception("LangGraph agent could not load; using direct small-talk routing and RAG fallback.")
        DIRECT_CHAT = True

ANON_THREAD = re.compile(r"anon-[0-9a-f]{32}")  # thread_id hợp lệ của người chưa đăng nhập


class Turn(BaseModel):
    """Một lượt hội thoại do trình duyệt gửi kèm (chỉ khi chưa đăng nhập)."""

    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    """Body của POST /chat."""

    question: str
    goal: str | None = None            # Data Analyst, Data Scientist, ...
    history: list[Turn] = Field(default_factory=list)  # chỉ dùng khi không đăng nhập (AUTH_REQUIRED=0)
    conversation_id: int | None = None                  # bỏ trống = tạo cuộc trò chuyện mới
    # thread_id của sự kiện "clarify" lượt trước, để câu này được hiểu là câu trả lời cho câu hỏi lại.
    # Chỉ dùng khi chưa đăng nhập và đúng dạng "anon-<32 hex>"; người đã đăng nhập luôn dùng "conv-<conversation_id>".
    # Không chặn bằng pattern ở đây: giao diện gửi lại cả thread "conv-..." và request bị 422 oan.
    thread_id: str | None = Field(default=None, max_length=64)


def sse(data: Any, event: str | None = None) -> str:
    """Một sự kiện Server-Sent Events: dòng "event:" (bỏ qua với token cho gọn), dòng "data:" JSON, dòng trống.

    Args:
        data: payload JSON (dict, hoặc TypedDict như DoneEvent).
        event: tên sự kiện; None = sự kiện mặc định "message", giao diện hiểu là token.
    """
    head = f"event: {event}\n" if event else ""
    return head + "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"


app = FastAPI(title="Cố vấn lộ trình KHDL")


# Endpoint không ghi kiểu trả về và tham số Depends giữ "dict | None": FastAPI đọc các annotation này lúc chạy
# (kiểu trả về thành response_model), xem chú thích ở phần endpoint của api/auth.py.
@app.get("/health")
async def health():
    """Cấu hình đang chạy; giao diện đọc khi tải trang để hiện chế độ và biết có cần đăng nhập không."""
    mode = "agent" if AGENT_ENABLED else "direct_rag"
    web = AGENT_ENABLED and agent.web
    return {"rerank": RERANK, "auth": auth_required(), "chat_mode": mode, "web": web}


def direct_smalltalk_kind(question: str) -> str | None:
    """Recognize greetings and topic-free help requests before the direct RAG path."""
    normalized = unicodedata.normalize("NFD", question.casefold())
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    normalized = normalized.replace("đ", "d")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized).strip()
    normalized = normalized.replace("igups", "giup").replace("giups", "giup")
    normalized = re.sub(r"\bdc\b", "duoc", normalized)
    normalized = re.sub(r"\bko\b", "khong", normalized)
    greetings = {
        "xin chao", "xin chao ban", "chao", "chao ban", "hello", "hello ban", "hi", "hi ban",
        "hey", "he lo", "helo",
    }
    if normalized in greetings:
        return "greeting"
    if normalized in {
        "co hieu tao noi gi khong", "ban co hieu minh noi gi khong", "ban hieu y toi khong",
        "co hieu y toi khong", "ban co hieu toi noi gi khong",
    }:
        return "conversation"
    if normalized in {
        "toi co vai cau hoi cho ban", "minh co vai cau hoi cho ban", "toi co vai cau hoi",
        "minh co vai cau hoi", "toi muon hoi ban vai cau", "cho toi hoi vai cau",
        "cho minh hoi vai cau", "toi co dieu muon hoi ban",
    }:
        return "open_questions"
    help_requests = {
        "ban co the giup toi duoc khong", "ban co the giup minh duoc khong",
        "ban giup toi duoc khong", "ban giup minh duoc khong",
        "ban co the ho tro toi duoc khong", "ban co the ho tro minh duoc khong",
        "giup toi voi", "giup minh voi", "ban giup gi duoc", "ban lam duoc gi",
        "ban co the giup gi", "ban co the giup toi khong",
    }
    if normalized in help_requests:
        return "help"
    words = set(normalized.split())
    help_words = {
        "ban", "co", "the", "giup", "giups", "igups", "ho", "tro", "toi", "minh", "duoc",
        "khong", "ko", "dc", "voi", "nhe", "nha", "a", "gi", "help", "me", "please",
    }
    if words and words.issubset(help_words) and words.intersection({"giup", "giups", "igups", "ho", "help"}) and words.intersection({"toi", "minh", "me"}):
        return "help"
    return None


async def direct_smalltalk_tokens(kind: str) -> AsyncIterator[str]:
    """Answer social openers immediately without loading the retrieval/model path."""
    if kind == "greeting":
        fallback = "Chào bạn! Bạn cần mình giúp gì về ngành Khoa học Dữ liệu?"
    elif kind == "help":
        fallback = "Được chứ. Bạn đang cần hỗ trợ về môn học/lộ trình, nghề nghiệp hay quy chế IUH?"
    elif kind == "open_questions":
        fallback = "Được chứ, bạn cứ hỏi nhé. Mình sẽ trả lời từng câu."
    else:
        fallback = "Mình đang theo dõi ý bạn. Bạn muốn mình giải thích lại hay sửa phần nào?"
    yield fallback


async def demo_events(req: ChatRequest, history: list[tuple[str, str]],
                      profile: dict[str, str | None] | None = None) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Run direct small talk or a direct RAG turn when the LangGraph agent is disabled."""
    started = time.perf_counter()
    question = req.question.strip()
    smalltalk = direct_smalltalk_kind(question)
    logger.info("Direct chat route: %s", smalltalk or "rag")
    if smalltalk:
        yield "route", {"route": "small_talk"}
        first_token = None
        async for token in direct_smalltalk_tokens(smalltalk):
            first_token = first_token or time.perf_counter()
            yield "token", {"token": token}
        yield "done", {
            "cited": [], "invalid_citations": [], "course_check": None,
            "first_token_ms": round(((first_token or time.perf_counter()) - started) * 1000),
            "total_ms": round((time.perf_counter() - started) * 1000),
        }
        return

    question = await generator.condense(question, history)
    if question != req.question:
        yield "query", {"query": question}
    if not is_advisor_scope(question):
        logger.info("Direct chat route: out_of_scope (no retrieval).")
        yield "route", {"route": "small_talk"}
        first_token = None
        async for token in generator.stream_general(
            question, history, max_tokens=CHAT_MAX_OUTPUT_TOKENS, profile=profile, goal=req.goal
        ):
            first_token = first_token or time.perf_counter()
            yield "token", {"token": token}
        yield "done", {
            "cited": [], "invalid_citations": [], "course_check": None,
            "first_token_ms": round(((first_token or time.perf_counter()) - started) * 1000),
            "total_ms": round((time.perf_counter() - started) * 1000),
        }
        return
    search_query = generator.search_query(question, req.goal)
    intent = detect_intent(question)
    filters = None
    if intent == "graduation":
        filters = MetadataFilter(category=["regulation", "academic_notice", "curriculum"])

    yield "route", {"route": "rag"}
    found = await retrieve_for_chat(search_query, filters, k=TOP_K)
    points = generator.select_points(found)
    sources = [{
        "title": point["title"], "url": point["url"], "category": point["category"],
        "section_path": point.get("section_path") or [], "score": point.get("score"),
        "snippet": point["page_content"][:280],
    } for point in points]
    yield "sources", {"intent": intent, "sources": sources}
    messages = generator.build_messages(question, points, goal=req.goal, history=history, profile=profile)
    answer = ""
    first_token = None
    async for chunk in generator.stream(
        messages, n_sources=len(points), max_tokens=CHAT_MAX_OUTPUT_TOKENS
    ):
        first_token = first_token or time.perf_counter()
        answer += chunk
        yield "token", {"token": chunk}
    cited, invalid = extract_citations(answer, len(points))
    catalog = default_catalog()
    course_check = catalog.check(answer).as_dict() if catalog else None
    yield "done", {
        "cited": cited, "invalid_citations": invalid, "course_check": course_check,
        "first_token_ms": round(((first_token or time.perf_counter()) - started) * 1000),
        "total_ms": round((time.perf_counter() - started) * 1000),
    }


@app.post("/chat")
async def chat(req: ChatRequest, user: dict | None = Depends(chat_user)):
    """Trả lời một câu hỏi, stream bằng SSE.

    Lịch sử: người đã đăng nhập lấy từ CSDL theo conversation_id (bỏ trống thì tạo cuộc trò chuyện mới);
    chưa đăng nhập (AUTH_REQUIRED=0) thì dùng req.history do trình duyệt gửi. Câu hỏi được lưu ngay,
    câu trả lời được lưu trong finally nên vẫn còn khi người dùng bấm dừng hoặc có lỗi.

    Raises:
        HTTPException: 401 chưa đăng nhập (từ chat_user), 404 conversation_id không có hoặc của người khác.
    """
    apply_settings(llm)
    # Bộ nhớ (agent/memory/): lịch sử cuộc trò chuyện + hồ sơ giữa các cuộc trò chuyện
    store = get_store() if user else None
    uid = user["id"] if user else None
    try:
        turn = start_turn(store, uid, req.conversation_id, req.question, req.goal,
                          ((t.role, t.content) for t in req.history))
    except LookupError:
        raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
    conv, history, profile = turn.conversation, turn.history, turn.profile
    req = req.model_copy(update={"goal": turn.goal})
    # Luồng của agent: còn đang chờ trả lời câu hỏi lại thì agent chạy tiếp từ đó (agent/agent.py, node clarify)
    # Chưa đăng nhập chỉ nhận thread "anon-..." để không resume được thread "conv-..." của người khác.
    anon = req.thread_id if req.thread_id and ANON_THREAD.fullmatch(req.thread_id) else None
    thread_id = f"conv-{conv['id']}" if conv else anon or f"anon-{uuid.uuid4().hex}"

    async def gen() -> AsyncIterator[str]:
        """Các sự kiện theo thứ tự: conversation? · route · query? · sources? · token* · clarify? · done · verification?
        (hoặc error)."""
        answer = ""
        meta: MessageMeta = {}
        counter = start_count()
        if conv:
            yield sse({"id": conv["id"], "title": conv["title"]}, "conversation")
        try:
            events = demo_events(req, history, profile) if DIRECT_CHAT else agent.run(
                req.question, history, goal=req.goal, thread_id=thread_id, profile=profile
            )
            async for event, data in events:
                if event == "token":  # token gửi không kèm dòng "event:" cho gọn
                    answer += data["token"]
                    yield sse(data)
                    continue
                if event == "route":
                    meta["route"] = data["route"]
                elif event == "query":
                    meta["query"] = data["query"]
                elif event == "sources":
                    meta["sources"] = data["sources"]
                elif event == "clarify":
                    meta["route"] = "clarify"
                elif event == "done":
                    meta.update(cited=data["cited"], courseCheck=data["course_check"], timing=data)  # type: ignore[call-arg, typeddict-item]  # mypy chưa hỗ trợ update(**kw) cho TypedDict
                elif event == "verification":
                    meta["verification"] = data  # type: ignore[typeddict-item]  # sự kiện là dict chung, đúng VerificationReport
                yield sse(data, event)
            # Bộ nhớ: điều sinh viên kể về bản thân được lưu vào hồ sơ, sau khi câu trả lời đã gửi xong.
            await remember(store, generator.llm, uid, req.question, profile)
            meta["tokens"] = counter[0]
            session = store.add_tokens(conv["id"], counter[0]) if store and conv else None
            yield sse({"turn": counter[0], "session": session, "context": counter[1], "model": getattr(llm, "model", None),
                       "num_ctx": getattr(llm, "num_ctx", None)}, "usage")
        except Exception as e:  # báo lỗi lên giao diện thay vì cắt kết nối
            meta["error"] = f"Có lỗi ở máy chủ: {type(e).__name__}: {e}"
            yield sse({"message": f"{type(e).__name__}: {e}"}, "error")
        finally:  # lưu cả khi người dùng bấm dừng giữa chừng (kết nối bị đóng)
            if "tokens" not in meta:  # stopped or failed: still count what was used
                meta["tokens"] = counter[0]
                if store and conv:
                    store.add_tokens(conv["id"], counter[0])
            save_answer(store, turn, answer, meta)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class LLMSettings(BaseModel):
    """Body of PUT /settings/llm."""

    model: str
    num_ctx: int = Field(ge=NUM_CTX_RANGE[0], le=NUM_CTX_RANGE[1])


async def ollama_chat_models() -> list[str]:
    """Models installed in Ollama, minus embedding models (they cannot chat)."""
    import ollama
    try:
        listed = await ollama.AsyncClient(host=getattr(llm, "base_url", None)).list()
    except Exception as e:
        raise HTTPException(502, f"Không lấy được danh sách model từ Ollama: {e}")
    # shortcut: spots embedding models by name; use `ollama show` capabilities if one slips through
    return sorted(m.model for m in listed.models if m.model and "embed" not in m.model)


@app.get("/settings/llm")
async def get_llm_settings(user: dict | None = Depends(chat_user)):
    """Current chat model and context window, plus the models that can be chosen."""
    apply_settings(llm)
    return {"model": llm.model, "num_ctx": llm.num_ctx, "models": await ollama_chat_models(),
            "num_ctx_range": NUM_CTX_RANGE}


@app.put("/settings/llm")
async def put_llm_settings(body: LLMSettings, user: dict | None = Depends(chat_user)):
    """Switch the model and context window for everyone; the next question uses them.

    Raises:
        HTTPException: 400 if the model is not installed in Ollama, 502 if Ollama cannot be reached.
    """
    if body.model not in await ollama_chat_models():
        raise HTTPException(400, f"Model {body.model} chưa được cài trong Ollama")
    save_settings(llm, body.model, body.num_ctx)
    logger.info("LLM settings changed by %s", user["username"] if user else "anonymous")
    return {"model": llm.model, "num_ctx": llm.num_ctx}


from api.feedback import router as feedback_router  # noqa: E402

app.include_router(feedback_router)
app.include_router(auth_router)
set_recommendation_engine(CurriculumRecommendationEngine(llm=llm))
app.include_router(recommendation_router)

from api.admin import setup_admin  # noqa: E402

setup_admin(app)  # before the "/" mount, which would catch /admin
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
