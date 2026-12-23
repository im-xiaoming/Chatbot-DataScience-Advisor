"""Settings that change while the API runs, and per-request token counting.

.advisor/settings.json: {"model": "qwen3.5:4b", "num_ctx": 8192}. Re-read on every /chat when the file changed;
keys present override LLM_MODEL and NUM_CTX from .env.
"""
import json
import logging
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)
SETTINGS_FILE = Path(__file__).resolve().parents[1] / ".advisor" / "settings.json"
NUM_CTX_RANGE = (2048, 262_144)

_mtime: float | None = None
_tokens: ContextVar[list[int] | None] = ContextVar("tokens", default=None)


def apply_settings(llm: Any, path: Path | None = None) -> None:
    """Point llm at the model and num_ctx in the settings file; a bad file is logged and ignored."""
    global _mtime
    path = path or SETTINGS_FILE
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return
    if mtime == _mtime:
        return
    _mtime = mtime
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        model, num_ctx = _checked(data.get("model", llm.model), data.get("num_ctx", llm.num_ctx))
    except (ValueError, TypeError, AttributeError) as e:
        logger.warning("Ignoring %s: %s", path, e)
        return
    # ChatOllama reads model and num_ctx on every request, so agents holding bound copies follow along
    llm.model, llm.num_ctx = model, num_ctx
    logger.info("LLM settings: model=%s num_ctx=%d", llm.model, llm.num_ctx)


def save_settings(llm: Any, model: str, num_ctx: int, path: Path | None = None) -> None:
    """Write the settings file and apply it now; raises ValueError on bad values."""
    global _mtime
    path = path or SETTINGS_FILE
    model, num_ctx = _checked(model, num_ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "num_ctx": num_ctx}, indent=2) + "\n", encoding="utf-8")
    _mtime = None  # a write within the same mtime tick must still apply
    apply_settings(llm, path)


def _checked(model: Any, num_ctx: Any) -> tuple[str, int]:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    num_ctx = int(num_ctx)
    if not NUM_CTX_RANGE[0] <= num_ctx <= NUM_CTX_RANGE[1]:
        raise ValueError(f"num_ctx must be in {NUM_CTX_RANGE}")
    return model.strip(), num_ctx


def start_count() -> list[int]:
    """Count LLM calls of this request (and tasks it spawns) into [total tokens, largest prompt in tokens]."""
    counter = [0, 0]
    _tokens.set(counter)
    return counter


class TokenCounter(BaseCallbackHandler):
    """Attach to the chat model: adds each reply's total_tokens to the current request's counter."""

    run_inline = True

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        counter = _tokens.get()
        if counter is None:
            return
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None)
                if usage:
                    counter[0] += usage.get("total_tokens", 0)
                    counter[1] = max(counter[1], usage.get("input_tokens", 0))
