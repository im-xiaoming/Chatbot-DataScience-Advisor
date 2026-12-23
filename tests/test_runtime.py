import asyncio
import json
import os
from types import SimpleNamespace

from sqlalchemy import create_engine, text

from api.auth import Store
from api import runtime

os.environ.update(AUTH_REQUIRED="0", APP_DB=":memory:")  # same as tests/test_api.py: no Postgres needed


def test_apply_settings_switches_model_and_rejects_bad_values(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_mtime", None)
    llm = SimpleNamespace(model="a", num_ctx=8192)
    f = tmp_path / "settings.json"
    runtime.apply_settings(llm, f)  # missing file: keep .env values
    assert (llm.model, llm.num_ctx) == ("a", 8192)

    f.write_text(json.dumps({"model": "b", "num_ctx": 16384}))
    runtime.apply_settings(llm, f)
    assert (llm.model, llm.num_ctx) == ("b", 16384)

    for bad in ('{"num_ctx": 10}', '{"model": ""}', "not json"):
        monkeypatch.setattr(runtime, "_mtime", None)
        f.write_text(bad)
        runtime.apply_settings(llm, f)
        assert (llm.model, llm.num_ctx) == ("b", 16384)


def test_token_counter_sums_usage_of_the_current_request_only():
    def reply(n):
        msg = SimpleNamespace(usage_metadata={"total_tokens": n, "input_tokens": n - 1})
        return SimpleNamespace(generations=[[SimpleNamespace(message=msg)]])

    handler = runtime.TokenCounter()

    async def request():
        counter = runtime.start_count()
        handler.on_llm_end(reply(10))
        await asyncio.create_task(asyncio.sleep(0, handler.on_llm_end(reply(5))))  # a spawned task counts too
        return counter

    assert asyncio.run(request()) == [15, 9]
    handler.on_llm_end(reply(7))  # outside a request: ignored


def test_add_tokens_and_column_added_to_old_database(tmp_path):
    db = tmp_path / "old.db"
    with create_engine(f"sqlite:///{db}").begin() as c:  # conversations table from before the tokens column
        c.execute(text("CREATE TABLE conversations (id INTEGER PRIMARY KEY, user_id INTEGER, title TEXT, "
                       "goal TEXT, created_at FLOAT, updated_at FLOAT)"))
        c.execute(text("INSERT INTO conversations VALUES (1, 1, 't', NULL, 0, 0)"))
    store = Store(str(db))
    assert store.add_tokens(1, 30) == 30
    assert store.add_tokens(1, 12) == 42


def test_settings_endpoints_switch_the_model_for_the_next_question(app_client, tmp_path, monkeypatch):
    import api.main as m

    async def installed():
        return ["qwen3.5:4b", "qwen3.5:9b"]

    monkeypatch.setattr(runtime, "SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(m, "ollama_chat_models", installed)
    monkeypatch.setattr(m.llm, "model", m.llm.model)  # restored after the test
    monkeypatch.setattr(m.llm, "num_ctx", m.llm.num_ctx)

    assert app_client.get("/settings/llm").json()["models"] == ["qwen3.5:4b", "qwen3.5:9b"]
    assert app_client.put("/settings/llm", json={"model": "not-installed", "num_ctx": 8192}).status_code == 400
    assert app_client.put("/settings/llm", json={"model": "qwen3.5:9b", "num_ctx": 100}).status_code == 422
    r = app_client.put("/settings/llm", json={"model": "qwen3.5:9b", "num_ctx": 16384})
    assert r.json() == {"model": "qwen3.5:9b", "num_ctx": 16384}
    assert (m.llm.model, m.llm.num_ctx) == ("qwen3.5:9b", 16384)
    assert json.loads((tmp_path / "settings.json").read_text()) == {"model": "qwen3.5:9b", "num_ctx": 16384}
