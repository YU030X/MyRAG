from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from myrag.app import create_app
from myrag.db import SCHEMA_SQL, Database
from myrag.llm import LLMNotConfiguredError, LLMRequestError

from tests.conftest import FakeLLMClient

SETTING = "contextualRetrievalEnabled"
OVERRIDE = "contextual_retrieval_enabled"
KB_URL = "/api/knowledge-bases"
ORIGINAL_TEXT = "Use compose up -d."
PREFIX = "The zephyr rollout guide explains how to start the service."


def _upload(http: TestClient, kb_id: str) -> dict:
    response = http.post(
        f"{KB_URL}/{kb_id}/documents",
        files={"file": ("guide.md", f"# Docker\n\n{ORIGINAL_TEXT}".encode(), "text/markdown")},
    )
    assert response.status_code == 201
    document = response.json()
    assert document["status"] == "READY"
    return document


def _set_enabled(http: TestClient, enabled: bool) -> None:
    response = http.put("/api/settings", json={SETTING: enabled})
    assert response.status_code == 200
    assert response.json()[SETTING] is enabled
    assert http.get("/api/settings").json()[SETTING] is enabled


def _child_rows(db: Database, doc_id: str) -> list[tuple[str, str | None]]:
    with db.connect() as conn:
        return [
            (row["text"], row["context_prefix"])
            for row in conn.execute(
                "SELECT text, context_prefix FROM chunks "
                "WHERE doc_id = ? AND chunk_role = 'child' ORDER BY chunk_index",
                (doc_id,),
            )
        ]


def test_settings_persist_and_keep_existing_documents_ready(make_settings) -> None:
    settings = make_settings()
    db = Database(settings.db_path)
    with TestClient(create_app(settings=settings, llm_client=FakeLLMClient())) as http:
        assert http.get("/api/settings").json()[SETTING] is False
        kb_id = http.post(KB_URL, json={"name": "Guide"}).json()["id"]
        doc_id = _upload(http, kb_id)["id"]
        _set_enabled(http, True)
        assert db.load_settings_overrides()[OVERRIDE] == "true"
        assert http.get(f"/api/documents/{doc_id}").json()["status"] == "READY"

    with TestClient(create_app(settings=settings, llm_client=FakeLLMClient())) as http:
        assert http.get("/api/settings").json()[SETTING] is True
        _set_enabled(http, False)
        assert db.load_settings_overrides()[OVERRIDE] == "false"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), ("1", True), ("yes", True), (" ON ", True), ("false", False), ("2", False)],
)
def test_contextual_override_parsing(make_settings, value, expected) -> None:
    settings = make_settings().apply_overrides({OVERRIDE: value})
    assert settings.contextual_retrieval_enabled is expected


def test_disabled_ingestion_skips_chat(client) -> None:
    http, llm = client
    kb_id = http.post(KB_URL, json={"name": "Guide"}).json()["id"]
    doc_id = _upload(http, kb_id)["id"]

    assert llm.chat_calls == []
    assert _child_rows(http.app.state.db, doc_id) == [(ORIGINAL_TEXT, None)]
    assert http.get(f"/api/documents/{doc_id}/chunks").json()[0]["contextPrefix"] is None


def test_enabled_ingestion_indexes_prefix_and_preserves_source(client, monkeypatch) -> None:
    http, llm = client
    chat = AsyncMock(return_value=f"  {PREFIX}\n")
    monkeypatch.setattr(llm, "chat", chat)
    _set_enabled(http, True)
    kb_id = http.post(KB_URL, json={"name": "Guide"}).json()["id"]
    doc_id = _upload(http, kb_id)["id"]

    assert chat.await_count == 1
    assert chat.call_args.kwargs == {"temperature": 0.0, "max_tokens": 120}
    prompt = chat.call_args.args[0][-1]["content"]
    assert all(part in prompt for part in ("guide", "Docker", ORIGINAL_TEXT))
    assert _child_rows(http.app.state.db, doc_id) == [(ORIGINAL_TEXT, PREFIX)]
    assert llm.embed_calls == [[f"{PREFIX}\n\nDocker\n\n{ORIGINAL_TEXT}"]]

    response = http.post(
        "/api/search", json={"kbIds": [kb_id], "query": "zephyr", "mode": "keyword"}
    )
    assert response.status_code == 200
    (candidate,) = response.json()["candidates"]
    assert candidate["docId"] == doc_id
    assert candidate["text"] == ORIGINAL_TEXT
    (parent,) = http.get(f"/api/documents/{doc_id}/chunks").json()
    assert parent["text"] == ORIGINAL_TEXT
    assert parent["contextPrefix"] is None


@pytest.mark.parametrize(
    ("configured", "error"),
    [
        (False, None),
        (True, LLMRequestError("上游请求失败")),
        (True, LLMNotConfiguredError("对话模型不可用")),
        (True, None),
    ],
)
def test_context_failure_keeps_document_ready(
    make_settings, monkeypatch, configured, error
) -> None:
    settings = make_settings(with_llm=configured)
    llm = FakeLLMClient()
    chat = AsyncMock(return_value=" \n ", side_effect=error)
    monkeypatch.setattr(llm, "chat", chat)
    with TestClient(create_app(settings=settings, llm_client=llm)) as http:
        _set_enabled(http, True)
        kb_id = http.post(KB_URL, json={"name": "Guide"}).json()["id"]
        doc_id = _upload(http, kb_id)["id"]

    assert chat.await_count == int(configured)
    assert _child_rows(Database(settings.db_path), doc_id) == [(ORIGINAL_TEXT, None)]
    assert llm.embed_calls == [[f"Docker\n\n{ORIGINAL_TEXT}"]]


def test_context_requests_are_bounded_and_fail_independently(client, monkeypatch) -> None:
    http, llm = client
    active = peak = 0

    async def summarize(messages, **_):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0)
            if messages[-1]["content"].endswith("Body 2."):
                raise LLMRequestError("上游请求失败")
            return PREFIX
        finally:
            active -= 1

    monkeypatch.setattr(llm, "chat", summarize)
    _set_enabled(http, True)
    kb_id = http.post(KB_URL, json={"name": "Guide"}).json()["id"]
    markdown = "\n\n".join(f"# Section {index}\n\nBody {index}." for index in range(6))
    response = http.post(
        f"{KB_URL}/{kb_id}/documents",
        files={"file": ("sections.md", markdown.encode(), "text/markdown")},
    )
    assert response.status_code == 201
    document = response.json()
    assert document["status"] == "READY"
    assert peak == 4
    assert _child_rows(http.app.state.db, document["id"]) == [
        (f"Body {index}.", None if index == 2 else PREFIX) for index in range(6)
    ]


def test_web_reindex_and_incremental_sync_use_current_setting(
    client, tmp_path, monkeypatch
) -> None:
    http, llm = client
    llm.chat_reply = PREFIX
    kb = http.post(KB_URL, json={"name": "Guide", "syncDir": str(tmp_path)}).json()
    kb_url = f"{KB_URL}/{kb['id']}"

    async def fake_fetch(url: str) -> tuple[bytes, str]:
        return b"<html><body><p>Release notes are available.</p></body></html>", url

    monkeypatch.setattr("myrag.ingestion.fetch_url_bytes", fake_fetch)
    _set_enabled(http, True)
    response = http.post(f"{kb_url}/documents/web", json={"url": "https://example.com/notes"})
    assert response.status_code == 201
    web_id = response.json()["id"]
    db = http.app.state.db
    assert _child_rows(db, web_id) == [("Release notes are available.", PREFIX)]

    _set_enabled(http, False)
    response = http.post(f"/api/documents/{web_id}/reindex")
    assert response.json()["status"] == "READY"
    assert _child_rows(db, web_id) == [("Release notes are available.", None)]

    file = tmp_path / "sync.txt"
    file.write_text("Original sync content.", encoding="utf-8")
    assert http.post(f"{kb_url}/sync").json()["added"] == 1
    _set_enabled(http, True)
    file.write_text("Updated sync content.", encoding="utf-8")
    assert http.post(f"{kb_url}/sync").json()["updated"] == 1
    (synced,) = [doc for doc in http.get(f"{kb_url}/documents").json() if doc["sourceRelPath"]]
    assert _child_rows(db, synced["id"]) == [("Updated sync content.", PREFIX)]


def test_context_prefix_migration_is_idempotent(tmp_path) -> None:
    db = Database(tmp_path / "legacy.db")
    with db.connect() as conn:
        conn.executescript(SCHEMA_SQL.replace("    context_prefix TEXT,\n", ""))
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) "
            "VALUES ('kb', 'Guide', 'now', 'now')"
        )
        conn.execute(
            "INSERT INTO documents (id, kb_id, title, source_type, content_hash, status, "
            "created_at, updated_at) VALUES ('doc', 'kb', 'Guide', 'txt', 'hash', 'READY', "
            "'now', 'now')"
        )
        conn.execute(
            "INSERT INTO chunks (id, doc_id, kb_id, chunk_index, text, locator_json) "
            "VALUES ('chunk', 'doc', 'kb', 0, 'original text', '{}')"
        )
        columns = conn.execute("PRAGMA table_info(chunks)").fetchall()
        assert "context_prefix" not in {row["name"] for row in columns}

    db.init_schema()
    db.init_schema()
    with db.connect() as conn:
        columns = conn.execute("PRAGMA table_info(chunks)").fetchall()
        (column,) = [row for row in columns if row["name"] == "context_prefix"]
        assert column["type"] == "TEXT"
        assert column["notnull"] == 0
        assert tuple(conn.execute("SELECT text, context_prefix FROM chunks").fetchone()) == (
            "original text",
            None,
        )
