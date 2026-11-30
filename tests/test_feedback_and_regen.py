from __future__ import annotations

import asyncio

import pytest
from myrag.db import Database

from eval.run_eval import load_dataset
from tests.test_chat_api import _parse_sse_events

STAMP = "2000-01-01T00:00:00+00:00"
QUESTION = "公司每晚的加班餐补标准是多少？"


def _kb(http, name):
    response = http.post("/api/knowledge-bases", json={"name": name})
    assert response.status_code == 201
    return response.json()["id"]


def _conversation(http, kb_ids):
    response = http.post("/api/conversations", json={"kbIds": kb_ids})
    assert response.status_code == 201
    return response.json()["id"]


def _seed_messages(http, conv_id, rows):
    with http.app.state.db.connect() as conn:
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (STAMP, conv_id))
        conn.executemany(
            """
            INSERT INTO messages (id, conversation_id, role, content, insufficient_evidence,
                                  created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(msg_id, conv_id, role, content, refused, STAMP)
             for msg_id, role, content, refused in rows],
        )


def _upload_policy(http, kb_id):
    response = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.md", "公司加班餐补标准为每晚 50 元。".encode(), "text/markdown")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_legacy_message_feedback_migration_is_idempotent(tmp_path):
    db = Database(tmp_path / "myrag.db")
    with db.connect() as conn:
        conn.executescript(f"""
            CREATE TABLE messages (
                id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, citations_json TEXT NOT NULL DEFAULT '[]',
                insufficient_evidence INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
            );
            INSERT INTO messages (id, conversation_id, role, content, created_at)
            VALUES ('old', 'conv', 'assistant', '旧回答', '{STAMP}');
        """)

    db.init_schema()
    with db.connect() as conn:
        columns = {row["name"]: row for row in conn.execute("PRAGMA table_info(messages)")}
        for name in ("feedback", "feedback_note"):
            assert columns[name]["type"] == "TEXT"
            assert columns[name]["notnull"] == 0
        row = conn.execute("SELECT * FROM messages WHERE id = 'old'").fetchone()
        assert (row["content"], row["trace_json"]) == ("旧回答", "[]")
        assert row["feedback"] is row["feedback_note"] is None
        conn.execute("UPDATE messages SET feedback = 'helpful', feedback_note = '准确'")

    db.init_schema()
    with db.connect() as conn:
        row = conn.execute("SELECT feedback, feedback_note FROM messages").fetchone()
        assert tuple(row) == ("helpful", "准确")


@pytest.mark.parametrize("stream", [False, True])
def test_regenerate_replaces_only_target_and_uses_earlier_history(rerank_client, stream):
    http, llm, reranker = rerank_client
    kb_id = _kb(http, "制度")
    doc_id = _upload_policy(http, kb_id)
    conv_id = _conversation(http, [kb_id])
    _seed_messages(http, conv_id, [
        ("u1", "user", "之前的提问", 0),
        ("a1", "assistant", "之前的有效回答", 0),
        ("u2", "user", "没有证据的提问", 0),
        ("a2", "assistant", "必须过滤的拒答", 1),
        ("u3", "user", QUESTION, 0),
        ("a3", "assistant", "旧回答", 0),
        ("u4", "user", "后续提问不能泄露", 0),
        ("a4", "assistant", "后续回答不能泄露", 0),
    ])
    messages_url = f"/api/conversations/{conv_id}/messages"
    assert http.patch(f"{messages_url}/a3/feedback", json={
        "feedback": "retrieval_miss", "note": "旧备注",
    }).status_code == 200
    before = http.get(messages_url).json()
    suffix = "/regenerate/stream" if stream else "/regenerate"
    options = {"useRerank": stream, "docIds": [doc_id], "sourceTypes": ["markdown"]}

    response = http.post(f"{messages_url}/a3{suffix}", json=options)
    assert response.status_code == 200
    if stream:
        events = _parse_sse_events(response.text)
        assert [name for name, _ in events] == [
            "stage", "trace_step", "trace_step", "trace_step", "stage",
            "delta", "delta", "trace_step", "done",
        ]
        message = events[-1][1]
    else:
        message = response.json()

    assert message["id"] == "a3"
    assert message["createdAt"] == STAMP
    assert message["content"] == llm.chat_reply
    assert message["citations"][0]["docId"] == doc_id
    assert message["feedback"] is message["feedbackNote"] is None
    assert message["trace"][2]["status"] == ("ok" if stream else "skipped")
    assert len(reranker.calls) == int(stream)
    assert len(llm.chat_calls) == 1
    prompt = llm.chat_calls[0]
    assert [item["content"] for item in prompt[1:-1]] == [
        "之前的提问", "之前的有效回答", "没有证据的提问",
    ]
    assert prompt[-1]["content"].endswith(f"问题：{QUESTION}")
    assert http.get(messages_url).json() == [*before[:5], message, *before[6:]]
    assert http.get("/api/conversations").json()[0]["updatedAt"] > STAMP

    other_id = _conversation(http, [kb_id])
    assert http.post(f"{messages_url}/u3{suffix}").status_code == 400
    assert http.post(f"{messages_url}/missing{suffix}").status_code == 404
    assert http.post(f"/api/conversations/{other_id}/messages/a3{suffix}").status_code == 404

    filtered = http.post(f"{messages_url}/a3{suffix}", json={"pathPrefix": "missing/"})
    assert filtered.status_code == 200
    refusal = _parse_sse_events(filtered.text)[-1][1] if stream else filtered.json()
    assert refusal["id"] == "a3"
    assert refusal["insufficientEvidence"] is True
    assert refusal["citations"] == []
    assert len(llm.chat_calls) == 1


def test_regenerate_stream_disconnect_preserves_original_message(client, monkeypatch):
    http, llm = client
    kb_id = _kb(http, "制度")
    _upload_policy(http, kb_id)
    conv_id = _conversation(http, [kb_id])
    _seed_messages(http, conv_id, [("u", "user", QUESTION, 0), ("a", "assistant", "旧回答", 0)])
    url = f"/api/conversations/{conv_id}/messages"
    http.patch(f"{url}/a/feedback", json={"feedback": "helpful", "note": "保留"})
    before = http.get(url).json()

    async def disconnect_during_generation():
        waiting, closed = asyncio.Event(), asyncio.Event()
        sent = []

        async def model_stream(_messages):
            try:
                yield "未写完的重答"
                waiting.set()
                await asyncio.Future()
            finally:
                closed.set()

        async def receive():
            if not sent:
                return {"type": "http.request", "body": b"{}"}
            await waiting.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        monkeypatch.setattr(llm, "chat_stream", model_stream)
        scope = {
            "type": "http", "asgi": {"spec_version": "2.4"}, "method": "POST",
            "path": f"{url}/a/regenerate/stream",
            "headers": [(b"content-type", b"application/json")], "query_string": b"",
        }
        await asyncio.wait_for(http.app(scope, receive, send), timeout=2)
        assert closed.is_set()
        assert any(b"event: delta" in message.get("body", b"") for message in sent)
        assert not any(b"event: done" in message.get("body", b"") for message in sent)

    asyncio.run(disconnect_during_generation())
    assert http.get(url).json() == before
    assert http.get("/api/conversations").json()[0]["updatedAt"] == STAMP


def test_message_feedback_set_change_and_clear(client):
    http, _ = client
    conv_id = _conversation(http, [_kb(http, "制度")])
    _seed_messages(http, conv_id, [("u", "user", QUESTION, 0), ("a", "assistant", "回答", 0)])
    url = f"/api/conversations/{conv_id}/messages"
    assert http.patch(f"{url}/u/feedback", json={"feedback": "helpful"}).status_code == 400
    assert http.patch(f"{url}/missing/feedback", json={"feedback": "helpful"}).status_code == 404
    for feedback, note in [("helpful", "准确"), ("retrieval_miss", "引用不符"), (None, "忽略")]:
        response = http.patch(f"{url}/a/feedback", json={"feedback": feedback, "note": note})
        assert response.status_code == 200
        message = response.json()
        assert message["feedback"] == feedback
        assert message["feedbackNote"] == (note if feedback else None)
        assert http.get(url).json()[-1] == message
    assert http.patch(f"{url}/a/feedback", json={"feedback": "other"}).status_code == 422
    assert http.patch(f"{url}/a/feedback", json={"note": "x" * 501}).status_code == 422


def test_feedback_export_filters_and_loads_in_eval(client, tmp_path):
    http, _ = client
    kb_id, other_kb_id = _kb(http, "制度"), _kb(http, "其他")
    _upload_policy(http, kb_id)
    conv_id = _conversation(http, [kb_id, other_kb_id])
    other_conv_id = _conversation(http, [other_kb_id])
    url = f"/api/conversations/{conv_id}/messages"
    response = http.post(url, json={"question": QUESTION})
    assert response.status_code == 200
    answer = response.json()
    assert http.patch(f"{url}/{answer['id']}/feedback", json={
        "feedback": "retrieval_miss", "note": "应检查引用",
    }).status_code == 200

    _seed_messages(http, other_conv_id, [
        ("u", "user", "另一知识库的问题", 0),
        ("a", "assistant", "无引用回答", 1),
        ("orphan", "assistant", "没有紧邻的用户提问", 1),
    ])
    for msg_id in ("a", "orphan"):
        assert http.patch(f"/api/conversations/{other_conv_id}/messages/{msg_id}/feedback", json={
            "feedback": "helpful",
        }).status_code == 200

    export_url = "/api/feedback/eval-dataset"
    response = http.get(export_url)
    assert response.status_code == 200
    assert response.headers["content-disposition"].startswith(
        'attachment; filename="feedback-eval-dataset.json"'
    )
    path = tmp_path / "feedback-eval-dataset.json"
    path.write_bytes(response.content)
    citation = answer["citations"][0]
    assert load_dataset(path) == [{
        "id": "fb01", "query": QUESTION, "expectedDoc": "policy",
        "expectedSnippets": [citation["highlight"] or citation["quote"][:200]],
        "expectRefusal": False, "category": "feedback", "feedback": "retrieval_miss",
        "note": "应检查引用", "conversationId": conv_id, "messageId": answer["id"],
    }]
    helpful = http.get(export_url, params={"feedback": "helpful", "kbId": other_kb_id}).json()
    assert [(row["query"], row["messageId"], row["expectedDoc"], row["expectedSnippets"])
            for row in helpful] == [("另一知识库的问题", "a", None, [])]
    assert http.get(export_url, params={"feedback": "all", "kbId": kb_id}).json() == response.json()
    assert [row["messageId"] for row in http.get(
        export_url, params={"feedback": "all", "kbId": other_kb_id}
    ).json()] == ["a", answer["id"]]
    empty = http.get(export_url, params={"feedback": "helpful", "kbId": kb_id})
    path.write_bytes(empty.content)
    assert load_dataset(path) == []
    assert http.get(export_url, params={"feedback": "other"}).status_code == 422

    with http.app.state.db.connect() as conn:
        conn.execute(
            """
            UPDATE messages
            SET citations_json = json_set(citations_json, '$[0].highlight', NULL, '$[0].quote', ?)
            WHERE id = ?
            """,
            ("节选" * 110, answer["id"]),
        )
    assert http.get(export_url).json()[0]["expectedSnippets"] == ["节选" * 100]
