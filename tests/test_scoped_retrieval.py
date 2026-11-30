from __future__ import annotations

from unittest.mock import patch

import pytest
from mcp.types import LATEST_PROTOCOL_VERSION
from myrag import retrieval
from myrag.db import SCHEMA_SQL, Database
from myrag.ingestion import normalize_tags, row_to_document

from tests.test_chat_api import _parse_sse_events

QUERY = "error_code"


@pytest.fixture
def corpus(rerank_client):
    http, _, _ = rerank_client

    def create_kb(name):
        res = http.post("/api/knowledge-bases", json={"name": name})
        assert res.status_code == 201
        return res.json()["id"]

    kb_id, outside_kb = create_kb("Main"), create_kb("Outside")

    def create_doc(kb, name, path, tags):
        response = http.post(
            f"/api/knowledge-bases/{kb}/documents",
            files={"file": (name, f"{QUERY} reference for {name}.", "text/plain")},
        )
        assert response.status_code == 201, response.text
        doc = response.json()
        assert doc["tags"] == []
        with http.app.state.db.connect() as conn:
            conn.execute(
                "UPDATE documents SET source_rel_path = ? WHERE id = ?", (path, doc["id"])
            )
        result = http.patch(f'/api/documents/{doc["id"]}', json={"tags": tags})
        assert result.status_code == 200, result.text
        return doc["id"]

    guide = create_doc(kb_id, "guide.md", "docs/a_b%/nested/guide.md", ["Ops", "Équipe"])
    plain = create_doc(kb_id, "plain.txt", "docs/axbX/plain.txt", ["Guide"])
    sibling = create_doc(kb_id, "sibling.md", "docs/a_b%-more/sibling.md", ["ops"])
    outside = create_doc(outside_kb, "outside.md", "docs/a_b%/outside.md", ["Ops"])
    return kb_id, guide, plain, sibling, outside


def test_legacy_tags_migration_is_idempotent(tmp_path):
    db = Database(tmp_path / "legacy.db")
    old_schema = SCHEMA_SQL.replace("    tags_json TEXT NOT NULL DEFAULT '[]',\n", "")
    with db.connect() as conn:
        conn.executescript(old_schema)
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) "
            "VALUES ('kb', 'Guide', 'now', 'now')"
        )
        conn.execute(
            "INSERT INTO documents (id, kb_id, title, source_type, content_hash, status, "
            "created_at, updated_at) VALUES ('doc', 'kb', 'Guide', 'txt', 'hash', 'READY', "
            "'now', 'now')"
        )
        old_columns = conn.execute("PRAGMA table_info(documents)").fetchall()
        assert "tags_json" not in {row["name"] for row in old_columns}
        assert row_to_document(conn.execute("SELECT * FROM documents").fetchone()).tags == []

    db.init_schema()
    db.init_schema()
    with db.connect() as conn:
        columns = conn.execute("PRAGMA table_info(documents)").fetchall()
        (column,) = [row for row in columns if row["name"] == "tags_json"]
        assert (column["type"], column["notnull"], column["dflt_value"]) == ("TEXT", 1, "'[]'")
        row = conn.execute("SELECT * FROM documents").fetchone()
        assert (row["title"], row["tags_json"]) == ("Guide", "[]")


def test_update_and_list_document_tags(rerank_client, corpus):
    http, _, _ = rerank_client
    kb_id, guide, plain, sibling, _ = corpus
    doc_url = f"/api/documents/{guide}"
    list_url = f"/api/knowledge-bases/{kb_id}/documents"

    response = http.patch(doc_url, json={"tags": [" Ops ", "", "oPS", "Équipe", "éQUIPE", " "]})
    assert response.status_code == 200
    assert response.json()["tags"] == ["Ops", "Équipe"]

    for invalid in (["x" * 41], [str(i) for i in range(21)]):
        assert http.patch(doc_url, json={"tags": invalid}).status_code == 422
    assert http.get(doc_url).json()["tags"] == ["Ops", "Équipe"]
    assert http.patch("/api/documents/missing", json={"tags": ["Ops"]}).status_code == 404
    with pytest.raises(ValueError, match="20"):
        normalize_tags([str(i) for i in range(21)])
    at_limit = ["x" * 40, *[str(i) for i in range(19)]]
    assert http.patch(f"/api/documents/{plain}", json={"tags": at_limit}).json()["tags"] == at_limit

    def listed(**params):
        result = http.get(list_url, params=params)
        assert result.status_code == 200
        return {doc["id"] for doc in result.json()}

    assert listed(tag="oPS") == {guide, sibling}
    assert listed(tag="ÉQUIPE", source_type="markdown", path_prefix=r"docs\a_b%") == {guide}
    assert listed(tag="op") == set()
    assert http.patch(doc_url, json={"tags": []}).json()["tags"] == []
    assert listed(tag="ops") == {sibling}

    with http.app.state.db.connect() as conn:
        conn.execute("UPDATE documents SET tags_json = 'broken' WHERE id = ?", (sibling,))
    assert http.get(f"/api/documents/{sibling}").json()["tags"] == []
    assert listed(tag="ops") == set()
    assert listed() == {guide, plain, sibling}


def test_search_scope_and_cache_reuse(rerank_client, corpus, monkeypatch):
    http, llm, reranker = rerank_client
    kb_id, guide, plain, sibling, outside = corpus
    body = {"kbIds": [kb_id, kb_id], "query": QUERY, "useRerank": False}

    def search(**scope):
        res = http.post("/api/search", json={**body, **scope})
        assert res.status_code == 200, res.text
        return res.json()

    cases = (
        ({}, {guide, plain, sibling}),
        ({"docIds": [], "sourceTypes": [], "pathPrefix": "", "tags": []}, {guide, plain, sibling}),
        ({"docIds": [plain, outside]}, {plain}),
        ({"sourceTypes": ["txt"]}, {plain}),
        ({"pathPrefix": r".\docs\a_b%"}, {guide}),
        ({"tags": ["éQUIPE", "GUIDE"]}, {guide, plain}),
        ({"tags": ["OPS"]}, {guide, sibling}),
        (
            {
                "docIds": [guide, plain, outside],
                "sourceTypes": ["markdown"],
                "pathPrefix": "docs/a_b%",
                "tags": ["oPs", "Guide"],
                "expandAdjacent": True,
            },
            {guide},
        ),
    )
    with (
        patch.object(retrieval, "_load_embeddings", wraps=retrieval._load_embeddings) as load,
        patch.object(retrieval, "_allowed_documents", wraps=retrieval._allowed_documents) as scope,
    ):
        for filters, expected in cases:
            result = search(**filters)
            assert {hit["docId"] for hit in result["candidates"]} == expected
            assert all(
                hit["vectorScore"] is not None and hit["keywordScore"] is not None
                for hit in result["candidates"]
            )
        assert scope.call_count == len(cases) - 2
        assert {hit["docId"] for hit in search(docIds=[plain], mode="vector")["candidates"]} == {
            plain
        }
        assert {hit["docId"] for hit in search(docIds=[sibling], mode="keyword")["candidates"]} == {
            sibling
        }
        assert http.patch(f"/api/documents/{guide}", json={"tags": ["New"]}).status_code == 200
        assert {hit["docId"] for hit in search(tags=["new"])["candidates"]} == {guide}
        load.assert_called_once()

    def unexpected_fts(*args, **kwargs):
        pytest.fail("FTS must be skipped for an empty document scope")

    monkeypatch.setattr(retrieval, "_keyword_matches", unexpected_fts)
    llm.embed_calls.clear()
    reranker.calls.clear()
    empty = search(docIds=[guide, outside], sourceTypes=["txt"], useRerank=True)
    assert empty["candidates"] == []
    assert empty["keywordHits"] == empty["vectorHits"] == 0
    assert not llm.embed_calls
    assert not reranker.calls


def test_scoped_vector_top_n_is_selected_after_filtering(rerank_client, corpus):
    http, _, _ = rerank_client
    kb_id, guide, plain, _, _ = corpus
    with http.app.state.db.connect() as conn:
        # 21 equally scored out-of-scope chunks sort ahead of this document's chunk.
        for index in range(21):
            conn.execute(
                """
                INSERT INTO chunks (
                    id, doc_id, kb_id, chunk_index, text, locator_json, embedding,
                    embedding_dim, embedding_model
                )
                SELECT ?, doc_id, kb_id, ?, text, locator_json, embedding,
                       embedding_dim, embedding_model
                FROM chunks WHERE doc_id = ? AND embedding IS NOT NULL LIMIT 1
                """,
                (f"!decoy-{index:02d}", index + 100, plain),
            )
    body = {"kbIds": [kb_id], "query": QUERY, "mode": "vector", "useRerank": False}
    unscoped = http.post("/api/search", json=body).json()
    assert unscoped["vectorHits"] == 20
    assert guide not in {hit["docId"] for hit in unscoped["candidates"]}
    scoped = http.post("/api/search", json={**body, "docIds": [guide]}).json()
    (candidate,) = scoped["candidates"]
    assert candidate["docId"] == guide


@pytest.mark.parametrize("stream", [False, True])
def test_ask_uses_only_scoped_evidence(rerank_client, corpus, stream):
    http, llm, reranker = rerank_client
    kb_id, guide, plain, sibling, outside = corpus
    conversation = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()
    url = f'/api/conversations/{conversation["id"]}/messages'
    if stream:
        url += "/stream"
    for filters, expected, title in (
        ({"docIds": [guide, outside]}, guide, "guide.md"),
        ({"sourceTypes": ["txt"]}, plain, "plain.txt"),
        ({"pathPrefix": "docs/a_b%/"}, guide, "guide.md"),
        ({"tags": ["ÉQUIPE"]}, guide, "guide.md"),
        (
            {
                "docIds": [guide, plain, sibling, outside],
                "sourceTypes": ["markdown"],
                "pathPrefix": "docs/a_b%/",
                "tags": ["ops"],
            },
            guide,
            "guide.md",
        ),
    ):
        response = http.post(url, json={"question": QUERY, **filters})
        assert response.status_code == 200, response.text
        if stream:
            events = _parse_sse_events(response.text)
            (message,) = [data for event, data in events if event == "done"]
        else:
            message = response.json()
        (citation,) = message["citations"]
        assert citation["docId"] == expected
        (_, rerank_docs, _) = reranker.calls[-1]
        (reranked,) = rerank_docs
        assert title in reranked
        prompt = str(llm.chat_calls[-1])
        assert title in prompt
        assert all(
            name not in prompt
            for name in ("guide.md", "plain.txt", "sibling.md", "outside.md")
            if name != title
        )


def test_mcp_search_uses_document_scope(rerank_client, corpus):
    http, _, _ = rerank_client
    kb_id, guide, plain, sibling, outside = corpus
    response = http.post(
        "http://127.0.0.1:8000/mcp",
        headers={
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": LATEST_PROTOCOL_VERSION,
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "search_knowledge_base",
                "arguments": {
                    "kb_ids": [kb_id],
                    "query": QUERY,
                    "doc_ids": [guide, plain, sibling, outside],
                    "source_types": ["markdown"],
                    "path_prefix": "docs/a_b%",
                    "tags": ["éQUIPE"],
                },
            },
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert not result.get("isError"), result
    (candidate,) = result["structuredContent"]["candidates"]
    assert candidate["docId"] == guide
