from __future__ import annotations

import asyncio
from collections.abc import Sequence

import numpy as np
import pytest
from myrag import retrieval
from myrag.db import Database
from myrag.retrieval import VectorIndexCache, search_chunks

QUERY = "加班餐补"


@pytest.fixture
def vector_loads(monkeypatch):
    loads = []
    load = retrieval._load_embeddings

    def counted(db, kb_id, model, dim):
        loads.append((kb_id, model, dim))
        return load(db, kb_id, model, dim)

    monkeypatch.setattr(retrieval, "_load_embeddings", counted)
    return loads


def create_kb(http, name):
    response = http.post("/api/knowledge-bases", json={"name": name})
    assert response.status_code == 201
    return response.json()["id"]


def upload(http, kb_id, title):
    response = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": (f"{title}.txt", f"{QUERY}每晚 50 元。{title}。".encode(), "text/plain")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def search(http, *kb_ids):
    response = http.post("/api/search", json={"kbIds": list(kb_ids), "query": QUERY})
    assert response.status_code == 200
    return response.json()


def test_cache_hit_matches_uncached_cosine_search(client, monkeypatch, vector_loads):
    http, llm = client
    kb_id = create_kb(http, "手册")
    doc_id = upload(http, kb_id, "补贴")
    state = http.app.state
    with state.db.connect() as conn:
        row = conn.execute(
            "SELECT embedding FROM chunks WHERE doc_id = ? AND chunk_role = 'child'", (doc_id,)
        ).fetchone()
        vector = np.frombuffer(row["embedding"], dtype=np.float32) * 3
        conn.execute(
            "UPDATE chunks SET embedding = ?, embedding_model = NULL "
            "WHERE doc_id = ? AND chunk_role = 'child'",
            (vector.tobytes(), doc_id),
        )

    embed = llm.embed

    async def scaled(texts: Sequence[str]) -> list[list[float]]:
        return [[value * 4 for value in vector] for vector in await embed(texts)]

    monkeypatch.setattr(llm, "embed", scaled)

    async def run():
        args = (state.db, state.settings, llm)
        kwargs = {"kb_ids": [kb_id], "query": QUERY}
        baseline = await search_chunks(*args, **kwargs)
        cold = await search_chunks(*args, **kwargs, vector_cache=state.vector_cache)
        with monkeypatch.context() as warm_query:

            def unexpected_frombuffer(*args, **kwargs):
                pytest.fail("热查询反序列化了向量")

            warm_query.setattr(retrieval.np, "frombuffer", unexpected_frombuffer)
            warm = await search_chunks(*args, **kwargs, vector_cache=state.vector_cache)
        assert warm.candidates == cold.candidates == baseline.candidates
        assert warm.mode == cold.mode == baseline.mode == "hybrid"
        assert warm.candidates[0].vector_score == pytest.approx(1)

    asyncio.run(run())
    assert vector_loads == [(kb_id, "test-embed", 9)] * 2
    for _ in range(2):
        assert state.vector_cache.score(state.db, [kb_id], "test-embed", [1, 0], 0) == (
            "keyword",
            [],
        )
    assert vector_loads[-1] == (kb_id, "test-embed", 2)
    assert len(vector_loads) == 3


@pytest.mark.parametrize(
    "operation",
    ["upload", "web", "delete", "reindex", "reindex_kb", "reindex_missing", "delete_kb"],
)
def test_multi_kb_search_invalidates_only_the_changed_kb(
    client, monkeypatch, vector_loads, operation
):
    http, _ = client
    changed = create_kb(http, "补贴手册")
    unchanged = create_kb(http, "报销手册")
    changed_doc = upload(http, changed, "原文")
    unchanged_doc = upload(http, unchanged, "参考")
    before = search(http, changed, unchanged)
    before_by_doc = {hit["docId"]: hit for hit in before["candidates"]}
    assert set(before_by_doc) == {changed_doc, unchanged_doc}
    assert before["mode"] == "hybrid"
    assert search(http, changed, unchanged) == before
    assert [load[0] for load in vector_loads] == [changed, unchanged]
    vector_loads.clear()

    added = None
    if operation == "upload":
        added = upload(http, changed, "新增")
    elif operation == "web":

        async def fetch(url):
            return f"<html><body><p>{QUERY}网页说明。</p></body></html>".encode(), url

        monkeypatch.setattr("myrag.ingestion.fetch_url_bytes", fetch)
        response = http.post(
            f"/api/knowledge-bases/{changed}/documents/web", json={"url": "https://example.com/"}
        )
        assert response.status_code == 201
        added = response.json()["id"]
    elif operation == "delete":
        assert http.delete(f"/api/documents/{changed_doc}").status_code == 204
    elif operation == "reindex":
        assert http.post(f"/api/documents/{changed_doc}/reindex").status_code == 200
    elif operation in ("reindex_kb", "reindex_missing"):
        if operation == "reindex_missing":
            files = http.app.state.settings.files_dir
            (files / changed / f"{changed_doc}_原文.txt").unlink()
        response = http.post(f"/api/knowledge-bases/{changed}/reindex")
        assert response.status_code == 200
        assert response.json()["failed"] == (operation == "reindex_missing")
    else:
        assert http.delete(f"/api/knowledge-bases/{changed}").status_code == 204

    after = search(http, changed, unchanged)
    assert search(http, changed, unchanged) == after
    assert [load[0] for load in vector_loads] == [changed]
    after_by_doc = {hit["docId"]: hit for hit in after["candidates"]}
    assert after_by_doc[unchanged_doc]["chunkId"] == before_by_doc[unchanged_doc]["chunkId"]
    if added is not None:
        assert set(after_by_doc) == {changed_doc, unchanged_doc, added}
    elif operation in ("reindex", "reindex_kb"):
        assert after_by_doc[changed_doc]["chunkId"] != before_by_doc[changed_doc]["chunkId"]
    else:
        assert set(after_by_doc) == {unchanged_doc}


def test_multi_kb_scores_merge_top_twenty(monkeypatch, tmp_path):
    rng = np.random.default_rng(42)
    snapshots = {}
    for kb_id in ("left", "right"):
        matrix = rng.standard_normal((25, 4), dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = tuple(f"{kb_id}-{index}" for index in range(len(matrix)))
        snapshots[kb_id] = retrieval._VectorSnapshot("test", 4, ids, ids, matrix)
    monkeypatch.setattr(
        retrieval, "_load_embeddings", lambda db, kb_id, model, dim: snapshots[kb_id]
    )
    rows = [
        (chunk_id, float(score))
        for snapshot in snapshots.values()
        for chunk_id, score in zip(snapshot.chunk_ids, snapshot.matrix[:, 0], strict=True)
    ]
    expected = sorted(rows, key=lambda row: -row[1])[:20]
    db = Database(tmp_path / "unused.db")
    assert VectorIndexCache().score(db, list(snapshots), "test", [2, 0, 0, 0], -1) == (
        "hybrid",
        expected,
    )


@pytest.mark.parametrize(
    ("field", "value", "expected_model", "mode"),
    [
        ("embeddingModel", "new-model", "new-model", "keyword"),
        ("embeddingBaseUrl", "https://embedding.example.org/v1", "test-embed", "hybrid"),
        ("embeddingApiKey", "new-key", "test-embed", "hybrid"),
    ],
)
def test_embedding_settings_clear_all_cached_kbs(
    client, monkeypatch, vector_loads, field, value, expected_model, mode
):
    http, _ = client
    populated = create_kb(http, "手册")
    empty = create_kb(http, "空库")
    upload(http, populated, "补贴")
    assert search(http, populated, empty)["mode"] == "hybrid"
    assert search(http, empty)["mode"] == "keyword"
    assert [load[0] for load in vector_loads] == [populated, empty]

    cache = http.app.state.vector_cache
    clear = cache.clear
    clears = []

    def counted_clear():
        clears.append(True)
        clear()

    monkeypatch.setattr(cache, "clear", counted_clear)
    vector_loads.clear()
    assert http.put("/api/settings", json={field: value}).status_code == 200
    assert clears == [True]
    result = search(http, populated, empty)
    assert result["mode"] == mode
    assert search(http, populated, empty) == result
    assert vector_loads == [(populated, expected_model, 9), (empty, expected_model, 9)]
