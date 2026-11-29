from __future__ import annotations

import asyncio
from threading import Event
from time import monotonic, sleep

import pytest
from myrag.llm import LLMRequestError

CONTENT = "加班餐补为每晚 50 元。".encode()


def create_kb(http, name):
    response = http.post("/api/knowledge-bases", json={"name": name})
    assert response.status_code == 201
    return response.json()["id"]


def upload(http, kb_id, filename="policy.txt"):
    return http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": (filename, CONTENT, "text/plain")},
    )


def search(http, *kb_ids):
    response = http.post("/api/search", json={"kbIds": list(kb_ids), "query": "加班餐补"})
    assert response.status_code == 200
    return response.json()


def wait_for_task(http, task_id):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        response = http.get(f"/api/tasks/{task_id}")
        assert response.status_code == 200
        task = response.json()
        if task["status"] in ("COMPLETED", "FAILED"):
            return task
        sleep(0.01)
    pytest.fail(f"任务 {task_id} 未在时限内结束")


@pytest.mark.parametrize("keyword_only", [False, True])
def test_switch_embedding_model_marks_documents_stale(client, keyword_only):
    http, _ = client
    if keyword_only:
        assert http.put("/api/settings", json={"embeddingModel": ""}).status_code == 200
    kb_id = create_kb(http, "手册")
    doc = upload(http, kb_id).json()
    assert doc["status"] == "READY"
    assert search(http, kb_id)["mode"] == ("keyword" if keyword_only else "hybrid")
    assert http.get("/api/status").json()["staleDocumentCount"] == 0

    assert http.put("/api/settings", json={"embeddingModel": "new-embed"}).status_code == 200
    assert http.get(f"/api/documents/{doc['id']}").json()["status"] == "STALE"
    assert http.get("/api/status").json()["staleDocumentCount"] == 1
    result = search(http, kb_id)
    assert result["mode"] == "keyword"
    (hit,) = result["candidates"]
    assert hit["docId"] == doc["id"]
    assert hit["keywordScore"] is not None
    assert hit["vectorScore"] is None


def test_file_hash_deduplicates_per_kb_and_allows_retry(client):
    http, llm = client
    first_kb = create_kb(http, "手册")
    second_kb = create_kb(http, "备份")
    original = upload(http, first_kb)
    assert original.status_code == 201
    duplicate = upload(http, first_kb, "renamed.txt")
    assert duplicate.status_code == 409
    assert duplicate.json() == {"detail": "知识库中已存在相同内容文档「policy」"}
    assert len(llm.embed_calls) == 1
    assert upload(http, second_kb).status_code == 201

    assert http.delete(f"/api/documents/{original.json()['id']}").status_code == 204
    llm.embedding_enabled = False
    assert upload(http, first_kb).json()["status"] == "FAILED"
    llm.embedding_enabled = True
    assert upload(http, first_kb).json()["status"] == "READY"


def test_batch_upload_accepts_before_embedding_and_tracks_each_file(client, monkeypatch):
    http, llm = client
    kb_id = create_kb(http, "批量导入")
    entered, release = Event(), Event()
    embed = llm.embed

    async def gated_embed(texts):
        if "向量失败" in texts[0]:
            raise LLMRequestError("向量请求失败")
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return await embed(texts)

    monkeypatch.setattr(llm, "embed", gated_embed)
    try:
        response = http.post(
            f"/api/knowledge-bases/{kb_id}/documents/batch",
            files=[
                ("files", ("policy.txt", CONTENT, "text/plain")),
                ("files", ("copy.txt", CONTENT, "text/plain")),
                ("files", ("invalid.exe", b"unsupported", "application/octet-stream")),
                ("files", ("embedding.txt", "向量失败".encode(), "text/plain")),
                ("files", ("last.txt", b"Last file.", "text/plain")),
            ],
        )
        assert response.status_code == 202
        pending = response.json()
        assert (pending["kind"], pending["status"], pending["total"], pending["completed"]) == (
            "batch_upload",
            "PENDING",
            5,
            0,
        )
        task_id = pending["id"]
        assert entered.wait(5)
        running = http.get(f"/api/tasks/{task_id}").json()
        assert running["status"] == running["items"][0]["status"] == "RUNNING"
        assert running["completed"] == 0
    finally:
        release.set()

    task = wait_for_task(http, task_id)
    assert task["status"] == "COMPLETED"
    assert (task["completed"], task["succeeded"], task["skipped"], task["failed"]) == (5, 2, 1, 2)
    first, duplicate, invalid, embedding, last = task["items"]
    assert first["status"] == last["status"] == "READY"
    assert first["docId"] and last["docId"]
    assert duplicate["status"] == "SKIPPED"
    assert duplicate["errorMessage"] == "知识库中已存在相同内容文档「policy」"
    assert invalid["status"] == embedding["status"] == "FAILED"
    assert invalid["errorMessage"]
    assert invalid["docId"] is None
    assert embedding["errorMessage"] == "向量请求失败"
    assert http.get(f"/api/documents/{embedding['docId']}").json()["status"] == "FAILED"
    assert len(llm.embed_calls) == 2
    assert http.get("/api/tasks").json() == [task]
    assert http.get("/api/tasks/missing").status_code == 404


def test_async_reindex_restores_ready_and_hybrid_search(client, monkeypatch):
    http, llm = client
    first_kb = create_kb(http, "手册")
    second_kb = create_kb(http, "备份")
    first = upload(http, first_kb).json()
    second = upload(http, second_kb).json()
    old_hit = search(http, first_kb)["candidates"][0]
    assert old_hit["vectorScore"] is not None
    assert http.put("/api/settings", json={"embeddingModel": "new-embed"}).status_code == 200
    assert http.get("/api/status").json()["staleDocumentCount"] == 2
    assert search(http, first_kb)["mode"] == "keyword"

    entered, release = Event(), Event()
    embed = llm.embed

    async def gated_embed(texts):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return await embed(texts)

    with monkeypatch.context() as blocked:
        blocked.setattr(llm, "embed", gated_embed)
        try:
            response = http.post("/api/tasks/reindex", json={"staleOnly": True, "kbId": first_kb})
            assert response.status_code == 202
            pending = response.json()
            assert pending["kind"] == "reindex_stale"
            assert pending["kbId"] == first_kb
            assert pending["total"] == 1
            assert entered.wait(5)
            assert http.get(f"/api/documents/{first['id']}").json()["status"] == "INDEXING"
        finally:
            release.set()
        scoped = wait_for_task(http, pending["id"])
    assert scoped["status"] == "COMPLETED"
    assert scoped["succeeded"] == 1 and scoped["items"][0]["docId"] == first["id"]
    assert http.get(f"/api/documents/{first['id']}").json()["status"] == "READY"
    assert http.get(f"/api/documents/{second['id']}").json()["status"] == "STALE"
    assert http.get("/api/status").json()["staleDocumentCount"] == 1
    hybrid = search(http, first_kb)
    assert hybrid["mode"] == "hybrid"
    (new_hit,) = hybrid["candidates"]
    assert new_hit["chunkId"] != old_hit["chunkId"]
    assert new_hit["vectorScore"] is not None

    response = http.post("/api/tasks/reindex", json={"staleOnly": True})
    assert response.status_code == 202
    global_task = wait_for_task(http, response.json()["id"])
    assert global_task["succeeded"] == 1 and global_task["items"][0]["docId"] == second["id"]
    assert http.get("/api/status").json()["staleDocumentCount"] == 0
    assert search(http, second_kb)["mode"] == "hybrid"

    response = http.post("/api/tasks/reindex", json={"kbId": first_kb})
    assert response.status_code == 202
    full = wait_for_task(http, response.json()["id"])
    assert full["kind"] == "reindex_kb" and full["succeeded"] == 1
    assert search(http, first_kb)["candidates"][0]["chunkId"] != new_hit["chunkId"]
    assert [task["id"] for task in http.get("/api/tasks").json()] == [
        full["id"],
        global_task["id"],
        scoped["id"],
    ]
    assert http.post("/api/tasks/reindex", json={"kbId": "missing"}).status_code == 404
