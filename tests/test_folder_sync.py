from __future__ import annotations

import asyncio
import sqlite3
import sys
from threading import Event

import pytest
from myrag import ingestion
from myrag.db import SCHEMA_SQL, Database

from tests.test_tasks_and_stale import wait_for_task

KB_URL = "/api/knowledge-bases"


def create_kb(http, root=None):
    response = http.post(KB_URL, json={"name": "目录资料", "syncDir": str(root) if root else None})
    assert response.status_code == 201
    return f"{KB_URL}/{response.json()['id']}"


def documents(http, kb_url):
    response = http.get(f"{kb_url}/documents")
    assert response.status_code == 200
    return {doc["sourceRelPath"]: doc for doc in response.json()}


def sync(http, kb_url):
    response = http.post(f"{kb_url}/sync")
    assert response.status_code == 200
    return response.json()


def counts(result):
    return tuple(result[field] for field in ("added", "updated", "deleted", "unchanged", "failed"))


def search(http, kb_id, query, mode="keyword"):
    response = http.post("/api/search", json={"kbIds": [kb_id], "query": query, "mode": mode})
    assert response.status_code == 200
    return response.json()["candidates"]


def test_folder_columns_migrate_existing_database(tmp_path):
    path = tmp_path / "legacy.db"
    legacy_schema = SCHEMA_SQL.replace("    sync_dir TEXT,\n", "").replace(
        "    source_rel_path TEXT,\n", ""
    )
    with sqlite3.connect(path) as conn:
        conn.executescript(legacy_schema)
        conn.execute("INSERT INTO knowledge_bases VALUES ('kb', '原知识库', '', 'now', 'now')")
        conn.execute(
            "INSERT INTO documents (id, kb_id, title, source_type, content_hash, status, "
            "created_at, updated_at) VALUES ('doc', 'kb', '原文档', 'txt', 'hash', 'READY', "
            "'now', 'now')"
        )
    db = Database(path)
    db.init_schema()
    db.init_schema()
    with db.connect() as conn:
        assert tuple(conn.execute("SELECT name, sync_dir FROM knowledge_bases").fetchone()) == (
            "原知识库",
            None,
        )
        assert tuple(conn.execute("SELECT title, source_rel_path FROM documents").fetchone()) == (
            "原文档",
            None,
        )
        assert [
            row["name"] for row in conn.execute("PRAGMA index_info(idx_documents_kb_rel_path)")
        ] == ["kb_id", "source_rel_path"]


def test_create_update_clear_and_validate_sync_dir(client, tmp_path):
    http, _ = client
    other = tmp_path / "other"
    other.mkdir()
    missing = tmp_path / "missing"
    invalid = tmp_path / "file.txt"
    invalid.touch()
    for path in (missing, invalid):
        response = http.post(KB_URL, json={"name": "无效", "syncDir": str(path)})
        assert response.status_code == 400
        assert response.json()["detail"] == "同步目录不存在或不是有效文件夹"

    kb_url = create_kb(http, tmp_path)
    assert http.get(kb_url).json()["syncDir"] == str(tmp_path.resolve())
    assert http.patch(kb_url, json={"name": "新名称"}).json()["syncDir"] == str(tmp_path.resolve())
    assert http.patch(kb_url, json={"syncDir": str(invalid)}).status_code == 400
    assert http.patch(kb_url, json={"syncDir": f"  {other}  "}).json()["syncDir"] == str(
        other.resolve()
    )
    assert http.patch(kb_url, json={"syncDir": None}).json()["syncDir"] is None
    assert http.patch(kb_url, json={"syncDir": str(other)}).status_code == 200
    other.rmdir()
    for suffix in ("sync", "sync/async"):
        assert http.post(f"{kb_url}/{suffix}").status_code == 400
        assert http.post(f"{KB_URL}/missing/{suffix}").status_code == 404
    assert http.patch(kb_url, json={"syncDir": " "}).json()["syncDir"] is None
    assert http.post(f"{kb_url}/sync/async").status_code == 400
    assert http.get(KB_URL).json()[0]["syncDir"] is None


def test_recursive_import_and_unchanged_skip_embedding(client, tmp_path, monkeypatch):
    http, llm = client
    root = tmp_path / "source"
    (root / "notes").mkdir(parents=True)
    (root / ".hidden").mkdir()
    (root / "notes" / "arch.md").write_text("# 架构\n\n部署流程说明。", encoding="utf-8")
    (root / "readme.TXT").write_text("报销单据说明。", encoding="utf-8")
    (root / ".hidden" / "private.txt").write_text("hidden dir", encoding="utf-8")
    (root / ".private.md").write_text("hidden file", encoding="utf-8")
    (root / "tool.bin").write_bytes(b"binary")
    kb_url = create_kb(http, root)

    first = sync(http, kb_url)
    assert first["syncDir"] == str(root.resolve())
    assert counts(first) == (2, 0, 0, 0, 0)
    assert first["errors"] == []
    original = documents(http, kb_url)
    assert set(original) == {"notes/arch.md", "readme.TXT"}
    assert all(doc["status"] == "READY" for doc in original.values())
    assert len(llm.embed_calls) == 2

    def unexpected_invalidation(*_):
        pytest.fail("无变更同步使向量缓存失效")

    monkeypatch.setattr(http.app.state.vector_cache, "invalidate", unexpected_invalidation)
    assert counts(sync(http, kb_url)) == (0, 0, 0, 2, 0)
    assert len(llm.embed_calls) == 2
    assert documents(http, kb_url) == original


def test_mixed_sync_replaces_fts_and_invalidates_only_affected_cache(client, tmp_path, monkeypatch):
    http, llm = client
    root = tmp_path / "source"
    root.mkdir()
    edited = root / "edit.md"
    removed = root / "remove.txt"
    edited.write_text("加班餐补 oldmeal", encoding="utf-8")
    removed.write_text("年假 oldvacation", encoding="utf-8")
    (root / "keep.txt").write_text("报销 keepreceipt", encoding="utf-8")
    kb_url = create_kb(http, root)
    kb_id = kb_url.rsplit("/", 1)[-1]
    assert counts(sync(http, kb_url)) == (3, 0, 0, 0, 0)
    before = documents(http, kb_url)
    removed_id = before["remove.txt"]["id"]
    assert search(http, kb_id, "oldmeal")
    assert search(http, kb_id, "年假", mode="vector")[0]["docId"] == removed_id
    with http.app.state.db.connect() as conn:
        old_paths = dict(
            conn.execute("SELECT id, file_path FROM documents WHERE kb_id = ?", (kb_id,))
        )
    files_dir = http.app.state.settings.files_dir
    invalidated = []
    invalidate = http.app.state.vector_cache.invalidate

    def track_invalidation(affected_kb_id):
        invalidated.append(affected_kb_id)
        invalidate(affected_kb_id)

    monkeypatch.setattr(http.app.state.vector_cache, "invalidate", track_invalidation)
    before_calls = len(llm.embed_calls)
    edited.write_text("部署 newdeploy", encoding="utf-8")
    removed.unlink()
    (root / "new.txt").write_text("报修 newrepair", encoding="utf-8")
    assert counts(sync(http, kb_url)) == (1, 1, 1, 1, 0)
    assert len(llm.embed_calls) == before_calls + 2
    assert invalidated and set(invalidated) == {kb_id}

    after = documents(http, kb_url)
    edited_id = before["edit.md"]["id"]
    assert after["edit.md"]["id"] == edited_id
    assert after["keep.txt"] == before["keep.txt"]
    assert "remove.txt" not in after
    assert http.get(f"/api/documents/{removed_id}").status_code == 404
    assert not (files_dir / old_paths[removed_id]).exists()
    assert not (files_dir / old_paths[edited_id]).exists()
    assert not search(http, kb_id, "oldmeal")
    assert not search(http, kb_id, "oldvacation")
    assert search(http, kb_id, "newdeploy")[0]["docId"] == edited_id
    assert search(http, kb_id, "newrepair")[0]["docId"] == after["new.txt"]["id"]
    hits = search(http, kb_id, "年假", mode="vector")
    assert {hit["docId"] for hit in hits}.isdisjoint({removed_id})
    assert search(http, kb_id, "部署", mode="vector")[0]["docId"] == edited_id


def test_async_folder_sync_returns_before_scan_and_tracks_progress(client, tmp_path, monkeypatch):
    http, llm = client
    root = tmp_path / "source"
    root.mkdir()
    (root / "notes.txt").write_text("报销说明。", encoding="utf-8")
    kb_url = create_kb(http, root)
    scan_entered, scan_release = Event(), Event()
    entered, release = Event(), Event()
    plan = ingestion._plan_folder_sync
    embed = llm.embed

    def gated_plan(*args):
        scan_entered.set()
        assert scan_release.wait(5)
        return plan(*args)

    async def gated_embed(texts):
        entered.set()
        assert await asyncio.to_thread(release.wait, 5)
        return await embed(texts)

    monkeypatch.setattr(ingestion, "_plan_folder_sync", gated_plan)
    monkeypatch.setattr(llm, "embed", gated_embed)
    try:
        response = http.post(f"{kb_url}/sync/async")
        assert response.status_code == 202
        queued = response.json()
        assert queued["kind"] == "sync_folder"
        assert queued["status"] == "PENDING"
        assert scan_entered.wait(5)
        scanning = http.get(f"/api/tasks/{queued['id']}").json()
        assert (scanning["status"], scanning["total"]) == ("RUNNING", 0)
        scan_release.set()
        assert entered.wait(5)
        running = http.get(f"/api/tasks/{queued['id']}").json()
        assert running["total"] == 1
        assert running["status"] == running["items"][0]["status"] == "RUNNING"
    finally:
        scan_release.set()
        release.set()
    task = wait_for_task(http, queued["id"])
    assert task["status"] == "COMPLETED"
    assert (task["completed"], task["succeeded"]) == (1, 1)
    assert documents(http, kb_url)["notes.txt"]["id"] == task["items"][0]["docId"]
    queued = http.post(f"{kb_url}/sync/async").json()
    task = wait_for_task(http, queued["id"])
    assert (task["completed"], task["skipped"], task["failed"]) == (1, 1, 0)
    assert task["items"][0]["status"] == "SKIPPED"
    assert len(llm.embed_calls) == 1


def test_failed_file_is_retried_and_duplicates_are_reported(client, tmp_path):
    http, llm = client
    root = tmp_path / "source"
    root.mkdir()
    original = root / "original.txt"
    original.write_text("部署 duplicatecontent", encoding="utf-8")
    kb_url = create_kb(http, root)
    assert counts(sync(http, kb_url)) == (1, 0, 0, 0, 0)
    original_id = documents(http, kb_url)["original.txt"]["id"]
    (root / "copy.txt").write_bytes(original.read_bytes())
    assert counts(sync(http, kb_url)) == (0, 0, 0, 1, 1)
    assert len(llm.embed_calls) == 1
    (root / "copy.txt").unlink()
    original.write_text("", encoding="utf-8")
    failed = sync(http, kb_url)
    assert counts(failed) == (0, 0, 0, 0, 1)
    assert "original.txt" in failed["errors"][0]
    doc = documents(http, kb_url)["original.txt"]
    assert (doc["id"], doc["status"], doc["chunkCount"]) == (original_id, "FAILED", 0)
    assert not search(http, doc["kbId"], "duplicatecontent")
    original.write_text("恢复部署流程。", encoding="utf-8")
    assert counts(sync(http, kb_url)) == (0, 1, 0, 0, 0)
    assert documents(http, kb_url)["original.txt"]["status"] == "READY"


def test_folder_sync_skips_links_outside_root(client, tmp_path):
    http, _ = client
    root = tmp_path / "source"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("outside content", encoding="utf-8")
    try:
        if sys.platform == "win32":
            from _winapi import CreateJunction

            CreateJunction(str(outside), str(root / "linked-dir"))
            CreateJunction(str(root), str(root / "cycle"))
        else:
            (root / "linked.txt").symlink_to(secret)
            (root / "linked-dir").symlink_to(outside, target_is_directory=True)
            (root / "cycle").symlink_to(root, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"当前环境无法创建符号链接: {exc}")
    kb_url = create_kb(http, root)
    assert counts(sync(http, kb_url)) == (0, 0, 0, 0, 0)
    assert documents(http, kb_url) == {}
