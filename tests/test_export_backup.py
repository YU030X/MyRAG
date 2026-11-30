from __future__ import annotations

import hashlib
import io
import json
from urllib.parse import unquote
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from fastapi.testclient import TestClient
from myrag import services
from myrag.app import create_app

from tests.conftest import FakeLLMClient

KB_URL = "/api/knowledge-bases"


def _create_kb(http, **fields):
    response = http.post(KB_URL, json={"name": "团队手册", "description": "工作资料", **fields})
    assert response.status_code == 201
    return response.json()["id"]


def _upload(http, kb_id, filename, content):
    response = http.post(f"{KB_URL}/{kb_id}/documents", files={"file": (filename, content)})
    assert response.status_code == 201
    return response.json()


def _import(http, content, name=None):
    return http.post(
        f"{KB_URL}/import",
        files={"file": ("backup.zip", content, "application/zip")},
        data={"name": name} if name is not None else None,
    )


def _zip(entries):
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for path, content in entries.items():
            archive.writestr(path, content)
    return output.getvalue()


def _reindex_and_search(http, kb_id, expected):
    response = http.post(f"{KB_URL}/{kb_id}/reindex")
    assert response.status_code == 200
    result = response.json()
    assert result["succeeded"] == result["total"] == len(expected)
    assert result["failed"] == 0
    assert all(doc["status"] == "READY" for doc in result["documents"])
    assert http.get("/api/status").json()["staleDocumentCount"] == 0
    for query, document_id in expected.items():
        search = http.post("/api/search", json={"kbIds": [kb_id], "query": query})
        assert search.status_code == 200
        assert document_id in {hit["docId"] for hit in search.json()["candidates"]}


def test_export_conversation_markdown(client):
    http, _ = client
    kb_id = _create_kb(http)
    _upload(http, kb_id, "餐补制度.md", "# 补贴\n\n加班餐补标准为每晚 50 元。\n".encode())
    response = http.post("/api/conversations", json={"kbIds": [kb_id], "title": "餐补 / 答疑"})
    assert response.status_code == 201
    conv_id = response.json()["id"]
    url = f"/api/conversations/{conv_id}"
    question = "加班餐补多少？"
    answer = http.post(f"{url}/messages", json={"question": question})
    assert answer.status_code == 200
    citation = answer.json()["citations"][0]

    exported = http.get(f"{url}/export")
    assert exported.status_code == 200
    assert exported.headers["content-type"] == "text/markdown; charset=utf-8"
    assert unquote(exported.headers["content-disposition"]) == (
        "attachment; filename=\"conversation.md\"; filename*=UTF-8''餐补_答疑.md"
    )
    markdown = exported.text
    assert markdown.startswith("# 餐补 / 答疑\n")
    assert "知识库：团队手册" in markdown and "导出时间：" in markdown
    assert "## 第 1 轮" in markdown
    assert markdown.index(question) < markdown.index(answer.json()["content"])
    assert "#### 引用出处" in markdown
    assert "- [1] 餐补制度 · 补贴 · 第 3-3 行" in markdown
    assert (citation["highlight"] or citation["quote"]) in markdown
    assert http.get("/api/conversations/unknown/export").status_code == 404


def test_knowledge_base_backup_round_trip(client, make_settings, tmp_path):
    http, _ = client
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    policy = "# 餐补\n\n加班餐补标准为每晚 50 元。\n".encode()
    leave = "年假可以提前申请。\n".encode()
    (source / "nested" / "补贴.md").write_bytes(policy)
    (source / ".env").write_text("API_KEY=private-env-value", encoding="utf-8")
    kb_id = _create_kb(http, syncDir=str(source))
    sync = http.post(f"{KB_URL}/{kb_id}/sync")
    assert sync.status_code == 200 and sync.json()["added"] == 1
    synced = http.get(f"{KB_URL}/{kb_id}/documents").json()[0]
    assert http.patch(
        f"/api/documents/{synced['id']}", json={"tags": ["福利", "制度"]}
    ).status_code == 200
    _upload(http, kb_id, "年假.txt", leave)
    db = http.app.state.db
    db.save_settings_overrides({
        "llm_api_key": "private-api-key-value",
        "llm_model": "private-app-setting-value",
    })

    assert http.get(f"{KB_URL}/unknown/export").status_code == 404
    response = http.get(f"{KB_URL}/{kb_id}/export")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert unquote(response.headers["content-disposition"]).endswith("团队手册.zip")
    with ZipFile(io.BytesIO(response.content)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["version"] == 1
        assert manifest["exportedAt"]
        assert manifest["knowledgeBase"] == {"name": "团队手册", "description": "工作资料"}
        entries = {item["title"]: item for item in manifest["documents"]}
        assert set(entries) == {"补贴", "年假"}
        assert entries["补贴"]["sourceRelPath"] == "nested/补贴.md"
        assert entries["补贴"]["tags"] == ["福利", "制度"]
        assert entries["补贴"]["contentHash"] == hashlib.sha256(policy).hexdigest()
        assert set(archive.namelist()) == {"manifest.json"} | {
            item["archivePath"] for item in entries.values()
        }
        assert archive.read(entries["补贴"]["archivePath"]) == policy
        assert archive.read(entries["年假"]["archivePath"]) == leave
        for path in archive.namelist():
            payload = archive.read(path)
            assert not any(secret in payload for secret in (
                b"test-key", b"private-api-key-value", b"private-app-setting-value",
                b"private-env-value", b"app_settings", b".env",
            ))

    target_settings = make_settings().model_copy(update={"myrag_data_dir": tmp_path / "target"})
    target_llm = FakeLLMClient()
    with TestClient(create_app(target_settings, target_llm)) as target:
        assert target.get(KB_URL).json() == []
        imported = _import(target, response.content, "恢复的手册")
        assert imported.status_code == 201
        result = imported.json()
        assert result["importedDocuments"] == 2
        assert result["skippedDocuments"] == 0 and result["warnings"] == []
        kb = result["knowledgeBase"]
        assert kb["id"] != kb_id and kb["name"] == "恢复的手册"
        assert kb["description"] == "工作资料" and kb["syncDir"] is None
        assert kb["documentCount"] == 2 and kb["chunkCount"] == 0
        assert target_llm.embed_calls == []
        assert target.app.state.db.load_settings_overrides() == {}
        assert target.get("/api/status").json()["staleDocumentCount"] == 2
        documents = {
            item["title"]: item for item in target.get(f"{KB_URL}/{kb['id']}/documents").json()
        }
        assert set(documents) == {"补贴", "年假"}
        assert documents["补贴"]["tags"] == ["福利", "制度"]
        assert documents["补贴"]["sourceRelPath"] == "nested/补贴.md"
        for title, original in (("补贴", policy), ("年假", leave)):
            doc = documents[title]
            assert doc["status"] == "STALE" and doc["chunkCount"] == 0
            assert target.get(f"/api/documents/{doc['id']}/file").content == original
        with target.app.state.db.connect() as conn:
            restored = {
                row["title"]: row for row in conn.execute("SELECT title, content_hash, file_path "
                                                        "FROM documents")
            }
        assert restored["补贴"]["content_hash"] == entries["补贴"]["contentHash"]
        assert (target_settings.files_dir / restored["补贴"]["file_path"]).is_relative_to(
            target_settings.files_dir / kb["id"]
        )
        _reindex_and_search(target, kb["id"], {
            "加班餐补": documents["补贴"]["id"], "年假": documents["年假"]["id"],
        })


def test_web_markdown_backup_rebuilds_offline(client, make_settings, tmp_path, monkeypatch):
    http, _ = client
    kb_id = _create_kb(http, name="网页收藏")
    source_url = "https://example.com/policy"
    text = "报修请填写设备编号。"

    async def fetch(url):
        return f"<html><body><h1>设备指南</h1><p>{text}</p></body></html>".encode(), url

    monkeypatch.setattr("myrag.ingestion.fetch_url_bytes", fetch)
    response = http.post(f"{KB_URL}/{kb_id}/documents/web", json={
        "url": source_url, "title": "离线网页",
    })
    assert response.status_code == 201
    with http.app.state.db.connect() as conn:
        path = conn.execute("SELECT file_path FROM documents").fetchone()["file_path"]
    (http.app.state.settings.files_dir / path).unlink()

    async def offline(_url):
        pytest.fail("归档导出和恢复过程中不应访问原网页")

    monkeypatch.setattr("myrag.ingestion.fetch_url_bytes", offline)
    exported = http.get(f"{KB_URL}/{kb_id}/export")
    assert exported.status_code == 200
    with ZipFile(io.BytesIO(exported.content)) as archive:
        entry, = json.loads(archive.read("manifest.json"))["documents"]
        assert entry["storedAsMarkdown"] is True and entry["sourceType"] == "web"
        assert entry["archivePath"].endswith(".md")
        assert text in archive.read(entry["archivePath"]).decode("utf-8")

    settings = make_settings().model_copy(update={"myrag_data_dir": tmp_path / "offline"})
    with TestClient(create_app(settings, FakeLLMClient())) as target:
        imported = _import(target, exported.content)
        assert imported.status_code == 201
        kb = imported.json()["knowledgeBase"]
        assert kb["name"] == "网页收藏"
        doc, = target.get(f"{KB_URL}/{kb['id']}/documents").json()
        assert doc["status"] == "STALE" and doc["sourceType"] == "markdown"
        assert doc["sourceUrl"] == source_url and doc["title"] == "离线网页"
        _reindex_and_search(target, kb["id"], {"报修": doc["id"]})


def test_import_skips_missing_document(client):
    http, _ = client
    kb_id = _create_kb(http)
    _upload(http, kb_id, "missing.txt", b"missing file")
    _upload(http, kb_id, "present.txt", b"present file")
    exported = http.get(f"{KB_URL}/{kb_id}/export")
    with ZipFile(io.BytesIO(exported.content)) as archive:
        entries = {path: archive.read(path) for path in archive.namelist()}
    manifest = json.loads(entries["manifest.json"])
    missing = next(doc for doc in manifest["documents"] if doc["title"] == "missing")
    del entries[missing["archivePath"]]

    imported = _import(http, _zip(entries))
    assert imported.status_code == 201
    result = imported.json()
    assert result["importedDocuments"] == result["skippedDocuments"] == 1
    assert len(result["warnings"]) == 1 and "missing" in result["warnings"][0]
    assert result["knowledgeBase"]["documentCount"] == 1


@pytest.mark.parametrize("content, expected", [
    (b"not a zip", "ZIP"),
    (_zip({"files/a.md": b"missing manifest"}), "缺少 manifest.json"),
    (_zip({"manifest.json": b"[]"}), "manifest.json 格式无效"),
    (_zip({"manifest.json": b"{}", "../escape.txt": b"escape"}), "不安全的路径"),
    (_zip({"manifest.json": b"{}", "C:/escape.txt": b"escape"}), "不安全的路径"),
    (_zip({"manifest.json": b"{}", r"files\..\escape.txt": b"escape"}), "不安全的路径"),
])
def test_reject_invalid_backup(client, content, expected):
    http, _ = client
    response = _import(http, content)
    assert response.status_code == 400
    assert expected in response.json()["detail"]
    assert http.get(KB_URL).json() == []
    assert list(http.app.state.settings.files_dir.iterdir()) == []


def test_reject_oversize_backup(client, monkeypatch):
    http, _ = client
    monkeypatch.setattr(services, "_MAX_ARCHIVE_BYTES", 100)
    content = _zip({"manifest.json": b"{}", "files/a.md": b"a" * 99})
    response = _import(http, content)
    assert response.status_code == 400 and "200 MB" in response.json()["detail"]
    assert http.get(KB_URL).json() == []


def test_export_rejects_environment_files_and_keys(client):
    http, _ = client
    kb_id = _create_kb(http)
    doc = _upload(http, kb_id, "credential.txt", b"stored credential: test-key")
    response = http.get(f"{KB_URL}/{kb_id}/export")
    assert response.status_code == 400 and "API Key" in response.json()["detail"]
    assert "test-key" not in response.text

    with http.app.state.db.connect() as conn:
        row = conn.execute("SELECT file_path FROM documents WHERE id = ?", (doc["id"],)).fetchone()
        path = http.app.state.settings.files_dir / row["file_path"]
        env_path = path.rename(path.parent / ".env")
        conn.execute(
            "UPDATE documents SET file_path = ? WHERE id = ?",
            (f"{kb_id}/{env_path.name}", doc["id"]),
        )
    response = http.get(f"{KB_URL}/{kb_id}/export")
    assert response.status_code == 400 and "环境配置文件" in response.json()["detail"]
