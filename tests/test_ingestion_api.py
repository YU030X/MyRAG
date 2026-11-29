from __future__ import annotations

import io

import docx
import httpx
import pytest


def test_kb_and_document_lifecycle(client) -> None:
    http, _ = client

    # 创建知识库
    res = http.post("/api/knowledge-bases", json={"name": "个人笔记", "description": "日常文档"})
    assert res.status_code == 201
    kb = res.json()
    kb_id = kb["id"]

    # 上传 Markdown 与 DOCX
    md_res = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("notes.md", b"# Docker\n\nUse compose up -d.", "text/markdown")},
    )
    assert md_res.status_code == 201
    md_doc = md_res.json()
    assert md_doc["status"] == "READY"
    assert md_doc["chunkCount"] == 1

    doc = docx.Document()
    doc.add_paragraph("Word 归档内容")
    buf = io.BytesIO()
    doc.save(buf)
    docx_res = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={
            "file": (
                "memo.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_res.status_code == 201
    assert docx_res.json()["sourceType"] == "docx"

    kb_res = http.get(f"/api/knowledge-bases/{kb_id}")
    assert kb_res.status_code == 200
    assert kb_res.json()["documentCount"] == kb_res.json()["chunkCount"] == 2

    # 查看切片与下载原文件
    chunks_res = http.get(f"/api/documents/{md_doc['id']}/chunks")
    assert chunks_res.status_code == 200
    assert chunks_res.json()[0]["hasEmbedding"] is True

    dl_res = http.get(f"/api/documents/{md_doc['id']}/file")
    assert dl_res.status_code == 200
    assert b"Use compose up -d." in dl_res.content

    # 重建索引
    reindex_res = http.post(f"/api/documents/{md_doc['id']}/reindex")
    assert reindex_res.status_code == 200
    assert reindex_res.json()["status"] == "READY"

    # 检索验证
    search_res = http.post("/api/search", json={"kbIds": [kb_id], "query": "compose"})
    assert search_res.status_code == 200
    assert len(search_res.json()["candidates"]) >= 1

    # 删除文档与知识库级联清理
    del_doc = http.delete(f"/api/documents/{md_doc['id']}")
    assert del_doc.status_code == 204
    assert http.get(f"/api/documents/{md_doc['id']}").status_code == 404

    del_kb = http.delete(f"/api/knowledge-bases/{kb_id}")
    assert del_kb.status_code == 204
    assert http.get(f"/api/knowledge-bases/{kb_id}").status_code == 404
    assert http.get(f"/api/knowledge-bases/{kb_id}/documents").status_code == 404


def test_web_url_import(client, monkeypatch) -> None:
    http, _ = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "网页收藏"}).json()["id"]

    async def fake_fetch(url: str) -> tuple[bytes, str]:
        html = (
            b"<html><head><title>Release Notes</title></head>"
            b"<body><p>Version 2.0 released.</p></body></html>"
        )
        return html, url

    monkeypatch.setattr("myrag.ingestion.fetch_url_bytes", fake_fetch)

    res = http.post(
        f"/api/knowledge-bases/{kb_id}/documents/web",
        json={"url": "https://example.com/release"},
    )
    assert res.status_code == 201
    data = res.json()
    assert data["title"] == "Release Notes"
    assert data["sourceType"] == "web"
    assert data["chunkCount"] == 1
    assert isinstance(httpx.Timeout(1.0), httpx.Timeout)


@pytest.mark.parametrize("missing_source", [False, True])
def test_reindex_knowledge_base(client, missing_source) -> None:
    http, _ = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "个人笔记"}).json()["id"]
    documents_url = f"/api/knowledge-bases/{kb_id}/documents"
    first, second = [
        http.post(
            documents_url, files={"file": (filename, f"Index {filename}.".encode(), "text/plain")}
        ).json()
        for filename in ("first.txt", "second.txt")
    ]
    chunks_url = f"/api/documents/{second['id']}/chunks"
    old_chunk = http.get(chunks_url).json()[0]["id"]

    if missing_source:
        source = http.app.state.settings.files_dir / kb_id / f"{first['id']}_first.txt"
        source.unlink()

    response = http.post(f"/api/knowledge-bases/{kb_id}/reindex")

    assert response.status_code == 200
    result = response.json()
    assert result["kbId"] == kb_id
    assert result["total"] == 2
    assert result["succeeded"] == (1 if missing_source else 2)
    assert result["failed"] == (1 if missing_source else 0)
    first_result, second_result = result["documents"]
    assert first_result["id"] == first["id"]
    assert second_result["id"] == second["id"]
    assert second_result["status"] == "READY"
    assert http.get(chunks_url).json()[0]["id"] != old_chunk
    if missing_source:
        assert first_result["status"] == "FAILED"
        assert first_result["errorMessage"] == "原始文件已丢失，无法重建索引"
    else:
        assert first_result["status"] == "READY"
        assert first_result["errorMessage"] is None
    assert http.get(f"/api/documents/{first['id']}").json() == first_result


def test_reindex_missing_knowledge_base(client) -> None:
    http, _ = client
    assert http.post("/api/knowledge-bases/missing/reindex").status_code == 404
