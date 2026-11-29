from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from itertools import count
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from mcp.types import LATEST_PROTOCOL_VERSION
from myrag import ingestion, retrieval
from myrag.db import Database, utc_now
from myrag.parsers import ParseError

READ_TOOLS = {
    "list_knowledge_bases",
    "list_documents",
    "search_knowledge_base",
    "get_chunk_context",
}
WRITE_TOOLS = {"ingest_web_url", "ingest_markdown_note"}
INITIALIZE = {
    "protocolVersion": LATEST_PROTOCOL_VERSION,
    "capabilities": {},
    "clientInfo": {"name": "myrag-test", "version": "1"},
}


def _message(method, params, request_id):
    message = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        message["id"] = request_id
    return message


def _assert_tools(tools):
    annotations = {tool["name"]: tool["annotations"] for tool in tools}
    assert set(annotations) == READ_TOOLS | WRITE_TOOLS
    for name in READ_TOOLS:
        assert annotations[name]["readOnlyHint"] is True
    for name in WRITE_TOOLS:
        assert annotations[name] == {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
        }


def _prompt_text(result):
    (message,) = result["messages"]
    assert message["role"] == "user" and message["content"]["type"] == "text"
    return message["content"]["text"]


def test_streamable_http_mcp(rerank_client):
    http, _, reranker = rerank_client
    ids = count(1)
    headers = {"Accept": "application/json, text/event-stream"}

    def rpc(method, params=None):
        request_id = None if method.startswith("notifications/") else next(ids)
        response = http.post(
            "http://127.0.0.1:8000/mcp",
            json=_message(method, params or {}, request_id),
            headers=headers,
            follow_redirects=False,
        )
        assert "mcp-session-id" not in response.headers
        if request_id is None:
            assert response.status_code == 202
            return
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["id"] == request_id
        return body

    def call(name, **arguments):
        result = rpc("tools/call", {"name": name, "arguments": arguments})["result"]
        assert not result.get("isError"), result
        return result["structuredContent"]

    def create_kb(name):
        response = http.post("/api/knowledge-bases", json={"name": name})
        assert response.status_code == 201
        return response.json()["id"]

    kb_id = create_kb("故障手册")
    other_kb = create_kb("其他")
    first = ("error_code " * 6 + "alpha " * 38).strip()
    second = ("error_code " + "beta " * 51).strip()
    source = f"# Before\n\nPrepare\n\n# Main\n\n{first}\n\n{second}\n\n# After\n\nVerify"
    response = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("guide.md", source.encode(), "text/markdown")},
        data={"title": "诊断指南"},
    )
    assert response.status_code == 201
    uploaded = response.json()
    doc_id = uploaded["id"]
    before, parent, after = http.get(f"/api/documents/{doc_id}/chunks").json()

    init = rpc("initialize", INITIALIZE)["result"]
    assert init["serverInfo"]["name"] == "MyRAG"
    headers["MCP-Protocol-Version"] = init["protocolVersion"]
    rpc("notifications/initialized")
    _assert_tools(rpc("tools/list")["result"]["tools"])

    knowledge_bases = {kb["id"]: kb for kb in call("list_knowledge_bases")["result"]}
    assert set(knowledge_bases) == {kb_id, other_kb}
    assert knowledge_bases[kb_id]["documentCount"] == 1
    assert knowledge_bases[kb_id]["chunkCount"] == 3
    assert call("list_documents", kb_id=kb_id)["result"] == [uploaded]
    assert call("list_documents", kb_id=kb_id, query="诊断")["result"] == [uploaded]
    assert call("list_documents", kb_id=kb_id, query="年假")["result"] == []

    search = {"kb_ids": [kb_id], "query": "error_code", "use_rerank": True}
    assert http.put("/api/settings", json={"rerankModel": ""}).status_code == 200
    assert not call("search_knowledge_base", **search)["reranked"]
    assert not reranker.calls
    assert http.put("/api/settings", json={"rerankModel": "test-rerank"}).status_code == 200
    cache = http.app.state.vector_cache
    with patch.object(cache, "score", wraps=cache.score) as score:
        result = call("search_knowledge_base", **search)
        score.assert_called_once()
    assert result["mode"] == "hybrid" and result["reranked"]
    assert result["rerankTopScore"] == pytest.approx(0.9)
    assert result["degradedReason"] is None
    assert result["keywordHits"] == result["vectorHits"] == 2
    assert result["rerankInputCount"] == result["rerankKeptCount"] == 1
    (hit,) = result["candidates"]
    assert hit["chunkId"] == parent["id"] and hit["text"] == parent["text"]
    assert hit["locator"] == parent["locator"]
    assert hit["keywordScore"] > 0 and hit["fusionScore"] > 0
    assert hit["vectorScore"] == pytest.approx(1)
    assert hit["rerankScore"] == pytest.approx(0.9)

    context = call("get_chunk_context", chunk_id=hit["chunkId"])
    assert context == {"document": uploaded, "chunk": parent, "chunks": [before, after]}
    raw = call("search_knowledge_base", **search, map_to_parent=False)
    assert raw["rerankInputCount"] == raw["rerankKeptCount"] == 2
    child_id = raw["candidates"][0]["chunkId"]
    assert child_id != parent["id"]
    assert call("get_chunk_context", chunk_id=child_id) == context

    template = "myrag://kb/{kb_id}/doc/{doc_id}"
    (resource,) = rpc("resources/templates/list")["result"]["resourceTemplates"]
    assert resource["uriTemplate"] == template
    uri = template.format(kb_id=kb_id, doc_id=doc_id)
    (contents,) = rpc("resources/read", {"uri": uri})["result"]["contents"]
    assert contents["uri"] == uri
    assert contents["mimeType"] == "text/markdown"
    assert contents["text"].startswith("# 诊断指南")
    assert contents["text"].endswith(f"{before['text']}\n\n{parent['text']}\n\n{after['text']}")
    for kb, doc, error in [
        (kb_id, "missing", "文档不存在"),
        (other_kb, doc_id, "不属于知识库"),
    ]:
        response = rpc("resources/read", {"uri": template.format(kb_id=kb, doc_id=doc)})
        assert error in response["error"]["message"]

    note = {
        "kb_id": kb_id,
        "title": "  部署：回滚手册  ",
        "content": "# 回滚\n\n部署回滚需要复核。",
    }
    query = {"kb_ids": [kb_id, other_kb], "query": "部署", "mode": "vector", "use_rerank": False}
    call("search_knowledge_base", **query)
    with patch.object(retrieval, "_load_embeddings", wraps=retrieval._load_embeddings) as load:
        created = call("ingest_markdown_note", **note)
        assert created["status"] == "READY"
        assert created["title"] == "部署：回滚手册" and created["sourceType"] == "markdown"
        candidates = call("search_knowledge_base", **query)["candidates"]
        assert [request.args[1] for request in load.call_args_list] == [kb_id]
    assert any(hit["docId"] == created["id"] and hit["vectorScore"] for hit in candidates)
    note_uri = template.format(kb_id=kb_id, doc_id=created["id"])
    (contents,) = rpc("resources/read", {"uri": note_uri})["result"]["contents"]
    assert contents["text"].startswith("# 部署：回滚手册\n")
    assert "部署回滚需要复核。" in contents["text"]

    for title, error in [("重复标题", "已存在相同内容文档"), ("  ", "笔记标题不能为空")]:
        result = rpc(
            "tools/call", {"name": "ingest_markdown_note", "arguments": {**note, "title": title}}
        )["result"]
        assert result["isError"] is True and error in result["content"][0]["text"]

    url = "https://example.com/release"
    html = b"<html><head><title>Release Notes</title></head><body><p>releaseprobe</p></body></html>"
    with patch.object(
        ingestion, "fetch_url_bytes", new=AsyncMock(return_value=(html, url))
    ) as fetch:
        web = call("ingest_web_url", kb_id=kb_id, url=url)
        result = rpc(
            "tools/call", {"name": "ingest_web_url", "arguments": {"kb_id": kb_id, "url": url}}
        )["result"]
        assert result["isError"] is True and "已存在相同内容文档" in result["content"][0]["text"]
        assert fetch.await_count == 2 and fetch.await_args.args == (url,)
    assert web["status"] == "READY" and web["title"] == "Release Notes"
    assert web["sourceType"] == "web" and web["sourceUrl"] == url
    (hit,) = call(
        "search_knowledge_base",
        kb_ids=[kb_id],
        query="releaseprobe",
        mode="keyword",
        use_rerank=False,
    )["candidates"]
    assert hit["docId"] == web["id"] and "releaseprobe" in hit["text"]

    prompts = rpc("prompts/list")["result"]["prompts"]
    assert {prompt["name"] for prompt in prompts} == {"summarize_kb_topic", "qa_with_citations"}

    def prompt(name, **arguments):
        return _prompt_text(rpc("prompts/get", {"name": name, "arguments": arguments})["result"])

    summary = prompt("summarize_kb_topic", kb_id=kb_id, topic="部署回滚")
    for part in (
        "部署回滚",
        "search_knowledge_base",
        "get_chunk_context",
        f"myrag://kb/{kb_id}/doc/{{doc_id}}",
        "证据缺口",
        "文档标题",
        "命中位置",
    ):
        assert part in summary
    question = "回滚时如何复核？"
    qa = prompt("qa_with_citations", question=question)
    for part in (question, "list_knowledge_bases", "search_knowledge_base", "行内出处", "拒答"):
        assert part in qa
    assert qa.index("list_knowledge_bases") < qa.index("search_knowledge_base")
    scoped_qa = prompt("qa_with_citations", question=question, kb_ids=f"{kb_id},{other_kb}")
    assert f"{kb_id},{other_kb}" in scoped_qa and "list_knowledge_bases" not in scoped_qa


def test_web_fetch_checks_and_pins_each_destination():
    requests = []

    def respond(request):
        requests.append(request)
        redirects = {"/start": "/article", "/private": "http://internal.test/secret"}
        if request.url.path in redirects:
            return httpx.Response(302, headers={"Location": redirects[request.url.path]})
        return httpx.Response(200, content=b"article")

    async def resolve(host, port, *, type):
        assert type == socket.SOCK_STREAM
        address = {"public.test": "93.184.215.14", "internal.test": "127.0.0.1"}[host]
        return [(socket.AF_INET, type, 0, "", (address, port or 0))]

    async def run():
        client_class = httpx.AsyncClient
        with (
            patch.object(asyncio.get_running_loop(), "getaddrinfo", new=resolve),
            patch.object(
                ingestion.httpx,
                "AsyncClient",
                side_effect=lambda **kwargs: client_class(
                    transport=httpx.MockTransport(respond), **kwargs
                ),
            ) as client_factory,
        ):
            assert await ingestion.fetch_url_bytes("https://public.test:8443/start") == (
                b"article",
                "https://public.test:8443/article",
            )
            with pytest.raises(ParseError, match="只能访问公网地址"):
                await ingestion.fetch_url_bytes("http://internal.test/secret")
            with pytest.raises(ParseError, match="只能访问公网地址"):
                await ingestion.fetch_url_bytes("https://public.test:8443/private")
            assert client_factory.call_args.kwargs["trust_env"] is False

    asyncio.run(run())
    assert [request.url.path for request in requests] == ["/start", "/article", "/private"]
    for request in requests:
        assert request.url.host == "93.184.215.14"
        assert request.headers["host"] == "public.test:8443"
        assert request.extensions["sni_hostname"] == "public.test"


@pytest.mark.parametrize("existing_db", [True, False], ids=["saved-settings", "fresh-database"])
def test_stdio_mcp(tmp_path, existing_db):
    data_dir = tmp_path / "data"
    db = Database(data_dir / "myrag.db")
    kb_id = "kb-stdio"

    def create_kb():
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO knowledge_bases (id, name, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (kb_id, "本地手册", utc_now(), utc_now()),
            )

    (tmp_path / ".env").write_text(
        "EMBEDDING_BASE_URL=http://127.0.0.1:11434/v1\nEMBEDDING_MODEL=env-embed\n",
        encoding="utf-8",
    )
    env = {**os.environ, "MYRAG_DATA_DIR": str(data_dir)}
    if existing_db:
        db.init_schema()
        create_kb()
        db.save_settings_overrides({"embedding_model": ""})
    else:
        env["EMBEDDING_MODEL"] = ""
        assert not db.db_path.exists()

    async def run():
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "myrag.mcp_server",
            cwd=tmp_path,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        request_ids = count(1)

        async def rpc(method, params=None):
            request_id = None if method.startswith("notifications/") else next(request_ids)
            message = _message(method, params or {}, request_id)
            process.stdin.write(json.dumps(message).encode() + b"\n")
            await process.stdin.drain()
            if request_id is not None:
                line = await asyncio.wait_for(process.stdout.readline(), timeout=15)
                response = json.loads(line)
                assert response["jsonrpc"] == "2.0" and response["id"] == request_id
                return response["result"]

        async def call(name, **arguments):
            result = await rpc("tools/call", {"name": name, "arguments": arguments})
            assert not result.get("isError"), result
            return result["structuredContent"]

        try:
            assert (await rpc("initialize", INITIALIZE))["serverInfo"]["name"] == "MyRAG"
            await rpc("notifications/initialized")
            _assert_tools((await rpc("tools/list"))["tools"])
            if not existing_db:
                assert (await call("list_knowledge_bases"))["result"] == []
                create_kb()
            (kb,) = (await call("list_knowledge_bases"))["result"]
            assert (kb["id"], kb["name"], kb["documentCount"]) == (kb_id, "本地手册", 0)
            result = await call(
                "search_knowledge_base", kb_ids=[kb_id], query="test", mode="vector"
            )
            assert result["degradedReason"] == "未配置 Embedding 模型"

            title = "本地部署指南" + "中" * 185 + ".MARKDOWN"
            note = await call(
                "ingest_markdown_note",
                kb_id=kb_id,
                title=title,
                content="# 指南\n\nstdioindexprobe",
            )
            assert note["title"] == title and note["status"] == "READY"
            with db.connect() as conn:
                row = conn.execute(
                    "SELECT file_path FROM documents WHERE id = ?", (note["id"],)
                ).fetchone()
            assert row["file_path"].endswith(".MARKDOWN")
            result = await call(
                "search_knowledge_base", kb_ids=[kb_id], query="stdioindexprobe", mode="keyword"
            )
            (hit,) = result["candidates"]
            assert hit["docId"] == note["id"]
            uri = f"myrag://kb/{kb_id}/doc/{note['id']}"
            (contents,) = (await rpc("resources/read", {"uri": uri}))["contents"]
            assert contents["text"].startswith(f"# {title}\n")
            prompts = (await rpc("prompts/list"))["prompts"]
            assert {p["name"] for p in prompts} == {"summarize_kb_topic", "qa_with_citations"}
            summary = await rpc(
                "prompts/get",
                {
                    "name": "summarize_kb_topic",
                    "arguments": {"kb_id": kb_id, "topic": "本地部署"},
                },
            )
            assert "本地部署" in _prompt_text(summary)
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=15)
            assert process.returncode == 0, stderr.decode(errors="replace")
            assert stdout == b""
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    asyncio.run(run())
