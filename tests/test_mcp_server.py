from __future__ import annotations

import asyncio
import json
import os
import sys
from itertools import count
from unittest.mock import patch

import pytest
from mcp.types import LATEST_PROTOCOL_VERSION
from myrag.db import Database, utc_now

TOOL_NAMES = {
    "list_knowledge_bases",
    "list_documents",
    "search_knowledge_base",
    "get_chunk_context",
}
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
    tools = rpc("tools/list")["result"]["tools"]
    assert {tool["name"] for tool in tools} == TOOL_NAMES
    assert all(tool["annotations"]["readOnlyHint"] for tool in tools)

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
    assert result["rerankInputCount"] == result["rerankKeptCount"] == 2
    (hit,) = result["candidates"]
    assert hit["chunkId"] == parent["id"] and hit["text"] == parent["text"]
    assert hit["locator"] == parent["locator"]
    assert hit["keywordScore"] > 0 and hit["fusionScore"] > 0
    assert hit["vectorScore"] == pytest.approx(1)
    assert hit["rerankScore"] == pytest.approx(0.9)

    context = call("get_chunk_context", chunk_id=hit["chunkId"])
    assert context == {"document": uploaded, "chunk": parent, "chunks": [before, after]}
    raw = call("search_knowledge_base", **search, map_to_parent=False)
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


def test_stdio_mcp(tmp_path):
    data_dir = tmp_path / "data"
    db = Database(data_dir / "myrag.db")
    db.init_schema()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("kb-stdio", "本地手册", utc_now(), utc_now()),
        )
    (tmp_path / ".env").write_text(
        "EMBEDDING_BASE_URL=http://127.0.0.1:11434/v1\nEMBEDDING_MODEL=env-embed\n",
        encoding="utf-8",
    )
    db.save_settings_overrides({"embedding_model": ""})

    async def run():
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "myrag.mcp_server",
            cwd=tmp_path,
            env={**os.environ, "MYRAG_DATA_DIR": str(data_dir)},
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

        try:
            assert (await rpc("initialize", INITIALIZE))["serverInfo"]["name"] == "MyRAG"
            await rpc("notifications/initialized")
            assert {tool["name"] for tool in (await rpc("tools/list"))["tools"]} == TOOL_NAMES
            result = await rpc("tools/call", {"name": "list_knowledge_bases", "arguments": {}})
            (kb,) = result["structuredContent"]["result"]
            assert (kb["id"], kb["name"], kb["documentCount"]) == ("kb-stdio", "本地手册", 0)
            result = await rpc(
                "tools/call",
                {
                    "name": "search_knowledge_base",
                    "arguments": {"kb_ids": [kb["id"]], "query": "test", "mode": "vector"},
                },
            )
            assert result["structuredContent"]["degradedReason"] == "未配置 Embedding 模型"
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=15)
            assert process.returncode == 0, stderr.decode(errors="replace")
            assert stdout == b""
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    asyncio.run(run())
