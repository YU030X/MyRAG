from __future__ import annotations

import json

from fastapi.testclient import TestClient
from myrag.app import create_app

from tests.conftest import FakeLLMClient


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_chat_json_and_streaming_with_citations(client) -> None:
    http, fake_llm = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={
            "file": (
                "policy.md",
                "# 补贴\n\n加班餐补标准为每晚 50 元。\n".encode(),
                "text/markdown",
            )
        },
    )

    conv = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()
    conv_id = conv["id"]

    # JSON 问答
    ans = http.post(f"/api/conversations/{conv_id}/messages", json={"question": "加班餐补多少？"})
    assert ans.status_code == 200
    msg = ans.json()
    assert msg["insufficientEvidence"] is False
    assert "[1]" in msg["content"]
    assert len(msg["citations"]) == 1
    assert msg["citations"][0]["documentTitle"] == "policy"
    assert msg["citations"][0]["locator"]["startLine"] == 3

    # 流式 SSE 问答
    fake_llm.stream_chunks = ["加班餐补", "为 50 元 [1]。"]
    with http.stream(
        "POST",
        f"/api/conversations/{conv_id}/messages/stream",
        json={"question": "再确认一次加班餐补"},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())

    events = _parse_sse_events(body)
    names = [name for name, _ in events]
    assert "stage" in names
    assert "delta" in names
    assert names[-1] == "done"
    done_payload = events[-1][1]
    assert done_payload["content"] == "加班餐补为 50 元 [1]。"
    assert len(done_payload["citations"]) == 1

    # 历史记录持久化与会话标题自动生成
    history = http.get(f"/api/conversations/{conv_id}/messages").json()
    assert len(history) == 4
    convs = http.get("/api/conversations").json()
    assert convs[0]["title"] == "加班餐补多少？"


def test_no_evidence_short_circuits_llm(client) -> None:
    http, fake_llm = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "空知识库"}).json()["id"]
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]

    res = http.post(f"/api/conversations/{conv_id}/messages", json={"question": "完全无关的问题"})
    assert res.status_code == 200
    data = res.json()
    assert data["insufficientEvidence"] is True
    assert data["citations"] == []
    assert len(fake_llm.chat_calls) == 0


def test_unconfigured_llm_returns_503_gracefully(make_settings) -> None:
    fake_llm = FakeLLMClient(llm_enabled=False, embedding_enabled=False)
    app = create_app(
        settings=make_settings(with_llm=False, with_embedding=False),
        llm_client=fake_llm,
    )
    with TestClient(app) as http:
        status_res = http.get("/api/status").json()
        assert status_res["llmConfigured"] is False

        kb_id = http.post("/api/knowledge-bases", json={"name": "测试"}).json()["id"]
        http.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("a.txt", "关于部署文档的说明".encode(), "text/plain")},
        )
        conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
        res = http.post(f"/api/conversations/{conv_id}/messages", json={"question": "部署文档"})
        assert res.status_code == 503
