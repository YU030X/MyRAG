from __future__ import annotations

import asyncio
import json
import logging
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from myrag.app import create_app
from myrag.chat import needs_query_rewrite
from myrag.llm import LLMNotConfiguredError, LLMRequestError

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


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("公司加班餐补的申请流程有哪些步骤？", False),
        ("How does Git manage repository history?", False),
        ("计算机软件保护条例", False),
        ("法律法规的相关知识点", False),
        (" 费用 呢？ ", True),
        ("Python 的安装位置？", False),
        ("展开说说", True),
        ("它有哪些局限？", True),
        ("那每晚呢？", True),
        ("这项新的审批政策与上述公司规定有何联系？", True),
        ("如果申请材料在本月底才全部补齐呢？", True),
        ("Installation steps?", True),
        ("Can IT work from a different directory?", True),
        ("What about applying for an annual allowance in December?", True),
    ],
)
def test_needs_query_rewrite(question: str, expected: bool) -> None:
    assert needs_query_rewrite(question) is expected


def test_chat_json_and_streaming_with_citations(client, monkeypatch) -> None:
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
    assert len(fake_llm.chat_calls) == 1
    assert fake_llm.embed_calls[-1] == ["加班餐补多少？"]
    assert [(step["step"], step["status"]) for step in msg["trace"]] == [
        ("rewrite", "skipped"),
        ("retrieval", "ok"),
        ("rerank", "skipped"),
        ("generate", "ok"),
    ]
    assert msg["trace"][0]["summary"] == "首轮提问，无需改写"

    independent_question = "公司加班餐补的申请流程有哪些步骤？"
    response = http.post(
        f"/api/conversations/{conv_id}/messages", json={"question": independent_question}
    )
    assert response.status_code == 200
    independent_reply = response.json()
    assert independent_reply["trace"][0] == {
        "step": "rewrite",
        "status": "skipped",
        "durationMs": 0,
        "summary": "独立新问题，无需改写",
        "detail": {"original": independent_question, "rewritten": independent_question},
    }
    assert len(fake_llm.chat_calls) == 2
    assert fake_llm.embed_calls[-1] == [independent_question]

    # 流式 SSE 问答
    rewritten = "加班餐补每晚的标准是多少？"
    question = "那每晚呢？"
    rewrite_chat = AsyncMock(return_value=rewritten)
    monkeypatch.setattr(fake_llm, "chat", rewrite_chat)
    fake_llm.stream_chunks = ["加班餐补", "为 50 元 [1]。"]
    with http.stream(
        "POST",
        f"/api/conversations/{conv_id}/messages/stream",
        json={"question": question},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())

    events = _parse_sse_events(body)
    assert [name for name, _ in events] == [
        "stage", "trace_step", "trace_step", "trace_step", "stage",
        "delta", "delta", "trace_step", "done",
    ]
    trace = [payload for name, payload in events if name == "trace_step"]
    assert [step["step"] for step in trace] == ["rewrite", "retrieval", "rerank", "generate"]
    assert [step["status"] for step in trace] == ["ok", "ok", "skipped", "ok"]
    assert all(step["durationMs"] >= 0 for step in trace)
    assert trace[0]["detail"] == {"original": question, "rewritten": rewritten}
    assert trace[1]["detail"] == {
        "mode": "hybrid", "keywordHits": 1, "vectorHits": 1, "selectedCount": 1,
    }
    done_payload = events[-1][1]
    assert done_payload["trace"] == trace
    assert done_payload["content"] == "加班餐补为 50 元 [1]。"
    assert len(done_payload["citations"]) == 1
    rewrite_chat.assert_awaited_once()
    assert fake_llm.embed_calls[-1] == [rewritten]
    assert fake_llm.chat_calls[-1][-1]["content"].endswith(f"问题：{question}")

    # 历史记录持久化与会话标题自动生成
    history = http.get(f"/api/conversations/{conv_id}/messages").json()
    assert len(history) == 6
    assert all(item["trace"] == [] for item in history[::2])
    assert history[1]["trace"] == msg["trace"]
    assert history[3] == independent_reply
    assert history[4]["content"] == question
    assert history[5] == done_payload
    convs = http.get("/api/conversations").json()
    assert convs[0]["title"] == "加班餐补多少？"


def test_stream_disconnect_closes_model_without_persisting_partial_turn(client, monkeypatch):
    http, fake_llm = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    upload = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.txt", "加班餐补标准为每晚 50 元。".encode(), "text/plain")},
    )
    assert upload.status_code == 201
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
    messages_url = f"/api/conversations/{conv_id}/messages"

    async def disconnect_during_generation() -> None:
        model_waiting = asyncio.Event()
        model_closed = asyncio.Event()
        sent = []

        async def model_stream(_messages):
            try:
                yield "加班餐补"
                model_waiting.set()
                await asyncio.Future()
            finally:
                model_closed.set()

        async def receive():
            if not sent:
                return {
                    "type": "http.request",
                    "body": json.dumps({"question": "加班餐补多少？"}).encode(),
                }
            await model_waiting.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        monkeypatch.setattr(fake_llm, "chat_stream", model_stream)
        scope = {
            "type": "http",
            "asgi": {"spec_version": "2.4"},
            "method": "POST",
            "path": f"{messages_url}/stream",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
        }
        await asyncio.wait_for(http.app(scope, receive, send), timeout=2)
        assert model_closed.is_set()
        events = _parse_sse_events(b"".join(msg.get("body", b"") for msg in sent).decode())
        assert events[-1] == ("delta", {"text": "加班餐补"})

    asyncio.run(disconnect_during_generation())
    assert http.get(messages_url).json() == []
    assert http.get("/api/conversations").json()[0]["title"] is None


@pytest.mark.parametrize(
    ("cited_sentence", "matches_support"),
    [
        ("加班餐补每晚固定发放 50 元 [1]。", True),
        ("加班餐补每晚固定发放 50 元。 [1]", True),
        ("火星探测器已经升空 [1]。", False),
    ],
)
def test_chat_highlights_support_after_600_chars_and_keeps_full_quote(
    client, cited_sentence, matches_support
):
    http, fake_llm = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    support = "加班餐补每晚固定发放 50 元。"
    text = "设备台账按季度归档。" * 80 + support + "差旅凭证另行保存。"
    uploaded = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.txt", text.encode(), "text/plain")},
    )
    assert uploaded.status_code == 201
    assert uploaded.json()["chunkCount"] == 1
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
    messages_url = f"/api/conversations/{conv_id}/messages"

    fake_llm.chat_reply = "设备台账按季度归档。" + cited_sentence + "请查阅制度。"
    response = http.post(messages_url, json={"question": "加班餐补每晚发放多少？"})
    assert response.status_code == 200
    message = response.json()
    (citation,) = message["citations"]
    assert len(text) > 800 and text.index(support) > 600
    assert citation["quote"] == text
    assert citation["highlight"] == (support if matches_support else None)
    assert http.get(messages_url).json()[-1]["citations"] == [citation]

    legacy_citation = {key: value for key, value in citation.items() if key != "highlight"}
    with http.app.state.db.connect() as conn:
        conn.execute(
            "UPDATE messages SET citations_json = ? WHERE id = ?",
            (json.dumps([legacy_citation]), message["id"]),
        )
    assert http.get(messages_url).json()[-1]["citations"] == [
        {**legacy_citation, "highlight": None}
    ]


@pytest.mark.parametrize(
    ("rewrite_reply", "question", "expected_query", "warning"),
    [
        (" 加班餐补标准是多少？ ", "那是多少？", "加班餐补标准是多少？", None),
        ("  “ 加班餐补标准是多少？ ”\n", "那是多少？", "加班餐补标准是多少？", None),
        (" \n", "加班餐补呢？", "加班餐补呢？", "empty_content"),
        (
            "| 项目 | 标准 |\n| --- | --- |\n" + "| 加班餐补 | 每晚固定发放 50 元 |\n" * 10,
            "加班餐补呢？",
            "加班餐补呢？",
            "invalid_rewrite",
        ),
        ("加班餐补说明\n每晚 50 元", "加班餐补呢？", "加班餐补呢？", "invalid_rewrite"),
        ("每晚发放 50 元。" * 20, "加班餐补呢？", "加班餐补呢？", "invalid_rewrite"),
        (LLMRequestError("请求失败"), "加班餐补呢？", "加班餐补呢？", "LLMRequestError: 请求失败"),
        (
            LLMNotConfiguredError("未配置模型"),
            "加班餐补呢？",
            "加班餐补呢？",
            "LLMNotConfiguredError: 未配置模型",
        ),
        (ValueError("响应不是 JSON"), "加班餐补呢？", "加班餐补呢？", "ValueError: 响应不是 JSON"),
    ],
)
def test_json_followup_query_rewrite(
    client, monkeypatch, caplog, rewrite_reply, question, expected_query, warning
) -> None:
    http, fake_llm = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.txt", "加班餐补标准为每晚 50 元。".encode(), "text/plain")},
    )
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
    messages_url = f"/api/conversations/{conv_id}/messages"
    long_question = "加班餐补怎么算？" + "补充背景。" * 60
    for previous_question in ("有加班餐补吗？", long_question, "加班餐补有上限吗？"):
        assert http.post(messages_url, json={"question": previous_question}).status_code == 200
    history = http.get(messages_url).json()

    chat = AsyncMock(side_effect=[rewrite_reply, fake_llm.chat_reply])
    monkeypatch.setattr(fake_llm, "chat", chat)
    response = http.post(messages_url, json={"question": question})

    assert response.status_code == 200
    assert response.json()["citations"]
    rewrite = response.json()["trace"][0]
    assert rewrite["status"] == ("degraded" if warning else "ok")
    assert rewrite["detail"] == {"original": question, "rewritten": expected_query}
    warnings = [
        message
        for name, level, message in caplog.record_tuples
        if name == "myrag.chat" and level == logging.WARNING
    ]
    assert warnings == ([f"Query rewrite failed: {warning}"] if warning else [])
    assert fake_llm.embed_calls[-1] == [expected_query]
    rewrite_call, answer_call = chat.await_args_list
    assert rewrite_call.kwargs == {"temperature": 0.0, "max_tokens": 1024}
    assert rewrite_call.args[0] == [
        {
            "role": "system",
            "content": "你是检索问句改写器，不是问答助手。"
            "绝对不要回答问题，也不要输出解释、列表或表格。"
            "只将 <followup> 改写为一句简短的独立检索问句（不超过 60 字）。",
        },
        {
            "role": "user",
            "content": (
                f"<history>\n用户：{long_question[:300]}\n助手：{history[3]['content']}\n"
                f"用户：加班餐补有上限吗？\n助手：{history[5]['content']}\n</history>\n\n"
                f"<followup>\n{question}\n</followup>\n\n只输出改写后的单句检索问句："
            ),
        },
    ]
    assert answer_call.args[0][-1]["content"].endswith(f"问题：{question}")
    assert http.get(messages_url).json()[-2]["content"] == question


def test_deleting_knowledge_base_cleans_conversations(client) -> None:
    http, _ = client
    removed = http.post("/api/knowledge-bases", json={"name": "待删除"}).json()["id"]
    kept = http.post("/api/knowledge-bases", json={"name": "保留"}).json()["id"]
    single = http.post("/api/conversations", json={"kbIds": [removed]}).json()
    shared = http.post("/api/conversations", json={"kbIds": [removed, kept]}).json()
    single_url = f"/api/conversations/{single['id']}/messages"
    shared_url = f"/api/conversations/{shared['id']}/messages"
    for url in (single_url, shared_url):
        assert http.post(url, json={"question": "有什么资料？"}).status_code == 200
    single_messages = http.get(single_url).json()
    shared_messages = http.get(shared_url).json()
    before = next(c for c in http.get("/api/conversations").json() if c["id"] == shared["id"])

    assert http.delete(f"/api/knowledge-bases/{removed}").status_code == 204
    (remaining,) = http.get("/api/conversations").json()
    assert remaining["id"] == shared["id"]
    assert remaining["kbIds"] == [kept]
    assert remaining["updatedAt"] > before["updatedAt"]
    assert http.get(shared_url).json() == shared_messages
    assert http.get(single_url).status_code == 404
    with http.app.state.db.connect() as conn:
        assert conn.execute(
            "SELECT id FROM messages WHERE id = ?", (single_messages[0]["id"],)
        ).fetchone() is None


def test_no_evidence_short_circuits_llm(client) -> None:
    http, fake_llm = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "空知识库"}).json()["id"]
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]

    res = http.post(f"/api/conversations/{conv_id}/messages", json={"question": "完全无关的问题"})
    assert res.status_code == 200
    data = res.json()
    assert data["insufficientEvidence"] is True
    assert data["citations"] == []
    assert [(step["step"], step["status"]) for step in data["trace"]] == [
        ("rewrite", "skipped"),
        ("retrieval", "ok"),
        ("rerank", "skipped"),
        ("generate", "refused"),
    ]
    assert data["trace"][-1]["durationMs"] == 0
    assert len(fake_llm.chat_calls) == 0


@pytest.mark.parametrize("stream", [False, True])
def test_low_rerank_score_refuses_without_calling_chat(rerank_client, stream: bool) -> None:
    http, fake_llm, reranker = rerank_client
    reranker.scores = (0.299, 0.25)
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    for filename, content in (
        ("policy.txt", "加班餐补标准为每晚 50 元。"),
        ("claim.txt", "加班餐补须在月底前提交申请。"),
    ):
        response = http.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": (filename, content.encode(), "text/plain")},
        )
        assert response.status_code == 201
    assert http.put("/api/settings", json={"rerankMinScore": 0.3}).status_code == 200

    question = "加班餐补多少？"
    search = http.post("/api/search", json={"kbIds": [kb_id], "query": question})
    assert search.status_code == 200
    assert search.json() == {
        "mode": "hybrid",
        "candidates": [],
        "reranked": True,
        "rerankTopScore": 0.299,
        "degradedReason": None,
    }

    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
    url = f"/api/conversations/{conv_id}/messages"
    response = http.post(f"{url}/stream" if stream else url, json={"question": question})
    assert response.status_code == 200
    if stream:
        events = _parse_sse_events(response.text)
        assert events[0] == ("stage", {"stage": "retrieving"})
        assert [name for name, _ in events] == [
            "stage", "trace_step", "trace_step", "trace_step", "trace_step", "delta", "done",
        ]
        msg = events[-1][1]
        assert [data for name, data in events if name == "trace_step"] == msg["trace"]
    else:
        msg = response.json()
    assert msg["insufficientEvidence"] is True
    assert msg["citations"] == []
    _, retrieval, rerank, generate = msg["trace"]
    assert retrieval["detail"]["selectedCount"] == 0
    assert (rerank["step"], rerank["status"]) == ("rerank", "refused")
    assert rerank["detail"] == {
        "inputCount": 2, "keptCount": 0, "topScore": 0.299, "zone": "refused", "zScore": 1.0,
    }
    assert (generate["step"], generate["status"]) == ("generate", "refused")
    assert generate["durationMs"] == 0
    assert http.get(url).json()[-1] == msg
    assert len(fake_llm.chat_calls) == 0


@pytest.mark.parametrize("stream", [False, True])
def test_gray_zone_prompts_model_to_review_evidence_and_cleans_refusal(rerank_client, stream):
    http, llm, reranker = rerank_client
    reranker.scores = (0.2,)
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    upload = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.txt", "加班餐补标准为每晚 50 元。".encode(), "text/plain")},
    )
    assert upload.status_code == 201
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
    url = f"/api/conversations/{conv_id}/messages"
    refusal = "资料缺少加班餐补审批流程。"
    llm.stream_chunks = [" " * 26, "[[INSUFFICIENT_", "EVIDENCE]]", " ：", refusal]
    llm.chat_reply = "".join(llm.stream_chunks)

    response = http.post(
        f"{url}/stream" if stream else url, json={"question": "加班餐补怎么审批？"}
    )
    assert response.status_code == 200
    if stream:
        events = _parse_sse_events(response.text)
        assert events[-1][0] == "done"
        assert "".join(data["text"] for name, data in events if name == "delta") == refusal
        msg = events[-1][1]
        assert [data for name, data in events if name == "trace_step"] == msg["trace"]
    else:
        msg = response.json()
    (messages,) = llm.chat_calls
    assert messages[0]["role"] == "system"
    prompt = messages[0]["content"].splitlines()[-1]
    assert "灰区置信度" in prompt
    assert "<evidence>" in prompt and "直接依据" in prompt
    assert "回复最开头输出 [[INSUFFICIENT_EVIDENCE]]" in prompt
    assert msg["content"] == refusal
    assert msg["insufficientEvidence"] is True
    assert msg["citations"] == []
    _, _, rerank, generate = msg["trace"]
    assert rerank["status"] == "ok"
    assert rerank["summary"] == "灰区放行（交由模型复核），保留 1 条"
    assert rerank["detail"] == {
        "inputCount": 1, "keptCount": 1, "topScore": 0.2, "zone": "ambiguous", "zScore": 0.0,
    }
    assert (generate["step"], generate["status"]) == ("generate", "refused")
    assert http.get(url).json()[-1] == msg


def test_message_history_reads_legacy_rerank_trace(client) -> None:
    http, _ = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "历史知识库"}).json()["id"]
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
    url = f"/api/conversations/{conv_id}/messages"
    response = http.post(url, json={"question": "有什么资料？"})
    assert response.status_code == 200
    message = response.json()
    legacy_trace = [{
        "step": "rerank",
        "status": "ok",
        "durationMs": 17,
        "summary": "低分保底放行（第 1 档），保留 1 条",
        "detail": {
            "inputCount": 3, "keptCount": 1, "topScore": 0.05,
            "fallbackPassed": True, "fallbackTier": 1, "leadRatio": 5.0,
        },
    }]
    with http.app.state.db.connect() as conn:
        conn.execute(
            "UPDATE messages SET trace_json = ? WHERE id = ?",
            (json.dumps(legacy_trace, ensure_ascii=False), message["id"]),
        )
    assert http.get(url).json()[-1]["trace"] == legacy_trace


def test_chat_can_skip_rerank_per_request(rerank_client) -> None:
    http, fake_llm, fake_reranker = rerank_client
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.txt", "加班餐补标准为每晚 50 元。".encode(), "text/plain")},
    )
    fake_reranker.scores = (0.1,)
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]

    res = http.post(
        f"/api/conversations/{conv_id}/messages",
        json={"question": "加班餐补多少？", "useRerank": False},
    )
    assert res.status_code == 200
    msg = res.json()
    assert msg["insufficientEvidence"] is False
    assert msg["trace"][2]["step"] == "rerank"
    assert msg["trace"][2]["status"] == "skipped"
    assert fake_reranker.calls == []
    assert len(fake_llm.chat_calls) == 1


def test_chat_trace_counts_expanded_neighbors(rerank_client) -> None:
    http, _, reranker = rerank_client
    reranker.scores = (0.9,)
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    source = "# 流程\n\n填写申请表。\n\n# 标准\n\n加班餐补为每晚 50 元。\n\n# 审批\n\n主管签字。"
    assert http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.md", source.encode(), "text/markdown")},
    ).status_code == 201
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]

    response = http.post(
        f"/api/conversations/{conv_id}/messages", json={"question": "加班餐补"}
    )
    assert response.status_code == 200
    _, retrieval, rerank, _ = response.json()["trace"]
    assert retrieval["detail"]["adjacentExpandedCount"] == 2
    assert retrieval["detail"]["selectedCount"] == rerank["detail"]["keptCount"] + 2 == 3


def test_stream_trace_records_model_refusal(client) -> None:
    http, llm = client
    kb_id = http.post("/api/knowledge-bases", json={"name": "公司制度"}).json()["id"]
    http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.txt", "加班餐补标准为每晚 50 元。".encode(), "text/plain")},
    )
    conv_id = http.post("/api/conversations", json={"kbIds": [kb_id]}).json()["id"]
    llm.stream_chunks = ["[[INSUFFICIENT_", "EVIDENCE]] 资料缺少审批流程。"]
    response = http.post(
        f"/api/conversations/{conv_id}/messages/stream", json={"question": "加班餐补怎么审批？"}
    )
    assert response.status_code == 200
    events = _parse_sse_events(response.text)
    assert events[-2][0] == "trace_step"
    assert events[-2][1]["step"] == "generate"
    assert events[-2][1]["status"] == "refused"
    assert events[-1][1]["insufficientEvidence"] is True
    assert events[-1][1]["content"] == "资料缺少审批流程。"
    assert len(llm.chat_calls) == 1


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
