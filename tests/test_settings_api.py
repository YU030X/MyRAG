from __future__ import annotations

import json
from functools import partial

import httpx
from fastapi.testclient import TestClient
from myrag.app import create_app
from myrag.llm import OpenAICompatibleClient, OpenAICompatibleReranker


def test_settings_get_update_mask_and_persist(make_settings) -> None:
    settings = make_settings(with_llm=False, with_embedding=False)
    app = create_app(settings=settings)
    with TestClient(app) as http:
        res = http.get("/api/settings")
        assert res.status_code == 200
        data = res.json()
        assert data["llmConfigured"] is False
        assert data["llmApiKeySet"] is False
        assert data["embeddingConfigured"] is False

        # 热更新对话模型与向量模型配置
        upd = http.put(
            "/api/settings",
            json={
                "llmBaseUrl": "https://api.siliconflow.cn/v1/",
                "llmApiKey": "sk-secret-1234567890",
                "llmModel": "deepseek-ai/DeepSeek-V3",
                "embeddingBaseUrl": "https://api.siliconflow.cn/v1/",
                "embeddingModel": "BAAI/bge-m3",
                "retrievalTopK": 8,
                "retrievalMinScore": 0.35,
            },
        )
        assert upd.status_code == 200
        body = upd.json()
        assert body["llmBaseUrl"] == "https://api.siliconflow.cn/v1"
        assert body["llmApiKeySet"] is True
        assert body["llmApiKeyMasked"] == "sk-...7890"
        assert body["llmConfigured"] is True
        assert body["embeddingModel"] == "BAAI/bge-m3"
        assert body["embeddingConfigured"] is True
        assert body["retrievalTopK"] == 8
        assert body["retrievalMinScore"] == 0.35

        # 内存中的实时客户端与 /api/status 同步生效
        live_client = app.state.llm_client
        assert isinstance(live_client, OpenAICompatibleClient)
        assert live_client.llm_model == "deepseek-ai/DeepSeek-V3"
        assert live_client.embedding_model == "BAAI/bge-m3"

        status = http.get("/api/status").json()
        assert status["llmConfigured"] is True
        assert status["embeddingConfigured"] is True

        # 省略 apiKey 时保持已有密钥不变
        upd2 = http.put("/api/settings", json={"llmModel": "gpt-4o-mini"})
        assert upd2.status_code == 200
        assert upd2.json()["llmApiKeySet"] is True
        assert upd2.json()["llmModel"] == "gpt-4o-mini"

    # 重启新 app 实例后从 SQLite 自动恢复配置
    restarted = create_app(settings=make_settings(with_llm=False, with_embedding=False))
    with TestClient(restarted) as http2:
        loaded = http2.get("/api/settings").json()
        assert loaded["llmModel"] == "gpt-4o-mini"
        assert loaded["llmApiKeySet"] is True
        assert loaded["embeddingModel"] == "BAAI/bge-m3"
        assert loaded["retrievalTopK"] == 8


def test_local_ollama_requires_no_api_key_and_key_can_be_cleared(make_settings) -> None:
    settings = make_settings(with_llm=True, with_embedding=False)
    app = create_app(settings=settings)
    with TestClient(app) as http:
        upd = http.put(
            "/api/settings",
            json={
                "llmBaseUrl": "http://127.0.0.1:11434/v1",
                "llmApiKey": "",
                "llmModel": "qwen2.5:7b",
                "embeddingBaseUrl": "http://localhost:11434/v1",
                "embeddingModel": "bge-m3",
            },
        )
        assert upd.status_code == 200
        data = upd.json()
        assert data["llmApiKeySet"] is False
        assert data["llmConfigured"] is True
        assert data["embeddingConfigured"] is True


def test_invalid_url_rejected_and_connection_test_endpoint(client) -> None:
    http, _ = client
    bad = http.put("/api/settings", json={"llmBaseUrl": "ftp://invalid-host"})
    assert bad.status_code == 422

    llm_probe = http.post("/api/settings/test", json={"target": "llm"})
    assert llm_probe.status_code == 200
    assert llm_probe.json()["ok"] is True

    emb_probe = http.post("/api/settings/test", json={"target": "embedding"})
    assert emb_probe.status_code == 200
    assert emb_probe.json()["ok"] is True
    assert emb_probe.json()["dimension"] == 9


def test_rerank_settings_hot_update_persist_and_probe_http(make_settings, monkeypatch) -> None:
    requests: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        model = json.loads(request.content)["model"]
        if model == "unsaved-reranker":
            return httpx.Response(200, json={"data": [{"index": 0, "score": 0.92}]})
        if model == "malformed-reranker":
            return httpx.Response(200, json={"results": [{"index": 2, "score": 0.99}]})
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.25},
                    {"index": 0, "relevance_score": 0.81},
                ]
            },
        )

    transport = httpx.MockTransport(upstream)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    settings = make_settings(with_embedding=False)
    app = create_app(settings=settings)

    with TestClient(app) as http:
        original_reranker = app.state.reranker
        assert isinstance(original_reranker, OpenAICompatibleReranker)
        assert app.state.owns_reranker is True
        initial = http.get("/api/settings").json()
        assert initial["rerankConfigured"] is False
        assert initial["rerankMinScore"] == 0.35

        response = http.put(
            "/api/settings",
            json={
                "rerankBaseUrl": "https://rerank.example.com/v1/",
                "rerankModel": "remote-reranker",
                "rerankApiKey": "sk-rerank-12345678",
                "rerankMinScore": 0.6,
            },
        )
        assert response.status_code == 200
        updated = response.json()
        assert updated["rerankBaseUrl"] == "https://rerank.example.com/v1"
        assert updated["rerankModel"] == "remote-reranker"
        assert updated["rerankApiKeySet"] is True
        assert updated["rerankApiKeyMasked"] == "sk-...5678"
        assert "rerankApiKey" not in updated
        assert updated["rerankConfigured"] is True
        assert updated["rerankMinScore"] == 0.6
        assert app.state.reranker is original_reranker
        assert original_reranker.base_url == updated["rerankBaseUrl"]
        assert original_reranker.model == updated["rerankModel"]
        assert original_reranker.api_key == "sk-rerank-12345678"
        assert http.get("/api/settings").json() == updated
        status = http.get("/api/status").json()
        assert status["rerankConfigured"] is True
        assert status["rerankModel"] == "remote-reranker"
        assert http.put("/api/settings", json={"rerankMinScore": 1.01}).status_code == 422

        probe = http.post("/api/settings/test", json={"target": "rerank"})
        assert probe.status_code == 200
        assert probe.json()["ok"] is True
        assert probe.json()["topScore"] == 0.81
        assert requests[-1].method == "POST"
        assert str(requests[-1].url) == "https://rerank.example.com/v1/rerank"
        assert requests[-1].headers["Authorization"] == "Bearer sk-rerank-12345678"
        payload = json.loads(requests[-1].content)
        assert payload["model"] == "remote-reranker"
        assert payload["query"]
        assert len(payload["documents"]) == payload["top_n"] == 2

        probe = http.post(
            "/api/settings/test",
            json={
                "target": "rerank",
                "baseUrl": "http://127.0.0.1:11434/v1",
                "model": "unsaved-reranker",
                "apiKey": "",
                "llmApiKey": "",
            },
        )
        assert probe.json()["topScore"] == 0.92
        assert str(requests[-1].url) == "http://127.0.0.1:11434/v1/rerank"
        assert "Authorization" not in requests[-1].headers
        assert http.get("/api/settings").json() == updated

        probe = http.post(
            "/api/settings/test", json={"target": "rerank", "model": "malformed-reranker"}
        )
        assert probe.json()["ok"] is False
        assert "响应格式无效" in probe.json()["message"]

    restarted = create_app(settings=settings)
    with TestClient(restarted) as http:
        assert http.get("/api/settings").json() == updated
        assert restarted.state.reranker.api_key == "sk-rerank-12345678"
        response = http.put("/api/settings", json={"rerankBaseUrl": "", "rerankApiKey": ""})
        assert response.status_code == 200
        assert response.json()["rerankApiKeySet"] is False
        assert response.json()["rerankConfigured"] is True
        assert restarted.state.reranker.base_url == settings.llm_base_url
        assert restarted.state.reranker.api_key == settings.llm_api_key


def test_rerank_threshold_overrides_are_clamped(make_settings) -> None:
    settings = make_settings()
    assert settings.apply_overrides({"rerank_min_score": "-0.3"}).rerank_min_score == 0.0
    assert settings.apply_overrides({"rerank_min_score": "1.2"}).rerank_min_score == 1.0
