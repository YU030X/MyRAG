from __future__ import annotations

from fastapi.testclient import TestClient
from myrag.app import create_app
from myrag.llm import OpenAICompatibleClient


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
