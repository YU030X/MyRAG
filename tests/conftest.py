from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from myrag.app import create_app
from myrag.config import Settings
from myrag.llm import LLMNotConfiguredError, l2_normalize


class FakeLLMClient:
    """确定性测试替身：支持可配置回复、token 流式与词袋向量编码。"""

    def __init__(
        self,
        *,
        chat_reply: str = "根据资料说明，加班餐补标准为 50 元 [1]。",
        stream_chunks: list[str] | None = None,
        llm_enabled: bool = True,
        embedding_enabled: bool = True,
    ) -> None:
        self.chat_reply = chat_reply
        self.stream_chunks = stream_chunks
        self.llm_enabled = llm_enabled
        self.embedding_enabled = embedding_enabled
        self.chat_calls: list[list[dict[str, str]]] = []
        self.embed_calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.embedding_enabled:
            raise LLMNotConfiguredError("未配置 Embedding 模型或密钥")
        self.embed_calls.append(list(texts))
        # 用 8 维确定性词袋特征映射，使相同主题的文本具有高余弦相似度
        buckets = ("加班", "餐补", "报销", "报修", "年假", "gpt-4", "error_code", "部署")
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = [1.0 if kw in lower else 0.0 for kw in buckets]
            # 未命中预设主题词时放到独立正交维度，避免与已有文档产生虚假高相似度
            vec.append(0.0 if any(vec) else 1.0)
            vectors.append(l2_normalize(vec))
        return vectors

    async def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        if not self.llm_enabled:
            raise LLMNotConfiguredError("未配置 LLM 模型或密钥")
        self.chat_calls.append([dict(m) for m in messages])
        return self.chat_reply

    async def chat_stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        if not self.llm_enabled:
            raise LLMNotConfiguredError("未配置 LLM 模型或密钥")
        self.chat_calls.append([dict(m) for m in messages])
        chunks = self.stream_chunks or [self.chat_reply[:8], self.chat_reply[8:]]
        for part in chunks:
            if part:
                yield part

    async def aclose(self) -> None:
        return None


@pytest.fixture
def make_settings(tmp_path: Path):
    def _factory(*, with_llm: bool = True, with_embedding: bool = True) -> Settings:
        return Settings(
            myrag_data_dir=tmp_path / "data",
            llm_base_url="https://api.example.com/v1",
            llm_api_key="test-key" if with_llm else "",
            llm_model="test-chat",
            embedding_base_url="https://api.example.com/v1",
            embedding_api_key="test-key" if with_embedding else "",
            embedding_model="test-embed" if with_embedding else "",
        )

    return _factory


@pytest.fixture
def client(make_settings) -> Iterator[tuple[TestClient, FakeLLMClient]]:
    fake_llm = FakeLLMClient()
    app = create_app(settings=make_settings(), llm_client=fake_llm)
    with TestClient(app) as c:
        yield c, fake_llm
