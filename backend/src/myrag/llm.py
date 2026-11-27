from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator, Sequence
from typing import Protocol

import httpx


class LLMNotConfiguredError(RuntimeError):
    """未配置必要的 LLM 或 Embedding 参数。"""


class LLMRequestError(RuntimeError):
    """调用上游 OpenAI 兼容接口失败。"""


class LLMClient(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str: ...

    def chat_stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]: ...

    async def aclose(self) -> None: ...


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return [0.0 for _ in vector]
    return [float(v / norm) for v in vector]


class OpenAICompatibleClient:
    """统一 OpenAI 兼容客户端（支持 DeepSeek、OpenAI、Ollama、硅基流动等）。"""

    def __init__(
        self,
        *,
        llm_base_url: str,
        llm_api_key: str,
        llm_model: str,
        embedding_base_url: str = "",
        embedding_api_key: str = "",
        embedding_model: str = "",
    ) -> None:
        self.llm_base_url = llm_base_url.strip().rstrip("/")
        self.llm_api_key = llm_api_key.strip()
        self.llm_model = llm_model.strip()
        self.embedding_base_url = (embedding_base_url or llm_base_url).strip().rstrip("/")
        self.embedding_api_key = (embedding_api_key or llm_api_key).strip()
        self.embedding_model = embedding_model.strip()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not (self.embedding_base_url and self.embedding_api_key and self.embedding_model):
            raise LLMNotConfiguredError("未配置 Embedding 模型或密钥")

        url = f"{self.embedding_base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.embedding_api_key}",
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            try:
                resp = await self._client.post(
                    url,
                    headers=headers,
                    json={"model": self.embedding_model, "input": batch},
                )
            except httpx.HTTPError as exc:
                raise LLMRequestError(f"Embedding 请求失败: {exc}") from exc

            if resp.status_code >= 400:
                detail = resp.text[:300].strip()
                raise LLMRequestError(f"Embedding 接口返回 {resp.status_code}: {detail}")

            data = resp.json()
            items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
            if len(items) != len(batch):
                raise LLMRequestError("Embedding 返回向量数量与输入不一致")
            for item in items:
                raw = [float(x) for x in item["embedding"]]
                vectors.append(l2_normalize(raw))
        return vectors

    async def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        if not (self.llm_base_url and self.llm_api_key and self.llm_model):
            raise LLMNotConfiguredError("未配置 LLM 模型或密钥，请先在 .env 中填写 LLM_API_KEY")

        url = f"{self.llm_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.llm_model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        try:
            resp = await self._client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"对话请求失败: {exc}") from exc

        if resp.status_code >= 400:
            detail = resp.text[:300].strip()
            raise LLMRequestError(f"对话接口返回 {resp.status_code}: {detail}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMRequestError("模型响应中缺少 choices")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise LLMRequestError("模型响应正文为空")
        return content

    async def chat_stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        if not (self.llm_base_url and self.llm_api_key and self.llm_model):
            raise LLMNotConfiguredError("未配置 LLM 模型或密钥，请先在 .env 中填写 LLM_API_KEY")

        url = f"{self.llm_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.llm_model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            async with self._client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")[:300].strip()
                    raise LLMRequestError(f"对话接口返回 {resp.status_code}: {body}")

                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        yield text
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"流式对话连接中断: {exc}") from exc
