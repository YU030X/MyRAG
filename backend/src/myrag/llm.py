from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator, Sequence
from typing import Protocol

import httpx

from myrag.config import is_local_model_url


class LLMNotConfiguredError(RuntimeError):
    """未配置必要的模型参数。"""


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


class Reranker(Protocol):
    """按分数降序返回文档的原始下标与相关度。"""

    async def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]]: ...

    async def aclose(self) -> None: ...


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return [0.0 for _ in vector]
    return [float(v / norm) for v in vector]


def _build_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class OpenAICompatibleReranker:
    def __init__(self, *, base_url: str, api_key: str, model: str) -> None:
        self.update_config(base_url=base_url, api_key=api_key, model=model)
        self._client = httpx.AsyncClient(timeout=15.0)

    def update_config(self, *, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        if not (self.base_url and self.model):
            raise LLMNotConfiguredError("未配置重排模型地址或模型名称")
        if not self.api_key and not is_local_model_url(self.base_url):
            raise LLMNotConfiguredError("未配置重排模型 API Key")

        payload: dict[str, object] = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
        }
        if top_n is not None:
            payload["top_n"] = top_n
        try:
            response = await self._client.post(
                f"{self.base_url}/rerank", headers=_build_headers(self.api_key), json=payload
            )
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise LLMRequestError(f"重排请求失败: {exc}") from exc
        if not response.is_success:
            raise LLMRequestError(f"重排接口返回 HTTP {response.status_code}")

        try:
            data = response.json()
            items = data.get("results")
            if items is None:
                items = data.get("data")
            if not isinstance(items, list):
                raise ValueError("缺少 results 或 data 列表")
            scores = [
                (item["index"], float(item.get("relevance_score", item.get("score"))))
                for item in items
            ]
            if any(
                type(index) is not int
                or not 0 <= index < len(documents)
                or not math.isfinite(score)
                for index, score in scores
            ) or len({index for index, _ in scores}) != len(scores):
                raise ValueError("下标或分数无效")
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise LLMRequestError(f"重排响应格式无效: {exc}") from exc
        return sorted(scores, key=lambda item: item[1], reverse=True)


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
        self.llm_base_url = ""
        self.llm_api_key = ""
        self.llm_model = ""
        self.embedding_base_url = ""
        self.embedding_api_key = ""
        self.embedding_model = ""
        self.update_config(
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            embedding_base_url=embedding_base_url,
            embedding_api_key=embedding_api_key,
            embedding_model=embedding_model,
        )
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
        )

    def update_config(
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

    async def aclose(self) -> None:
        await self._client.aclose()

    def _require_llm_ready(self) -> None:
        if not (self.llm_base_url and self.llm_model):
            raise LLMNotConfiguredError("未配置对话模型地址或模型名称，请在「模型设置」中填写")
        if not self.llm_api_key and not is_local_model_url(self.llm_base_url):
            raise LLMNotConfiguredError("未配置对话模型 API Key，请在「模型设置」中填写")

    def _require_embedding_ready(self) -> None:
        if not (self.embedding_base_url and self.embedding_model):
            raise LLMNotConfiguredError("未配置向量模型地址或模型名称")
        if not self.embedding_api_key and not is_local_model_url(self.embedding_base_url):
            raise LLMNotConfiguredError("未配置向量模型 API Key")

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._require_embedding_ready()

        url = f"{self.embedding_base_url}/embeddings"
        headers = _build_headers(self.embedding_api_key)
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
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                raise LLMRequestError(f"Embedding 请求失败: {exc}") from exc

            if resp.status_code >= 400:
                detail = resp.text[:300].strip()
                raise LLMRequestError(f"Embedding 接口返回 {resp.status_code}: {detail}")

            try:
                data = resp.json()
                items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
                if len(items) != len(batch):
                    raise LLMRequestError("Embedding 返回向量数量与输入不一致")
                for item in items:
                    raw = [float(x) for x in item["embedding"]]
                    vectors.append(l2_normalize(raw))
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
                raise LLMRequestError("Embedding 响应格式无效") from exc
        return vectors

    async def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        self._require_llm_ready()

        url = f"{self.llm_base_url}/chat/completions"
        headers = _build_headers(self.llm_api_key)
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
        self._require_llm_ready()

        url = f"{self.llm_base_url}/chat/completions"
        headers = _build_headers(self.llm_api_key)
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
