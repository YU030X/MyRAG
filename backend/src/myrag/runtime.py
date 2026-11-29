from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from myrag.config import Settings
from myrag.db import Database
from myrag.llm import LLMClient, OpenAICompatibleClient, OpenAICompatibleReranker, Reranker


@dataclass(frozen=True)
class ModelRuntime:
    settings: Settings
    llm_client: LLMClient
    reranker: Reranker | None


@asynccontextmanager
async def open_model_runtime(
    settings: Settings,
    db: Database,
    llm_client: LLMClient | None = None,
    reranker: Reranker | None = None,
) -> AsyncIterator[ModelRuntime]:
    settings.ensure_dirs()
    db.init_schema()
    active = settings.apply_overrides(db.load_settings_overrides())
    async with AsyncExitStack() as stack:
        if llm_client is None:
            llm_client = OpenAICompatibleClient(
                llm_base_url=active.llm_base_url,
                llm_api_key=active.llm_api_key,
                llm_model=active.llm_model,
                embedding_base_url=active.effective_embedding_base_url,
                embedding_api_key=active.effective_embedding_api_key,
                embedding_model=active.embedding_model,
            )
            stack.push_async_callback(llm_client.aclose)
        if reranker is None:
            reranker = OpenAICompatibleReranker(
                base_url=active.effective_rerank_base_url,
                api_key=active.effective_rerank_api_key,
                model=active.rerank_model,
            )
            stack.push_async_callback(reranker.aclose)
        yield ModelRuntime(active, llm_client, reranker)
