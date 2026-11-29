from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from myrag import services
from myrag.config import get_settings
from myrag.db import Database
from myrag.ingestion import NotFoundError
from myrag.retrieval import VectorIndexCache
from myrag.runtime import ModelRuntime, open_model_runtime


def create_mcp_server(
    db: Database,
    get_runtime: Callable[[], ModelRuntime],
    vector_cache: VectorIndexCache | None = None,
) -> FastMCP:
    server = FastMCP("MyRAG", streamable_http_path="/mcp", stateless_http=True, json_response=True)
    read_only = ToolAnnotations(readOnlyHint=True)

    @server.tool(annotations=read_only)
    def list_knowledge_bases() -> list[dict[str, Any]]:
        """列出知识库及其文档数和切片数。"""
        knowledge_bases = services.list_knowledge_bases(db)
        return [kb.model_dump(mode="json", by_alias=True) for kb in knowledge_bases]

    @server.tool(annotations=read_only)
    def list_documents(kb_id: str, query: str = "") -> list[dict[str, Any]]:
        """列出指定知识库的文档，可用 query 按标题过滤。"""
        documents = services.list_documents(db, kb_id=kb_id, q=query)
        return [document.model_dump(mode="json", by_alias=True) for document in documents]

    @server.tool(annotations=read_only)
    async def search_knowledge_base(
        kb_ids: Annotated[list[str], Field(min_length=1)],
        query: Annotated[str, Field(min_length=1, max_length=4000)],
        top_k: Annotated[int, Field(ge=1, le=20)] = 6,
        mode: Literal["auto", "hybrid", "keyword", "vector"] = "auto",
        use_rerank: bool | None = None,
        map_to_parent: bool = True,
        expand_adjacent: bool = False,
    ) -> dict[str, Any]:
        """检索指定知识库，返回候选原文、完整定位、各路得分和命中统计。"""
        runtime = get_runtime()
        result = await services.search_knowledge_base(
            db,
            runtime.settings,
            runtime.llm_client,
            kb_ids=kb_ids,
            query=query,
            top_k=top_k,
            search_mode=mode,
            use_rerank=use_rerank,
            map_to_parent=map_to_parent,
            expand_adjacent=expand_adjacent,
            reranker=runtime.reranker,
            vector_cache=vector_cache,
        )
        return result.model_dump(mode="json", by_alias=True)

    @server.tool(annotations=read_only)
    def get_chunk_context(chunk_id: str, window: Annotated[int, Field(ge=0)] = 1) -> dict[str, Any]:
        """读取目标父块、相邻父块和文档信息，可传入父块或子块 ID。"""
        result = services.get_chunk_context(db, chunk_id=chunk_id, window=window)
        return result.model_dump(mode="json", by_alias=True)

    @server.resource("myrag://kb/{kb_id}/doc/{doc_id}", mime_type="text/markdown")
    def read_document(kb_id: str, doc_id: str) -> str:
        """读取文档元信息和按原文顺序排列的父切片。"""
        document = services.get_document(db, doc_id=doc_id)
        if document.kb_id != kb_id:
            raise NotFoundError(f"文档 {doc_id} 不属于知识库 {kb_id}")
        metadata = [
            f"# {document.title}",
            "",
            f"- 文档 ID：{document.id}",
            f"- 知识库 ID：{document.kb_id}",
            f"- 来源：{document.source_url or document.source_type}",
            f"- 状态：{document.status}",
            f"- 更新时间：{document.updated_at}",
        ]
        chunks = services.get_document_chunks(db, doc_id=doc_id)
        return "\n\n".join(("\n".join(metadata), *(chunk.text for chunk in chunks)))

    return server


async def main() -> None:
    settings = get_settings()
    db = Database(settings.db_path)
    async with open_model_runtime(settings, db) as runtime:
        # 独立进程每次读取当前向量，Web 进程写入时无需跨进程通知缓存失效。
        await create_mcp_server(db, lambda: runtime).run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())
