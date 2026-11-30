from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import nullcontext
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from myrag import ingestion, services
from myrag.config import get_settings
from myrag.db import Database
from myrag.retrieval import VectorIndexCache
from myrag.runtime import ModelRuntime, open_model_runtime


def create_mcp_server(
    db: Database,
    get_runtime: Callable[[], ModelRuntime],
    vector_cache: VectorIndexCache | None = None,
    *,
    get_write_lock: Callable[[], asyncio.Lock] | None = None,
) -> FastMCP:
    server = FastMCP("MyRAG", streamable_http_path="/mcp", stateless_http=True, json_response=True)
    read_only = ToolAnnotations(readOnlyHint=True)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False)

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
        doc_ids: list[str] | None = None,
        source_types: list[str] | None = None,
        path_prefix: Annotated[str | None, Field(max_length=500)] = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        """检索指定知识库的证据。可按文档 ID、来源类型、相对目录前缀和标签限定范围。"""
        runtime = get_runtime()
        result = await services.search_knowledge_base(
            db,
            runtime.settings,
            runtime.llm_client,
            kb_ids=kb_ids,
            query=query,
            doc_ids=doc_ids,
            source_types=source_types,
            path_prefix=path_prefix,
            tags=tags,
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

    @server.tool(annotations=write)
    async def ingest_web_url(
        kb_id: str,
        url: Annotated[str, Field(min_length=1, max_length=2000)],
        title: Annotated[str | None, Field(max_length=200)] = None,
    ) -> dict[str, Any]:
        """将公开网页抓取并索引到指定知识库。"""
        async with get_write_lock() if get_write_lock is not None else nullcontext():
            runtime = get_runtime()
            document = await ingestion.ingest_web_url(
                db,
                runtime.settings,
                runtime.llm_client,
                kb_id=kb_id,
                url=url,
                title=title,
                vector_cache=vector_cache,
            )
        return document.model_dump(mode="json", by_alias=True)

    @server.tool(annotations=write)
    async def ingest_markdown_note(
        kb_id: str,
        title: Annotated[str, Field(min_length=1, max_length=200)],
        content: Annotated[str, Field(min_length=1, max_length=200_000)],
    ) -> dict[str, Any]:
        """将 Markdown 笔记保存并索引到指定知识库。"""
        title = title.strip()
        if not title:
            raise ValueError("笔记标题不能为空")
        filename = title if title.lower().endswith((".md", ".markdown")) else f"{title}.md"
        async with get_write_lock() if get_write_lock is not None else nullcontext():
            runtime = get_runtime()
            document = await ingestion.ingest_file(
                db,
                runtime.settings,
                runtime.llm_client,
                kb_id=kb_id,
                filename=filename,
                content=content.encode("utf-8"),
                title=title,
                vector_cache=vector_cache,
            )
        return document.model_dump(mode="json", by_alias=True)

    @server.prompt()
    def summarize_kb_topic(kb_id: str, topic: str) -> str:
        """围绕指定知识库中的主题撰写带出处的技术总结。"""
        return (
            f"请总结知识库 {kb_id} 中与以下主题有关的技术资料。\n"
            f"主题：{topic}\n\n"
            f"先调用 search_knowledge_base，将 kb_ids 设为只包含 {kb_id!r} 的列表，以主题为查询。"
            "需要核对上下文时，用命中的 chunkId 调用 get_chunk_context，"
            f"或用命中的 docId 读取 myrag://kb/{kb_id}/doc/{{doc_id}}。\n"
            "按概述、关键技术要点、证据缺口组织总结。每条技术结论都必须在行内标注"
            "文档标题和命中位置（章节、页码或切片 ID）。缺失或相互冲突的证据须明确说明。"
        )

    @server.prompt()
    def qa_with_citations(question: str, kb_ids: str = "") -> str:
        """检索知识库并根据可引用的证据回答问题。"""
        kb_ids = kb_ids.strip()
        scope = (
            f"将逗号分隔的知识库 ID {kb_ids!r} 拆成列表，作为 kb_ids。"
            if kb_ids
            else "先调用 list_knowledge_bases，选择与问题相关的知识库 ID 作为 kb_ids。"
        )
        return (
            f"请回答以下问题。\n问题：{question}\n\n"
            f"{scope}调用 search_knowledge_base，以问题为查询检索证据。"
            "严格根据检索到的证据回答，每条实质性陈述都须附行内出处，注明文档标题和"
            "命中位置（章节、页码或切片 ID）。如果证据不足以回答，明确拒答并指出缺失的证据。"
        )

    @server.resource("myrag://kb/{kb_id}/doc/{doc_id}", mime_type="text/markdown")
    def read_document(kb_id: str, doc_id: str) -> str:
        """读取文档元信息和按原文顺序排列的父切片。"""
        document = services.get_document(db, doc_id=doc_id)
        if document.kb_id != kb_id:
            raise ingestion.NotFoundError(f"文档 {doc_id} 不属于知识库 {kb_id}")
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
    db.init_schema()
    async with open_model_runtime(settings, db) as runtime:
        # 独立进程每次读取当前向量，Web 进程写入时无需跨进程通知缓存失效。
        await create_mcp_server(db, lambda: runtime).run_stdio_async()


if __name__ == "__main__":
    asyncio.run(main())
