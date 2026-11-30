from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from anyio import create_task_group
from anyio.lowlevel import checkpoint
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

from myrag import services
from myrag.chat import InvalidMessageError, ask, ask_stream, regenerate, regenerate_stream
from myrag.config import Settings, get_settings, mask_secret
from myrag.db import Database, utc_now
from myrag.ingestion import (
    DuplicateDocumentError,
    NotFoundError,
    SyncDirectoryError,
    delete_document,
    delete_knowledge_base,
    ingest_file,
    ingest_web_url,
    mark_stale_documents,
    normalize_sync_dir,
    reindex_document,
    reindex_knowledge_base,
    require_knowledge_base,
    sync_folder,
)
from myrag.llm import (
    LLMClient,
    LLMNotConfiguredError,
    LLMRequestError,
    OpenAICompatibleClient,
    OpenAICompatibleReranker,
    Reranker,
)
from myrag.mcp_server import create_mcp_server
from myrag.models import (
    AskRequest,
    ChunkOut,
    ConversationCreate,
    ConversationOut,
    ConversationUpdate,
    DocumentOut,
    DocumentUpdate,
    FolderSyncResultOut,
    KnowledgeBaseCreate,
    KnowledgeBaseImportOut,
    KnowledgeBaseOut,
    KnowledgeBaseReindexOut,
    KnowledgeBaseUpdate,
    MessageFeedbackRequest,
    MessageOut,
    ModelSettingsOut,
    ModelSettingsUpdate,
    ModelTestRequest,
    ModelTestResponse,
    RegenerateRequest,
    ReindexTaskRequest,
    SearchRequest,
    SearchResponse,
    StatusResponse,
    TaskOut,
    WebIngestRequest,
)
from myrag.parsers import ParseError
from myrag.retrieval import VectorIndexCache
from myrag.runtime import ModelRuntime, open_model_runtime
from myrag.tasks import TaskManager


def _default_frontend_dist() -> Path:
    return Path(__file__).resolve().parents[3] / "frontend" / "dist"


def _attachment(filename: str, fallback: str) -> dict[str, str]:
    return {
        "Content-Disposition": f'attachment; filename="{fallback}"; '
        f"filename*=UTF-8''{quote(filename, safe='')}"
    }


def _row_to_conv(row: Any) -> ConversationOut:
    return ConversationOut(
        id=row["id"],
        kb_ids=json.loads(row["kb_ids_json"]),
        title=row["title"],
        pinned=bool(row["pinned"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _settings_to_out(s: Settings) -> ModelSettingsOut:
    return ModelSettingsOut(
        llm_base_url=s.llm_base_url,
        llm_model=s.llm_model,
        llm_api_key_set=bool(s.llm_api_key.strip()),
        llm_api_key_masked=mask_secret(s.llm_api_key),
        llm_configured=s.llm_configured,
        embedding_base_url=s.embedding_base_url,
        embedding_model=s.embedding_model,
        embedding_api_key_set=bool(s.embedding_api_key.strip()),
        embedding_api_key_masked=mask_secret(s.embedding_api_key),
        embedding_configured=s.embedding_configured,
        rerank_base_url=s.rerank_base_url,
        rerank_model=s.rerank_model,
        rerank_api_key_set=bool(s.rerank_api_key.strip()),
        rerank_api_key_masked=mask_secret(s.rerank_api_key),
        rerank_configured=s.rerank_configured,
        rerank_min_score=s.rerank_min_score,
        retrieval_top_k=s.retrieval_top_k,
        retrieval_min_score=s.retrieval_min_score,
        contextual_retrieval_enabled=s.contextual_retrieval_enabled,
    )


def _validate_optional_http_url(url: str, label: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned and not cleaned.startswith(("http://", "https://")):
        raise HTTPException(status_code=422, detail=f"{label} 必须以 http:// 或 https:// 开头")
    return cleaned


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class _ChatStreamingResponse(StreamingResponse):
    body_iterator: AsyncGenerator[str, None]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Listen while the model is between chunks, even on ASGI 2.4+.
        async with aclosing(self.body_iterator), create_task_group() as tasks:
            async def cancel_on_disconnect() -> None:
                await self.listen_for_disconnect(receive)
                tasks.cancel_scope.cancel()

            async def send_chunk(message: Message) -> None:
                try:
                    await send(message)
                except OSError:
                    tasks.cancel_scope.cancel()
                    await checkpoint()

            tasks.start_soon(cancel_on_disconnect)
            try:
                await self.stream_response(send_chunk)
            finally:
                tasks.cancel_scope.cancel()


def _chat_stream_response(events: AsyncGenerator[dict[str, Any], None]) -> _ChatStreamingResponse:
    async def event_generator() -> AsyncGenerator[str, None]:
        async with aclosing(events):
            try:
                async for item in events:
                    yield _format_sse(item["event"], item["data"])
            except NotFoundError as exc:
                yield _format_sse("error", {"message": str(exc)})

    return _ChatStreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    frontend_dist: Path | None = None,
    *,
    reranker: Reranker | None = None,
    sync_poll_seconds: float = 30.0,
) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.db_path)

    @asynccontextmanager
    async def indexing() -> AsyncIterator[tuple[Settings, LLMClient]]:
        # 设置变更与索引写入串行，避免生成中的旧向量在标旧之后写回。
        async with app.state.index_lock:
            yield app.state.settings, app.state.llm_client

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db.init_schema()
        async with (
            open_model_runtime(cfg, db, llm_client, reranker) as runtime,
            mcp_server.session_manager.run(),
        ):
            app.state.settings = runtime.settings
            app.state.db = db
            app.state.llm_client = runtime.llm_client
            app.state.owns_llm_client = llm_client is None
            app.state.reranker = runtime.reranker
            app.state.owns_reranker = reranker is None
            app.state.index_lock = asyncio.Lock()
            tasks = TaskManager(
                db, app.state.vector_cache, indexing, sync_poll_seconds=sync_poll_seconds
            )
            app.state.tasks = tasks
            tasks.start()
            try:
                yield
            finally:
                await tasks.stop()

    app = FastAPI(title="MyRAG 个人知识库", version="0.1.0", lifespan=lifespan)
    app.state.vector_cache = VectorIndexCache()

    def current_model_runtime() -> ModelRuntime:
        return ModelRuntime(app.state.settings, app.state.llm_client, app.state.reranker)

    mcp_server = create_mcp_server(
        db,
        current_model_runtime,
        app.state.vector_cache,
        get_write_lock=lambda: app.state.index_lock,
    )
    # Mount 会匹配 /mcp/ 下的子路径，这里直接委派精确路径以保留 /mcp。
    app.router.routes.append(Route("/mcp", mcp_server.streamable_http_app(), name="mcp"))

    @app.exception_handler(NotFoundError)
    async def handle_not_found(_req: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(InvalidMessageError)
    async def handle_invalid_message(_req: Request, exc: InvalidMessageError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(DuplicateDocumentError)
    async def handle_duplicate(_req: Request, exc: DuplicateDocumentError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(SyncDirectoryError)
    async def handle_sync_directory(_req: Request, exc: SyncDirectoryError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ParseError)
    async def handle_parse_error(_req: Request, exc: ParseError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(LLMNotConfiguredError)
    async def handle_llm_missing(_req: Request, exc: LLMNotConfiguredError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(LLMRequestError)
    async def handle_llm_error(_req: Request, exc: LLMRequestError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.get("/api/status", response_model=StatusResponse)
    async def get_status(request: Request) -> StatusResponse:
        s: Settings = request.app.state.settings
        with db.connect() as conn:
            stale_count = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status = 'STALE'"
            ).fetchone()[0]
        return StatusResponse(
            llm_configured=s.llm_configured,
            llm_model=s.llm_model,
            embedding_configured=s.embedding_configured,
            embedding_model=s.embedding_model,
            rerank_configured=s.rerank_configured,
            rerank_model=s.rerank_model,
            data_dir=str(s.data_dir),
            stale_document_count=stale_count,
        )

    @app.get("/api/settings", response_model=ModelSettingsOut)
    async def get_model_settings(request: Request) -> ModelSettingsOut:
        return _settings_to_out(request.app.state.settings)

    @app.put("/api/settings", response_model=ModelSettingsOut)
    async def update_model_settings(
        body: ModelSettingsUpdate, request: Request
    ) -> ModelSettingsOut:
        async with request.app.state.index_lock:
            return apply_model_settings(body, request)

    def apply_model_settings(body: ModelSettingsUpdate, request: Request) -> ModelSettingsOut:
        s: Settings = request.app.state.settings
        database: Database = request.app.state.db
        updates: dict[str, str] = {}

        if body.llm_base_url is not None:
            cleaned = _validate_optional_http_url(body.llm_base_url, "对话模型地址")
            if not cleaned:
                raise HTTPException(status_code=422, detail="对话模型地址不能为空")
            updates["llm_base_url"] = cleaned
        if body.llm_api_key is not None:
            updates["llm_api_key"] = body.llm_api_key.strip()
        if body.llm_model is not None:
            model_name = body.llm_model.strip()
            if not model_name:
                raise HTTPException(status_code=422, detail="对话模型名称不能为空")
            updates["llm_model"] = model_name

        if body.embedding_base_url is not None:
            updates["embedding_base_url"] = _validate_optional_http_url(
                body.embedding_base_url, "向量模型地址"
            )
        if body.embedding_api_key is not None:
            updates["embedding_api_key"] = body.embedding_api_key.strip()
        if body.embedding_model is not None:
            updates["embedding_model"] = body.embedding_model.strip()

        if body.rerank_base_url is not None:
            updates["rerank_base_url"] = _validate_optional_http_url(
                body.rerank_base_url, "重排模型地址"
            )
        if body.rerank_api_key is not None:
            updates["rerank_api_key"] = body.rerank_api_key.strip()
        if body.rerank_model is not None:
            updates["rerank_model"] = body.rerank_model.strip()
        if body.rerank_min_score is not None:
            updates["rerank_min_score"] = str(body.rerank_min_score)

        if body.retrieval_top_k is not None:
            updates["retrieval_top_k"] = str(body.retrieval_top_k)
        if body.retrieval_min_score is not None:
            updates["retrieval_min_score"] = str(body.retrieval_min_score)
        if body.contextual_retrieval_enabled is not None:
            updates["contextual_retrieval_enabled"] = str(body.contextual_retrieval_enabled).lower()

        new_cfg = s.apply_overrides(updates)
        with database.connect() as conn:
            database.save_settings_overrides(updates, conn=conn)
            if s.embedding_model != new_cfg.embedding_model:
                mark_stale_documents(conn, new_cfg.embedding_model)
        request.app.state.settings = new_cfg
        if any(
            getattr(s, field) != getattr(new_cfg, field)
            for field in (
                "embedding_model",
                "embedding_base_url",
                "embedding_api_key",
                "effective_embedding_base_url",
                "effective_embedding_api_key",
            )
        ):
            request.app.state.vector_cache.clear()

        client = request.app.state.llm_client
        if isinstance(client, OpenAICompatibleClient):
            client.update_config(
                llm_base_url=new_cfg.llm_base_url,
                llm_api_key=new_cfg.llm_api_key,
                llm_model=new_cfg.llm_model,
                embedding_base_url=new_cfg.effective_embedding_base_url,
                embedding_api_key=new_cfg.effective_embedding_api_key,
                embedding_model=new_cfg.embedding_model,
            )
        active_reranker = request.app.state.reranker
        if isinstance(active_reranker, OpenAICompatibleReranker):
            active_reranker.update_config(
                base_url=new_cfg.effective_rerank_base_url,
                api_key=new_cfg.effective_rerank_api_key,
                model=new_cfg.rerank_model,
            )
        return _settings_to_out(new_cfg)

    @app.post("/api/settings/test", response_model=ModelTestResponse)
    async def test_model_connection(body: ModelTestRequest, request: Request) -> ModelTestResponse:
        s: Settings = request.app.state.settings
        if body.target == "rerank":
            probe_reranker = None
            if request.app.state.owns_reranker:
                base_url = _validate_optional_http_url(
                    body.base_url if body.base_url is not None else s.rerank_base_url,
                    "重排模型地址",
                ) or s.llm_base_url
                key = body.api_key if body.api_key is not None else s.rerank_api_key
                llm_key = body.llm_api_key if body.llm_api_key is not None else s.llm_api_key
                probe_reranker = OpenAICompatibleReranker(
                    base_url=base_url,
                    api_key=key.strip() or llm_key,
                    model=body.model if body.model is not None else s.rerank_model,
                )
            active_reranker: Reranker = probe_reranker or request.app.state.reranker
            try:
                scores = await active_reranker.rerank(
                    "加班餐补是多少？", ["加班餐补为 50 元。", "员工每年有 10 天年假。"], top_n=2
                )
                if not scores:
                    return ModelTestResponse(ok=False, message="重排接口未返回分数")
                top_score = scores[0][1]
                return ModelTestResponse(
                    ok=True, message=f"重排连接正常（最高分 {top_score:.3f}）", top_score=top_score
                )
            except (LLMNotConfiguredError, LLMRequestError) as exc:
                return ModelTestResponse(ok=False, message=str(exc))
            finally:
                if probe_reranker is not None:
                    await probe_reranker.aclose()

        if not request.app.state.owns_llm_client:
            injected: LLMClient = request.app.state.llm_client
            try:
                if body.target == "llm":
                    await injected.chat([{"role": "user", "content": "ping"}], max_tokens=8)
                    return ModelTestResponse(ok=True, message="对话模型连接正常")
                vecs = await injected.embed(["connection test"])
                dim = len(vecs[0]) if vecs else 0
                return ModelTestResponse(
                    ok=True, message=f"向量模型连接正常（维度 {dim}）", dimension=dim
                )
            except (LLMNotConfiguredError, LLMRequestError) as exc:
                return ModelTestResponse(ok=False, message=str(exc))

        if body.target == "llm":
            base_url = _validate_optional_http_url(
                body.base_url if body.base_url is not None else s.llm_base_url,
                "对话模型地址",
            )
            api_key = (body.api_key if body.api_key is not None else s.llm_api_key).strip()
            model = (body.model if body.model is not None else s.llm_model).strip()
            probe = OpenAICompatibleClient(
                llm_base_url=base_url,
                llm_api_key=api_key,
                llm_model=model,
            )
            try:
                await probe.chat([{"role": "user", "content": "ping"}], max_tokens=8)
                return ModelTestResponse(ok=True, message=f"对话模型 {model} 连接正常")
            except (LLMNotConfiguredError, LLMRequestError) as exc:
                return ModelTestResponse(ok=False, message=str(exc))
            finally:
                await probe.aclose()

        emb_url = _validate_optional_http_url(
            body.base_url if body.base_url is not None else s.effective_embedding_base_url,
            "向量模型地址",
        )
        emb_key = (
            body.api_key if body.api_key is not None else s.effective_embedding_api_key
        ).strip()
        emb_model = (body.model if body.model is not None else s.embedding_model).strip()
        probe = OpenAICompatibleClient(
            llm_base_url=emb_url,
            llm_api_key=emb_key,
            llm_model=s.llm_model,
            embedding_base_url=emb_url,
            embedding_api_key=emb_key,
            embedding_model=emb_model,
        )
        try:
            vecs = await probe.embed(["connection test"])
            dim = len(vecs[0]) if vecs else 0
            return ModelTestResponse(
                ok=True,
                message=f"向量模型 {emb_model} 连接正常（维度 {dim}）",
                dimension=dim,
            )
        except (LLMNotConfiguredError, LLMRequestError) as exc:
            return ModelTestResponse(ok=False, message=str(exc))
        finally:
            await probe.aclose()

    # --- Knowledge Bases -----------------------------------------------------

    @app.get("/api/knowledge-bases", response_model=list[KnowledgeBaseOut])
    async def list_kbs(request: Request) -> list[KnowledgeBaseOut]:
        return services.list_knowledge_bases(request.app.state.db)

    @app.post(
        "/api/knowledge-bases",
        response_model=KnowledgeBaseOut,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_kb(body: KnowledgeBaseCreate, request: Request) -> KnowledgeBaseOut:
        sync_dir = await asyncio.to_thread(normalize_sync_dir, body.sync_dir)
        return services.create_knowledge_base(
            request.app.state.db, body=body, sync_dir=sync_dir
        )

    @app.post(
        "/api/knowledge-bases/import",
        response_model=KnowledgeBaseImportOut,
        status_code=status.HTTP_201_CREATED,
    )
    def import_kb(
        request: Request, file: UploadFile = File(...), name: str | None = Form(default=None)
    ) -> KnowledgeBaseImportOut:
        if not (file.filename or "").lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="请选择 .zip 备份文件")
        try:
            return services.import_knowledge_base_archive(
                db, request.app.state.settings, file=file.file, name=name
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/knowledge-bases/{kb_id}", response_model=KnowledgeBaseOut)
    async def get_kb(kb_id: str, request: Request) -> KnowledgeBaseOut:
        return services.get_knowledge_base(request.app.state.db, kb_id=kb_id)

    @app.get("/api/knowledge-bases/{kb_id}/export")
    async def export_kb(kb_id: str) -> StreamingResponse:
        try:
            async with indexing() as (settings, _):
                filename, archive = await asyncio.to_thread(
                    services.export_knowledge_base_archive, db, settings, kb_id=kb_id
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return StreamingResponse(
            iter(lambda: archive.read(64 * 1024), b""),
            media_type="application/zip",
            headers=_attachment(filename, "knowledge-base.zip"),
            background=BackgroundTask(archive.close),
        )

    @app.patch("/api/knowledge-bases/{kb_id}", response_model=KnowledgeBaseOut)
    async def update_kb(
        kb_id: str, body: KnowledgeBaseUpdate, request: Request
    ) -> KnowledgeBaseOut:
        if "sync_dir" in body.model_fields_set:
            async with indexing():
                sync_dir = await asyncio.to_thread(normalize_sync_dir, body.sync_dir)
                return services.update_knowledge_base(
                    db, kb_id=kb_id, body=body, sync_dir=sync_dir,
                )
        return services.update_knowledge_base(db, kb_id=kb_id, body=body)

    @app.post("/api/knowledge-bases/{kb_id}/sync", response_model=FolderSyncResultOut)
    async def sync_kb(kb_id: str, request: Request) -> FolderSyncResultOut:
        async with indexing() as (settings, client):
            return await sync_folder(
                db, settings, client, kb_id=kb_id, vector_cache=request.app.state.vector_cache
            )

    @app.post(
        "/api/knowledge-bases/{kb_id}/sync/async",
        response_model=TaskOut,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def sync_kb_async(kb_id: str, request: Request) -> TaskOut:
        return request.app.state.tasks.enqueue_folder_sync(kb_id)

    @app.delete("/api/knowledge-bases/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def remove_kb(kb_id: str, request: Request) -> None:
        async with indexing() as (settings, _):
            delete_knowledge_base(
                db, settings, kb_id=kb_id, vector_cache=request.app.state.vector_cache
            )

    @app.post("/api/knowledge-bases/{kb_id}/reindex", response_model=KnowledgeBaseReindexOut)
    async def reindex_kb(kb_id: str, request: Request) -> KnowledgeBaseReindexOut:
        async with indexing() as (settings, client):
            return await reindex_knowledge_base(
                db, settings, client, kb_id=kb_id, vector_cache=request.app.state.vector_cache
            )

    # --- Documents -----------------------------------------------------------

    @app.get("/api/knowledge-bases/{kb_id}/documents", response_model=list[DocumentOut])
    async def list_documents(
        kb_id: str,
        request: Request,
        q: str = "",
        tag: str = "",
        source_type: str = "",
        path_prefix: str = "",
    ) -> list[DocumentOut]:
        return services.list_documents(
            request.app.state.db,
            kb_id=kb_id,
            q=q,
            tag=tag,
            source_type=source_type,
            path_prefix=path_prefix,
        )

    @app.post(
        "/api/knowledge-bases/{kb_id}/documents",
        response_model=DocumentOut,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_document(
        kb_id: str,
        request: Request,
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
    ) -> DocumentOut:
        content = await file.read()
        async with indexing() as (settings, client):
            return await ingest_file(
                db,
                settings,
                client,
                kb_id=kb_id,
                filename=file.filename or "untitled.txt",
                content=content,
                title=title,
                vector_cache=request.app.state.vector_cache,
            )

    @app.post(
        "/api/knowledge-bases/{kb_id}/documents/batch",
        response_model=TaskOut,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def upload_documents_batch(
        kb_id: str, request: Request, files: list[UploadFile] = File(...)
    ) -> TaskOut:
        with db.connect() as conn:
            require_knowledge_base(conn, kb_id)
        # 请求结束后 UploadFile 会被关闭，队列持有文件内容。
        uploads = [(file.filename or "untitled.txt", await file.read()) for file in files]
        return request.app.state.tasks.enqueue_upload(kb_id, uploads)

    @app.post(
        "/api/knowledge-bases/{kb_id}/documents/web",
        response_model=DocumentOut,
        status_code=status.HTTP_201_CREATED,
    )
    async def import_web_document(
        kb_id: str, body: WebIngestRequest, request: Request
    ) -> DocumentOut:
        async with indexing() as (settings, client):
            return await ingest_web_url(
                db,
                settings,
                client,
                kb_id=kb_id,
                url=body.url,
                title=body.title,
                vector_cache=request.app.state.vector_cache,
            )

    @app.get("/api/documents/{doc_id}", response_model=DocumentOut)
    async def get_document(doc_id: str, request: Request) -> DocumentOut:
        return services.get_document(request.app.state.db, doc_id=doc_id)

    @app.patch("/api/documents/{doc_id}", response_model=DocumentOut)
    async def update_document(doc_id: str, body: DocumentUpdate, request: Request) -> DocumentOut:
        try:
            return services.update_document_tags(
                request.app.state.db, doc_id=doc_id, tags=body.tags
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/documents/{doc_id}/chunks", response_model=list[ChunkOut])
    async def get_document_chunks(doc_id: str, request: Request) -> list[ChunkOut]:
        return services.get_document_chunks(request.app.state.db, doc_id=doc_id)

    @app.get("/api/documents/{doc_id}/file")
    async def download_document_file(doc_id: str, request: Request) -> FileResponse:
        database: Database = request.app.state.db
        s: Settings = request.app.state.settings
        with database.connect() as conn:
            row = conn.execute(
                "SELECT title, source_type, file_path FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError("文档不存在")
        if not row["file_path"]:
            raise NotFoundError("该文档没有本地原文件")
        path = s.files_dir / row["file_path"]
        if not path.exists():
            raise NotFoundError("原文件不存在")
        return FileResponse(path, filename=path.name)

    @app.post("/api/documents/{doc_id}/reindex", response_model=DocumentOut)
    async def reindex_doc(doc_id: str, request: Request) -> DocumentOut:
        async with indexing() as (settings, client):
            return await reindex_document(
                db, settings, client, doc_id=doc_id, vector_cache=request.app.state.vector_cache
            )

    @app.delete("/api/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def remove_document(doc_id: str, request: Request) -> None:
        async with indexing() as (settings, _):
            delete_document(
                db, settings, doc_id=doc_id, vector_cache=request.app.state.vector_cache
            )

    # --- Tasks ---------------------------------------------------------------

    @app.get("/api/tasks", response_model=list[TaskOut])
    async def list_tasks(request: Request) -> list[TaskOut]:
        return request.app.state.tasks.list()

    @app.get("/api/tasks/{task_id}", response_model=TaskOut)
    async def get_task(task_id: str, request: Request) -> TaskOut:
        return request.app.state.tasks.get(task_id)

    @app.post("/api/tasks/reindex", response_model=TaskOut, status_code=status.HTTP_202_ACCEPTED)
    async def start_reindex_task(body: ReindexTaskRequest, request: Request) -> TaskOut:
        if not body.stale_only and body.kb_id is None:
            raise NotFoundError("知识库不存在")
        return request.app.state.tasks.enqueue_reindex(body.kb_id, stale_only=body.stale_only)

    # --- Search --------------------------------------------------------------

    @app.post("/api/search", response_model=SearchResponse, response_model_exclude_unset=True)
    async def search(body: SearchRequest, request: Request) -> SearchResponse:
        """显式传入任一策略参数（如 mode=auto）时，额外返回检索统计。"""
        result = await services.search_knowledge_base(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            kb_ids=body.kb_ids,
            query=body.query,
            doc_ids=body.doc_ids,
            source_types=body.source_types,
            path_prefix=body.path_prefix,
            tags=body.tags,
            top_k=body.top_k,
            search_mode=body.mode,
            rrf_k=body.rrf_k,
            retrieval_min_score=body.retrieval_min_score,
            use_rerank=body.use_rerank,
            rerank_min_score=body.rerank_min_score,
            map_to_parent=body.map_to_parent,
            expand_adjacent=body.expand_adjacent,
            reranker=request.app.state.reranker,
            vector_cache=request.app.state.vector_cache,
        )
        if body.model_fields_set - {"kb_ids", "query", "top_k"}:
            return result
        return SearchResponse(
            mode=result.mode,
            candidates=result.candidates,
            reranked=result.reranked,
            rerank_top_score=result.rerank_top_score,
            degraded_reason=result.degraded_reason,
        )

    # --- Conversations & QA --------------------------------------------------

    @app.get("/api/conversations", response_model=list[ConversationOut])
    async def list_conversations(request: Request) -> list[ConversationOut]:
        database: Database = request.app.state.db
        with database.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY pinned DESC, updated_at DESC"
            ).fetchall()
        return [_row_to_conv(r) for r in rows]

    @app.post(
        "/api/conversations",
        response_model=ConversationOut,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_conversation(body: ConversationCreate, request: Request) -> ConversationOut:
        database: Database = request.app.state.db
        kb_ids = list(dict.fromkeys(body.kb_ids))
        ph = ", ".join("?" for _ in kb_ids)
        with database.connect() as conn:
            found = conn.execute(
                f"SELECT id FROM knowledge_bases WHERE id IN ({ph})", kb_ids
            ).fetchall()
            if len(found) != len(kb_ids):
                raise HTTPException(status_code=404, detail="所选知识库不存在")
            conv_id = str(uuid.uuid4())
            now = utc_now()
            title = body.title.strip() if body.title and body.title.strip() else None
            conn.execute(
                """
                INSERT INTO conversations (id, kb_ids_json, title, pinned, created_at, updated_at)
                VALUES (?, ?, ?, 0, ?, ?)
                """,
                (conv_id, json.dumps(kb_ids), title, now, now),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return _row_to_conv(row)

    @app.patch("/api/conversations/{conv_id}", response_model=ConversationOut)
    async def update_conversation(
        conv_id: str, body: ConversationUpdate, request: Request
    ) -> ConversationOut:
        database: Database = request.app.state.db
        with database.connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if row is None:
                raise NotFoundError("会话不存在")
            title = body.title.strip() if body.title is not None else row["title"]
            pinned = int(body.pinned) if body.pinned is not None else row["pinned"]
            now = utc_now()
            conn.execute(
                "UPDATE conversations SET title = ?, pinned = ?, updated_at = ? WHERE id = ?",
                (title, pinned, now, conv_id),
            )
            updated = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
        return _row_to_conv(updated)

    @app.delete("/api/conversations/{conv_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_conversation(conv_id: str, request: Request) -> None:
        database: Database = request.app.state.db
        with database.connect() as conn:
            row = conn.execute("SELECT id FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if row is None:
                raise NotFoundError("会话不存在")
            conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))

    @app.get("/api/conversations/{conv_id}/export")
    def export_conversation(conv_id: str) -> Response:
        filename, markdown = services.export_conversation_markdown(db, conv_id=conv_id)
        return Response(
            content=markdown.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers=_attachment(filename, "conversation.md"),
        )

    @app.get("/api/feedback/eval-dataset")
    def export_feedback_eval_dataset(
        feedback: Literal["retrieval_miss", "helpful", "all"] = "retrieval_miss",
        kb_id: Annotated[str | None, Query(alias="kbId")] = None,
    ) -> JSONResponse:
        filename = "feedback-eval-dataset.json"
        return JSONResponse(
            services.export_feedback_eval_dataset(db, feedback=feedback, kb_id=kb_id),
            headers=_attachment(filename, filename),
        )

    @app.get("/api/conversations/{conv_id}/messages", response_model=list[MessageOut])
    async def list_messages(conv_id: str, request: Request) -> list[MessageOut]:
        database: Database = request.app.state.db
        with database.connect() as conn:
            conv = conn.execute("SELECT id FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if conv is None:
                raise NotFoundError("会话不存在")
            rows = conn.execute(
                """
                SELECT * FROM messages WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conv_id,),
            ).fetchall()
        return [services.message_from_row(row) for row in rows]

    @app.patch("/api/conversations/{conv_id}/messages/{msg_id}/feedback", response_model=MessageOut)
    def update_message_feedback(
        conv_id: str, msg_id: str, body: MessageFeedbackRequest
    ) -> MessageOut:
        return services.update_message_feedback(
            db, conv_id=conv_id, msg_id=msg_id, feedback=body.feedback, note=body.note
        )

    @app.post("/api/conversations/{conv_id}/messages", response_model=MessageOut)
    async def send_message(conv_id: str, body: AskRequest, request: Request) -> MessageOut:
        return await ask(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            conv_id=conv_id,
            question=body.question.strip(),
            doc_ids=body.doc_ids,
            source_types=body.source_types,
            path_prefix=body.path_prefix,
            tags=body.tags,
            use_rerank=body.use_rerank,
            reranker=request.app.state.reranker,
            vector_cache=request.app.state.vector_cache,
        )

    @app.post("/api/conversations/{conv_id}/messages/stream")
    async def send_message_stream(
        conv_id: str, body: AskRequest, request: Request
    ) -> StreamingResponse:
        events = ask_stream(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            conv_id=conv_id,
            question=body.question.strip(),
            doc_ids=body.doc_ids,
            source_types=body.source_types,
            path_prefix=body.path_prefix,
            tags=body.tags,
            use_rerank=body.use_rerank,
            reranker=request.app.state.reranker,
            vector_cache=request.app.state.vector_cache,
        )
        return _chat_stream_response(events)

    @app.post(
        "/api/conversations/{conv_id}/messages/{msg_id}/regenerate", response_model=MessageOut
    )
    async def regenerate_message(
        conv_id: str,
        msg_id: str,
        request: Request,
        body: Annotated[RegenerateRequest, Body(default_factory=RegenerateRequest)],
    ) -> MessageOut:
        return await regenerate(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            conv_id=conv_id,
            msg_id=msg_id,
            reranker=request.app.state.reranker,
            vector_cache=request.app.state.vector_cache,
            **body.model_dump(),
        )

    @app.post("/api/conversations/{conv_id}/messages/{msg_id}/regenerate/stream")
    async def regenerate_message_stream(
        conv_id: str,
        msg_id: str,
        request: Request,
        body: Annotated[RegenerateRequest, Body(default_factory=RegenerateRequest)],
    ) -> _ChatStreamingResponse:
        events = regenerate_stream(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            conv_id=conv_id,
            msg_id=msg_id,
            reranker=request.app.state.reranker,
            vector_cache=request.app.state.vector_cache,
            **body.model_dump(),
        )
        return _chat_stream_response(events)

    # --- Frontend SPA hosting ------------------------------------------------

    dist_dir = frontend_dist or _default_frontend_dist()
    assets_dir = dist_dir / "assets"
    index_file = dist_dir / "index.html"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> Any:
        if full_path.startswith(("api/", "mcp/")):
            raise HTTPException(status_code=404, detail="接口不存在")
        if index_file.is_file():
            return FileResponse(index_file)
        return HTMLResponse(
            "<h1>MyRAG 后端运行中</h1>"
            "<p>前端尚未构建，请运行 <code>cd frontend &amp;&amp; npm run build</code> "
            "或访问 <a href='/docs'>/docs</a> 查看接口。</p>"
        )

    return app
