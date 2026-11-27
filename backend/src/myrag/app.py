from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from myrag.chat import ask, ask_stream
from myrag.config import Settings, get_settings
from myrag.db import Database, utc_now
from myrag.ingestion import (
    NotFoundError,
    delete_document,
    delete_knowledge_base,
    ingest_file,
    ingest_url,
    list_document_chunks,
    reindex_document,
    row_to_document,
)
from myrag.llm import LLMClient, LLMNotConfiguredError, LLMRequestError, OpenAICompatibleClient
from myrag.models import (
    AskRequest,
    ChunkOut,
    CitationItem,
    ConversationCreate,
    ConversationOut,
    ConversationUpdate,
    DocumentOut,
    KnowledgeBaseCreate,
    KnowledgeBaseOut,
    KnowledgeBaseUpdate,
    MessageOut,
    SearchCandidateOut,
    SearchRequest,
    SearchResponse,
    StatusResponse,
    WebIngestRequest,
)
from myrag.parsers import ParseError
from myrag.retrieval import search_chunks


def _default_frontend_dist() -> Path:
    return Path(__file__).resolve().parents[3] / "frontend" / "dist"


def _row_to_kb(row: Any) -> KnowledgeBaseOut:
    return KnowledgeBaseOut(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        document_count=row["document_count"],
        chunk_count=row["chunk_count"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_conv(row: Any) -> ConversationOut:
    return ConversationOut(
        id=row["id"],
        kb_ids=json.loads(row["kb_ids_json"]),
        title=row["title"],
        pinned=bool(row["pinned"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.db_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_dirs()
        db.init_schema()
        owned_client = llm_client is None
        client: LLMClient = llm_client or OpenAICompatibleClient(
            llm_base_url=cfg.llm_base_url,
            llm_api_key=cfg.llm_api_key,
            llm_model=cfg.llm_model,
            embedding_base_url=cfg.effective_embedding_base_url,
            embedding_api_key=cfg.effective_embedding_api_key,
            embedding_model=cfg.embedding_model,
        )
        app.state.settings = cfg
        app.state.db = db
        app.state.llm_client = client
        try:
            yield
        finally:
            if owned_client:
                await client.aclose()

    app = FastAPI(title="MyRAG 个人知识库", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(NotFoundError)
    async def handle_not_found(_req: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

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
        return StatusResponse(
            llm_configured=s.llm_configured,
            llm_model=s.llm_model,
            embedding_configured=s.embedding_configured,
            embedding_model=s.embedding_model,
            data_dir=str(s.data_dir),
        )

    # --- Knowledge Bases -----------------------------------------------------

    @app.get("/api/knowledge-bases", response_model=list[KnowledgeBaseOut])
    async def list_kbs(request: Request) -> list[KnowledgeBaseOut]:
        database: Database = request.app.state.db
        with database.connect() as conn:
            rows = conn.execute(
                """
                SELECT kb.*,
                       COUNT(DISTINCT d.id) AS document_count,
                       COALESCE(SUM(d.chunk_count), 0) AS chunk_count
                FROM knowledge_bases AS kb
                LEFT JOIN documents AS d ON d.kb_id = kb.id
                GROUP BY kb.id
                ORDER BY kb.updated_at DESC
                """
            ).fetchall()
        return [_row_to_kb(r) for r in rows]

    @app.post(
        "/api/knowledge-bases",
        response_model=KnowledgeBaseOut,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_kb(body: KnowledgeBaseCreate, request: Request) -> KnowledgeBaseOut:
        database: Database = request.app.state.db
        kb_id = str(uuid.uuid4())
        now = utc_now()
        with database.connect() as conn:
            conn.execute(
                """
                INSERT INTO knowledge_bases (id, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (kb_id, body.name.strip(), body.description.strip(), now, now),
            )
        return KnowledgeBaseOut(
            id=kb_id,
            name=body.name.strip(),
            description=body.description.strip(),
            document_count=0,
            chunk_count=0,
            created_at=now,
            updated_at=now,
        )

    @app.patch("/api/knowledge-bases/{kb_id}", response_model=KnowledgeBaseOut)
    async def update_kb(
        kb_id: str, body: KnowledgeBaseUpdate, request: Request
    ) -> KnowledgeBaseOut:
        database: Database = request.app.state.db
        with database.connect() as conn:
            row = conn.execute("SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
            if row is None:
                raise NotFoundError("知识库不存在")
            name = body.name.strip() if body.name is not None else row["name"]
            desc = body.description.strip() if body.description is not None else row["description"]
            now = utc_now()
            conn.execute(
                "UPDATE knowledge_bases SET name = ?, description = ?, updated_at = ? WHERE id = ?",
                (name, desc, now, kb_id),
            )
            stats = conn.execute(
                """
                SELECT kb.*,
                       COUNT(DISTINCT d.id) AS document_count,
                       COALESCE(SUM(d.chunk_count), 0) AS chunk_count
                FROM knowledge_bases AS kb
                LEFT JOIN documents AS d ON d.kb_id = kb.id
                WHERE kb.id = ?
                GROUP BY kb.id
                """,
                (kb_id,),
            ).fetchone()
        return _row_to_kb(stats)

    @app.delete("/api/knowledge-bases/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def remove_kb(kb_id: str, request: Request) -> None:
        delete_knowledge_base(request.app.state.db, request.app.state.settings, kb_id=kb_id)

    # --- Documents -----------------------------------------------------------

    @app.get("/api/knowledge-bases/{kb_id}/documents", response_model=list[DocumentOut])
    async def list_documents(kb_id: str, request: Request, q: str = "") -> list[DocumentOut]:
        database: Database = request.app.state.db
        with database.connect() as conn:
            kb = conn.execute("SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
            if kb is None:
                raise NotFoundError("知识库不存在")
            keyword = q.strip()
            if keyword:
                rows = conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE kb_id = ? AND title LIKE ?
                    ORDER BY updated_at DESC
                    """,
                    (kb_id, f"%{keyword}%"),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE kb_id = ? ORDER BY updated_at DESC",
                    (kb_id,),
                ).fetchall()
        return [row_to_document(r) for r in rows]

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
        return await ingest_file(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            kb_id=kb_id,
            filename=file.filename or "untitled.txt",
            content=content,
            title=title,
        )

    @app.post(
        "/api/knowledge-bases/{kb_id}/documents/web",
        response_model=DocumentOut,
        status_code=status.HTTP_201_CREATED,
    )
    async def import_web_document(
        kb_id: str, body: WebIngestRequest, request: Request
    ) -> DocumentOut:
        return await ingest_url(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            kb_id=kb_id,
            url=body.url,
            title=body.title,
        )

    @app.get("/api/documents/{doc_id}", response_model=DocumentOut)
    async def get_document(doc_id: str, request: Request) -> DocumentOut:
        database: Database = request.app.state.db
        with database.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if row is None:
                raise NotFoundError("文档不存在")
        return row_to_document(row)

    @app.get("/api/documents/{doc_id}/chunks", response_model=list[ChunkOut])
    async def get_document_chunks(doc_id: str, request: Request) -> list[ChunkOut]:
        return list_document_chunks(request.app.state.db, doc_id=doc_id)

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
        return await reindex_document(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            doc_id=doc_id,
        )

    @app.delete("/api/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def remove_document(doc_id: str, request: Request) -> None:
        delete_document(request.app.state.db, request.app.state.settings, doc_id=doc_id)

    # --- Search --------------------------------------------------------------

    @app.post("/api/search", response_model=SearchResponse)
    async def search(body: SearchRequest, request: Request) -> SearchResponse:
        result = await search_chunks(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            kb_ids=body.kb_ids,
            query=body.query,
            top_k=body.top_k,
            expand_adjacent=False,
        )
        return SearchResponse(
            mode=result.mode,
            candidates=[
                SearchCandidateOut(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    kb_id=c.kb_id,
                    document_title=c.document_title,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    locator=c.locator,
                    vector_score=c.vector_score,
                    keyword_score=c.keyword_score,
                    fusion_score=c.fusion_score,
                )
                for c in result.candidates
            ],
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

    @app.get("/api/conversations/{conv_id}/messages", response_model=list[MessageOut])
    async def list_messages(conv_id: str, request: Request) -> list[MessageOut]:
        database: Database = request.app.state.db
        with database.connect() as conn:
            conv = conn.execute("SELECT id FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if conv is None:
                raise NotFoundError("会话不存在")
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conv_id,),
            ).fetchall()
        return [
            MessageOut(
                id=r["id"],
                conversation_id=r["conversation_id"],
                role=r["role"],
                content=r["content"],
                citations=[CitationItem(**c) for c in json.loads(r["citations_json"])],
                insufficient_evidence=bool(r["insufficient_evidence"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    @app.post("/api/conversations/{conv_id}/messages", response_model=MessageOut)
    async def send_message(conv_id: str, body: AskRequest, request: Request) -> MessageOut:
        return await ask(
            request.app.state.db,
            request.app.state.settings,
            request.app.state.llm_client,
            conv_id=conv_id,
            question=body.question.strip(),
        )

    @app.post("/api/conversations/{conv_id}/messages/stream")
    async def send_message_stream(
        conv_id: str, body: AskRequest, request: Request
    ) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            async for item in ask_stream(
                request.app.state.db,
                request.app.state.settings,
                request.app.state.llm_client,
                conv_id=conv_id,
                question=body.question.strip(),
            ):
                yield _format_sse(item["event"], item["data"])

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # --- Frontend SPA hosting ------------------------------------------------

    dist_dir = frontend_dist or _default_frontend_dist()
    assets_dir = dist_dir / "assets"
    index_file = dist_dir / "index.html"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> Any:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="接口不存在")
        if index_file.is_file():
            return FileResponse(index_file)
        return HTMLResponse(
            "<h1>MyRAG 后端运行中</h1>"
            "<p>前端尚未构建，请运行 <code>cd frontend &amp;&amp; npm run build</code> "
            "或访问 <a href='/docs'>/docs</a> 查看接口。</p>"
        )

    return app
