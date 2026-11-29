from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from pathlib import Path
from sqlite3 import Connection, Row

import httpx
import numpy as np

from myrag.chunker import ChunkData, build_child_chunks, chunk_document
from myrag.config import Settings
from myrag.db import Database, utc_now
from myrag.llm import LLMClient, LLMNotConfiguredError, LLMRequestError
from myrag.models import DocumentOut, KnowledgeBaseReindexOut
from myrag.parsers import ParseError, parse_file_bytes, parse_html
from myrag.retrieval import VectorIndexCache
from myrag.tokenizer import tokenize_for_index


class NotFoundError(Exception):
    """资源不存在。"""


class DuplicateDocumentError(Exception):
    """知识库内已有相同文件内容。"""


type _EmbeddingResult = tuple[list[bytes | None], int | None, str | None, str | None]


def _sanitize_filename(filename: str) -> str:
    name = Path(filename).name
    cleaned = re.sub(r"[^\w.\-]+", "_", name).strip("._")
    return cleaned or "document.bin"


def format_chunk_model_input(heading_path: tuple[str, ...] | list[str], text: str) -> str:
    if heading_path:
        return f"{' > '.join(heading_path)}\n\n{text}"
    return text


def row_to_document(row: object) -> DocumentOut:
    r = row  # sqlite3.Row
    return DocumentOut(
        id=r["id"],
        kb_id=r["kb_id"],
        title=r["title"],
        source_type=r["source_type"],
        source_url=r["source_url"],
        status=r["status"],
        error_message=r["error_message"],
        chunk_count=r["chunk_count"],
        created_at=r["created_at"],
        updated_at=r["updated_at"],
    )


async def _compute_embeddings(
    chunks: list[ChunkData],
    settings: Settings,
    llm_client: LLMClient,
) -> _EmbeddingResult:
    if not settings.embedding_configured or not chunks:
        return [None] * len(chunks), None, None, None

    inputs = [format_chunk_model_input(c.heading_path, c.text) for c in chunks]
    try:
        vectors = await llm_client.embed(inputs)
    except (LLMNotConfiguredError, LLMRequestError) as exc:
        return [None] * len(chunks), None, None, str(exc)

    blobs: list[bytes | None] = []
    dim = len(vectors[0]) if vectors else None
    for vec in vectors:
        arr = np.asarray(vec, dtype=np.float32)
        blobs.append(arr.tobytes())
    return blobs, dim, settings.embedding_model, None


def _store_chunks(
    conn: Connection,
    *,
    doc_id: str,
    kb_id: str,
    parents: list[ChunkData],
    children: list[ChunkData],
    embedding_result: _EmbeddingResult,
) -> None:
    embeddings, embedding_dim, embedding_model, _ = embedding_result
    parent_ids: dict[int, str] = {}
    all_embeddings = [None] * len(parents) + embeddings
    for chunk, emb_blob in zip([*parents, *children], all_embeddings, strict=True):
        chunk_id = str(uuid.uuid4())
        parent_id = None
        if chunk.parent_index is None:
            parent_ids[chunk.chunk_index] = chunk_id
        else:
            parent_id = parent_ids[chunk.parent_index]
        conn.execute(
            """
            INSERT INTO chunks (
                id, doc_id, kb_id, chunk_index, heading_path, text, locator_json,
                embedding, embedding_dim, embedding_model, parent_id, chunk_role
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                doc_id,
                kb_id,
                chunk.chunk_index,
                json.dumps(list(chunk.heading_path), ensure_ascii=False),
                chunk.text,
                json.dumps(chunk.locator, ensure_ascii=False),
                emb_blob,
                embedding_dim if emb_blob is not None else None,
                embedding_model if emb_blob is not None else None,
                parent_id,
                chunk.chunk_role,
            ),
        )
        if chunk.chunk_role == "parent":
            continue
        tokens = tokenize_for_index(format_chunk_model_input(chunk.heading_path, chunk.text))
        conn.execute(
            "INSERT INTO chunks_fts (chunk_id, kb_id, doc_id, tokens) VALUES (?, ?, ?, ?)",
            (chunk_id, kb_id, doc_id, tokens),
        )


def require_knowledge_base(conn: Connection, kb_id: str) -> None:
    kb = conn.execute("SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
    if kb is None:
        raise NotFoundError("知识库不存在")


def _check_knowledge_base(db: Database, kb_id: str) -> None:
    with db.connect() as conn:
        require_knowledge_base(conn, kb_id)


def _check_file_hash(db: Database, kb_id: str, content_hash: str) -> None:
    with db.connect() as conn:
        require_knowledge_base(conn, kb_id)
        existing = conn.execute(
            "SELECT title FROM documents "
            "WHERE kb_id = ? AND content_hash = ? AND status != 'FAILED' LIMIT 1",
            (kb_id, content_hash),
        ).fetchone()
    if existing is not None:
        raise DuplicateDocumentError(f"知识库中已存在相同内容文档「{existing['title']}」")


def mark_stale_documents(conn: Connection, embedding_model: str) -> None:
    # 旧库的扁平切片没有子块，新库的父块通常不存向量。
    conn.execute(
        """
        UPDATE documents SET status = 'STALE', updated_at = ?
        WHERE status = 'READY' AND EXISTS (
            SELECT 1 FROM chunks AS c
            WHERE c.doc_id = documents.id
              AND (c.embedding IS NOT NULL OR c.chunk_role = 'child' OR NOT EXISTS (
                  SELECT 1 FROM chunks AS child WHERE child.parent_id = c.id
              ))
              AND (CASE WHEN c.embedding IS NOT NULL THEN COALESCE(c.embedding_model, '')
                   END) IS NOT NULLIF(?, '')
        )
        """,
        (utc_now(), embedding_model),
    )


def _prepare_new_document(
    content: bytes,
    *,
    kb_id: str,
    doc_id: str,
    filename: str,
    source_url: str | None,
    title: str | None,
) -> tuple[str, str, str, list[ChunkData]]:
    if source_url is None:
        parsed = parse_file_bytes(filename, content)
        doc_title = title or Path(filename).stem or filename
        rel_path = f"{kb_id}/{doc_id}_{_sanitize_filename(filename)}"
        empty_chunk_error = "文档切分后没有可用片段"
    else:
        parsed = parse_html(content, source_url=source_url)
        doc_title = title or parsed.detected_title or source_url
        rel_path = f"{kb_id}/{doc_id}.html"
        empty_chunk_error = "网页切分后没有可用片段"

    chunks = chunk_document(parsed)
    if not chunks:
        raise ParseError(empty_chunk_error)

    return parsed.source_type, doc_title.strip()[:200], rel_path, chunks


def _insert_document(
    db: Database,
    *,
    kb_id: str,
    doc_id: str,
    title: str,
    source_type: str,
    source_url: str | None,
    rel_path: str,
    files_dir: Path,
    content: bytes,
    content_hash: str,
    parents: list[ChunkData],
    children: list[ChunkData],
    embedding_result: _EmbeddingResult,
    vector_cache: VectorIndexCache | None,
) -> DocumentOut:
    _, _, _, embed_error = embedding_result
    now = utc_now()
    status = "FAILED" if embed_error else "READY"

    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, kb_id, title, source_type, source_url, file_path,
                content_hash, status, error_message, chunk_count, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                kb_id,
                title,
                source_type,
                source_url,
                rel_path,
                content_hash,
                status,
                embed_error,
                len(parents),
                now,
                now,
            ),
        )
        _store_chunks(
            conn,
            doc_id=doc_id,
            kb_id=kb_id,
            parents=parents,
            children=children,
            embedding_result=embedding_result,
        )
        conn.execute("UPDATE knowledge_bases SET updated_at = ? WHERE id = ?", (now, kb_id))
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        assert row is not None
        file_path = files_dir / rel_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)
    if vector_cache is not None:
        vector_cache.invalidate(kb_id)
    return row_to_document(row)


async def _ingest_document(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    kb_id: str,
    content: bytes,
    content_hash: str,
    title: str | None,
    filename: str = "",
    source_url: str | None = None,
    vector_cache: VectorIndexCache | None = None,
) -> DocumentOut:
    doc_id = str(uuid.uuid4())
    source_type, doc_title, rel_path, parents = await asyncio.to_thread(
        _prepare_new_document,
        content,
        kb_id=kb_id,
        doc_id=doc_id,
        filename=filename,
        source_url=source_url,
        title=title,
    )
    children = await asyncio.to_thread(build_child_chunks, parents)
    embedding_result = await _compute_embeddings(children, settings, llm_client)
    return await asyncio.to_thread(
        _insert_document,
        db,
        kb_id=kb_id,
        doc_id=doc_id,
        title=doc_title,
        source_type=source_type,
        source_url=source_url,
        rel_path=rel_path,
        files_dir=settings.files_dir,
        content=content,
        content_hash=content_hash,
        parents=parents,
        children=children,
        embedding_result=embedding_result,
        vector_cache=vector_cache,
    )


async def ingest_file(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    kb_id: str,
    filename: str,
    content: bytes,
    title: str | None = None,
    vector_cache: VectorIndexCache | None = None,
) -> DocumentOut:
    if not content:
        raise ParseError("上传的文件为空")

    content_hash = await asyncio.to_thread(lambda: hashlib.sha256(content).hexdigest())
    await asyncio.to_thread(_check_file_hash, db, kb_id, content_hash)
    return await _ingest_document(
        db,
        settings,
        llm_client,
        kb_id=kb_id,
        content=content,
        content_hash=content_hash,
        title=title,
        filename=filename,
        vector_cache=vector_cache,
    )


async def fetch_url_bytes(url: str) -> tuple[bytes, str]:
    if not url.startswith(("http://", "https://")):
        raise ParseError("只支持 http:// 或 https:// 网页链接")
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(20.0),
        headers={"User-Agent": "MyRAG/0.1 (Personal Knowledge Base)"},
    ) as client:
        try:
            resp = await client.get(url)
        except httpx.HTTPError as exc:
            raise ParseError(f"抓取网页失败: {exc}") from exc
        if resp.status_code >= 400:
            raise ParseError(f"网页返回错误状态码: {resp.status_code}")
        return resp.content, str(resp.url)


async def ingest_url(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    kb_id: str,
    url: str,
    title: str | None = None,
    vector_cache: VectorIndexCache | None = None,
) -> DocumentOut:
    await asyncio.to_thread(_check_knowledge_base, db, kb_id)
    content, final_url = await fetch_url_bytes(url.strip())
    return await _ingest_document(
        db,
        settings,
        llm_client,
        kb_id=kb_id,
        content=content,
        content_hash=hashlib.sha256(content).hexdigest(),
        title=title,
        source_url=final_url,
        vector_cache=vector_cache,
    )


def _chunk_web(content: bytes, source_url: str | None) -> list[ChunkData]:
    return chunk_document(parse_html(content, source_url=source_url))


def _load_reindex_source(
    db: Database, settings: Settings, doc_id: str
) -> tuple[Row, list[ChunkData] | None]:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            raise NotFoundError("文档不存在")

    source_type = row["source_type"]
    source_url = row["source_url"]
    rel_path = row["file_path"]
    file_path = settings.files_dir / rel_path if rel_path else None

    if file_path is None or not file_path.exists():
        if source_type == "web" and source_url:
            return row, None
        raise ParseError("原始文件已丢失，无法重建索引")

    content = file_path.read_bytes()
    if source_type == "web":
        return row, _chunk_web(content, source_url)

    ext = {"markdown": ".md", "txt": ".txt", "pdf": ".pdf", "docx": ".docx"}.get(
        source_type, file_path.suffix
    )
    return row, chunk_document(parse_file_bytes(f"doc{ext}", content))


def _replace_document_chunks(
    db: Database,
    doc_id: str,
    kb_id: str,
    parents: list[ChunkData],
    children: list[ChunkData],
    embedding_result: _EmbeddingResult,
    vector_cache: VectorIndexCache | None,
) -> DocumentOut:
    _, _, _, embed_error = embedding_result
    now = utc_now()
    status = "FAILED" if embed_error else "READY"

    with db.connect() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        _store_chunks(
            conn,
            doc_id=doc_id,
            kb_id=kb_id,
            parents=parents,
            children=children,
            embedding_result=embedding_result,
        )
        conn.execute(
            """
            UPDATE documents
            SET status = ?, error_message = ?, chunk_count = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, embed_error, len(parents), now, doc_id),
        )
        conn.execute("UPDATE knowledge_bases SET updated_at = ? WHERE id = ?", (now, kb_id))
        updated = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        assert updated is not None
    if vector_cache is not None:
        vector_cache.invalidate(kb_id)
    return row_to_document(updated)


async def reindex_document(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    doc_id: str,
    vector_cache: VectorIndexCache | None = None,
) -> DocumentOut:
    row, parents = await asyncio.to_thread(_load_reindex_source, db, settings, doc_id)
    if parents is None:
        content, final_url = await fetch_url_bytes(row["source_url"])
        parents = await asyncio.to_thread(_chunk_web, content, final_url)

    children = await asyncio.to_thread(build_child_chunks, parents)
    embedding_result = await _compute_embeddings(children, settings, llm_client)
    return await asyncio.to_thread(
        _replace_document_chunks,
        db,
        doc_id,
        row["kb_id"],
        parents,
        children,
        embedding_result,
        vector_cache,
    )


def list_reindex_documents(
    db: Database, kb_id: str | None, *, stale_only: bool = False
) -> list[Row]:
    with db.connect() as conn:
        if kb_id is not None:
            require_knowledge_base(conn, kb_id)
        scope = "kb_id = ?" if kb_id is not None else "1"
        stale = "AND status = 'STALE'" if stale_only else ""
        return conn.execute(
            f"SELECT id, title FROM documents WHERE {scope} {stale} ORDER BY created_at ASC",
            () if kb_id is None else (kb_id,),
        ).fetchall()


async def reindex_task_document(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    doc_id: str,
    vector_cache: VectorIndexCache,
) -> DocumentOut:
    with db.connect() as conn:
        row = conn.execute(
            "UPDATE documents SET status = 'INDEXING', error_message = NULL, updated_at = ? "
            "WHERE id = ? RETURNING kb_id",
            (utc_now(), doc_id),
        ).fetchone()
        if row is None:
            raise NotFoundError("文档不存在")
    vector_cache.invalidate(row["kb_id"])
    try:
        return await reindex_document(
            db, settings, llm_client, doc_id=doc_id, vector_cache=vector_cache
        )
    except asyncio.CancelledError:
        _mark_document_failed(db, doc_id, "重建任务已取消", vector_cache)
        raise
    except Exception as exc:
        _mark_document_failed(db, doc_id, str(exc), vector_cache)
        raise


def _mark_document_failed(
    db: Database, doc_id: str, error_message: str, vector_cache: VectorIndexCache | None
) -> DocumentOut:
    with db.connect() as conn:
        conn.execute(
            "UPDATE documents SET status = 'FAILED', error_message = ?, updated_at = ? "
            "WHERE id = ?",
            (error_message, utc_now(), doc_id),
        )
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            raise NotFoundError("文档不存在")
    if vector_cache is not None:
        vector_cache.invalidate(row["kb_id"])
    return row_to_document(row)


async def reindex_knowledge_base(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    kb_id: str,
    vector_cache: VectorIndexCache | None = None,
) -> KnowledgeBaseReindexOut:
    rows = await asyncio.to_thread(list_reindex_documents, db, kb_id)
    documents: list[DocumentOut] = []
    for row in rows:
        doc_id = row["id"]
        try:
            document = await reindex_document(
                db, settings, llm_client, doc_id=doc_id, vector_cache=vector_cache
            )
        except ParseError as exc:
            document = await asyncio.to_thread(
                _mark_document_failed, db, doc_id, str(exc), vector_cache
            )
        documents.append(document)

    succeeded = sum(document.status == "READY" for document in documents)
    return KnowledgeBaseReindexOut(
        kb_id=kb_id,
        total=len(documents),
        succeeded=succeeded,
        failed=len(documents) - succeeded,
        documents=documents,
    )


def delete_document(
    db: Database, settings: Settings, *, doc_id: str, vector_cache: VectorIndexCache | None = None
) -> None:
    with db.connect() as conn:
        row = conn.execute(
            "SELECT id, kb_id, file_path FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError("文档不存在")
        rel_path = row["file_path"]
        conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        conn.execute(
            "UPDATE knowledge_bases SET updated_at = ? WHERE id = ?",
            (utc_now(), row["kb_id"]),
        )
    if vector_cache is not None:
        vector_cache.invalidate(row["kb_id"])
    if rel_path:
        target = settings.files_dir / rel_path
        if target.exists():
            target.unlink(missing_ok=True)


def delete_knowledge_base(
    db: Database, settings: Settings, *, kb_id: str, vector_cache: VectorIndexCache | None = None
) -> None:
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        require_knowledge_base(conn, kb_id)
        conn.execute("DELETE FROM chunks_fts WHERE kb_id = ?", (kb_id,))
        conn.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))

        conversations = conn.execute("SELECT id, kb_ids_json FROM conversations").fetchall()
        now = utc_now()
        for conversation in conversations:
            kb_ids = json.loads(conversation["kb_ids_json"])
            if kb_id not in kb_ids:
                continue
            remaining = [item for item in kb_ids if item != kb_id]
            if remaining:
                conn.execute(
                    "UPDATE conversations SET kb_ids_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(remaining, ensure_ascii=False), now, conversation["id"]),
                )
            else:
                conn.execute("DELETE FROM conversations WHERE id = ?", (conversation["id"],))

    if vector_cache is not None:
        vector_cache.invalidate(kb_id)
    kb_dir = settings.files_dir / kb_id
    if kb_dir.exists():
        for item in kb_dir.iterdir():
            item.unlink(missing_ok=True)
        kb_dir.rmdir()
