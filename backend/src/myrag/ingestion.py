from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

import httpx
import numpy as np

from myrag.chunker import ChunkData, chunk_document
from myrag.config import Settings
from myrag.db import Database, utc_now
from myrag.llm import LLMClient, LLMNotConfiguredError, LLMRequestError
from myrag.models import ChunkOut, DocumentOut
from myrag.parsers import ParseError, parse_file_bytes, parse_html
from myrag.tokenizer import tokenize_for_index


class NotFoundError(Exception):
    """资源不存在。"""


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
) -> tuple[list[bytes | None], int | None, str | None, str | None]:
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
    conn: object,
    *,
    doc_id: str,
    kb_id: str,
    chunks: list[ChunkData],
    embeddings: list[bytes | None],
    embedding_dim: int | None,
    embedding_model: str | None,
) -> None:
    for chunk, emb_blob in zip(chunks, embeddings, strict=True):
        chunk_id = str(uuid.uuid4())
        conn.execute(  # type: ignore[attr-defined]
            """
            INSERT INTO chunks (
                id, doc_id, kb_id, chunk_index, heading_path, text, locator_json,
                embedding, embedding_dim, embedding_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )
        tokens = tokenize_for_index(format_chunk_model_input(chunk.heading_path, chunk.text))
        conn.execute(  # type: ignore[attr-defined]
            "INSERT INTO chunks_fts (chunk_id, kb_id, doc_id, tokens) VALUES (?, ?, ?, ?)",
            (chunk_id, kb_id, doc_id, tokens),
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
) -> DocumentOut:
    if not content:
        raise ParseError("上传的文件为空")

    with db.connect() as conn:
        kb = conn.execute("SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
        if kb is None:
            raise NotFoundError("知识库不存在")

    parsed = parse_file_bytes(filename, content)
    chunks = chunk_document(parsed)
    if not chunks:
        raise ParseError("文档切分后没有可用片段")

    doc_id = str(uuid.uuid4())
    doc_title = (title or Path(filename).stem or filename).strip()[:200]
    content_hash = hashlib.sha256(content).hexdigest()

    kb_dir = settings.files_dir / kb_id
    kb_dir.mkdir(parents=True, exist_ok=True)
    rel_path = f"{kb_id}/{doc_id}_{_sanitize_filename(filename)}"
    file_path = settings.files_dir / rel_path
    file_path.write_bytes(content)

    embeddings, dim, model_name, embed_error = await _compute_embeddings(
        chunks, settings, llm_client
    )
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
                doc_title,
                parsed.source_type,
                None,
                rel_path,
                content_hash,
                status,
                embed_error,
                len(chunks),
                now,
                now,
            ),
        )
        _store_chunks(
            conn,
            doc_id=doc_id,
            kb_id=kb_id,
            chunks=chunks,
            embeddings=embeddings,
            embedding_dim=dim,
            embedding_model=model_name,
        )
        conn.execute("UPDATE knowledge_bases SET updated_at = ? WHERE id = ?", (now, kb_id))
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        assert row is not None
        return row_to_document(row)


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
) -> DocumentOut:
    with db.connect() as conn:
        kb = conn.execute("SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
        if kb is None:
            raise NotFoundError("知识库不存在")

    content, final_url = await fetch_url_bytes(url.strip())
    parsed = parse_html(content, source_url=final_url)
    chunks = chunk_document(parsed)
    if not chunks:
        raise ParseError("网页切分后没有可用片段")

    doc_id = str(uuid.uuid4())
    doc_title = (title or parsed.detected_title or final_url).strip()[:200]
    content_hash = hashlib.sha256(content).hexdigest()

    kb_dir = settings.files_dir / kb_id
    kb_dir.mkdir(parents=True, exist_ok=True)
    rel_path = f"{kb_id}/{doc_id}.html"
    (settings.files_dir / rel_path).write_bytes(content)

    embeddings, dim, model_name, embed_error = await _compute_embeddings(
        chunks, settings, llm_client
    )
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
                doc_title,
                "web",
                final_url,
                rel_path,
                content_hash,
                status,
                embed_error,
                len(chunks),
                now,
                now,
            ),
        )
        _store_chunks(
            conn,
            doc_id=doc_id,
            kb_id=kb_id,
            chunks=chunks,
            embeddings=embeddings,
            embedding_dim=dim,
            embedding_model=model_name,
        )
        conn.execute("UPDATE knowledge_bases SET updated_at = ? WHERE id = ?", (now, kb_id))
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        assert row is not None
        return row_to_document(row)


async def reindex_document(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    doc_id: str,
) -> DocumentOut:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            raise NotFoundError("文档不存在")

    kb_id = row["kb_id"]
    source_type = row["source_type"]
    source_url = row["source_url"]
    rel_path = row["file_path"]
    file_path = settings.files_dir / rel_path if rel_path else None

    if source_type == "web" and source_url and (file_path is None or not file_path.exists()):
        content, final_url = await fetch_url_bytes(source_url)
        parsed = parse_html(content, source_url=final_url)
    else:
        if file_path is None or not file_path.exists():
            raise ParseError("原始文件已丢失，无法重建索引")
        content = file_path.read_bytes()
        if source_type == "web":
            parsed = parse_html(content, source_url=source_url)
        else:
            ext = {"markdown": ".md", "txt": ".txt", "pdf": ".pdf", "docx": ".docx"}.get(
                source_type, file_path.suffix
            )
            parsed = parse_file_bytes(f"doc{ext}", content)

    chunks = chunk_document(parsed)
    embeddings, dim, model_name, embed_error = await _compute_embeddings(
        chunks, settings, llm_client
    )
    now = utc_now()
    status = "FAILED" if embed_error else "READY"

    with db.connect() as conn:
        conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        _store_chunks(
            conn,
            doc_id=doc_id,
            kb_id=kb_id,
            chunks=chunks,
            embeddings=embeddings,
            embedding_dim=dim,
            embedding_model=model_name,
        )
        conn.execute(
            """
            UPDATE documents
            SET status = ?, error_message = ?, chunk_count = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, embed_error, len(chunks), now, doc_id),
        )
        conn.execute("UPDATE knowledge_bases SET updated_at = ? WHERE id = ?", (now, kb_id))
        updated = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        assert updated is not None
        return row_to_document(updated)


def delete_document(db: Database, settings: Settings, *, doc_id: str) -> None:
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
    if rel_path:
        target = settings.files_dir / rel_path
        if target.exists():
            target.unlink(missing_ok=True)


def delete_knowledge_base(db: Database, settings: Settings, *, kb_id: str) -> None:
    with db.connect() as conn:
        row = conn.execute("SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
        if row is None:
            raise NotFoundError("知识库不存在")
        conn.execute("DELETE FROM chunks_fts WHERE kb_id = ?", (kb_id,))
        conn.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))

    kb_dir = settings.files_dir / kb_id
    if kb_dir.exists():
        for item in kb_dir.iterdir():
            item.unlink(missing_ok=True)
        kb_dir.rmdir()


def list_document_chunks(db: Database, *, doc_id: str) -> list[ChunkOut]:
    with db.connect() as conn:
        doc = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if doc is None:
            raise NotFoundError("文档不存在")
        rows = conn.execute(
            """
            SELECT id, chunk_index, heading_path, text, locator_json,
                   embedding IS NOT NULL AS has_emb
            FROM chunks
            WHERE doc_id = ?
            ORDER BY chunk_index ASC
            """,
            (doc_id,),
        ).fetchall()
    return [
        ChunkOut(
            id=r["id"],
            chunk_index=r["chunk_index"],
            heading_path=json.loads(r["heading_path"]),
            text=r["text"],
            locator=json.loads(r["locator_json"]),
            has_embedding=bool(r["has_emb"]),
        )
        for r in rows
    ]
