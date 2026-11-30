from __future__ import annotations

import json
import uuid
from sqlite3 import Connection, Row
from typing import Literal

from myrag.config import Settings
from myrag.db import DOCUMENT_PATH_PREFIX_SQL, Database, document_path_prefix_params, utc_now
from myrag.ingestion import NotFoundError, normalize_tags, row_to_document
from myrag.llm import LLMClient, Reranker
from myrag.models import (
    ChunkContextOut,
    ChunkOut,
    DocumentOut,
    KnowledgeBaseCreate,
    KnowledgeBaseOut,
    KnowledgeBaseUpdate,
    SearchCandidateOut,
    SearchResponse,
    SyncSummaryOut,
)
from myrag.retrieval import VectorIndexCache, search_chunks

_KNOWLEDGE_BASE_STATS = """
SELECT kb.*,
       COUNT(DISTINCT d.id) AS document_count,
       COALESCE(SUM(d.chunk_count), 0) AS chunk_count
FROM knowledge_bases AS kb
LEFT JOIN documents AS d ON d.kb_id = kb.id
"""

_CHUNK_SELECT = """
SELECT id, doc_id, chunk_index, heading_path, text, context_prefix, locator_json,
       embedding IS NOT NULL OR EXISTS (
           SELECT 1 FROM chunks AS child
           WHERE child.parent_id = c.id AND child.embedding IS NOT NULL
       ) AS has_embedding
FROM chunks AS c
"""


def _row_to_knowledge_base(row: Row) -> KnowledgeBaseOut:
    data = dict(row)
    summary = data.pop("last_sync_summary_json")
    if summary is not None:
        data["last_sync_summary"] = SyncSummaryOut.model_validate_json(summary)
    return KnowledgeBaseOut.model_validate(data)


def list_knowledge_bases(db: Database) -> list[KnowledgeBaseOut]:
    with db.connect() as conn:
        rows = conn.execute(
            _KNOWLEDGE_BASE_STATS + "GROUP BY kb.id ORDER BY kb.updated_at DESC"
        ).fetchall()
    return [_row_to_knowledge_base(row) for row in rows]


def _get_knowledge_base(conn: Connection, kb_id: str) -> KnowledgeBaseOut:
    row = conn.execute(
        _KNOWLEDGE_BASE_STATS + "WHERE kb.id = ? GROUP BY kb.id", (kb_id,)
    ).fetchone()
    if row is None:
        raise NotFoundError("知识库不存在")
    return _row_to_knowledge_base(row)


def get_knowledge_base(db: Database, *, kb_id: str) -> KnowledgeBaseOut:
    with db.connect() as conn:
        return _get_knowledge_base(conn, kb_id)


def create_knowledge_base(
    db: Database, *, body: KnowledgeBaseCreate, sync_dir: str | None
) -> KnowledgeBaseOut:
    kb_id = str(uuid.uuid4())
    now = utc_now()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO knowledge_bases (
                id, name, description, sync_dir, sync_interval_minutes, sync_on_startup,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                kb_id, body.name.strip(), body.description.strip(), sync_dir,
                (body.sync_interval_minutes or None) if sync_dir else None,
                bool(sync_dir and body.sync_on_startup), now, now,
            ),
        )
        return _get_knowledge_base(conn, kb_id)


def update_knowledge_base(
    db: Database, *, kb_id: str, body: KnowledgeBaseUpdate, sync_dir: str | None = None
) -> KnowledgeBaseOut:
    fields = body.model_fields_set
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        current = conn.execute(
            "SELECT sync_dir, sync_interval_minutes, sync_on_startup "
            "FROM knowledge_bases WHERE id = ?",
            (kb_id,),
        ).fetchone()
        if current is None:
            raise NotFoundError("知识库不存在")
        if "sync_dir" not in fields:
            sync_dir = current["sync_dir"]
        interval = (
            body.sync_interval_minutes if "sync_interval_minutes" in fields
            else current["sync_interval_minutes"]
        )
        on_startup = (
            body.sync_on_startup if "sync_on_startup" in fields else current["sync_on_startup"]
        )
        conn.execute(
            """
            UPDATE knowledge_bases
            SET name = COALESCE(?, name), description = COALESCE(?, description),
                sync_dir = ?, sync_interval_minutes = ?, sync_on_startup = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                body.name.strip() if body.name is not None else None,
                body.description.strip() if body.description is not None else None,
                sync_dir,
                (interval or None) if sync_dir else None,
                bool(sync_dir and on_startup),
                utc_now(),
                kb_id,
            ),
        )
        return _get_knowledge_base(conn, kb_id)


def list_documents(
    db: Database,
    *,
    kb_id: str,
    q: str = "",
    tag: str = "",
    source_type: str = "",
    path_prefix: str = "",
) -> list[DocumentOut]:
    conditions = ["kb_id = ?"]
    params = [kb_id]
    if keyword := q.strip():
        conditions.append("title LIKE ?")
        params.append(f"%{keyword}%")
    if source := source_type.strip():
        conditions.append("source_type = ?")
        params.append(source)
    if path_prefix.strip():
        conditions.append(DOCUMENT_PATH_PREFIX_SQL)
        params.extend(document_path_prefix_params(path_prefix))
    with db.connect() as conn:
        kb = conn.execute("SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
        if kb is None:
            raise NotFoundError("知识库不存在")
        rows = conn.execute(
            f"SELECT * FROM documents WHERE {' AND '.join(conditions)} ORDER BY updated_at DESC",
            params,
        ).fetchall()
    documents = [row_to_document(row) for row in rows]
    if needle := tag.strip().lower():
        return [doc for doc in documents if any(value.lower() == needle for value in doc.tags)]
    return documents


def _get_document(conn: Connection, doc_id: str) -> DocumentOut:
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if row is None:
        raise NotFoundError("文档不存在")
    return row_to_document(row)


def get_document(db: Database, *, doc_id: str) -> DocumentOut:
    with db.connect() as conn:
        return _get_document(conn, doc_id)


def update_document_tags(db: Database, *, doc_id: str, tags: list[str]) -> DocumentOut:
    cleaned = normalize_tags(tags)
    with db.connect() as conn:
        conn.execute(
            "UPDATE documents SET tags_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(cleaned, ensure_ascii=False), utc_now(), doc_id),
        )
        return _get_document(conn, doc_id)


def _row_to_chunk(row: Row) -> ChunkOut:
    return ChunkOut(
        id=row["id"],
        chunk_index=row["chunk_index"],
        heading_path=json.loads(row["heading_path"]),
        text=row["text"],
        context_prefix=row["context_prefix"],
        locator=json.loads(row["locator_json"]),
        has_embedding=bool(row["has_embedding"]),
    )


def get_document_chunks(db: Database, *, doc_id: str) -> list[ChunkOut]:
    with db.connect() as conn:
        doc = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if doc is None:
            raise NotFoundError("文档不存在")
        rows = conn.execute(
            _CHUNK_SELECT + "WHERE doc_id = ? AND chunk_role = 'parent' ORDER BY chunk_index",
            (doc_id,),
        ).fetchall()
    return [_row_to_chunk(row) for row in rows]


def get_chunk_context(db: Database, *, chunk_id: str, window: int = 1) -> ChunkContextOut:
    """返回目标父块及同文档内的相邻父块，传入子块 ID 时先定位其父块。"""
    with db.connect() as conn:
        conn.execute("BEGIN")
        target = conn.execute(
            _CHUNK_SELECT + "WHERE id = (SELECT COALESCE(parent_id, id) FROM chunks WHERE id = ?)",
            (chunk_id,),
        ).fetchone()
        if target is None:
            raise NotFoundError("切片不存在")
        doc_id, index = target["doc_id"], target["chunk_index"]
        document = _get_document(conn, doc_id)
        rows = conn.execute(
            _CHUNK_SELECT
            + "WHERE doc_id = ? AND chunk_role = 'parent' "
            "AND chunk_index BETWEEN ? AND ? AND id != ? ORDER BY chunk_index",
            (doc_id, index - window, index + window, target["id"]),
        ).fetchall()
    return ChunkContextOut(
        document=document, chunk=_row_to_chunk(target), chunks=[_row_to_chunk(row) for row in rows]
    )


async def search_knowledge_base(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    kb_ids: list[str],
    query: str,
    doc_ids: list[str] | None = None,
    source_types: list[str] | None = None,
    path_prefix: str | None = None,
    tags: list[str] | None = None,
    top_k: int | None = None,
    search_mode: Literal["auto", "hybrid", "keyword", "vector"] = "auto",
    rrf_k: float | None = None,
    retrieval_min_score: float | None = None,
    use_rerank: bool | None = None,
    rerank_min_score: float | None = None,
    expand_adjacent: bool = False,
    map_to_parent: bool = True,
    reranker: Reranker | None = None,
    vector_cache: VectorIndexCache | None = None,
) -> SearchResponse:
    result = await search_chunks(
        db,
        settings,
        llm_client,
        kb_ids=kb_ids,
        query=query,
        doc_ids=doc_ids,
        source_types=source_types,
        path_prefix=path_prefix,
        tags=tags,
        top_k=top_k,
        search_mode=search_mode,
        rrf_k=60.0 if rrf_k is None else rrf_k,
        retrieval_min_score=retrieval_min_score,
        use_rerank=use_rerank,
        rerank_min_score=rerank_min_score,
        expand_adjacent=expand_adjacent,
        map_to_parent=map_to_parent,
        reranker=reranker,
        vector_cache=vector_cache,
    )
    return SearchResponse(
        mode=result.mode,
        candidates=[
            SearchCandidateOut.model_validate(chunk, from_attributes=True)
            for chunk in result.candidates
        ],
        reranked=result.reranked,
        rerank_top_score=result.rerank_top_score,
        degraded_reason=result.degraded_reason,
        keyword_hits=result.keyword_hits,
        vector_hits=result.vector_hits,
        rerank_input_count=result.rerank_input_count,
        rerank_kept_count=result.rerank_kept_count,
        filtered_out_count=result.filtered_out_count,
        retrieval_ms=result.retrieval_ms,
        rerank_ms=result.rerank_ms,
    )
