from __future__ import annotations

import json
import re
import shutil
import uuid
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from sqlite3 import Connection, Row
from tempfile import SpooledTemporaryFile
from typing import Any, BinaryIO, Literal

from pydantic import ValidationError

from myrag.chat import format_locator_summary, require_assistant_message
from myrag.config import Settings
from myrag.db import (
    DOCUMENT_PATH_PREFIX_SQL,
    Database,
    decode_document_tags,
    document_path_prefix_params,
    utc_now,
)
from myrag.ingestion import NotFoundError, normalize_tags, row_to_document
from myrag.llm import LLMClient, Reranker
from myrag.models import (
    ApiModel,
    ChunkContextOut,
    ChunkOut,
    CitationItem,
    DocumentOut,
    KnowledgeBaseCreate,
    KnowledgeBaseImportOut,
    KnowledgeBaseOut,
    KnowledgeBaseUpdate,
    MessageOut,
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

_MAX_ARCHIVE_BYTES = 200 * 1024 * 1024
_ARCHIVE_BLOCK_BYTES = 64 * 1024


class _ArchiveDocument(ApiModel):
    title: str
    source_type: str
    source_url: str | None
    source_rel_path: str | None
    tags: list[str]
    content_hash: str
    filename: str
    archive_path: str
    stored_as_markdown: bool = False


class _ArchiveKnowledgeBase(ApiModel):
    name: str
    description: str


class _ArchiveManifest(ApiModel):
    version: int
    exported_at: str
    knowledge_base: _ArchiveKnowledgeBase
    documents: list[_ArchiveDocument]


def _safe_stem(name: str, fallback: str) -> str:
    stem = re.sub(r"[^\w.-]+", "_", name).strip("._")
    stem = stem.encode("utf-8")[:160].decode("utf-8", "ignore").rstrip(" .")
    if re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]", stem.split(".", 1)[0], re.I):
        stem = f"_{stem}"
    return stem or fallback


def export_conversation_markdown(db: Database, *, conv_id: str) -> tuple[str, str]:
    with db.connect() as conn:
        conversation = conn.execute(
            "SELECT title, kb_ids_json FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        if conversation is None:
            raise NotFoundError("会话不存在")
        kb_ids = json.loads(conversation["kb_ids_json"])
        kb_names = {
            row["id"]: row["name"]
            for row in conn.execute(
                "SELECT id, name FROM knowledge_bases WHERE id IN (SELECT value FROM json_each(?))",
                (conversation["kb_ids_json"],),
            )
        }
        messages = conn.execute(
            """
            SELECT role, content, citations_json
            FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC
            """,
            (conv_id,),
        ).fetchall()

    title = " ".join((conversation["title"] or "").split()) or "未命名对话"
    scope = "、".join(kb_names[kb_id] for kb_id in kb_ids if kb_id in kb_names) or "无"
    sections = [f"# {title}", f"- 知识库：{scope}\n- 导出时间：{utc_now()}"]
    turn = 0
    for message in messages:
        if message["role"] == "user":
            turn += 1
            sections.append(f"## 第 {turn} 轮\n\n### 用户提问")
        else:
            sections.append("### 助手回答")
        sections.append(message["content"].strip())
        if message["role"] == "assistant":
            citations = [CitationItem(**item) for item in json.loads(message["citations_json"])]
            if citations:
                sections.append("#### 引用出处")
            for item in citations:
                locator = format_locator_summary(item.locator)
                excerpt = (item.highlight or item.quote).strip()
                quote = "".join(f"\n  > {line}" for line in excerpt.splitlines())
                sections.append(
                    f"- [{item.display_label}] {item.document_title} · {locator}{quote}"
                )
    return f"{_safe_stem(title, 'conversation')}.md", "\n\n".join(sections) + "\n"


def message_from_row(row: Row) -> MessageOut:
    return MessageOut(
        id=row["id"],
        conversation_id=row["conversation_id"],
        role=row["role"],
        content=row["content"],
        citations=json.loads(row["citations_json"]),
        trace=json.loads(row["trace_json"]),
        insufficient_evidence=bool(row["insufficient_evidence"]),
        created_at=row["created_at"],
        feedback=row["feedback"],
        feedback_note=row["feedback_note"],
    )


def update_message_feedback(
    db: Database, *, conv_id: str, msg_id: str, feedback: str | None, note: str | None
) -> MessageOut:
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        require_assistant_message(conn, conv_id=conv_id, msg_id=msg_id)
        row = conn.execute(
            "UPDATE messages SET feedback = ?, feedback_note = ? WHERE id = ? RETURNING *",
            (feedback, note if feedback is not None else None, msg_id),
        ).fetchone()
        return message_from_row(row)


def export_feedback_eval_dataset(
    db: Database,
    *,
    feedback: Literal["retrieval_miss", "helpful", "all"] = "retrieval_miss",
    kb_id: str | None = None,
) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT m.id, m.conversation_id, m.citations_json, m.feedback, m.feedback_note,
                   previous.content AS query
            FROM messages AS m
            JOIN conversations AS c ON c.id = m.conversation_id
            JOIN messages AS previous ON previous.rowid = (
                SELECT p.rowid FROM messages AS p
                WHERE p.conversation_id = m.conversation_id
                  AND (p.created_at, p.rowid) < (m.created_at, m.rowid)
                ORDER BY p.created_at DESC, p.rowid DESC LIMIT 1
            )
            WHERE m.role = 'assistant'
              AND previous.role = 'user'
              AND m.feedback IN ('retrieval_miss', 'helpful')
              AND (:feedback = 'all' OR m.feedback = :feedback)
              AND (:kb_id IS NULL OR EXISTS (
                  SELECT 1 FROM json_each(c.kb_ids_json) WHERE value = :kb_id
              ))
            ORDER BY m.created_at ASC, m.rowid ASC
            """,
            {"feedback": feedback, "kb_id": kb_id},
        ).fetchall()

    samples = []
    for index, row in enumerate(rows, start=1):
        citations = json.loads(row["citations_json"])
        citation = CitationItem.model_validate(citations[0]) if citations else None
        snippet = ""
        if citation is not None:
            snippet = (citation.highlight or "").strip() or citation.quote.strip()[:200].rstrip()
        samples.append(
            {
                "id": f"fb{index:02d}",
                "query": row["query"],
                "expectedDoc": citation.document_title if citation is not None else None,
                "expectedSnippets": [snippet] if snippet else [],
                "expectRefusal": False,
                "category": "feedback",
                "feedback": row["feedback"],
                "note": row["feedback_note"],
                "conversationId": row["conversation_id"],
                "messageId": row["id"],
            }
        )
    return samples


def _is_env_path(path: str) -> bool:
    return any(
        part.lower() == ".env" or part.lower().startswith(".env.")
        for part in path.replace("\\", "/").split("/")
    )


def _check_archive_secrets(data: bytes, secrets: set[bytes]) -> None:
    if any(secret in data for secret in secrets):
        raise ValueError("备份内容包含已配置的 API Key，无法导出")


def _write_archive_file(
    archive: zipfile.ZipFile, archive_path: str, source: Path, secrets: set[bytes], remaining: int
) -> int:
    overlap_size = max(map(len, secrets), default=1) - 1
    tail = b""
    size = 0
    with source.open("rb") as original, archive.open(archive_path, "w") as member:
        while block := original.read(_ARCHIVE_BLOCK_BYTES):
            size += len(block)
            if size > remaining:
                raise ValueError("备份解压后的总大小不能超过 200 MB")
            data = tail + block
            _check_archive_secrets(data, secrets)
            member.write(block)
            tail = data[-overlap_size:] if overlap_size else b""
    return size


def export_knowledge_base_archive(
    db: Database, settings: Settings, *, kb_id: str
) -> tuple[str, BinaryIO]:
    files_dir = settings.files_dir.resolve()
    api_keys = (
        settings.llm_api_key.strip(),
        settings.embedding_api_key.strip(),
        settings.rerank_api_key.strip(),
    )
    secrets = {key.encode("utf-8") for key in api_keys if key}
    output = SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    try:
        with db.connect() as conn, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            kb = _get_knowledge_base(conn, kb_id)
            rows = conn.execute(
                """
                SELECT id, title, source_type, source_url, source_rel_path, file_path,
                       tags_json, content_hash
                FROM documents WHERE kb_id = ? ORDER BY created_at, id
                """,
                (kb_id,),
            )
            documents = []
            total = 0
            for index, row in enumerate(rows, start=1):
                stored_path = row["file_path"] or ""
                original_name = Path(stored_path).name.removeprefix(f"{row['id']}_")
                candidate = (files_dir / stored_path).resolve() if stored_path else None
                if (
                    _is_env_path(stored_path)
                    or _is_env_path(original_name)
                    or _is_env_path(row["source_rel_path"] or "")
                    or (candidate is not None and _is_env_path(candidate.name))
                ):
                    raise ValueError("备份包含环境配置文件，无法导出")
                local = (
                    candidate
                    if candidate and candidate.is_relative_to(files_dir) and candidate.is_file()
                    else None
                )
                if local:
                    filename = _safe_stem(original_name, "document")
                    archive_path = f"files/{index}_{filename}"
                    total += _write_archive_file(
                        archive, archive_path, local, secrets, _MAX_ARCHIVE_BYTES - total
                    )
                else:
                    filename = f"{_safe_stem(row['title'], 'document')}.md"
                    archive_path = f"files/{index}_{filename}"
                    chunks = conn.execute(
                        """
                        SELECT text FROM chunks WHERE doc_id = ? AND chunk_role = 'parent'
                        ORDER BY chunk_index, rowid
                        """,
                        (row["id"],),
                    )
                    markdown = "\n\n".join(chunk["text"] for chunk in chunks)
                    if markdown.strip():
                        data = (markdown + "\n").encode("utf-8")
                        total += len(data)
                        if total > _MAX_ARCHIVE_BYTES:
                            raise ValueError("备份解压后的总大小不能超过 200 MB")
                        _check_archive_secrets(data, secrets)
                        archive.writestr(archive_path, data)
                document = _ArchiveDocument(
                    title=row["title"],
                    source_type=row["source_type"],
                    source_url=row["source_url"],
                    source_rel_path=row["source_rel_path"],
                    tags=decode_document_tags(row["tags_json"]),
                    content_hash=row["content_hash"],
                    filename=filename,
                    archive_path=archive_path,
                    stored_as_markdown=local is None,
                )
                documents.append(document.model_dump(by_alias=True, exclude_defaults=True))

            manifest = {
                "version": 1,
                "exportedAt": utc_now(),
                "knowledgeBase": {"name": kb.name, "description": kb.description},
                "documents": documents,
            }
            manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
            if total + len(manifest_text) > _MAX_ARCHIVE_BYTES:
                raise ValueError("备份解压后的总大小不能超过 200 MB")
            escaped_secrets = {
                json.dumps(key, ensure_ascii=False)[1:-1].encode("utf-8")
                for key in api_keys if key
            }
            _check_archive_secrets(manifest_text, secrets | escaped_secrets)
            archive.writestr("manifest.json", manifest_text)
        output.seek(0)
    except BaseException:
        output.close()
        raise
    return f"{_safe_stem(kb.name, 'knowledge-base')}.zip", output


def _validate_archive_path(path: str) -> None:
    if (
        not path or path.startswith("/") or "\\" in path or ":" in path or "\0" in path
        or any(part in {"", ".", ".."} for part in path.removesuffix("/").split("/"))
    ):
        raise ValueError("ZIP 归档包含不安全的路径")


def _load_archive_manifest(archive: zipfile.ZipFile) -> _ArchiveManifest:
    members: set[str] = set()
    total = 0
    for member in archive.infolist():
        _validate_archive_path(member.orig_filename)
        if _is_env_path(member.filename):
            raise ValueError("ZIP 归档包含环境配置文件")
        if member.filename in members:
            raise ValueError("ZIP 归档包含重复的文件路径")
        if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("ZIP 归档仅支持无压缩或 Deflate 压缩")
        members.add(member.filename)
        total += member.file_size
        if total > _MAX_ARCHIVE_BYTES:
            raise ValueError("ZIP 解压后的总大小不能超过 200 MB")
    if "manifest.json" not in members:
        raise ValueError("ZIP 归档缺少 manifest.json")
    try:
        manifest = _ArchiveManifest.model_validate_json(archive.read("manifest.json"), strict=True)
    except ValidationError as exc:
        raise ValueError("manifest.json 格式无效") from exc
    if manifest.version != 1:
        raise ValueError("不支持的备份版本")
    document_paths: set[str] = set()
    for document in manifest.documents:
        path = document.archive_path
        _validate_archive_path(path)
        if _is_env_path(document.filename) or _is_env_path(document.source_rel_path or ""):
            raise ValueError("ZIP 归档包含环境配置文件")
        if not path.startswith("files/") or path.endswith("/"):
            raise ValueError("备份文档路径必须指向 files/ 下的文件")
        if path in document_paths:
            raise ValueError("备份文档引用了重复的文件路径")
        document_paths.add(path)
    if archive.testzip() is not None:
        raise ValueError("ZIP 归档校验失败")
    return manifest


def import_knowledge_base_archive(
    db: Database, settings: Settings, *, file: BinaryIO, name: str | None = None
) -> KnowledgeBaseImportOut:
    try:
        with zipfile.ZipFile(file) as archive:
            manifest = _load_archive_manifest(archive)
            return _restore_archive(db, settings, archive, manifest, name)
    except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error) as exc:
        raise ValueError("ZIP 归档损坏或无法读取") from exc


def _restore_archive(
    db: Database,
    settings: Settings,
    archive: zipfile.ZipFile,
    manifest: _ArchiveManifest,
    name: str | None,
) -> KnowledgeBaseImportOut:
    body = KnowledgeBaseCreate(
        name=(name if name is not None else manifest.knowledge_base.name).strip(),
        description=manifest.knowledge_base.description,
    )
    kb_id = str(uuid.uuid4())
    now = utc_now()
    directory = settings.files_dir / kb_id
    directory.mkdir(parents=True)
    warnings = []
    documents = []
    try:
        for document in manifest.documents:
            try:
                member = archive.getinfo(document.archive_path)
            except KeyError:
                warnings.append(f"「{document.title}」缺少备份文件，已跳过")
                continue
            doc_id = str(uuid.uuid4())
            filename = _safe_stem(PurePosixPath(document.filename).name, "document")
            if document.stored_as_markdown and not filename.lower().endswith(".md"):
                filename += ".md"
            stored_name = f"{doc_id}_{filename}"
            with archive.open(member) as source, (directory / stored_name).open("xb") as target:
                shutil.copyfileobj(source, target, _ARCHIVE_BLOCK_BYTES)
            documents.append((
                doc_id, kb_id, document.title,
                "markdown" if document.stored_as_markdown else document.source_type,
                document.source_url, document.source_rel_path, f"{kb_id}/{stored_name}",
                document.content_hash, json.dumps(document.tags, ensure_ascii=False), now, now,
            ))

        with db.connect() as conn:
            conn.execute(
                "INSERT INTO knowledge_bases (id, name, description, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (kb_id, body.name, body.description, now, now),
            )
            conn.executemany(
                """
                INSERT INTO documents (
                    id, kb_id, title, source_type, source_url, source_rel_path, file_path,
                    content_hash, tags_json, status, chunk_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'STALE', 0, ?, ?)
                """,
                documents,
            )
            knowledge_base = _get_knowledge_base(conn, kb_id)
    except BaseException:
        shutil.rmtree(directory)
        raise

    return KnowledgeBaseImportOut(
        knowledge_base=knowledge_base,
        imported_documents=len(documents),
        skipped_documents=len(warnings),
        warnings=warnings,
    )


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
