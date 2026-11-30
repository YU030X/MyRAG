from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    sync_dir TEXT,
    sync_interval_minutes INTEGER,
    sync_on_startup INTEGER NOT NULL DEFAULT 0,
    last_synced_at TEXT,
    last_sync_summary_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_url TEXT,
    source_rel_path TEXT,
    file_path TEXT,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading_path TEXT NOT NULL DEFAULT '[]',
    text TEXT NOT NULL,
    context_prefix TEXT,
    locator_json TEXT NOT NULL,
    embedding BLOB,
    embedding_dim INTEGER,
    embedding_model TEXT,
    parent_id TEXT REFERENCES chunks(id) ON DELETE CASCADE,
    chunk_role TEXT NOT NULL DEFAULT 'parent'
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    kb_id UNINDEXED,
    doc_id UNINDEXED,
    tokens,
    tokenize="unicode61 tokenchars '._-'"
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    kb_ids_json TEXT NOT NULL,
    title TEXT,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    trace_json TEXT NOT NULL DEFAULT '[]',
    insufficient_evidence INTEGER NOT NULL DEFAULT 0,
    feedback TEXT,
    feedback_note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_kb_id ON documents(kb_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_documents_kb_hash ON documents(kb_id, content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_kb_id ON chunks(kb_id);
CREATE INDEX IF NOT EXISTS idx_messages_conv_id ON messages(conversation_id, created_at);
"""
DOCUMENT_PATH_PREFIX_SQL = "source_rel_path LIKE ? ESCAPE '!' AND instr(source_rel_path, ?) = 1"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def decode_document_tags(raw: str) -> list[str]:
    try:
        tags = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if isinstance(tags, list) and all(isinstance(tag, str) for tag in tags):
        return tags
    return []


def document_path_prefix_params(path_prefix: str) -> tuple[str, str]:
    parts = path_prefix.strip().replace("\\", "/").split("/")
    prefix = "".join(f"{part}/" for part in parts if part and part != ".")
    escaped = prefix.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    return f"{escaped}%", prefix


def _retry_busy[T](operation: Callable[[], T]) -> T:
    try:
        return operation()
    except sqlite3.OperationalError as exc:
        # BUSY_SNAPSHOT 等错误需要重开事务，不能重试单条语句。
        if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
            raise
        sleep(0.05)
        return operation()


class _Connection(sqlite3.Connection):
    def execute(self, sql: str, parameters=(), /) -> sqlite3.Cursor:
        execute = super().execute
        return _retry_busy(lambda: execute(sql, parameters))


class Database:
    """轻量 SQLite 封装：WAL 模式 + 外键约束 + FTS5 全文表。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            _retry_busy(lambda: conn.executescript(SCHEMA_SQL))
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_kb_hash ON documents(kb_id, content_hash)"
            )
            kb_columns = {row["name"] for row in conn.execute("PRAGMA table_info(knowledge_bases)")}
            for column, definition in (
                ("sync_dir", "TEXT"),
                ("sync_interval_minutes", "INTEGER"),
                ("sync_on_startup", "INTEGER NOT NULL DEFAULT 0"),
                ("last_synced_at", "TEXT"),
                ("last_sync_summary_json", "TEXT"),
            ):
                if column not in kb_columns:
                    conn.execute(f"ALTER TABLE knowledge_bases ADD COLUMN {column} {definition}")
            doc_columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
            if "source_rel_path" not in doc_columns:
                conn.execute("ALTER TABLE documents ADD COLUMN source_rel_path TEXT")
            if "tags_json" not in doc_columns:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_kb_rel_path "
                "ON documents(kb_id, source_rel_path)"
            )
            message_columns = {row["name"] for row in conn.execute("PRAGMA table_info(messages)")}
            for column, definition in (
                ("trace_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("feedback", "TEXT"),
                ("feedback_note", "TEXT"),
            ):
                if column not in message_columns:
                    conn.execute(f"ALTER TABLE messages ADD COLUMN {column} {definition}")
            chunk_columns = {row["name"] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "parent_id" not in chunk_columns:
                conn.execute(
                    "ALTER TABLE chunks ADD COLUMN parent_id TEXT REFERENCES chunks(id) "
                    "ON DELETE CASCADE"
                )
            if "chunk_role" not in chunk_columns:
                conn.execute(
                    "ALTER TABLE chunks ADD COLUMN chunk_role TEXT NOT NULL DEFAULT 'parent'"
                )
            if "context_prefix" not in chunk_columns:
                conn.execute("ALTER TABLE chunks ADD COLUMN context_prefix TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_parent_id ON chunks(parent_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_role "
                "ON chunks(doc_id, chunk_role, chunk_index)"
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, factory=_Connection)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            _retry_busy(conn.commit)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def load_settings_overrides(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def save_settings_overrides(
        self, updates: dict[str, str], *, conn: sqlite3.Connection | None = None
    ) -> None:
        if not updates:
            return
        now = utc_now()
        with (self.connect() if conn is None else nullcontext(conn)) as connection:
            for key, value in updates.items():
                connection.execute(
                    """
                    INSERT INTO app_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, now),
                )
