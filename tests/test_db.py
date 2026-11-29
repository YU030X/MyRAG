from __future__ import annotations

from myrag.db import Database


def test_init_schema_migrates_legacy_message_trace(tmp_path) -> None:
    db = Database(tmp_path / "legacy.db")
    with db.connect() as conn:
        conn.executescript(
            """
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY,
                kb_ids_json TEXT NOT NULL,
                title TEXT,
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT NOT NULL DEFAULT '[]',
                insufficient_evidence INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            INSERT INTO conversations (id, kb_ids_json, created_at, updated_at)
            VALUES ('conv', '[]', '2026-01-01', '2026-01-01');
            INSERT INTO messages (id, conversation_id, role, content, created_at)
            VALUES ('old', 'conv', 'assistant', '历史回答', '2026-01-01');
            """
        )

    db.init_schema()
    trace_json = '[{"step":"rewrite","status":"skipped","durationMs":0,"summary":"首轮提问"}]'
    with db.connect() as conn:
        old = conn.execute("SELECT content, trace_json FROM messages WHERE id = 'old'").fetchone()
        assert tuple(old) == ("历史回答", "[]")
        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, role, content, created_at, trace_json)
            VALUES ('new', 'conv', 'assistant', '新回答', '2026-01-02', ?)
            """,
            (trace_json,),
        )

    db.init_schema()
    with db.connect() as conn:
        columns = [row["name"] for row in conn.execute("PRAGMA table_info(messages)")]
        assert columns.count("trace_json") == 1
        rows = conn.execute("SELECT trace_json FROM messages ORDER BY created_at").fetchall()
        assert [row["trace_json"] for row in rows] == ["[]", trace_json]


def test_init_schema_migrates_legacy_chunks_and_preserves_indexed_data(tmp_path) -> None:
    db = Database(tmp_path / "legacy.db")
    with db.connect() as conn:
        conn.executescript(
            """
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                kb_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading_path TEXT NOT NULL DEFAULT '[]',
                text TEXT NOT NULL,
                locator_json TEXT NOT NULL,
                embedding BLOB,
                embedding_dim INTEGER,
                embedding_model TEXT
            );
            INSERT INTO chunks (id, doc_id, kb_id, chunk_index, text, locator_json, embedding)
            VALUES ('old', 'doc', 'kb', 0, 'old text', '{"type":"txt"}', X'0000803F');
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED, kb_id UNINDEXED, doc_id UNINDEXED, tokens,
                tokenize="unicode61 tokenchars '._-'"
            );
            INSERT INTO chunks_fts VALUES ('old', 'kb', 'doc', 'old text');
            """
        )

    db.init_schema()
    db.init_schema()
    with db.connect() as conn:
        columns = [row["name"] for row in conn.execute("PRAGMA table_info(chunks)")]
        assert columns.count("parent_id") == columns.count("chunk_role") == 1
        (row,) = conn.execute(
            "SELECT text, locator_json, embedding, parent_id, chunk_role FROM chunks"
        )
        assert tuple(row) == ("old text", '{"type":"txt"}', b"\x00\x00\x80\x3f", None, "parent")
        assert conn.execute(
            "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'old'"
        ).fetchone()[0] == "old"
        indexes = {row["name"] for row in conn.execute("PRAGMA index_list(chunks)")}
        assert {"idx_chunks_parent_id", "idx_chunks_role"} <= indexes
        conn.execute(
            "INSERT INTO chunks (id, doc_id, kb_id, chunk_index, text, locator_json, "
            "parent_id, chunk_role) "
            "VALUES ('child', 'doc', 'kb', 0, 'child text', '{}', 'old', 'child')"
        )
        conn.execute("DELETE FROM chunks WHERE id = 'old'")
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
