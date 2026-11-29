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
