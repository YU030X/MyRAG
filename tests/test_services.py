from __future__ import annotations

import asyncio

import pytest
from myrag import services
from myrag.db import Database
from myrag.ingestion import NotFoundError, ingest_file

from tests.conftest import FakeLLMClient


def test_services_read_and_search_without_an_app(make_settings) -> None:
    settings = make_settings(with_embedding=False)
    db = Database(settings.db_path)
    db.init_schema()
    llm = FakeLLMClient()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) "
            "VALUES ('kb-1', '运维笔记', '2026-01-01', '2026-01-01')"
        )
    doc = asyncio.run(
        ingest_file(
            db,
            settings,
            llm,
            kb_id="kb-1",
            filename="Runbook.md",
            content=b"# Prep\n\nChecklist\n\n# Deploy\n\nUse compose.\n\n# Verify\n\nInspect logs.",
        )
    )

    (kb,) = services.list_knowledge_bases(db)
    assert kb == services.get_knowledge_base(db, kb_id="kb-1")
    assert (kb.document_count, kb.chunk_count) == (1, 3)
    assert services.list_documents(db, kb_id=kb.id) == [doc]
    assert services.list_documents(db, kb_id=kb.id, q=" run ") == [doc]
    assert services.list_documents(db, kb_id=kb.id, q="missing") == []
    assert services.get_document(db, doc_id=doc.id) == doc

    before, target, after = services.get_document_chunks(db, doc_id=doc.id)
    assert [chunk.chunk_index for chunk in (before, target, after)] == [0, 1, 2]
    assert target.heading_path == ["Deploy"]
    assert target.locator["type"] == "markdown"
    assert target.has_embedding is False
    context = services.get_chunk_context(db, chunk_id=target.id)
    assert (context.document, context.chunk, context.chunks) == (doc, target, [before, after])
    assert services.get_chunk_context(db, chunk_id=before.id).chunks == [target]
    assert services.get_chunk_context(db, chunk_id=before.id, window=2).chunks == [target, after]
    assert services.get_chunk_context(db, chunk_id=target.id, window=0).chunks == []
    with pytest.raises(NotFoundError, match="切片不存在"):
        services.get_chunk_context(db, chunk_id="missing")

    search = asyncio.run(
        services.search_knowledge_base(db, settings, llm, kb_ids=[kb.id], query="compose", top_k=1)
    )
    assert search.mode == "keyword"
    (hit,) = search.candidates
    assert (hit.chunk_id, hit.doc_id, hit.text) == (target.id, doc.id, target.text)

    expanded = asyncio.run(
        services.search_knowledge_base(
            db, settings, llm, kb_ids=[kb.id], query="compose", top_k=1, expand_adjacent=True
        )
    )
    assert [hit.chunk_id for hit in expanded.candidates] == [target.id, before.id, after.id]
