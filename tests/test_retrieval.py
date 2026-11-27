from __future__ import annotations

import asyncio

from myrag.db import Database
from myrag.ingestion import ingest_file
from myrag.retrieval import search_chunks
from myrag.tokenizer import build_fts5_query, tokenize_for_index

from tests.conftest import FakeLLMClient


def test_tokenizer_preserves_identifiers_and_handles_long_queries() -> None:
    indexed = tokenize_for_index("请检查 gpt-4 模型返回 error_code=503 的原因")
    assert "gpt-4" in indexed
    assert "error_code" in indexed

    fts_q = build_fts5_query('请问 "gpt-4" 的 error_code 是什么？(测试)')
    assert fts_q is not None
    assert '"gpt-4"' in fts_q
    assert '"error_code"' in fts_q
    assert " OR " in fts_q


def test_keyword_only_fallback_retrieval(make_settings) -> None:
    settings = make_settings(with_llm=False, with_embedding=False)
    settings.ensure_dirs()
    db = Database(settings.db_path)
    db.init_schema()
    llm = FakeLLMClient(embedding_enabled=False)

    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, description, created_at, updated_at) "
            "VALUES ('kb-1', '研发手册', '', '2026-01-01', '2026-01-01')"
        )

    async def run() -> None:
        await ingest_file(
            db,
            settings,
            llm,
            kb_id="kb-1",
            filename="guide.md",
            content=(
                "# 故障排查\n\n当系统出现 error_code 503 时，请检查 gpt-4 网关配额。\n".encode()
            ),
        )
        # 长自然语言问句（包含多个额外修饰词）仍可通过 OR 查询准确召回
        res = await search_chunks(
            db,
            settings,
            llm,
            kb_ids=["kb-1"],
            query="我想了解一下如果线上遇到了 error_code 报错该怎么处理网关",
        )
        assert res.mode == "keyword"
        assert len(res.candidates) == 1
        assert "gpt-4" in res.candidates[0].text

    asyncio.run(run())


def test_hybrid_retrieval_with_similarity_threshold(make_settings) -> None:
    settings = make_settings(with_llm=True, with_embedding=True)
    settings.retrieval_min_score = 0.4
    settings.ensure_dirs()
    db = Database(settings.db_path)
    db.init_schema()
    llm = FakeLLMClient(embedding_enabled=True)

    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, description, created_at, updated_at) "
            "VALUES ('kb-1', '行政制度', '', '2026-01-01', '2026-01-01')"
        )

    async def run() -> None:
        await ingest_file(
            db,
            settings,
            llm,
            kb_id="kb-1",
            filename="meal.md",
            content="# 补贴\n\n加班餐补每晚 50 元。\n".encode(),
        )
        await ingest_file(
            db,
            settings,
            llm,
            kb_id="kb-1",
            filename="leave.md",
            content="# 休假\n\n员工每年享有 10 天带薪年假。\n".encode(),
        )

        res = await search_chunks(db, settings, llm, kb_ids=["kb-1"], query="加班餐补多少")
        assert res.mode == "hybrid"
        assert res.candidates[0].document_title == "meal"

        # 完全无关问题：关键词无命中且向量相似度低于阈值时，直接返回空候选
        unrelated = await search_chunks(
            db, settings, llm, kb_ids=["kb-1"], query="火星探测器发射时间"
        )
        assert unrelated.candidates == []

    asyncio.run(run())
