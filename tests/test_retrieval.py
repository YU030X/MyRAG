from __future__ import annotations

import asyncio
from threading import get_ident

import pytest
from myrag import ingestion, retrieval, services
from myrag.db import Database
from myrag.ingestion import ingest_file, reindex_document
from myrag.llm import LLMRequestError
from myrag.retrieval import search_chunks
from myrag.tokenizer import build_fts5_query, tokenize_for_index

from tests.conftest import FakeLLMClient, FakeReranker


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


def test_full_fts_results_expand_only_the_first_hit_and_skip_rerank_rejections(
    make_settings,
) -> None:
    settings = make_settings(with_embedding=False, with_rerank=True)
    db = Database(settings.db_path)
    db.init_schema()
    llm = FakeLLMClient()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) "
            "VALUES ('kb-1', '手册', '2026-01-01', '2026-01-01')"
        )

    async def run() -> None:
        guide = await ingest_file(
            db,
            settings,
            llm,
            kb_id="kb-1",
            filename="guide.md",
            content=(
                f"# Before\n\nbeta {'archived ' * 40}\n\n"
                "# Main\n\nalpha beta\n\n# After\n\ngamma"
            ).encode(),
        )
        other = await ingest_file(
            db,
            settings,
            llm,
            kb_id="kb-1",
            filename="other.md",
            content=b"# Match\n\nalpha\n\n# Neighbor\n\ndelta",
        )
        search = {"kb_ids": ["kb-1"], "query": "alpha beta", "top_k": 2}

        def positions(result):
            return [(chunk.doc_id, chunk.chunk_index) for chunk in result.candidates]

        limited = await search_chunks(db, settings, llm, **search, expand_adjacent=False)
        assert limited.keyword_hits == 3
        assert limited.adjacent_expanded_count == 0
        expected_hits = [(guide.id, 1), (other.id, 0)]
        assert positions(limited) == expected_hits

        expanded = await search_chunks(db, settings, llm, **search, expand_adjacent=True)
        assert positions(expanded) == [*expected_hits, (guide.id, 0), (guide.id, 2)]
        assert expanded.adjacent_expanded_count == 2

        reranker = FakeReranker((0.9, 0.8, 0.1))
        reranked = await search_chunks(
            db, settings, llm, **search, expand_adjacent=True, reranker=reranker
        )
        assert reranked.reranked and reranked.rerank_kept_count == 2
        assert positions(reranked) == [*expected_hits, (guide.id, 2)]
        assert reranked.adjacent_expanded_count == 1

    asyncio.run(run())


def test_child_hits_map_to_one_full_parent_and_expand_only_parents(make_settings) -> None:
    settings = make_settings(with_rerank=True)
    db = Database(settings.db_path)
    db.init_schema()
    llm = FakeLLMClient()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) "
            "VALUES ('kb-1', '手册', '2026-01-01', '2026-01-01')"
        )

    async def run() -> None:
        first = "error_code " * 6 + "加班 " + "alpha " * 35
        second = "error_code " + "beta " * 51
        source = f"# Before\n\nPrepare\n\n# Main\n\n{first}\n\n{second}\n\n# After\n\nVerify"
        doc = await ingest_file(
            db,
            settings,
            llm,
            kb_id="kb-1",
            filename="guide.md",
            content=source.encode(),
        )
        before, parent, after = services.get_document_chunks(db, doc_id=doc.id)
        assert parent.has_embedding
        assert parent.text == f"{first.strip()}\n\n{second.strip()}"
        assert doc.chunk_count == 3
        (embedded_inputs,) = llm.embed_calls
        assert len(embedded_inputs) == 4
        assert f"Main\n\n{parent.text}" not in embedded_inputs

        search = {"kb_ids": ["kb-1"], "query": "error_code"}
        raw = await services.search_knowledge_base(
            db, settings, llm, **search, map_to_parent=False, expand_adjacent=True
        )
        assert len(raw.candidates) == 2
        assert {hit.text for hit in raw.candidates} == {first.strip(), second.strip()}
        assert all(hit.chunk_id != parent.id for hit in raw.candidates)
        assert services.get_chunk_context(db, chunk_id=raw.candidates[0].chunk_id) == (
            services.get_chunk_context(db, chunk_id=parent.id)
        )

        result = await search_chunks(db, settings, llm, **search, expand_adjacent=False)
        (hit,) = result.candidates
        assert (hit.chunk_id, hit.text, hit.locator) == (parent.id, parent.text, parent.locator)
        assert hit.vector_score == max(child.vector_score for child in raw.candidates)
        assert hit.keyword_score == max(child.keyword_score for child in raw.candidates)
        assert hit.fusion_score == max(child.fusion_score for child in raw.candidates)

        reranker = FakeReranker((0.9, 0.1))
        result = await search_chunks(db, settings, llm, **search, reranker=reranker, top_k=1)
        assert reranker.calls == [
            (search["query"], ["\n".join((hit.document_title, "Main", parent.text))], 1)
        ]
        assert result.rerank_input_count == 1
        assert result.rerank_kept_count == 1
        assert [hit.chunk_id for hit in result.candidates] == [parent.id, before.id, after.id]
        assert result.candidates[0].rerank_score == 0.9

        reranker.scores = (0.2,)
        gray_result = await search_chunks(
            db, settings, llm, **search, reranker=reranker, top_k=1
        )
        assert gray_result.rerank_zone == "ambiguous"
        assert [chunk.chunk_id for chunk in gray_result.candidates] == [parent.id]
        assert gray_result.adjacent_expanded_count == 0

        reranker.scores = (0.9, 0.1)
        child_result = await search_chunks(
            db, settings, llm, **search, reranker=reranker, top_k=1, map_to_parent=False
        )
        _, child_docs, child_top_n = reranker.calls[-1]
        assert child_top_n == child_result.rerank_input_count == 2
        assert child_docs == [
            "\n".join((c.document_title, "Main", c.text)) for c in raw.candidates
        ]
        assert child_result.candidates[0].chunk_id == raw.candidates[0].chunk_id

        rebuilt = await reindex_document(db, settings, llm, doc_id=doc.id)
        assert rebuilt.chunk_count == doc.chunk_count
        with db.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_role, c.parent_id, c.embedding IS NOT NULL AS embedded,
                       f.chunk_id AS indexed
                FROM chunks AS c LEFT JOIN chunks_fts AS f ON c.id = f.chunk_id
                WHERE c.doc_id = ?
                """,
                (doc.id,),
            ).fetchall()
        assert len(rows) == 7
        for role, parent_id, embedded, indexed in rows:
            is_child = role == "child"
            assert (parent_id is not None, bool(embedded), indexed is not None) == (is_child,) * 3

    asyncio.run(run())


def _seed_rerank_documents(http, count: int = 3) -> dict:
    kb_id = http.post("/api/knowledge-bases", json={"name": "部署手册"}).json()["id"]
    documents = [
        ("server", "部署流程包含服务器配置。"),
        ("database", "部署流程要求先迁移数据库。"),
        ("frontend", "部署流程包含构建前端资源。"),
        ("verify", "部署流程包含验收步骤。"),
        ("rollback", "部署流程包含回滚步骤。"),
        ("monitoring", "部署流程需要配置监控。"),
        ("notify", "部署流程包含发布通知。"),
        ("backup", "部署流程要求备份数据。"),
    ]
    documents.extend((f"extra-{i}", f"部署流程包含第 {i} 项检查步骤。") for i in range(4))
    for name, body in documents[:count]:
        response = http.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": (f"{name}.md", f"# 部署说明\n\n{body}".encode(), "text/markdown")},
        )
        assert response.status_code == 201
    return {"kbIds": [kb_id], "query": "部署流程"}


def test_rerank_promotes_candidates_before_limit_and_filters_below_threshold(rerank_client):
    http, _, fake = rerank_client
    search = _seed_rerank_documents(http)
    assert http.put("/api/settings", json={"rerankModel": ""}).status_code == 200
    baseline = http.post("/api/search", json=search).json()
    first, second, third = baseline["candidates"]
    assert baseline["mode"] == "hybrid"
    assert not baseline["reranked"]
    assert fake.calls == []

    assert http.put("/api/settings", json={"rerankModel": "test-rerank"}).status_code == 200
    fake.scores = (0.35, 0.9, 0.2)
    result = http.post("/api/search", json=search).json()
    assert result["reranked"] is True
    assert result["rerankTopScore"] == 0.9
    assert result["degradedReason"] is None
    assert [(c["chunkId"], c["rerankScore"]) for c in result["candidates"]] == [
        (second["chunkId"], 0.9),
        (first["chunkId"], 0.35),
    ]

    limited = http.post("/api/search", json={**search, "topK": 1}).json()
    assert [c["chunkId"] for c in limited["candidates"]] == [second["chunkId"]]
    query, docs, top_n = fake.calls[-1]
    assert query == search["query"]
    assert top_n == 3
    assert docs == [
        f"{c['documentTitle']}\n部署说明\n{c['text']}" for c in (first, second, third)
    ]
    conv_id = http.post("/api/conversations", json={"kbIds": search["kbIds"]}).json()["id"]
    answer = http.post(
        f"/api/conversations/{conv_id}/messages", json={"question": search["query"]}
    )
    _, _, rerank, _ = answer.json()["trace"]
    assert (rerank["step"], rerank["status"]) == ("rerank", "ok")
    assert rerank["detail"] == {
        "inputCount": 3, "keptCount": 2, "topScore": 0.9, "zone": "confident", "zScore": 1.38,
    }


@pytest.mark.parametrize(
    ("scores", "threshold", "kept_scores", "median", "z_score"),
    [
        pytest.param(
            (0.021, 0.0007, 0.0004, 0.0003, 0.0002, 0.0002),
            0.35, [0.021], 0.00035, 2.24, id="low-sigmoid",
        ),
        pytest.param(
            (0.30, 0.26, 0.11, 0.10, 0.10, 0.10, 0.10, 0.10),
            0.35, [0.30, 0.26], 0.10, 1.97, id="higher-probabilities",
        ),
        pytest.param(
            (1.2, 0.8, -2.0, -3.0, -3.0, -3.0, -3.0, -3.0),
            2.0, [1.2, 0.8], -3.0, 1.82, id="mixed-logits",
        ),
        pytest.param(
            (-1., -1.4, -2.9, -3., -3., -3., -3., -3.),
            -0.5, [-1., -1.4], -3.0, 1.97, id="positive-affine-transform",
        ),
        pytest.param((-0.2,), 0.35, [-0.2], -0.2, 0.0, id="single-dual-hit"),
    ],
)
def test_rerank_gray_zone_across_score_distributions(
    rerank_client, scores, threshold, kept_scores, median, z_score
) -> None:
    http, llm, reranker = rerank_client
    search = _seed_rerank_documents(http, count=len(scores))
    reranker.scores = scores

    result = asyncio.run(
        search_chunks(
            http.app.state.db,
            http.app.state.settings,
            llm,
            kb_ids=search["kbIds"],
            query=search["query"],
            rerank_min_score=threshold,
            reranker=reranker,
        )
    )
    assert result.reranked
    assert result.rerank_top_score == max(scores)
    assert result.rerank_input_count == len(scores)
    assert result.rerank_zone == "ambiguous"
    assert result.rerank_z_score == z_score
    assert result.rerank_median_score == pytest.approx(median)
    assert result.rerank_top_candidate is not None
    assert result.rerank_top_candidate.heading_path == ("部署说明",)
    assert result.rerank_kept_count == len(kept_scores)
    assert result.filtered_out_count == len(scores) - len(kept_scores)
    assert [candidate.rerank_score for candidate in result.candidates] == kept_scores


@pytest.mark.parametrize(
    ("mode", "scores", "z_score"),
    [
        pytest.param("keyword", (0.30, 0., 0., 0., 0.), 2.0, id="missing-vector-hit"),
        pytest.param("vector", (0.30, 0., 0., 0., 0.), 2.0, id="missing-keyword-hit"),
        pytest.param("hybrid", (0.12, 0.11, 0.10, 0.09, 0.08), 1.41, id="shallow-peak"),
        pytest.param("hybrid", (0.12,) * 5, 0.0, id="equal-scores"),
        pytest.param("keyword", (0.2,), 0.0, id="single-keyword-hit"),
        pytest.param("vector", (0.2,), 0.0, id="single-vector-hit"),
        pytest.param("hybrid", (), None, id="empty-rerank-response"),
    ],
)
def test_rerank_refuses_without_consensus_and_a_peak(rerank_client, mode, scores, z_score) -> None:
    http, llm, reranker = rerank_client
    search = _seed_rerank_documents(http, count=len(scores) or 1)
    reranker.scores = scores
    result = asyncio.run(
        search_chunks(
            http.app.state.db,
            http.app.state.settings,
            llm,
            kb_ids=search["kbIds"],
            query=search["query"],
            search_mode=mode,
            reranker=reranker,
        )
    )
    assert result.reranked
    assert result.rerank_top_score == max(scores, default=None)
    assert result.rerank_zone == "refused"
    assert result.rerank_z_score == z_score
    assert result.rerank_kept_count == 0
    assert result.candidates == []


@pytest.mark.parametrize("limit", [2, 6])
def test_rerank_gray_zone_caps_final_selection(rerank_client, limit) -> None:
    http, llm, reranker = rerank_client
    reranker.scores = (0.30, 0.21, 0.21, 0.21, *([0.10] * 8))
    search = _seed_rerank_documents(http, count=len(reranker.scores))
    result = asyncio.run(
        search_chunks(
            http.app.state.db,
            http.app.state.settings,
            llm,
            kb_ids=search["kbIds"],
            query=search["query"],
            top_k=limit,
            reranker=reranker,
        )
    )
    assert result.rerank_zone == "ambiguous"
    assert result.rerank_kept_count == 4
    assert len(result.candidates) == min(limit, 3)
    assert result.adjacent_expanded_count == 0


def test_rerank_and_embedding_failures_degrade_without_interrupting_chat(rerank_client):
    http, llm, fake = rerank_client
    search = _seed_rerank_documents(http)
    assert http.put("/api/settings", json={"rerankModel": ""}).status_code == 200
    baseline = http.post("/api/search", json=search).json()
    assert http.put("/api/settings", json={"rerankModel": "test-rerank"}).status_code == 200

    fake.error = LLMRequestError("重排请求超时")
    response = http.post("/api/search", json=search)
    assert response.status_code == 200
    result = response.json()
    assert result["candidates"] == baseline["candidates"]
    assert result["reranked"] is False
    assert result["rerankTopScore"] is None
    assert "回退 RRF" in result["degradedReason"]

    llm.embedding_enabled = False
    result = http.post("/api/search", json=search).json()
    assert result["mode"] == "keyword"
    assert "回退关键词" in result["degradedReason"]
    assert "回退 RRF" in result["degradedReason"]
    conv_id = http.post("/api/conversations", json={"kbIds": search["kbIds"]}).json()["id"]
    answer = http.post(
        f"/api/conversations/{conv_id}/messages", json={"question": search["query"]}
    )
    assert answer.status_code == 200
    assert answer.json()["insufficientEvidence"] is False
    _, retrieval, rerank, generate = answer.json()["trace"]
    assert (retrieval["step"], retrieval["status"]) == ("retrieval", "degraded")
    assert retrieval["detail"]["mode"] == "keyword"
    assert "回退关键词" in retrieval["detail"]["degradedReason"]
    assert (rerank["step"], rerank["status"]) == ("rerank", "degraded")
    assert rerank["detail"]["inputCount"] == 3
    assert "回退 RRF" in rerank["detail"]["degradedReason"]
    assert generate["status"] == "ok"
    assert len(llm.chat_calls) == 1


def test_hybrid_retrieval_with_similarity_threshold(make_settings, monkeypatch) -> None:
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

    loop_thread = get_ident()

    def off_loop(func):
        def wrapped(*args, **kwargs):
            assert get_ident() != loop_thread
            return func(*args, **kwargs)

        return wrapped

    embed = llm.embed

    async def embed_on_loop(texts):
        assert get_ident() == loop_thread
        return await embed(texts)

    monkeypatch.setattr(db, "connect", off_loop(db.connect))
    monkeypatch.setattr(ingestion, "parse_file_bytes", off_loop(ingestion.parse_file_bytes))
    monkeypatch.setattr(ingestion, "chunk_document", off_loop(ingestion.chunk_document))
    monkeypatch.setattr(retrieval, "build_fts5_query", off_loop(retrieval.build_fts5_query))
    monkeypatch.setattr(retrieval.np, "vstack", off_loop(retrieval.np.vstack))
    monkeypatch.setattr(llm, "embed", embed_on_loop)

    async def run() -> None:
        meal = await ingest_file(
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
        await reindex_document(db, settings, llm, doc_id=meal.id)

        res = await search_chunks(db, settings, llm, kb_ids=["kb-1"], query="加班餐补多少")
        assert res.mode == "hybrid"
        assert res.candidates[0].document_title == "meal"

        # 完全无关问题：关键词无命中且向量相似度低于阈值时，直接返回空候选
        unrelated = await search_chunks(
            db, settings, llm, kb_ids=["kb-1"], query="火星探测器发射时间"
        )
        assert unrelated.candidates == []

    asyncio.run(run())
