from __future__ import annotations

from itertools import count

import pytest
from myrag import retrieval
from myrag.llm import LLMRequestError


def _create_kb(http, name):
    response = http.post("/api/knowledge-bases", json={"name": name})
    assert response.status_code == 201
    return response.json()["id"]


def _upload(http, kb_id, name, text):
    response = http.post(
        f"/api/knowledge-bases/{kb_id}/documents",
        files={"file": (f"{name}.md", text.encode(), "text/markdown")},
    )
    assert response.status_code == 201
    return response.json()["id"]


def _search(http, kb_ids, **options):
    response = http.post(
        "/api/search", json={"kbIds": kb_ids, "query": "error_code", **options}
    )
    assert response.status_code == 200
    return response.json()


def test_search_modes_and_recall_overrides(client, monkeypatch):
    http, llm = client
    guide = _create_kb(http, "故障手册")
    other = _create_kb(http, "休假手册")
    target = _upload(http, guide, "故障", "# 检查\n\n检查 error_code 的原因。")
    orthogonal = _upload(http, other, "休假", "# 年假\n\n年假每年十天。")
    llm.embed_calls.clear()

    keyword = _search(http, [guide, other], mode="keyword")
    assert (keyword["mode"], keyword["keywordHits"], keyword["vectorHits"]) == ("keyword", 1, 0)
    (hit,) = keyword["candidates"]
    assert hit["docId"] == target
    assert hit["keywordScore"] > 0 and hit["vectorScore"] is None
    assert hit["fusionScore"] == pytest.approx(1 / 61)
    assert llm.embed_calls == []

    def unexpected_keyword(*args):
        pytest.fail("向量模式调用了 FTS5")

    with monkeypatch.context() as vector_only:
        vector_only.setattr(retrieval, "_keyword_matches", unexpected_keyword)
        vector = _search(http, [guide, other], mode="vector", retrievalMinScore=0)
        assert (vector["mode"], vector["keywordHits"], vector["vectorHits"]) == ("vector", 0, 2)
        assert [hit["docId"] for hit in vector["candidates"]] == [target, orthogonal]
        assert [hit["vectorScore"] for hit in vector["candidates"]] == pytest.approx([1, 0])
        assert all(hit["keywordScore"] is None for hit in vector["candidates"])
        assert llm.embed_calls == [["error_code"]]

        strict = _search(http, [guide, other], mode="vector", retrievalMinScore=0.5)
        assert strict["vectorHits"] == 1
        assert [hit["docId"] for hit in strict["candidates"]] == [target]

    hybrid = _search(http, [guide, other], mode="hybrid", rrfK=9.5)
    assert (hybrid["mode"], hybrid["keywordHits"], hybrid["vectorHits"]) == ("hybrid", 1, 1)
    (hit,) = hybrid["candidates"]
    assert hit["docId"] == target
    assert hit["keywordScore"] > 0 and hit["vectorScore"] == pytest.approx(1)
    assert hit["fusionScore"] == pytest.approx(2 / 10.5)

    default = _search(http, [guide, other])
    assert set(default) == {"mode", "candidates", "reranked", "rerankTopScore", "degradedReason"}
    auto = _search(http, [guide, other], mode="auto")
    assert {key: auto[key] for key in default} == default
    assert auto["mode"] == "hybrid" and auto["keywordHits"] == auto["vectorHits"] == 1
    assert auto["candidates"][0]["fusionScore"] == pytest.approx(2 / 61)


def test_vector_mode_reports_missing_vectors_and_missing_configuration(client):
    http, llm = client
    kb_id = _create_kb(http, "故障手册")
    empty = _search(http, [kb_id], mode="vector")
    assert empty["mode"] == "vector" and empty["candidates"] == []
    assert empty["keywordHits"] == empty["vectorHits"] == 0
    assert empty["degradedReason"] == "没有可用向量"

    _upload(http, kb_id, "故障", "# 检查\n\n检查 error_code 的原因。")
    assert http.put("/api/settings", json={"embeddingModel": ""}).status_code == 200
    llm.embed_calls.clear()
    unconfigured = _search(http, [kb_id], mode="vector")
    assert unconfigured["mode"] == "vector" and unconfigured["candidates"] == []
    assert unconfigured["keywordHits"] == unconfigured["vectorHits"] == 0
    assert unconfigured["degradedReason"] == "未配置 Embedding 模型"
    assert llm.embed_calls == []
    assert _search(http, [kb_id], mode="hybrid")["mode"] == "keyword"


def test_rerank_overrides_and_stats(rerank_client, monkeypatch):
    http, _, reranker = rerank_client
    kb_id = _create_kb(http, "故障手册")
    _upload(http, kb_id, "服务", "# 服务\n\n服务 error_code 排查。")
    _upload(http, kb_id, "网关", "# 网关\n\n网关 error_code 排查。")
    monkeypatch.setattr(retrieval, "perf_counter", count(step=0.125).__next__)

    skipped = _search(http, [kb_id], useRerank=False)
    assert not skipped["reranked"] and reranker.calls == []
    assert (skipped["keywordHits"], skipped["vectorHits"]) == (2, 2)
    assert skipped["rerankInputCount"] == skipped["rerankKeptCount"] == 0
    assert skipped["filteredOutCount"] == skipped["rerankMs"] == 0
    assert skipped["retrievalMs"] == 125

    loose = _search(http, [kb_id], topK=1, useRerank=True, rerankMinScore=0.5)
    assert loose["reranked"] and loose["rerankTopScore"] == 0.9
    assert (loose["rerankInputCount"], loose["rerankKeptCount"], loose["filteredOutCount"]) == (
        2,
        2,
        0,
    )
    assert len(loose["candidates"]) == 1
    assert (loose["retrievalMs"], loose["rerankMs"]) == (125, 125)

    strict = _search(http, [kb_id], useRerank=True, rerankMinScore=0.8)
    assert strict["reranked"] and strict["filteredOutCount"] == 1
    assert (strict["rerankInputCount"], strict["rerankKeptCount"]) == (2, 1)
    assert [hit["rerankScore"] for hit in strict["candidates"]] == [0.9]

    rejected = _search(http, [kb_id], rerankMinScore=1)
    assert rejected["reranked"] and rejected["candidates"] == []
    assert (rejected["rerankInputCount"], rejected["rerankKeptCount"]) == (2, 0)
    assert rejected["filteredOutCount"] == 2

    reranker.error = LLMRequestError("重排请求超时")
    degraded = _search(http, [kb_id], useRerank=True)
    assert not degraded["reranked"] and "回退 RRF" in degraded["degradedReason"]
    assert degraded["rerankInputCount"] == 2 and degraded["rerankKeptCount"] == 0
    assert degraded["filteredOutCount"] == 0 and degraded["rerankMs"] == 125
    assert degraded["candidates"] == skipped["candidates"]


def test_parent_mapping_and_adjacent_context(client):
    http, _ = client
    kb_id = _create_kb(http, "故障手册")
    first = ("error_code " * 6 + "alpha " * 38).strip()
    second = ("error_code " + "beta " * 51).strip()
    doc_id = _upload(
        http,
        kb_id,
        "故障",
        f"# Before\n\nPrepare\n\n# Main\n\n{first}\n\n{second}\n\n# After\n\nVerify",
    )
    before, parent, after = http.get(f"/api/documents/{doc_id}/chunks").json()

    child_hits = _search(http, [kb_id], mode="keyword", mapToParent=False)
    assert child_hits["keywordHits"] == 2
    assert {hit["text"] for hit in child_hits["candidates"]} == {first, second}
    assert all(hit["chunkId"] != parent["id"] for hit in child_hits["candidates"])

    mapped = _search(http, [kb_id], mode="keyword", topK=1, mapToParent=True)
    (hit,) = mapped["candidates"]
    assert (hit["chunkId"], hit["text"], hit["locator"]) == (
        parent["id"],
        parent["text"],
        parent["locator"],
    )
    assert mapped["keywordHits"] == child_hits["keywordHits"]

    expanded = _search(http, [kb_id], mode="keyword", topK=1, expandAdjacent=True)
    assert [hit["chunkId"] for hit in expanded["candidates"]] == [
        parent["id"],
        before["id"],
        after["id"],
    ]
    assert expanded["keywordHits"] == mapped["keywordHits"]
