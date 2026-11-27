from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from myrag.config import Settings
from myrag.db import Database
from myrag.llm import LLMClient, LLMNotConfiguredError, LLMRequestError
from myrag.tokenizer import build_fts5_query


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    kb_id: str
    document_title: str
    chunk_index: int
    heading_path: tuple[str, ...]
    text: str
    locator: dict[str, Any]
    vector_score: float | None
    keyword_score: float | None
    fusion_score: float


@dataclass(frozen=True)
class RetrievalOutput:
    mode: Literal["hybrid", "keyword"]
    candidates: list[RetrievedChunk]


def _placeholders(count: int) -> str:
    return ", ".join("?" for _ in range(count))


async def search_chunks(
    db: Database,
    settings: Settings,
    llm_client: LLMClient,
    *,
    kb_ids: list[str],
    query: str,
    top_k: int | None = None,
    expand_adjacent: bool = True,
) -> RetrievalOutput:
    """混合检索：SQLite FTS5 BM25 + 本地 numpy 余弦向量 + RRF 融合。"""

    unique_kbs = list(dict.fromkeys(kb_ids))
    if not unique_kbs or not query.strip():
        return RetrievalOutput(mode="keyword", candidates=[])

    limit = top_k or settings.retrieval_top_k
    ph = _placeholders(len(unique_kbs))

    # 1. FTS5 关键词召回
    fts_query = build_fts5_query(query)
    kw_rows: list[tuple[str, float]] = []
    if fts_query:
        with db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT chunks_fts.chunk_id AS chunk_id, -bm25(chunks_fts) AS kw_score
                FROM chunks_fts
                JOIN chunks AS c ON c.id = chunks_fts.chunk_id
                JOIN documents AS d ON d.id = c.doc_id
                WHERE chunks_fts MATCH ?
                  AND chunks_fts.kb_id IN ({ph})
                  AND d.status = 'READY'
                ORDER BY bm25(chunks_fts) ASC, c.id ASC
                LIMIT 20
                """,
                [fts_query, *unique_kbs],
            ).fetchall()
            kw_rows = [(r["chunk_id"], float(r["kw_score"])) for r in rows]

    # 2. 向量召回（若配置了 Embedding 且库中存在匹配向量）
    vec_rows: list[tuple[str, float]] = []
    mode: Literal["hybrid", "keyword"] = "keyword"
    if settings.embedding_configured:
        with db.connect() as conn:
            emb_rows = conn.execute(
                f"""
                SELECT c.id, c.embedding, c.embedding_dim, c.embedding_model
                FROM chunks AS c
                JOIN documents AS d ON d.id = c.doc_id
                WHERE c.kb_id IN ({ph})
                  AND d.status = 'READY'
                  AND c.embedding IS NOT NULL
                """,
                unique_kbs,
            ).fetchall()

        if emb_rows:
            try:
                q_vecs = await llm_client.embed([query])
            except (LLMNotConfiguredError, LLMRequestError):
                q_vecs = []

            if q_vecs:
                q_arr = np.asarray(q_vecs[0], dtype=np.float32)
                q_dim = q_arr.shape[0]
                matched_ids: list[str] = []
                matched_vecs: list[np.ndarray] = []
                for r in emb_rows:
                    if r["embedding_dim"] != q_dim:
                        continue
                    if r["embedding_model"] and r["embedding_model"] != settings.embedding_model:
                        continue
                    matched_ids.append(r["id"])
                    matched_vecs.append(np.frombuffer(r["embedding"], dtype=np.float32))

                if matched_vecs:
                    mode = "hybrid"
                    matrix = np.vstack(matched_vecs)
                    scores = matrix @ q_arr
                    order = np.argsort(-scores)[:20]
                    for idx in order:
                        score = float(scores[idx])
                        if score >= settings.retrieval_min_score:
                            vec_rows.append((matched_ids[int(idx)], score))

    # 3. RRF 融合
    rrf_k = 60.0
    vec_rank: dict[str, int] = {}
    vec_score_map: dict[str, float] = {}
    for rank, (cid, score) in enumerate(vec_rows, start=1):
        vec_rank[cid] = rank
        vec_score_map[cid] = score

    kw_rank: dict[str, int] = {}
    kw_score_map: dict[str, float] = {}
    for rank, (cid, score) in enumerate(kw_rows, start=1):
        kw_rank[cid] = rank
        kw_score_map[cid] = score

    all_ids = list(dict.fromkeys([*vec_rank.keys(), *kw_rank.keys()]))
    if not all_ids:
        return RetrievalOutput(mode=mode, candidates=[])

    fusion_scores: dict[str, float] = {}
    for cid in all_ids:
        score = 0.0
        if cid in vec_rank:
            score += 1.0 / (rrf_k + vec_rank[cid])
        if cid in kw_rank:
            score += 1.0 / (rrf_k + kw_rank[cid])
        fusion_scores[cid] = score

    sorted_ids = sorted(
        all_ids,
        key=lambda cid: (
            -fusion_scores[cid],
            -(vec_score_map.get(cid, -1.0)),
            -(kw_score_map.get(cid, -1.0)),
            cid,
        ),
    )

    # 4. 读取完整 chunk DTO 并按每文档最多 3 个切片选取
    id_ph = _placeholders(len(sorted_ids))
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT c.id, c.doc_id, c.kb_id, c.chunk_index, c.heading_path,
                   c.text, c.locator_json, d.title AS document_title
            FROM chunks AS c
            JOIN documents AS d ON d.id = c.doc_id
            WHERE c.id IN ({id_ph})
            """,
            sorted_ids,
        ).fetchall()
        row_map = {r["id"]: r for r in rows}

        selected: list[RetrievedChunk] = []
        per_doc_count: dict[str, int] = {}
        seen_ids: set[str] = set()

        for cid in sorted_ids:
            r = row_map.get(cid)
            if r is None:
                continue
            doc_id = r["doc_id"]
            if per_doc_count.get(doc_id, 0) >= 3:
                continue
            per_doc_count[doc_id] = per_doc_count.get(doc_id, 0) + 1
            seen_ids.add(cid)
            selected.append(
                RetrievedChunk(
                    chunk_id=r["id"],
                    doc_id=doc_id,
                    kb_id=r["kb_id"],
                    document_title=r["document_title"],
                    chunk_index=r["chunk_index"],
                    heading_path=tuple(json.loads(r["heading_path"])),
                    text=r["text"],
                    locator=json.loads(r["locator_json"]),
                    vector_score=vec_score_map.get(cid),
                    keyword_score=kw_score_map.get(cid),
                    fusion_score=fusion_scores[cid],
                )
            )
            if len(selected) >= limit:
                break

        # 5. 若命中稀疏，为高优种子补同文档相邻切片
        if expand_adjacent and selected and len(selected) < limit:
            for seed in list(selected):
                if len(selected) >= limit:
                    break
                adj_rows = conn.execute(
                    """
                    SELECT c.id, c.doc_id, c.kb_id, c.chunk_index, c.heading_path,
                           c.text, c.locator_json, d.title AS document_title
                    FROM chunks AS c
                    JOIN documents AS d ON d.id = c.doc_id
                    WHERE c.doc_id = ?
                      AND c.chunk_index IN (?, ?)
                    ORDER BY c.chunk_index ASC
                    """,
                    (seed.doc_id, seed.chunk_index - 1, seed.chunk_index + 1),
                ).fetchall()
                for ar in adj_rows:
                    if ar["id"] in seen_ids:
                        continue
                    seen_ids.add(ar["id"])
                    selected.append(
                        RetrievedChunk(
                            chunk_id=ar["id"],
                            doc_id=ar["doc_id"],
                            kb_id=ar["kb_id"],
                            document_title=ar["document_title"],
                            chunk_index=ar["chunk_index"],
                            heading_path=tuple(json.loads(ar["heading_path"])),
                            text=ar["text"],
                            locator=json.loads(ar["locator_json"]),
                            vector_score=None,
                            keyword_score=None,
                            fusion_score=seed.fusion_score * 0.5,
                        )
                    )
                    if len(selected) >= limit:
                        break

    return RetrievalOutput(mode=mode, candidates=selected)
