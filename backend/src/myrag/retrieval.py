from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from sqlite3 import Row
from statistics import median, pstdev
from threading import Lock
from time import perf_counter
from typing import Any, Literal

import numpy as np

from myrag.config import Settings
from myrag.db import (
    DOCUMENT_PATH_PREFIX_SQL,
    Database,
    decode_document_tags,
    document_path_prefix_params,
)
from myrag.llm import LLMClient, LLMNotConfiguredError, LLMRequestError, Reranker
from myrag.tokenizer import build_fts5_query

RerankZone = Literal["confident", "ambiguous", "refused"]

_CHUNK_SELECT = """
SELECT c.id, c.doc_id, c.kb_id, c.chunk_index, c.heading_path,
       c.text, c.locator_json, c.parent_id, d.title AS document_title
FROM chunks AS c
JOIN documents AS d ON d.id = c.doc_id
"""
_VECTOR_LIMIT = 20
_EMBEDDING_SOURCE = """
FROM chunks AS c
JOIN documents AS d ON d.id = c.doc_id
WHERE c.kb_id IN ({kb_params})
  AND d.status = 'READY'
  AND c.embedding IS NOT NULL
"""


@dataclass(frozen=True)
class _VectorSnapshot:
    embedding_model: str
    embedding_dim: int
    chunk_ids: tuple[str, ...]
    doc_ids: tuple[str, ...]
    matrix: np.ndarray


class VectorIndexCache:
    """按知识库保存只读的归一化向量快照。"""

    def __init__(self) -> None:
        self._lock = Lock()
        self._snapshots: dict[str, _VectorSnapshot] = {}

    def invalidate(self, kb_id: str) -> None:
        with self._lock:
            self._snapshots.pop(kb_id, None)

    def clear(self) -> None:
        with self._lock:
            self._snapshots.clear()

    def _snapshot(self, db: Database, kb_id: str, model: str, dim: int) -> _VectorSnapshot:
        # 加载与失效共用一把锁，避免失效后重新写入旧快照。
        with self._lock:
            snapshot = self._snapshots.get(kb_id)
            if snapshot is None or (snapshot.embedding_model, snapshot.embedding_dim) != (
                model,
                dim,
            ):
                snapshot = _load_embeddings(db, kb_id, model, dim)
                self._snapshots[kb_id] = snapshot
            return snapshot

    def score(
        self,
        db: Database,
        kb_ids: list[str],
        embedding_model: str,
        query_vector: list[float],
        min_score: float,
        allowed_doc_ids: set[str] | None = None,
    ) -> tuple[Literal["hybrid", "keyword"], list[tuple[str, float]]]:
        query = np.asarray(query_vector, dtype=np.float32)
        query = query / (np.linalg.norm(query) or 1.0)
        mode: Literal["hybrid", "keyword"] = "keyword"
        matches: list[tuple[str, float]] = []
        for kb_id in kb_ids:
            snapshot = self._snapshot(db, kb_id, embedding_model, query.size)
            matrix = snapshot.matrix
            indices = None
            if allowed_doc_ids is not None:
                mask = np.fromiter(
                    (doc_id in allowed_doc_ids for doc_id in snapshot.doc_ids),
                    dtype=np.bool_,
                    count=len(snapshot.doc_ids),
                )
                if not mask.all():
                    indices = np.flatnonzero(mask)
                    matrix = matrix[indices]
            if matrix.shape[0]:
                mode = "hybrid"
                matches.extend(_score_embeddings(snapshot, matrix, query, min_score, indices))
        matches.sort(key=lambda match: -match[1])
        return mode, matches[:_VECTOR_LIMIT]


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
    rerank_score: float | None = None
    parent_id: str | None = None


@dataclass(frozen=True)
class RetrievalOutput:
    mode: Literal["hybrid", "keyword", "vector"]
    candidates: list[RetrievedChunk]
    reranked: bool = False
    rerank_top_score: float | None = None
    degraded_reason: str | None = None
    keyword_hits: int = 0
    vector_hits: int = 0
    rerank_input_count: int = 0
    rerank_kept_count: int = 0
    filtered_out_count: int = 0
    retrieval_ms: int = 0
    rerank_ms: int = 0
    embedding_degraded: str | None = None
    rerank_degraded: str | None = None
    adjacent_expanded_count: int = 0
    rerank_zone: RerankZone | None = None
    rerank_z_score: float | None = None
    rerank_median_score: float | None = None
    rerank_top_candidate: RetrievedChunk | None = None


def _placeholders(count: int) -> str:
    return ", ".join("?" for _ in range(count))


def _allowed_documents(
    db: Database,
    kb_ids: list[str],
    doc_ids: list[str] | None,
    source_types: list[str] | None,
    path_prefix: str | None,
    tags: set[str],
) -> set[str]:
    conditions = [f"kb_id IN ({_placeholders(len(kb_ids))})"]
    params = list(kb_ids)
    if doc_ids:
        conditions.append("id IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(doc_ids))
    if source_types:
        conditions.append("source_type IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(source_types))
    if path_prefix:
        conditions.append(DOCUMENT_PATH_PREFIX_SQL)
        params.extend(document_path_prefix_params(path_prefix))
    columns = "id, tags_json" if tags else "id"
    with db.connect() as conn:
        rows = conn.execute(
            f"SELECT {columns} FROM documents WHERE {' AND '.join(conditions)}", params
        ).fetchall()
    return {
        row["id"] for row in rows
        if not tags or any(tag.lower() in tags for tag in decode_document_tags(row["tags_json"]))
    }


async def search_chunks(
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
    rrf_k: float = 60.0,
    retrieval_min_score: float | None = None,
    use_rerank: bool | None = None,
    rerank_min_score: float | None = None,
    expand_adjacent: bool = True,
    map_to_parent: bool = True,
    reranker: Reranker | None = None,
    vector_cache: VectorIndexCache | None = None,
) -> RetrievalOutput:
    """召回并重排索引切片，默认聚合为父块后补充相邻上下文。"""

    vector_only = search_mode == "vector"
    mode: Literal["hybrid", "keyword", "vector"] = "vector" if vector_only else "keyword"
    unique_kbs = list(dict.fromkeys(kb_ids))
    if not unique_kbs or not query.strip():
        return RetrievalOutput(mode=mode, candidates=[])

    limit = top_k or settings.retrieval_top_k
    effective_min_vec_score = (
        settings.retrieval_min_score if retrieval_min_score is None else retrieval_min_score
    )
    retrieval_start = perf_counter()
    allowed_doc_ids = None
    path_prefix = (path_prefix or "").strip()
    tag_keys = {tag.strip().lower() for tag in tags or ()}
    if doc_ids or source_types or path_prefix or tag_keys:
        allowed_doc_ids = await asyncio.to_thread(
            _allowed_documents, db, unique_kbs, doc_ids, source_types, path_prefix, tag_keys
        )
        if not allowed_doc_ids:
            return RetrievalOutput(
                mode=mode,
                candidates=[],
                retrieval_ms=int((perf_counter() - retrieval_start) * 1000),
            )
    embedding_degraded = None
    # 1. FTS5 关键词召回
    kw_rows = []
    if not vector_only:
        kw_rows = await asyncio.to_thread(_keyword_matches, db, unique_kbs, query, allowed_doc_ids)

    # 2. 向量召回。未传缓存时保留无向量则跳过 Embedding 调用的行为。
    vec_rows: list[tuple[str, float]] = []
    vector_mode: Literal["hybrid", "keyword"] = "keyword"
    if search_mode != "keyword" and settings.embedding_configured and (
        vector_cache is not None or await asyncio.to_thread(_has_embeddings, db, unique_kbs)
    ):
        try:
            q_vecs = await llm_client.embed([query])
        except (LLMNotConfiguredError, LLMRequestError) as exc:
            fallback = "" if vector_only else "，已回退关键词检索"
            embedding_degraded = f"向量调用失败{fallback}（{type(exc).__name__}）"
        else:
            if q_vecs and q_vecs[0]:
                index = vector_cache if vector_cache is not None else VectorIndexCache()
                vector_mode, vec_rows = await asyncio.to_thread(
                    index.score,
                    db,
                    unique_kbs,
                    settings.embedding_model,
                    q_vecs[0],
                    effective_min_vec_score,
                    allowed_doc_ids,
                )

    if not vector_only:
        mode = vector_mode
    elif vector_mode == "keyword" and embedding_degraded is None:
        embedding_degraded = (
            "没有可用向量" if settings.embedding_configured else "未配置 Embedding 模型"
        )

    candidates = await asyncio.to_thread(_collect_candidates, db, kw_rows, vec_rows, rrf_k)
    if map_to_parent:
        candidates = await asyncio.to_thread(_map_to_parents, db, candidates)
    retrieval_ms = int((perf_counter() - retrieval_start) * 1000)
    reranked = False
    rerank_zone: RerankZone | None = None
    z_score = median_score = None
    top_candidate = None
    top_score = None
    rerank_input_count = rerank_kept_count = rerank_ms = 0
    rerank_degraded = None
    excluded_ids: set[str] = set()
    if (
        use_rerank is not False
        and settings.rerank_configured
        and reranker is not None
        and candidates
    ):
        rerank_start = perf_counter()
        threshold = settings.rerank_min_score if rerank_min_score is None else rerank_min_score
        pool = candidates[: max(limit * 3, 15)]
        rerank_input_count = len(pool)
        docs = ["\n".join((c.document_title, *c.heading_path, c.text)) for c in pool]
        try:
            scores = await reranker.rerank(query, docs, top_n=len(docs))
        except (LLMNotConfiguredError, LLMRequestError) as exc:
            rerank_degraded = f"重排调用失败，已回退 RRF 排序（{type(exc).__name__}）"
        else:
            reranked = True
            rerank_zone = "refused"
            cutoff = None
            if scores:
                top_index, top_score = scores[0]
                top_candidate = pool[top_index]
                score_values = [score for _, score in scores]
                count = len(score_values)
                mean_score = sum(score_values) / count
                median_score = median(score_values)
                std_score = pstdev(score_values) if count >= 2 else 0.0
                z_score = (top_score - mean_score) / std_score if std_score > 1e-6 else 0.0
                if top_score >= threshold:
                    rerank_zone = "confident"
                    cutoff = threshold
                elif (
                    top_candidate.keyword_score is not None
                    and top_candidate.vector_score is not None
                    and top_candidate.vector_score >= effective_min_vec_score
                    and (count == 1 or (z_score >= 1.8 and top_score > median_score))
                ):
                    rerank_zone = "ambiguous"
                    cutoff = median_score + 0.5 * (top_score - median_score)
            candidates = []
            if cutoff is not None:
                candidates = [
                    replace(pool[index], rerank_score=score)
                    for index, score in scores
                    if score >= cutoff
                ]
            rerank_kept_count = len(candidates)
            if map_to_parent:
                excluded_ids = {c.chunk_id for c in pool} - {c.chunk_id for c in candidates}
        rerank_ms = int((perf_counter() - rerank_start) * 1000)

    effective_limit = min(limit, 3) if rerank_zone == "ambiguous" else limit
    selected, adjacent_expanded_count = await asyncio.to_thread(
        _select_candidates,
        db,
        candidates,
        effective_limit,
        expand_adjacent and map_to_parent and rerank_zone != "ambiguous",
        excluded_ids,
    )
    return RetrievalOutput(
        mode=mode,
        candidates=selected,
        reranked=reranked,
        rerank_top_score=top_score,
        degraded_reason="；".join(filter(None, (embedding_degraded, rerank_degraded))) or None,
        keyword_hits=len(kw_rows),
        vector_hits=len(vec_rows),
        rerank_input_count=rerank_input_count,
        rerank_kept_count=rerank_kept_count,
        filtered_out_count=max(0, rerank_input_count - rerank_kept_count) if reranked else 0,
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
        embedding_degraded=embedding_degraded,
        rerank_degraded=rerank_degraded,
        adjacent_expanded_count=adjacent_expanded_count,
        rerank_zone=rerank_zone,
        rerank_z_score=round(z_score, 2) if z_score is not None else None,
        rerank_median_score=median_score,
        rerank_top_candidate=top_candidate,
    )


def _keyword_matches(
    db: Database, kb_ids: list[str], query: str, allowed_doc_ids: set[str] | None = None
) -> list[tuple[str, float]]:
    fts_query = build_fts5_query(query)
    if not fts_query:
        return []

    ph = _placeholders(len(kb_ids))
    params = [fts_query, *kb_ids]
    scope_sql = ""
    if allowed_doc_ids is not None:
        scope_sql = "AND c.doc_id IN (SELECT value FROM json_each(?))"
        params.append(json.dumps(list(allowed_doc_ids)))
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT chunks_fts.chunk_id AS chunk_id, -bm25(chunks_fts) AS kw_score
            FROM chunks_fts
            JOIN chunks AS c ON c.id = chunks_fts.chunk_id
            JOIN documents AS d ON d.id = c.doc_id
            WHERE chunks_fts MATCH ?
              AND chunks_fts.kb_id IN ({ph})
              AND d.status IN ('READY', 'STALE')
              {scope_sql}
            ORDER BY bm25(chunks_fts) ASC, c.id ASC
            LIMIT 20
            """,
            params,
        ).fetchall()
    return [(r["chunk_id"], float(r["kw_score"])) for r in rows]


def _has_embeddings(db: Database, kb_ids: list[str]) -> bool:
    source = _EMBEDDING_SOURCE.format(kb_params=_placeholders(len(kb_ids)))
    with db.connect() as conn:
        return bool(conn.execute(f"SELECT EXISTS (SELECT 1 {source})", kb_ids).fetchone()[0])


def _load_embeddings(db: Database, kb_id: str, model: str, dim: int) -> _VectorSnapshot:
    source = _EMBEDDING_SOURCE.format(kb_params="?")
    with db.connect() as conn:
        rows = conn.execute(
            f"SELECT c.id, c.doc_id, c.embedding {source} "
            "AND c.embedding_dim = ? AND COALESCE(NULLIF(c.embedding_model, ''), ?) = ?",
            (kb_id, dim, model, model),
        ).fetchall()

    # 保持同分顺序稳定，同时避免让 SQLite 排序完整 BLOB。
    rows.sort(key=lambda row: row["id"])
    if rows:
        matrix = np.vstack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        norms[norms == 0] = 1.0
        matrix /= norms[:, None]
    else:
        matrix = np.empty((0, dim), dtype=np.float32)
    matrix.setflags(write=False)
    return _VectorSnapshot(
        model, dim, tuple(row["id"] for row in rows), tuple(row["doc_id"] for row in rows), matrix
    )


def _score_embeddings(
    snapshot: _VectorSnapshot,
    matrix: np.ndarray,
    query: np.ndarray,
    min_score: float,
    snapshot_indices: np.ndarray | None,
) -> list[tuple[str, float]]:
    # 逐行点积，避免矩阵向量乘法启动 BLAS 线程的开销。
    scores = np.einsum("ij,j->i", matrix, query)
    if scores.size > _VECTOR_LIMIT:
        indices = np.argpartition(scores, -_VECTOR_LIMIT)[-_VECTOR_LIMIT:]
        cutoff = scores[indices].min()
        higher = indices[scores[indices] > cutoff]
        tied = np.flatnonzero(scores == cutoff)[: _VECTOR_LIMIT - higher.size]
        indices = np.concatenate((higher, tied))
    else:
        indices = np.arange(scores.size)
    ranked = indices[np.lexsort((indices, -scores[indices]))]
    matches: list[tuple[str, float]] = []
    for idx in ranked:
        score = float(scores[idx])
        if score >= min_score:
            chunk_index = idx if snapshot_indices is None else snapshot_indices[idx]
            matches.append((snapshot.chunk_ids[chunk_index], score))
    return matches


def _collect_candidates(
    db: Database,
    kw_rows: list[tuple[str, float]],
    vec_rows: list[tuple[str, float]],
    rrf_k: float,
) -> list[RetrievedChunk]:
    # 3. RRF 融合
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
        return []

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

    # 4. 按融合顺序读取重排和证据组装所需的正文与标题
    id_ph = _placeholders(len(sorted_ids))
    with db.connect() as conn:
        rows = conn.execute(
            _CHUNK_SELECT + f"WHERE c.id IN ({id_ph})",
            sorted_ids,
        ).fetchall()
    row_map = {r["id"]: r for r in rows}
    return [
        _row_to_chunk(
            row_map[cid], fusion_scores[cid], vec_score_map.get(cid), kw_score_map.get(cid)
        )
        for cid in sorted_ids
        if cid in row_map
    ]


def _row_to_chunk(
    row: Row,
    fusion_score: float,
    vector_score: float | None = None,
    keyword_score: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=row["id"],
        doc_id=row["doc_id"],
        kb_id=row["kb_id"],
        document_title=row["document_title"],
        chunk_index=row["chunk_index"],
        heading_path=tuple(json.loads(row["heading_path"])),
        text=row["text"],
        locator=json.loads(row["locator_json"]),
        vector_score=vector_score,
        keyword_score=keyword_score,
        fusion_score=fusion_score,
        parent_id=row["parent_id"],
    )


def _map_to_parents(db: Database, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
    parent_ids = tuple(dict.fromkeys(c.parent_id for c in candidates if c.parent_id is not None))
    if not parent_ids:
        return candidates

    with db.connect() as conn:
        rows = conn.execute(
            _CHUNK_SELECT + f"WHERE c.id IN ({_placeholders(len(parent_ids))})", parent_ids
        ).fetchall()
    parent_rows = {row["id"]: row for row in rows}
    groups: dict[str, list[RetrievedChunk]] = defaultdict(list)
    for chunk in candidates:
        key = chunk.parent_id if chunk.parent_id in parent_rows else chunk.chunk_id
        groups[key].append(chunk)

    parents = []
    for chunk_id, hits in groups.items():
        row = parent_rows.get(chunk_id)
        if row is None:
            parents.extend(hits)
            continue
        parents.append(
            _row_to_chunk(
                row,
                max(hit.fusion_score for hit in hits),
                vector_score=max(
                    (hit.vector_score for hit in hits if hit.vector_score is not None), default=None
                ),
                keyword_score=max(
                    (hit.keyword_score for hit in hits if hit.keyword_score is not None),
                    default=None,
                ),
            )
        )

    def score(value: float | None) -> float:
        return value if value is not None else float("-inf")

    return sorted(
        parents,
        key=lambda c: (
            -c.fusion_score,
            -score(c.vector_score),
            -score(c.keyword_score),
        ),
    )


def _select_candidates(
    db: Database,
    candidates: list[RetrievedChunk],
    limit: int,
    expand_adjacent: bool,
    excluded_ids: set[str],
) -> tuple[list[RetrievedChunk], int]:
    selected: list[RetrievedChunk] = []
    per_doc_count: dict[str, int] = {}
    for candidate in candidates:
        doc_id = candidate.doc_id
        if per_doc_count.get(doc_id, 0) >= 3:
            continue
        per_doc_count[doc_id] = per_doc_count.get(doc_id, 0) + 1
        selected.append(candidate)
        if len(selected) >= limit:
            break

    if not expand_adjacent or not selected:
        return selected, 0

    # 满额时只补首位命中的紧邻上下文。
    hit_count = len(selected)
    at_limit = hit_count >= limit
    seeds = selected[:1] if at_limit else list(selected)
    expanded_limit = limit + 2 if at_limit else limit
    seen_ids = excluded_ids | {c.chunk_id for c in selected}
    with db.connect() as conn:
        for seed in seeds:
            adj_rows = conn.execute(
                _CHUNK_SELECT
                + """
                WHERE c.doc_id = ?
                  AND c.chunk_role = 'parent'
                  AND c.chunk_index IN (?, ?)
                ORDER BY c.chunk_index ASC
                """,
                (seed.doc_id, seed.chunk_index - 1, seed.chunk_index + 1),
            ).fetchall()
            for row in adj_rows:
                if row["id"] in seen_ids:
                    continue
                seen_ids.add(row["id"])
                selected.append(_row_to_chunk(row, seed.fusion_score * 0.5))
                if len(selected) >= expanded_limit:
                    return selected, len(selected) - hit_count

    return selected, len(selected) - hit_count
