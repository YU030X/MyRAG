"""Run the MyRAG retrieval benchmark with local or configured model clients."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
from collections import Counter
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import AsyncExitStack, closing, contextmanager
from dataclasses import dataclass
from hashlib import blake2b
from itertools import count
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from typing import NotRequired, TypedDict
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from myrag.config import Settings
from myrag.db import Database, utc_now
from myrag.ingestion import ingest_file
from myrag.llm import LLMClient, OpenAICompatibleClient, OpenAICompatibleReranker, Reranker
from myrag.retrieval import RetrievalOutput, VectorIndexCache, search_chunks
from myrag.tokenizer import extract_tokens

EVAL_DIR = Path(__file__).resolve().parent
CORPUS_DIR = EVAL_DIR / "corpus"
DATASET_PATH = EVAL_DIR / "dataset.json"
TOP_K = 5
VECTOR_SIZE = 8192
LOCAL_EMBEDDING_MODEL = "local-feature-hash"
CONTEXTUAL_SUFFIX = " [Contextual]"

# General technical synonyms shared by the encoder and reranker.
CONCEPTS = tuple(
    re.compile("|".join(rf"\b{re.escape(term)}\b" if term.isascii() else term for term in terms))
    for terms in (
        ("wal", "write-ahead log", "预写日志"),
        ("locking", "busy_timeout", "锁等待", "写锁", "争用"),
        ("checkpoint", "检查点", "日志回收", "日志膨胀"),
        ("fts5", "full-text", "全文检索"),
        ("incremental", "增量", "局部更新"),
        ("event loop", "事件循环", "异步线程", "阻塞调用", "卡住协程"),
        ("server-sent events", "sse", "服务端推送", "单向推送"),
        ("heartbeat", "心跳", "保活"),
        ("disconnect", "disconnected", "断开", "断连"),
        ("props", "组件入参", "属性传递"),
        ("emits", "组件事件", "事件声明"),
        ("type narrowing", "类型收窄", "类型守卫", "判别联合"),
        ("revert", "回滚", "撤销"),
        ("bisect", "二分定位", "二分查找"),
        ("shallow clone", "浅克隆", "浅拉取"),
        ("reproducible", "可复现", "复现"),
        ("disk usage", "磁盘空间", "磁盘占用"),
        ("out of memory", "oom", "内存不足", "内存耗尽"),
        ("bind mount", "绑定挂载", "宿主目录"),
        ("health check", "healthcheck", "健康检查", "探活"),
        ("rrf", "reciprocal rank fusion", "倒数排名融合", "按名次融合"),
        ("rerank", "reranker", "重排", "精排"),
        ("abstention", "拒答", "证据不足", "置信度阈值"),
        ("chunk", "chunking", "切片", "分块"),
        ("candidate pool", "候选池", "粗排"),
        ("readiness", "就绪", "起不来"),
    )
)


class Sample(TypedDict):
    id: str
    query: str
    expectedDoc: str | None
    expectedSnippets: list[str]
    category: NotRequired[str]
    expectRefusal: NotRequired[bool]


@dataclass(frozen=True)
class Metrics:
    recall_at_3: float
    recall_at_5: float
    mrr: float
    p50_ms: float
    refusal_acc: float | None = None
    confident_count: int | None = None
    ambiguous_count: int | None = None
    refused_count: int | None = None


def _features(text: str) -> dict[str, float]:
    text = text.casefold()
    features = {f"token:{token}": 1.0 for token in extract_tokens(text, filter_stopwords=True)}
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        for i in range(len(run) - 1):
            features[f"bigram:{run[i : i + 2]}"] = 0.5
    for i, concept in enumerate(CONCEPTS):
        if concept.search(text):
            features[f"concept:{i}"] = 2.5
    return features


class LocalLLMClient:
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = np.zeros(VECTOR_SIZE, dtype=np.float32)
            for feature, weight in _features(text).items():
                digest = blake2b(feature.encode(), digest_size=4).digest()
                index = int.from_bytes(digest, "little") % VECTOR_SIZE
                vector[index] += weight if digest[-1] & 1 else -weight
            norm = np.linalg.norm(vector)
            vectors.append((vector / (norm or 1)).tolist())
        return vectors

    async def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        prompt = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"), ""
        )
        # The ingestion prompt separates the parent section and the target child.
        parent = prompt.partition("所在章节片段：\n")[2].partition("\n\n目标切片：\n")[0]
        chunk = prompt.partition("\n\n目标切片：\n")[2]
        if match := re.search(r"<chunk>\s*(.*?)\s*</chunk>", prompt, re.DOTALL):
            chunk = match[1]
        heading, _, body = chunk.partition("\n\n")
        if title := re.match(r"文档标题：([^\n]+)", prompt):
            heading = f"{title[1]} {heading}"
        section_text = parent.partition("\n\n")[2] or body or chunk
        topic = re.split(r"(?<=[。！？])|(?<=[.!?])\s|\n", section_text.strip(), maxsplit=1)[0]
        return f"{heading.strip()}\n{topic}".strip()[:max_tokens]

    def chat_stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        raise NotImplementedError("The eval client does not support streaming")

    async def aclose(self) -> None:
        pass


class LocalReranker:
    async def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]]:
        query_features = _features(query)
        total = sum(query_features.values()) or 1.0
        scores = []
        for index, document in enumerate(documents):
            # The retriever prepends the document title and heading path.
            header = "\n".join(document.split("\n", 3)[:3])
            heading_features = _features(header)
            document_features = _features(document)
            # Reward query coverage, giving extra weight to matches in titles and headings.
            body_coverage = sum(
                weight for feature, weight in query_features.items() if feature in document_features
            )
            heading_coverage = sum(
                weight for feature, weight in query_features.items() if feature in heading_features
            )
            score = (0.8 * body_coverage + 0.2 * heading_coverage) / total
            # Flatten weak incidental matches so they do not become relative-score outliers.
            if score < 0.10:
                score = 0.0
            scores.append((index, score))
        return sorted(scores, key=lambda item: -item[1])[:top_n]

    async def aclose(self) -> None:
        pass


class ReadOnlyDatabase(Database):
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        # A stable input lets SQLite read WAL without writing shared-memory sidecars.
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            yield conn


class QueryEmbeddingClient:
    def __init__(self, client: LLMClient, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.chat = client.chat
        self.chat_stream = client.chat_stream
        self.aclose = client.aclose

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]


def load_dataset(path: Path = DATASET_PATH) -> list[Sample]:
    samples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(samples, list):
        raise ValueError("The dataset must contain a JSON array of samples")
    return samples


def _select_kb(db: Database, kb_id: str | None) -> str:
    with db.connect() as conn:
        if kb_id is None:
            row = conn.execute(
                "SELECT id FROM knowledge_bases ORDER BY updated_at DESC, id LIMIT 1"
            ).fetchone()
        else:
            row = conn.execute("SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,)).fetchone()
    if row is None:
        raise ValueError("No knowledge bases found" if kb_id is None else f"Unknown KB ID: {kb_id}")
    return row["id"]


async def _index_corpus(settings: Settings, client: LLMClient, kb_id: str) -> Database:
    db = Database(settings.db_path)
    db.init_schema()
    now = utc_now()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (kb_id, "Eval corpus", now, now),
        )
    # FTS5 breaks BM25 ties by chunk ID. Keep IDs stable across index variants and runs.
    ingestion_ids = count()
    eval_uuid = SimpleNamespace(uuid4=lambda: uuid5(NAMESPACE_URL, f"eval:{next(ingestion_ids)}"))
    with patch("myrag.ingestion.uuid", eval_uuid):
        for path in sorted(CORPUS_DIR.glob("*.md")):
            document = await ingest_file(
                db, settings, client, kb_id=kb_id, filename=path.name, content=path.read_bytes()
            )
            if document.status != "READY":
                raise RuntimeError(f"Ingestion failed for {path.name}: {document.error_message}")
    if settings.contextual_retrieval_enabled:
        with db.connect() as conn:
            total, prefixed = conn.execute(
                "SELECT COUNT(*), COUNT(NULLIF(context_prefix, '')) FROM chunks "
                "WHERE kb_id = ? AND chunk_role = 'child'",
                (kb_id,),
            ).fetchone()
        if not total or prefixed != total:
            raise RuntimeError(
                f"Contextual indexing generated prefixes for {prefixed}/{total} chunks"
            )
    return db


def _evidence_rank(sample: Sample, result: RetrievalOutput) -> int:
    required = {snippet.casefold() for snippet in sample["expectedSnippets"]}
    overview = sample.get("category") == "overview"
    for rank, candidate in enumerate(result.candidates[:TOP_K], start=1):
        if candidate.document_title != sample["expectedDoc"]:
            continue
        body = candidate.text.casefold()
        remaining = {snippet for snippet in required if snippet not in body}
        if not remaining:
            return rank
        if overview:
            required = remaining
    return 0


async def _measure_strategy(
    name: str,
    db: Database,
    kb_id: str,
    samples: Sequence[Sample],
    settings: Settings,
    client: LLMClient,
    vector_cache: VectorIndexCache,
    reranker: Reranker | None,
) -> Metrics:
    ranks, latencies, refusals = [], [], []
    zones: Counter[str] = Counter()
    for sample in samples:
        start = perf_counter()
        result = await search_chunks(
            db,
            settings,
            client,
            kb_ids=[kb_id],
            query=sample["query"],
            top_k=TOP_K,
            expand_adjacent=False,
            reranker=reranker,
            vector_cache=vector_cache,
        )
        elapsed_ms = (perf_counter() - start) * 1000
        if result.degraded_reason:
            raise RuntimeError(f"{name}, {sample['id']}: {result.degraded_reason}")
        if result.rerank_zone is not None:
            zones[result.rerank_zone] += 1
        if sample.get("expectRefusal"):
            refusals.append(result.rerank_zone == "refused" or not result.candidates)
        else:
            ranks.append(_evidence_rank(sample, result))
            latencies.append(elapsed_ms)
    positive_count = len(ranks) or 1
    return Metrics(
        recall_at_3=sum(0 < rank <= 3 for rank in ranks) / positive_count,
        recall_at_5=sum(rank > 0 for rank in ranks) / positive_count,
        mrr=sum(1 / rank for rank in ranks if rank) / positive_count,
        p50_ms=median(latencies) if latencies else 0.0,
        refusal_acc=sum(refusals) / len(refusals) if refusals else None,
        confident_count=zones["confident"] if reranker is not None else None,
        ambiguous_count=zones["ambiguous"] if reranker is not None else None,
        refused_count=zones["refused"] if reranker is not None else None,
    )


async def run_eval(
    *,
    live: bool = False,
    rerank_models: Sequence[str] | None = None,
    rerank_min_score: float | None = None,
    contextual: bool = False,
    dataset: Path = DATASET_PATH,
    db: Path | None = None,
    kb_id: str | None = None,
) -> dict[str, Metrics]:
    """Build each index variant once and reuse it across strategies."""
    if db is not None and contextual:
        raise ValueError("--contextual builds a second index and cannot be used with --db")
    if db is None and kb_id is not None:
        raise ValueError("--kb-id requires --db")
    if rerank_min_score is not None and not 0 <= rerank_min_score <= 1:
        raise ValueError("--rerank-min-score must be between 0 and 1")

    samples = load_dataset(dataset)
    if not samples:
        raise ValueError("The dataset must contain a non-empty JSON array of samples")
    existing = ReadOnlyDatabase(db) if db is not None else None
    target_kb = _select_kb(existing, kb_id) if existing is not None else "eval"
    results: dict[str, Metrics] = {}
    async with AsyncExitStack() as stack:
        client: LLMClient
        if live:
            settings = Settings(_env_file=EVAL_DIR.parent / ".env")
            config_db = existing or ReadOnlyDatabase(settings.db_path)
            if config_db.db_path.is_file():
                settings = settings.apply_overrides(config_db.load_settings_overrides())
            if not settings.embedding_configured:
                raise RuntimeError("--live requires a configured Embedding model")
            if contextual and not settings.llm_configured:
                raise RuntimeError("--live --contextual requires a configured chat model")
            client = OpenAICompatibleClient(
                llm_base_url=settings.llm_base_url,
                llm_api_key=settings.llm_api_key,
                llm_model=settings.llm_model,
                embedding_base_url=settings.effective_embedding_base_url,
                embedding_api_key=settings.effective_embedding_api_key,
                embedding_model=settings.embedding_model,
            )
        else:
            settings = Settings.model_construct(
                llm_base_url="http://localhost",
                embedding_model=LOCAL_EMBEDDING_MODEL,
                rerank_model="local-query-coverage",
                retrieval_min_score=0.05,
                rerank_min_score=0.15,
            )
            client = LocalLLMClient()
        stack.push_async_callback(client.aclose)
        if rerank_min_score is not None:
            settings = settings.model_copy(update={"rerank_min_score": rerank_min_score})

        strategies: list[tuple[str, Settings, Reranker | None]] = [
            ("Keyword", settings.model_copy(update={"embedding_model": ""}), None),
            ("Hybrid (RRF)", settings, None),
        ]
        for model in dict.fromkeys(rerank_models or [settings.rerank_model]):
            active = settings.model_copy(update={"rerank_model": model})
            if not active.rerank_configured:
                raise RuntimeError("A Reranker model and endpoint must be configured")
            reranker: Reranker = (
                OpenAICompatibleReranker(
                    base_url=active.effective_rerank_base_url,
                    api_key=active.effective_rerank_api_key,
                    model=model,
                )
                if live
                else LocalReranker()
            )
            stack.push_async_callback(reranker.aclose)
            name = f"Hybrid + Rerank ({model})" if rerank_models else "Hybrid + Rerank"
            strategies.append((name, active, reranker))

        queries = list(
            dict.fromkeys(sample["query"] for sample in samples if sample["query"].strip())
        )
        query_vectors = await client.embed(queries)
        search_client = QueryEmbeddingClient(client, dict(zip(queries, query_vectors, strict=True)))
        if existing is None:
            data_dir = Path(stack.enter_context(TemporaryDirectory(prefix="myrag-eval-")))
        for enhanced in (False, True) if contextual else (False,):
            index = existing
            if index is None:
                index_settings = settings.model_copy(
                    update={
                        "myrag_data_dir": data_dir / ("contextual" if enhanced else "plain"),
                        "contextual_retrieval_enabled": enhanced,
                    }
                )
                index = await _index_corpus(index_settings, client, target_kb)
            vector_cache = VectorIndexCache()
            for name, active, reranker in strategies:
                label = name + CONTEXTUAL_SUFFIX if enhanced else name
                results[label] = await _measure_strategy(
                    label,
                    index,
                    target_kb,
                    samples,
                    active,
                    search_client,
                    vector_cache,
                    reranker,
                )
    return results


def render_report(results: dict[str, Metrics]) -> str:
    lines = [
        "| Strategy | Recall@3 | Recall@5 | MRR (Top-5) | Refusal Acc | Zones (C/A/R) | "
        "P50 Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    deltas = []
    for name, metrics in results.items():
        refusal = "-" if metrics.refusal_acc is None else f"{metrics.refusal_acc:.3f}"
        zones = (
            "-"
            if metrics.confident_count is None
            else (f"{metrics.confident_count}/{metrics.ambiguous_count}/{metrics.refused_count}")
        )
        label = name.replace("|", r"\|")
        lines.append(
            f"| {label} | {metrics.recall_at_3:.3f} | {metrics.recall_at_5:.3f} | "
            f"{metrics.mrr:.3f} | {refusal} | {zones} | {metrics.p50_ms:.2f} |"
        )
        if (
            name.endswith(CONTEXTUAL_SUFFIX)
            and (base := results.get(name.removesuffix(CONTEXTUAL_SUFFIX))) is not None
        ):
            deltas.append(
                f"| {label} | {metrics.recall_at_3 - base.recall_at_3:+.3f} | "
                f"{metrics.recall_at_5 - base.recall_at_5:+.3f} | {metrics.mrr - base.mrr:+.3f} |"
            )
    if deltas:
        lines.extend(
            [
                "",
                "| Contextual vs. baseline | Δ Recall@3 | Δ Recall@5 | Δ MRR (Top-5) |",
                "| --- | ---: | ---: | ---: |",
                *deltas,
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the configured model APIs")
    parser.add_argument("--rerank-models", nargs="+", help="Reranker models to compare in order")
    parser.add_argument("--rerank-min-score", type=float, help="Override the Reranker threshold")
    parser.add_argument(
        "--contextual", action="store_true", help="Compare a second contextual index"
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Evaluation JSON file")
    parser.add_argument("--db", type=Path, help="Existing SQLite database or stable snapshot")
    parser.add_argument("--kb-id", help="Knowledge base ID (defaults to the most recently updated)")
    parser.add_argument("--output", type=Path, help="Also write the Markdown report to this path")
    args = parser.parse_args()
    output = args.output
    db_path = args.db
    if output is not None:
        inputs = [args.dataset]
        if db_path is not None:
            database = db_path.resolve()
            inputs.extend([database, Path(f"{database}-wal"), Path(f"{database}-shm")])
        if any(
            output.resolve() == path.resolve()
            or (output.exists() and path.exists() and output.samefile(path))
            for path in inputs
        ):
            parser.error("--output must be separate from the dataset and database files")
    try:
        report = render_report(
            asyncio.run(
                run_eval(**{name: value for name, value in vars(args).items() if name != "output"})
            )
        )
    except (ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if output is not None:
        output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
