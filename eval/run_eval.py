"""Run the MyRAG retrieval benchmark with local or configured model clients."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, closing
from dataclasses import dataclass
from hashlib import blake2b
from itertools import count
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from typing import TypedDict
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from myrag.config import Settings
from myrag.db import Database, utc_now
from myrag.ingestion import ingest_file
from myrag.llm import LLMClient, OpenAICompatibleClient, OpenAICompatibleReranker, Reranker
from myrag.services import search_knowledge_base
from myrag.tokenizer import extract_tokens

EVAL_DIR = Path(__file__).resolve().parent
CORPUS_DIR = EVAL_DIR / "corpus"
DATASET_PATH = EVAL_DIR / "dataset.json"
TOP_K = 5
VECTOR_SIZE = 8192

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
    )
)


class Sample(TypedDict):
    id: str
    query: str
    expectedDoc: str
    expectedSnippets: list[str]


@dataclass(frozen=True)
class Metrics:
    recall_at_3: float
    recall_at_5: float
    mrr: float
    p50_ms: float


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
        raise NotImplementedError("The eval client only supports embeddings")

    def chat_stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        raise NotImplementedError("The eval client only supports embeddings")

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
            # The corpus has a document heading and a section heading after the title.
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
            scores.append((index, score))
        return sorted(scores, key=lambda item: -item[1])[:top_n]

    async def aclose(self) -> None:
        pass


def _live_settings() -> Settings:
    settings = Settings(_env_file=EVAL_DIR.parent / ".env")
    if settings.db_path.is_file():
        uri = f"{settings.db_path.as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            overrides = dict(conn.execute("SELECT key, value FROM app_settings"))
        settings = settings.apply_overrides(overrides)
    if not (settings.embedding_configured and settings.rerank_configured):
        raise RuntimeError("--live requires configured Embedding and Reranker models")
    return settings


def load_dataset() -> list[Sample]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


async def run_eval(*, live: bool = False) -> dict[str, Metrics]:
    """Index once and measure each strategy on the same corpus and queries."""
    samples = load_dataset()
    async with AsyncExitStack() as stack:
        data_dir = Path(stack.enter_context(TemporaryDirectory(prefix="myrag-eval-")))
        client: LLMClient
        reranker: Reranker
        if live:
            settings = _live_settings().model_copy(update={"myrag_data_dir": data_dir})
            client = OpenAICompatibleClient(
                llm_base_url=settings.llm_base_url,
                llm_api_key=settings.llm_api_key,
                llm_model=settings.llm_model,
                embedding_base_url=settings.effective_embedding_base_url,
                embedding_api_key=settings.effective_embedding_api_key,
                embedding_model=settings.embedding_model,
            )
            stack.push_async_callback(client.aclose)
            reranker = OpenAICompatibleReranker(
                base_url=settings.effective_rerank_base_url,
                api_key=settings.effective_rerank_api_key,
                model=settings.rerank_model,
            )
            stack.push_async_callback(reranker.aclose)
        else:
            settings = Settings.model_construct(
                myrag_data_dir=data_dir,
                llm_base_url="http://localhost",
                embedding_model="local-feature-hash",
                rerank_model="local-query-coverage",
                retrieval_min_score=0.05,
                rerank_min_score=0.0,
            )
            client, reranker = LocalLLMClient(), LocalReranker()

        db = Database(settings.db_path)
        db.init_schema()
        kb_id = "eval"
        now = utc_now()
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO knowledge_bases (id, name, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (kb_id, "Eval corpus", now, now),
            )
        # FTS5 breaks BM25 ties by chunk ID. Hold the IDs constant across benchmark runs.
        ingestion_ids = count()
        eval_uuid = SimpleNamespace(
            uuid4=lambda: uuid5(NAMESPACE_URL, f"eval:{next(ingestion_ids)}")
        )
        with patch("myrag.ingestion.uuid", eval_uuid):
            for path in sorted(CORPUS_DIR.glob("*.md")):
                document = await ingest_file(
                    db, settings, client, kb_id=kb_id, filename=path.name, content=path.read_bytes()
                )
                if document.status != "READY":
                    raise RuntimeError(
                        f"Ingestion failed for {path.name}: {document.error_message}"
                    )

        strategies = (
            ("Keyword", {"embedding_model": "", "rerank_model": ""}, None),
            ("Hybrid (RRF)", {"rerank_model": ""}, None),
            ("Hybrid + Rerank", {}, reranker),
        )
        results = {}
        for name, overrides, active_reranker in strategies:
            active_settings = settings.model_copy(update=overrides)
            ranks, latencies = [], []
            for sample in samples:
                start = perf_counter()
                result = await search_knowledge_base(
                    db,
                    active_settings,
                    client,
                    kb_ids=[kb_id],
                    query=sample["query"],
                    top_k=TOP_K,
                    reranker=active_reranker,
                )
                latencies.append((perf_counter() - start) * 1000)
                if result.degraded_reason:
                    raise RuntimeError(f"{name}, {sample['id']}: {result.degraded_reason}")
                snippets = [snippet.casefold() for snippet in sample["expectedSnippets"]]
                ranks.append(
                    next(
                        (
                            rank
                            for rank, candidate in enumerate(result.candidates[:TOP_K], start=1)
                            if candidate.document_title == sample["expectedDoc"]
                            and all(snippet in candidate.text.casefold() for snippet in snippets)
                        ),
                        0,
                    )
                )
            results[name] = Metrics(
                recall_at_3=sum(0 < rank <= 3 for rank in ranks) / len(samples),
                recall_at_5=sum(rank > 0 for rank in ranks) / len(samples),
                mrr=sum(1 / rank for rank in ranks if rank) / len(samples),
                p50_ms=median(latencies),
            )
        return results


def render_report(results: dict[str, Metrics]) -> str:
    lines = [
        "| Strategy | Recall@3 | Recall@5 | MRR (Top-5) | P50 Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in results.items():
        lines.append(
            f"| {name} | {metrics.recall_at_3:.3f} | {metrics.recall_at_5:.3f} | "
            f"{metrics.mrr:.3f} | {metrics.p50_ms:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the configured model APIs")
    parser.add_argument("--output", type=Path, help="Also write the Markdown report to this path")
    args = parser.parse_args()
    report = render_report(asyncio.run(run_eval(live=args.live)))
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
