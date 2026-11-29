from __future__ import annotations

import argparse
import asyncio
import math
import os
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import AsyncExitStack, closing, contextmanager
from pathlib import Path
from time import perf_counter

from myrag.config import Settings
from myrag.db import Database
from myrag.llm import OpenAICompatibleClient, OpenAICompatibleReranker
from myrag.retrieval import RetrievalOutput, VectorIndexCache, search_chunks

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_QUERIES = [
    "计算机软件保护条例",
    "法律法规的相关知识点",
    "法律法规可能会考到什么",
    "量子计算与火星探测器发射时间",
]


class ReadOnlyDatabase(Database):
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            yield conn


def _cell(value: str) -> str:
    return " ".join(value.splitlines()).replace("\\", "\\\\").replace("|", r"\|")


def _score(value: float | None, decimals: int) -> str:
    return "—" if value is None else f"{value:.{decimals}f}"


def _print_row(query: str, result: RetrievalOutput, elapsed_ms: int) -> None:
    top = result.rerank_top_candidate
    title = dual_hit = "—"
    if top is not None:
        title = top.heading_path[-1] if top.heading_path else top.document_title
        dual_hit = "是" if top.keyword_score is not None and top.vector_score is not None else "否"
    cells = (
        _cell(query),
        _cell(title),
        _score(result.rerank_top_score, 3),
        _score(result.rerank_median_score, 4),
        _score(result.rerank_z_score, 2),
        dual_hit,
        result.rerank_zone or ("降级" if result.rerank_degraded else "跳过"),
        str(len(result.candidates)) if result.reranked else "—",
        str(elapsed_ms),
    )
    print(f"| {' | '.join(cells)} |")


async def _probe(args: argparse.Namespace) -> None:
    settings = Settings(_env_file=_ROOT / ".env")
    data_dir = settings.myrag_data_dir.expanduser()
    db = ReadOnlyDatabase(_ROOT / data_dir / "myrag.db")
    if not db.db_path.is_file():
        raise ValueError(f"数据库不存在：{db.db_path}")
    settings = settings.apply_overrides(db.load_settings_overrides())
    api_key = args.api_key
    if api_key is None:
        api_key = os.getenv("RERANK_API_KEY") or os.getenv("MYRAG_PROBE_API_KEY")
    overrides = {
        "rerank_base_url": args.base_url,
        "rerank_api_key": api_key,
        "rerank_model": args.model,
    }
    settings = settings.model_copy(
        update={key: value for key, value in overrides.items() if value is not None}
    )
    if not settings.rerank_configured:
        raise ValueError("重排配置不完整，请检查接口地址、模型名称和密钥")

    with db.connect() as conn:
        if args.kb_id is None:
            kb = conn.execute(
                "SELECT id FROM knowledge_bases ORDER BY updated_at DESC, id LIMIT 1"
            ).fetchone()
        else:
            kb = conn.execute(
                "SELECT id FROM knowledge_bases WHERE id = ?", (args.kb_id,)
            ).fetchone()
    if kb is None:
        raise ValueError("找不到要探测的知识库")

    async with AsyncExitStack() as stack:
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
        vector_cache = VectorIndexCache()
        print("| 问句 | Top-1 标题 | Top-1 分数 | 中位数 | Z-score | 双路命中 |"
              " 分区 | 保留条数 | 耗时 (ms) |")
        print("| --- | --- | ---: | ---: | ---: | :---: | --- | ---: | ---: |")
        for query in args.queries:
            start = perf_counter()
            result = await search_chunks(
                db,
                settings,
                client,
                kb_ids=[kb["id"]],
                query=query,
                rerank_min_score=args.min_score,
                expand_adjacent=False,
                reranker=reranker,
                vector_cache=vector_cache,
            )
            _print_row(query, result, round((perf_counter() - start) * 1000))
            if result.degraded_reason:
                print(f"{_cell(query)}：{result.degraded_reason}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="用本地知识库探测不同重排模型的三态门控结果")
    parser.add_argument("--kb-id", help="知识库 ID，默认使用最近更新的知识库")
    parser.add_argument("--base-url", help="覆盖重排接口地址")
    parser.add_argument(
        "--api-key", help="覆盖密钥，也可使用 RERANK_API_KEY 或 MYRAG_PROBE_API_KEY"
    )
    parser.add_argument("--model", help="覆盖重排模型")
    parser.add_argument("--min-score", type=float, help="覆盖重排阈值，支持原始 logit 阈值")
    parser.add_argument("--queries", nargs="+", default=_DEFAULT_QUERIES, help="要探测的问句")
    args = parser.parse_args()
    if args.min_score is not None and not math.isfinite(args.min_score):
        parser.error("--min-score 必须是有限数值")
    try:
        asyncio.run(_probe(args))
    except (ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"探测失败：{exc}\n")


if __name__ == "__main__":
    main()
