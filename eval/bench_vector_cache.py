from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from myrag.db import Database, utc_now
from myrag.retrieval import VectorIndexCache

CHUNK_COUNT = 10_000
DIMENSION = 512
HOT_RUNS = 50
MODEL = "synthetic"


def seed(db: Database, vectors: np.ndarray) -> None:
    db.init_schema()
    now = utc_now()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) VALUES ('kb', ?, ?, ?)",
            ("Benchmark", now, now),
        )
        conn.execute(
            """
            INSERT INTO documents
                (id, kb_id, title, source_type, content_hash, status, chunk_count,
                 created_at, updated_at)
            VALUES ('doc', 'kb', 'Synthetic', 'txt', '', 'READY', ?, ?, ?)
            """,
            (CHUNK_COUNT, now, now),
        )
        conn.executemany(
            """
            INSERT INTO chunks
                (id, doc_id, kb_id, chunk_index, text, locator_json, embedding, embedding_dim,
                 embedding_model)
            VALUES (?, 'doc', 'kb', ?, '', '{}', ?, ?, ?)
            """,
            (
                (f"chunk-{index:05}", index, vector.tobytes(), DIMENSION, MODEL)
                for index, vector in enumerate(vectors)
            ),
        )


def main() -> None:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((CHUNK_COUNT, DIMENSION), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = rng.standard_normal((HOT_RUNS, DIMENSION), dtype=np.float32).tolist()

    with TemporaryDirectory() as directory:
        db = Database(Path(directory) / "bench.db")
        seed(db, vectors)
        cache = VectorIndexCache()

        start = perf_counter()
        cold_result = cache.score(db, ["kb"], MODEL, queries[0], 0.0)
        cold_ms = (perf_counter() - start) * 1000
        assert cold_result[0] == "hybrid" and len(cold_result[1]) == 20

        hot_ms = []
        db_access_error = AssertionError("热查询触发了 SQLite 访问")
        with patch.object(db, "connect", side_effect=db_access_error) as connect:
            for index, query in enumerate(queries):
                start = perf_counter()
                result = cache.score(db, ["kb"], MODEL, query, 0.0)
                hot_ms.append((perf_counter() - start) * 1000)
                assert len(result[1]) == 20
                if index == 0:
                    assert result == cold_result
            connect.assert_not_called()

    p50, p95 = np.percentile(hot_ms, (50, 95))
    worst = max(hot_ms)
    print(f"{CHUNK_COUNT:,} 条切片 × {DIMENSION} 维 float32")
    print(f"冷查询（SQLite BLOB 加载、矩阵构建、打分） {cold_ms:.3f} ms")
    print(f"热查询（{HOT_RUNS} 次） P50 {p50:.3f} ms / P95 {p95:.3f} ms / Max {worst:.3f} ms")
    print("热查询 SQLite 向量读取 0 次")
    assert worst < 10, f"热查询最大耗时 {worst:.3f} ms，超过 10 ms 目标"


if __name__ == "__main__":
    main()
