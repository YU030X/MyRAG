import asyncio
import json

from myrag.config import Settings
from myrag.db import Database, utc_now
from myrag.ingestion import ingest_file

from eval.run_eval import (
    CORPUS_DIR,
    LOCAL_EMBEDDING_MODEL,
    LocalLLMClient,
    load_dataset,
    render_report,
    run_eval,
)


def test_dataset_annotations_exist_in_corpus():
    corpus = {
        path.stem: path.read_text(encoding="utf-8").casefold() for path in CORPUS_DIR.glob("*.md")
    }
    samples = load_dataset()
    assert len(corpus) == 8
    assert len(samples) == 40
    assert len({sample["id"] for sample in samples}) == len(samples)
    assert sum(sample.get("expectRefusal") is True for sample in samples) == 6
    for sample in samples:
        assert sample["query"].strip(), sample["id"]
        if sample.get("expectRefusal") is True:
            assert sample["expectedDoc"] is None, sample["id"]
            assert sample["expectedSnippets"] == [], sample["id"]
            continue
        assert sample.get("expectRefusal", False) is False, sample["id"]
        assert sample["expectedDoc"] in corpus, sample["id"]
        assert sample["expectedSnippets"], sample["id"]
        for snippet in sample["expectedSnippets"]:
            assert snippet.strip() and snippet.casefold() in corpus[sample["expectedDoc"]], (
                sample["id"],
                snippet,
            )


def test_offline_eval_and_markdown_report():
    results = asyncio.run(run_eval())
    assert list(results) == ["Keyword", "Hybrid (RRF)", "Hybrid + Rerank"]
    expected_rows = []
    for name, metrics in results.items():
        assert 0 <= metrics.recall_at_3 <= metrics.recall_at_5 <= 1
        assert 0 <= metrics.mrr <= 1
        assert metrics.refusal_acc is not None and 0 <= metrics.refusal_acc <= 1
        assert metrics.p50_ms >= 0
        counts = (metrics.confident_count, metrics.ambiguous_count, metrics.refused_count)
        if name == "Hybrid + Rerank":
            assert all(count is not None and count >= 0 for count in counts)
            zones = "/".join(map(str, counts))
        else:
            assert counts == (None, None, None)
            zones = "-"
        expected_rows.append(
            f"| {name} | {metrics.recall_at_3:.3f} | {metrics.recall_at_5:.3f} | "
            f"{metrics.mrr:.3f} | {metrics.refusal_acc:.3f} | {zones} | {metrics.p50_ms:.2f} |"
        )

    report = render_report(results)
    rows = report.splitlines()
    assert rows[0] == (
        "| Strategy | Recall@3 | Recall@5 | MRR (Top-5) | Refusal Acc | Zones (C/A/R) | "
        "P50 Latency (ms) |"
    )
    assert rows[1] == "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    assert rows[2:] == expected_rows
    assert report.endswith("\n")


def test_offline_contextual_comparison():
    results = asyncio.run(run_eval(contextual=True))
    baselines = ["Keyword", "Hybrid (RRF)", "Hybrid + Rerank"]
    contextual = [f"{name} [Contextual]" for name in baselines]
    assert list(results) == baselines + contextual

    _, deltas = render_report(results).strip().split("\n\n")
    assert deltas.splitlines() == [
        "| Contextual vs. baseline | Δ Recall@3 | Δ Recall@5 | Δ MRR (Top-5) |",
        "| --- | ---: | ---: | ---: |",
        *(
            f"| {name} | {results[name].recall_at_3 - results[base].recall_at_3:+.3f} | "
            f"{results[name].recall_at_5 - results[base].recall_at_5:+.3f} | "
            f"{results[name].mrr - results[base].mrr:+.3f} |"
            for base, name in zip(baselines, contextual, strict=True)
        ),
    ]


def test_offline_multiple_rerank_models():
    results = asyncio.run(run_eval(rerank_models=["model-b", "model-a"]))
    assert list(results) == [
        "Keyword",
        "Hybrid (RRF)",
        "Hybrid + Rerank (model-b)",
        "Hybrid + Rerank (model-a)",
    ]


def test_eval_reads_existing_database(tmp_path):
    settings = Settings.model_construct(
        myrag_data_dir=tmp_path, embedding_model=LOCAL_EMBEDDING_MODEL
    )
    db_path = settings.db_path
    db = Database(db_path)
    db.init_schema()
    now = utc_now()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("existing", "Existing KB", now, now),
        )
    evidence = "Zephyr calibration uses a copper prism."
    document = asyncio.run(
        ingest_file(
            db,
            settings,
            LocalLLMClient(),
            kb_id="existing",
            filename="zephyr.md",
            content=evidence.encode(),
        )
    )
    assert document.status == "READY", document.error_message
    dataset = tmp_path / "dataset.json"
    sample = {
        "id": "zephyr",
        "query": evidence,
        "expectedDoc": "zephyr",
        "expectedSnippets": [evidence],
    }
    dataset.write_text(json.dumps([sample]), encoding="utf-8")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    results = asyncio.run(run_eval(dataset=dataset, db=db_path, kb_id="existing"))

    assert len(results) == 3
    assert all(metrics.recall_at_3 == 1 for metrics in results.values())
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
