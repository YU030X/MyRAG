import asyncio

from eval.run_eval import CORPUS_DIR, load_dataset, render_report, run_eval


def test_dataset_annotations_exist_in_corpus():
    corpus = {
        path.stem: path.read_text(encoding="utf-8").casefold() for path in CORPUS_DIR.glob("*.md")
    }
    samples = load_dataset()
    assert 6 <= len(corpus) <= 8
    assert 25 <= len(samples) <= 30
    assert len({sample["id"] for sample in samples}) == len(samples)
    for sample in samples:
        assert sample["query"].strip(), sample["id"]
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
    for metrics in results.values():
        assert 0 <= metrics.recall_at_3 <= metrics.recall_at_5 <= 1
        assert 0 <= metrics.mrr <= 1
        assert metrics.p50_ms >= 0

    report = render_report(results)
    rows = report.splitlines()
    assert rows[0] == "| Strategy | Recall@3 | Recall@5 | MRR (Top-5) | P50 Latency (ms) |"
    assert rows[1] == "| --- | ---: | ---: | ---: | ---: |"
    assert rows[2:] == [
        f"| {name} | {metrics.recall_at_3:.3f} | {metrics.recall_at_5:.3f} | "
        f"{metrics.mrr:.3f} | {metrics.p50_ms:.2f} |"
        for name, metrics in results.items()
    ]
    assert report.endswith("\n")
