"""Unit tests for evaluation loader, significance tests, and output export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval.evaluate import compute_significance, load_gold, save_outputs


def test_load_gold_and_significance_and_save(tmp_path: Path) -> None:
    gold_file = tmp_path / "gold.jsonl"
    rows = [
        {"query_id": "q1", "query": "roma", "relevant": {"1": 2, "2": 1, "3": 0}},
        {"query_id": "q2", "query": "milano", "relevant": {"4": 2, "5": 1}},
    ]
    gold_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    queries, qrels = load_gold(gold_file)
    assert len(queries) == 2
    assert "3" not in qrels.qrels["q1"]
    assert qrels.qrels["q1"]["1"] == 2

    per_q = {
        "base": np.array([0.4, 0.5, 0.3, 0.6]),
        "better": np.array([0.7, 0.8, 0.6, 0.9]),
    }
    sig = compute_significance(per_q, baseline_name="base")
    assert len(sig) == 1
    assert sig[0]["mean_diff_ndcg10"] == 0.3
    assert sig[0]["significant_0_05"] is True

    summary_rows = [
        {
            "config": "base",
            "precision@5": 0.4,
            "precision@10": 0.3,
            "recall@5": 0.5,
            "recall@10": 0.7,
            "mrr": 0.5,
            "map": 0.45,
            "ndcg@5": 0.45,
            "ndcg@10": 0.48,
            "latency_mean_ms": 5.0,
            "latency_p95_ms": 8.0,
        }
    ]
    out_dir = tmp_path / "results"
    save_outputs(summary_rows, sig, output_dir=out_dir)
    assert (out_dir / "experiments_summary.csv").exists()
    assert (out_dir / "significance_tests.csv").exists()
    assert (out_dir / "comparison.png").exists()
