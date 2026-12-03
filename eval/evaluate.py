"""Evaluate retrieval configurations against eval/gold.jsonl using ranx, latency stats, and significance tests."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("IR_DATASETS_HOME", "/tmp/ir_datasets")

from elasticsearch import Elasticsearch
import matplotlib.pyplot as plt
import numpy as np
from ranx import Qrels, Run, evaluate
from scipy import stats

from api.main import build_search_query
from index.build_index import DEFAULT_CLEAN_PATH, create_and_index
from search.hybrid import DenseRetriever, reciprocal_rank_fusion

DEFAULT_GOLD_PATH = Path("eval/gold.jsonl")
DEFAULT_RESULTS_DIR = Path("eval/results")
METRICS = [
    "precision@5",
    "precision@10",
    "recall@5",
    "recall@10",
    "mrr",
    "map",
    "ndcg@5",
    "ndcg@10",
]


def load_gold(gold_path: Path = DEFAULT_GOLD_PATH) -> tuple[list[dict[str, Any]], Qrels]:
    """Load gold queries and qrels (graded relevance 0/1/2) from JSONL."""
    queries: list[dict[str, Any]] = []
    qrels_dict: dict[str, dict[str, int]] = {}
    with gold_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            qid = str(item["query_id"])
            queries.append(item)
            qrels_dict[qid] = {
                str(doc_id): int(rel)
                for doc_id, rel in item.get("relevant", {}).items()
                if int(rel) > 0
            }
    return queries, Qrels(qrels_dict)


def run_es_config(
    es: Elasticsearch,
    queries: list[dict[str, Any]],
    index_name: str,
    fields: list[str],
    use_phrases: bool = True,
    fuzziness: str | None = None,
    top_k: int = 20,
) -> tuple[Run, list[float]]:
    """Execute all gold queries against Elasticsearch and return ranx Run + latencies in ms."""
    run_dict: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []

    # Warm up ES index/cache before measuring steady-state per-query latency
    es.search(index=index_name, body={"query": {"match_all": {}}, "size": 1})

    for item in queries:
        qid = str(item["query_id"])
        q_text = item["query"]

        if use_phrases and fields != ["body"]:
            # Derive title boost if specified as title^N
            boost = 1.0
            for f in fields:
                if f.startswith("title^"):
                    boost = float(f.split("^", 1)[1])
            query_dsl = build_search_query(q=q_text, title_boost=boost, fuzziness=fuzziness)
        else:
            clean_q = q_text.replace('"', "").strip() if not use_phrases else q_text.strip()
            mm: dict[str, Any] = {"query": clean_q, "fields": fields}
            if fuzziness:
                mm["fuzziness"] = fuzziness
            query_dsl = {"multi_match": mm}

        t0 = time.perf_counter()
        resp = es.search(index=index_name, body={"query": query_dsl, "size": top_k})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        hits = resp.get("hits", {}).get("hits", [])
        run_dict[qid] = {str(h["_id"]): float(h["_score"] or 0.0) for h in hits}

    return Run(run_dict), latencies_ms


def run_dense_config(
    retriever: DenseRetriever,
    queries: list[dict[str, Any]],
    top_k: int = 50,
) -> tuple[Run, list[float]]:
    """Execute all gold queries against DenseRetriever and return ranx Run + latencies in ms."""
    run_dict: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []

    if hasattr(retriever, "encode_query") and hasattr(retriever.encode_query, "cache_clear"):
        retriever.encode_query.cache_clear()

    # Warm up model/embeddings and MPS/CPU kernels with non-gold dummy queries
    retriever.search("warmup query benchmark", top_k=top_k)
    retriever.search("notizia economia italia", top_k=top_k)

    for item in queries:
        qid = str(item["query_id"])
        clean_q = item["query"].replace('"', "").strip()
        t0 = time.perf_counter()
        hits = retriever.search(clean_q, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        run_dict[qid] = {doc_id: float(score) for doc_id, score in hits}

    return Run(run_dict), latencies_ms


def run_hybrid_config(
    es: Elasticsearch,
    retriever: DenseRetriever,
    queries: list[dict[str, Any]],
    index_name: str = "news",
    title_boost: float = 1.0,
    top_k: int = 50,
    rrf_k: int = 60,
) -> tuple[Run, list[float]]:
    """Execute all gold queries combining BM25 + Dense in parallel via RRF and return ranx Run + latencies in ms."""
    run_dict: dict[str, dict[str, float]] = {}
    latencies_ms: list[float] = []

    if hasattr(retriever, "encode_query") and hasattr(retriever.encode_query, "cache_clear"):
        retriever.encode_query.cache_clear()

    # Warm up ES and DenseRetriever kernels before measuring steady-state latency
    es.search(index=index_name, body={"query": {"match_all": {}}, "size": 1})
    retriever.search("warmup query benchmark", top_k=top_k)
    retriever.search("notizia economia italia", top_k=top_k)

    with ThreadPoolExecutor(max_workers=2) as executor:
        for item in queries:
            qid = str(item["query_id"])
            q_text = item["query"]
            clean_q = q_text.replace('"', "").strip()
            query_dsl = build_search_query(q=q_text, title_boost=title_boost)

            t0 = time.perf_counter()
            bm25_future = executor.submit(
                es.search,
                index=index_name,
                body={"query": query_dsl, "size": top_k},
            )
            dense_future = executor.submit(retriever.search, clean_q, top_k=top_k)
            resp = bm25_future.result()
            dense_hits = dense_future.result()

            bm25_ids = [str(h["_id"]) for h in resp.get("hits", {}).get("hits", [])]
            dense_ids = [doc_id for doc_id, _ in dense_hits]
            fused = reciprocal_rank_fusion(bm25_ids, dense_ids, k=rrf_k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            run_dict[qid] = {doc_id: float(score) for doc_id, score in fused[:top_k]}

    return Run(run_dict), latencies_ms


def _score_run(
    name: str,
    run: Run,
    latencies: list[float],
    queries: list[dict[str, Any]],
    qrels: Qrels,
) -> tuple[dict[str, Any], np.ndarray]:
    scores = evaluate(qrels, run, METRICS, return_mean=True)
    per_q = evaluate(qrels, run, ["ndcg@10"], return_mean=False)
    if isinstance(per_q, dict) and "ndcg@10" in per_q:
        q_scores = np.array([per_q["ndcg@10"].get(str(q["query_id"]), 0.0) for q in queries], dtype=float)
    else:
        q_scores = np.asarray(per_q, dtype=float)

    row: dict[str, Any] = {"config": name}
    for m in METRICS:
        row[m] = round(float(scores[m]), 4)
    row["latency_mean_ms"] = round(float(np.mean(latencies)), 2)
    row["latency_p95_ms"] = round(float(np.percentile(latencies, 95)), 2)
    return row, q_scores


def evaluate_configs(
    es: Elasticsearch,
    queries: list[dict[str, Any]],
    qrels: Qrels,
    configs: list[dict[str, Any]],
    retriever: DenseRetriever | None = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Evaluate a list of retrieval configs and return summary rows and per-query nDCG@10 arrays."""
    rows: list[dict[str, Any]] = []
    per_query_ndcg10: dict[str, np.ndarray] = {}

    for cfg in configs:
        name = cfg["name"]
        mode = cfg.get("mode", "es")
        if mode == "dense":
            assert retriever is not None
            run, latencies = run_dense_config(
                retriever=retriever,
                queries=queries,
                top_k=cfg.get("top_k", 50),
            )
        elif mode == "hybrid":
            assert retriever is not None
            run, latencies = run_hybrid_config(
                es=es,
                retriever=retriever,
                queries=queries,
                index_name=cfg.get("index", "news"),
                title_boost=cfg.get("title_boost", 1.0),
                top_k=cfg.get("top_k", 50),
                rrf_k=cfg.get("rrf_k", 60),
            )
        else:
            run, latencies = run_es_config(
                es=es,
                queries=queries,
                index_name=cfg["index"],
                fields=cfg["fields"],
                use_phrases=cfg.get("use_phrases", True),
                fuzziness=cfg.get("fuzziness"),
                top_k=cfg.get("top_k", 20),
            )

        row, q_scores = _score_run(name, run, latencies, queries, qrels)
        per_query_ndcg10[name] = q_scores
        rows.append(row)

    return rows, per_query_ndcg10


def compute_significance(
    per_query_scores: dict[str, np.ndarray],
    baseline_name: str,
) -> list[dict[str, Any]]:
    """Run paired t-test and Wilcoxon signed-rank test vs baseline on per-query nDCG@10."""
    base = per_query_scores[baseline_name]
    results: list[dict[str, Any]] = []
    for name, vals in per_query_scores.items():
        if name == baseline_name:
            continue
        diff = vals - base
        t_stat, t_pval = stats.ttest_rel(vals, base)
        try:
            _, w_pval = stats.wilcoxon(vals, base)
        except ValueError:
            w_pval = 1.0
        results.append(
            {
                "config": name,
                "vs_baseline": baseline_name,
                "mean_diff_ndcg10": round(float(np.mean(diff)), 4),
                "paired_t_stat": round(float(t_stat), 4) if not np.isnan(t_stat) else 0.0,
                "paired_t_pvalue": round(float(t_pval), 6) if not np.isnan(t_pval) else 1.0,
                "wilcoxon_pvalue": round(float(w_pval), 6),
                "significant_0_05": bool(t_pval < 0.05) if not np.isnan(t_pval) else False,
            }
        )
    return results


def save_outputs(
    rows: list[dict[str, Any]],
    sig_rows: list[dict[str, Any]],
    output_dir: Path = DEFAULT_RESULTS_DIR,
) -> None:
    """Save CSV tables and comparison bar chart for presentation slides."""
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "experiments_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if sig_rows:
        sig_path = output_dir / "significance_tests.csv"
        with sig_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(sig_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sig_rows)

    names = [r["config"] for r in rows]
    ndcg10 = [r["ndcg@10"] for r in rows]
    mrr = [r["mrr"] for r in rows]
    map_vals = [r["map"] for r in rows]

    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width, ndcg10, width, label="nDCG@10")
    ax.bar(x, mrr, width, label="MRR")
    ax.bar(x + width, map_vals, width, label="MAP")
    ax.set_ylabel("Score")
    ax.set_title("Confronto configurazioni di retrieval (gold set it.wikinews)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=150)
    plt.close(fig)


def default_experiment_configs(
    italian_index: str = "news",
    standard_index: str = "news_standard",
) -> list[dict[str, Any]]:
    """Return baseline and experimental Elasticsearch retrieval configurations."""
    return [
        {"name": "standard_title3_body", "index": standard_index, "fields": ["title^3", "body"], "use_phrases": True},
        {"name": "italian_body_only", "index": italian_index, "fields": ["body"], "use_phrases": False},
        {"name": "italian_title1_body", "index": italian_index, "fields": ["title^1", "body"], "use_phrases": True},
        {"name": "italian_title2_body", "index": italian_index, "fields": ["title^2", "body"], "use_phrases": True},
        {"name": "italian_title3_body", "index": italian_index, "fields": ["title^3", "body"], "use_phrases": True},
        {"name": "italian_title5_body", "index": italian_index, "fields": ["title^5", "body"], "use_phrases": True},
        {"name": "italian_title3_no_phrase", "index": italian_index, "fields": ["title^3", "body"], "use_phrases": False},
        {"name": "italian_title3_fuzzy", "index": italian_index, "fields": ["title^3", "body"], "use_phrases": True, "fuzziness": "AUTO"},
    ]


def evaluate_bm25_sweep(
    es: Elasticsearch,
    queries: list[dict[str, Any]],
    qrels: Qrels,
    clean_path: Path = DEFAULT_CLEAN_PATH,
    grid: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Benchmark multiple BM25 (k1, b) combinations using temporary Italian indices."""
    grid = grid or [(0.9, 0.4), (1.2, 0.3), (1.2, 0.75), (1.5, 0.75), (1.8, 0.9)]
    rows: list[dict[str, Any]] = []
    for k1, b in grid:
        if k1 == 1.2 and b == 0.75 and es.indices.exists(index="news"):
            idx_name = "news"
            cleanup = False
        else:
            idx_name = f"tmp_bm25_k{str(k1).replace('.', '')}_b{str(b).replace('.', '')}"
            create_and_index(
                es,
                clean_path=clean_path,
                index_name=idx_name,
                analyzer="italian",
                bm25_k1=k1,
                bm25_b=b,
                recreate=True,
            )
            cleanup = True
        try:
            cfg = [
                {
                    "name": f"bm25_k1={k1}_b={b}",
                    "index": idx_name,
                    "fields": ["title^3", "body"],
                    "use_phrases": True,
                }
            ]
            sweep_rows, _ = evaluate_configs(es, queries, qrels, cfg)
            sweep_rows[0]["k1"] = k1
            sweep_rows[0]["b"] = b
            rows.append(sweep_rows[0])
        finally:
            if cleanup and es.indices.exists(index=idx_name):
                es.indices.delete(index=idx_name)
    return rows


def analyze_by_query_type(
    queries: list[dict[str, Any]],
    per_query_ndcg10: dict[str, np.ndarray],
    config_name: str,
    compare_configs: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate mean nDCG@10 by query type, optionally comparing BM25 vs Dense vs Hybrid."""
    target_configs = [c for c in (compare_configs or [config_name]) if c in per_query_ndcg10]
    if not target_configs:
        target_configs = [config_name]

    by_type: dict[str, list[int]] = {}
    for idx, q in enumerate(queries):
        qtype = q.get("type", "unknown")
        by_type.setdefault(qtype, []).append(idx)

    summary: list[dict[str, Any]] = []
    for qtype, indices in sorted(by_type.items()):
        row: dict[str, Any] = {"query_type": qtype, "count": len(indices)}
        best_name = ""
        best_val = -1.0
        for cname in target_configs:
            arr = per_query_ndcg10[cname][indices]
            mean_val = round(float(np.mean(arr)), 4)
            row[f"{cname}_ndcg10"] = mean_val
            if mean_val > best_val:
                best_val = mean_val
                best_name = cname
        primary_arr = per_query_ndcg10[config_name][indices]
        row["min_ndcg10"] = round(float(np.min(primary_arr)), 4)
        row["low_score_queries (<0.3)"] = int(np.sum(primary_arr < 0.3))
        row["best_config"] = best_name
        summary.append(row)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval configs on eval/gold.jsonl.")
    parser.add_argument("--es-url", default=os.environ.get("ES_URL", "http://localhost:9200"))
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--italian-index", default="news")
    parser.add_argument("--standard-index", default="news_standard")
    parser.add_argument("--bm25-sweep", action="store_true", help="Also sweep BM25 k1 and b parameters.")
    parser.add_argument("--clean-path", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--skip-dense", action="store_true", help="Skip dense and hybrid configs.")
    args = parser.parse_args(argv)

    es = Elasticsearch(args.es_url)
    queries, qrels = load_gold(args.gold)
    configs = [
        cfg
        for cfg in default_experiment_configs(args.italian_index, args.standard_index)
        if es.indices.exists(index=cfg["index"])
    ]
    if not configs:
        raise RuntimeError("No target Elasticsearch indices found.")

    retriever = DenseRetriever()
    if not args.skip_dense and retriever.is_available():
        configs.append({"name": "dense_e5_small", "mode": "dense", "top_k": 50})
        configs.append(
            {
                "name": "hybrid_bm25_e5_rrf",
                "mode": "hybrid",
                "index": args.italian_index,
                "title_boost": 1.0,
                "top_k": 50,
                "rrf_k": 60,
            }
        )

    rows, per_q = evaluate_configs(es, queries, qrels, configs, retriever=retriever)
    baseline = "italian_title1_body" if "italian_title1_body" in per_q else configs[0]["name"]
    sig_rows = compute_significance(per_q, baseline_name=baseline)
    save_outputs(rows, sig_rows, output_dir=args.output_dir)

    best_cfg = max(rows, key=lambda r: r["ndcg@10"])["config"]
    type_rows = analyze_by_query_type(
        queries,
        per_q,
        config_name=best_cfg,
        compare_configs=["italian_title1_body", "dense_e5_small", "hybrid_bm25_e5_rrf"],
    )
    with (args.output_dir / "error_analysis_by_type.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(type_rows[0].keys()))
        writer.writeheader()
        writer.writerows(type_rows)

    print("=== Main Configs ===")
    for r in rows:
        print(
            f"{r['config']:26s} | nDCG@10={r['ndcg@10']:.4f} | MRR={r['mrr']:.4f} "
            f"| MAP={r['map']:.4f} | P@5={r['precision@5']:.4f} | mean={r['latency_mean_ms']}ms"
        )

    print("\n=== Significance vs", baseline, "===")
    for s in sig_rows:
        print(
            f"{s['config']:26s} | diff={s['mean_diff_ndcg10']:+.4f} "
            f"| t_p={s['paired_t_pvalue']:.6f} | sig={s['significant_0_05']}"
        )

    print(f"\n=== Breakdown by query type ({best_cfg}) ===")
    for t in type_rows:
        print(t)

    if args.bm25_sweep:
        bm25_rows = evaluate_bm25_sweep(es, queries, qrels, clean_path=args.clean_path)
        bm25_csv = args.output_dir / "bm25_sweep.csv"
        with bm25_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(bm25_rows[0].keys()))
            writer.writeheader()
            writer.writerows(bm25_rows)
        print("\n=== BM25 Parameter Sweep ===")
        for r in bm25_rows:
            print(
                f"{r['config']:26s} | nDCG@10={r['ndcg@10']:.4f} | MRR={r['mrr']:.4f} "
                f"| MAP={r['map']:.4f} | P@5={r['precision@5']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
