"""Create Elasticsearch indices (italian and standard) and bulk-index data/clean.jsonl."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Iterator

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

DEFAULT_CLEAN_PATH = Path("data/clean.jsonl")
DEFAULT_ES_URL = "http://localhost:9200"


def build_index_body(
    analyzer: str = "italian",
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
) -> dict[str, Any]:
    """Return Elasticsearch index settings and mappings for Wikinews articles."""
    return {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "similarity": {
                "custom_bm25": {
                    "type": "BM25",
                    "k1": bm25_k1,
                    "b": bm25_b,
                }
            },
        },
        "mappings": {
            "properties": {
                "title": {"type": "text", "analyzer": analyzer, "similarity": "custom_bm25"},
                "body": {"type": "text", "analyzer": analyzer, "similarity": "custom_bm25"},
                "categories": {"type": "keyword"},
                "date": {"type": "date"},
                "url": {"type": "keyword"},
            }
        },
    }


def iter_clean_docs(clean_path: Path, index_name: str) -> Iterator[dict[str, Any]]:
    """Yield bulk-index actions from data/clean.jsonl."""
    with clean_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            doc_id = doc.pop("id")
            yield {
                "_index": index_name,
                "_id": doc_id,
                "_source": doc,
            }


def create_and_index(
    es: Elasticsearch,
    clean_path: Path,
    index_name: str = "news",
    analyzer: str = "italian",
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
    recreate: bool = True,
) -> dict[str, int]:
    """Create the target index, bulk-index documents, refresh, and verify count."""
    if recreate and es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)

    if not es.indices.exists(index=index_name):
        es.indices.create(
            index=index_name,
            body=build_index_body(analyzer=analyzer, bm25_k1=bm25_k1, bm25_b=bm25_b),
        )

    expected = sum(1 for line in clean_path.open("r", encoding="utf-8") if line.strip())
    success, errors = bulk(
        es,
        iter_clean_docs(clean_path, index_name=index_name),
        chunk_size=500,
        raise_on_error=False,
    )
    es.indices.refresh(index=index_name)
    actual = es.count(index=index_name)["count"]

    return {
        "expected": expected,
        "indexed": success,
        "errors": len(errors) if isinstance(errors, list) else int(errors),
        "actual_count": actual,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create ES indices and bulk-index clean.jsonl.")
    parser.add_argument("--es-url", default=os.environ.get("ES_URL", DEFAULT_ES_URL))
    parser.add_argument("--input", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--index", default="news")
    parser.add_argument("--analyzer", default="italian")
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument(
        "--with-standard",
        action="store_true",
        help="Also build a `<index>_standard` index using the standard analyzer for experiments.",
    )
    args = parser.parse_args(argv)

    es = Elasticsearch(args.es_url)
    res = create_and_index(
        es,
        clean_path=args.input,
        index_name=args.index,
        analyzer=args.analyzer,
        bm25_k1=args.k1,
        bm25_b=args.b,
    )
    print(f"[{args.index}] expected={res['expected']} indexed={res['indexed']} actual={res['actual_count']} errors={res['errors']}")

    if args.with_standard:
        std_name = f"{args.index}_standard"
        res_std = create_and_index(
            es,
            clean_path=args.input,
            index_name=std_name,
            analyzer="standard",
            bm25_k1=args.k1,
            bm25_b=args.b,
        )
        print(f"[{std_name}] expected={res_std['expected']} indexed={res_std['indexed']} actual={res_std['actual_count']} errors={res_std['errors']}")

    return 0 if res["expected"] == res["actual_count"] and res["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
