"""Integration tests against a live Elasticsearch instance (skipped if ES is unreachable)."""

from __future__ import annotations

import os
from pathlib import Path

from elasticsearch import Elasticsearch
from fastapi.testclient import TestClient
import pytest

import api.main as api_main

ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
ES_INDEX = os.environ.get("ES_INDEX", "news")


def _es_is_up() -> bool:
    try:
        es = Elasticsearch(ES_URL, request_timeout=2)
        return bool(es.ping())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _es_is_up(),
    reason=f"Elasticsearch not reachable at {ES_URL}",
)


def test_index_count_and_document_fields() -> None:
    es = Elasticsearch(ES_URL)
    assert es.indices.exists(index=ES_INDEX), f"Index '{ES_INDEX}' does not exist"

    clean_path = Path("data/clean.jsonl")
    if clean_path.exists():
        expected = sum(1 for line in clean_path.open("r", encoding="utf-8") if line.strip())
        actual = es.count(index=ES_INDEX)["count"]
        assert actual == expected

    sample = es.search(index=ES_INDEX, size=1)
    hits = sample["hits"]["hits"]
    assert len(hits) == 1
    src = hits[0]["_source"]
    for field in ("title", "body", "date", "categories", "url"):
        assert field in src


def test_end_to_end_api_search() -> None:
    client = TestClient(api_main.app)
    health = client.get("/health")
    assert health.status_code == 200

    res = client.get("/search?q=Italia&page=1&page_size=5")
    assert res.status_code == 200
    payload = res.json()
    assert payload["total"] > 0
    assert len(payload["results"]) <= 5
    first = payload["results"][0]
    assert first["title"]
    assert first["snippet"]
