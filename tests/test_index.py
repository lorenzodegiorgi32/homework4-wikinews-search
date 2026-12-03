"""Unit tests for Elasticsearch mapping and bulk indexing helpers."""

from __future__ import annotations

import json
from pathlib import Path

from index.build_index import build_index_body, create_and_index, iter_clean_docs


def test_build_index_body_mappings_and_bm25() -> None:
    body = build_index_body(analyzer="italian", bm25_k1=1.5, bm25_b=0.6)
    sim = body["settings"]["similarity"]["custom_bm25"]
    assert sim == {"type": "BM25", "k1": 1.5, "b": 0.6}
    props = body["mappings"]["properties"]
    assert props["title"]["analyzer"] == "italian"
    assert props["body"]["analyzer"] == "italian"
    assert props["categories"]["type"] == "keyword"
    assert props["date"]["type"] == "date"
    assert props["url"]["type"] == "keyword"


def test_iter_clean_docs_yields_bulk_actions(tmp_path: Path) -> None:
    clean_file = tmp_path / "clean.jsonl"
    docs = [
        {"id": "10", "title": "T1", "body": "B1", "date": "2024-01-01", "categories": ["Italia"], "url": "u1"},
        {"id": "20", "title": "T2", "body": "B2", "date": "2024-01-02", "categories": [], "url": "u2"},
    ]
    clean_file.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    actions = list(iter_clean_docs(clean_file, index_name="news"))
    assert len(actions) == 2
    assert actions[0]["_id"] == "10"
    assert actions[0]["_index"] == "news"
    assert "id" not in actions[0]["_source"]
    assert actions[1]["_source"]["title"] == "T2"


def test_create_and_index_with_fake_es(tmp_path: Path, monkeypatch) -> None:
    clean_file = tmp_path / "clean.jsonl"
    docs = [
        {"id": "1", "title": "A", "body": "Body A", "date": "2024-05-01", "categories": [], "url": "u"},
        {"id": "2", "title": "B", "body": "Body B", "date": "2024-05-02", "categories": [], "url": "u"},
    ]
    clean_file.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    class FakeIndices:
        def __init__(self) -> None:
            self.existing: set[str] = {"news"}
            self.created: list[str] = []
            self.deleted: list[str] = []
            self.refreshed: list[str] = []

        def exists(self, index: str) -> bool:
            return index in self.existing

        def delete(self, index: str) -> None:
            self.deleted.append(index)
            self.existing.discard(index)

        def create(self, index: str, body: dict) -> None:
            self.created.append(index)
            self.existing.add(index)

        def refresh(self, index: str) -> None:
            self.refreshed.append(index)

    class FakeES:
        def __init__(self) -> None:
            self.indices = FakeIndices()

        def count(self, index: str) -> dict[str, int]:
            return {"count": 2}

    fake_es = FakeES()

    def fake_bulk(es, actions, chunk_size=500, raise_on_error=False):
        items = list(actions)
        return len(items), []

    monkeypatch.setattr("index.build_index.bulk", fake_bulk)

    res = create_and_index(fake_es, clean_file, index_name="news", recreate=True)
    assert res == {"expected": 2, "indexed": 2, "errors": 0, "actual_count": 2}
    assert fake_es.indices.deleted == ["news"]
    assert fake_es.indices.created == ["news"]
    assert fake_es.indices.refreshed == ["news"]
