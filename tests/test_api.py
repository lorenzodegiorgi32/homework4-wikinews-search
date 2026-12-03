"""Functional tests for the FastAPI search backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

import api.main as api_main


class FakeCluster:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def health(self) -> dict[str, Any]:
        if self.should_fail:
            raise RuntimeError("ES down")
        return {"status": "green"}


class FakeES:
    def __init__(self, response: dict[str, Any] | None = None, fail_health: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.cluster = FakeCluster(should_fail=fail_health)
        self.response = response or {
            "took": 4,
            "hits": {
                "total": {"value": 1},
                "hits": [
                    {
                        "_id": "42",
                        "_score": 5.25,
                        "_source": {
                            "title": "Elezioni europee 2024",
                            "body": "Affluenza e risultati in Italia.",
                            "date": "2024-06-10",
                            "categories": ["Politica", "Europa"],
                            "url": "https://it.wikinews.org/wiki/Elezioni_europee_2024",
                        },
                        "highlight": {
                            "title": ["<mark>Elezioni</mark> <mark>europee</mark> 2024"],
                            "body": ["Affluenza e risultati in Italia."],
                        },
                    }
                ],
            },
            "aggregations": {
                "top_categories": {
                    "buckets": [
                        {"key": "Politica", "doc_count": 120},
                        {"key": "Cronaca", "doc_count": 95},
                    ]
                }
            },
        }

    def search(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.response


client = TestClient(api_main.app)


def test_root_serves_frontend() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Ricerca News" in res.text


def test_health_ok_and_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(api_main, "get_es_client", lambda: FakeES())
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    monkeypatch.setattr(api_main, "get_es_client", lambda: FakeES(fail_health=True))
    res_fail = client.get("/health")
    assert res_fail.status_code == 503


def test_categories_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(api_main, "get_es_client", lambda: FakeES())
    res = client.get("/categories?limit=10")
    assert res.status_code == 200
    data = res.json()
    assert data["categories"][0] == {"name": "Politica", "count": 120}


def test_search_empty_query_returns_empty(monkeypatch) -> None:
    fake = FakeES()
    monkeypatch.setattr(api_main, "get_es_client", lambda: fake)
    res = client.get("/search?q=")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 0
    assert body["results"] == []
    assert fake.calls == []


def test_search_query_phrase_filters_and_pagination(monkeypatch) -> None:
    fake = FakeES()
    monkeypatch.setattr(api_main, "get_es_client", lambda: fake)

    res = client.get(
        '/search?q="elezioni europee" italia!&page=2&page_size=5&category=Politica&from=2024-01-01&to=2024-12-31'
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 1
    assert data["page"] == 2
    assert data["page_size"] == 5
    assert data["results"][0]["title"] == "<mark>Elezioni</mark> <mark>europee</mark> 2024"

    sent = fake.calls[0]["body"]
    assert sent["from"] == 5
    assert sent["size"] == 5
    bool_q = sent["query"]["bool"]
    assert any(
        c.get("multi_match", {}).get("type") == "phrase" and c["multi_match"]["query"] == "elezioni europee"
        for c in bool_q["must"]
    )
    assert {"term": {"categories": "Politica"}} in bool_q["filter"]
    assert {"range": {"date": {"gte": "2024-01-01", "lte": "2024-12-31"}}} in bool_q["filter"]


def test_search_no_results_and_invalid_dates(monkeypatch) -> None:
    empty_es = FakeES(response={"took": 2, "hits": {"total": {"value": 0}, "hits": []}})
    monkeypatch.setattr(api_main, "get_es_client", lambda: empty_es)

    res = client.get("/search?q=parolainesistente")
    assert res.status_code == 200
    assert res.json()["total"] == 0
    assert res.json()["results"] == []

    bad_date = client.get("/search?q=roma&from=2024-99-99")
    assert bad_date.status_code == 422

    inverted = client.get("/search?q=roma&from=2025-01-01&to=2024-01-01")
    assert inverted.status_code == 422


def test_search_dense_and_hybrid_modes_with_mocks(monkeypatch) -> None:
    class FakeDenseRetriever:
        def __init__(self, available: bool = True) -> None:
            self._available = available
            self.calls: list[dict[str, Any]] = []

        def is_available(self) -> bool:
            return self._available

        def search(
            self,
            query: str,
            top_k: int = 50,
            allowed_ids: set[str] | None = None,
        ) -> list[tuple[str, float]]:
            self.calls.append({"query": query, "top_k": top_k, "allowed_ids": allowed_ids})
            return [("99", 0.91), ("42", 0.85)]

    class MultiHitES(FakeES):
        def __init__(self) -> None:
            super().__init__()
            self.docs = {
                "42": {
                    "_id": "42",
                    "_score": 5.25,
                    "_source": {
                        "title": "Elezioni europee 2024",
                        "body": "Affluenza e risultati in Italia.",
                        "date": "2024-06-10",
                        "categories": ["Politica"],
                        "url": "https://it.wikinews.org/wiki/42",
                    },
                    "highlight": {"body": ["Affluenza e risultati in Italia."]},
                },
                "99": {
                    "_id": "99",
                    "_score": 0.0,
                    "_source": {
                        "title": "Voto al Parlamento di Strasburgo",
                        "body": "Analisi del voto europeo nei paesi membri.",
                        "date": "2024-06-11",
                        "categories": ["Europa"],
                        "url": "https://it.wikinews.org/wiki/99",
                    },
                },
            }

        def search(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            q = kwargs["body"]["query"]
            if "ids" in q:
                vals = q["ids"]["values"]
                hits = [self.docs[v] for v in vals if v in self.docs]
                return {"took": 2, "hits": {"total": {"value": len(hits)}, "hits": hits}}
            return {
                "took": 3,
                "hits": {"total": {"value": 1}, "hits": [self.docs["42"]]},
            }

    # Missing embeddings -> 503
    monkeypatch.setattr(api_main, "get_es_client", lambda: MultiHitES())
    monkeypatch.setattr(api_main, "get_dense_retriever", lambda: FakeDenseRetriever(available=False))
    res_503 = client.get("/search?q=elezioni&mode=hybrid")
    assert res_503.status_code == 503

    # Dense mode
    fake_dense = FakeDenseRetriever(available=True)
    monkeypatch.setattr(api_main, "get_dense_retriever", lambda: fake_dense)
    res_dense = client.get("/search?q=elezioni+europee&mode=dense")
    assert res_dense.status_code == 200
    d_body = res_dense.json()
    assert d_body["mode"] == "dense"
    assert d_body["total"] == 2
    assert [r["id"] for r in d_body["results"]] == ["99", "42"]

    # Hybrid mode (RRF fuses BM25 [42] and Dense [99, 42] -> 42 ranks first: in both lists!)
    res_hybrid = client.get("/search?q=elezioni+europee&mode=hybrid")
    assert res_hybrid.status_code == 200
    h_body = res_hybrid.json()
    assert h_body["mode"] == "hybrid"
    assert h_body["total"] == 2
    assert [r["id"] for r in h_body["results"]] == ["42", "99"]
    assert h_body["results"][1]["snippet"].startswith("Analisi del voto europeo")
    assert isinstance(d_body["dense_ms"], float)
    assert isinstance(h_body["es_ms"], float)
    assert isinstance(h_body["dense_ms"], float)


def test_lifespan_warmup_respects_disable_env(monkeypatch) -> None:
    calls: list[str] = []

    class StubRetriever:
        def is_available(self) -> bool:
            return True

        def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
            calls.append(query)
            return []

    monkeypatch.setattr(api_main, "get_dense_retriever", lambda: StubRetriever())

    monkeypatch.setenv("DISABLE_WARMUP", "1")
    with TestClient(api_main.app):
        pass
    assert calls == []

    monkeypatch.delenv("DISABLE_WARMUP", raising=False)
    with TestClient(api_main.app):
        pass
    assert calls == ["test"]


def test_eval_admin_page_and_gold_crud(tmp_path: Path, monkeypatch) -> None:
    res_page = client.get("/admin/eval")
    assert res_page.status_code == 200
    assert "Validazione Gold Set" in res_page.text

    gold_file = tmp_path / "gold.jsonl"
    clean_file = tmp_path / "clean.jsonl"
    gold_rows = [
        {"query_id": "q01", "type": "evento", "query": "elezioni europee", "relevant": {"42": 2, "99": 1}}
    ]
    clean_rows = [
        {
            "id": "42",
            "title": "Elezioni europee 2024",
            "body": "Affluenza e risultati in Italia.",
            "date": "2024-06-10",
            "url": "https://it.wikinews.org/wiki/42",
        }
    ]
    gold_file.write_text("\n".join(json.dumps(r) for r in gold_rows) + "\n", encoding="utf-8")
    clean_file.write_text("\n".join(json.dumps(r) for r in clean_rows) + "\n", encoding="utf-8")

    monkeypatch.setattr(api_main, "GOLD_PATH", gold_file)
    monkeypatch.setattr(api_main, "CLEAN_PATH", clean_file)
    monkeypatch.setattr(api_main, "_GOLD_ARTICLES_CACHE", None)

    res_get = client.get("/api/eval/gold")
    assert res_get.status_code == 200
    payload = res_get.json()
    assert len(payload["queries"]) == 1
    docs = {d["doc_id"]: d for d in payload["queries"][0]["documents"]}
    assert docs["42"]["title"] == "Elezioni europee 2024"
    assert docs["42"]["relevance"] == 2
    assert docs["99"]["relevance"] == 1

    res_post = client.post(
        "/api/eval/gold",
        json={"query_index": 0, "doc_id": "99", "relevance": 0},
    )
    assert res_post.status_code == 200
    assert res_post.json() == {"status": "ok", "updated": True}

    saved = json.loads(gold_file.read_text(encoding="utf-8").strip())
    assert saved["relevant"] == {"42": 2, "99": 0}

    res_invalid = client.post(
        "/api/eval/gold",
        json={"query_index": 0, "doc_id": "42", "relevance": 5},
    )
    assert res_invalid.status_code == 422

