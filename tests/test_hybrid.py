"""Unit tests for DenseRetriever and Reciprocal Rank Fusion (RRF) without model downloads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from search.hybrid import DenseRetriever, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_combines_and_orders_lists() -> None:
    bm25 = ["d1", "d2", "d3"]
    dense = ["d2", "d4", "d1"]
    fused = reciprocal_rank_fusion(bm25, dense, k=60)
    scores = dict(fused)

    # d2 appears at rank 2 in bm25 and rank 1 in dense -> highest score
    assert fused[0][0] == "d2"
    assert pytest.approx(scores["d2"]) == (1.0 / 62 + 1.0 / 61)
    assert pytest.approx(scores["d1"]) == (1.0 / 61 + 1.0 / 63)
    assert pytest.approx(scores["d4"]) == (1.0 / 62)
    assert pytest.approx(scores["d3"]) == (1.0 / 63)


def test_reciprocal_rank_fusion_weights() -> None:
    fused = reciprocal_rank_fusion(["a", "b"], ["b", "a"], k=60, w_bm25=2.0, w_dense=1.0)
    assert fused[0][0] == "a"


def test_reciprocal_rank_fusion_tie_breaks_in_favor_of_bm25() -> None:
    # "a_dense" is lexicographically before "z_bm25", yet BM25 rank 1 must win the tie
    fused = reciprocal_rank_fusion(["z_bm25"], ["a_dense"], k=60)
    assert [doc_id for doc_id, _ in fused] == ["z_bm25", "a_dense"]
    assert pytest.approx(fused[0][1]) == fused[1][1]


def test_dense_retriever_with_mocked_npy_and_encoder(tmp_path: Path) -> None:
    emb_path = tmp_path / "embeddings.npy"
    ids_path = tmp_path / "embedding_ids.json"

    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.6, 0.8, 0.0],
        ],
        dtype=np.float32,
    )
    np.save(emb_path, vecs)
    ids_path.write_text(json.dumps(["docA", "docB", "docC"]), encoding="utf-8")

    observed_prompts: list[str] = []

    def fake_encoder(prompt: str) -> np.ndarray:
        observed_prompts.append(prompt)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    retriever = DenseRetriever(
        embeddings_path=emb_path,
        ids_path=ids_path,
        encoder=fake_encoder,
    )
    assert retriever.is_available() is True

    results = retriever.search("elezioni europee", top_k=2)
    assert observed_prompts == ["query: elezioni europee"]
    assert [doc_id for doc_id, _ in results] == ["docA", "docC"]
    assert pytest.approx(results[0][1]) == 1.0
    assert pytest.approx(results[1][1]) == 0.6

    # Filter with allowed_ids
    filtered = retriever.search("elezioni europee", top_k=5, allowed_ids={"docB", "docC"})
    assert [doc_id for doc_id, _ in filtered] == ["docC", "docB"]
    assert observed_prompts == ["query: elezioni europee"]
    assert retriever.encode_query.cache_info().hits >= 1

    # Empty allowed_ids returns []
    assert retriever.search("elezioni", top_k=5, allowed_ids=set()) == []


def test_dense_retriever_argpartition_topk_and_cache(tmp_path: Path) -> None:
    emb_path = tmp_path / "embeddings.npy"
    ids_path = tmp_path / "embedding_ids.json"

    # 8 unit vectors along first axis with distinct cosines
    vecs = np.zeros((8, 2), dtype=np.float32)
    angles = [0.1, 0.9, 0.3, 0.95, 0.5, 0.2, 0.85, 0.4]
    for i, a in enumerate(angles):
        vecs[i, 0] = a
        vecs[i, 1] = float(np.sqrt(max(0.0, 1.0 - a * a)))
    np.save(emb_path, vecs)
    ids = [f"d{i}" for i in range(8)]
    ids_path.write_text(json.dumps(ids), encoding="utf-8")

    encode_calls = 0

    def counting_encoder(_prompt: str) -> np.ndarray:
        nonlocal encode_calls
        encode_calls += 1
        return np.array([1.0, 0.0], dtype=np.float32)

    retriever = DenseRetriever(
        embeddings_path=emb_path,
        ids_path=ids_path,
        encoder=counting_encoder,
    )

    top3 = retriever.search("  economia italia  ", top_k=3)
    assert [doc_id for doc_id, _ in top3] == ["d3", "d1", "d6"]
    assert encode_calls == 1

    # Same query with different whitespace or filter hits the LRU cache
    top2_filtered = retriever.search("economia italia", top_k=2, allowed_ids={"d0", "d1", "d4", "d6"})
    assert [doc_id for doc_id, _ in top2_filtered] == ["d1", "d6"]
    assert encode_calls == 1

    # Quoted phrase syntax is stripped before encoding and hits the same cache entry
    top2_quoted = retriever.search('"economia italia"', top_k=2)
    assert [doc_id for doc_id, _ in top2_quoted] == ["d3", "d1"]
    assert encode_calls == 1


def test_dense_retriever_missing_files_raises(tmp_path: Path) -> None:
    retriever = DenseRetriever(
        embeddings_path=tmp_path / "missing.npy",
        ids_path=tmp_path / "missing.json",
        encoder=lambda q: np.ones(3, dtype=np.float32),
    )
    assert retriever.is_available() is False
    with pytest.raises(FileNotFoundError):
        retriever.search("test")
