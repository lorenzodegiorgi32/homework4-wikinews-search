"""Dense E5-small retriever (NumPy) and Reciprocal Rank Fusion (RRF) for hybrid search."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

DEFAULT_EMBEDDINGS_PATH = Path("data/embeddings.npy")
DEFAULT_IDS_PATH = Path("data/embedding_ids.json")
DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"


def _detect_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def reciprocal_rank_fusion(
    bm25_ids: list[str],
    dense_ids: list[str],
    k: int = 60,
    w_bm25: float = 1.0,
    w_dense: float = 1.0,
) -> list[tuple[str, float]]:
    """Fuse two ranked document ID lists using weighted Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    bm25_rank: dict[str, int] = {}
    for rank, doc_id in enumerate(bm25_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (w_bm25 / (k + rank))
        if doc_id not in bm25_rank:
            bm25_rank[doc_id] = rank
    for rank, doc_id in enumerate(dense_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + (w_dense / (k + rank))
    return sorted(
        scores.items(),
        key=lambda item: (-item[1], bm25_rank.get(item[0], float("inf")), item[0]),
    )


class DenseRetriever:
    """Exact in-memory cosine similarity retriever over L2-normalized E5 embeddings."""

    def __init__(
        self,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        ids_path: Path = DEFAULT_IDS_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        encoder: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.embeddings_path = Path(embeddings_path)
        self.ids_path = Path(ids_path)
        self.model_name = model_name
        self.device = device
        self._encoder = encoder
        self._model: Any = None
        self._embeddings: np.ndarray | None = None
        self._ids: list[str] | None = None
        self._id_to_idx: dict[str, int] | None = None

    def is_available(self) -> bool:
        """Return True if pre-computed embeddings and ID mapping exist on disk."""
        return self.embeddings_path.exists() and self.ids_path.exists()

    def load_index(self) -> None:
        """Lazy-load embeddings matrix and document ID mapping into memory."""
        if self._embeddings is not None and self._ids is not None:
            return
        if not self.is_available():
            raise FileNotFoundError(
                f"Pre-computed embeddings not found at {self.embeddings_path} / {self.ids_path}. "
                "Run `python -m index.build_embeddings` first."
            )
        matrix = np.load(self.embeddings_path)
        self._embeddings = np.asarray(matrix, dtype=np.float32)
        self._ids = [str(x) for x in json.loads(self.ids_path.read_text(encoding="utf-8"))]
        if len(self._ids) != self._embeddings.shape[0]:
            raise ValueError(
                f"Embedding row count ({self._embeddings.shape[0]}) != IDs count ({len(self._ids)})"
            )
        self._id_to_idx = {doc_id: idx for idx, doc_id in enumerate(self._ids)}

    @lru_cache(maxsize=512)
    def encode_query(self, query: str) -> tuple[float, ...]:
        """Encode a query with the mandatory E5 'query: ' prefix (LRU-cached)."""
        cleaned = query.replace('"', "").strip()
        prefixed = f"query: {cleaned}"
        if self._encoder is not None:
            vec = np.asarray(self._encoder(prefixed), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            normalized = vec / norm if norm > 0 else vec
            return tuple(float(x) for x in normalized)

        if self._model is None:
            from sentence_transformers import SentenceTransformer

            chosen_device = self.device or _detect_device()
            self._model = SentenceTransformer(self.model_name, device=chosen_device)

        vec = self._model.encode(
            prefixed,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        return tuple(float(x) for x in arr)

    def _encode_query(self, query: str) -> np.ndarray:
        """Return the cached L2-normalized query embedding as a float32 NumPy array."""
        return np.asarray(self.encode_query((query or "").replace('"', "").strip()), dtype=np.float32)

    def search(
        self,
        query: str,
        top_k: int = 50,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return top_k (doc_id, cosine_score) pairs sorted by descending similarity."""
        cleaned = (query or "").replace('"', "").strip()
        if not cleaned or top_k <= 0:
            return []

        self.load_index()
        assert self._embeddings is not None
        assert self._ids is not None
        assert self._id_to_idx is not None

        if allowed_ids is not None and len(allowed_ids) == 0:
            return []

        q_vec = self._encode_query(cleaned)

        if allowed_ids is not None:
            valid_indices = [self._id_to_idx[d] for d in allowed_ids if d in self._id_to_idx]
            if not valid_indices:
                return []
            sub_scores = self._embeddings[valid_indices] @ q_vec
            effective_k = min(top_k, len(valid_indices))
            if effective_k <= 0:
                return []
            if effective_k < len(valid_indices):
                part_idx = np.argpartition(sub_scores, -effective_k)[-effective_k:]
                part_idx = part_idx[np.argsort(-sub_scores[part_idx])]
            else:
                part_idx = np.argsort(-sub_scores)
            return [
                (self._ids[valid_indices[int(i)]], float(sub_scores[int(i)]))
                for i in part_idx
                if np.isfinite(sub_scores[int(i)])
            ]

        scores = self._embeddings @ q_vec
        effective_k = min(top_k, scores.shape[0])
        if effective_k <= 0:
            return []

        if effective_k < scores.shape[0]:
            top_idx = np.argpartition(scores, -effective_k)[-effective_k:]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
        else:
            top_idx = np.argsort(-scores)

        return [(self._ids[int(i)], float(scores[int(i)])) for i in top_idx if np.isfinite(scores[int(i)])]
