"""Pre-compute L2-normalized multilingual-e5-small embeddings for data/clean.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from tqdm import tqdm

DEFAULT_CLEAN_PATH = Path("data/clean.jsonl")
DEFAULT_EMBEDDINGS_PATH = Path("data/embeddings.npy")
DEFAULT_IDS_PATH = Path("data/embedding_ids.json")
DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"


def detect_device() -> str:
    """Select MPS on Apple Silicon when available, CUDA on GPU, or CPU fallback."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def format_passage(title: str, body: str, max_body_chars: int = 1500) -> str:
    """Format an article with the mandatory E5 'passage: ' prefix."""
    return f"passage: {title.strip()}. {body[:max_body_chars].strip()}"


def load_passages(clean_path: Path = DEFAULT_CLEAN_PATH) -> tuple[list[str], list[str]]:
    """Read document IDs and formatted passages from clean.jsonl."""
    ids: list[str] = []
    passages: list[str] = []
    with clean_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            ids.append(str(doc["id"]))
            passages.append(format_passage(doc.get("title", ""), doc.get("body", "")))
    return ids, passages


def build_embeddings(
    clean_path: Path = DEFAULT_CLEAN_PATH,
    embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    ids_path: Path = DEFAULT_IDS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    device: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Encode all passages with multilingual-e5-small and persist .npy + IDs JSON."""
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    ids, passages = load_passages(clean_path)
    chosen_device = device or detect_device()
    print(f"Loaded {len(passages)} passages. Loading {model_name} on device={chosen_device}...")

    model = SentenceTransformer(model_name, device=chosen_device)

    all_vecs: list[np.ndarray] = []
    for start in tqdm(range(0, len(passages), batch_size), desc="Encoding passages", unit="batch"):
        batch = passages[start : start + batch_size]
        vecs = model.encode(
            batch,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        all_vecs.append(np.asarray(vecs, dtype=np.float32))

    matrix = np.vstack(all_vecs).astype(np.float32)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, matrix)
    ids_path.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    norms = np.linalg.norm(matrix, axis=1)
    print(
        f"Saved embeddings shape={matrix.shape} dtype={matrix.dtype} "
        f"(norm min={norms.min():.4f}, max={norms.max():.4f}) "
        f"to {embeddings_path} in {elapsed:.1f}s"
    )
    return matrix, ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build pre-computed E5 embeddings for Wikinews.")
    parser.add_argument("--input", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--output-npy", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument("--output-ids", type=Path, default=DEFAULT_IDS_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    build_embeddings(
        clean_path=args.input,
        embeddings_path=args.output_npy,
        ids_path=args.output_ids,
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
