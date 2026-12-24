from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

from app.embed import Embedder, SentenceTransformerEmbedder, VectorStore


@dataclass(frozen=True)
class SearchResult:
    n: int  # 1-based citation index
    doc: str
    locator: str
    score: float
    text: str


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D matrix without mutating input or creating NaNs."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D vector matrix, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(
        arr,
        norms,
        out=np.zeros_like(arr, dtype=np.float32),
        where=norms > 0.0,
    )


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector without mutating input or creating NaNs."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {arr.shape}")
    norm = np.linalg.norm(arr)
    if norm == 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    return np.divide(arr, norm, dtype=np.float32)


def retrieve(
    query: str,
    store: VectorStore,
    embedder: Embedder,
    k: int = 5,
    min_score: float = 0.30,
) -> list[SearchResult]:
    """Retrieve the top-k chunks most similar to query using cosine similarity."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not query.strip() or len(store.chunks) == 0:
        return []

    raw_query = np.asarray(embedder.encode([query]), dtype=np.float32)
    if raw_query.ndim == 2 and raw_query.shape[0] == 1:
        query_vec = np.squeeze(raw_query, axis=0)
    else:
        query_vec = raw_query

    norm_query = _normalize_vector(query_vec)
    norm_vectors = _normalize_rows(store.vectors)

    scores = np.clip(norm_vectors @ norm_query, -1.0, 1.0)
    ranked_indices = np.argsort(-scores, kind="stable")

    results: list[SearchResult] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score < min_score:
            break
        chunk = store.chunks[int(idx)]
        results.append(
            SearchResult(
                n=len(results) + 1,
                doc=chunk.doc,
                locator=chunk.locator,
                score=score,
                text=chunk.text,
            )
        )
        if len(results) >= k:
            break

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search indexed document chunks.")
    parser.add_argument("query", help="Search query string")
    parser.add_argument("--k", type=int, default=5, help="Maximum results to return")
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.30,
        help="Minimum cosine similarity threshold",
    )
    args = parser.parse_args()

    store = VectorStore()
    store.load()
    embedder = SentenceTransformerEmbedder()

    start = time.perf_counter()
    results = retrieve(
        args.query,
        store,
        embedder,
        k=args.k,
        min_score=args.min_score,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(f"Retrieved {len(results)} result(s) in {elapsed_ms:.2f} ms")
    if not results:
        print(f"No chunks met min_score={args.min_score:.2f}.")
    else:
        for r in results:
            print(f"\n[{r.n}] score={r.score:.4f} | {r.doc} | {r.locator}")
            print(r.text[:200])
