from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from app.ingest import Chunk, DEFAULT_CHUNKS_PATH, load_chunks

DEFAULT_VECTORS_PATH = Path("data/vectors.npy")
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Return a float32 copy with non-zero rows L2-normalized and zero rows kept at 0."""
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


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_embedding_dimension() or EMBEDDING_DIM
        self.encode(["warmup"])

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        return arr.reshape(1, -1) if arr.ndim == 1 else arr


class VectorStore:
    def __init__(
        self,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        vectors_path: Path = DEFAULT_VECTORS_PATH,
    ) -> None:
        self.chunks_path = chunks_path
        self.vectors_path = vectors_path
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray = np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    def _validate_alignment(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if vectors.ndim != 2:
            raise ValueError(f"Expected 2D vector matrix, got shape {vectors.shape}")
        if len(chunks) != vectors.shape[0]:
            raise ValueError(
                f"Alignment mismatch: {len(chunks)} chunks vs {vectors.shape[0]} vectors"
            )

    def load(self) -> None:
        chunks = load_chunks(self.chunks_path)
        if not chunks and not self.vectors_path.exists():
            self.chunks = []
            self.vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
            return

        if not self.vectors_path.exists():
            raise ValueError(
                f"{self.chunks_path} has {len(chunks)} chunks, but {self.vectors_path} is missing"
            )

        vectors = np.load(self.vectors_path).astype(np.float32, copy=False)
        self._validate_alignment(chunks, vectors)
        self.chunks = chunks
        self.vectors = normalize_rows(vectors)

    def save(self) -> None:
        self._validate_alignment(self.chunks, self.vectors)
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
        self.vectors_path.parent.mkdir(parents=True, exist_ok=True)

        with self.chunks_path.open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

        np.save(self.vectors_path, self.vectors.astype(np.float32, copy=False))

    def upsert_document(
        self,
        doc_name: str,
        new_chunks: list[Chunk],
        embedder: Embedder,
    ) -> int:
        keep_indices = [i for i, c in enumerate(self.chunks) if c.doc != doc_name]
        kept_chunks = [self.chunks[i] for i in keep_indices]
        kept_vectors = self.vectors[keep_indices] if keep_indices else None

        if new_chunks:
            new_vectors = np.asarray(
                embedder.encode([c.text for c in new_chunks]), dtype=np.float32
            )
            if new_vectors.ndim == 1:
                new_vectors = new_vectors.reshape(1, -1)
            if new_vectors.shape[0] != len(new_chunks):
                raise ValueError("Embedder returned a mismatched number of vectors")
        else:
            new_vectors = None

        self.chunks = kept_chunks + new_chunks
        if kept_vectors is not None and new_vectors is not None:
            combined = np.vstack([kept_vectors, new_vectors]).astype(np.float32)
        elif kept_vectors is not None:
            combined = kept_vectors.astype(np.float32)
        elif new_vectors is not None:
            combined = new_vectors.astype(np.float32)
        else:
            dim = self.vectors.shape[1] if self.vectors.ndim == 2 else EMBEDDING_DIM
            combined = np.empty((0, dim), dtype=np.float32)

        self.vectors = normalize_rows(combined)
        self.save()
        return len(new_chunks)

    def rebuild_from_chunks(self, embedder: Embedder) -> tuple[int, float]:
        chunks = load_chunks(self.chunks_path)
        start = time.perf_counter()
        if chunks:
            vectors = np.asarray(
                embedder.encode([c.text for c in chunks]), dtype=np.float32
            )
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            vectors = normalize_rows(vectors)
        else:
            vectors = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        elapsed = time.perf_counter() - start

        self.chunks = chunks
        self.vectors = vectors
        self.save()
        return len(chunks), elapsed

    def document_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for chunk in self.chunks:
            counts[chunk.doc] = counts.get(chunk.doc, 0) + 1
        return counts


if __name__ == "__main__":
    embedder = SentenceTransformerEmbedder()
    store = VectorStore()

    count, elapsed = store.rebuild_from_chunks(embedder)
    print(f"Model: {embedder.model_name}")
    print(f"Encoded {count} chunks in {elapsed:.3f}s")
    print(f"vectors.npy shape: {store.vectors.shape}, dtype: {store.vectors.dtype}")
    print(f"Documents indexed: {store.document_counts()}")
    print(f"Default model cache: {Path.home() / '.cache' / 'huggingface' / 'hub'}")

    # Sanity check: related pair vs unrelated pair
    related = [
        "FastAPI validates request payloads using Pydantic models.",
        "Pydantic schemas check incoming JSON types in a FastAPI endpoint.",
    ]
    unrelated = [
        "FastAPI validates request payloads using Pydantic models.",
        "Boil salted water in a pot before adding pasta.",
    ]

    rel_vecs = embedder.encode(related)
    unrel_vecs = embedder.encode(unrelated)

    print("\n--- Normalization & Similarity Sanity Check ---")
    print(f"Vector L2 norm:      {float(np.linalg.norm(rel_vecs[0])):.4f} (expected ~1.0000)")
    print(f"Related pair score:  {float(np.dot(rel_vecs[0], rel_vecs[1])):.4f}")
    print(f"Unrelated pair score:{float(np.dot(unrel_vecs[0], unrel_vecs[1])):.4f}")