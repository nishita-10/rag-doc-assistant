from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from app.embed import VectorStore
from app.ingest import Chunk
from app.search import SearchResult, retrieve


class FakeEmbedder:
    """Deterministic offline embedder backed by a fixed text-to-vector map."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = {
            key: np.asarray(val, dtype=np.float32) for key, val in vectors.items()
        }

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([self._vectors[text] for text in texts]).astype(np.float32)


def _make_store(chunks: list[Chunk], vectors: list[list[float]]) -> VectorStore:
    store = VectorStore()
    store.chunks = chunks
    store.vectors = np.asarray(vectors, dtype=np.float32)
    return store


def test_top_k_ranking_and_one_based_numbering() -> None:
    chunks = [
        Chunk(doc="low.md", locator="lines 1-2", index=0, text="low"),
        Chunk(doc="best.pdf", locator="page 2", index=0, text="best"),
        Chunk(doc="mid_first.py", locator="lines 1-5", index=0, text="mid1"),
        Chunk(doc="mid_second.py", locator="lines 6-10", index=1, text="mid2"),
    ]
    vectors = [
        [0.2, 0.9798, 0.0],
        [1.0, 0.0, 0.0],
        [0.6, 0.8, 0.0],
        [0.6, 0.8, 0.0],  # tie with mid_first.py; lower index must win
    ]
    store = _make_store(chunks, vectors)
    embedder = FakeEmbedder({"query": [1.0, 0.0, 0.0]})

    results = retrieve("query", store, embedder, k=3, min_score=0.0)

    assert len(results) == 3
    assert all(isinstance(r, SearchResult) for r in results)
    assert [r.n for r in results] == [1, 2, 3]
    assert [r.doc for r in results] == ["best.pdf", "mid_first.py", "mid_second.py"]
    assert [r.locator for r in results] == ["page 2", "lines 1-5", "lines 6-10"]
    assert [r.text for r in results] == ["best", "mid1", "mid2"]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.6)
    assert results[2].score == pytest.approx(0.6)


def test_empty_store_and_whitespace_query_return_empty() -> None:
    empty_store = VectorStore()
    embedder = FakeEmbedder({"query": [1.0, 0.0]})

    assert retrieve("query", empty_store, embedder) == []

    populated_store = _make_store(
        [Chunk(doc="a.md", locator="lines 1-1", index=0, text="hello")],
        [[1.0, 0.0]],
    )
    assert retrieve("", populated_store, embedder) == []
    assert retrieve("   \n\t  ", populated_store, embedder) == []


def test_k_larger_than_store_returns_all_matching_chunks() -> None:
    chunks = [
        Chunk(doc="a.txt", locator="lines 1-1", index=0, text="alpha"),
        Chunk(doc="b.txt", locator="lines 1-1", index=0, text="beta"),
    ]
    store = _make_store(chunks, [[1.0, 0.0], [0.8, 0.6]])
    embedder = FakeEmbedder({"query": [1.0, 0.0]})

    results = retrieve("query", store, embedder, k=10, min_score=0.30)

    assert [r.n for r in results] == [1, 2]
    assert [r.doc for r in results] == ["a.txt", "b.txt"]


def test_min_score_filters_low_similarity_chunks() -> None:
    chunks = [
        Chunk(doc="strong.md", locator="lines 1-1", index=0, text="strong"),
        Chunk(doc="weak.md", locator="lines 1-1", index=0, text="weak"),
        Chunk(doc="orthogonal.md", locator="lines 1-1", index=0, text="orth"),
    ]
    store = _make_store(chunks, [[1.0, 0.0], [0.25, 0.9682], [0.0, 1.0]])
    embedder = FakeEmbedder({"query": [1.0, 0.0]})

    filtered = retrieve("query", store, embedder, k=5, min_score=0.50)
    assert [r.doc for r in filtered] == ["strong.md"]
    assert [r.n for r in filtered] == [1]

    none_qualify = retrieve("query", store, embedder, k=5, min_score=1.01)
    assert none_qualify == []


def test_unnormalized_vectors_and_zero_vectors_handled_safely(tmp_path: Path) -> None:
    chunks = [
        Chunk(doc="scaled.md", locator="lines 1-1", index=0, text="scaled"),
        Chunk(doc="zero_doc.md", locator="lines 1-1", index=0, text="zero"),
    ]
    embedder = FakeEmbedder(
        {
            "scaled": [10.0, 20.0, 30.0],
            "zero": [0.0, 0.0, 0.0],
            "scaled_query": [10.0, 20.0, 30.0],
            "zero_query": [0.0, 0.0, 0.0],
        }
    )
    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    store.upsert_document("scaled.md", [chunks[0]], embedder)
    store.upsert_document("zero_doc.md", [chunks[1]], embedder)
    normalized_snapshot = store.vectors.copy()

    assert np.isclose(np.linalg.norm(store.vectors[0]), 1.0, atol=1e-5)
    assert np.all(store.vectors[1] == 0.0)

    results = retrieve("scaled_query", store, embedder, k=5, min_score=0.0)

    assert [r.doc for r in results] == ["scaled.md", "zero_doc.md"]
    assert results[0].score <= 1.0
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == 0.0
    assert not math.isnan(results[1].score)
    assert np.array_equal(store.vectors, normalized_snapshot)

    zero_query_results = retrieve("zero_query", store, embedder, k=5, min_score=0.0)
    assert [r.doc for r in zero_query_results] == ["scaled.md", "zero_doc.md"]
    assert all(r.score == 0.0 and not math.isnan(r.score) for r in zero_query_results)

    assert retrieve("zero_query", store, embedder, k=5, min_score=0.30) == []


@pytest.mark.parametrize("bad_k", [0, -1, -5])
def test_non_positive_k_raises_value_error(bad_k: int) -> None:
    store = _make_store(
        [Chunk(doc="a.md", locator="lines 1-1", index=0, text="alpha")],
        [[1.0, 0.0]],
    )
    embedder = FakeEmbedder({"query": [1.0, 0.0]})

    with pytest.raises(ValueError, match="k must be positive"):
        retrieve("query", store, embedder, k=bad_k)
