from pathlib import Path

import numpy as np
import pytest

from app.embed import VectorStore
from app.ingest import Chunk


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            vec = np.array(
                [
                    float(len(text)),
                    float(sum(ord(ch) for ch in text) % 97 + 1),
                    float(text.count(" ") + 1),
                    1.0,
                ],
                dtype=np.float32,
            )
            vec /= np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows) if rows else np.empty((0, 4), dtype=np.float32)


def test_upsert_and_reload_preserves_alignment(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    embedder = FakeEmbedder()

    c1 = [Chunk(doc="a.py", locator="lines 1-5", index=0, text="def alpha(): pass")]
    c2 = [Chunk(doc="b.pdf", locator="page 1", index=0, text="Linear algebra notes")]

    store.upsert_document("a.py", c1, embedder)
    store.upsert_document("b.pdf", c2, embedder)

    reloaded = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    reloaded.load()

    assert len(reloaded.chunks) == 2
    assert reloaded.vectors.shape == (2, 4)
    assert reloaded.vectors.dtype == np.float32
    assert [c.doc for c in reloaded.chunks] == ["a.py", "b.pdf"]
    assert np.allclose(np.linalg.norm(reloaded.vectors, axis=1), 1.0, atol=1e-5)


def test_upsert_replaces_only_target_doc(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    embedder = FakeEmbedder()

    store.upsert_document(
        "a.py", [Chunk(doc="a.py", locator="lines 1-2", index=0, text="old version")], embedder
    )
    store.upsert_document(
        "b.py", [Chunk(doc="b.py", locator="lines 1-2", index=0, text="keep me")], embedder
    )
    b_vector_before = store.vectors[1].copy()

    store.upsert_document(
        "a.py",
        [
            Chunk(doc="a.py", locator="lines 1-3", index=0, text="new version 1"),
            Chunk(doc="a.py", locator="lines 4-6", index=1, text="new version 2"),
        ],
        embedder,
    )

    assert store.document_counts() == {"b.py": 1, "a.py": 2}
    assert np.allclose(store.vectors[0], b_vector_before)
    assert embedder.calls[-1] == ["new version 1", "new version 2"]


def test_load_raises_on_alignment_mismatch(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    embedder = FakeEmbedder()

    store.upsert_document(
        "a.py",
        [
            Chunk(doc="a.py", locator="lines 1-2", index=0, text="chunk one"),
            Chunk(doc="a.py", locator="lines 3-4", index=1, text="chunk two"),
        ],
        embedder,
    )

    # Corrupt vectors.npy so it only has 1 row instead of 2
    np.save(tmp_path / "vectors.npy", store.vectors[:1])

    broken = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    with pytest.raises(ValueError, match="Alignment mismatch"):
        broken.load()


def test_upsert_and_load_normalize_vectors_once(tmp_path: Path) -> None:
    raw = np.array([[10.0, 20.0, 30.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    raw_snapshot = raw.copy()

    class UnnormalizedEmbedder:
        def encode(self, texts: list[str]) -> np.ndarray:
            return raw

    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    chunks = [
        Chunk(doc="doc.md", locator="lines 1-1", index=0, text="scaled"),
        Chunk(doc="doc.md", locator="lines 2-2", index=1, text="zero"),
    ]
    store.upsert_document("doc.md", chunks, UnnormalizedEmbedder())

    assert np.array_equal(raw, raw_snapshot)
    assert np.isclose(np.linalg.norm(store.vectors[0]), 1.0, atol=1e-5)
    assert np.all(store.vectors[1] == 0.0)
    assert not np.isnan(store.vectors).any()

    # Even if an unnormalized file exists on disk, load() must normalize it
    np.save(tmp_path / "vectors.npy", raw)
    reloaded = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    reloaded.load()

    assert np.isclose(np.linalg.norm(reloaded.vectors[0]), 1.0, atol=1e-5)
    assert np.all(reloaded.vectors[1] == 0.0)
    assert not np.isnan(reloaded.vectors).any()