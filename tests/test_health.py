from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.answerer import StubAnswerer
from app.embed import VectorStore
from app.main import create_app


class FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 2), dtype=np.float32)
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


def test_health_reports_live_counts(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    test_app = create_app(
        store=store,
        embedder=FakeEmbedder(),
        answerer=StubAnswerer(),
    )

    with TestClient(test_app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "indexed_chunks": 0,
            "indexed_docs": 0,
        }

        upload = client.post(
            "/ingest",
            files={"file": ("notes.txt", b"Hello RAG service", "text/plain")},
        )
        assert upload.status_code == 200

        updated = client.get("/health")
        assert updated.status_code == 200
        assert updated.json() == {
            "status": "ok",
            "indexed_chunks": 1,
            "indexed_docs": 1,
        }
