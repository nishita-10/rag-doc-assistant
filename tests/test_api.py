from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.answerer import StubAnswerer
from app.embed import VectorStore
from app.main import create_app


class FakeEmbedder:
    """Deterministic keyword-bucket embedder for offline API tests."""

    _TOPICS = (
        ("fastapi", "pydantic", "schema", "endpoint", "api"),
        ("vector", "cosine", "matrix", "algebra", "embedding"),
        ("pasta", "boil", "water", "salted", "recipe"),
    )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 4), dtype=np.float32)
        rows = []
        for text in texts:
            lowered = text.lower()
            counts = [
                float(sum(lowered.count(word) for word in keywords))
                for keywords in self._TOPICS
            ]
            fallback = 1.0 if sum(counts) == 0.0 else 0.0
            vec = np.array([*counts, fallback], dtype=np.float32)
            vec /= np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


def _make_app(tmp_path: Path):
    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    return create_app(
        store=store,
        embedder=FakeEmbedder(),
        answerer=StubAnswerer(),
    )


def test_ingest_persists_and_upserts_without_duplicating(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    vectors_path = tmp_path / "vectors.npy"
    test_app = create_app(
        store=VectorStore(chunks_path, vectors_path),
        embedder=FakeEmbedder(),
        answerer=StubAnswerer(),
    )

    with TestClient(test_app) as client:
        first = client.post(
            "/ingest",
            files={
                "file": (
                    "service.py",
                    b"def endpoint():\n    return 'FastAPI Pydantic schema'\n",
                    "text/x-python",
                )
            },
        )
        assert first.status_code == 200
        assert first.json() == {
            "doc": "service.py",
            "chunks_added": 1,
            "total_chunks": 1,
        }
        assert chunks_path.exists()
        assert vectors_path.exists()

        # Re-uploading the same filename must replace its chunks instead of duplicating
        large_updated_source = ("\n".join(
            f"# FastAPI endpoint line {i} " + ("x" * 60) for i in range(20)
        )).encode("utf-8")
        second = client.post(
            "/ingest",
            files={"file": ("service.py", large_updated_source, "text/x-python")},
        )
        assert second.status_code == 200
        data = second.json()
        assert data["doc"] == "service.py"
        assert data["chunks_added"] > 1
        assert data["total_chunks"] == data["chunks_added"]

        reloaded = VectorStore(chunks_path, vectors_path)
        reloaded.load()
        assert reloaded.document_counts() == {"service.py": data["chunks_added"]}


def test_ingest_rejects_unsupported_extension_and_empty_file(tmp_path: Path) -> None:
    test_app = _make_app(tmp_path)

    with TestClient(test_app) as client:
        bad_ext = client.post(
            "/ingest",
            files={"file": ("diagram.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        )
        assert bad_ext.status_code == 400
        assert ".png" in bad_ext.json()["detail"]

        empty = client.post(
            "/ingest",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert empty.status_code == 400
        assert "empty" in empty.json()["detail"].lower()


def test_documents_returns_sorted_counts(tmp_path: Path) -> None:
    test_app = _make_app(tmp_path)

    with TestClient(test_app) as client:
        client.post(
            "/ingest",
            files={"file": ("zebra.txt", b"Vector cosine matrix notes", "text/plain")},
        )
        client.post(
            "/ingest",
            files={"file": ("alpha.py", b"def api(): pass\n", "text/x-python")},
        )

        resp = client.get("/documents")
        assert resp.status_code == 200
        assert resp.json() == {
            "documents": [
                {"doc": "alpha.py", "chunks": 1},
                {"doc": "zebra.txt", "chunks": 1},
            ],
            "total_chunks": 2,
        }


def test_ask_returns_numbered_sources_and_refuses_when_no_match(tmp_path: Path) -> None:
    test_app = _make_app(tmp_path)

    with TestClient(test_app) as client:
        client.post(
            "/ingest",
            files={
                "file": (
                    "api.py",
                    b"FastAPI validates requests using Pydantic schemas.",
                    "text/x-python",
                )
            },
        )
        client.post(
            "/ingest",
            files={
                "file": (
                    "api_notes.txt",
                    b"Every FastAPI endpoint checks its schema via Pydantic.",
                    "text/plain",
                )
            },
        )
        client.post(
            "/ingest",
            files={
                "file": (
                    "math.txt",
                    b"Cosine similarity compares vector embeddings in a matrix.",
                    "text/plain",
                )
            },
        )

        hit = client.post(
            "/ask",
            json={"question": "How does FastAPI use Pydantic schema?", "k": 2},
        )
        assert hit.status_code == 200
        body = hit.json()
        assert body["grounded"] is True
        assert len(body["sources"]) == 2
        assert [s["n"] for s in body["sources"]] == [1, 2]
        assert {s["doc"] for s in body["sources"]} == {"api.py", "api_notes.txt"}
        assert body["citations"] == [1, 2]
        assert body["invalid_citations"] == []
        assert "[1]" in body["answer"]
        assert "[2]" in body["answer"]

        miss = client.post(
            "/ask",
            json={
                "question": "How do I boil salted water for pasta?",
                "k": 3,
                "min_score": 0.30,
            },
        )
        assert miss.status_code == 200
        assert miss.json() == {
            "answer": "I could not find this in the indexed documents.",
            "sources": [],
            "grounded": True,
            "citations": [],
            "invalid_citations": [],
        }


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   \t\n  "},
        {"question": "Valid question", "k": 0},
        {"question": "Valid question", "k": 11},
    ],
)
def test_ask_rejects_invalid_requests_with_422(tmp_path: Path, payload: dict) -> None:
    test_app = _make_app(tmp_path)

    with TestClient(test_app) as client:
        resp = client.post("/ask", json=payload)
        assert resp.status_code == 422


def test_ask_returns_503_when_answerer_raises_runtime_error(tmp_path: Path) -> None:
    class FailingAnswerer:
        def answer(self, question: str, results: list):
            raise RuntimeError("Ollama server is unreachable")

    store = VectorStore(tmp_path / "chunks.jsonl", tmp_path / "vectors.npy")
    test_app = create_app(
        store=store,
        embedder=FakeEmbedder(),
        answerer=FailingAnswerer(),
    )

    with TestClient(test_app) as client:
        resp = client.post("/ask", json={"question": "How does FastAPI work?"})
        assert resp.status_code == 503
        assert "Ollama server is unreachable" in resp.json()["detail"]
