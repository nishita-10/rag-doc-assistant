from __future__ import annotations

import httpx
import pytest

from app.answerer import (
    OllamaAnswerer,
    REFUSAL_TEXT,
    StubAnswerer,
    build_prompt,
    create_answerer_from_env,
    verify_citations,
)
from app.search import SearchResult


def _sample_results() -> list[SearchResult]:
    return [
        SearchResult(
            n=1,
            doc="api.py",
            locator="lines 1-5",
            score=0.92,
            text="FastAPI validates incoming JSON payloads with Pydantic.",
        ),
        SearchResult(
            n=2,
            doc="notes.pdf",
            locator="page 3",
            score=0.81,
            text="Cosine similarity measures the angle between two vectors.",
        ),
    ]


def test_verify_citations_valid_duplicates_invalid_and_uncited() -> None:
    assert verify_citations("See [1] and [2].", max_source_n=2) == ([1, 2], [])
    assert verify_citations("[2] confirms [1][1] and [2].", max_source_n=2) == (
        [2, 1],
        [],
    )
    assert verify_citations("Claims [0], [1], and [99] disagree [0].", max_source_n=2) == (
        [1],
        [0, 99],
    )
    assert verify_citations("No citations here.", max_source_n=2) == ([], [])


def test_build_prompt_contains_passages_metadata_question_and_refusal() -> None:
    results = _sample_results()
    prompt = build_prompt("How does FastAPI validate JSON?", results)

    assert "[1] (api.py | lines 1-5):\nFastAPI validates incoming JSON payloads with Pydantic." in prompt
    assert "[2] (notes.pdf | page 3):\nCosine similarity measures the angle between two vectors." in prompt
    assert "How does FastAPI validate JSON?" in prompt
    assert "1..2" in prompt
    assert REFUSAL_TEXT in prompt


def test_stub_answerer_matching_and_empty_results() -> None:
    stub = StubAnswerer()

    empty_res = stub.answer("Anything?", [])
    assert empty_res.answer == REFUSAL_TEXT
    assert empty_res.grounded is True
    assert empty_res.valid_citations == []
    assert empty_res.invalid_citations == []

    match_res = stub.answer("How does FastAPI validate JSON?", _sample_results())
    assert match_res.grounded is True
    assert match_res.valid_citations == [1, 2]
    assert match_res.invalid_citations == []
    assert "[1]" in match_res.answer
    assert "[2]" in match_res.answer


def test_ollama_answerer_grounded_hallucinated_refusal_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = _sample_results()
    captured: dict[str, object] = {}

    def _make_response(text: str) -> httpx.Response:
        req = httpx.Request("POST", "http://localhost:11434/api/generate")
        return httpx.Response(200, json={"response": text}, request=req)

    # 1. Valid grounded reply with [1]
    def post_grounded(url: str, json: dict, timeout: float) -> httpx.Response:
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _make_response("FastAPI uses Pydantic for validation [1].")

    monkeypatch.setattr(httpx, "post", post_grounded)
    answerer = OllamaAnswerer(model="llama3.2:3b", base_url="http://localhost:11434/")
    res = answerer.answer("How does FastAPI validate JSON?", results)

    assert captured["url"] == "http://localhost:11434/api/generate"
    payload = captured["json"]
    assert isinstance(payload, dict)
    assert payload["model"] == "llama3.2:3b"
    assert payload["stream"] is False
    assert payload["options"] == {"temperature": 0}
    assert res.grounded is True
    assert res.valid_citations == [1]
    assert res.invalid_citations == []

    # 2. Hallucinated [5] citation marks grounded=False
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, json, timeout: _make_response("According to source [5], yes [1]."),
    )
    hallucinated = answerer.answer("Question?", results)
    assert hallucinated.grounded is False
    assert hallucinated.valid_citations == [1]
    assert hallucinated.invalid_citations == [5]

    # 3. Refusal without citation stays grounded=True
    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, json, timeout: _make_response(f"  {REFUSAL_TEXT}  "),
    )
    refusal = answerer.answer("Unrelated question?", results)
    assert refusal.answer == REFUSAL_TEXT
    assert refusal.grounded is True
    assert refusal.valid_citations == []
    assert refusal.invalid_citations == []

    # 4. Empty results return refusal without calling Ollama
    def fail_if_called(*args, **kwargs):
        raise AssertionError("httpx.post should not be called for empty results")

    monkeypatch.setattr(httpx, "post", fail_if_called)
    empty_res = answerer.answer("Question?", [])
    assert empty_res.answer == REFUSAL_TEXT
    assert empty_res.grounded is True

    # 5. Connection error raises RuntimeError
    def raise_connect_error(url: str, json: dict, timeout: float) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "post", raise_connect_error)
    with pytest.raises(RuntimeError, match="Ollama request failed"):
        answerer.answer("Question?", results)


def test_create_answerer_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANSWERER_MODE", raising=False)
    assert isinstance(create_answerer_from_env(), StubAnswerer)

    monkeypatch.setenv("ANSWERER_MODE", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "custom-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:12345")
    ollama = create_answerer_from_env()
    assert isinstance(ollama, OllamaAnswerer)
    assert ollama.model == "custom-model"
    assert ollama.base_url == "http://127.0.0.1:12345"

    monkeypatch.setenv("ANSWERER_MODE", "unknown")
    with pytest.raises(ValueError, match="Unknown ANSWERER_MODE"):
        create_answerer_from_env()
