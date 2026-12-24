from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.search import SearchResult

REFUSAL_TEXT = "I could not find this in the indexed documents."
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    grounded: bool
    valid_citations: list[int]
    invalid_citations: list[int]


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Build a grounded QA prompt from numbered retrieved passages."""
    passages = "\n\n".join(
        f"[{r.n}] ({r.doc} | {r.locator}):\n{r.text}" for r in results
    )
    max_n = len(results)
    return (
        "You are a precise assistant. Answer the question using ONLY the numbered "
        "passages below.\n"
        "Rules:\n"
        "- Cite supporting claims inline with [n] markers (for example, [1]).\n"
        f"- Never cite a number outside 1..{max_n}.\n"
        f'- If the passages do not answer the question, reply verbatim: "{REFUSAL_TEXT}"\n\n'
        f"Passages:\n{passages}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def verify_citations(answer: str, max_source_n: int) -> tuple[list[int], list[int]]:
    """Extract unique [n] markers in first-seen order and split valid vs invalid."""
    valid: list[int] = []
    invalid: list[int] = []
    seen: set[int] = set()

    for raw in re.findall(r"\[(\d+)\]", answer):
        num = int(raw)
        if num in seen:
            continue
        seen.add(num)
        if 1 <= num <= max_source_n:
            valid.append(num)
        else:
            invalid.append(num)

    return valid, invalid


class Answerer(Protocol):
    def answer(self, question: str, results: list[SearchResult]) -> AnswerResult: ...


class StubAnswerer:
    """Deterministic extractive answerer used for tests and offline mode."""

    def answer(self, question: str, results: list[SearchResult]) -> AnswerResult:
        if not results:
            return AnswerResult(
                answer=REFUSAL_TEXT,
                grounded=True,
                valid_citations=[],
                invalid_citations=[],
            )

        text = "\n\n".join(f"[{r.n}] {r.text}" for r in results)
        valid, invalid = verify_citations(text, len(results))
        grounded = (len(invalid) == 0) and (
            len(valid) > 0 or "could not find" in text.lower()
        )
        return AnswerResult(
            answer=text,
            grounded=grounded,
            valid_citations=valid,
            invalid_citations=invalid,
        )


class OllamaAnswerer:
    """Grounded answer generator backed by a local Ollama server."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def answer(self, question: str, results: list[SearchResult]) -> AnswerResult:
        if not results:
            return AnswerResult(
                answer=REFUSAL_TEXT,
                grounded=True,
                valid_citations=[],
                invalid_citations=[],
            )

        prompt = build_prompt(question, results)
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }

        try:
            response = httpx.post(url, json=payload, timeout=self.timeout)
            if response.status_code != 200:
                response.raise_for_status()
                raise RuntimeError(
                    f"Ollama returned unexpected HTTP {response.status_code} ({url})"
                )
            text = response.json()["response"].strip()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama request failed ({url}, model={self.model}): {exc}"
            ) from exc

        valid, invalid = verify_citations(text, len(results))
        grounded = (len(invalid) == 0) and (
            len(valid) > 0 or "could not find" in text.lower()
        )
        return AnswerResult(
            answer=text,
            grounded=grounded,
            valid_citations=valid,
            invalid_citations=invalid,
        )


def create_answerer_from_env() -> Answerer:
    """Instantiate the configured Answerer from environment variables."""
    mode = os.getenv("ANSWERER_MODE", "stub").strip().lower()
    if mode == "stub":
        return StubAnswerer()
    if mode == "ollama":
        return OllamaAnswerer(
            model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        )
    raise ValueError(
        f"Unknown ANSWERER_MODE '{mode}'. Expected 'stub' or 'ollama'."
    )
