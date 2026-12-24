from __future__ import annotations

import json
from pathlib import Path

from app.ingest import ingest_file

REPO_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.json"
REQUIRED_KEYS = {"question", "expected_doc", "expected_substrings", "answerable"}


def test_eval_questions_schema_and_files_exist() -> None:
    assert QUESTIONS_PATH.exists(), "eval/questions.json must exist"
    items = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    assert isinstance(items, list)
    assert len(items) == 15

    answerable_items = []
    unanswerable_items = []
    chunks_cache: dict[str, list[str]] = {}

    for item in items:
        assert isinstance(item, dict)
        assert set(item.keys()) == REQUIRED_KEYS
        assert isinstance(item["question"], str) and item["question"].strip()
        assert isinstance(item["answerable"], bool)

        if item["answerable"]:
            answerable_items.append(item)
            doc_rel = item["expected_doc"]
            assert isinstance(doc_rel, str) and doc_rel
            doc_path = REPO_ROOT / doc_rel
            assert doc_path.exists(), f"Missing expected_doc: {doc_rel}"

            subs = item["expected_substrings"]
            assert isinstance(subs, list) and 1 <= len(subs) <= 2
            assert all(isinstance(s, str) and s.strip() for s in subs)

            if doc_rel not in chunks_cache:
                chunks_cache[doc_rel] = [
                    c.text.lower() for c in ingest_file(doc_path, doc_name=doc_rel)
                ]
            assert any(
                sub.lower() in chunk_text
                for sub in subs
                for chunk_text in chunks_cache[doc_rel]
            ), f"No chunk in {doc_rel} contains any of {subs}"
        else:
            unanswerable_items.append(item)
            assert item["expected_doc"] is None
            assert item["expected_substrings"] == []

    assert len(answerable_items) == 12
    assert len(unanswerable_items) == 3

    notes_count = sum(
        1
        for item in answerable_items
        if item["expected_doc"] == "eval/sample_docs/academic_rag_notes.md"
    )
    code_count = sum(
        1 for item in answerable_items if item["expected_doc"].startswith("app/")
    )
    assert notes_count == 6
    assert code_count == 6
