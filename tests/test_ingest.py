from pathlib import Path

import pytest

from app.ingest import (
    Chunk,
    chunk_lines,
    chunk_text,
    ingest_file,
    load_chunks,
    upsert_chunks,
)


def test_chunk_text_empty_and_short() -> None:
    assert chunk_text("   \n\n  ") == []
    assert chunk_text("Short page text.", max_chars=800, overlap=150) == [
        "Short page text."
    ]


def test_chunk_text_splits_with_overlap_and_respects_max() -> None:
    paragraphs = [f"Paragraph {i}. " + ("word " * 40) for i in range(6)]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, max_chars=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    # Verify overlap: the end of chunk 0 appears at the start of chunk 1
    assert chunks[0][-40:].strip() in chunks[1]


def test_chunk_text_handles_single_giant_paragraph() -> None:
    giant = "a" * 2000
    chunks = chunk_text(giant, max_chars=800, overlap=150)
    assert len(chunks) == 3
    assert all(len(c) <= 800 for c in chunks)


def test_chunk_text_preserves_full_overlap_for_near_max_paragraphs() -> None:
    def _make_paragraph(idx: int, target_len: int) -> str:
        prefix = f"Section {idx}: "
        words = [f"term{idx}_{w}" for w in range(200)]
        text = prefix + " ".join(words)
        cut = text.rfind(" ", 0, target_len + 1)
        return text[:cut].rstrip()

    paragraphs = [
        _make_paragraph(0, 770),
        _make_paragraph(1, 785),
        _make_paragraph(2, 798),
        _make_paragraph(3, 765),
    ]
    assert all(760 <= len(p) <= 800 for p in paragraphs)

    chunks = chunk_text("\n\n".join(paragraphs), max_chars=800, overlap=150)
    assert len(chunks) > len(paragraphs)
    assert all(len(c) <= 800 for c in chunks)

    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        max_possible = min(len(prev_chunk), len(next_chunk))
        shared = 0
        for length in range(max_possible, 0, -1):
            if next_chunk.startswith(prev_chunk[-length:]):
                shared = length
                break
        assert shared >= 100, (
            f"Expected >= 100 chars overlap between consecutive chunks, got {shared}"
        )


def test_chunk_lines_tracks_accurate_line_ranges() -> None:
    code = "\n".join([f"def func_{i}(): return {i}  # padding text here" for i in range(1, 31)])
    chunks = chunk_lines(code, max_chars=200, overlap=50)

    assert len(chunks) > 1
    first_locator, first_text = chunks[0]
    assert first_locator.startswith("lines 1-")
    assert "def func_1()" in first_text


def test_ingest_python_file_and_upsert_replaces_duplicates(tmp_path: Path) -> None:
    sample_py = tmp_path / "sample.py"
    sample_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    chunks = ingest_file(sample_py)
    assert len(chunks) == 1
    assert chunks[0].doc == "sample.py"
    assert chunks[0].locator == "lines 1-2"

    store_path = tmp_path / "chunks.jsonl"
    upsert_chunks("sample.py", chunks, jsonl_path=store_path)
    # Upserting the same doc again must NOT double the chunk count
    upsert_chunks("sample.py", chunks, jsonl_path=store_path)

    loaded = load_chunks(store_path)
    assert len(loaded) == 1
    assert loaded[0] == Chunk(
        doc="sample.py",
        locator="lines 1-2",
        index=0,
        text="def add(a, b):\n    return a + b",
    )


def test_ingest_rejects_unsupported_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "image.png"
    bad_file.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest_file(bad_file)