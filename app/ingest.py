from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".py", ".md", ".txt"}
DEFAULT_CHUNKS_PATH = Path("data/chunks.jsonl")


@dataclass(frozen=True)
class Chunk:
    doc: str
    locator: str  # e.g., "page 3" or "lines 1-42"
    index: int
    text: str


def _split_for_budget(text: str, budget: int) -> tuple[str, str]:
    """Split text within budget, preferring a whitespace boundary when available."""
    split_at = max(
        text.rfind(" ", 0, budget + 1),
        text.rfind("\n", 0, budget + 1),
        text.rfind("\t", 0, budget + 1),
    )
    if split_at <= 0:
        split_at = budget
    head = text[:split_at].rstrip()
    rest = text[split_at:].lstrip()
    if not head:
        head = text[:budget]
        rest = text[budget:].lstrip()
    return head, rest


def chunk_text(text: str, max_chars: int = 800, overlap: int = 150) -> list[str]:
    """Split prose (such as a single PDF page) into overlapping chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    raw_paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    units: list[tuple[str, bool]] = []
    step = max_chars - overlap

    # Break apart oversized paragraphs (common when PDFs lack blank lines)
    for para in raw_paragraphs:
        if len(para) <= max_chars:
            units.append((para, False))
            continue

        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if len(lines) > 1 and all(len(ln) <= max_chars for ln in lines):
            units.extend((ln, False) for ln in lines)
        else:
            for start in range(0, len(para), step):
                piece = para[start : start + max_chars].strip()
                if piece:
                    units.append((piece, start > 0))
                if start + max_chars >= len(para):
                    break

    chunks: list[str] = []
    current = ""

    for unit, pre_overlapped in units:
        if not current:
            current = unit
            continue

        candidate = f"{current}\n\n{unit}"
        if len(candidate) <= max_chars:
            current = candidate
            continue

        chunks.append(current)
        if overlap == 0 or pre_overlapped:
            current = unit
            continue

        remaining = unit
        while remaining:
            tail = current[-overlap:].lstrip()
            if tail:
                budget = max_chars - len(tail) - 1
                if budget <= 0:
                    tail = tail[-(max_chars - 2) :].lstrip()
                    budget = max_chars - (len(tail) + 1 if tail else 0)
            else:
                budget = max_chars

            combined = f"{tail}\n{remaining}" if tail else remaining
            if len(combined) <= max_chars:
                current = combined
                break

            head, remaining = _split_for_budget(remaining, budget)
            current = f"{tail}\n{head}" if tail else head
            chunks.append(current)

    if current:
        chunks.append(current)

    return chunks


def chunk_lines(
    text: str, max_chars: int = 800, overlap: int = 150
) -> list[tuple[str, str]]:
    """Split source code or markdown into chunks with exact 1-indexed line ranges."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    lines = text.replace("\r\n", "\n").splitlines()
    if not any(line.strip() for line in lines):
        return []

    results: list[tuple[str, str]] = []
    i = 0
    n = len(lines)

    while i < n:
        start = i
        buf: list[str] = []
        total_len = 0

        while i < n:
            line = lines[i]
            added_len = len(line) + (1 if buf else 0)
            if buf and total_len + added_len > max_chars:
                break
            buf.append(line)
            total_len += added_len
            i += 1

        chunk_str = "\n".join(buf).strip()
        if chunk_str:
            results.append((f"lines {start + 1}-{i}", chunk_str))

        if i >= n:
            break

        # Backtrack lines for overlap while guaranteeing forward progress
        overlap_len = 0
        next_i = i
        while next_i > start + 1:
            prev_len = len(lines[next_i - 1]) + 1
            if overlap_len + prev_len > overlap:
                break
            overlap_len += prev_len
            next_i -= 1
        i = next_i

    return results


def ingest_file(
    file_path: str | Path,
    doc_name: str | None = None,
    max_chars: int = 800,
    overlap: int = 150,
) -> list[Chunk]:
    """Extract and chunk a supported file (.pdf, .py, .md, .txt)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    name = doc_name or path.name
    chunks: list[Chunk] = []
    idx = 0

    if ext == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for text_piece in chunk_text(
                page_text, max_chars=max_chars, overlap=overlap
            ):
                chunks.append(
                    Chunk(doc=name, locator=f"page {page_num}", index=idx, text=text_piece)
                )
                idx += 1
    else:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        for locator, text_piece in chunk_lines(
            raw_text, max_chars=max_chars, overlap=overlap
        ):
            chunks.append(Chunk(doc=name, locator=locator, index=idx, text=text_piece))
            idx += 1

    return chunks


def load_chunks(jsonl_path: Path = DEFAULT_CHUNKS_PATH) -> list[Chunk]:
    """Read all chunks from a JSONL file."""
    if not jsonl_path.exists():
        return []

    chunks: list[Chunk] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            chunks.append(Chunk(**data))
    return chunks


def upsert_chunks(
    doc_name: str,
    new_chunks: list[Chunk],
    jsonl_path: Path = DEFAULT_CHUNKS_PATH,
) -> list[Chunk]:
    """Replace existing chunks for doc_name and persist all chunks to JSONL."""
    existing = [c for c in load_chunks(jsonl_path) if c.doc != doc_name]
    combined = existing + new_chunks

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("w", encoding="utf-8") as f:
        for chunk in combined:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    return combined


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m app.ingest <path-to-pdf-or-code-file>")
        sys.exit(1)

    target = Path(sys.argv[1])
    extracted = ingest_file(target)
    all_chunks = upsert_chunks(target.name, extracted)

    print(f"Ingested '{target.name}': {len(extracted)} chunks (total stored: {len(all_chunks)})")
    if extracted:
        print("\n--- First chunk ---")
        print(f"[{extracted[0].doc} | {extracted[0].locator} | #{extracted[0].index}]")
        print(extracted[0].text[:300])
        print("\n--- Last chunk ---")
        print(f"[{extracted[-1].doc} | {extracted[-1].locator} | #{extracted[-1].index}]")
        print(extracted[-1].text[:300])