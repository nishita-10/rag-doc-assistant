from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.embed import SentenceTransformerEmbedder, VectorStore
from app.ingest import ingest_file
from app.search import retrieve

EVAL_QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.json"
CORPUS_FILES = [
    "eval/sample_docs/academic_rag_notes.md",
    "app/ingest.py",
    "app/embed.py",
    "app/search.py",
    "app/answerer.py",
    "app/main.py",
]
TOP_K = 3
MIN_SCORE = 0.30


def _build_temp_store(
    tmp_dir: Path,
    embedder: SentenceTransformerEmbedder,
) -> VectorStore:
    store = VectorStore(tmp_dir / "chunks.jsonl", tmp_dir / "vectors.npy")
    for rel_path in CORPUS_FILES:
        file_path = REPO_ROOT / rel_path
        chunks = ingest_file(file_path, doc_name=rel_path)
        store.upsert_document(rel_path, chunks, embedder)
    return store


def _find_match_rank(
    results: list,
    expected_doc: str,
    expected_substrings: list[str],
) -> int | None:
    lowered_subs = [s.lower() for s in expected_substrings]
    for result in results:
        if result.doc != expected_doc:
            continue
        text_lower = result.text.lower()
        if any(sub in text_lower for sub in lowered_subs):
            return result.n
    return None


def main() -> None:
    items = json.loads(EVAL_QUESTIONS_PATH.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder()

    latencies_ms: list[float] = []
    answerable_hits = 0
    answerable_total = 0
    reciprocal_ranks: list[float] = []
    unanswerable_refusals = 0
    unanswerable_total = 0
    rows: list[tuple[int, str, str, str, str, float, str, str]] = []

    with tempfile.TemporaryDirectory() as tmp:
        store = _build_temp_store(Path(tmp), embedder)
        print(
            f"Built temporary index: {len(store.chunks)} chunks across "
            f"{len(store.document_counts())} documents "
            f"(model={embedder.model_name}, k={TOP_K}, min_score={MIN_SCORE:.2f})\n"
        )

        for idx, item in enumerate(items, start=1):
            question = item["question"]
            expected_doc = item["expected_doc"]
            expected_substrings = item["expected_substrings"]
            answerable = item["answerable"]

            start = time.perf_counter()
            results = retrieve(
                question,
                store,
                embedder,
                k=TOP_K,
                min_score=MIN_SCORE,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)

            top_score = f"{results[0].score:.4f}" if results else "-"

            if answerable:
                answerable_total += 1
                rank = _find_match_rank(results, expected_doc, expected_substrings)
                if rank is not None:
                    answerable_hits += 1
                    reciprocal_ranks.append(1.0 / rank)
                    status = "PASS"
                    rank_str = str(rank)
                else:
                    reciprocal_ranks.append(0.0)
                    status = "FAIL"
                    rank_str = "-"
                rows.append(
                    (
                        idx,
                        status,
                        "ans",
                        rank_str,
                        top_score,
                        elapsed_ms,
                        expected_doc,
                        question,
                    )
                )
            else:
                unanswerable_total += 1
                if not results:
                    unanswerable_refusals += 1
                    status = "PASS"
                else:
                    status = "FAIL"
                rows.append(
                    (
                        idx,
                        status,
                        "refuse",
                        "-",
                        top_score,
                        elapsed_ms,
                        "<none>",
                        question,
                    )
                )

    hit_rate = answerable_hits / answerable_total if answerable_total else 0.0
    mrr = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
    refusal_acc = (
        unanswerable_refusals / unanswerable_total if unanswerable_total else 0.0
    )
    p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    print("=== Summary ===")
    print(f"Hit@{TOP_K}:            {answerable_hits}/{answerable_total} ({hit_rate:.1%})")
    print(f"MRR:              {mrr:.4f}")
    print(
        f"Refusal Accuracy: {unanswerable_refusals}/{unanswerable_total} ({refusal_acc:.1%})"
    )
    print(f"Latency p50:      {p50_ms:.2f} ms")
    print(f"Latency p95:      {p95_ms:.2f} ms\n")

    print("=== Per-Question Results ===")
    header = (
        f"{'#':>2}  {'Status':<6}  {'Type':<6}  {'Rank':>4}  "
        f"{'Top':>6}  {'ms':>7}  {'Expected':<36}  Question"
    )
    print(header)
    print("-" * len(header))
    for idx, status, kind, rank_str, top_score, ms, expected, question in rows:
        short_q = question if len(question) <= 55 else question[:52] + "..."
        print(
            f"{idx:>2}  {status:<6}  {kind:<6}  {rank_str:>4}  "
            f"{top_score:>6}  {ms:>7.2f}  {expected:<36}  {short_q}"
        )


if __name__ == "__main__":
    main()
