# rag-doc-assistant

A lightweight, verifiable Retrieval-Augmented Generation (RAG) FastAPI service for querying technical documents (`.pdf`, `.md`, `.txt`) and source code (`.py`) with exact source locators, confidence-threshold refusal, and server-side citation verification.

## Overview & Architecture

```text
  Document Upload (.pdf, .py, .md, .txt)
                 |
                 v
  +--------------------------------------+
  | Ingest & Chunk (app/ingest.py)       |
  | - PDF: page-aware prose chunks       |
  | - Code/MD/TXT: 1-indexed line ranges |
  |   (800 chars, consistent 150 overlap)|
  +--------------------------------------+
                 |
                 v
  +--------------------------------------+
  | Embed & Persist (app/embed.py)       |
  | - SentenceTransformer                |
  |   (all-MiniLM-L6-v2, 384-d)          |
  | - Zero-safe L2-normalized once on    |
  |   ingest/load (JSONL + vectors.npy)  |
  +--------------------------------------+
                 |
          Query  v
  +--------------------------------------+
  | Vectorized Search (app/search.py)    |
  | - Query-only L2 norm (O(d))          |
  | - Single NumPy matmul (V @ q)        |
  | - Stable sort + min_score cutoff     |
  +--------------------------------------+
                 |
    top-k chunks | (or [] -> deterministic refusal)
                 v
  +--------------------------------------+
  | Answerer Protocol (app/answerer.py)  |
  | - StubAnswerer (offline default)     |
  | - OllamaAnswerer (local HTTP LLM)    |
  | - Regex [n] citation verification    |
  |   (flags grounded=false on invalid)  |
  +--------------------------------------+
                 |
                 v
     AskResponse (answer, sources,
      grounded, citations, invalid_citations)
```

## Quickstart

### 1. Set up the environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the offline test suite

Tests inject in-memory `FakeEmbedder` and `StubAnswerer` implementations and temporary `VectorStore` paths, so they run in under a second without downloading model weights or touching `data/`:

```bash
python -m pytest -v
```

### 3. Start the API server

```bash
uvicorn app.main:app --reload
```

### 4. Exercise the endpoints

```bash
# Check service status and indexed counts
curl http://127.0.0.1:8000/health

# Upload a document or source file (.pdf, .py, .md, .txt)
curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@eval/sample_docs/academic_rag_notes.md"

# List indexed documents and chunk counts
curl http://127.0.0.1:8000/documents

# Ask a question
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Why does cosine similarity reduce to a dot product?", "k": 3, "min_score": 0.30}'
```

### 5. Optional: enable local LLM generation with Ollama

By default, `ANSWERER_MODE` is `stub` (deterministic extractive responses with `[n]` markers). To generate synthesized answers with a local Ollama server:

```bash
export ANSWERER_MODE=ollama
export OLLAMA_MODEL=llama3.2:3b
export OLLAMA_BASE_URL=http://localhost:11434
uvicorn app.main:app --reload
```

If Ollama is unreachable or returns a non-200 response, `POST /ask` fails cleanly with HTTP `503`.

## Design Choices

- **Brute-force NumPy dot product:** Exact cosine search over a contiguous `float32` matrix (`store.vectors @ norm_query`) has zero index-build complexity, deterministic stable tie-breaking, and low-millisecond query latency at small-to-medium corpus sizes.
- **Index-time L2 normalization:** `VectorStore` unit-normalizes stored rows once during `upsert_document`, `rebuild_from_chunks`, and `load`—eliminating an $O(N)$ matrix normalization pass on every query. At search time, `retrieve()` only normalizes the single 1D query vector ($O(d)$). Zero-norm vectors map safely to zeros without `NaN`, and scores are clipped to `[-1.0, 1.0]` to absorb `float32` rounding.
- **Boundary-preserving chunk overlap:** `chunk_text` splits oversized or near-limit paragraphs cleanly so the configured 150-character overlap is preserved across consecutive chunks without exceeding `max_chars` or crossing PDF page boundaries.
- **`min_score` confidence thresholding:** Top-k always returns results even for off-topic queries. Enforcing `min_score` (default `0.30`) short-circuits generation with a verbatim refusal and empty source list instead of feeding irrelevant context to an LLM.
- **Protocol-based `Embedder` and `Answerer` injection:** Defining `Embedder` and `Answerer` as Python `Protocol`s plus a `create_app(...)` factory lets tests and CI verify the entire FastAPI surface offline in milliseconds without installing PyTorch or downloading Hugging Face weights.
- **Server-side `[n]` citation verification:** Every `[n]` marker in an answer is parsed with `r"\[(\d+)\]"`, deduplicated in first-seen order, and checked against `1..len(sources)`. Any out-of-range or `[0]` marker is surfaced in `invalid_citations` and sets `grounded = false` (uncited non-refusal answers are likewise flagged `grounded = false`).

## Evaluation

Run the self-contained retrieval benchmark (builds a fresh temporary index from `eval/sample_docs/academic_rag_notes.md` and `app/{ingest,embed,search,answerer,main}.py` without touching `data/`):

```bash
python scripts/eval.py
```

Measured on Apple Silicon (CPU, `all-MiniLM-L6-v2`, `k=3`, `min_score=0.30`):

| Metric | Measured | Notes |
| --- | --- | --- |
| Hit@3 (12 answerable) | **91.7% (11/12)** | 7 at rank 1, 4 at rank 2, 1 miss |
| MRR (12 answerable) | **0.75** | Mean Reciprocal Rank across answerable set |
| Refusal Accuracy (3 unanswerable) | **100% (3/3)** | All out-of-scope queries rejected below `min_score` |
| Retrieval Latency p50 | **2.95 ms** | Queries run in ~2.7–3.7 ms |
| Retrieval Latency p95 | **3.40 ms** | Model warmed up in `SentenceTransformerEmbedder.__init__` |

*Observed failure mode:* The single miss (Q7, asking which file extensions are supported by the ingester) queries a short Python constant (`SUPPORTED_EXTENSIONS`) in `app/ingest.py`. Dense semantic embeddings under-weight exact identifier matches—directly motivating hybrid BM25 + dense retrieval below.

## Known Limitations & Prioritized Next Steps

1. **Hybrid BM25 + dense vector retrieval:** Combine lexical BM25 scores (for exact identifiers, constants, flags, and error strings like `SUPPORTED_EXTENSIONS`) with dense embeddings via Reciprocal Rank Fusion (RRF).
2. **Token-based & AST-aware chunking:** Replace character-count windows (`800` chars / `150` overlap) with tokenizer-aware chunking and AST-aware splitting for Python modules so functions and classes stay intact.
3. **Cross-encoder reranking:** Retrieve a wider candidate pool (e.g., top-20) and rerank the top-3 with a lightweight cross-encoder to improve precision and MRR on ambiguous queries.
4. **Approximate nearest-neighbor index (HNSW / FAISS):** Swap brute-force NumPy matmul for an HNSW or FAISS index once corpora scale past ~100k chunks.
5. **Streaming responses:** Support Server-Sent Events (SSE) on `POST /ask` for lower perceived latency when running local Ollama models, running citation verification on stream completion.
