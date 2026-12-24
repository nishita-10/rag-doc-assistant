# Retrieval-Augmented Generation (RAG): Core Design Notes

## 1. End-to-End Pipeline Architecture

A retrieval-augmented generation (RAG) system separates knowledge storage from
language generation. During offline ingestion, source documents are parsed into
plain text, segmented into bounded chunks, mapped into dense embedding vectors,
and persisted in an aligned vector store. At query time, the user's question is
encoded with the same embedding model, scored against every stored vector, and
the top-k passages are passed to a generator with explicit grounding rules.

Decoupling ingestion from serving keeps latency predictable and allows the
corpus to be updated without retraining model weights.

## 2. Chunking with Overlap

Documents rarely fit cleanly inside a single embedding window, and naive fixed
splitting can sever definitions, equations, or function signatures right across
a boundary. Overlapping chunking addresses this by repeating a sliding tail of
characters or lines from the end of one chunk at the beginning of the next.

Using line-aware boundaries for source code and Markdown preserves exact
one-indexed line range locators (such as `lines 1-42`), while paragraph-aware
splitting works better for prose extracted from PDF pages (`page 3`). Typical
settings balance context completeness against retrieval specificity: around
800 characters per chunk with 150 characters of overlap prevents fragmented
answers without diluting embedding focus.

## 3. L2-Normalized Cosine Similarity

Dense sentence encoders project semantically similar texts to nearby directions
in a high-dimensional vector space (for example, 384 dimensions for
`all-MiniLM-L6-v2`). Cosine similarity measures the angle between a query vector
`q` and a document vector `d`: `cos(q, d) = (q · d) / (||q|| * ||d||)`.

When every vector is L2-normalized to unit length (`||v|| = 1`), cosine
similarity reduces to a plain dot product `q · d`, which can be computed across
all chunks simultaneously with a single matrix-vector multiplication (`V @ q`).
Defensive normalization must guard against zero-norm vectors by returning zeros
rather than dividing by zero and introducing `NaN` scores.

## 4. Confidence-Threshold Refusal

Top-k ranking always returns k items even when the user asks something totally
unrelated to the corpus. Without a similarity cutoff, the generator receives
irrelevant passages and tends to fabricate plausible-sounding answers.

Enforcing a minimum cosine similarity threshold (`min_score`, such as `0.30`)
filters out low-confidence matches before generation starts. If no chunk passes
the threshold, the pipeline short-circuits and returns a deterministic refusal
message with an empty source list—preventing unnecessary LLM calls and avoiding
hallucinated responses on out-of-scope questions.

## 5. Server-Side Citation Verification

Prompt instructions alone do not guarantee faithful citations: small local
models can still emit dangling markers such as `[5]` when only two passages
were provided, or invent `[0]`. Server-side citation verification parses every
`[n]` marker from the generated answer using a regular expression, deduplicates
markers in first-seen order, and partitions them into valid indices
(`1 <= n <= k`) and invalid out-of-range indices.

Whenever any invalid citation is detected, the API flags `grounded = false` so
downstream clients and reviewers can surface untrustworthy outputs instead of
silently presenting fabricated references as verified facts.
