from __future__ import annotations

import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile

from app.answerer import Answerer, create_answerer_from_env
from app.embed import Embedder, SentenceTransformerEmbedder, VectorStore
from app.ingest import SUPPORTED_EXTENSIONS, ingest_file
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentItem,
    DocumentsResponse,
    HealthResponse,
    IngestResponse,
    SourceItem,
)
from app.search import retrieve


def get_store(request: Request) -> VectorStore:
    return request.app.state.store


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_answerer(request: Request) -> Answerer:
    return request.app.state.answerer


def create_app(
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    answerer: Answerer | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if getattr(fastapi_app.state, "store", None) is None:
            loaded_store = VectorStore()
            loaded_store.load()
            fastapi_app.state.store = loaded_store
        if getattr(fastapi_app.state, "embedder", None) is None:
            fastapi_app.state.embedder = SentenceTransformerEmbedder()
        if getattr(fastapi_app.state, "answerer", None) is None:
            fastapi_app.state.answerer = create_answerer_from_env()
        yield

    fastapi_app = FastAPI(
        title="AI Codebase & Academic Doc Assistant",
        description="Retrieval-augmented assistant for PDFs and source code with verified citations.",
        version="0.1.0",
        lifespan=lifespan,
    )

    if store is not None:
        fastapi_app.state.store = store
    if embedder is not None:
        fastapi_app.state.embedder = embedder
    if answerer is not None:
        fastapi_app.state.answerer = answerer

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(store: VectorStore = Depends(get_store)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            indexed_chunks=len(store.chunks),
            indexed_docs=len(store.document_counts()),
        )

    @fastapi_app.get("/documents", response_model=DocumentsResponse)
    def documents(store: VectorStore = Depends(get_store)) -> DocumentsResponse:
        counts = store.document_counts()
        items = [DocumentItem(doc=doc, chunks=counts[doc]) for doc in sorted(counts)]
        return DocumentsResponse(documents=items, total_chunks=len(store.chunks))

    @fastapi_app.post("/ingest", response_model=IngestResponse)
    def ingest(
        file: UploadFile = File(...),
        store: VectorStore = Depends(get_store),
        embedder: Embedder = Depends(get_embedder),
    ) -> IngestResponse:
        filename = Path(file.filename).name if file.filename else ""
        if not filename:
            raise HTTPException(
                status_code=400, detail="Uploaded file must have a filename."
            )

        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{suffix or filename}'. "
                    f"Allowed extensions: {sorted(SUPPORTED_EXTENSIONS)}"
                ),
            )

        content = file.file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(content)
                tmp_path = Path(tmp.name)

            chunks = ingest_file(tmp_path, doc_name=filename)
            chunks_added = store.upsert_document(filename, chunks, embedder)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        return IngestResponse(
            doc=filename,
            chunks_added=chunks_added,
            total_chunks=len(store.chunks),
        )

    @fastapi_app.post("/ask", response_model=AskResponse)
    def ask(
        req: AskRequest,
        store: VectorStore = Depends(get_store),
        embedder: Embedder = Depends(get_embedder),
        answerer: Answerer = Depends(get_answerer),
    ) -> AskResponse:
        results = retrieve(
            req.question,
            store,
            embedder,
            k=req.k,
            min_score=req.min_score,
        )
        try:
            answer_result = answerer.answer(req.question, results)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        sources = [
            SourceItem(
                n=r.n,
                doc=r.doc,
                locator=r.locator,
                score=r.score,
                text=r.text,
            )
            for r in results
        ]
        return AskResponse(
            answer=answer_result.answer,
            sources=sources,
            grounded=answer_result.grounded,
            citations=answer_result.valid_citations,
            invalid_citations=answer_result.invalid_citations,
        )

    return fastapi_app


app = create_app()
