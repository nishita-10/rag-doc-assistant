from fastapi import FastAPI

from app.schemas import HealthResponse

app = FastAPI(
    title="AI Codebase & Academic Doc Assistant",
    description="Retrieval-augmented assistant for PDFs and source code with verified citations.",
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        indexed_chunks=0,
        indexed_docs=0,
    )