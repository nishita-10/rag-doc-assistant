from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    indexed_docs: int