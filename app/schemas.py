from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    indexed_docs: int


class IngestResponse(BaseModel):
    doc: str
    chunks_added: int
    total_chunks: int


class DocumentItem(BaseModel):
    doc: str
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentItem]
    total_chunks: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=3, ge=1, le=10)
    min_score: float = Field(default=0.30, ge=-1.0, le=1.0)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be whitespace-only")
        return value


class SourceItem(BaseModel):
    n: int
    doc: str
    locator: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    grounded: bool
    citations: list[int] = Field(default_factory=list)
    invalid_citations: list[int] = Field(default_factory=list)
