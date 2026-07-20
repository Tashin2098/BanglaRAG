from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str

    text: str

    page_start: int
    page_end: int
    source_pages: list[int]

    content_type: str
    section_title: str | None = None

    characters: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)

    score: float
    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None


class RetrievalResponse(BaseModel):
    document_id: str
    question: str
    results: list[RetrievedChunk]