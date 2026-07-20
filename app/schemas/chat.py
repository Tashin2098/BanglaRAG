from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    document_id: str = Field(
        ...,
        min_length=1,
        examples=["aparichita"],
    )

    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        examples=["অনুপমের বয়স কত?"],
    )


class CitationResponse(BaseModel):
    chunk_id: str
    page_start: int
    page_end: int
    source_pages: list[int]
    score: float
    content_type: str


class RetrievalMetadata(BaseModel):
    normalized_question: str
    retrieved_chunk_count: int
    context_character_count: int
    confidence: str


class ChatResponse(BaseModel):
    answer: str
    document_id: str
    question: str
    model: str

    citations: list[CitationResponse]
    retrieval: RetrievalMetadata


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str