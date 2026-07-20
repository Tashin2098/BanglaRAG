from typing import Literal

from pydantic import BaseModel, Field


ContentType = Literal[
    "cover",
    "learning_objectives",
    "mcq",
    "answer_key",
    "vocabulary",
    "story",
    "explanation",
    "unknown",
]


class TextBlock(BaseModel):
    block_number: int = Field(ge=0)
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

class OCRLine(BaseModel):
    text: str
    confidence: float
    x: int
    y: int
    width: int
    height: int
    block_number: int
    paragraph_number: int
    line_number: int


class OCRPageResult(BaseModel):
    text: str
    lines: list[OCRLine] = Field(default_factory=list)
    average_confidence: float = 0.0
    psm: int


class ExtractedPage(BaseModel):
    page_number: int = Field(ge=1)
    original_text: str
    character_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    bengali_character_count: int = Field(ge=0)
    bengali_ratio: float = Field(ge=0.0, le=1.0)
    replacement_character_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    extraction_method: str
    extraction_quality: str

    ocr_average_confidence: float = 0.0
    ocr_psm: int | None = None
    ocr_lines: list[OCRLine] = Field(default_factory=list)

    blocks: list[TextBlock] = Field(default_factory=list)


class NormalizedPage(BaseModel):
    page_number: int = Field(ge=1)
    original_text: str
    normalized_text: str
    content_type: ContentType
    section_title: str | None = None


class DocumentExtraction(BaseModel):
    document_id: str
    filename: str
    source_path: str
    page_count: int
    total_characters: int
    pages: list[ExtractedPage]


class NormalizedDocument(BaseModel):
    document_id: str
    filename: str
    page_count: int
    pages: list[NormalizedPage]


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    page_start: int
    page_end: int
    content_type: ContentType
    section_title: str | None = None

    text: str
    normalized_text: str

    character_count: int
    source_pages: list[int]

    keywords: list[str] = Field(default_factory=list)
    characters: list[str] = Field(default_factory=list)

    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None


class ProcessingResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    extracted_characters: int
    chunk_count: int
    extraction_path: str
    normalized_path: str
    chunks_path: str
    low_quality_pages: list[int]