from pathlib import Path

from app.core.config import Settings
from app.repositories.document_repository import (
    JSONRepository,
)
from app.schemas.document import (
    DocumentExtraction,
    NormalizedDocument,
    NormalizedPage,
    ProcessingResponse,
)
from app.services.ingestion.chunker import (
    build_chunks,
)
from app.services.ingestion.pdf_extractor import (
    extract_pdf,
)
from app.services.ingestion.structure_detector import (
    detect_content_type,
)
from app.services.ingestion.text_normalizer import (
    normalize_for_storage,
)


def process_document(
    settings: Settings,
    document_id: str,
    pdf_path: Path,
) -> ProcessingResponse:
    absolute_pdf_path = settings.absolute_path(
        pdf_path
    )

    extracted_directory = (
        settings.absolute_path(
            settings.extracted_dir
        )
        / document_id
    )

    normalized_directory = (
        settings.absolute_path(
            settings.normalized_dir
        )
        / document_id
    )

    chunks_directory = (
        settings.absolute_path(
            settings.chunks_dir
        )
        / document_id
    )

    page_image_directory = (
        settings.absolute_path(
            settings.page_image_dir
        )
        / document_id
    )

    extracted_pages, page_count = extract_pdf(
        pdf_path=absolute_pdf_path,
        page_image_directory=(
            page_image_directory
        ),
        settings=settings,
    )

    extraction = DocumentExtraction(
        document_id=document_id,
        filename=absolute_pdf_path.name,
        source_path=str(
            absolute_pdf_path
        ),
        page_count=page_count,
        total_characters=sum(
            page.character_count
            for page in extracted_pages
        ),
        pages=extracted_pages,
    )

    extraction_path = (
        extracted_directory
        / "extraction.json"
    )

    JSONRepository.save(
        extraction_path,
        extraction.model_dump(),
    )

    normalized_pages: list[
        NormalizedPage
    ] = []

    for page in extracted_pages:
        normalized_text = normalize_for_storage(
            page.original_text
        )

        content_type, section_title = (
            detect_content_type(
                page_number=page.page_number,
                text=normalized_text,
            )
        )

        normalized_pages.append(
            NormalizedPage(
                page_number=page.page_number,
                original_text=(
                    page.original_text
                ),
                normalized_text=(
                    normalized_text
                ),
                content_type=content_type,
                section_title=section_title,
            )
        )

    normalized_document = (
        NormalizedDocument(
            document_id=document_id,
            filename=absolute_pdf_path.name,
            page_count=page_count,
            pages=normalized_pages,
        )
    )

    normalized_path = (
        normalized_directory
        / "normalized.json"
    )

    JSONRepository.save(
        normalized_path,
        normalized_document.model_dump(),
    )

    chunks = build_chunks(
        document_id=document_id,
        pages=normalized_pages,
        target_characters=(
            settings.chunk_target_chars
        ),
        maximum_characters=(
            settings.chunk_max_chars
        ),
        overlap_characters=(
            settings.chunk_overlap_chars
        ),
    )

    chunks_path = (
        chunks_directory
        / "chunks.json"
    )

    JSONRepository.save(
        chunks_path,
        {
            "document_id": document_id,
            "filename": absolute_pdf_path.name,
            "chunk_count": len(chunks),
            "chunks": [
                chunk.model_dump()
                for chunk in chunks
            ],
        },
    )

    low_quality_pages = [
        page.page_number
        for page in extracted_pages
        if page.extraction_quality
        in {"empty", "low"}
    ]

    return ProcessingResponse(
        document_id=document_id,
        filename=absolute_pdf_path.name,
        page_count=page_count,
        extracted_characters=(
            extraction.total_characters
        ),
        chunk_count=len(chunks),
        extraction_path=str(
            extraction_path
        ),
        normalized_path=str(
            normalized_path
        ),
        chunks_path=str(
            chunks_path
        ),
        low_quality_pages=(
            low_quality_pages
        ),
    )