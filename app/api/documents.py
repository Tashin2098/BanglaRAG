from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from app.core.config import get_settings
from app.repositories.document_repository import (
    JSONRepository,
)
from app.schemas.document import (
    ProcessingResponse,
)
from app.services.ingestion.pdf_extractor import (
    PDFExtractionError,
)
from app.services.ingestion.pipeline import (
    process_document,
)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)

settings = get_settings()


@router.post(
    "/process-default",
    response_model=ProcessingResponse,
    status_code=status.HTTP_200_OK,
)
async def process_default_document() -> (
    ProcessingResponse
):
    pdf_path = settings.absolute_path(
        settings.default_pdf_path
    )

    if not pdf_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "Default PDF was not found. "
                f"Place it at: {pdf_path}"
            ),
        )

    try:
        return process_document(
            settings=settings,
            document_id=(
                settings.default_document_id
            ),
            pdf_path=pdf_path,
        )

    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),
            detail=str(exc),
        ) from exc


@router.get(
    "/{document_id}/extraction",
)
async def get_extraction(
    document_id: str,
) -> dict:
    path = (
        settings.absolute_path(
            settings.extracted_dir
        )
        / document_id
        / "extraction.json"
    )

    data = JSONRepository.load(path)

    if data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Extraction was not found.",
        )

    return data


@router.get(
    "/{document_id}/normalized",
)
async def get_normalized_document(
    document_id: str,
) -> dict:
    path = (
        settings.absolute_path(
            settings.normalized_dir
        )
        / document_id
        / "normalized.json"
    )

    data = JSONRepository.load(path)

    if data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "Normalized document was not found."
            ),
        )

    return data


@router.get(
    "/{document_id}/chunks",
)
async def get_chunks(
    document_id: str,
) -> dict:
    path = (
        settings.absolute_path(
            settings.chunks_dir
        )
        / document_id
        / "chunks.json"
    )

    data = JSONRepository.load(path)

    if data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chunks were not found.",
        )

    return data