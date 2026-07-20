from app.core.config import get_settings
from app.services.ingestion.pipeline import (
    process_document,
)


def main() -> None:
    settings = get_settings()

    pdf_path = settings.absolute_path(
        settings.default_pdf_path
    )

    if not pdf_path.exists():
        raise FileNotFoundError(
            "\nPDF file was not found.\n"
            f"Expected location:\n{pdf_path}\n"
        )

    print("\nProcessing PDF...")
    print(f"Source: {pdf_path}")

    result = process_document(
        settings=settings,
        document_id=(
            settings.default_document_id
        ),
        pdf_path=pdf_path,
    )

    print("\nProcessing completed.")
    print(
        f"Document ID: {result.document_id}"
    )
    print(
        f"Pages: {result.page_count}"
    )
    print(
        "Extracted characters: "
        f"{result.extracted_characters}"
    )
    print(
        f"Chunks: {result.chunk_count}"
    )
    print(
        "Low-quality pages: "
        f"{result.low_quality_pages}"
    )
    print(
        f"Extraction: {result.extraction_path}"
    )
    print(
        f"Normalized: {result.normalized_path}"
    )
    print(
        f"Chunks: {result.chunks_path}"
    )


if __name__ == "__main__":
    main()