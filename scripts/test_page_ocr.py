import pymupdf

from app.core.config import get_settings
from app.services.ingestion.layout_strategy import (
    choose_page_segmentation_mode,
)
from app.services.ingestion.ocr_service import (
    TesseractOCRService,
)
from app.services.ingestion.pdf_extractor import (
    render_page,
)


def main() -> None:
    settings = get_settings()

    pdf_path = settings.absolute_path(
        settings.default_pdf_path
    )

    page_number = 2

    with pymupdf.open(pdf_path) as document:
        page = document.load_page(
            page_number - 1
        )

        image = render_page(
            page,
            settings.ocr_dpi,
        )

        psm = choose_page_segmentation_mode(
            page_number,
            settings,
        )

        service = TesseractOCRService(
            settings
        )

        result = service.recognize(
            image=image,
            psm=psm,
        )

    output_path = (
        settings.absolute_path(
            settings.extracted_dir
        )
        / "ocr-test"
        / "page_006.txt"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        result.text,
        encoding="utf-8",
    )

    print(f"PSM: {result.psm}")
    print(
        "Average confidence: "
        f"{result.average_confidence}"
    )
    print(f"Saved: {output_path}")
    print("\nPreview:\n")
    print(result.text[:3000])


if __name__ == "__main__":
    main()