from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image

from app.core.config import Settings
from app.schemas.document import ExtractedPage
from app.services.ingestion.layout_strategy import (
    choose_page_segmentation_mode,
)
from app.services.ingestion.ocr_service import (
    OCRError,
    TesseractOCRService,
)


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be extracted."""


BENGALI_START = 0x0980
BENGALI_END = 0x09FF


def count_words(text: str) -> int:
    return len(
        [
            token
            for token in text.split()
            if token.strip()
        ]
    )


def count_bengali_characters(text: str) -> int:
    return sum(
        1
        for character in text
        if BENGALI_START
        <= ord(character)
        <= BENGALI_END
    )


def calculate_bengali_ratio(text: str) -> float:
    meaningful = [
        character
        for character in text
        if not character.isspace()
        and character.isprintable()
    ]

    if not meaningful:
        return 0.0

    return (
        count_bengali_characters(text)
        / len(meaningful)
    )


def determine_quality(
    text: str,
    bengali_ratio: float,
    confidence: float,
) -> str:
    if not text.strip():
        return "empty"

    if len(text.strip()) < 30:
        return "low"

    if confidence < 30:
        return "low"

    if bengali_ratio < 0.35:
        return "low"

    if confidence < 55 or bengali_ratio < 0.55:
        return "medium"

    return "high"


def render_page(
    page: pymupdf.Page,
    dpi: int,
) -> Image.Image:
    zoom = dpi / 72.0

    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(zoom, zoom),
        colorspace=pymupdf.csRGB,
        alpha=False,
    )

    return Image.open(
        BytesIO(pixmap.tobytes("png"))
    ).convert("RGB")


def extract_pdf(
    pdf_path: Path,
    page_image_directory: Path,
    settings: Settings,
) -> tuple[list[ExtractedPage], int]:
    if not pdf_path.exists():
        raise PDFExtractionError(
            f"PDF was not found: {pdf_path}"
        )

    ocr_service = TesseractOCRService(settings)

    try:
        ocr_service.verify_installation()
    except OCRError as exc:
        raise PDFExtractionError(str(exc)) from exc

    page_image_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    extracted_pages: list[ExtractedPage] = []

    try:
        with pymupdf.open(pdf_path) as document:
            for page_index in range(
                document.page_count
            ):
                page_number = page_index + 1
                page = document.load_page(page_index)

                print(
                    f"OCR page {page_number}/"
                    f"{document.page_count}"
                )

                image = render_page(
                    page=page,
                    dpi=settings.ocr_dpi,
                )

                image_path = (
                    page_image_directory
                    / f"page_{page_number:03d}.png"
                )

                image.save(image_path)

                psm = choose_page_segmentation_mode(
                    page_number=page_number,
                    settings=settings,
                )

                ocr_result = ocr_service.recognize(
                    image=image,
                    psm=psm,
                )

                text = ocr_result.text

                bengali_count = (
                    count_bengali_characters(text)
                )
                bengali_ratio = (
                    calculate_bengali_ratio(text)
                )

                quality = determine_quality(
                    text=text,
                    bengali_ratio=bengali_ratio,
                    confidence=(
                        ocr_result.average_confidence
                    ),
                )

                extracted_pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        original_text=text,
                        character_count=len(text),
                        word_count=count_words(text),
                        bengali_character_count=(
                            bengali_count
                        ),
                        bengali_ratio=round(
                            bengali_ratio,
                            4,
                        ),
                        replacement_character_count=(
                            text.count("\ufffd")
                        ),
                        image_count=len(
                            page.get_images(full=True)
                        ),
                        extraction_method=(
                            "tesseract_ben_eng"
                        ),
                        extraction_quality=quality,
                        ocr_average_confidence=(
                            ocr_result.average_confidence
                        ),
                        ocr_psm=psm,
                        ocr_lines=ocr_result.lines,
                        blocks=[],
                    )
                )

        return (
            extracted_pages,
            len(extracted_pages),
        )

    except PDFExtractionError:
        raise

    except Exception as exc:
        raise PDFExtractionError(
            f"PDF OCR failed: {exc}"
        ) from exc