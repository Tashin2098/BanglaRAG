from __future__ import annotations
import os


from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract
from PIL import Image
from pytesseract import Output

from app.core.config import Settings
from app.schemas.document import OCRLine, OCRPageResult


class OCRError(Exception):
    """Raised when OCR processing fails."""


@dataclass(frozen=True)
class PreprocessedImage:
    image: Image.Image
    method: str


class TesseractOCRService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        pytesseract.pytesseract.tesseract_cmd = str(
            settings.tesseract_cmd
        )

        # Tell Tesseract exactly where its language files are.
        os.environ["TESSDATA_PREFIX"] = str(
            settings.tessdata_dir.resolve()
        )

    def verify_installation(self) -> list[str]:
        try:
            languages = pytesseract.get_languages(
                config=""
            )
        except Exception as exc:
            raise OCRError(
                f"Unable to access Tesseract: {exc}"
            ) from exc

        required_languages = {
            language.strip()
            for language in self.settings.ocr_languages.split("+")
            if language.strip()
        }

        missing = required_languages - set(languages)

        if missing:
            raise OCRError(
                "Missing OCR languages: "
                + ", ".join(sorted(missing))
            )

        return languages

    @staticmethod
    def preprocess(
        image: Image.Image,
    ) -> PreprocessedImage:
        rgb = np.array(image.convert("RGB"))

        grayscale = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2GRAY,
        )

        # Light denoising preserves Bengali vowel signs and conjuncts
        # better than aggressive noise removal.
        denoised = cv2.fastNlMeansDenoising(
            grayscale,
            None,
            h=7,
            templateWindowSize=7,
            searchWindowSize=21,
        )

        # Increase local contrast without destroying thin glyph strokes.
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        enhanced = clahe.apply(denoised)

        # Otsu threshold works well for clean textbook pages.
        _, thresholded = cv2.threshold(
            enhanced,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        return PreprocessedImage(
            image=Image.fromarray(thresholded),
            method="grayscale+denoise+clahe+otsu",
        )

    def _build_config(self, psm: int) -> str:
        return (
            f"--oem 1 "
            f"--psm {psm} "
            "-c preserve_interword_spaces=1"
        )

    def recognize(
        self,
        image: Image.Image,
        psm: int,
    ) -> OCRPageResult:
        prepared = (
            self.preprocess(image).image
            if self.settings.ocr_preprocess
            else image
        )

        config = self._build_config(psm)

        try:
            data = pytesseract.image_to_data(
                prepared,
                lang=self.settings.ocr_languages,
                config=config,
                output_type=Output.DICT,
            )
        except Exception as exc:
            raise OCRError(
                f"Tesseract recognition failed: {exc}"
            ) from exc

        grouped_lines: dict[
            tuple[int, int, int],
            list[tuple[int, str, float, int, int, int, int]],
        ] = {}

        total_items = len(data["text"])

        for index in range(total_items):
            text = str(data["text"][index]).strip()

            try:
                confidence = float(data["conf"][index])
            except (TypeError, ValueError):
                confidence = -1.0

            if not text or confidence < 0:
                continue

            block_number = int(data["block_num"][index])
            paragraph_number = int(data["par_num"][index])
            line_number = int(data["line_num"][index])

            key = (
                block_number,
                paragraph_number,
                line_number,
            )

            grouped_lines.setdefault(key, []).append(
                (
                    int(data["left"][index]),
                    text,
                    confidence,
                    int(data["top"][index]),
                    int(data["width"][index]),
                    int(data["height"][index]),
                    index,
                )
            )

        lines: list[OCRLine] = []

        for (
            block_number,
            paragraph_number,
            line_number,
        ), words in grouped_lines.items():
            words.sort(key=lambda item: item[0])

            line_text = " ".join(
                word[1] for word in words
            ).strip()

            confidences = [
                word[2]
                for word in words
                if word[2] >= 0
            ]

            average_confidence = (
                sum(confidences) / len(confidences)
                if confidences
                else 0.0
            )

            x = min(word[0] for word in words)
            y = min(word[3] for word in words)

            right = max(
                word[0] + word[4]
                for word in words
            )
            bottom = max(
                word[3] + word[5]
                for word in words
            )

            lines.append(
                OCRLine(
                    text=line_text,
                    confidence=round(
                        average_confidence,
                        2,
                    ),
                    x=x,
                    y=y,
                    width=right - x,
                    height=bottom - y,
                    block_number=block_number,
                    paragraph_number=paragraph_number,
                    line_number=line_number,
                )
            )

        lines.sort(
            key=lambda line: (
                line.y,
                line.x,
            )
        )

        accepted_lines = [
            line
            for line in lines
            if line.confidence
            >= self.settings.ocr_min_confidence
        ]

        text = "\n".join(
            line.text
            for line in accepted_lines
        ).strip()

        confidence_values = [
            line.confidence
            for line in accepted_lines
        ]

        overall_confidence = (
            sum(confidence_values)
            / len(confidence_values)
            if confidence_values
            else 0.0
        )

        return OCRPageResult(
            text=text,
            lines=accepted_lines,
            average_confidence=round(
                overall_confidence,
                2,
            ),
            psm=psm,
        )