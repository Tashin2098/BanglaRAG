from __future__ import annotations

import re
import unicodedata


class ContextCleaner:
    """
    Conservatively cleans OCR text before sending it to the LLM.

    This does not modify stored chunks or embeddings.
    It only cleans the retrieved text used in the prompt.
    """

    @staticmethod
    def normalize_unicode(text: str) -> str:
        return unicodedata.normalize(
            "NFC",
            text,
        )

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        text = re.sub(
            r"[ \t]+",
            " ",
            text,
        )

        text = re.sub(
            r"\n[ \t]+",
            "\n",
            text,
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text,
        )

        return text.strip()

    @staticmethod
    def remove_standalone_page_numbers(
        text: str,
    ) -> str:
        lines = text.splitlines()
        cleaned_lines: list[str] = []

        for line in lines:
            stripped = line.strip()

            # Remove lines containing only page numbers.
            if re.fullmatch(
                r"[০-৯0-9]{1,4}",
                stripped,
            ):
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    @staticmethod
    def looks_like_ocr_noise(line: str) -> bool:
        stripped = line.strip()

        if not stripped:
            return False

        # Keep meaningful longer Bengali lines.
        bengali_characters = re.findall(
            r"[\u0980-\u09ff]",
            stripped,
        )

        latin_characters = re.findall(
            r"[A-Za-z]",
            stripped,
        )

        # Remove short lines consisting primarily of random
        # uppercase OCR fragments.
        if (
            len(stripped) <= 25
            and len(latin_characters) >= 4
            and len(bengali_characters) <= 2
            and re.search(r"[A-Z]{3,}", stripped)
        ):
            return True

        # Remove symbol-heavy short OCR fragments.
        visible_characters = re.findall(
            r"[\w\u0980-\u09ff]",
            stripped,
        )

        if (
            len(stripped) <= 20
            and len(visible_characters) <= 2
        ):
            return True

        return False

    def remove_noise_lines(
        self,
        text: str,
    ) -> str:
        cleaned_lines: list[str] = []

        for line in text.splitlines():
            if self.looks_like_ocr_noise(line):
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines)

    @staticmethod
    def normalize_punctuation(text: str) -> str:
        text = re.sub(
            r"\.{4,}",
            "...",
            text,
        )

        text = re.sub(
            r"-{4,}",
            "—",
            text,
        )

        text = re.sub(
            r"[।]{2,}",
            "।",
            text,
        )

        return text

    def clean(self, text: str) -> str:
        if not text:
            return ""

        cleaned = self.normalize_unicode(text)
        cleaned = self.remove_standalone_page_numbers(
            cleaned
        )
        cleaned = self.remove_noise_lines(cleaned)
        cleaned = self.normalize_punctuation(
            cleaned
        )
        cleaned = self.normalize_whitespace(
            cleaned
        )

        return cleaned


context_cleaner = ContextCleaner()