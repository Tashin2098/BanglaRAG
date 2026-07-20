from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.schemas.retrieval import RetrievedChunk
from app.services.retrieval.context_cleaner import (
    ContextCleaner,
    context_cleaner,
)


@dataclass
class BuiltContext:
    """
    Represents the final context sent to the language model.

    Attributes:
        text:
            The complete formatted context.

        used_chunks:
            Only the retrieved chunks that were actually included
            in the final context.

        character_count:
            Total number of characters in the final context.
    """

    text: str
    used_chunks: list[RetrievedChunk]
    character_count: int


class ContextBuilder:
    """
    Builds a clean and size-limited context from retrieved chunks.

    The builder:

    1. Preserves the retriever's ranking order.
    2. Cleans OCR text before adding it to the prompt.
    3. Limits the number of chunks.
    4. Limits the total number of context characters.
    5. Tracks which chunks were actually used.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        cleaner: ContextCleaner | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.cleaner = cleaner or context_cleaner

    @staticmethod
    def page_label(
        chunk: RetrievedChunk,
    ) -> str:
        """
        Returns a readable page label.

        Examples:
            Page 6:
                "6"

            Pages 17 to 18:
                "17-18"
        """

        if chunk.page_start == chunk.page_end:
            return str(chunk.page_start)

        return (
            f"{chunk.page_start}-"
            f"{chunk.page_end}"
        )

    @staticmethod
    def build_section(
        index: int,
        chunk: RetrievedChunk,
        cleaned_text: str,
    ) -> str:
        """
        Formats one retrieved chunk as a prompt section.
        """

        page_label = ContextBuilder.page_label(
            chunk
        )

        content_type = (
            chunk.content_type
            if chunk.content_type
            else "unknown"
        )

        return (
            f"[উৎস {index}]\n"
            f"পৃষ্ঠা: {page_label}\n"
            f"প্রাসঙ্গিকতা: {float(chunk.score):.6f}\n"
            f"ধরন: {content_type}\n"
            f"পাঠ্য:\n"
            f"{cleaned_text}"
        )

    def build(
        self,
        chunks: list[RetrievedChunk],
    ) -> BuiltContext:
        """
        Builds the final context from retrieved chunks.

        The chunks are processed in their existing order.
        No additional sorting is performed here.
        """

        if not chunks:
            return BuiltContext(
                text="",
                used_chunks=[],
                character_count=0,
            )

        sections: list[str] = []
        used_chunks: list[RetrievedChunk] = []

        current_length = 0

        maximum_chunks = max(
            1,
            self.settings.context_max_chunks,
        )

        maximum_characters = max(
            1,
            self.settings.context_max_chars,
        )

        for index, chunk in enumerate(
            chunks[:maximum_chunks],
            start=1,
        ):
            raw_text = chunk.text or ""

            cleaned_text = self.cleaner.clean(
                raw_text
            )

            if not cleaned_text.strip():
                continue

            section = self.build_section(
                index=index,
                chunk=chunk,
                cleaned_text=cleaned_text,
            )

            separator_length = (
                2 if sections else 0
            )

            projected_length = (
                current_length
                + separator_length
                + len(section)
            )

            if projected_length <= maximum_characters:
                sections.append(section)
                used_chunks.append(chunk)
                current_length = projected_length
                continue

            remaining_characters = (
                maximum_characters
                - current_length
                - separator_length
            )

            if remaining_characters < 300:
                break

            truncated_section = section[
                :remaining_characters
            ].rstrip()

            if not truncated_section:
                break

            sections.append(
                truncated_section
            )

            used_chunks.append(chunk)

            current_length += (
                separator_length
                + len(truncated_section)
            )

            break

        context_text = "\n\n".join(
            sections
        )

        return BuiltContext(
            text=context_text,
            used_chunks=used_chunks,
            character_count=len(context_text),
        )


context_builder = ContextBuilder()