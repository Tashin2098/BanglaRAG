from __future__ import annotations

from app.core.config import Settings, get_settings
from app.schemas.retrieval import RetrievedChunk


class ContextBuilder:
    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()

    def build(
        self,
        chunks: list[RetrievedChunk],
    ) -> str:
        sections: list[str] = []
        current_length = 0

        for index, chunk in enumerate(
            chunks,
            start=1,
        ):
            if chunk.page_start == chunk.page_end:
                page_label = str(
                    chunk.page_start
                )
            else:
                page_label = (
                    f"{chunk.page_start}-"
                    f"{chunk.page_end}"
                )

            section = (
                f"[উৎস {index} | পৃষ্ঠা {page_label} "
                f"| প্রাসঙ্গিকতা {chunk.score:.6f}]\n"
                f"{chunk.text.strip()}"
            )

            projected_length = (
                current_length
                + len(section)
                + 2
            )

            if (
                projected_length
                > self.settings.context_max_chars
            ):
                break

            sections.append(section)
            current_length = projected_length

        return "\n\n".join(sections)


context_builder = ContextBuilder()