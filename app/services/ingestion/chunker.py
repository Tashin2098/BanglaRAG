import re
from dataclasses import dataclass
from uuid import uuid4

from app.schemas.document import (
    ChunkRecord,
    NormalizedPage,
)
from app.services.ingestion.text_normalizer import (
    normalize_for_search,
)


KNOWN_CHARACTERS = {
    "অনুপম": (
        "অনুপম",
        "অনুপমের",
        "কথক",
    ),
    "মামা": (
        "মামা",
        "মামার",
    ),
    "কল্যাণী": (
        "কল্যাণী",
        "কল্যাণীর",
    ),
    "শম্ভুনাথবাবু": (
        "শম্ভুনাথবাবু",
        "শম্ভুনাথ",
        "শম্ভুবাবু",
    ),
    "হরিশ": (
        "হরিশ",
        "হরিশের",
    ),
    "বিনুদাদা": (
        "বিনুদাদা",
        "বিনুদা",
    ),
}


TOPIC_KEYWORDS = {
    "বয়স": (
        "বয়স",
        "সাতাশ",
        "পনেরো",
    ),
    "বিবাহ": (
        "বিবাহ",
        "বিয়ে",
        "লগ্ন",
        "বরযাত্রী",
    ),
    "পণ": (
        "পণ",
        "দেনাপাওনা",
        "গহনা",
        "যৌতুক",
    ),
    "আত্মমর্যাদা": (
        "অপমান",
        "আত্মমর্যাদা",
        "সম্মান",
    ),
    "চরিত্র": (
        "চরিত্র",
        "স্বভাব",
        "লোভ",
        "ভালো মানুষ",
    ),
    "শিক্ষা": (
        "শিক্ষা",
        "কলেজ",
        "পরীক্ষা",
        "এমএ",
    ),
}


@dataclass
class ChunkCandidate:
    page_start: int
    page_end: int
    content_type: str
    section_title: str | None
    text: str
    source_pages: list[int]


def split_paragraphs(text: str) -> list[str]:
    paragraphs = re.split(
        r"\n\s*\n+",
        text,
    )

    return [
        paragraph.strip()
        for paragraph in paragraphs
        if paragraph.strip()
    ]


def split_long_paragraph(
    paragraph: str,
    maximum_characters: int,
) -> list[str]:
    if len(paragraph) <= maximum_characters:
        return [paragraph]

    sentences = re.split(
        r"(?<=[।?!])\s+",
        paragraph,
    )

    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        candidate = (
            f"{current} {sentence}".strip()
        )

        if (
            current
            and len(candidate) > maximum_characters
        ):
            pieces.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        pieces.append(current)

    return pieces


def extract_characters(text: str) -> list[str]:
    found: list[str] = []

    for canonical_name, aliases in (
        KNOWN_CHARACTERS.items()
    ):
        if any(alias in text for alias in aliases):
            found.append(canonical_name)

    return found


def extract_keywords(text: str) -> list[str]:
    found: list[str] = []

    for topic, terms in TOPIC_KEYWORDS.items():
        if any(term in text for term in terms):
            found.append(topic)

    return found


def overlap_tail(
    text: str,
    overlap_characters: int,
) -> str:
    if overlap_characters <= 0:
        return ""

    if len(text) <= overlap_characters:
        return text

    tail = text[-overlap_characters:]

    first_space = tail.find(" ")

    if first_space != -1:
        tail = tail[first_space + 1 :]

    return tail.strip()


def chunk_narrative_pages(
    pages: list[NormalizedPage],
    target_characters: int,
    maximum_characters: int,
    overlap_characters: int,
) -> list[ChunkCandidate]:
    candidates: list[ChunkCandidate] = []

    current_parts: list[str] = []
    current_pages: list[int] = []
    current_type: str | None = None
    current_section: str | None = None

    def flush() -> None:
        nonlocal current_parts
        nonlocal current_pages
        nonlocal current_type
        nonlocal current_section

        combined = "\n\n".join(
            current_parts
        ).strip()

        if combined:
            candidates.append(
                ChunkCandidate(
                    page_start=min(current_pages),
                    page_end=max(current_pages),
                    content_type=(
                        current_type or "unknown"
                    ),
                    section_title=current_section,
                    text=combined,
                    source_pages=sorted(
                        set(current_pages)
                    ),
                )
            )

        previous_text = combined

        current_parts = []
        current_pages = []

        if previous_text and overlap_characters:
            overlap = overlap_tail(
                previous_text,
                overlap_characters,
            )

            if overlap:
                current_parts = [overlap]

    for page in pages:
        paragraphs = split_paragraphs(
            page.normalized_text
        )

        for paragraph in paragraphs:
            pieces = split_long_paragraph(
                paragraph=paragraph,
                maximum_characters=(
                    maximum_characters
                ),
            )

            for piece in pieces:
                content_type_changed = (
                    current_type is not None
                    and current_type
                    != page.content_type
                )

                section_changed = (
                    current_section is not None
                    and page.section_title
                    != current_section
                )

                if (
                    content_type_changed
                    or section_changed
                ):
                    flush()

                current_type = page.content_type
                current_section = page.section_title

                prospective_text = "\n\n".join(
                    [*current_parts, piece]
                )

                if (
                    current_parts
                    and len(prospective_text)
                    > maximum_characters
                ):
                    flush()

                    current_type = page.content_type
                    current_section = (
                        page.section_title
                    )

                current_parts.append(piece)
                current_pages.append(
                    page.page_number
                )

                current_length = len(
                    "\n\n".join(current_parts)
                )

                if current_length >= target_characters:
                    flush()

    flush()

    return candidates


def split_mcq_items(text: str) -> list[str]:
    pattern = re.compile(
        r"(?=^\s*[০-৯0-9]+[।.)]\s*)",
        flags=re.MULTILINE,
    )

    items = pattern.split(text)

    return [
        item.strip()
        for item in items
        if item.strip()
    ]

def chunk_structured_page(
    page: NormalizedPage,
    maximum_characters: int,
) -> list[ChunkCandidate]:
    if page.content_type == "mcq":
        units = split_mcq_items(
            page.normalized_text
        )
    else:
        units = split_paragraphs(
            page.normalized_text
        )

    groups: list[str] = []
    current: list[str] = []

    for unit in units:
        candidate = "\n\n".join(
            [*current, unit]
        )

        if (
            current
            and len(candidate)
            > maximum_characters
        ):
            groups.append(
                "\n\n".join(current)
            )
            current = [unit]
        else:
            current.append(unit)

    if current:
        groups.append(
            "\n\n".join(current)
        )

    return [
        ChunkCandidate(
            page_start=page.page_number,
            page_end=page.page_number,
            content_type=page.content_type,
            section_title=page.section_title,
            text=group,
            source_pages=[page.page_number],
        )
        for group in groups
        if group.strip()
    ]


def build_chunks(
    document_id: str,
    pages: list[NormalizedPage],
    target_characters: int,
    maximum_characters: int,
    overlap_characters: int,
) -> list[ChunkRecord]:
    candidates: list[ChunkCandidate] = []

    narrative_buffer: list[
        NormalizedPage
    ] = []

    structured_types = {
        "mcq",
        "answer_key",
        "vocabulary",
        "cover",
        "learning_objectives",
    }

    def flush_narrative() -> None:
        nonlocal narrative_buffer

        if not narrative_buffer:
            return

        candidates.extend(
            chunk_narrative_pages(
                pages=narrative_buffer,
                target_characters=(
                    target_characters
                ),
                maximum_characters=(
                    maximum_characters
                ),
                overlap_characters=(
                    overlap_characters
                ),
            )
        )

        narrative_buffer = []

    for page in pages:
        if page.content_type in structured_types:
            flush_narrative()

            candidates.extend(
                chunk_structured_page(
                    page=page,
                    maximum_characters=(
                        maximum_characters
                    ),
                )
            )
        else:
            narrative_buffer.append(page)

    flush_narrative()

    chunks: list[ChunkRecord] = []

    for candidate in candidates:
        chunk_id = str(uuid4())

        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                document_id=document_id,
                page_start=candidate.page_start,
                page_end=candidate.page_end,
                content_type=candidate.content_type,
                section_title=(
                    candidate.section_title
                ),
                text=candidate.text,
                normalized_text=(
                    normalize_for_search(
                        candidate.text
                    )
                ),
                character_count=len(
                    candidate.text
                ),
                source_pages=(
                    candidate.source_pages
                ),
                keywords=extract_keywords(
                    candidate.text
                ),
                characters=extract_characters(
                    candidate.text
                ),
            )
        )

    for index, chunk in enumerate(chunks):
        chunk.previous_chunk_id = (
            chunks[index - 1].chunk_id
            if index > 0
            else None
        )

        chunk.next_chunk_id = (
            chunks[index + 1].chunk_id
            if index < len(chunks) - 1
            else None
        )

    return chunks