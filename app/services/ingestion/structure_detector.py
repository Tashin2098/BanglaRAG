import re

from app.schemas.document import ContentType


def contains_any(
    text: str,
    phrases: tuple[str, ...],
) -> bool:
    lowered = text.casefold()

    return any(
        phrase.casefold() in lowered
        for phrase in phrases
    )


def count_mcq_options(text: str) -> int:
    patterns = (
        r"(?:^|\s)ক[).।]",
        r"(?:^|\s)খ[).।]",
        r"(?:^|\s)গ[).।]",
        r"(?:^|\s)ঘ[).।]",
    )

    return sum(
        1
        for pattern in patterns
        if re.search(pattern, text)
    )


def detect_content_type(
    page_number: int,
    text: str,
) -> tuple[ContentType, str | None]:
    compact = " ".join(text.split())

    if page_number == 1:
        return "cover", "অপরিচিতা"

    if contains_any(
        compact,
        (
            "শিখনফল",
            "প্রাক-মূল্যায়ন",
            "প্রাক-মূলযা",
        ),
    ):
        if count_mcq_options(compact) >= 3:
            return "mcq", "প্রাক-মূল্যায়ন"

        return (
            "learning_objectives",
            "শিখনফল",
        )

    if contains_any(
        compact,
        (
            "শব্দার্থ ও টীকা",
            "শব্দার্থ",
            "শব্দের অর্থ",
            "শব্দার্ব",
        ),
    ):
        return "vocabulary", "শব্দার্থ ও টীকা"

    if contains_any(
        compact,
        (
            "মূল গল্প",
            "মূল গদ্য",
            "মূল আকলাচয",
        ),
    ):
        return "story", "মূল গল্প"

    if count_mcq_options(compact) >= 3:
        return "mcq", "বহুনির্বাচনি প্রশ্ন"

    if re.search(
        r"\b(?:SL|Ans)\b",
        compact,
        flags=re.IGNORECASE,
    ):
        return "answer_key", "উত্তরমালা"

    # Story pages are dominant from roughly page 6 onward.
    # This is a document-specific fallback, not a universal rule.
    if page_number >= 6:
        return "story", "মূল গল্প"

    return "unknown", None