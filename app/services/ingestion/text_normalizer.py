import re
import unicodedata


BENGALI_DIGIT_TO_ENGLISH = str.maketrans(
    {
        "০": "0",
        "১": "1",
        "২": "2",
        "৩": "3",
        "৪": "4",
        "৫": "5",
        "৬": "6",
        "৭": "7",
        "৮": "8",
        "৯": "9",
    }
)


COMMON_CHARACTER_FIXES = {
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    "৷": "।",
    "�": "",
}


def remove_invisible_characters(text: str) -> str:
    for source, replacement in (
        COMMON_CHARACTER_FIXES.items()
    ):
        text = text.replace(source, replacement)

    return text


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def join_broken_lines(text: str) -> str:
    raw_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    paragraphs: list[str] = []
    current: list[str] = []

    sentence_endings = (
        "।",
        "?",
        "!",
        "ঃ",
        ":",
    )

    heading_patterns = (
        "মূল গল্প",
        "শব্দার্থ",
        "শিখনফল",
        "প্রাক-মূল্যায়ন",
        "প্রশ্ন",
        "উত্তর",
    )

    for line in raw_lines:
        is_heading = (
            len(line) < 80
            and any(
                phrase in line
                for phrase in heading_patterns
            )
        )

        is_mcq_start = bool(
            re.match(
                r"^\s*[০-৯0-9]+[।.)]\s*",
                line,
            )
        )

        if is_heading or is_mcq_start:
            if current:
                paragraphs.append(
                    " ".join(current)
                )
                current = []

            paragraphs.append(line)
            continue

        current.append(line)

        if line.endswith(sentence_endings):
            paragraphs.append(
                " ".join(current)
            )
            current = []

    if current:
        paragraphs.append(
            " ".join(current)
        )

    return "\n\n".join(paragraphs)


def remove_repeated_spacing(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_punctuation_spacing(text: str) -> str:
    text = re.sub(
        r"\s+([।?!,:;])",
        r"\1",
        text,
    )

    text = re.sub(
        r"([।?!,:;])(?=[^\s\n])",
        r"\1 ",
        text,
    )

    return text


def normalize_for_storage(text: str) -> str:
    text = normalize_unicode(text)
    text = remove_invisible_characters(text)
    text = join_broken_lines(text)
    text = remove_repeated_spacing(text)
    text = normalize_punctuation_spacing(text)

    return text.strip()


def normalize_for_search(text: str) -> str:
    text = normalize_for_storage(text)
    text = text.translate(
        BENGALI_DIGIT_TO_ENGLISH
    )
    text = text.casefold()

    text = re.sub(
        r"[\"'“”‘’()\[\]{}<>]",
        " ",
        text,
    )

    text = re.sub(
        r"[।?!,:;]+",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()