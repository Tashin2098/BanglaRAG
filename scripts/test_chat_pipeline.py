from __future__ import annotations

import json

from app.services.chat.chat_service import (
    chat_service,
)
from app.services.retrieval.vector_store import (
    qdrant_vector_store,
)


TEST_QUESTIONS = [
    "অনুপমের বয়স কত?",
    "গল্পের কথকের বয়স কত বছর?",
    "onupom er boyosh koto?",
    "বিবাহের সময় অনুপমের বয়স কত ছিল?",
]


def main() -> None:
    for question in TEST_QUESTIONS:
        print("\n" + "=" * 90)
        print(f"QUESTION: {question}")
        print("=" * 90)

        result = chat_service.answer(
            document_id="aparichita",
            question=question,
        )

        print(
            json.dumps(
                result.model_dump(),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    try:
        main()
    finally:
        close_method = getattr(
            qdrant_vector_store,
            "close",
            None,
        )

        if callable(close_method):
            close_method()