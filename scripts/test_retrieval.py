from app.core.config import get_settings
from app.services.retrieval.retriever import (
    semantic_retriever,
)
from app.services.retrieval.vector_store import (
    qdrant_vector_store,
)


TEST_QUESTIONS = [
    "অনুপমের বয়স কত?",
    "গল্পের কথকের বয়স কত বছর?",
    "onupom er boyosh koto?",
    "অনুপমের আসল অভিভাবক কে?",
    "শম্ভুনাথবাবু কেন বিয়ে ভেঙে দেন?",
    "কষ্টিপাথর শব্দের অর্থ কী?",
]


def print_result(
    rank: int,
    result,
) -> None:
    print(f"\nRank: {rank}")
    print(f"Score: {result.score:.4f}")
    print(f"Pages: {result.source_pages}")
    print(f"Type: {result.content_type}")
    print(f"Section: {result.section_title}")
    print(f"Characters: {result.characters}")
    print(f"Keywords: {result.keywords}")
    print("-" * 70)
    print(result.text[:1200])


def main() -> None:
    settings = get_settings()

    for question in TEST_QUESTIONS:
        print("\n" + "=" * 90)
        print(f"QUESTION: {question}")
        print("=" * 90)

        results = semantic_retriever.retrieve(
            document_id=settings.default_document_id,
            question=question,
        )

        if not results:
            print("No matching chunks were found.")
            continue

        for rank, result in enumerate(results, start=1):
            print_result(rank, result)


if __name__ == "__main__":
    try:
        main()
    finally:
        qdrant_vector_store.close()