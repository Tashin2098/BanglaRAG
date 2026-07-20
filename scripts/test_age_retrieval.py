from app.services.retrieval.retriever import (
    semantic_retriever,
)
from app.services.retrieval.vector_store import (
    qdrant_vector_store,
)


QUESTIONS = [
    "অনুপমের বয়স কত?",
    "গল্পের কথকের বয়স কত বছর?",
    "onupom er boyosh koto?",
    "বিবাহের সময় অনুপমের বয়স কত ছিল?",
]


def main() -> None:
    for question in QUESTIONS:
        print("\n" + "=" * 90)
        print(f"QUESTION: {question}")
        print("=" * 90)

        results = semantic_retriever.retrieve(
            document_id="aparichita",
            question=question,
        )

        for rank, chunk in enumerate(
            results,
            start=1,
        ):
            print(f"\nRank: {rank}")
            print(f"Score: {chunk.score}")
            print(
                f"Pages: {chunk.source_pages}"
            )
            print(
                f"Type: {chunk.content_type}"
            )
            print("-" * 70)
            print(chunk.text[:1200])

            if (
                rank == 1
                and chunk.page_start == 6
            ):
                print(
                    "\n✅ Correct story passage "
                    "ranked first."
                )

        top_pages = {
            page
            for chunk in results[:3]
            for page in chunk.source_pages
        }

        normalized_question = (
            semantic_retriever.normalize_query(
                question
            )
        )

        question_type = (
            semantic_retriever.age_question_type(
                normalized_question
            )
        )

        if question_type == "wedding_age":
            expected_pages = {17, 18}
            expected_answer = "তেইশ"

        else:
            expected_pages = {6, 17, 18}
            expected_answer = "সাতাশ"

        if top_pages.intersection(expected_pages):
            print(
                f"\n✅ Correct evidence is in the "
                f"top three. Expected answer: "
                f"{expected_answer}"
            )
        else:
            print(
                f"\n❌ Correct evidence is missing "
                f"from the top three. Expected "
                f"pages: {sorted(expected_pages)}"
            )


if __name__ == "__main__":
    try:
        main()
    finally:
        qdrant_vector_store.close()