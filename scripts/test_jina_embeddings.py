from app.services.embeddings.jina_client import (
    jina_embedding_service,
)


def cosine_similarity(
    first: list[float],
    second: list[float],
) -> float:
    dot_product = sum(
        a * b
        for a, b in zip(first, second, strict=True)
    )

    first_norm = sum(
        value * value
        for value in first
    ) ** 0.5

    second_norm = sum(
        value * value
        for value in second
    ) ** 0.5

    if first_norm == 0 or second_norm == 0:
        return 0.0

    return dot_product / (
        first_norm * second_norm
    )


def main() -> None:
    question = "অনুপমের বয়স কত?"

    relevant_passage = (
        "আজ আমার বয়স সাতাশ মাত্র।"
    )

    unrelated_passage = (
        "শম্ভুনাথবাবু ছিলেন শান্ত ও আত্মমর্যাদাশীল।"
    )

    query_vector = (
        jina_embedding_service.embed_query(
            question
        )
    )

    passage_vectors = (
        jina_embedding_service.embed_documents(
            [
                relevant_passage,
                unrelated_passage,
            ]
        )
    )

    relevant_score = cosine_similarity(
        query_vector,
        passage_vectors[0],
    )

    unrelated_score = cosine_similarity(
        query_vector,
        passage_vectors[1],
    )

    print(
        f"Embedding dimension: "
        f"{len(query_vector)}"
    )

    print(
        f"Relevant passage score: "
        f"{relevant_score:.4f}"
    )

    print(
        f"Unrelated passage score: "
        f"{unrelated_score:.4f}"
    )

    if relevant_score <= unrelated_score:
        raise RuntimeError(
            "Embedding test failed: the relevant "
            "passage did not rank above the unrelated one."
        )

    print(
        "\nEmbedding test passed."
    )


if __name__ == "__main__":
    main()