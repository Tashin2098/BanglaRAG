from app.core.config import get_settings
from app.repositories.document_repository import (
    JSONRepository,
)
from app.services.embeddings.jina_client import (
    jina_embedding_service,
)
from app.services.retrieval.vector_store import (
    qdrant_vector_store,
)


def batch_items(
    items: list[dict],
    batch_size: int,
) -> list[list[dict]]:
    return [
        items[index : index + batch_size]
        for index in range(
            0,
            len(items),
            batch_size,
        )
    ]


def main() -> None:
    settings = get_settings()

    chunks_path = (
        settings.absolute_path(
            settings.chunks_dir
        )
        / settings.default_document_id
        / "chunks.json"
    )

    data = JSONRepository.load(chunks_path)

    if data is None:
        raise FileNotFoundError(
            "Chunk data was not found. Run:\n"
            "python -m scripts.process_aparichita"
        )

    chunks: list[dict] = data["chunks"]

    if not chunks:
        raise RuntimeError(
            "No chunks are available for indexing."
        )

    print(
        f"Preparing collection: "
        f"{settings.qdrant_collection}"
    )

    qdrant_vector_store.create_collection(
        recreate=True
    )

    batches = batch_items(
        items=chunks,
        batch_size=(
            settings.jina_embedding_batch_size
        ),
    )

    indexed_count = 0

    for batch_number, batch in enumerate(
        batches,
        start=1,
    ):
        texts = [
            chunk["text"]
            for chunk in batch
        ]

        print(
            f"Embedding batch {batch_number}/"
            f"{len(batches)} "
            f"({len(batch)} chunks)"
        )

        embeddings = (
            jina_embedding_service
            .embed_documents(texts)
        )

        qdrant_vector_store.upsert_chunks(
            records=batch,
            embeddings=embeddings,
        )

        indexed_count += len(batch)

    print(
        f"\nIndexing completed."
    )
    print(
        f"Chunks indexed: {indexed_count}"
    )
    print(
        "Qdrant storage: "
        f"{settings.absolute_path(
            settings.qdrant_storage_dir
        )}"
    )


if __name__ == "__main__":
    try:
        main()
    finally:
        qdrant_vector_store.close()