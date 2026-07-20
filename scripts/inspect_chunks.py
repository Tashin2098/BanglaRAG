from app.core.config import get_settings
from app.repositories.document_repository import (
    JSONRepository,
)


def main() -> None:
    settings = get_settings()

    chunks_path = (
        settings.absolute_path(
            settings.chunks_dir
        )
        / settings.default_document_id
        / "chunks.json"
    )

    data = JSONRepository.load(
        chunks_path
    )

    if data is None:
        raise FileNotFoundError(
            "Chunks were not found. "
            "Run process_aparichita first."
        )

    chunks = data["chunks"]

    print(
        f"\nTotal chunks: {len(chunks)}"
    )

    for chunk in chunks:
        print("\n" + "=" * 80)
        print(
            f"Chunk ID: {chunk['chunk_id']}"
        )
        print(
            "Pages: "
            f"{chunk['page_start']}"
            f"-{chunk['page_end']}"
        )
        print(
            f"Type: {chunk['content_type']}"
        )
        print(
            f"Section: {chunk['section_title']}"
        )
        print(
            f"Characters: "
            f"{chunk['character_count']}"
        )
        print(
            f"Entities: {chunk['characters']}"
        )
        print(
            f"Topics: {chunk['keywords']}"
        )
        print("-" * 80)
        print(
            chunk["text"][:1200]
        )


if __name__ == "__main__":
    main()