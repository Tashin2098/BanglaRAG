from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient, models

from app.core.config import Settings, get_settings
from app.schemas.retrieval import RetrievedChunk


class VectorStoreError(Exception):
    """Raised when vector database operations fail."""


class QdrantVectorStore:
    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        if self.settings.qdrant_mode == "local":
            storage_path = (
                self.settings.absolute_path(
                    self.settings.qdrant_storage_dir
                )
            )

            storage_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            self.client = QdrantClient(
                path=str(storage_path)
            )
        else:
            self.client = QdrantClient(
                url=self.settings.qdrant_url
            )

    def close(self) -> None:
        
        try:
            self.client.close()
        except Exception:
            pass

    @property
    def collection_name(self) -> str:
        return self.settings.qdrant_collection

    def collection_exists(self) -> bool:
        return self.client.collection_exists(
            collection_name=self.collection_name
        )

    def create_collection(
        self,
        recreate: bool = False,
    ) -> None:
        exists = self.collection_exists()

        if exists and recreate:
            self.client.delete_collection(
                collection_name=self.collection_name
            )
            exists = False

        if exists:
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=(
                    self.settings
                    .jina_embedding_dimension
                ),
                distance=models.Distance.COSINE,
            ),
        )

        # Payload indexes become more useful when the
        # collection grows or document filtering is used.
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="document_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="content_type",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            # Local mode may not need or support every
            # server-side indexing feature.
            pass

    def upsert_chunks(
        self,
        records: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        if len(records) != len(embeddings):
            raise VectorStoreError(
                "Chunk count and embedding count differ."
            )

        points: list[models.PointStruct] = []

        for record, embedding in zip(
            records,
            embeddings,
            strict=True,
        ):
            payload = {
                "chunk_id": record["chunk_id"],
                "document_id": (
                    record["document_id"]
                ),
                "text": record["text"],
                "normalized_text": (
                    record["normalized_text"]
                ),
                "page_start": record["page_start"],
                "page_end": record["page_end"],
                "source_pages": (
                    record["source_pages"]
                ),
                "content_type": (
                    record["content_type"]
                ),
                "section_title": (
                    record.get("section_title")
                ),
                "characters": (
                    record.get("characters", [])
                ),
                "keywords": (
                    record.get("keywords", [])
                ),
                "previous_chunk_id": (
                    record.get(
                        "previous_chunk_id"
                    )
                ),
                "next_chunk_id": (
                    record.get(
                        "next_chunk_id"
                    )
                ),
            }

            points.append(
                models.PointStruct(
                    id=record["chunk_id"],
                    vector=embedding,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        query_vector: list[float],
        document_id: str,
        limit: int,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id
                    ),
                )
            ]
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        results: list[RetrievedChunk] = []

        for point in response.points:
            payload = point.payload or {}

            results.append(
                RetrievedChunk(
                    chunk_id=str(
                        payload["chunk_id"]
                    ),
                    document_id=str(
                        payload["document_id"]
                    ),
                    text=str(payload["text"]),
                    page_start=int(
                        payload["page_start"]
                    ),
                    page_end=int(
                        payload["page_end"]
                    ),
                    source_pages=[
                        int(page)
                        for page in payload.get(
                            "source_pages",
                            [],
                        )
                    ],
                    content_type=str(
                        payload["content_type"]
                    ),
                    section_title=(
                        payload.get(
                            "section_title"
                        )
                    ),
                    characters=[
                        str(value)
                        for value in payload.get(
                            "characters",
                            [],
                        )
                    ],
                    keywords=[
                        str(value)
                        for value in payload.get(
                            "keywords",
                            [],
                        )
                    ],
                    score=float(point.score),
                    previous_chunk_id=(
                        payload.get(
                            "previous_chunk_id"
                        )
                    ),
                    next_chunk_id=(
                        payload.get(
                            "next_chunk_id"
                        )
                    ),
                )
            )

        return results


qdrant_vector_store = QdrantVectorStore()