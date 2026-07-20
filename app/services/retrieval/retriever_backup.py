from __future__ import annotations

import re

from app.core.config import Settings, get_settings
from app.schemas.retrieval import RetrievedChunk
from app.services.embeddings.jina_client import (
    JinaEmbeddingService,
    jina_embedding_service,
)
from app.services.retrieval.vector_store import (
    QdrantVectorStore,
    qdrant_vector_store,
)


class SemanticRetriever:
    def __init__(
        self,
        settings: Settings | None = None,
        embedding_service: JinaEmbeddingService | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = (
            embedding_service or jina_embedding_service
        )
        self.vector_store = vector_store or qdrant_vector_store

    @staticmethod
    def normalize_query(question: str) -> str:
        """
        Normalize spacing and a few common Banglish expressions.

        We preserve the original meaning and only convert aliases that are
        useful for this document.
        """
        normalized = re.sub(r"\s+", " ", question.strip())

        replacements = {
            r"\bonupom\b": "অনুপম",
            r"\banupom\b": "অনুপম",
            r"\banupam\b": "অনুপম",
            r"\bboyosh\b": "বয়স",
            r"\bage\b": "বয়স",
            r"\bkoto\b": "কত",
            r"\bkalyani\b": "কল্যাণী",
            r"\bshambhunath\b": "শম্ভুনাথ",
            r"\bshombhunath\b": "শম্ভুনাথ",
            r"\bmama\b": "মামা",
        }

        for pattern, replacement in replacements.items():
            normalized = re.sub(
                pattern,
                replacement,
                normalized,
                flags=re.IGNORECASE,
            )

        return normalized

    @staticmethod
    def remove_duplicates(
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        seen: set[str] = set()
        unique: list[RetrievedChunk] = []

        for chunk in chunks:
            if chunk.chunk_id in seen:
                continue

            seen.add(chunk.chunk_id)
            unique.append(chunk)

        return unique

    def retrieve(
        self,
        document_id: str,
        question: str,
    ) -> list[RetrievedChunk]:
        normalized_question = self.normalize_query(question)

        query_vector = self.embedding_service.embed_query(
            normalized_question
        )

        candidates = self.vector_store.search(
            query_vector=query_vector,
            document_id=document_id,
            limit=self.settings.retrieval_top_k,
            score_threshold=(
                self.settings.retrieval_score_threshold
            ),
        )

        candidates = self.remove_duplicates(candidates)

        return candidates[: self.settings.retrieval_final_k]


semantic_retriever = SemanticRetriever()