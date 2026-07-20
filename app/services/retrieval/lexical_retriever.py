from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.core.config import Settings, get_settings


@dataclass
class LexicalSearchResult:
    chunk: dict
    score: float
    rank: int


def tokenize_bengali(text: str) -> list[str]:
    """
    Tokenize Bengali, English and numeric text for BM25.
    """
    normalized = text.casefold()

    tokens = re.findall(
        r"[\u0980-\u09ff]+|[a-z0-9]+",
        normalized,
    )

    return [
        token
        for token in tokens
        if token.strip()
    ]


class LexicalRetriever:
    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self._loaded_document_id: str | None = None
        self._chunks: list[dict] = []
        self._bm25: BM25Okapi | None = None

    def _resolve_chunks_path(
        self,
        document_id: str,
    ) -> Path:
        """
        Expected structure:
        data/chunks/<document_id>/chunks.json
        """
        chunks_root = self.settings.absolute_path(
            self.settings.chunks_dir
        )

        return (
            chunks_root
            / document_id
            / "chunks.json"
        )

    def _load_document(
        self,
        document_id: str,
    ) -> None:
        if (
            self._loaded_document_id == document_id
            and self._bm25 is not None
        ):
            return

        chunks_path = self._resolve_chunks_path(
            document_id
        )

        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file was not found: {chunks_path}"
            )

        with chunks_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            payload = json.load(file)

        if isinstance(payload, list):
            chunks = payload
        else:
            chunks = payload.get("chunks", [])

        if not chunks:
            raise RuntimeError(
                f"No chunks found for document: {document_id}"
            )

        tokenized_corpus = []

        for chunk in chunks:
            text = (
                chunk.get("normalized_text")
                or chunk.get("text")
                or ""
            )

            tokenized_corpus.append(
                tokenize_bengali(text)
            )

        self._loaded_document_id = document_id
        self._chunks = chunks
        self._bm25 = BM25Okapi(
            tokenized_corpus
        )

    def search(
        self,
        document_id: str,
        question: str,
        limit: int,
    ) -> list[LexicalSearchResult]:
        self._load_document(document_id)

        if self._bm25 is None:
            return []

        query_tokens = tokenize_bengali(question)

        if not query_tokens:
            return []

        scores = self._bm25.get_scores(
            query_tokens
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results: list[LexicalSearchResult] = []

        for index in ranked_indices:
            score = float(scores[index])

            if score <= 0:
                continue

            results.append(
                LexicalSearchResult(
                    chunk=self._chunks[index],
                    score=score,
                    rank=len(results) + 1,
                )
            )

            if len(results) >= limit:
                break

        return results


lexical_retriever = LexicalRetriever()