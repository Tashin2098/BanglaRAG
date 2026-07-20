from __future__ import annotations

from typing import Literal

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import Settings, get_settings


EmbeddingInputType = Literal["document", "query"]


class EmbeddingError(Exception):
    """Raised when hosted embedding generation fails."""


class JinaEmbeddingService:
    API_URL = "https://api.jina.ai/v1/embeddings"

    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()

    def _prepare_text(
        self,
        text: str,
        input_type: EmbeddingInputType,
    ) -> str:
        """
        Clean and prepare text before sending it to Jina.

        Query and document prefixes help the embedding model distinguish
        between search questions and searchable passages.
        """
        cleaned_text = " ".join(text.split())

        if not cleaned_text:
            raise ValueError(
                "Embedding input cannot be empty."
            )

        if input_type == "query":
            return f"Query: {cleaned_text}"

        return f"Document: {cleaned_text}"

    def _get_task(
        self,
        input_type: EmbeddingInputType,
    ) -> str:
        """
        Map the internal input type to Jina's required task value.
        """
        if input_type == "query":
            return "retrieval.query"

        return "retrieval.passage"

    def _build_headers(self) -> dict[str, str]:
        return {
            "Authorization": (
                f"Bearer {self.settings.jina_api_key}"
            ),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _build_payload(
        self,
        prepared_inputs: list[str],
        input_type: EmbeddingInputType,
    ) -> dict:
        return {
            "model": (
                self.settings.jina_embedding_model
            ),
            "input": prepared_inputs,
            "task": self._get_task(input_type),
            "dimensions": (
                self.settings.jina_embedding_dimension
            ),
            "normalized": True,
            "embedding_type": "float",
        }

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(
            multiplier=1,
            min=2,
            max=12,
        ),
        retry=retry_if_exception_type(
            (
                httpx.HTTPError,
                EmbeddingError,
            )
        ),
        reraise=True,
    )
    def embed(
        self,
        texts: list[str],
        input_type: EmbeddingInputType,
    ) -> list[list[float]]:
        """
        Generate embeddings for one or more texts.

        Use input_type="query" for user questions.
        Use input_type="document" for PDF chunks.
        """
        if not texts:
            return []

        prepared_inputs = [
            self._prepare_text(
                text=text,
                input_type=input_type,
            )
            for text in texts
        ]

        headers = self._build_headers()

        payload = self._build_payload(
            prepared_inputs=prepared_inputs,
            input_type=input_type,
        )

        try:
            with httpx.Client(
                timeout=httpx.Timeout(
                    timeout=90.0,
                    connect=20.0,
                )
            ) as client:
                response = client.post(
                    self.API_URL,
                    headers=headers,
                    json=payload,
                )

                response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            response_text = exc.response.text[:2000]

            raise EmbeddingError(
                "Jina embedding request failed with "
                f"HTTP {exc.response.status_code}: "
                f"{response_text}"
            ) from exc

        except httpx.TimeoutException as exc:
            raise EmbeddingError(
                "The Jina embedding request timed out."
            ) from exc

        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"Unable to contact the Jina API: {exc}"
            ) from exc

        try:
            response_data = response.json()
        except ValueError as exc:
            raise EmbeddingError(
                "Jina returned an invalid JSON response."
            ) from exc

        embedding_records = response_data.get("data")

        if not isinstance(embedding_records, list):
            raise EmbeddingError(
                "Jina response did not contain a valid "
                "'data' list."
            )

        ordered_records = sorted(
            embedding_records,
            key=lambda record: int(
                record.get("index", 0)
            ),
        )

        embeddings: list[list[float]] = []

        for record in ordered_records:
            embedding = record.get("embedding")

            if not isinstance(embedding, list):
                raise EmbeddingError(
                    "A Jina embedding record did not "
                    "contain a valid embedding."
                )

            embeddings.append(
                [float(value) for value in embedding]
            )

        if len(embeddings) != len(texts):
            raise EmbeddingError(
                "Embedding count does not match input count. "
                f"Expected {len(texts)}, received "
                f"{len(embeddings)}."
            )

        expected_dimension = (
            self.settings.jina_embedding_dimension
        )

        for index, embedding in enumerate(
            embeddings
        ):
            if len(embedding) != expected_dimension:
                raise EmbeddingError(
                    "Unexpected embedding dimension for "
                    f"item {index}. Expected "
                    f"{expected_dimension}, received "
                    f"{len(embedding)}."
                )

        return embeddings

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate passage embeddings for PDF chunks.
        """
        return self.embed(
            texts=texts,
            input_type="document",
        )

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """
        Generate a query embedding for one user question.
        """
        embeddings = self.embed(
            texts=[text],
            input_type="query",
        )

        if not embeddings:
            raise EmbeddingError(
                "Query embedding was empty."
            )

        return embeddings[0]


jina_embedding_service = JinaEmbeddingService()