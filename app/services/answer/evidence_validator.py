from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.schemas.retrieval import RetrievedChunk


@dataclass
class EvidenceValidationResult:
    is_valid: bool
    confidence: str
    reason: str
    valid_chunks: list[RetrievedChunk]


class EvidenceValidator:
    def __init__(
        self,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()

    def validate(
        self,
        chunks: list[RetrievedChunk],
    ) -> EvidenceValidationResult:
        if not chunks:
            return EvidenceValidationResult(
                is_valid=False,
                confidence="none",
                reason="No chunks were retrieved.",
                valid_chunks=[],
            )

        valid_chunks = [
            chunk
            for chunk in chunks
            if (
                chunk.text.strip()
                and chunk.score
                >= self.settings.min_retrieval_score
            )
        ]

        if not valid_chunks:
            return EvidenceValidationResult(
                is_valid=False,
                confidence="low",
                reason=(
                    "Retrieved chunks were below the "
                    "minimum relevance threshold."
                ),
                valid_chunks=[],
            )

        top_score = valid_chunks[0].score

        if top_score >= 0.15:
            confidence = "high"
        elif top_score >= 0.06:
            confidence = "medium"
        else:
            confidence = "low"

        return EvidenceValidationResult(
            is_valid=True,
            confidence=confidence,
            reason="Relevant document evidence was found.",
            valid_chunks=valid_chunks,
        )


evidence_validator = EvidenceValidator()