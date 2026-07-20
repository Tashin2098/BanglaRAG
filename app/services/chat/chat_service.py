from __future__ import annotations

from app.core.config import Settings, get_settings
from app.schemas.chat import (
    ChatResponse,
    CitationResponse,
    RetrievalMetadata,
)
from app.services.answer.evidence_validator import (
    EvidenceValidator,
    evidence_validator,
)
from app.services.answer.groq_service import (
    GroqAnswerService,
    groq_answer_service,
)
from app.services.retrieval.context_builder import (
    ContextBuilder,
    context_builder,
)
from app.services.retrieval.retriever import (
    HybridRetriever,
    semantic_retriever,
)


class ChatService:
    def __init__(
        self,
        settings: Settings | None = None,
        retriever: HybridRetriever | None = None,
        validator: EvidenceValidator | None = None,
        builder: ContextBuilder | None = None,
        answer_service: GroqAnswerService | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.retriever = (
            retriever
            or semantic_retriever
        )

        self.validator = (
            validator
            or evidence_validator
        )

        self.builder = (
            builder
            or context_builder
        )

        self.answer_service = (
            answer_service
            or groq_answer_service
        )

    @staticmethod
    def build_citations(
        chunks,
    ) -> list[CitationResponse]:
        citations: list[CitationResponse] = []

        seen: set[
            tuple[int, int]
        ] = set()

        for chunk in chunks:
            page_key = (
                chunk.page_start,
                chunk.page_end,
            )

            if page_key in seen:
                continue

            seen.add(page_key)

            citations.append(
                CitationResponse(
                    chunk_id=str(chunk.chunk_id),
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    source_pages=chunk.source_pages,
                    score=float(chunk.score),
                    content_type=chunk.content_type,
                )
            )

        return citations

    def answer(
        self,
        document_id: str,
        question: str,
    ) -> ChatResponse:
        normalized_question = (
            self.retriever.normalize_query(
                question
            )
        )

        retrieved_chunks = self.retriever.retrieve(
            document_id=document_id,
            question=question,
        )

        validation = self.validator.validate(
            retrieved_chunks
        )

        if not validation.is_valid:
            return ChatResponse(
                answer=(
                    "প্রদত্ত নথিতে এই প্রশ্নের "
                    "নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
                ),
                document_id=document_id,
                question=question,
                model=self.settings.groq_model,
                citations=[],
                retrieval=RetrievalMetadata(
                    normalized_question=(
                        normalized_question
                    ),
                    retrieved_chunk_count=0,
                    context_character_count=0,
                    confidence=validation.confidence,
                ),
            )

        built_context = self.builder.build(
            validation.valid_chunks
        )

        if not built_context.text:
            return ChatResponse(
                answer=(
                    "প্রদত্ত নথিতে এই প্রশ্নের "
                    "নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
                ),
                document_id=document_id,
                question=question,
                model=self.settings.groq_model,
                citations=[],
                retrieval=RetrievalMetadata(
                    normalized_question=(
                        normalized_question
                    ),
                    retrieved_chunk_count=0,
                    context_character_count=0,
                    confidence="low",
                ),
            )

        answer = self.answer_service.generate_answer(
            question=normalized_question,
            context=built_context.text,
        )

        citations = self.build_citations(
            built_context.used_chunks
        )

        return ChatResponse(
            answer=answer,
            document_id=document_id,
            question=question,
            model=self.settings.groq_model,
            citations=citations,
            retrieval=RetrievalMetadata(
                normalized_question=(
                    normalized_question
                ),
                retrieved_chunk_count=len(
                    built_context.used_chunks
                ),
                context_character_count=(
                    built_context.character_count
                ),
                confidence=validation.confidence,
            ),
        )


chat_service = ChatService()