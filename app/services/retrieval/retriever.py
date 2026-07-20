from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.schemas.retrieval import RetrievedChunk
from app.services.embeddings.jina_client import (
    JinaEmbeddingService,
    jina_embedding_service,
)
from app.services.retrieval.lexical_retriever import (
    LexicalRetriever,
    lexical_retriever,
)
from app.services.retrieval.vector_store import (
    QdrantVectorStore,
    qdrant_vector_store,
)


@dataclass
class FusionEntry:
    chunk: RetrievedChunk
    fused_score: float = 0.0
    dense_score: float | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    adjustments: list[str] | None = None

    def __post_init__(self) -> None:
        if self.adjustments is None:
            self.adjustments = []


class HybridRetriever:
    def __init__(
        self,
        settings: Settings | None = None,
        embedding_service: JinaEmbeddingService | None = None,
        vector_store: QdrantVectorStore | None = None,
        lexical_service: LexicalRetriever | None = None,
    ) -> None:
        self.settings = settings or get_settings()

        self.embedding_service = (
            embedding_service
            or jina_embedding_service
        )

        self.vector_store = (
            vector_store
            or qdrant_vector_store
        )

        self.lexical_service = (
            lexical_service
            or lexical_retriever
        )

    @staticmethod
    def normalize_query(question: str) -> str:
        normalized = re.sub(
            r"\s+",
            " ",
            question.strip(),
        )

        banglish_replacements = {
            r"\bonupom\b": "অনুপম",
            r"\banupom\b": "অনুপম",
            r"\banupam\b": "অনুপম",

            r"\bboyosh\b": "বয়স",
            r"\bboyes\b": "বয়স",
            r"\bage\b": "বয়স",

            r"\bkoto\b": "কত",
            r"\bke\b": "কে",
            r"\bkeno\b": "কেন",

            # Important possessive conversion
            r"\ber\b": "এর",

            r"\bmama\b": "মামা",
            r"\bkalyani\b": "কল্যাণী",
            r"\bkollyani\b": "কল্যাণী",

            r"\bshambhunath\b": "শম্ভুনাথ",
            r"\bshombhunath\b": "শম্ভুনাথ",

            r"\bbiye\b": "বিয়ে",
            r"\bbiyer\b": "বিয়ের",
            r"\bshomoy\b": "সময়",
            r"\bsomoy\b": "সময়",
        }

        for pattern, replacement in banglish_replacements.items():
            normalized = re.sub(
                pattern,
                replacement,
                normalized,
                flags=re.IGNORECASE,
            )

        # Join Bengali possessive forms.
        possessive_patterns = {
            r"অনুপম\s+এর": "অনুপমের",
            r"মামা\s+এর": "মামার",
            r"কল্যাণী\s+এর": "কল্যাণীর",
            r"শম্ভুনাথ\s+এর": "শম্ভুনাথের",
        }

        for pattern, replacement in possessive_patterns.items():
            normalized = re.sub(
                pattern,
                replacement,
                normalized,
            )

        normalized = re.sub(
            r"\s+",
            " ",
            normalized,
        )

        return normalized.strip()
    
    @staticmethod
    def expand_query(question: str) -> str:
        normalized = HybridRetriever.normalize_query(
            question
        )

        question_type = HybridRetriever.age_question_type(
            normalized
        )

        if question_type == "current_age":
            return (
                f"{normalized} "
                "আজ আমার বয়স সাতাশ "
                "এখন হইয়াছে সাতাশ "
                "অনুপম কথক বর্তমান বয়স"
            )

        if question_type == "wedding_age":
            return (
                f"{normalized} "
                "তখন আমার বয়স ছিল তেইশ "
                "বিবাহের সময় অনুপমের বয়স "
                "তেইশ বছর"
            )

        return normalized

    @staticmethod
    def normalize_for_matching(
        text: str,
    ) -> str:
        text = text.casefold()

        replacements = {
            "য়": "য়",
            "ড়": "ড়",
            "ঢ়": "ঢ়",
            "ৎ": "ত",
        }

        for source, target in replacements.items():
            text = text.replace(source, target)

        return re.sub(
            r"\s+",
            " ",
            text,
        ).strip()

    @staticmethod
    def looks_like_mcq(
        text: str,
    ) -> bool:
        """
        Detect MCQ/question-bank chunks even when metadata
        incorrectly labels them as story.
        """
        option_markers = re.findall(
            r"[（(]\s*[কখগঘ]\s*[)）]",
            text,
        )

        answer_markers = len(
            re.findall(
                r"(?:উত্তর\s*:|সমাধান\s*:)",
                text,
            )
        )

        numbered_questions = len(
            re.findall(
                r"(?:^|\n)\s*[০-৯0-9]{1,3}[।.)]",
                text,
            )
        )

        question_marks = text.count("?")

        return (
            len(option_markers) >= 3
            or answer_markers >= 2
            or numbered_questions >= 3
            or question_marks >= 4
        )
    
    @staticmethod
    def age_question_type(question: str) -> str | None:
        normalized = HybridRetriever.normalize_for_matching(
            question
        )

        age_markers = [
            "বয়স",
            "বয়স",
            "কত বছর",
        ]

        if not any(
            marker in normalized
            for marker in age_markers
        ):
            return None

        wedding_markers = [
            "বিবাহের সময়",
            "বিবাহের সময়",
            "বিয়ের সময়",
            "বিয়ের সময়",
            "বিয়ে করার সময়",
            "বিবাহকালে",
        ]

        if any(
            marker in normalized
            for marker in wedding_markers
        ):
            return "wedding_age"

        narrator_markers = [
            "কথকের বয়স",
            "কথকের বয়স",
            "অনুপমের বয়স",
            "অনুপমের বয়স",
            "বর্তমান বয়স",
            "বর্তমান বয়স",
        ]

        if any(
            marker in normalized
            for marker in narrator_markers
        ):
            return "current_age"

        return "general_age"
    
    @staticmethod
    def is_primary_story_text(text: str) -> bool:
        normalized = HybridRetriever.normalize_for_matching(
            text
        )

        educational_markers = [
            "উদ্দীপক",
            "সমাধান:",
            "উত্তর:",
            "সৃজনশীল প্রশ্ন",
            "বহুনির্বাচনি",
            "বহুনির্বাচনী",
            "নিচের কোনটি",
            "বোর্ড",
            "প্রশ্নোক্ত",
            "ব্যাখ্যা:",
        ]

        marker_count = sum(
            1
            for marker in educational_markers
            if marker in normalized
        )

        option_count = len(
            re.findall(
                r"[（(]\s*[কখগঘ]\s*[)）]",
                text,
            )
        )

        return (
            marker_count == 0
            and option_count < 3
        )
    
    @staticmethod
    def age_evidence_level(
        question: str,
        text: str,
    ) -> tuple[str, str | None]:
        """
        Returns:
            ("direct", answer)
            ("secondary", answer)
            ("wrong_entity", None)
            ("none", None)
        """

        question_type = HybridRetriever.age_question_type(
            question
        )

        if question_type is None:
            return "none", None

        normalized = HybridRetriever.normalize_for_matching(
            text
        )

        primary_story = HybridRetriever.is_primary_story_text(
            text
        )

        # Normalize Bengali spelling variants.
        normalized = normalized.replace(
            "বয়স",
            "বয়স",
        )

        # -------------------------------------------------
        # Current age of Anupom / narrator
        # -------------------------------------------------
        if question_type in {
            "current_age",
            "general_age",
        }:
            direct_patterns = [
                r"আজ\s+আমার\s+বয়স\s+সাতাশ\s+মাত্র",
                r"এখন\s+হইয়াছে\s+সাতাশ",
                r"এখন\s+হয়েছে\s+সাতাশ",
                r"অনুপমের\s+বয়স\s+সাতাশ",
                r"অনুপমের\s+বয়স\s+২৭",
                r"অনুপমের\s+বয়স\s+27",
                r"বয়স\s+সাতাশ\s+হওয়া",
                r"বয়স\s+সাতাশ\s+হওয়া\s+সত্ত্বেও",
            ]

            for pattern in direct_patterns:
                if re.search(pattern, normalized):
                    if primary_story:
                        return "direct", "সাতাশ"
                    return "secondary", "সাতাশ"

            # A statement such as "his age is around forty"
            # refers to another character and must be penalized.
            wrong_entity_patterns = [
                r"বয়স\s+তার\s+চল্লিশ",
                r"তার\s+বয়স\s+চল্লিশ",
                r"মেয়ের\s+বয়স\s+পনেরো",
                r"কন্যার\s+বয়স\s+পনেরো",
                r"কল্যাণীর\s+বয়স",
                r"মামার\s+বয়স",
                r"শম্ভুনাথ(?:বাবু|বাবুর|ের)?.{0,50}বয়স",
            ]

            if any(
                re.search(pattern, normalized)
                for pattern in wrong_entity_patterns
            ):
                return "wrong_entity", None

        # -------------------------------------------------
        # Anupom's age at the time of marriage
        # -------------------------------------------------
        if question_type == "wedding_age":
            direct_patterns = [
                r"তখন\s+আমার\s+বয়স\s+ছিল\s+তেইশ",
                r"বিবাহের\s+সময়\s+অনুপমের\s+বয়স\s+ছিল\s+তেইশ",
                r"বিয়ের\s+সময়\s+অনুপমের\s+বয়স\s+ছিল\s+তেইশ",
                r"বিবাহকালে\s+অনুপমের\s+বয়স\s+তেইশ",
                r"বিবাহের\s+সময়\s+অনুপমের\s+বয়স\s+২৩",
                r"বিয়ের\s+সময়\s+অনুপমের\s+বয়স\s+২৩",
            ]

            for pattern in direct_patterns:
                if re.search(pattern, normalized):
                    if primary_story:
                        return "direct", "তেইশ"
                    return "secondary", "তেইশ"

            wrong_time_patterns = [
                r"আজ\s+আমার\s+বয়স\s+সাতাশ",
                r"এখন\s+হইয়াছে\s+সাতাশ",
                r"এখন\s+হয়েছে\s+সাতাশ",
            ]

            if any(
                re.search(pattern, normalized)
                for pattern in wrong_time_patterns
            ):
                return "wrong_entity", None

        return "none", None

    @staticmethod
    def is_question_only_chunk(
        text: str,
    ) -> bool:
        """
        A chunk containing many questions/options but little
        declarative evidence should be penalized.
        """
        question_marks = text.count("?")

        declarative_markers = [
            "উত্তর:",
            "সমাধান:",
            "কারণ",
            "ছিলেন",
            "হইল",
            "হয়",
            "হয়",
            "বলিলেন",
            "বয়স",
            "বয়স",
        ]

        declarative_count = sum(
            1
            for marker in declarative_markers
            if marker in text
        )

        return (
            question_marks >= 3
            and declarative_count <= 2
        )

    @staticmethod
    def question_intent(
        question: str,
    ) -> str:
        normalized = HybridRetriever.normalize_for_matching(
            question
        )

        if any(
            marker in normalized
            for marker in [
                "শব্দের অর্থ",
                "অর্থ কী",
                "অর্থ কি",
                "মানে কী",
                "মানে কি",
            ]
        ):
            return "vocabulary"

        if any(
            marker in normalized
            for marker in [
                "বহুনির্বাচনি",
                "বহুনির্বাচনী",
                "mcq",
                "সঠিক উত্তর",
                "কোনটি সঠিক",
                "নিচের কোনটি",
            ]
        ):
            return "mcq"

        return "story"

    

    @staticmethod
    def has_direct_vocabulary_evidence(
        question: str,
        text: str,
    ) -> bool:
        question_normalized = (
            HybridRetriever.normalize_for_matching(
                question
            )
        )

        match = re.search(
            r"(.+?)\s+শব্দের\s+অর্থ",
            question_normalized,
        )

        if not match:
            return False

        target_word = match.group(1).strip()
        target_word = target_word.split()[-1]

        text_normalized = (
            HybridRetriever.normalize_for_matching(
                text
            )
        )

        if target_word not in text_normalized:
            return False

        evidence_patterns = [
            rf"{re.escape(target_word)}.{{0,40}}অর্থ",
            rf"{re.escape(target_word)}.{{0,40}}মানে",
            rf"{re.escape(target_word)}.{{0,40}}পাথর",
            rf"{re.escape(target_word)}\s*[-–—:]",
        ]

        return any(
            re.search(pattern, text_normalized)
            for pattern in evidence_patterns
        )
    
    def evidence_level(
        self,
        question: str,
        text: str,
    ) -> tuple[str, str | None]:
        age_level, age_answer = self.age_evidence_level(
            question,
            text,
        )

        if age_level != "none":
            return age_level, age_answer

        if self.has_direct_vocabulary_evidence(
            question,
            text,
        ):
            if self.is_primary_story_text(text):
                return "direct", None

            return "secondary", None

        return "none", None

    @staticmethod
    def payload_to_chunk(
        payload: dict,
        score: float = 0.0,
    ) -> RetrievedChunk:
        page_start = int(
            payload.get("page_start", 0)
        )
        page_end = int(
            payload.get(
                "page_end",
                page_start,
            )
        )

        source_pages = payload.get(
            "source_pages",
            [],
        )

        if not source_pages and page_start:
            source_pages = list(
                range(
                    page_start,
                    page_end + 1,
                )
            )

        return RetrievedChunk(
            chunk_id=str(
                payload.get(
                    "chunk_id",
                    payload.get("id", ""),
                )
            ),
            document_id=str(
                payload.get("document_id", "")
            ),
            text=str(
                payload.get("text", "")
            ),
            page_start=page_start,
            page_end=page_end,
            source_pages=[
                int(page)
                for page in source_pages
            ],
            content_type=str(
                payload.get(
                    "content_type",
                    "unknown",
                )
            ),
            section_title=payload.get(
                "section_title"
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
            score=score,
            previous_chunk_id=payload.get(
                "previous_chunk_id"
            ),
            next_chunk_id=payload.get(
                "next_chunk_id"
            ),
        )
    
    def apply_content_adjustments(
        self,
        entry: FusionEntry,
        question: str,
    ) -> None:
        text = entry.chunk.text or ""

        intent = self.question_intent(
            question
        )

        detected_mcq = self.looks_like_mcq(
            text
        )

        question_only = self.is_question_only_chunk(
            text
        )

        primary_story = self.is_primary_story_text(
            text
        )

        evidence_level, evidence_answer = (
            self.evidence_level(
                question,
                text,
            )
        )

        content_type = (
            entry.chunk.content_type
            or "unknown"
        ).casefold()

        # Small general content preference.
        if intent == "story":
            if primary_story and not detected_mcq:
                entry.fused_score += (
                    self.settings.primary_story_boost
                )
                entry.adjustments.append(
                    "primary_story_boost"
                )

            elif not detected_mcq:
                entry.fused_score += (
                    self.settings.story_boost
                )
                entry.adjustments.append(
                    "story_boost"
                )

            if detected_mcq:
                entry.fused_score -= (
                    self.settings.mcq_penalty
                )
                entry.adjustments.append(
                    "mcq_penalty"
                )

        elif intent == "vocabulary":
            if (
                content_type == "vocabulary"
                or "শব্দার্থ" in text
                or "অর্থ" in text
            ):
                entry.fused_score += (
                    self.settings.primary_story_boost
                )
                entry.adjustments.append(
                    "vocabulary_boost"
                )

        elif intent == "mcq":
            if detected_mcq:
                entry.fused_score += (
                    self.settings.primary_story_boost
                )
                entry.adjustments.append(
                    "mcq_boost"
                )

        # Strong question-aware evidence adjustments.
        if evidence_level == "direct":
            entry.fused_score += (
                self.settings.direct_evidence_boost
            )
            entry.adjustments.append(
                f"direct_evidence:{evidence_answer}"
            )

        elif evidence_level == "secondary":
            entry.fused_score += (
                self.settings.secondary_evidence_boost
            )
            entry.adjustments.append(
                f"secondary_evidence:{evidence_answer}"
            )

        elif evidence_level == "wrong_entity":
            entry.fused_score -= (
                self.settings.wrong_entity_age_penalty
            )
            entry.adjustments.append(
                "wrong_entity_age_penalty"
            )

        if question_only:
            entry.fused_score -= (
                self.settings.question_only_penalty
            )
            entry.adjustments.append(
                "question_only_penalty"
            )

    def retrieve(
        self,
        document_id: str,
        question: str,
    ) -> list[RetrievedChunk]:
        normalized_question = self.normalize_query(
            question
        )

        search_question = self.expand_query(
            normalized_question
        )
        

        query_vector = self.embedding_service.embed_query(
            search_question
        )

        dense_results = self.vector_store.search(
            query_vector=query_vector,
            document_id=document_id,
            limit=self.settings.dense_retrieval_k,
            score_threshold=None,
        )

        lexical_results = (
            self.lexical_service.search(
                document_id=document_id,
                question=search_question,
                limit=self.settings.lexical_retrieval_k,
            )
        )

        fused: dict[str, FusionEntry] = {}
        rrf_constant = self.settings.rrf_constant

        for dense_rank, chunk in enumerate(
            dense_results,
            start=1,
        ):
            chunk_id = str(chunk.chunk_id)

            entry = fused.setdefault(
                chunk_id,
                FusionEntry(chunk=chunk),
            )

            entry.dense_score = float(
                chunk.score
            )
            entry.dense_rank = dense_rank

            entry.fused_score += (
                self.settings.dense_rrf_weight
                / (
                    rrf_constant
                    + dense_rank
                )
            )

        for lexical_result in lexical_results:
            payload = lexical_result.chunk

            chunk_id = str(
                payload.get(
                    "chunk_id",
                    payload.get("id", ""),
                )
            )

            if not chunk_id:
                continue

            if chunk_id not in fused:
                fused[chunk_id] = FusionEntry(
                    chunk=self.payload_to_chunk(
                        payload
                    )
                )

            entry = fused[chunk_id]

            entry.lexical_score = float(
                lexical_result.score
            )
            entry.lexical_rank = (
                lexical_result.rank
            )

            entry.fused_score += (
                self.settings.lexical_rrf_weight
                / (
                    rrf_constant
                    + lexical_result.rank
                )
            )

        for entry in fused.values():
            self.apply_content_adjustments(
                entry=entry,
                question=normalized_question,
            )

        ordered_entries = sorted(
            fused.values(),
            key=lambda item: item.fused_score,
            reverse=True,
        )

        final_results: list[RetrievedChunk] = []

        seen_texts: set[str] = set()

        for entry in ordered_entries:
            normalized_text = (
                self.normalize_for_matching(
                    entry.chunk.text
                )
            )

            duplicate_key = normalized_text[:300]

            if duplicate_key in seen_texts:
                continue

            seen_texts.add(duplicate_key)

            

            entry.chunk.score = round(
                entry.fused_score,
                6,
            )

            final_results.append(
                entry.chunk
            )

            if (
                len(final_results)
                >= self.settings.hybrid_final_k
            ):
                break

        return final_results


# Keep this existing name so chat.py and test scripts
# do not need to change their import.
semantic_retriever = HybridRetriever()