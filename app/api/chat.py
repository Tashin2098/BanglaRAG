from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.core.config import get_settings
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    CitationResponse,
    RetrievalMetadata,
)
from app.schemas.retrieval import RetrievedChunk
from app.services.generation.groq_client import groq_service
from app.services.retrieval.context_builder import context_builder
from app.services.retrieval.retriever import semantic_retriever


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)

settings = get_settings()


NO_ANSWER_MESSAGE = (
    "প্রদত্ত নথিতে এই প্রশ্নের "
    "নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
)


SYSTEM_INSTRUCTION = """
তুমি একটি বাংলা PDF-ভিত্তিক প্রশ্নোত্তর সহকারী।

তোমাকে শুধু প্রদত্ত নথির উৎস ব্যবহার করে উত্তর দিতে হবে।

কঠোর নিয়ম:

১. উৎসের বাইরে কোনো তথ্য ব্যবহার করবে না।
২. কোনো তথ্য অনুমান করবে না।
৩. সবচেয়ে বেশি প্রাসঙ্গিক উৎসকে অগ্রাধিকার দেবে।
৪. প্রশ্নের সরাসরি উত্তর আছে এমন ঘোষণামূলক বাক্যকে
   উত্তরবিহীন MCQ অপশনের চেয়ে বেশি নির্ভরযোগ্য ধরবে।
৫. একটি MCQ-তে একাধিক সম্ভাব্য সংখ্যা, নাম বা উত্তর থাকলে,
   সঠিক উত্তর স্পষ্টভাবে লেখা না থাকলে কোনোটি নির্বাচন করবে না।
৬. গল্পের মূল বক্তব্য এবং উত্তরযুক্ত ব্যাখ্যাকে
   উত্তরবিহীন প্রশ্নতালিকার চেয়ে বেশি নির্ভরযোগ্য ধরবে।
৭. বয়স, নাম, সংখ্যা, সময় এবং ঘটনা উৎস থেকে যাচাই করবে।
৮. প্রশ্নটি বর্তমান সময়, অতীত সময় অথবা কোনো নির্দিষ্ট
   ঘটনার সময় সম্পর্কে কি না, তা বুঝে উত্তর দেবে।
৯. প্রথম বাক্যে প্রশ্নের সরাসরি ও সংক্ষিপ্ত উত্তর দেবে।
১০. প্রয়োজন হলে সর্বোচ্চ দুইটি সংক্ষিপ্ত ব্যাখ্যামূলক
    বাক্য দেবে।
১১. "সম্ভবত", "অনুমান করা যায়" বা "হতে পারে" বলবে না।
১২. উত্তরের শেষে ব্যবহৃত পৃষ্ঠার নম্বর উল্লেখ করবে।
১৩. উৎসে নির্ভরযোগ্য উত্তর না থাকলে শুধু বলবে:
    "প্রদত্ত নথিতে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"

উত্তর স্বাভাবিক, পরিষ্কার এবং সংক্ষিপ্ত বাংলায় লিখবে।
""".strip()


def build_answer_prompt(
    original_question: str,
    normalized_question: str,
    context_text: str,
) -> str:
    """
    Build the final prompt sent to the Groq model.
    """

    return f"""
নিচে PDF থেকে উদ্ধার করা প্রাসঙ্গিক উৎস দেওয়া হলো।

---------------- উৎস শুরু ----------------

{context_text}

---------------- উৎস শেষ ----------------

ব্যবহারকারীর মূল প্রশ্ন:
{original_question}

স্বাভাবিকীকৃত প্রশ্ন:
{normalized_question}

উত্তর দেওয়ার আগে নীরবে যাচাই করো:

- প্রশ্নের মূল ব্যক্তি, বিষয় বা ঘটনা কী?
- প্রশ্নটি বর্তমান সময়, অতীত সময় নাকি কোনো নির্দিষ্ট ঘটনার সময় সম্পর্কে?
- কোনো উৎসে কি সরাসরি ঘোষণামূলক বাক্যে উত্তরটি আছে?
- একই ধরনের কিন্তু অন্য ব্যক্তি বা ঘটনার তথ্য আছে কি?
- তথ্যটি কি নিশ্চিত বক্তব্য, নাকি শুধু MCQ-এর একটি অপশন?
- একই MCQ-তে কি একাধিক সম্ভাব্য সংখ্যা বা নাম আছে?
- গল্পের মূল বক্তব্য কি MCQ-এর চেয়ে শক্তিশালী প্রমাণ দিচ্ছে?
- সবচেয়ে বেশি প্রাসঙ্গিক উৎস কোনটি?

উত্তরের নিয়ম:

- প্রথম বাক্যে প্রশ্নের সরাসরি উত্তর দাও।
- প্রয়োজন হলে সর্বোচ্চ দুইটি সংক্ষিপ্ত বাক্যে ব্যাখ্যা দাও।
- উত্তরবিহীন MCQ অপশন থেকে কোনো উত্তর নির্বাচন করো না।
- উৎসের বাইরে কোনো তথ্য যোগ করো না।
- কোনো অনুমান করো না।
- উত্তরের শেষে ব্যবহৃত পৃষ্ঠার নম্বর লেখো।
- একাধিক পৃষ্ঠা ব্যবহার করলে সব পৃষ্ঠা উল্লেখ করো।
- নির্ভরযোগ্য প্রমাণ না থাকলে শুধু বলো:
  "{NO_ANSWER_MESSAGE}"
""".strip()


def build_citations(
    chunks: list[RetrievedChunk],
) -> list[CitationResponse]:
    """
    Convert used retrieval chunks into API citation objects.

    Duplicate chunks are removed while preserving their
    original retrieval order.
    """

    citations: list[CitationResponse] = []
    seen_chunk_ids: set[str] = set()

    for chunk in chunks:
        chunk_id = str(chunk.chunk_id)

        if chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)

        citations.append(
            CitationResponse(
                chunk_id=chunk_id,
                page_start=int(chunk.page_start),
                page_end=int(chunk.page_end),
                source_pages=list(chunk.source_pages),
                score=round(float(chunk.score), 4),
                content_type=str(chunk.content_type),
            )
        )

    return citations


def calculate_confidence(
    chunks: list[RetrievedChunk],
) -> str:
    """
    Estimate retrieval confidence using the top chunk score.

    This is retrieval confidence, not guaranteed answer accuracy.
    """

    if not chunks:
        return "low"

    top_score = max(
        float(chunk.score)
        for chunk in chunks
    )

    if top_score >= 0.75:
        return "high"

    if top_score >= 0.45:
        return "medium"

    return "low"


def build_no_answer_response(
    document_id: str,
    question: str,
    normalized_question: str,
    retrieved_chunk_count: int = 0,
    context_character_count: int = 0,
) -> ChatResponse:
    """
    Build the standard response when no reliable context exists.
    """

    return ChatResponse(
        answer=NO_ANSWER_MESSAGE,
        document_id=document_id,
        question=question,
        model=settings.groq_model,
        citations=[],
        retrieval=RetrievalMetadata(
            normalized_question=normalized_question,
            retrieved_chunk_count=retrieved_chunk_count,
            context_character_count=context_character_count,
            confidence="low",
        ),
    )


@router.post(
    "/query",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question from an indexed PDF",
    description=(
        "Retrieves relevant Bengali PDF passages and "
        "generates a grounded answer using Groq."
    ),
)
def answer_document_question(
    request: ChatRequest,
) -> ChatResponse:
    """
    Complete question-answering pipeline:

    1. Validate the request.
    2. Normalize Bengali or Banglish questions.
    3. Retrieve relevant chunks.
    4. Clean and build the context.
    5. Generate a grounded answer.
    6. Return citations and retrieval metadata.
    """

    document_id = request.document_id.strip()
    original_question = request.question.strip()

    if not document_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document ID cannot be empty.",
        )

    if not original_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    try:
        normalized_question = (
            semantic_retriever.normalize_query(
                original_question
            )
        )

        chunks = semantic_retriever.retrieve(
            document_id=document_id,
            question=original_question,
        )

        if not chunks:
            return build_no_answer_response(
                document_id=document_id,
                question=original_question,
                normalized_question=normalized_question,
            )

        built_context = context_builder.build(chunks)

        context_text = built_context.text
        used_chunks = built_context.used_chunks
        context_character_count = (
            built_context.character_count
        )

        if not context_text.strip() or not used_chunks:
            return build_no_answer_response(
                document_id=document_id,
                question=original_question,
                normalized_question=normalized_question,
                retrieved_chunk_count=len(chunks),
                context_character_count=(
                    context_character_count
                ),
            )

        prompt = build_answer_prompt(
            original_question=original_question,
            normalized_question=normalized_question,
            context_text=context_text,
        )

        answer = groq_service.generate_text(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=settings.groq_temperature,
            max_output_tokens=settings.groq_max_tokens,
        )

        if not answer or not answer.strip():
            answer = NO_ANSWER_MESSAGE
        else:
            answer = answer.strip()

        citations = build_citations(used_chunks)

        confidence = calculate_confidence(
            used_chunks
        )

        return ChatResponse(
            answer=answer,
            document_id=document_id,
            question=original_question,
            model=settings.groq_model,
            citations=citations,
            retrieval=RetrievalMetadata(
                normalized_question=(
                    normalized_question
                ),
                retrieved_chunk_count=len(
                    used_chunks
                ),
                context_character_count=(
                    context_character_count
                ),
                confidence=confidence,
            ),
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=(
                "Question answering failed: "
                f"{exc}"
            ),
        ) from exc