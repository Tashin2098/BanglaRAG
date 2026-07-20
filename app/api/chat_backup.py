from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from app.core.config import get_settings
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    Citation,
)
from app.services.generation.groq_client import (
    groq_service,
)
from app.services.retrieval.context_builder import (
    context_builder,
)
from app.services.retrieval.retriever import (
    semantic_retriever,
)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)

settings = get_settings()


SYSTEM_INSTRUCTION = """
তুমি একটি বাংলা PDF-ভিত্তিক প্রশ্নোত্তর সহকারী।

তোমাকে শুধুমাত্র প্রদত্ত উৎসের তথ্য ব্যবহার করে উত্তর দিতে হবে।

কঠোর নিয়ম:

১. কোনো তথ্য অনুমান করবে না।
২. প্রশ্নের সরাসরি উত্তর আছে এমন বর্ণনামূলক বাক্যকে অগ্রাধিকার দেবে।
৩. বহুনির্বাচনি প্রশ্নের অপশনকে উত্তর হিসেবে গ্রহণ করবে না,
   যদি সেখানে সঠিক উত্তর স্পষ্টভাবে লেখা না থাকে।
৪. একটি MCQ-তে ২৩, ২৫ ও ২৭—এমন একাধিক অপশন থাকলে
   নিজের থেকে কোনো একটি নির্বাচন করবে না।
৫. গল্পের মূল বক্তব্য এবং উত্তরযুক্ত ব্যাখ্যাকে
   উত্তরবিহীন প্রশ্নতালিকার চেয়ে বেশি নির্ভরযোগ্য ধরবে।
৬. বয়স, নাম, সংখ্যা এবং ঘটনা হুবহু উৎস থেকে নিতে হবে।
৭. "সম্ভবত", "অনুমান করা যায়" বা "হতে পারে" বলবে না।
৮. উৎসে নির্ভরযোগ্য উত্তর না থাকলে শুধু বলবে:
   "প্রদত্ত নথিতে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
৯. শেষে ব্যবহৃত পৃষ্ঠার নম্বর উল্লেখ করবে।
""".strip()


@router.post(
    "/query",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def answer_document_question(
    request: ChatRequest,
) -> ChatResponse:
    try:
        chunks = semantic_retriever.retrieve(
            document_id=request.document_id,
            question=request.question,
        )

        if not chunks:
            return ChatResponse(
                answer=(
                    "প্রদত্ত নথিতে এই প্রশ্নের "
                    "নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
                ),
                document_id=request.document_id,
                model=settings.groq_model,
                citations=[],
            )

        context = context_builder.build(chunks)

        prompt = f"""
        নথি থেকে উদ্ধার করা উৎস:

        {context}

        প্রশ্ন:
        {request.question}

        উত্তর তৈরির আগে নীরবে যাচাই করো:

        - কোনো উৎসে কি সরাসরি ঘোষণামূলক বাক্যে উত্তরটি আছে?
        - উত্তরটি কি শুধু MCQ-এর একটি অপশন?
        - একই MCQ-তে কি একাধিক সম্ভাব্য সংখ্যা বা নাম আছে?
        - গল্পের মূল বাক্য কি MCQ-এর চেয়ে শক্তিশালী প্রমাণ দিচ্ছে?

        নিয়ম:

        - সরাসরি প্রমাণ থাকলে প্রথম বাক্যেই সংক্ষিপ্ত উত্তর দাও।
        - প্রয়োজন হলে এক বাক্যে ব্যাখ্যা দাও।
        - উত্তরবিহীন MCQ অপশন থেকে অনুমান করো না।
        - শেষে উৎসের পৃষ্ঠা লেখো।

        নির্ভরযোগ্য প্রমাণ না থাকলে শুধু বলো:
        "প্রদত্ত নথিতে এই প্রশ্নের নির্ভরযোগ্য উত্তর পাওয়া যায়নি।"
        """.strip()

        answer = groq_service.generate_text(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            max_output_tokens=600,
        )

        citations = [
            Citation(
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                source_pages=chunk.source_pages,
                excerpt=chunk.text[:500],
                retrieval_score=round(
                    chunk.score,
                    4,
                ),
            )
            for chunk in chunks
        ]

        return ChatResponse(
            answer=answer,
            document_id=request.document_id,
            model=settings.groq_model,
            citations=citations,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail=f"Question answering failed: {exc}",
        ) from exc