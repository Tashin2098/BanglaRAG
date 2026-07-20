from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
)
from app.services.chat.chat_service import (
    chat_service,
)


router = APIRouter(
    prefix="/api/v1/chat",
    tags=["Chat"],
)


@router.post(
    "",
    response_model=ChatResponse,
    summary="Ask a question from an indexed PDF",
)
def ask_question(
    request: ChatRequest,
) -> ChatResponse:
    try:
        return chat_service.answer(
            document_id=request.document_id.strip(),
            question=request.question.strip(),
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "The question could not be processed. "
                f"Reason: {exc}"
            ),
        ) from exc