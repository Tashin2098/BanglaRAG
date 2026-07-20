from fastapi import FastAPI
from fastapi.middleware.cors import (
    CORSMiddleware,
)

from app.api.chat import (
    router as chat_router,
)
from app.api.documents import (
    router as documents_router,
)
from app.api.health import (
    router as health_router,
)
from app.core.config import get_settings


settings = get_settings()


app = FastAPI(
    title=settings.app_name,
    version="0.3.0",
    description=(
        "Context-aware Bengali PDF "
        "question-answering chatbot"
    ),
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health_router)
app.include_router(documents_router)
app.include_router(chat_router)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "message": (
            "Bangla PDF Chatbot API is running"
        ),
        "docs": "/docs",
    }