from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Bangla PDF Chatbot"
    app_version: str = "2.0.0"
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    tesseract_cmd: Path = Path(
    "E:/tools/Tesseract-OCR/tesseract.exe"
    )
    tessdata_dir: Path = Path(
        "E:/tools/Tesseract-OCR/tessdata"
    )
    cors_origins: str = (
    "http://localhost:3000,"
    "http://localhost:5173,"
    "http://localhost:8501"
    )

    ocr_languages: str = "ben+eng"
    ocr_dpi: int = 300
    ocr_preprocess: bool = True
    ocr_min_confidence: float = 25.0

    ocr_layout_psm: int = 3
    ocr_story_psm: int = 6
    ocr_sparse_psm: int = 11

    groq_api_key: str = Field(min_length=1)
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = 0.1
    groq_max_tokens: int = 400
    groq_timeout_seconds: int = 60

    context_max_chars: int = 4500
    context_max_chunks: int = 3
    min_retrieval_score: float = 0.02
    jina_api_key: str = Field(min_length=1)
    jina_embedding_model: str = "jina-embeddings-v5-text-small"
    jina_embedding_dimension: int = 1024
    jina_embedding_batch_size: int = 16

    qdrant_mode: str = "local"
    

    retrieval_top_k: int = 12
    retrieval_final_k: int = 4
    retrieval_score_threshold: float = 0.20

    default_document_id: str = "aparichita"
    default_pdf_path: Path = Path("data/documents/aparichita.pdf")

    extracted_dir: Path = Path("data/extracted")
    normalized_dir: Path = Path("data/normalized")
    chunks_dir: Path = Path("data/chunks")
    page_image_dir: Path = Path("data/page_images")
    qdrant_storage_dir: Path = Path("data/qdrant")
    cache_dir: Path = Path("data/cache")
    temp_dir: Path = Path("data/temp")

    max_upload_size_mb: int = 50
    dense_retrieval_k: int = 25
    lexical_retrieval_k: int = 25
    hybrid_final_k: int = 4

    rrf_constant: int = 60
    dense_rrf_weight: float = 1.0
    lexical_rrf_weight: float = 1.2

    story_boost: float = 0.005
    primary_story_boost: float = 0.025

    direct_evidence_boost: float = 0.180
    secondary_evidence_boost: float = 0.080

    mcq_penalty: float = 0.040
    question_only_penalty: float = 0.030
    wrong_entity_age_penalty: float = 0.100

    chunk_target_chars: int = 1800
    chunk_max_chars: int = 2600
    chunk_overlap_chars: int = 250

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "bangla_pdf_chunks"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]



    @field_validator("groq_api_key")
    @classmethod
    def validate_groq_api_key(cls, value: str) -> str:
        value = value.strip()

        invalid_values = {
            "",
            "replace_with_your_key",
            "your_actual_groq_api_key",
        }

        if value in invalid_values:
            raise ValueError(
                "A valid GROQ_API_KEY must be configured in .env."
            )

        return value

    @field_validator("groq_model")
    @classmethod
    def validate_groq_model(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("GROQ_MODEL cannot be empty.")

        return value

    @field_validator(
        "chunk_target_chars",
        "chunk_max_chars",
        "chunk_overlap_chars",
    )
    @classmethod
    def validate_chunk_values(cls, value: int) -> int:
        if value < 0:
            raise ValueError("Chunk-size values cannot be negative.")

        return value

    def absolute_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path

        return PROJECT_ROOT / path
    
    @field_validator("jina_api_key")
    @classmethod
    def validate_jina_api_key(cls, value: str) -> str:
        value = value.strip()

        invalid_values = {
            "",
            "replace_with_your_key",
            "your_actual_jina_api_key",
        }

        if value in invalid_values:
            raise ValueError(
                "A valid JINA_API_KEY must be configured in .env."
            )

        return value
    @field_validator("jina_embedding_dimension")
    @classmethod
    def validate_embedding_dimension(cls, value: int) -> int:
        if value < 32:
            raise ValueError(
                "JINA_EMBEDDING_DIMENSION must be at least 32."
            )

        return value
    
    @field_validator("jina_embedding_batch_size")
    @classmethod
    def validate_embedding_batch_size(cls, value: int) -> int:
        if value < 1 or value > 128:
            raise ValueError(
                "JINA_EMBEDDING_BATCH_SIZE must be between 1 and 128."
            )

        return value
    
    @field_validator("retrieval_top_k", "retrieval_final_k")
    @classmethod
    def validate_retrieval_counts(cls, value: int) -> int:
        if value < 1:
            raise ValueError(
                "Retrieval result counts must be at least 1."
            )

        return value
    
    @field_validator("retrieval_score_threshold")
    @classmethod
    def validate_score_threshold(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                "RETRIEVAL_SCORE_THRESHOLD must be between 0 and 1."
            )

        return value



@lru_cache
def get_settings() -> Settings:
    settings = Settings()

    directory_fields = (
        settings.extracted_dir,
        settings.normalized_dir,
        settings.chunks_dir,
        settings.page_image_dir,
        settings.qdrant_storage_dir,
        settings.cache_dir,
        settings.temp_dir,
    )

    for directory in directory_fields:
        settings.absolute_path(directory).mkdir(
            parents=True,
            exist_ok=True,
        )

    settings.absolute_path(
        settings.default_pdf_path
    ).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.absolute_path(
        settings.qdrant_storage_dir
    ).mkdir(
        parents=True,
        exist_ok=True,
    )
    if not settings.tesseract_cmd.exists():
        raise FileNotFoundError(
            f"Tesseract executable was not found: "
            f"{settings.tesseract_cmd}"
        )

    if not settings.tessdata_dir.exists():
        raise FileNotFoundError(
            f"Tessdata directory was not found: "
            f"{settings.tessdata_dir}"
        )

    required_language_files = (
        "ben.traineddata",
        "eng.traineddata",
    )

    for filename in required_language_files:
        language_path = settings.tessdata_dir / filename

        if not language_path.exists():
            raise FileNotFoundError(
                f"Required OCR language file was not found: "
                f"{language_path}"
            )

    return settings