from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for the Advanced RAG application."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application metadata
    app_name: str = "Advanced RAG Studio"
    app_version: str = "0.1.0"

    # Filesystem paths
    base_dir: Path = BASE_DIR
    data_raw_dir: Path = BASE_DIR / "data" / "raw"
    data_processed_dir: Path = BASE_DIR / "data" / "processed"
    qdrant_path: Path = BASE_DIR / "data" / "qdrant"
    chunks_cache_path: Path = BASE_DIR / "data" / "processed" / "chunks.json"

    # Vector store & ingestion settings
    collection_name: str = "advanced_rag"
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Embedding & reranker models
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = 32
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "auto"

    # Retrieval defaults
    default_strategy: str = "auto"
    default_top_k: int = 5
    default_candidate_k: int = 20
    rrf_k: int = 60
    max_context_tokens: int = 8000

    # LLM provider settings
    default_llm_provider: str = "groq"
    default_groq_model: str = "openai/gpt-oss-120b"
    default_google_model: str = "gemini-3.5-flash-lite"
    default_temperature: float = 0.2

    # API keys loaded from .env or environment
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    google_api_key: Optional[str] = Field(default=None, alias="GOOGLE_API_KEY")
    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")
    pageindex_api_key: Optional[str] = Field(default=None, alias="PAGEINDEX_API_KEY")

    @property
    def available_providers(self) -> List[str]:
        """Return configured LLM providers that have non-empty API keys."""
        providers: List[str] = []
        if self.groq_api_key and self.groq_api_key.strip():
            providers.append("groq")
        if self.google_api_key and self.google_api_key.strip():
            providers.append("google")
        return providers

    @property
    def model_catalog(self) -> Dict[str, List[str]]:
        """Supported chat models grouped by provider."""
        return {
            "groq": [
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
            ],
            "google": [
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash",
                "gemini-3.8-flash",
                "gemini-4-hydrogen",
            ],
        }

    def ensure_directories(self) -> None:
        """Create required data directories if they do not exist."""
        self.data_raw_dir.mkdir(parents=True, exist_ok=True)
        self.data_processed_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
