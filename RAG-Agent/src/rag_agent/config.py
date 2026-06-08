from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_url(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().rstrip("/")
    return normalized or None


def _strip_openai_endpoint(base_url: str | None, endpoint_suffix: str) -> str | None:
    if base_url is None:
        return None
    suffix = endpoint_suffix if endpoint_suffix.startswith("/") else f"/{endpoint_suffix}"
    if base_url.endswith(suffix):
        return base_url[: -len(suffix)]
    return base_url


class Settings(BaseModel):
    model_config = ConfigDict(validate_default=True)

    model: str = Field(default_factory=lambda: os.getenv("RAG_AGENT_MODEL", "openai:gpt-4.1-mini"))
    model_provider: str = Field(default_factory=lambda: os.getenv("RAG_AGENT_MODEL_PROVIDER", "openai"))
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("RAG_AGENT_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    openai_api_key: str | None = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY") or None)
    openai_base_url: str | None = Field(
        default_factory=lambda: os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL") or None
    )
    openai_embedding_api_key: str | None = Field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_API_KEY") or None
    )
    openai_embedding_base_url: str | None = Field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_API_BASE") or os.getenv("RAG_AGENT_EMBEDDING_BASE_URL") or None
    )
    collection_name: str = Field(
        default_factory=lambda: os.getenv("RAG_AGENT_COLLECTION_NAME", "rag-agent-knowledge")
    )
    knowledge_dir: Path = Field(
        default_factory=lambda: os.getenv("RAG_AGENT_KNOWLEDGE_DIR", "knowledge")
    )
    vector_db_dir: Path = Field(
        default_factory=lambda: os.getenv("RAG_AGENT_VECTOR_DB_DIR", ".rag/chroma")
    )
    checkpoints_path: Path = Field(
        default_factory=lambda: os.getenv("RAG_AGENT_CHECKPOINTS_PATH", ".rag/checkpoints.sqlite")
    )
    chunk_size: int = Field(default_factory=lambda: int(os.getenv("RAG_AGENT_CHUNK_SIZE", "1000")))
    chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("RAG_AGENT_CHUNK_OVERLAP", "200")))
    retrieval_k: int = Field(default_factory=lambda: int(os.getenv("RAG_AGENT_RETRIEVAL_K", "4")))
    retrieval_fetch_k: int = Field(
        default_factory=lambda: int(os.getenv("RAG_AGENT_RETRIEVAL_FETCH_K", "12"))
    )

    @field_validator("model_provider")
    @classmethod
    def _normalize_model_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("model_provider must not be empty.")
        return normalized

    @field_validator("openai_base_url", "openai_embedding_base_url")
    @classmethod
    def _normalize_base_url(cls, value: str | None) -> str | None:
        return _normalize_url(value)

    @field_validator("knowledge_dir", "vector_db_dir", "checkpoints_path", mode="before")
    @classmethod
    def _resolve_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @field_validator("chunk_size")
    @classmethod
    def _validate_chunk_size(cls, value: int) -> int:
        if value < 200:
            raise ValueError("chunk_size should be at least 200 for useful retrieval context.")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def _validate_chunk_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        return value

    @field_validator("retrieval_k", "retrieval_fetch_k")
    @classmethod
    def _validate_retrieval_counts(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("retrieval values must be positive integers.")
        return value

    @property
    def rag_dir(self) -> Path:
        return self.vector_db_dir.parent

    @property
    def manifest_path(self) -> Path:
        return self.rag_dir / "index_manifest.json"

    @property
    def resolved_model_name(self) -> str:
        if self.model.startswith(f"{self.model_provider}:"):
            return self.model.split(":", 1)[1]
        if self.model.startswith("openai:"):
            return self.model.split(":", 1)[1]
        return self.model

    @property
    def resolved_embedding_model(self) -> str:
        if self.embedding_model.startswith("openai:"):
            return self.embedding_model.split(":", 1)[1]
        return self.embedding_model

    @property
    def resolved_chat_base_url(self) -> str | None:
        return _strip_openai_endpoint(self.openai_base_url, "/chat/completions")

    @property
    def resolved_embedding_api_key(self) -> str | None:
        return self.openai_embedding_api_key or self.openai_api_key

    @property
    def resolved_embedding_base_url(self) -> str | None:
        return _strip_openai_endpoint(self.openai_embedding_base_url or self.openai_base_url, "/embeddings")

    @property
    def openai_compat_mode(self) -> bool:
        return _env_flag(
            "RAG_AGENT_OPENAI_COMPAT_MODE",
            default=bool(self.resolved_chat_base_url or self.resolved_embedding_base_url),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
