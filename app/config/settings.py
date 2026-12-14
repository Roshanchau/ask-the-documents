"""Typed application settings, read from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # app/config/settings.py -> project root


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    # Folders (relative paths are resolved from the project root)
    documents_dir: Path = Path("documents")
    model_cache_dir: Path = Path(".cache/models")
    vector_cache_dir: Path = Path(".cache/vectors")
    answer_cache_path: Path = Path(".cache/answers.sqlite3")

    # Embeddings
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = Field(default=384, gt=0)

    # LLM
    groq_api_key: SecretStr
    llm_model: str = "openai/gpt-oss-20b"
    llm_reasoning_effort: Literal["low", "medium", "high"] = "low"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)
    llm_output_retries: int = Field(default=2, ge=0)  # re-ask on unparseable output

    @field_validator("documents_dir", "model_cache_dir", "vector_cache_dir", "answer_cache_path")
    @classmethod
    def _resolve_from_root(cls, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()
