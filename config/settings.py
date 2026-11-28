"""Typed configuration for the HDFC Mutual Fund Facts Assistant.

Secrets and the selected model id come from ``.env``. Everything else comes
from ``config/config.yaml``. Paths are resolved against the repository root so
callers never need to join paths themselves.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "config.yaml"

Provider = Literal["groq", "gemini", "openai", "anthropic", "mistral"]

PROVIDER_ENV = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "mistral": "MISTRAL_API_KEY",
}


class AllowlistEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    type: Literal["education", "factsheet"]
    scheme: str | None = None
    title: str = ""

    @field_validator("url")
    @classmethod
    def _https_only(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError(f"allowlist URL must be https: {value}")
        return value


class Paths(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw: Path = Path("data/raw")
    chunks: Path = Path("data/chunks")
    embeddings: Path = Path("data/embeddings")
    traces: Path = Path("data/traces")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed_urls: list[str]
    allowlist_urls: list[AllowlistEntry] = Field(default_factory=list)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_runtime: Literal["torch", "onnx"] = "torch"
    vector_store: Literal["chroma"] = "chroma"
    chroma_persist_dir: Path = Path("data/chroma")
    chroma_collection: str = "hdfc_mf_facts"

    chunk_target_tokens: int = 400
    chunk_overlap_tokens: int = 60
    top_k: int = 4
    similarity_floor: float = 0.35

    llm_provider: Provider = "groq"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 300
    llm_timeout_s: int = 30

    fetch_timeout_s: int = 30
    user_agent: str = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )

    paths: Paths = Field(default_factory=Paths)
    debug_allow_partial_ingest: bool = False

    # Injected from the environment, never read from config.yaml.
    llm_model: str = ""
    api_keys: dict[str, str] = Field(default_factory=dict)

    @field_validator("seed_urls")
    @classmethod
    def _validate_seed_urls(cls, urls: list[str]) -> list[str]:
        if not urls:
            raise ValueError("seed_urls must not be empty")
        if len(set(urls)) != len(urls):
            raise ValueError("seed_urls contains duplicates")
        invalid = [url for url in urls if not url.startswith("https://")]
        if invalid:
            raise ValueError(f"seed URLs must use https: {invalid}")
        return urls

    @field_validator("similarity_floor")
    @classmethod
    def _validate_floor(cls, value: float) -> float:
        if not -1.0 <= value <= 1.0:
            raise ValueError("similarity_floor must be between -1 and 1")
        return value

    @field_validator("chunk_target_tokens")
    @classmethod
    def _validate_target(cls, value: int) -> int:
        if value < 1:
            raise ValueError("chunk_target_tokens must be at least 1")
        return value

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def _validate_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("chunk_overlap_tokens must be non-negative")
        return value

    @field_validator("top_k")
    @classmethod
    def _validate_top_k(cls, value: int) -> int:
        if value < 1:
            raise ValueError("top_k must be at least 1")
        return value

    @field_validator("fetch_timeout_s", "llm_timeout_s")
    @classmethod
    def _validate_timeouts(cls, value: int) -> int:
        if value < 1:
            raise ValueError("timeouts must be at least 1 second")
        return value

    @model_validator(mode="after")
    def _validate_chunk_window(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be smaller than chunk_target_tokens"
            )
        return self

    @model_validator(mode="after")
    def _resolve_paths(self) -> "Settings":
        def absolute(path: Path) -> Path:
            return path if path.is_absolute() else ROOT / path

        self.paths = Paths(
            raw=absolute(self.paths.raw),
            chunks=absolute(self.paths.chunks),
            embeddings=absolute(self.paths.embeddings),
            traces=absolute(self.paths.traces),
        )
        self.chroma_persist_dir = absolute(self.chroma_persist_dir)
        return self

    @property
    def allowed_citation_urls(self) -> set[str]:
        return set(self.seed_urls) | {entry.url for entry in self.allowlist_urls}

    @property
    def education_entries(self) -> list[AllowlistEntry]:
        return [entry for entry in self.allowlist_urls if entry.type == "education"]

    @property
    def factsheet_entries(self) -> list[AllowlistEntry]:
        return [entry for entry in self.allowlist_urls if entry.type == "factsheet"]

    def require_five_seeds(self) -> None:
        """Enforce the five-page corpus outside debug runs."""
        if len(self.seed_urls) != 5 and not self.debug_allow_partial_ingest:
            raise RuntimeError(
                f"Expected exactly five seed URLs, found {len(self.seed_urls)}. "
                "Set debug_allow_partial_ingest only for debug runs."
            )

    def require_llm_key(self) -> str:
        env_name = PROVIDER_ENV[self.llm_provider]
        key = self.api_keys.get(self.llm_provider, "")
        if not key:
            raise RuntimeError(
                f"{env_name} is not set for llm_provider={self.llm_provider}"
            )
        if not self.llm_model:
            raise RuntimeError("LLM_MODEL is not set in .env")
        return key


@lru_cache
def get_settings() -> Settings:
    """Load .env + config.yaml once per process."""
    load_dotenv(ROOT / ".env")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing configuration file: {CONFIG_PATH}")

    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("config/config.yaml must contain a mapping")

    # Serverless overrides: the deployed filesystem is read-only except /tmp.
    if runtime := os.getenv("EMBEDDING_RUNTIME"):
        raw["embedding_runtime"] = runtime
    if chroma_dir := os.getenv("HDFC_CHROMA_DIR"):
        raw["chroma_persist_dir"] = chroma_dir
    if traces_dir := os.getenv("HDFC_TRACES_DIR"):
        paths = dict(raw.get("paths") or {})
        paths["traces"] = traces_dir
        raw["paths"] = paths

    api_keys = {
        provider: value
        for provider, env_name in PROVIDER_ENV.items()
        if (value := os.getenv(env_name))
    }

    return Settings(
        **raw,
        llm_model=os.getenv("LLM_MODEL", ""),
        api_keys=api_keys,
    )


__all__ = ["AllowlistEntry", "Paths", "Settings", "get_settings"]
