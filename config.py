"""
config.py
=========
Centralized environment configuration for local `.env`, OS env vars,
and Streamlit Community Cloud `st.secrets`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_ENV_PATH = Path(__file__).resolve().with_name(".env")


def _load_dotenv_file() -> None:
    """Load `.env` if present, without overriding explicit shell variables."""
    if not _ENV_PATH.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(_ENV_PATH, override=False)
    except ImportError:
        for raw_line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def _secret_lookup(key: str) -> Optional[str]:
    """Read env var first, then fall back to Streamlit Community Cloud `st.secrets`."""
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None and key in secrets:
            val = str(secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return None


def _read_str(key: str, default: str) -> str:
    val = _secret_lookup(key)
    return val if val is not None else default


def _read_int(key: str, default: int, minimum: Optional[int] = None) -> int:
    val = _secret_lookup(key)
    if val is None:
        return default
    try:
        parsed = int(val)
        if minimum is not None and parsed < minimum:
            return minimum
        return parsed
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from `.env`, OS env, and Streamlit secrets."""

    gemini_api_key: Optional[str]
    gemini_model: str
    gemini_embedding_model: str
    gemini_embedding_dim: int
    embedding_provider: str
    llm_provider: str
    local_embedding_model: str
    max_agent_iterations: int
    default_top_k: int
    default_bucket_seconds: int
    default_stream_events: int
    kafka_bootstrap: Optional[str]
    kafka_topic: str
    host: str
    port: int
    cors_allow_origins: str
    api_auth_token: Optional[str]

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def resolved_llm_provider(self) -> str:
        mode = self.llm_provider.lower()
        if mode in {"stub", "offline"}:
            return "stub"
        if mode == "gemini":
            return "gemini" if self.has_gemini_key else "stub"
        return "gemini" if self.has_gemini_key else "stub"

    @property
    def resolved_embedding_provider(self) -> str:
        mode = self.embedding_provider.lower()
        if mode in {"hashing", "offline"}:
            return "hashing"
        if mode == "local":
            return "local"
        if mode == "gemini":
            return "gemini" if self.has_gemini_key else "hashing"
        return "gemini" if self.has_gemini_key else "local"

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]
        return origins or ["*"]


def get_settings() -> Settings:
    """Load and return fresh Settings."""
    _load_dotenv_file()
    api_key = _secret_lookup("GEMINI_API_KEY") or _secret_lookup("GOOGLE_API_KEY")
    kafka_bootstrap = _secret_lookup("KAFKA_BOOTSTRAP")
    auth_token = _secret_lookup("API_AUTH_TOKEN")
    return Settings(
        gemini_api_key=api_key,
        gemini_model=_read_str("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_embedding_model=_read_str("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        gemini_embedding_dim=_read_int("GEMINI_EMBEDDING_DIM", 384, minimum=64),
        embedding_provider=_read_str("EMBEDDING_PROVIDER", "auto"),
        llm_provider=_read_str("LLM_PROVIDER", "auto"),
        local_embedding_model=_read_str("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        max_agent_iterations=_read_int("MAX_AGENT_ITERATIONS", 3, minimum=1),
        default_top_k=_read_int("DEFAULT_TOP_K", 6, minimum=1),
        default_bucket_seconds=_read_int("DEFAULT_BUCKET_SECONDS", 10, minimum=1),
        default_stream_events=_read_int("DEFAULT_STREAM_EVENTS", 1000, minimum=10),
        kafka_bootstrap=kafka_bootstrap,
        kafka_topic=_read_str("KAFKA_TOPIC", "app-logs"),
        host=_read_str("HOST", "127.0.0.1"),
        port=_read_int("PORT", 8501, minimum=1),
        cors_allow_origins=_read_str("CORS_ALLOW_ORIGINS", "*"),
        api_auth_token=auth_token,
    )
