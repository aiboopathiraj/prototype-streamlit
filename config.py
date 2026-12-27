"""
config.py
=========
Centralized environment configuration for local `.env`, OS env vars,
and Streamlit Community Cloud `st.secrets`. Supports Gemini, Groq, and OpenRouter.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

_ENV_PATH = Path(__file__).resolve().with_name(".env")
_EPHEMERAL_AUTH_SECRET = secrets.token_urlsafe(32)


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

        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj is not None and key in secrets_obj:
            val = str(secrets_obj[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return None


def _read_str(key: str, default: str) -> str:
    val = _secret_lookup(key)
    return val if val is not None else default


def _read_bool(key: str, default: bool) -> bool:
    val = _secret_lookup(key)
    if val is None:
        return default
    return val.lower() in {"1", "true", "yes", "on"}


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
    groq_api_key: Optional[str] = None
    groq_model: str = "llama-3.1-8b-instant"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    openrouter_api_key: Optional[str] = None
    openrouter_model: str = "openrouter/free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    auth_enabled: bool = True
    auth_db_path: str = "auth.db"
    auth_secret_key: str = _EPHEMERAL_AUTH_SECRET
    auth_secret_explicit: bool = False
    auth_token_ttl_minutes: int = 720
    auth_allow_signup: bool = True
    auth_default_signup_role: str = "analyst"
    auth_admin_username: str = "admin"
    auth_admin_password: Optional[str] = None

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self.openrouter_api_key)

    @property
    def has_any_llm_key(self) -> bool:
        return self.resolved_llm_provider != "stub"

    @property
    def resolved_llm_provider(self) -> str:
        mode = self.llm_provider.lower()
        if mode in {"stub", "offline"}:
            return "stub"
        if mode == "gemini":
            return "gemini" if self.has_gemini_key else "stub"
        if mode == "groq":
            return "groq" if self.has_groq_key else "stub"
        if mode == "openrouter":
            return "openrouter" if self.has_openrouter_key else "stub"
        if self.has_gemini_key:
            return "gemini"
        if self.has_groq_key:
            return "groq"
        if self.has_openrouter_key:
            return "openrouter"
        return "stub"

    @property
    def active_llm_model(self) -> str:
        provider = self.resolved_llm_provider
        if provider == "gemini":
            return self.gemini_model
        if provider == "groq":
            return self.groq_model
        if provider == "openrouter":
            return self.openrouter_model
        return "deterministic-offline"

    @property
    def resolved_embedding_provider(self) -> str:
        mode = self.embedding_provider.lower()
        if mode in {"hashing", "offline"}:
            return "hashing"
        if mode == "local":
            return "local"
        if mode == "gemini":
            return "gemini" if self.has_gemini_key else "hashing"
        if self.resolved_llm_provider == "gemini" and self.has_gemini_key:
            return "gemini"
        return "hashing"

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]
        return origins or ["*"]

    def with_byok(
        self,
        provider: str,
        api_key: str,
        model: Optional[str] = None,
    ) -> "Settings":
        """Return derived Settings bound to a user's BYOK provider, key, and optional model."""
        clean_provider = provider.strip().lower()
        clean_key = api_key.strip()
        clean_model = model.strip() if model and model.strip() else None

        if clean_provider == "groq":
            return replace(
                self,
                groq_api_key=clean_key,
                groq_model=clean_model or self.groq_model,
                llm_provider="groq",
                embedding_provider="hashing",
            )
        if clean_provider == "openrouter":
            return replace(
                self,
                openrouter_api_key=clean_key,
                openrouter_model=clean_model or self.openrouter_model,
                llm_provider="openrouter",
                embedding_provider="hashing",
            )
        return replace(
            self,
            gemini_api_key=clean_key,
            gemini_model=clean_model or self.gemini_model,
            llm_provider="gemini",
            embedding_provider="gemini",
        )

    def with_gemini_key(self, api_key: str) -> "Settings":
        return self.with_byok("gemini", api_key)


def get_settings() -> Settings:
    """Load and return fresh Settings."""
    _load_dotenv_file()
    api_key = _secret_lookup("GEMINI_API_KEY") or _secret_lookup("GOOGLE_API_KEY")
    groq_key = _secret_lookup("GROQ_API_KEY")
    openrouter_key = _secret_lookup("OPENROUTER_API_KEY")
    kafka_bootstrap = _secret_lookup("KAFKA_BOOTSTRAP")
    auth_token = _secret_lookup("API_AUTH_TOKEN")
    raw_auth_secret = _secret_lookup("AUTH_SECRET_KEY")
    auth_secret = raw_auth_secret or _EPHEMERAL_AUTH_SECRET
    admin_password = _secret_lookup("AUTH_ADMIN_PASSWORD")
    signup_role = _read_str("AUTH_DEFAULT_SIGNUP_ROLE", "analyst").lower()
    if signup_role not in {"viewer", "analyst"}:
        signup_role = "analyst"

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
        groq_api_key=groq_key,
        groq_model=_read_str("GROQ_MODEL", "llama-3.1-8b-instant"),
        groq_base_url=_read_str("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        openrouter_api_key=openrouter_key,
        openrouter_model=_read_str("OPENROUTER_MODEL", "openrouter/free"),
        openrouter_base_url=_read_str("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        auth_enabled=_read_bool("AUTH_ENABLED", True),
        auth_db_path=_read_str("AUTH_DB_PATH", "auth.db"),
        auth_secret_key=auth_secret,
        auth_secret_explicit=bool(raw_auth_secret),
        auth_token_ttl_minutes=_read_int("AUTH_TOKEN_TTL_MINUTES", 720, minimum=5),
        auth_allow_signup=_read_bool("AUTH_ALLOW_SIGNUP", True),
        auth_default_signup_role=signup_role,
        auth_admin_username=_read_str("AUTH_ADMIN_USERNAME", "admin"),
        auth_admin_password=admin_password,
    )
