"""
api_docs.py
===========
Prefix-aware Swagger UI / ReDoc factory plus shared FastAPI RAG/RCA router
protected by JWT/HMAC Bearer Authentication, Role-Based Access Control (RBAC),
user management, and live BYOK (`X-Gemini-Api-Key`) support.
"""

from __future__ import annotations

import hmac
import html
from typing import Annotated, Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from auth import (
    SUPPORTED_BYOK_PROVIDERS,
    AuthenticatedUser,
    AuthError,
    get_auth_manager,
    verify_provider_api_key,
)
from config import get_settings
from rag_service import get_rag_service

_DOCS_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title} - Swagger UI</title>
<link type="text/css" rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
<link rel="shortcut icon" href="https://fastapi.tiangolo.com/img/favicon.png">
</head>
<body>
<div id="swagger-ui"></div>
<script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
<script>
(function () {{
  // "/docs" -> "/", "/~/+/docs" (Streamlit Community Cloud) -> "/~/+/".
  var base = window.location.pathname.replace(/\\/docs\\/?$/, "/");
  var specUrl = base + "openapi.json";
  var serverUrl = base === "/" ? "/" : base.replace(/\\/$/, "");

  fetch(specUrl, {{ credentials: "same-origin" }})
    .then(function (response) {{
      if (!response.ok) {{
        throw new Error("HTTP " + response.status + " fetching " + specUrl);
      }}
      return response.json();
    }})
    .then(function (spec) {{
      spec.servers = [{{ url: serverUrl }}];
      window.ui = SwaggerUIBundle({{
        spec: spec,
        dom_id: "#swagger-ui",
        layout: "BaseLayout",
        deepLinking: true,
        showExtensions: true,
        showCommonExtensions: true,
        presets: [
          SwaggerUIBundle.presets.apis,
          SwaggerUIBundle.SwaggerUIStandalonePreset
        ]
      }});
    }})
    .catch(function (error) {{
      var pre = document.createElement("pre");
      pre.style.cssText = "color:#b91c1c;white-space:pre-wrap;padding:1rem";
      pre.textContent =
        "Failed to load OpenAPI document from " + specUrl + ": " + error;
      var root = document.getElementById("swagger-ui");
      root.textContent = "";
      root.appendChild(pre);
    }});
}})();
</script>
</body>
</html>
"""

_BEARER_SCHEME = HTTPBearer(auto_error=False)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)
    email: str = Field(default="", max_length=120)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class AdminCreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)
    email: str = Field(default="", max_length=120)
    role: str = Field(default="analyst", pattern="^(viewer|analyst|admin)$")


class AdminUpdateUserRequest(BaseModel):
    role: Optional[str] = Field(default=None, pattern="^(viewer|analyst|admin)$")
    is_active: Optional[bool] = None


class BYOKVerifyRequest(BaseModel):
    provider: str = Field(default="gemini", pattern="^(gemini|groq|openrouter)$")
    api_key: Optional[str] = None
    model: Optional[str] = None


class SimulateStreamRequest(BaseModel):
    n_events: int = Field(default=1000, ge=20, le=20000)
    strategy: str = Field(default="tumbling", pattern="^(tumbling|session)$")
    bucket_seconds: int = Field(default=10, ge=1, le=300)
    seed: Optional[int] = Field(default=42)
    use_kafka_if_configured: bool = Field(default=False)


class IngestLogsRequest(BaseModel):
    raw_text: str = Field(..., min_length=1, description="JSON array, JSONL, or plain log lines.")
    default_service: str = Field(default="custom-service", min_length=1, max_length=120)
    default_version: str = Field(default="v1.0.0", min_length=1, max_length=64)
    strategy: Optional[str] = Field(default=None, pattern="^(tumbling|session)$")
    bucket_seconds: Optional[int] = Field(default=None, ge=1, le=300)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=50)
    service: Optional[str] = None
    since: Optional[str] = None
    until: Optional[str] = None
    deploy_version: Optional[str] = None


class RCARequest(BaseModel):
    question: str = Field(..., min_length=3)
    split_time: Optional[str] = None
    max_iterations: Optional[int] = Field(default=None, ge=1, le=6)
    top_k: Optional[int] = Field(default=None, ge=1, le=25)


def _get_current_user(
    credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(_BEARER_SCHEME)],
) -> AuthenticatedUser:
    settings = get_settings()
    if not settings.auth_enabled:
        return AuthenticatedUser(
            id=0,
            username="anonymous-admin",
            email="",
            role="admin",
            is_active=True,
            created_at="",
        )

    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide Bearer token from /api/auth/login.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials.strip()
    if settings.api_auth_token and hmac.compare_digest(token, settings.api_auth_token):
        return AuthenticatedUser(
            id=0,
            username="service-token",
            email="",
            role="admin",
            is_active=True,
            created_at="",
        )

    try:
        return get_auth_manager().verify_token(token)
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def _require_permission(permission: str):
    def _dep(user: Annotated[AuthenticatedUser, Depends(_get_current_user)]) -> AuthenticatedUser:
        if not user.can(permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Forbidden: role '{user.role}' lacks permission '{permission}'.",
            )
        return user

    return _dep


def _resolve_byok_headers(
    x_llm_provider: Annotated[Optional[str], Header(alias="X-LLM-Provider")] = None,
    x_llm_model: Annotated[Optional[str], Header(alias="X-LLM-Model")] = None,
    x_llm_api_key: Annotated[Optional[str], Header(alias="X-LLM-Api-Key")] = None,
    x_gemini_api_key: Annotated[Optional[str], Header(alias="X-Gemini-Api-Key")] = None,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    api_key = (x_llm_api_key or x_gemini_api_key or "").strip() or None
    if not api_key:
        return None, None, None
    provider = (x_llm_provider or ("gemini" if x_gemini_api_key else "gemini")).strip().lower()
    if provider not in SUPPORTED_BYOK_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid X-LLM-Provider '{provider}'. Use one of: {', '.join(SUPPORTED_BYOK_PROVIDERS)}.",
        )
    model = x_llm_model.strip() if x_llm_model and x_llm_model.strip() else None
    return api_key, provider, model


def register_rag_routes(api: FastAPI) -> FastAPI:
    """Attach auth, RBAC, BYOK, and Agentic RAG endpoints onto `api`."""

    @api.get("/api/health", tags=["Health"])
    def api_health() -> dict[str, Any]:
        settings = get_settings()
        svc = get_rag_service()
        return {
            "status": "ok",
            "auth_enabled": settings.auth_enabled,
            "rows": len(svc.index.chunks),
            "chunks": len(svc.index.chunks),
            "gemini_configured": settings.has_gemini_key,
            "llm_configured": settings.has_any_llm_key,
            "llm_provider": settings.resolved_llm_provider,
        }

    # --- Auth & User Management -----------------------------------------------

    @api.post("/api/auth/register", tags=["Authentication"])
    def api_auth_register(req: RegisterRequest) -> dict[str, Any]:
        auth = get_auth_manager()
        try:
            user = auth.register_user(req.username, req.password, email=req.email)
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        token = auth.issue_token(user)
        return {"access_token": token, "token_type": "bearer", "user": user.to_dict()}

    @api.post("/api/auth/login", tags=["Authentication"])
    def api_auth_login(req: LoginRequest) -> dict[str, Any]:
        auth = get_auth_manager()
        try:
            user = auth.authenticate(req.username, req.password)
        except AuthError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        token = auth.issue_token(user)
        return {"access_token": token, "token_type": "bearer", "user": user.to_dict()}

    @api.get("/api/auth/me", tags=["Authentication"])
    def api_auth_me(user: Annotated[AuthenticatedUser, Depends(_get_current_user)]) -> dict[str, Any]:
        return {"user": user.to_dict()}

    @api.get("/api/auth/users", tags=["Authorization (Admin)"])
    def api_admin_list_users(
        _admin: Annotated[AuthenticatedUser, Depends(_require_permission("users:manage"))],
    ) -> dict[str, Any]:
        auth = get_auth_manager()
        return {
            "users": [u.to_dict() for u in auth.list_users()],
            "audit_events": auth.list_audit_events(limit=50),
        }

    @api.post("/api/auth/users", tags=["Authorization (Admin)"])
    def api_admin_create_user(
        req: AdminCreateUserRequest,
        admin: Annotated[AuthenticatedUser, Depends(_require_permission("users:manage"))],
    ) -> dict[str, Any]:
        auth = get_auth_manager()
        try:
            created = auth.create_user(
                username=req.username,
                password=req.password,
                email=req.email,
                role=req.role,
                actor=admin.username,
            )
        except (AuthError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"user": created.to_dict()}

    @api.patch("/api/auth/users/{username}", tags=["Authorization (Admin)"])
    def api_admin_update_user(
        username: str,
        req: AdminUpdateUserRequest,
        admin: Annotated[AuthenticatedUser, Depends(_require_permission("users:manage"))],
    ) -> dict[str, Any]:
        auth = get_auth_manager()
        try:
            updated = auth.update_user(
                username,
                role=req.role,
                is_active=req.is_active,
                actor=admin.username,
            )
        except AuthError as exc:
            status_code = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        return {"user": updated.to_dict()}

    # --- BYOK Verification ----------------------------------------------------

    @api.post("/api/byok/verify", tags=["BYOK"])
    def api_byok_verify(
        user: Annotated[AuthenticatedUser, Depends(_require_permission("byok:use"))],
        req: Optional[BYOKVerifyRequest] = None,
        byok: Annotated[tuple[Optional[str], Optional[str], Optional[str]], Depends(_resolve_byok_headers)] = (
            None,
            None,
            None,
        ),
    ) -> dict[str, Any]:
        hdr_key, hdr_provider, hdr_model = byok
        candidate_key = (hdr_key or (req.api_key if req else None) or "").strip()
        provider = hdr_provider or (req.provider if req else "gemini")
        model = hdr_model or (req.model if req else None)

        res = verify_provider_api_key(provider, candidate_key, model_name=model)
        if not res["valid"]:
            raise HTTPException(status_code=400, detail=res.get("error", "Invalid API key."))
        get_auth_manager().log_audit(user.username, "byok:verify", f"Verified {provider} key")
        return res

    # --- Protected RAG & Telemetry Endpoints ----------------------------------

    @api.get("/api/status", tags=["Telemetry"])
    def api_status(
        _user: Annotated[AuthenticatedUser, Depends(_require_permission("logs:read"))],
        byok: Annotated[tuple[Optional[str], Optional[str], Optional[str]], Depends(_resolve_byok_headers)] = (
            None,
            None,
            None,
        ),
    ) -> dict[str, Any]:
        api_key, provider, model = byok
        return get_rag_service().status(api_key=api_key, provider=provider, model=model)

    @api.get("/api/items", tags=["Chunks"])
    def api_items(
        _user: Annotated[AuthenticatedUser, Depends(_require_permission("logs:read"))],
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> dict[str, Any]:
        svc = get_rag_service()
        chunks = svc.list_chunks(limit=limit, include_events=False)
        return {"items": chunks, "total": len(svc.index.chunks)}

    @api.get("/api/chunks", tags=["Chunks"])
    def api_chunks(
        _user: Annotated[AuthenticatedUser, Depends(_require_permission("logs:read"))],
        service: Optional[str] = None,
        deploy_version: Optional[str] = None,
        errors_only: bool = False,
        include_events: bool = False,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> dict[str, Any]:
        svc = get_rag_service()
        rows = svc.list_chunks(
            service=service,
            deploy_version=deploy_version,
            errors_only=errors_only,
            include_events=include_events,
            limit=limit,
        )
        return {"chunks": rows, "count": len(rows)}

    @api.post("/api/ingest/simulate", tags=["Ingestion"])
    def api_ingest_simulate(
        req: SimulateStreamRequest,
        admin: Annotated[AuthenticatedUser, Depends(_require_permission("stream:rebuild"))],
    ) -> dict[str, Any]:
        get_auth_manager().log_audit(admin.username, "stream:rebuild", f"n={req.n_events}, strategy={req.strategy}")
        return get_rag_service().rebuild_simulated_stream(
            n_events=req.n_events,
            strategy=req.strategy,
            bucket_seconds=req.bucket_seconds,
            seed=req.seed,
            use_kafka_if_configured=req.use_kafka_if_configured,
        )

    @api.post("/api/ingest/logs", tags=["Ingestion"])
    def api_ingest_logs(
        req: IngestLogsRequest,
        user: Annotated[AuthenticatedUser, Depends(_require_permission("logs:ingest"))],
        byok: Annotated[tuple[Optional[str], Optional[str], Optional[str]], Depends(_resolve_byok_headers)] = (
            None,
            None,
            None,
        ),
    ) -> dict[str, Any]:
        api_key, provider, model = byok
        if api_key and not user.can("byok:use"):
            raise HTTPException(status_code=403, detail="Role cannot use BYOK keys.")
        try:
            res = get_rag_service().ingest_logs(
                raw_text=req.raw_text,
                default_service=req.default_service,
                default_version=req.default_version,
                strategy=req.strategy,
                bucket_seconds=req.bucket_seconds,
                api_key=api_key,
                provider=provider,
                model=model,
            )
            get_auth_manager().log_audit(user.username, "logs:ingest", f"events={res['ingested_events']}")
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid log payload: {exc}") from exc

    @api.post("/api/retrieve", tags=["Retrieval"])
    def api_retrieve(
        req: RetrieveRequest,
        user: Annotated[AuthenticatedUser, Depends(_require_permission("rag:search"))],
        byok: Annotated[tuple[Optional[str], Optional[str], Optional[str]], Depends(_resolve_byok_headers)] = (
            None,
            None,
            None,
        ),
    ) -> dict[str, Any]:
        raw_key, raw_provider, raw_model = byok
        allowed = bool(raw_key and user.can("byok:use"))
        hits = get_rag_service().retrieve(
            query=req.query,
            top_k=req.top_k,
            service=req.service,
            since=req.since,
            until=req.until,
            deploy_version=req.deploy_version,
            api_key=raw_key if allowed else None,
            provider=raw_provider if allowed else None,
            model=raw_model if allowed else None,
        )
        return {"query": req.query, "count": len(hits), "byok_active": allowed, "results": hits}

    @api.post("/api/rca", tags=["Agentic RCA"])
    def api_rca(
        req: RCARequest,
        user: Annotated[AuthenticatedUser, Depends(_require_permission("rag:investigate"))],
        byok: Annotated[tuple[Optional[str], Optional[str], Optional[str]], Depends(_resolve_byok_headers)] = (
            None,
            None,
            None,
        ),
    ) -> dict[str, Any]:
        api_key, provider, model = byok
        get_auth_manager().log_audit(
            user.username,
            "rag:investigate",
            f"byok={bool(api_key)} provider={provider or 'server'} question={req.question[:60]}",
        )
        return get_rag_service().investigate(
            question=req.question,
            split_time=req.split_time,
            max_iterations=req.max_iterations,
            top_k=req.top_k,
            api_key=api_key,
            provider=provider,
            model=model,
        )

    return api


def create_api(title: str, **kwargs: Any) -> FastAPI:
    """Create a FastAPI app with prefix-aware docs at `/docs` and `/redoc`."""
    api = FastAPI(title=title, docs_url=None, redoc_url=None, **kwargs)
    settings = get_settings()
    origins = settings.cors_origins_list
    api.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    safe_title = html.escape(title, quote=True)

    @api.get("/docs", include_in_schema=False)
    async def swagger_ui() -> HTMLResponse:
        return HTMLResponse(_DOCS_TEMPLATE.format(title=safe_title))

    @api.get("/redoc", include_in_schema=False)
    async def redoc() -> HTMLResponse:
        return get_redoc_html(
            openapi_url="openapi.json",
            title=f"{title} - ReDoc",
        )

    return api


def create_rag_api(title: str = "Agentic Log RCA API", **kwargs: Any) -> FastAPI:
    """Build a complete FastAPI app with prefix-aware docs + Auth/RBAC/BYOK/RAG routes."""
    api = create_api(title=title, **kwargs)
    return register_rag_routes(api)
