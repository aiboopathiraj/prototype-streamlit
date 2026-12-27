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
import json
from typing import Annotated, Any, Optional
from urllib.parse import parse_qs

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html
from fastapi.responses import HTMLResponse
from fastapi.security import (
    APIKeyHeader,
    APIKeyQuery,
    HTTPAuthorizationCredentials,
    HTTPBearer,
    OAuth2PasswordBearer,
)
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

import rag_service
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
<link type="text/css" rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui.css">
<link rel="shortcut icon" href="https://fastapi.tiangolo.com/img/favicon.png">
</head>
<body>
<div id="swagger-ui"><p style="padding:1rem;font-family:sans-serif;color:#64748b">Loading Swagger UI...</p></div>
<script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui-bundle.js" onerror="window.__swaggerAssetError='Failed to load swagger-ui-bundle.js from CDN'"></script>
<script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui-standalone-preset.js" onerror="window.__swaggerAssetError='Failed to load swagger-ui-standalone-preset.js from CDN'"></script>
<script>
(function () {{
  var root = document.getElementById("swagger-ui");
  if (window.__swaggerAssetError || typeof SwaggerUIBundle === "undefined") {{
    root.innerHTML = "<pre style='color:#b91c1c;padding:1rem'>" + (window.__swaggerAssetError || "SwaggerUIBundle failed to load.") + "</pre>";
    return;
  }}

  // "/docs" -> "", "/~/+/docs" (Streamlit Community Cloud) -> "/~/+".
  var base = window.location.pathname.replace(/\\/docs\\/?$/, "/");
  var prefix = base === "/" ? "" : base.replace(/\\/$/, "");
  var isCloudProxy =
    window.location.hostname.endsWith(".streamlit.app") ||
    window.location.pathname.indexOf("/~/+/") === 0;
  var spec = {spec_json};
  spec.servers = [{{ url: prefix || "/" }}];

  if (
    spec.components &&
    spec.components.securitySchemes &&
    spec.components.securitySchemes.OAuth2PasswordBearer &&
    spec.components.securitySchemes.OAuth2PasswordBearer.flows &&
    spec.components.securitySchemes.OAuth2PasswordBearer.flows.password
  ) {{
    spec.components.securitySchemes.OAuth2PasswordBearer.flows.password.tokenUrl =
      prefix + "/api/auth/token";
  }}

  // On Streamlit Community Cloud the edge proxy strips Authorization and every custom
  // X-* request header before the request reaches FastAPI, so a header token can never
  // authenticate there. Move it into the query string instead (the backend accepts
  // ?access_token=<jwt>; Swagger UI's APIKeyQuery "CloudAccessToken" scheme does too).
  function withAccessToken(url, token) {{
    try {{
      var u = new URL(url, window.location.href);
      u.searchParams.set("access_token", token);
      return u.toString();
    }} catch (err) {{
      return url + (url.indexOf("?") === -1 ? "?" : "&") + "access_token=" + encodeURIComponent(token);
    }}
  }}

  window.ui = SwaggerUIBundle({{
    spec: spec,
    dom_id: "#swagger-ui",
    layout: "BaseLayout",
    deepLinking: true,
    persistAuthorization: true,
    tryItOutEnabled: true,
    showExtensions: true,
    showCommonExtensions: true,
    presets: [
      SwaggerUIBundle.presets.apis,
      typeof SwaggerUIStandalonePreset !== "undefined"
        ? SwaggerUIStandalonePreset
        : SwaggerUIBundle.SwaggerUIStandalonePreset
    ],
    requestInterceptor: function (req) {{
      req.credentials = "same-origin";
      var headers = req.headers || {{}};
      req.headers = headers;
      var authKey = Object.prototype.hasOwnProperty.call(headers, "Authorization")
        ? "Authorization"
        : (Object.prototype.hasOwnProperty.call(headers, "authorization") ? "authorization" : null);
      var auth = authKey ? headers[authKey] : "";
      var token = "";
      if (typeof auth === "string" && /^Bearer\\s+/i.test(auth)) {{
        // Also repairs a pasted "Bearer Bearer <token>" from HTTPBearer Authorize.
        token = auth.replace(/^(?:Bearer\\s+)+/i, "").trim();
      }}
      var apiKey = headers["X-Auth-Token"] || headers["x-auth-token"] || "";
      if (!token && typeof apiKey === "string") {{
        token = apiKey.trim();
      }}
      if (token) {{
        if (isCloudProxy) {{
          req.url = withAccessToken(req.url, token);
          delete headers.Authorization;
          delete headers.authorization;
          delete headers["X-Auth-Token"];
          delete headers["x-auth-token"];
        }} else if (authKey) {{
          headers.Authorization = "Bearer " + token;
          delete headers.authorization;
        }}
      }} else if (isCloudProxy && authKey && /^Basic\\s+/i.test(auth)) {{
        // Swagger's OAuth2 password flow (basic passwordType) sends an empty
        // "Authorization: Basic Og==" on the token request; drop it on Cloud.
        delete headers.Authorization;
        delete headers.authorization;
      }}
      return req;
    }}
  }});
}})();
</script>
</body>
</html>
"""

_X_AUTH_TOKEN_SCHEME = APIKeyHeader(name="X-Auth-Token", auto_error=False)
_ACCESS_TOKEN_QUERY = APIKeyQuery(
    name="access_token",
    scheme_name="CloudAccessToken",
    description=(
        "JWT in the query string. Swagger UI uses it automatically on Streamlit Community Cloud, "
        "whose edge proxy strips Authorization and custom X-* request headers."
    ),
    auto_error=False,
)
_BEARER_SCHEME = HTTPBearer(auto_error=False)
_OAUTH2_SCHEME = OAuth2PasswordBearer(tokenUrl="api/auth/token", auto_error=False)

# Streamlit Community Cloud's edge proxy replaces these backend statuses with a generic
# "500 Internal server error." (text/plain). See _remap_cloud_status() below.
_CLOUD_MASKED_STATUSES = frozenset({401, 403, 422, 429})


def _is_cloud_proxied(request: Request) -> bool:
    """True when the request reached FastAPI through Streamlit Community Cloud's proxy."""
    host = (request.headers.get("host") or "").strip().lower().split(":", 1)[0]
    return host.endswith(".streamlit.app")


def _remap_cloud_status(request: Request, response: Any) -> Any:
    """Return 400 instead of 401/403/422/429 for Community Cloud requests.

    The Cloud edge proxy allows only a safelist of status codes through (200/201/204,
    3xx, 400, 404, 405, 409, 502). Anything else - including every auth failure - is
    rewritten to 500 text/plain "Internal server error.", hiding the JSON detail from
    Swagger UI and API clients. 400 keeps the original JSON body intact.
    """
    if _is_cloud_proxied(request) and response.status_code in _CLOUD_MASKED_STATUSES:
        response.status_code = 400
        if "www-authenticate" in response.headers:
            del response.headers["www-authenticate"]
    return response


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
    x_auth_token: Annotated[Optional[str], Depends(_X_AUTH_TOKEN_SCHEME)],
    bearer_creds: Annotated[Optional[HTTPAuthorizationCredentials], Depends(_BEARER_SCHEME)],
    oauth2_token: Annotated[Optional[str], Depends(_OAUTH2_SCHEME)],
    access_token: Annotated[Optional[str], Depends(_ACCESS_TOKEN_QUERY)],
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

    raw_token = (
        x_auth_token
        or oauth2_token
        or (bearer_creds.credentials if bearer_creds else None)
        or access_token
    )
    if not raw_token or not raw_token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "Authentication required. Click Authorize, or send access_token (query), "
                "X-Auth-Token, or Authorization: Bearer."
            ),
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = raw_token.strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()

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
        svc = rag_service._SERVICE_INSTANCE
        chunk_count = len(svc.index.chunks) if svc is not None else 0
        return {
            "status": "ok",
            "auth_enabled": settings.auth_enabled,
            "initialized": svc is not None,
            "rows": chunk_count,
            "chunks": chunk_count,
            "gemini_configured": settings.has_gemini_key,
            "llm_configured": settings.has_any_llm_key,
            "llm_provider": settings.resolved_llm_provider,
        }

    # --- Auth & User Management -----------------------------------------------

    @api.post("/api/auth/token", tags=["Authentication"], include_in_schema=False)
    async def api_auth_oauth2_token(request: Request) -> dict[str, Any]:
        """OAuth2 Password flow endpoint backing Swagger UI's Authorize button."""
        body_bytes = await request.body()
        content_type = request.headers.get("content-type", "").lower()
        username = ""
        password = ""

        if "application/json" in content_type:
            try:
                data = json.loads(body_bytes.decode("utf-8") or "{}")
                username = str(data.get("username", ""))
                password = str(data.get("password", ""))
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON login payload.") from exc
        else:
            parsed = parse_qs(body_bytes.decode("utf-8"))
            username = (parsed.get("username") or [""])[0]
            password = (parsed.get("password") or [""])[0]

        auth = get_auth_manager()
        try:
            user = auth.authenticate(username, password)
        except AuthError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        token = auth.issue_token(user)
        return {"access_token": token, "token_type": "bearer"}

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


def configure_api_docs(api: FastAPI, title: Optional[str] = None) -> FastAPI:
    """Configure CORS and prefix-aware `/docs` and `/redoc` on a FastAPI instance."""
    resolved_title = title or getattr(api, "title", "Agentic Log RCA API")
    settings = get_settings()
    origins = settings.cors_origins_list
    api.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    safe_title = html.escape(resolved_title, quote=True)

    @api.exception_handler(StarletteHTTPException)
    async def _cloud_http_exception(request: Request, exc: StarletteHTTPException) -> Any:
        return _remap_cloud_status(request, await http_exception_handler(request, exc))

    @api.exception_handler(RequestValidationError)
    async def _cloud_validation_exception(request: Request, exc: RequestValidationError) -> Any:
        return _remap_cloud_status(request, await request_validation_exception_handler(request, exc))

    @api.get("/docs", include_in_schema=False)
    async def swagger_ui() -> HTMLResponse:
        spec_json = json.dumps(api.openapi()).replace("</", "<\\/")
        return HTMLResponse(_DOCS_TEMPLATE.format(title=safe_title, spec_json=spec_json))

    @api.get("/redoc", include_in_schema=False)
    async def redoc() -> HTMLResponse:
        return get_redoc_html(
            openapi_url="openapi.json",
            title=f"{resolved_title} - ReDoc",
        )

    return api


def configure_rag_api(api: FastAPI, title: Optional[str] = None) -> FastAPI:
    """Attach docs, CORS, and all Auth/RBAC/BYOK/RAG routes to an existing FastAPI app."""
    configure_api_docs(api, title=title)
    return register_rag_routes(api)


def create_api(title: str, **kwargs: Any) -> FastAPI:
    """Create a FastAPI app with prefix-aware docs at `/docs` and `/redoc`."""
    api = FastAPI(title=title, docs_url=None, redoc_url=None, **kwargs)
    return configure_api_docs(api, title=title)


def create_rag_api(title: str = "Agentic Log RCA API", **kwargs: Any) -> FastAPI:
    """Build a complete FastAPI app with prefix-aware docs + Auth/RBAC/BYOK/RAG routes."""
    api = create_api(title=title, **kwargs)
    return register_rag_routes(api)
