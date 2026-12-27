"""
api_docs.py
===========
Prefix-aware Swagger UI / ReDoc factory plus shared FastAPI RAG/RCA router.

Supports both root hosting (`/docs`, `/api/*`) and Streamlit Community Cloud
iframe hosting (`/~/+/docs`, `/~/+/api/*`).
"""

from __future__ import annotations

import html
import hmac
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_redoc_html
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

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


def _require_optional_bearer(authorization: Optional[str] = Header(default=None)) -> None:
    """Enforce Bearer auth on write/query routes only when API_AUTH_TOKEN is set."""
    expected = get_settings().api_auth_token
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
        )
    provided = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API token",
        )


def register_rag_routes(api: FastAPI) -> FastAPI:
    """Attach the production Agentic RAG & telemetry API routes onto `api`."""

    @api.get("/api/health", tags=["Health"])
    def api_health() -> dict[str, Any]:
        st = get_rag_service().status()
        return {
            "status": "ok",
            "rows": st["total_chunks"],
            "chunks": st["total_chunks"],
            "events": st["raw_events_count"],
            "services": st["services"],
            "gemini_configured": st["gemini_configured"],
            "llm_provider": st["llm_provider"],
            "embedding_provider": st["embedding_provider"],
        }

    @api.get("/api/status", tags=["Telemetry"])
    def api_status() -> dict[str, Any]:
        return get_rag_service().status()

    @api.get("/api/items", tags=["Chunks"])
    def api_items(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        svc = get_rag_service()
        chunks = svc.list_chunks(limit=limit, include_events=False)
        return {"items": chunks, "total": len(svc.index.chunks)}

    @api.get("/api/chunks", tags=["Chunks"])
    def api_chunks(
        service: Optional[str] = None,
        deploy_version: Optional[str] = None,
        errors_only: bool = False,
        include_events: bool = False,
        limit: int = Query(default=100, ge=1, le=500),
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

    @api.post("/api/ingest/simulate", tags=["Ingestion"], dependencies=[Depends(_require_optional_bearer)])
    def api_ingest_simulate(req: SimulateStreamRequest) -> dict[str, Any]:
        return get_rag_service().rebuild_simulated_stream(
            n_events=req.n_events,
            strategy=req.strategy,
            bucket_seconds=req.bucket_seconds,
            seed=req.seed,
            use_kafka_if_configured=req.use_kafka_if_configured,
        )

    @api.post("/api/ingest/logs", tags=["Ingestion"], dependencies=[Depends(_require_optional_bearer)])
    def api_ingest_logs(req: IngestLogsRequest) -> dict[str, Any]:
        try:
            return get_rag_service().ingest_logs(
                raw_text=req.raw_text,
                default_service=req.default_service,
                default_version=req.default_version,
                strategy=req.strategy,
                bucket_seconds=req.bucket_seconds,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid log payload: {exc}") from exc

    @api.post("/api/retrieve", tags=["Retrieval"], dependencies=[Depends(_require_optional_bearer)])
    def api_retrieve(req: RetrieveRequest) -> dict[str, Any]:
        hits = get_rag_service().retrieve(
            query=req.query,
            top_k=req.top_k,
            service=req.service,
            since=req.since,
            until=req.until,
            deploy_version=req.deploy_version,
        )
        return {"query": req.query, "count": len(hits), "results": hits}

    @api.post("/api/rca", tags=["Agentic RCA"], dependencies=[Depends(_require_optional_bearer)])
    def api_rca(req: RCARequest) -> dict[str, Any]:
        return get_rag_service().investigate(
            question=req.question,
            split_time=req.split_time,
            max_iterations=req.max_iterations,
            top_k=req.top_k,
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
    """Build a complete FastAPI app with prefix-aware docs + RAG/RCA routes."""
    api = create_api(title=title, **kwargs)
    return register_rag_routes(api)
