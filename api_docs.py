"""Prefix-aware Swagger UI / ReDoc routes for the FastAPI API.

Streamlit Community Cloud serves the public ``/`` as its own shell and proxies
the actual app under ``/~/+/`` (its iframe route), stripping that prefix before
forwarding to the app. FastAPI's stock docs page asks the browser for the
absolute URL ``/openapi.json`` and calls ``/api/*`` at the origin root, which
lands on the Cloud shell rather than the app.

The docs page below derives its mount prefix from ``window.location.pathname``
so the same API works both at ``/docs`` (local/self-hosted/uvicorn) and at
``/~/+/docs`` (Streamlit Community Cloud). It fetches
``<prefix>/openapi.json`` and tells Swagger UI to send "Try it out" requests to
``<prefix>``, e.g. ``/~/+/api/health`` on Community Cloud.
"""

from __future__ import annotations

import html
from typing import Any

from fastapi import FastAPI
from fastapi.openapi.docs import get_redoc_html
from fastapi.responses import HTMLResponse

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


def create_api(title: str, **kwargs: Any) -> FastAPI:
    """Create a FastAPI app with prefix-aware docs at ``/docs`` and ``/redoc``.

    ``/openapi.json`` stays at FastAPI's default path. Extra keyword arguments
    (for example ``lifespan=``) are passed through to :class:`FastAPI`.
    """
    api = FastAPI(title=title, docs_url=None, redoc_url=None, **kwargs)
    safe_title = html.escape(title, quote=True)

    @api.get("/docs", include_in_schema=False)
    async def swagger_ui() -> HTMLResponse:
        return HTMLResponse(_DOCS_TEMPLATE.format(title=safe_title))

    @api.get("/redoc", include_in_schema=False)
    async def redoc() -> HTMLResponse:
        # Relative spec URL works at both /redoc and /~/+/redoc.
        return get_redoc_html(
            openapi_url="openapi.json",
            title=f"{title} - ReDoc",
        )

    return api
