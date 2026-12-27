# Real-Time RAG for Streaming Logs (RCA Agent)

A working reference implementation of:

```
Kafka → Flink → Embeddings → Milvus/Elasticsearch (hybrid) → LangGraph Agent → LLM
```

applied to root-cause analysis on high-volume application logs.

## Why not just embed every log line?

At 1M+ logs, embedding every line is slow, expensive, and mostly noise
(health checks, repeated INFO heartbeats). This project instead:

1. **Filters** noise before it reaches the embedding model
2. **Windows** related log lines into one semantic chunk per group
   (e.g. all lines from `payment-service` in a 10-second bucket) —
   ~40x fewer embeddings than raw lines, with more context per embedding
3. Retrieves with **hybrid search**: vector similarity (meaning) + BM25
   (exact tokens like error codes) + time-range filtering, fused with
   Reciprocal Rank Fusion
4. Runs a **LangGraph agent** that doesn't just retrieve-and-answer — it
   pulls a *baseline* window (before a deploy) and a *recent* window
   (after), computes the actual error-rate delta, and only then asks the
   LLM to explain it

## Files

| File | Role | Real-world equivalent |
|---|---|---|
| `log_stream.py` | Generates/consumes the raw log stream | Kafka |
| `stream_processor.py` | Filters noise, groups logs into semantic windows | Flink |
| `embedding_store.py` | Embeds chunks, hybrid vector+keyword index | Milvus + Elasticsearch |
| `retriever.py` | Vector + BM25 + time filtering, RRF fusion | Retrieval layer |
| `rca_agent.py` | Multi-step LangGraph agent (intent → baseline → recent → correlate → answer) | LangGraph Agents |
| `main.py` | Wires it all together, runs a demo RCA query | — |
| `app.py` | Web app entrypoint (Streamlit parent): 44-kind showcase page **and** top-level `st.App(...)` that mounts FastAPI at `/` (`streamlit_app.mount("/", api)`) | — |
| `asgi_app.py` | Separate ASGI wrapper for the same Streamlit-parent topology (`st.App` + `streamlit_app.mount("/", api)`) | — |
| `api.py` | FastAPI-parent entrypoint: wraps `app.py` in `stx.App` and mounts it with `api.mount("/", streamlit_app)` | — |
| `api_docs.py` | Builds the FastAPI app with prefix-aware Swagger UI (`/docs`) and ReDoc (`/redoc`) routes for root and Community Cloud `/~/+/` hosting | — |

## Running it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...     # optional — without it, LLM steps return a stub
python main.py
```

No Kafka, Milvus, or Flink cluster required — everything runs in-process
with equivalent logic, so you can read/modify the real algorithm without
standing up infrastructure first.

### Swapping in real infrastructure

- **Real Kafka**: set `KAFKA_BOOTSTRAP=host:9092` — `log_stream.get_stream()`
  automatically switches from simulation to `kafka-python` consumption.
- **Real Flink**: `stream_processor.py`'s `filter_noise` / `session_window_by_trace`
  / `tumbling_window_by_service` map directly onto Flink's `.filter()`,
  session windows, and tumbling windows — port them into a PyFlink or
  Java/Scala job unchanged in logic.
- **Milvus instead of FAISS**: `HybridLogIndex.add_chunks` / `vector_search`
  have the same shape as a Milvus client's `insert()` / `search()` — swap
  the FAISS calls for `pymilvus` calls.
- **Elasticsearch instead of BM25Okapi**: same idea — ES's built-in scoring
  *is* BM25; you'd index chunks into an ES index instead of rebuilding an
  in-memory `BM25Okapi` object.

## Deployment

This repo serves a Streamlit showcase page and a FastAPI API on **one port** by
mounting one ASGI app inside the other. Streamlit Community Cloud runs only
`streamlit run <main file>` with `requirements.txt`. On Streamlit 1.60+
(verified on 1.60.0, 1.67.0 and 1.69.0), `streamlit run` auto-detects a
top-level ASGI app (`st.App(...)` or `FastAPI(...)`) and serves it with uvicorn
in-process on the single public port.

Two equivalent topologies are included — same mounting syntax, same public URLs
(at `/` locally / self-hosted; under `/~/+/` on Community Cloud):

| Topology | Main file | How it mounts | Why this file |
| --- | --- | --- | --- |
| **Streamlit parent** | `app.py` (dual-mode) or `asgi_app.py` (separate wrapper) | `streamlit_app.mount("/", api)` | Streamlit's top-level `st.App(...)` owns `/`; FastAPI routes live beside it |
| **FastAPI parent** | `api.py` | `api.mount("/", streamlit_app)` | Top-level `FastAPI(...)` owns `/`; `stx.App` mounts the Streamlit page at `/` |

Both expose the same app routes: Streamlit UI at `/`, FastAPI at `/api/health`
and `/api/items`, Swagger UI at `/docs`, OpenAPI at `/openapi.json`, and
`/healthz` (+ security headers and the Safari < 18.4 polyfill).

### Where to see Swagger UI on Streamlit Community Cloud

**Open `https://<app>.streamlit.app/~/+/docs` — never `/docs`.**

For this demo app:

- **Swagger UI:** <https://prototype-app-dm3eviv6s8mwtoq8zuwk8a.streamlit.app/~/+/docs>
- **OpenAPI JSON:** <https://prototype-app-dm3eviv6s8mwtoq8zuwk8a.streamlit.app/~/+/openapi.json>
- **FastAPI health:** <https://prototype-app-dm3eviv6s8mwtoq8zuwk8a.streamlit.app/~/+/api/health>
- **App health JSON:** <https://prototype-app-dm3eviv6s8mwtoq8zuwk8a.streamlit.app/~/+/healthz>
- **Showcase page:** <https://prototype-app-dm3eviv6s8mwtoq8zuwk8a.streamlit.app/~/+/>

Why not root `/docs`? Community Cloud serves **its own shell** at the public
origin root `https://<app>.streamlit.app/` and proxies the running app under
the `/~/+/` iframe prefix (the proxy strips `/~/+/` before forwarding, so the
app itself still sees `/`, `/docs`, `/openapi.json` and `/api/health`). A
request to `https://<app>.streamlit.app/docs` is answered by the Cloud shell
and **never reaches the app** — no Streamlit/FastAPI/ASGI code can change
that. Bookmark the `/~/+/`-prefixed URLs on Community Cloud.

| Path | Local / EC2 / Docker (no prefix) | Streamlit Community Cloud |
| --- | --- | --- |
| Showcase page | `/` | `/~/+/` |
| FastAPI health / items | `/api/health`, `/api/items` | `/~/+/api/health`, `/~/+/api/items` |
| **Swagger UI** | **`/docs`** | **`/~/+/docs`** |
| OpenAPI document | `/openapi.json` | `/~/+/openapi.json` |
| ReDoc | `/redoc` | `/~/+/redoc` |
| `stx` health JSON | `/healthz` | `/~/+/healthz` |

`api_docs.py` also makes the docs page itself **prefix-aware**: it derives the
mount prefix from `window.location.pathname`, fetches `<prefix>/openapi.json`,
and sets the OpenAPI server URL to `<prefix>` so "Try it out" calls
`/~/+/api/health` (not root `/api/health`). That is why the same `/docs` route
works locally at `/docs` and on Community Cloud at `/~/+/docs`.

Verify from the command line:

```bash
BASE=https://prototype-app-dm3eviv6s8mwtoq8zuwk8a.streamlit.app
curl -s  "$BASE/~/+/healthz"      # {"status":"ok","service":"streamlit-stx","version":"1.1.2",...}
curl -s  "$BASE/~/+/api/health"   # {"status":"ok","rows":12}
curl -sI "$BASE/~/+/docs"         # 200 text/html — Swagger UI
# Root /docs and /healthz hit Community Cloud's shell/own endpoints, not this app.
```

The package-level guide (URL map, copyable prefix-aware FastAPI docs recipe,
mounting tutorials, multipage mounting and deployment checklist) lives in the
`streamlit-stx` GitHub repo:
[`docs/community-cloud.md`](https://github.com/aiboopathiraj/streamlit-stx/blob/main/docs/community-cloud.md)
and
[`docs/mounting-and-multipage.md`](https://github.com/aiboopathiraj/streamlit-stx/blob/main/docs/mounting-and-multipage.md).
Plain `pip install streamlit-stx` / `pip install "streamlit-stx[app]"` now
resolves **1.1.2**, the latest release (1.1.1 predates `.mount()`; 1.1.2
supersedes it, and this repo requires `streamlit-stx[app]>=1.1.2`).

### How mounting works in this repo

- **`app.py` — Streamlit parent, dual-mode.** It contains the 44-kind showcase
  page and a top-level `streamlit_app = st.App(...)` with
  `streamlit_app.mount("/", api)`. When used as the Community Cloud main file,
  Streamlit's ASGI discovery serves the wrapper; when Streamlit later executes
  `app.py` as the page script at `/`, only `main()` runs and renders the page.
  `python app.py` launches the same Streamlit-parent stack directly.
- **`asgi_app.py` — Streamlit parent, separate wrapper.** Same topology and
  route ownership as `app.py`; use it when you prefer keeping the ASGI wrapper
  and the page script in separate files. On Community Cloud set Main file =
  `asgi_app.py`.
- **`api.py` — FastAPI parent.** Wraps the same page in
  `stx.App(Path(__file__).with_name("app.py"))` and attaches it with
  `api.mount("/", streamlit_app)`, with
  `FastAPI(lifespan=streamlit_app.lifespan())` so FastAPI owns the Streamlit
  startup/shutdown lifecycle. API routes are declared before the catch-all
  mount so they keep precedence. On Community Cloud set Main file = `api.py`.
- **Mount semantics.** In the Streamlit-parent topology Streamlit keeps `/`,
  its internals and static assets; every path matching a FastAPI route (and
  `/api/*`, `/docs`, `/openapi.json`) is handed to FastAPI. In the FastAPI
  parent topology FastAPI serves its own routes first and every other path
  falls through to `stx.App`.
- **Why `st.App` in `app.py`/`asgi_app.py` but `stx.App` in `api.py`?**
  Streamlit's `streamlit run` ASGI discovery recognises top-level `st.App(...)`
  and `FastAPI(...)`, but not `stx.App(...)`. Importing `stx` adds `.mount()` to
  plain `st.App`, and `stx.standard_routes()` / `stx.standard_middleware()` add
  `/healthz`, security headers and the Safari polyfill. `api.py` can use
  `stx.App` because its top-level `FastAPI(...)` is what discovery finds.
- **FastAPI is optional at runtime.** Without FastAPI installed, `app.py` /
  `asgi_app.py` still serve the page and `/healthz` (the mount is skipped), and
  `api.py` starts the standalone `stx.App`. `requirements.txt` installs
  `streamlit-stx[app]>=1.1.2`, so FastAPI is present on Community Cloud.
- **Lifespan.** Starlette's `Mount` (including a root mount) does not run a
  mounted child app's lifespan. `api.py` passes `lifespan=streamlit_app.lifespan()`
  to FastAPI; the FastAPI apps in `app.py` / `asgi_app.py` have no lifespan hooks
  and need no extra wiring.

### Multipage apps

This demo is a single-page showcase. If you turn it into a native Streamlit
multipage app, keep the same mounting pattern; only `app.py` changes to be the
navigation entrypoint:

```text
app_pages/
  home.py         # ordinary Streamlit scripts using stx.*
  analytics.py
  settings.py
app.py            # st.set_page_config + stx.setup + st.navigation(...).run()
asgi_app.py       # or api.py — unchanged mounting pattern
```

```python
# app.py — native multipage entrypoint (shared setup runs on every rerun)
import streamlit as st
import stx

st.set_page_config(page_title="RAG demo", layout="wide")
stx.setup(theme="nord")

page = st.navigation(
    [
        st.Page("app_pages/home.py", title="Home", url_path="home", default=True),
        st.Page("app_pages/analytics.py", title="Analytics", url_path="analytics"),
        st.Page("app_pages/settings.py", title="Settings", url_path="settings"),
    ],
    position="top",
)
page.run()
```

- **Mount the entrypoint once, not each page.** Streamlit routes pages
  internally. Keep the wrapper's `st.App(...)` / `stx.App(...)` pointing at
  the multipage `app.py`, then call `streamlit_app.mount("/", api)` in the
  Streamlit-parent wrapper or `api.mount("/", streamlit_app)` in the
  FastAPI-parent wrapper exactly as before. The API routes stay the same
  (`/api/health`, `/api/items`, `/docs`, `/openapi.json`).
- **Shared state and theme.** Put shared setup/chrome (`stx.setup`, theme
  controls) in `app.py`; `st.session_state` is shared by all pages, and the
  user's client-side theme choice persists in browser storage while navigating.
- **Name the folder `app_pages/`, not `pages/`.** `pages/` triggers Streamlit's
  legacy auto-discovery; use one `st.Page(...)` entry per file with a unique
  `url_path`.
- **Community Cloud URLs.** All app paths keep the `/~/+/` prefix: the home
  page is `/~/+/`, a page with `url_path="analytics"` is under `/~/+/analytics`,
  the API is under `/~/+/api/*`, and Swagger UI stays at `/~/+/docs` (the
  demo's `api_docs.py` keeps it prefix-aware).
- **Runnable reference:** the `streamlit-stx` repo has a complete multipage
  example (`examples/multipage/app.py` + `app_pages/` + `examples/multipage/api.py`)
  and step-by-step multipage mounting tutorials in
  [`docs/mounting-and-multipage.md`](https://github.com/aiboopathiraj/streamlit-stx/blob/main/docs/mounting-and-multipage.md).

### Run commands and host matrix

| Host | Main file / command | Install | What is served |
|---|---|---|---|
| **Streamlit Community Cloud (Streamlit parent)** | Main file = `app.py` (or `asgi_app.py`) (`streamlit run app.py`) | `requirements.txt` | Everything under the Cloud `/~/+/` prefix: Streamlit UI at `/~/+/`, FastAPI at `/~/+/api/health` and `/~/+/api/items`, Swagger UI at `/~/+/docs`, `/~/+/openapi.json`, `/~/+/healthz`, and `stx`'s Safari < 18.4 polyfill. Relies on Streamlit's `streamlit run` ASGI discovery (1.60+; verified on 1.60.0, 1.67.0 and 1.69.0). |
| **Streamlit Community Cloud (FastAPI parent)** | Main file = `api.py` (`streamlit run api.py`) | `requirements.txt` | The same `/~/+/`-prefixed URLs through `api.mount("/", streamlit_app)`: Streamlit UI at `/~/+/`, FastAPI at `/~/+/api/health` and `/~/+/api/items`, Swagger UI at `/~/+/docs`, `/~/+/openapi.json`, `/~/+/healthz` and the Safari < 18.4 polyfill. Also relies on Streamlit's ASGI discovery (1.60+; verified on 1.60.0, 1.67.0 and 1.69.0). |
| **EC2 / Docker / local** | `python app.py` / `python asgi_app.py` / `python api.py` / `uvicorn app:app` / `uvicorn asgi_app:app` / `uvicorn api:api` | `requirements-api.txt` (or `requirements.txt`) | Same full stacks at the root (no prefix): Streamlit at `/`, FastAPI at `/api/*`, Swagger at `/docs`, `/openapi.json`, `/healthz` and Safari polyfill. |

```bash
# Streamlit Community Cloud: set Main file to app.py, asgi_app.py or api.py
# in the app settings. requirements.txt installs Streamlit 1.60+ (latest
# 1.69.x) + FastAPI (streamlit-stx[app]>=1.1.2, the latest release).
# Locally the same commands work:
pip install -r requirements.txt
streamlit run app.py           # Streamlit parent: streamlit_app.mount("/", api)
streamlit run asgi_app.py      # or the same topology via the wrapper
streamlit run api.py           # FastAPI parent: api.mount("/", streamlit_app)

# EC2 / Docker / local: either full stack directly (no `streamlit run`)
pip install -r requirements-api.txt
PORT=8501 python app.py        # Streamlit parent
PORT=8501 python asgi_app.py   # Streamlit parent (wrapper)
PORT=8501 python api.py        # FastAPI parent
# or: uvicorn app:app --host 0.0.0.0 --port 8501
# or: uvicorn asgi_app:app --host 0.0.0.0 --port 8501
# or: uvicorn api:api --host 0.0.0.0 --port 8501
```

Try either full stack locally (no prefix):

```bash
curl -s http://localhost:8501/api/health   # {"status": "ok", "rows": 12}
curl -s http://localhost:8501/api/items    # 12 rows
curl -i http://localhost:8501/healthz      # stx health JSON + security headers
# Swagger UI: /docs on every entrypoint (app.py, asgi_app.py and api.py)
# On Streamlit Community Cloud, prefix every path with /~/+/:
#   https://<app>.streamlit.app/~/+/docs        Swagger UI
#   https://<app>.streamlit.app/~/+/api/health  FastAPI
```

Notes:

- Root-mount precedence: Streamlit keeps `/`, `/_stcore/*`, `/media/*`,
  `/component/*`, `/static/*`, `/auth/*`, `/app/static/*`, `/oauth2callback`,
  `/manifest.json`, `/favicon.png` and `/index.html`. FastAPI claims requests
  matching one of its routes (including wrong-method 405s), paths under the
  top-level prefix of one of its routes (`/api/*`, so missing API paths get
  FastAPI's JSON 404), and its `/docs`, `/redoc` and `/openapi.json`.
- Verification: `app.py`, `asgi_app.py` and `api.py` were exercised with
  `streamlit run` on Streamlit 1.60.0, 1.67.0 and 1.69.0 (all endpoints 200,
  zero log errors), rendered the 44-kind showcase with a working button click
  in Playwright WebKit 17.4 on all three versions, and (via a local
  prefix-stripping `/~/+/` proxy that mimics Community Cloud) loaded Swagger
  UI at `/~/+/docs` and executed `/~/+/api/health` from "Try it out".
- Streamlit 1.60+ has ASGI discovery (verified on 1.60.0, 1.67.0 and 1.69.0).
  If a `streamlit run` ever executes `asgi_app.py` as a page script instead of
  discovering the ASGI app, the page shows a clear error pointing to the
  direct `python asgi_app.py` / `uvicorn asgi_app:app` commands. `app.py`
  itself stays valid in that case: it just renders the showcase page.
- If Community Cloud (or a future Streamlit release) does not run an ASGI
  entrypoint as Main file, the fallback is a plain Streamlit `app.py` page
  (rendered UI-only when no ASGI discovery happens) plus a FastAPI service
  hosted elsewhere (EC2/Docker/Cloud Run/etc.); there is no way to run a
  separate uvicorn process inside Community Cloud.

## A note on this demo environment

`embedding_store.py` tries to load a real `sentence-transformers` model
(`all-MiniLM-L6-v2`) first. If it can't reach Hugging Face (no internet, as
in some sandboxes), it **automatically falls back** to a lightweight
offline hashing embedder so the pipeline still runs end-to-end for testing
— just with weaker semantic quality (keyword-overlap-like rather than true
semantic similarity). In any normal environment with internet access, the
real model loads and you get proper semantic embeddings with zero code
changes.

## Key design decisions

- **RRF over weighted score averaging** for fusion — vector cosine scores
  and BM25 scores live on incompatible scales; RRF fuses by rank position
  instead, so there's nothing to tune/overfit.
- **Tumbling windows by (service, time bucket)** as the default chunking
  strategy — preserves "what was happening to service X around time Y"
  locality, which is exactly what RCA questions need. Session windows
  (by `trace_id`) are also implemented for when you care about full
  request lifecycles instead.
- **Baseline vs. recent split** in the agent, not just top-k retrieval —
  the agent explicitly fetches "before" and "after" evidence around the
  suspected change point and computes a real error-rate delta, so the
  final answer is grounded in a number, not just LLM narrative.
