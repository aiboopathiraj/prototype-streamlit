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

Streamlit Community Cloud runs only `streamlit run <main file>` with this
repo's `requirements.txt`. On Streamlit 1.60+ (verified on 1.60.0, 1.67.0 and
1.69.0), `streamlit run` auto-detects a top-level ASGI app (`st.App(...)` or
`FastAPI(...)`) and serves it with uvicorn in-process on the single public
port. Both topologies use the same `.mount()` syntax and expose the same
routes at `/` locally / self-hosted (under the `/~/+/` prefix on Community
Cloud, see below): Streamlit at `/`, FastAPI routes `/api/health` and
`/api/items`, Swagger UI at `/docs`, OpenAPI at `/openapi.json`, plus
`/healthz`, security headers and `stx`'s Safari < 18.4 polyfill:

- **Streamlit parent** — `app.py` and `asgi_app.py` use upstream `st.App` and
  attach FastAPI with `streamlit_app.mount("/", api)`. Streamlit keeps `/`,
  its internals and static assets; FastAPI serves its routes beside it.
  (`streamlit_app.mount("/api", api)` also works and puts Swagger at
  `/api/docs`.)
- **FastAPI parent** — `api.py` wraps the page in `stx.App` and attaches it
  with `api.mount("/", streamlit_app)` and
  `FastAPI(lifespan=streamlit_app.lifespan())`.

### Community Cloud serves the app under `/~/+/`

Streamlit Community Cloud keeps its public `/` as the Cloud shell and proxies
the actual app under the `/~/+/` iframe prefix (the proxy strips `/~/+/`
before forwarding to the app). Add that prefix on Community Cloud:

| Path | Local / EC2 / Docker | Streamlit Community Cloud |
|---|---|---|
| Showcase page | `/` | `/~/+/` |
| FastAPI health / items | `/api/health`, `/api/items` | `/~/+/api/health`, `/~/+/api/items` |
| Swagger UI | `/docs` | `/~/+/docs` |
| OpenAPI document | `/openapi.json` | `/~/+/openapi.json` |
| Health JSON | `/healthz` | `/~/+/healthz` |

`https://<app>.streamlit.app/docs` returns the Cloud shell, not the app, so it
cannot show Swagger UI directly on Community Cloud; open
`https://<app>.streamlit.app/~/+/docs` instead. `api_docs.py` makes Swagger UI
and ReDoc prefix-aware: they derive the mount prefix from the page URL, load
`<prefix>/openapi.json`, and send "Try it out" requests to `<prefix>/api/...`,
so the same `/docs` route works locally at `/docs` and on Community Cloud at
`/~/+/docs`.

The package-level guide (with a copyable prefix-aware FastAPI docs recipe and
the `pip install` behavior) lives in the `streamlit-stx` GitHub repo:
[`docs/community-cloud.md`](https://github.com/aiboopathiraj/streamlit-stx/blob/main/docs/community-cloud.md).
Plain `pip install streamlit-stx` / `pip install "streamlit-stx[app]"` now
resolves **1.1.2**, the latest release (1.1.1 predates `.mount()`; 1.1.2
supersedes it, and this repo requires `streamlit-stx[app]>=1.1.2`).

`app.py` is dual-mode: `streamlit run app.py` discovers its top-level
`streamlit_app = st.App(...)` and serves the full Streamlit-parent stack, and
when Streamlit later executes `app.py` as the page script at `/` it renders
the 44-kind showcase (the `main()` branch only runs in a script-run context).
`python app.py` runs the same Streamlit-parent stack. Without FastAPI
installed, the page and `/healthz` still work; the mount is skipped and
`/api/*` falls through to Streamlit's HTML.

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

Try either full stack:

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

- `app.py` / `asgi_app.py` use upstream `st.App` rather than `stx.App` because
  Streamlit's `streamlit run` ASGI discovery recognises `st.App(...)`, not
  `stx.App(...)`. `stx.standard_routes()` / `stx.standard_middleware()` add
  `/healthz`, the security headers and the browser-compat polyfill to plain
  `st.App`; importing `stx` adds `.mount()` to plain `st.App`.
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
- Starlette's `Mount` (and the root mount) does not run a mounted sub-app's
  lifespan. Both demo FastAPI apps have no startup/shutdown hooks; if yours do
  under the Streamlit-parent topology, run its lifespan context from
  `st.App(..., lifespan=...)`.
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
