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
port, so both ASGI topologies work as the Main file. Both expose `/healthz`,
security headers and `stx`'s Safari < 18.4 polyfill:

- **Streamlit parent, FastAPI mounted at `/api`** — `asgi_app.py` uses
  upstream `st.App(page, routes=stx.standard_routes([Mount("/api", app=api)]),
  middleware=stx.standard_middleware())`. Swagger UI is at `/api/docs` and the
  OpenAPI document at `/api/openapi.json`.
- **FastAPI parent, Streamlit mounted at `/`** — `api.py` wraps the page in
  `stx.App` and mounts it on FastAPI with `lifespan=streamlit_app.lifespan()`.
  Swagger UI is at `/docs` and the OpenAPI document at `/openapi.json`.

`app.py` is the plain page script: `streamlit run app.py` stays UI-only on
every Streamlit version (no FastAPI/Swagger).

| Host | Main file / command | Install | What is served |
|---|---|---|---|
| **Streamlit Community Cloud (Streamlit parent)** | Main file = `asgi_app.py` (`streamlit run asgi_app.py`) | `requirements.txt` | Everything: Streamlit UI at `/`, FastAPI at `/api/health` and `/api/items`, Swagger UI at `/api/docs`, `/healthz`, and `stx`'s Safari < 18.4 polyfill. Relies on Streamlit's `streamlit run` ASGI discovery (1.60+; verified on 1.60.0, 1.67.0 and 1.69.0). |
| **Streamlit Community Cloud (FastAPI parent)** | Main file = `api.py` (`streamlit run api.py`) | `requirements.txt` | Everything: Streamlit UI at `/`, FastAPI at `/api/health` and `/api/items`, Swagger UI at `/docs`, `/healthz`, and the Safari < 18.4 polyfill. Also relies on Streamlit's ASGI discovery (1.60+; verified on 1.60.0, 1.67.0 and 1.69.0). |
| **Streamlit Community Cloud (UI-only fallback)** | Main file = `app.py` (`streamlit run app.py`) | `requirements.txt` with `streamlit<1.68` if Safari < 18.4 | Streamlit UI only; no FastAPI routes, Swagger UI or `/healthz`. |
| **EC2 / Docker / local** | `python asgi_app.py` / `python api.py` / `python app.py` / `uvicorn asgi_app:app` / `uvicorn api:api` | `requirements-api.txt` (or `requirements.txt`) | Same full stacks as above: Streamlit at `/`, FastAPI under `/api` or `/api/*`, Swagger at `/api/docs` (Streamlit parent) or `/docs` (FastAPI parent), `/healthz` and Safari polyfill. |

```bash
# Streamlit Community Cloud: set Main file to asgi_app.py (Swagger /api/docs)
# or api.py (Swagger /docs) in the app settings. requirements.txt installs
# Streamlit 1.60+ (latest 1.69.x) + FastAPI (streamlit-stx[app] >= 1.1.1).
# Locally the same commands work:
pip install -r requirements.txt
streamlit run asgi_app.py      # Streamlit parent: FastAPI mounted at /api
streamlit run api.py           # FastAPI parent: Streamlit mounted at /
# Plain Streamlit UI only (no FastAPI/Swagger):
streamlit run app.py

# EC2 / Docker / local: either full stack directly (no `streamlit run`)
pip install -r requirements-api.txt
PORT=8501 python asgi_app.py   # Streamlit parent, Swagger /api/docs
PORT=8501 python api.py        # FastAPI parent, Swagger /docs (python app.py aliases this)
# or: uvicorn asgi_app:app --host 0.0.0.0 --port 8501
# or: uvicorn api:api --host 0.0.0.0 --port 8501
```

Try either full stack:

```bash
curl -s http://localhost:8501/api/health   # {"status": "ok", "rows": 12}
curl -s http://localhost:8501/api/items    # 12 rows
curl -i http://localhost:8501/healthz      # stx health JSON + security headers
# Swagger UI: /api/docs on asgi_app.py, /docs on api.py
```

Notes:

- `asgi_app.py` uses upstream `st.App` rather than `stx.App` because
  Streamlit's `streamlit run` ASGI discovery recognises `st.App(...)`, not
  `stx.App(...)`. `stx.standard_routes()` / `stx.standard_middleware()` add
  `/healthz`, the security headers and the browser-compat polyfill to plain
  `st.App`.
- Verification: both wrappers were exercised with `streamlit run` on Streamlit
  1.60.0, 1.67.0 and 1.69.0 (all endpoints 200, zero log errors), and both
  rendered the 44-kind showcase with a working button click in Playwright
  WebKit 17.4 on all three versions. Plain `streamlit run app.py` passed the
  same WebKit smoke on 1.60.0 and 1.67.0 (1.69.0's plain shell lacks the
  polyfill for Safari before 18.4).
- Starlette's `Mount` does not run a mounted sub-app's lifespan. Both demo
  FastAPI apps have no startup/shutdown hooks; if yours do under the
  Streamlit-parent topology, run its lifespan context from `st.App(...,
  lifespan=...)`.
- Streamlit 1.60+ has ASGI discovery (verified on 1.60.0, 1.67.0 and 1.69.0).
  If a `streamlit run` ever executes `asgi_app.py` as a page script instead of
  discovering the ASGI app, the page shows a clear error pointing to the
  direct `python asgi_app.py` / `uvicorn asgi_app:app` commands.
- If Community Cloud (or a future Streamlit release) does not run an ASGI
  entrypoint as Main file, the fallback is UI-only `app.py` on Community Cloud
  plus a FastAPI service hosted elsewhere (EC2/Docker/Cloud Run/etc.); there is
  no way to run a separate uvicorn process inside Community Cloud.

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
