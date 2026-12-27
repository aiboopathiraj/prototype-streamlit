# Production Agentic Log RCA (Gemini + LangGraph + Streamlit-STX + FastAPI)

An end-to-end **Agentic RAG** system for real-time streaming log Root-Cause Analysis (RCA), powered by **Google Gemini's free-tier API** (`gemini-2.5-flash` + `gemini-embedding-001`), **LangGraph** conditional reflection loops, **pre-filtered hybrid search** (FAISS/NumPy dense vectors + incremental Okapi BM25 + RRF), a **`streamlit-stx` UI console**, and a **FastAPI** backend deployable on **Streamlit Community Cloud** on a single port.

```
Kafka / Log Stream ─▶ Flink-style Filter & Deploy-Split Windows ─▶ Hybrid Store (Gemini Embeddings + Incremental BM25)
                                                                                  │
Streamlit-STX UI + FastAPI (/api/rca, /docs) ◀── LangGraph Agentic Reflection Loop ┘
  (plan_investigation ─▶ execute_retrieval ◀─▶ evaluate_evidence ─▶ synthesize_answer)
```

## Key Production Capabilities

1. **True Iterative Agentic RAG (`rca_agent.py`)**
   - **`plan_investigation`**: dynamically inspects services in the index and automatically resolves deploy-transition `split_time` values when omitted.
   - **`execute_retrieval`**: runs **pre-filtered** hybrid vector + BM25 search (`service`, `since`, `until`, `deploy_version`) alongside **unbiased full-window telemetry** (`compute_window_metrics`).
   - **`evaluate_evidence`**: reflection/grader node with conditional edges (`add_conditional_edges`) that automatically triggers `broaden_scope` (when scoped searches find zero errors), `follow_error_clues` (follows correlated cross-service `trace_id`s and mined exception signatures), or `refine_query` up to `MAX_AGENT_ITERATIONS`.
   - **`synthesize_answer`**: cites exact chunk IDs, deploy shifts (`v2.3.1` -> `v2.4.0`), and exact error-rate deltas.

2. **Multi-Provider Free-Tier Support (Gemini, Groq, OpenRouter) + Live BYOK**
   - Supports **Google Gemini** (`gemini-2.5-flash` + `gemini-embedding-001` via compact deduplicated `as_embedding_text()` chunks to stay comfortably below the 30k TPM Free Tier cap), **Groq** (`llama-3.1-8b-instant`), and **OpenRouter** (`openrouter/free`).
   - Users can enter their own key per session in the UI (`BYOK API Key`) or pass `X-LLM-Provider`, `X-LLM-Model`, and `X-LLM-Api-Key` headers to FastAPI.

3. **Deploy-Safe Windowing & Incremental Indexing (`stream_processor.py`, `embedding_store.py`, `retriever.py`)**
   - Splits tumbling and session windows on `deploy_version` boundaries so baseline and post-deploy logs never cross-contaminate.
   - Incremental inverted-index `IncrementalBM25` (`add_chunks` without full corpus rebuilds), regex identifier tokenization (`PaymentValidator.validate`, `card-processor`), and zero-score filtering before RRF fusion.

4. **Unified Streamlit + `streamlit-stx` Console & FastAPI Backend (`app.py`, `asgi_app.py`, `api.py`, `api_docs.py`)**
   - Interactive `streamlit-stx` UI (`metric_card`, `bento_grid`, `prompt_chips`, `thinking_block`, `data_grid`, `json_viewer`, theme switcher) wired live to the shared `RAGService` singleton.
   - Full REST API + prefix-aware Swagger UI (`/docs` locally, `/~/+/docs` on Streamlit Community Cloud).

## Quick Start (Local)

```bash
pip install -r requirements.txt

# 1. Configure your free Google AI Studio key (https://aistudio.google.com/apikey)
cp .env.example .env
# Edit .env and set: GEMINI_API_KEY=AIza...

# 2a. Run the CLI Agentic RCA demo
python main.py

# 2b. Or launch the combined Streamlit-STX UI + FastAPI server on one port
streamlit run app.py           # Streamlit parent (st.App + mount("/", api))
# or:
python app.py                  # Direct launcher on http://127.0.0.1:8501
uvicorn api:api --port 8501    # FastAPI parent (api.mount("/", streamlit_app))
```

## Environment Variables (`.env.example`)

Copy [`.env.example`](.env.example) to `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(empty)* | Free-tier Gemini API key (`GOOGLE_API_KEY` also supported) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model for planning, evidence grading, and synthesis |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model |
| `GEMINI_EMBEDDING_DIM` | `384` | Output embedding dimensionality |
| `EMBEDDING_PROVIDER` | `auto` | `auto` (Gemini if key set, else local/hashing), `gemini`, `local`, `hashing` |
| `LLM_PROVIDER` | `auto` | `auto` (Gemini if key set, else deterministic stub), `gemini`, `stub` |
| `MAX_AGENT_ITERATIONS` | `3` | Maximum reflection/re-retrieval loops per query |
| `KAFKA_BOOTSTRAP` | *(empty)* | Optional Kafka broker (`host:9092`); empty uses correlated trace simulator |
| `API_AUTH_TOKEN` | *(empty)* | Optional Bearer token protecting `POST` API endpoints |

## Files

| File | Role |
| --- | --- |
| `.env.example` | Configuration template for Gemini free key, models, Kafka, and server settings |
| `config.py` | Loads `.env`, environment variables, and Streamlit Cloud `st.secrets` |
| `log_stream.py` | Correlated multi-service trace simulator, custom JSONL/text parser, optional Kafka consumer |
| `stream_processor.py` | Noise filter, deploy-boundary-safe tumbling/session windowing, transition & metric calculators |
| `embedding_store.py` | Gemini batched embedder + hashing fallback + incremental BM25 + FAISS/NumPy store |
| `retriever.py` | Pre-filtered hybrid search, RRF fusion with rank telemetry, cross-service trace expansion |
| `rca_agent.py` | Iterative LangGraph Agent (`plan_investigation` -> `execute_retrieval` <-> `evaluate_evidence` -> `synthesize_answer`) |
| `rag_service.py` | Thread-safe singleton coordinating live indexing, ingestion, retrieval, and RCA |
| `auth.py` | SQLite + PBKDF2 user store, HMAC Bearer tokens, 3-tier RBAC, live Gemini BYOK validator |
| `api_docs.py` | Shared FastAPI Auth/RBAC/BYOK/RAG routes + prefix-aware Swagger UI (`/docs`, `/~/+/docs`) |
| `ui_shared.py` | Shared Auth/BYOK gate, Supabase Dark styling, short datetimes, expandable sidebar |
| `app_pages/investigate.py` | Page 1 — RCA Assistant (`prompt_chips`, answer card, `thinking_block`, citations) |
| `app_pages/logs.py` | Page 2 — Log Stream & Hybrid Explorer (search, custom log upload/paste, window tuning) |
| `app_pages/setup.py` | Page 3 — API, Bearer Token & Live Gemini BYOK Manager |
| `app_pages/admin.py` | Page 4 — Access Control (Admin-only user/role management & security audit trail) |
| `app.py` | Multipage `st.navigation(..., position="sidebar")` + Streamlit-parent ASGI mount |
| `asgi_app.py` | Dedicated Streamlit-parent ASGI wrapper (`streamlit_app.mount("/", api)`) |
| `api.py` | FastAPI-parent ASGI entrypoint (`api.mount("/", streamlit_app)`) |
| `main.py` | CLI pipeline demo |
| `tests/` | Unit & integration tests (`pytest`) |

## FastAPI Endpoints

- `GET /api/health` — liveness, index chunk/event counts, and active Gemini/embedding provider status
- `GET /api/status` — global baseline vs recent telemetry, deploy transitions, and compression ratio
- `GET /api/items` & `GET /api/chunks` — query indexed chunks by `service`, `deploy_version`, `errors_only`
- `POST /api/ingest/simulate` — rebuild index with `tumbling` or `session` windows
- `POST /api/ingest/logs` — incrementally ingest custom JSON array, JSONL, or plain-text log lines
- `POST /api/retrieve` — run pre-filtered hybrid vector + BM25 search with RRF ranks
- `POST /api/rca` — execute the full iterative LangGraph Agentic RCA investigation

```bash
curl -s http://127.0.0.1:8501/api/health
# Authenticate and call /api/rca locally (Authorization: Bearer, X-Auth-Token, or ?access_token=):
TOKEN=$(curl -s -X POST http://127.0.0.1:8501/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"YOUR_PASSWORD"}' | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
curl -s -X POST http://127.0.0.1:8501/api/rca \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Why are payment failures increasing after the latest deployment?"}'
```

## Deploying to Streamlit Community Cloud

1. Push this repo (make sure `.env` is NOT committed — `.gitignore` excludes it).
2. In Streamlit Community Cloud, set **Main file** to `app.py` (or `asgi_app.py` or `api.py`).
3. In **App Settings -> Secrets**, add your Gemini key in TOML format:

```toml
GEMINI_API_KEY = "AIza..."
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
```

4. Access your deployed endpoints under Community Cloud's `/~/+/` proxy prefix:
   - UI Console: `https://<your-app>.streamlit.app/~/+/`
   - Swagger UI: `https://<your-app>.streamlit.app/~/+/docs`
   - FastAPI Health: `https://<your-app>.streamlit.app/~/+/api/health`
   - OpenAPI JSON: `https://<your-app>.streamlit.app/~/+/openapi.json`

5. **Auth on Community Cloud — why `Authorization` headers don't work there.** Community Cloud's edge proxy strips `Authorization` and every custom `X-*` request header (including `X-Auth-Token`, `X-LLM-*`, `X-Gemini-Api-Key`) before a request reaches this app, and it rewrites `401`, `403`, `422`, `429` and most `5xx` responses to a plain `500 Internal server error.`. The app handles this automatically:
   - **Swagger UI:** click **Authorize**, use the OAuth2 password flow with your username/password, then *Try it out*. The docs page detects Cloud and moves the token from the stripped `Authorization` header into `?access_token=<jwt>` on each request.
   - **curl / other clients on Cloud:** append `?access_token=$TOKEN` instead of sending a header:
     `curl -s -H "Content-Type: application/json" -d '{"query":"payment failures"}' "https://<your-app>.streamlit.app/~/+/api/retrieve?access_token=$TOKEN"`
   - **Status codes on Cloud:** missing/invalid tokens, RBAC denials and validation errors come back as HTTP `400` with the same JSON `detail` (instead of `401`/`403`/`422`, which Cloud would replace with a blank `500`). Locally and self-hosted nothing changes: `Authorization: Bearer`, `X-Auth-Token`, `?access_token=` and standard `401`/`403`/`422` all work.
   - **BYOK:** custom `X-LLM-*` headers are also stripped on Cloud, so use the Streamlit UI's per-session BYOK key field there. `POST /api/byok/verify` takes `api_key` in the JSON body and works on Cloud too.

## Running Tests

```bash
pytest -v
```
