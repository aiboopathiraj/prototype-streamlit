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

There are two deployment modes, and FastAPI/Swagger only works in the
self-hosted one:

| Host | Entrypoint | Install | What is served |
|---|---|---|---|
| **Streamlit Community Cloud** | `app.py` (`streamlit run app.py`) | `requirements.txt` | Streamlit UI only. `api.py` is ignored by Community Cloud, so `/api/*`, Swagger UI (`/docs`) and `/healthz` do **not** exist there. Safari < 18.4 support comes from the `streamlit>=1.60,<1.68` pin (1.67.0). |
| **EC2 / Docker / local** (FastAPI + Swagger) | `api.py` (`python api.py` or `uvicorn api:api --host 0.0.0.0 --port 8501`) | `requirements-api.txt` | Streamlit UI at `/`, FastAPI at `/api/health` and `/api/items`, Swagger UI at `/docs`, health at `/healthz`. `stx.App` injects the browser-compat polyfill, so Safari < 18.4 also works on Streamlit 1.68/1.69. |

```bash
# Streamlit Community Cloud / plain Streamlit
pip install -r requirements.txt
streamlit run app.py

# EC2 / Docker / local: FastAPI + Streamlit + Swagger UI
pip install -r requirements-api.txt
PORT=8501 python api.py
# or: uvicorn api:api --host 0.0.0.0 --port 8501
```

Streamlit Community Cloud cannot mount a FastAPI/ASGI app: it only executes the
Streamlit script named in the app settings. If you need FastAPI endpoints or
Swagger UI, deploy `api.py` to EC2 (or any host/container that runs uvicorn).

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
