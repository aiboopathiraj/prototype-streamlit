"""
rca_agent.py
============
A LangGraph agent that turns a natural-language question like
"Why are payment failures increasing after the latest deployment?"
into a multi-step root-cause investigation instead of a single
retrieve-and-answer call.

Graph:

    START -> extract_intent -> retrieve_baseline -> retrieve_recent
          -> correlate -> answer -> END

  - extract_intent:     LLM pulls out {service, symptom, time hint} from
                         the question
  - retrieve_baseline:  hybrid_retrieve() scoped to BEFORE the suspected
                         change window ("what normal looked like")
  - retrieve_recent:    hybrid_retrieve() scoped to AFTER it ("what's
                         happening now")
  - correlate:           diff the two: error rate change, new error
                         messages, deploy_version change
  - answer:               LLM synthesizes the final explanation from the
                         correlated evidence, citing specific log chunks

Each node reads/writes a shared `RCAState` dict -- this is the core
LangGraph pattern: a graph of pure functions over one shared state object.
"""

import json
import os
from datetime import datetime, timedelta
from typing import List, Optional, TypedDict

from langgraph.graph import StateGraph, END

from embedding_store import HybridLogIndex
from retriever import hybrid_retrieve
from stream_processor import LogChunk

try:
    import anthropic
    _client = anthropic.Anthropic() if os.environ.get("ANTHROPIC_API_KEY") else None
except ImportError:
    _client = None


class RCAState(TypedDict, total=False):
    question: str
    service: Optional[str]
    symptom: Optional[str]
    split_time: Optional[str]      # the moment we treat as "before/after"
    baseline_chunks: List[LogChunk]
    recent_chunks: List[LogChunk]
    correlation: dict
    answer: str


def _llm(prompt: str, system: str = "") -> str:
    """Thin LLM wrapper. Falls back to a deterministic stub if no API key
    is configured, so the graph is runnable/demoable without credentials."""
    if _client is None:
        return f"[LLM stub -- set ANTHROPIC_API_KEY for real output]\n{prompt[:400]}"
    resp = _client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def extract_intent(state: RCAState) -> RCAState:
    """Pulls structured filters out of the free-text question."""
    prompt = f"""Extract JSON with keys "service" (one of payment-service, order-service,
auth-service, inventory-service, or null) and "symptom" (short phrase) from this
question. Respond with ONLY the JSON object, nothing else.

Question: {state['question']}"""
    raw = _llm(prompt)
    try:
        parsed = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception:
        parsed = {"service": "payment-service", "symptom": "failures"}

    return {
        **state,
        "service": parsed.get("service"),
        "symptom": parsed.get("symptom"),
        # "latest deployment" -> split at the known deploy boundary.
        # In production this would come from a deploy-events table/API.
        "split_time": state.get("split_time"),
    }


def retrieve_baseline(state: RCAState, index: HybridLogIndex) -> RCAState:
    query = f"{state.get('symptom', '')} {state.get('service', '')} normal operation baseline"
    chunks = hybrid_retrieve(
        index, query, top_k=6,
        until=state.get("split_time"),
        service=state.get("service"),
    )
    return {**state, "baseline_chunks": chunks}


def retrieve_recent(state: RCAState, index: HybridLogIndex) -> RCAState:
    query = f"{state.get('symptom', '')} {state.get('service', '')} error failure timeout"
    chunks = hybrid_retrieve(
        index, query, top_k=6,
        since=state.get("split_time"),
        service=state.get("service"),
    )
    return {**state, "recent_chunks": chunks}


def correlate(state: RCAState) -> RCAState:
    """Computes concrete deltas between baseline and recent windows --
    this is what lets the final answer say something numeric and specific
    instead of vague LLM hand-waving."""
    baseline = state.get("baseline_chunks", [])
    recent = state.get("recent_chunks", [])

    def error_rate(chunks: List[LogChunk]) -> float:
        total = sum(len(c.events) for c in chunks)
        errors = sum(c.error_count for c in chunks)
        return errors / total if total else 0.0

    baseline_versions = {c.deploy_version for c in baseline}
    recent_versions = {c.deploy_version for c in recent}

    correlation = {
        "baseline_error_rate": round(error_rate(baseline), 3),
        "recent_error_rate": round(error_rate(recent), 3),
        "baseline_deploy_versions": sorted(baseline_versions),
        "recent_deploy_versions": sorted(recent_versions),
        "deploy_version_changed": baseline_versions != recent_versions,
    }
    return {**state, "correlation": correlation}


def answer(state: RCAState) -> RCAState:
    def fmt(chunks: List[LogChunk]) -> str:
        return "\n---\n".join(c.as_text() for c in chunks) or "(none retrieved)"

    prompt = f"""You are a root-cause-analysis assistant for a distributed system.

Question: {state['question']}

Quantitative correlation:
{json.dumps(state.get('correlation', {}), indent=2)}

BASELINE evidence (before the suspected change):
{fmt(state.get('baseline_chunks', []))}

RECENT evidence (after the suspected change):
{fmt(state.get('recent_chunks', []))}

Write a concise root-cause explanation (max ~150 words). State the likely
cause, cite specific evidence from the logs above, and note the error-rate
change and deploy version change if relevant. If evidence is insufficient,
say so plainly rather than guessing."""

    result = _llm(prompt, system="You are a precise, evidence-driven SRE assistant.")
    return {**state, "answer": result}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_rca_graph(index: HybridLogIndex):
    graph = StateGraph(RCAState)

    graph.add_node("extract_intent", extract_intent)
    graph.add_node("retrieve_baseline", lambda s: retrieve_baseline(s, index))
    graph.add_node("retrieve_recent", lambda s: retrieve_recent(s, index))
    graph.add_node("correlate", correlate)
    graph.add_node("answer", answer)

    graph.set_entry_point("extract_intent")
    graph.add_edge("extract_intent", "retrieve_baseline")
    graph.add_edge("retrieve_baseline", "retrieve_recent")
    graph.add_edge("retrieve_recent", "correlate")
    graph.add_edge("correlate", "answer")
    graph.add_edge("answer", END)

    return graph.compile()


def run_rca(index: HybridLogIndex, question: str, split_time: Optional[str] = None) -> RCAState:
    app = build_rca_graph(index)
    initial: RCAState = {"question": question, "split_time": split_time}
    return app.invoke(initial)
