"""
rca_agent.py
============
True Agentic RAG RCA assistant orchestrated with LangGraph and backed by
Google Gemini's free-tier API (`google-genai`, `gemini-2.5-flash`), with a
deterministic structured offline fallback when `GEMINI_API_KEY` is unset.

Graph topology (with reflection + self-correction loop):

    START -> plan_investigation -> execute_retrieval -> evaluate_evidence
                                         ^                    |
                                         | (needs refinement) |
                                         +--------------------+
                                                              | (sufficient or max_iterations)
                                                              v
                                                      synthesize_answer -> END
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from config import Settings, get_settings
from embedding_store import HybridLogIndex
from retriever import RetrievedChunk, hybrid_retrieve_with_scores, retrieve_related_traces
from stream_processor import LogChunk, compute_window_metrics


class RCAState(TypedDict, total=False):
    question: str
    service: Optional[str]
    symptom: Optional[str]
    search_query: str
    refined_query: Optional[str]
    split_time: Optional[str]
    strategy: str
    top_k: int
    max_iterations: int
    iteration: int
    next_action: str
    sufficient: bool
    baseline_chunks: List[LogChunk]
    recent_chunks: List[LogChunk]
    drilldown_chunks: List[LogChunk]
    baseline_scored: List[dict[str, Any]]
    recent_scored: List[dict[str, Any]]
    correlation: dict[str, Any]
    agent_steps: List[dict[str, Any]]
    completed_actions: List[str]
    llm_provider: str
    llm_model: str
    degraded_reason: Optional[str]
    answer: str


class _AgentLLM:
    """Multi-provider LLM wrapper supporting Google Gemini, Groq, and OpenRouter."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.resolved_llm_provider
        self.model = settings.active_llm_model
        self.degraded_reason: Optional[str] = None
        self._client = None
        self._types = None
        self._api_key: Optional[str] = None
        self._base_url: Optional[str] = None

        if self.provider == "gemini" and settings.gemini_api_key:
            try:
                from google import genai
                from google.genai import types

                self._client = genai.Client(api_key=settings.gemini_api_key)
                self._types = types
            except Exception as exc:
                self.provider = "stub"
                self.degraded_reason = f"Gemini client init failed ({exc.__class__.__name__}: {exc})"
        elif self.provider == "groq" and settings.groq_api_key:
            self._api_key = settings.groq_api_key
            self._base_url = settings.groq_base_url.rstrip("/")
        elif self.provider == "openrouter" and settings.openrouter_api_key:
            self._api_key = settings.openrouter_api_key
            self._base_url = settings.openrouter_base_url.rstrip("/")
        elif settings.llm_provider.lower() in {"gemini", "groq", "openrouter"}:
            self.degraded_reason = (
                f"LLM_PROVIDER={settings.llm_provider} requested, but its API key is not set."
            )
        elif not settings.has_any_llm_key:
            self.degraded_reason = (
                "No LLM API key configured; running deterministic offline mode "
                "(add Gemini, Groq, or OpenRouter key via BYOK or .env)."
            )

    @property
    def is_live(self) -> bool:
        if self.provider == "gemini":
            return self._client is not None
        if self.provider in {"groq", "openrouter"}:
            return bool(self._api_key and self._base_url)
        return False

    def _generate_openai_compat(self, prompt: str, system: str, json_mode: bool) -> Optional[str]:
        import httpx

        messages: List[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/aiboopathiraj/prototype-streamlit"
            headers["X-Title"] = "Agentic Log RCA"

        use_json_format = json_mode
        delay = 0.75
        for attempt in range(3):
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.1 if json_mode else 0.2,
                "max_tokens": 900,
            }
            if use_json_format:
                payload["response_format"] = {"type": "json_object"}

            try:
                resp = httpx.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=30.0,
                )
                if resp.status_code == 400 and use_json_format:
                    # Some OpenRouter free models reject explicit response_format; retry plain JSON prompt
                    use_json_format = False
                    continue
                if resp.status_code in {429, 502, 503} and attempt < 2:
                    time.sleep(delay)
                    delay *= 2
                    continue
                if resp.status_code >= 400:
                    self.degraded_reason = f"{self.provider} API HTTP {resp.status_code}: {resp.text[:240]}"
                    return None
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    content = (choices[0].get("message") or {}).get("content")
                    if content:
                        return str(content).strip()
                return None
            except Exception as exc:  # pragma: no cover - runtime API error guard
                if attempt < 2:
                    time.sleep(delay)
                    delay *= 2
                    continue
                self.degraded_reason = f"{self.provider} API error ({exc.__class__.__name__}: {exc})"
                return None
        return None

    def generate_text(self, prompt: str, system: str = "", json_mode: bool = False) -> Optional[str]:
        if not self.is_live:
            return None
        if self.provider in {"groq", "openrouter"}:
            return self._generate_openai_compat(prompt, system, json_mode)

        delay = 0.75
        for attempt in range(3):
            try:
                cfg_kwargs: Dict[str, Any] = {
                    "temperature": 0.1 if json_mode else 0.2,
                    "max_output_tokens": 900,
                }
                if system:
                    cfg_kwargs["system_instruction"] = system
                if json_mode:
                    cfg_kwargs["response_mime_type"] = "application/json"

                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=self._types.GenerateContentConfig(**cfg_kwargs),
                )
                text = getattr(resp, "text", None)
                if text:
                    return text.strip()
                return None
            except Exception as exc:  # pragma: no cover - runtime API error guard
                msg = str(exc)
                low = msg.lower()
                if attempt < 2 and ("429" in low or "quota" in low or "rate" in low or "503" in low):
                    retry_match = re.search(r"retry in ([0-9.]+)s", msg, re.I)
                    wait_s = float(retry_match.group(1)) + 0.5 if retry_match else delay
                    time.sleep(min(max(wait_s, delay), 10.0))
                    delay *= 2
                    continue
                self.degraded_reason = f"Gemini API fallback triggered ({exc.__class__.__name__}: {exc})"
                return None
        return None


_GeminiLLM = _AgentLLM


def _parse_json_object(raw: Optional[str]) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        parsed = json.loads(raw[start:end])
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _match_service_heuristic(question: str, available_services: List[str]) -> Optional[str]:
    q = question.lower()
    for svc in available_services:
        if svc.lower() in q:
            return svc
        stem = svc.lower().replace("-service", "").replace("_service", "")
        if stem and re.search(rf"\b{re.escape(stem)}\b", q):
            return svc
    return None


def _extract_symptom_heuristic(question: str) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9_-]+", question.lower())
        if tok not in {"why", "are", "is", "the", "after", "latest", "deploy", "deployment", "for", "and", "in", "to", "of"}
    ]
    return " ".join(tokens[:6]) or "errors failures timeout"


def _mine_error_clues(chunks: List[LogChunk], limit: int = 4) -> List[str]:
    """Pull salient error identifiers (exception classes, downstream services) from recent error logs."""
    candidates: Counter[str] = Counter()
    patterns = [
        re.compile(r"downstream service ([a-z0-9-]+)", re.I),
        re.compile(r"\b([A-Z][A-Za-z0-9]+Exception)\b"),
        re.compile(r"\b([A-Z][A-Za-z0-9]+\.[a-zA-Z0-9_]+)\(\)"),
        re.compile(r"\b(DB connection pool exhausted|Circuit breaker OPEN|gateway timeout|Retry limit exceeded)\b", re.I),
    ]
    for chunk in chunks:
        for ev in chunk.events:
            if ev.level not in {"ERROR", "CRITICAL", "FATAL"}:
                continue
            for pat in patterns:
                for match in pat.findall(ev.message):
                    candidates[match] += 1
    return [item for item, _cnt in candidates.most_common(limit)]


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------

def plan_investigation(state: RCAState, index: HybridLogIndex, llm: _AgentLLM) -> RCAState:
    t0 = time.perf_counter()
    question = state["question"]
    available_services = index.services()
    transitions = index.deploy_transitions()

    resolved_split = state.get("split_time")
    auto_split_used = False
    if not resolved_split and transitions:
        resolved_split = transitions[-1]["split_time"]
        auto_split_used = True

    service: Optional[str] = None
    symptom: str = _extract_symptom_heuristic(question)
    search_query: str = symptom
    strategy: str = "comparative_deploy"

    if llm.is_live:
        prompt = (
            "You are planning a log root-cause investigation.\n"
            f"Available services in index: {json.dumps(available_services)}\n"
            f"Detected deploy transitions: {json.dumps(transitions)}\n"
            f"Question: {question}\n\n"
            "Return strictly a JSON object with keys:\n"
            '- "service": exact service string from available_services or null if multi-service/unclear\n'
            '- "symptom": concise 2-6 word symptom phrase\n'
            '- "search_query": focused keyword + error search query\n'
            '- "strategy": one of "comparative_deploy", "trace_investigation", "error_scan"'
        )
        parsed = _parse_json_object(llm.generate_text(prompt, json_mode=True))
        if parsed:
            raw_svc = parsed.get("service")
            service = raw_svc if raw_svc in available_services else None
            symptom = str(parsed.get("symptom") or symptom)
            search_query = str(parsed.get("search_query") or symptom)
            raw_strat = str(parsed.get("strategy") or strategy)
            if raw_strat in {"comparative_deploy", "trace_investigation", "error_scan"}:
                strategy = raw_strat
    else:
        service = _match_service_heuristic(question, available_services)
        if any(word in question.lower() for word in ("downstream", "upstream", "trace", "dependency", "across")):
            strategy = "trace_investigation"

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    steps = list(state.get("agent_steps") or [])
    steps.append(
        {
            "iteration": 0,
            "node": "plan_investigation",
            "action": "plan",
            "detail": (
                f"Target service={service or 'all-services'}, symptom='{symptom}', "
                f"strategy={strategy}, split_time={resolved_split or 'none'}"
                + (" (auto-detected from deploy transition)" if auto_split_used else "")
            ),
            "elapsed_ms": elapsed_ms,
        }
    )

    return {
        **state,
        "service": service,
        "symptom": symptom,
        "search_query": search_query,
        "split_time": resolved_split,
        "strategy": strategy,
        "iteration": 0,
        "next_action": "initial_split",
        "sufficient": False,
        "baseline_chunks": [],
        "recent_chunks": [],
        "drilldown_chunks": [],
        "baseline_scored": [],
        "recent_scored": [],
        "completed_actions": [],
        "agent_steps": steps,
        "llm_provider": llm.provider if llm.is_live else "stub",
        "llm_model": llm.model if llm.is_live else "deterministic-offline",
        "degraded_reason": llm.degraded_reason,
    }


def _merge_scored(existing: List[LogChunk], incoming: List[RetrievedChunk]) -> List[LogChunk]:
    by_id = {c.chunk_id: c for c in existing}
    merged = list(existing)
    for item in incoming:
        if item.chunk.chunk_id not in by_id:
            by_id[item.chunk.chunk_id] = item.chunk
            merged.append(item.chunk)
    return merged


def execute_retrieval(state: RCAState, index: HybridLogIndex) -> RCAState:
    t0 = time.perf_counter()
    action = state.get("next_action", "initial_split")
    iteration = int(state.get("iteration", 0))
    top_k = int(state.get("top_k", 6))
    service = state.get("service")
    split_time = state.get("split_time")
    base_query = state.get("refined_query") or state.get("search_query") or state.get("question", "")

    baseline_chunks = list(state.get("baseline_chunks") or [])
    recent_chunks = list(state.get("recent_chunks") or [])
    drilldown_chunks = list(state.get("drilldown_chunks") or [])
    baseline_scored = list(state.get("baseline_scored") or [])
    recent_scored = list(state.get("recent_scored") or [])
    completed = list(state.get("completed_actions") or [])
    correlation = dict(state.get("correlation") or {})

    detail = ""
    if action == "initial_split":
        correlation = compute_window_metrics(index.chunks, service=service, split_time=split_time)
        b_query = f"{state.get('symptom', '')} {service or ''} baseline operation".strip()
        r_query = f"{base_query} {service or ''} error failure timeout exception".strip()

        b_hits = hybrid_retrieve_with_scores(
            index, b_query, top_k=top_k, until=split_time, service=service
        )
        r_hits = hybrid_retrieve_with_scores(
            index, r_query, top_k=top_k, since=split_time, service=service
        )
        baseline_chunks = [h.chunk for h in b_hits]
        recent_chunks = [h.chunk for h in r_hits]
        baseline_scored = [h.to_dict() for h in b_hits]
        recent_scored = [h.to_dict() for h in r_hits]
        detail = (
            f"Pre-filtered hybrid search (service={service or 'all'}): "
            f"{len(baseline_chunks)} baseline chunks, {len(recent_chunks)} recent chunks."
        )

    elif action == "broaden_scope":
        service = None
        correlation = compute_window_metrics(index.chunks, service=None, split_time=split_time)
        b_hits = hybrid_retrieve_with_scores(
            index, f"{state.get('symptom', '')} baseline", top_k=top_k, until=split_time, service=None
        )
        r_hits = hybrid_retrieve_with_scores(
            index, f"{base_query} error failure timeout", top_k=top_k, since=split_time, service=None
        )
        baseline_chunks = _merge_scored(baseline_chunks, b_hits)
        recent_chunks = _merge_scored(recent_chunks, r_hits)
        baseline_scored = [h.to_dict() for h in b_hits]
        recent_scored = [h.to_dict() for h in r_hits]
        detail = (
            f"Broadened scope across all services ({index.services()}): "
            f"baseline total={len(baseline_chunks)}, recent total={len(recent_chunks)}."
        )

    elif action == "follow_error_clues":
        clues = _mine_error_clues(recent_chunks)
        clue_query = f"{base_query} {' '.join(clues)}".strip()
        trace_related = retrieve_related_traces(index, recent_chunks, limit=top_k)
        clue_hits = hybrid_retrieve_with_scores(
            index, clue_query, top_k=top_k, since=split_time, service=None
        )
        recent_ids = {c.chunk_id for c in recent_chunks}
        filtered_clue_hits = [h for h in clue_hits if h.chunk.chunk_id not in recent_ids]
        merged_drill = _merge_scored(drilldown_chunks, filtered_clue_hits)
        seen_ids = {c.chunk_id for c in merged_drill} | recent_ids
        for chunk in trace_related:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                merged_drill.append(chunk)
        drilldown_chunks = merged_drill
        detail = (
            f"Followed trace_ids & error clues ({clues or ['none']}): "
            f"added {len(drilldown_chunks)} cross-service/clue chunks."
        )

    elif action == "refine_query":
        refined = state.get("refined_query") or f"{base_query} error exception timeout"
        r_hits = hybrid_retrieve_with_scores(
            index, refined, top_k=top_k, since=split_time, service=service
        )
        recent_chunks = _merge_scored(recent_chunks, r_hits)
        recent_scored = [h.to_dict() for h in r_hits] or recent_scored
        detail = f"Re-queried with '{refined}': recent chunk pool now {len(recent_chunks)}."

    completed.append(action)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    steps = list(state.get("agent_steps") or [])
    steps.append(
        {
            "iteration": iteration,
            "node": "execute_retrieval",
            "action": action,
            "detail": detail,
            "elapsed_ms": elapsed_ms,
        }
    )

    return {
        **state,
        "service": service,
        "baseline_chunks": baseline_chunks,
        "recent_chunks": recent_chunks,
        "drilldown_chunks": drilldown_chunks,
        "baseline_scored": baseline_scored,
        "recent_scored": recent_scored,
        "correlation": correlation,
        "completed_actions": completed,
        "agent_steps": steps,
    }


def evaluate_evidence(state: RCAState, index: HybridLogIndex, llm: _AgentLLM) -> RCAState:
    t0 = time.perf_counter()
    iteration = int(state.get("iteration", 0))
    max_iterations = int(state.get("max_iterations", 3))
    completed = set(state.get("completed_actions") or [])
    recent_chunks = list(state.get("recent_chunks") or [])
    baseline_chunks = list(state.get("baseline_chunks") or [])
    drilldown_chunks = list(state.get("drilldown_chunks") or [])
    correlation = dict(state.get("correlation") or {})

    recent_error_chunks = [c for c in recent_chunks if c.error_count > 0]
    global_errors = sum(c.error_count for c in index.chunks)

    sufficient = True
    next_action = "synthesize"
    refined_query = state.get("refined_query")
    reason = "Retrieved baseline, recent, and quantitative correlation evidence is sufficient."

    if iteration + 1 >= max_iterations:
        sufficient = True
        next_action = "synthesize"
        reason = f"Reached max_iterations={max_iterations}; synthesizing best gathered evidence."
    elif (not recent_chunks or not recent_error_chunks) and state.get("service") and global_errors > 0 and "broaden_scope" not in completed:
        sufficient = False
        next_action = "broaden_scope"
        reason = (
            f"Scoped service '{state.get('service')}' had {len(recent_error_chunks)} error chunks, "
            f"while index contains {global_errors} global errors; broadening to all services."
        )
    elif llm.is_live:
        clues = _mine_error_clues(recent_chunks)
        prompt = (
            "Evaluate whether retrieved log evidence is sufficient to answer the RCA question.\n"
            f"Question: {state['question']}\n"
            f"Iteration: {iteration + 1} of {max_iterations}\n"
            f"Completed actions: {sorted(completed)}\n"
            f"Correlation summary: {json.dumps(correlation)}\n"
            f"Baseline chunks: {len(baseline_chunks)}, Recent chunks: {len(recent_chunks)}, "
            f"Recent error chunks: {len(recent_error_chunks)}, Drilldown chunks: {len(drilldown_chunks)}\n"
            f"Error clues spotted: {clues}\n\n"
            "Available next actions:\n"
            '- "synthesize": evidence is enough to give a concrete, cited answer\n'
            '- "follow_error_clues": trace cross-service calls or downstream error clues\n'
            '- "broaden_scope": widen search across all services\n'
            '- "refine_query": run a sharper keyword/semantic query\n\n'
            'Respond strictly with JSON: {"sufficient": bool, "next_action": str, "refined_query": str|null, "reason": str}'
        )
        parsed = _parse_json_object(llm.generate_text(prompt, json_mode=True))
        if parsed:
            cand_action = str(parsed.get("next_action") or "synthesize")
            cand_sufficient = bool(parsed.get("sufficient", True))
            cand_reason = str(parsed.get("reason") or reason)
            if not cand_sufficient and cand_action in {"broaden_scope", "follow_error_clues", "refine_query"}:
                if cand_action not in completed:
                    sufficient = False
                    next_action = cand_action
                    refined_query = parsed.get("refined_query") or refined_query
                    reason = cand_reason
                else:
                    sufficient = True
                    next_action = "synthesize"
                    reason = f"Action '{cand_action}' already completed; proceeding to synthesis."
            else:
                sufficient = True
                next_action = "synthesize"
                reason = cand_reason
    else:
        # Deterministic agentic reflection when running offline without Gemini key
        clues = _mine_error_clues(recent_chunks)
        if (
            iteration == 0
            and "follow_error_clues" not in completed
            and (clues or state.get("strategy") == "trace_investigation")
            and not drilldown_chunks
        ):
            sufficient = False
            next_action = "follow_error_clues"
            refined_query = " ".join(clues) if clues else state.get("search_query")
            reason = f"Found error clues / trace context ({clues or ['trace_investigation']}); tracing cross-service impact."

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    steps = list(state.get("agent_steps") or [])
    steps.append(
        {
            "iteration": iteration,
            "node": "evaluate_evidence",
            "action": "synthesize" if sufficient else f"reroute:{next_action}",
            "detail": reason,
            "elapsed_ms": elapsed_ms,
        }
    )

    return {
        **state,
        "iteration": iteration + 1 if not sufficient else iteration,
        "sufficient": sufficient,
        "next_action": next_action,
        "refined_query": refined_query,
        "agent_steps": steps,
        "degraded_reason": llm.degraded_reason or state.get("degraded_reason"),
    }


def _route_after_evaluation(state: RCAState) -> str:
    return "synthesize" if state.get("sufficient", True) else "continue"


def _deterministic_answer(state: RCAState) -> str:
    corr = state.get("correlation") or {}
    b_rate = corr.get("baseline_error_rate", 0.0)
    r_rate = corr.get("recent_error_rate", 0.0)
    delta = corr.get("error_rate_delta", round(r_rate - b_rate, 4))
    b_vers = corr.get("baseline_deploy_versions") or ["unknown"]
    r_vers = corr.get("recent_deploy_versions") or ["unknown"]
    top_errs = corr.get("top_recent_errors") or []
    recent = state.get("recent_chunks") or []
    drill = state.get("drilldown_chunks") or []
    cited_ids = list(dict.fromkeys(c.chunk_id for c in (recent[:3] + drill[:2])))

    top_err_str = "; ".join(f"{e['message']} ({e['count']}x)" for e in top_errs[:3]) or "no recurring error lines"
    version_note = (
        f"Deploy shifted from {', '.join(b_vers)} to {', '.join(r_vers)}"
        if corr.get("deploy_version_changed")
        else f"Deploy versions observed: {', '.join(r_vers)}"
    )
    return (
        "[Deterministic Offline Synthesis — set GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY (or use BYOK in the sidebar) for live LLM synthesis]\n\n"
        f"**Summary ({corr.get('scope_service', 'all-services')}):** Error rate moved from "
        f"{b_rate:.1%} ({corr.get('baseline_errors', 0)}/{corr.get('baseline_events', 0)} events) in baseline "
        f"to {r_rate:.1%} ({corr.get('recent_errors', 0)}/{corr.get('recent_events', 0)} events) post-split "
        f"({delta:+.1%}). {version_note}.\n\n"
        f"**Dominant failure signatures:** {top_err_str}.\n\n"
        f"**Cited chunks:** {', '.join(cited_ids) if cited_ids else 'none retrieved'}."
    )


def synthesize_answer(state: RCAState, llm: _AgentLLM) -> RCAState:
    t0 = time.perf_counter()

    def _fmt(chunks: List[LogChunk], limit: int = 5) -> str:
        if not chunks:
            return "(none retrieved)"
        return "\n---\n".join(f"[{c.chunk_id}]\n{c.as_text()}" for c in chunks[:limit])

    prompt = (
        "You are a precise, evidence-driven SRE Root-Cause Analysis assistant.\n\n"
        f"Question: {state['question']}\n\n"
        "Unbiased full-window telemetry correlation:\n"
        f"{json.dumps(state.get('correlation', {}), indent=2)}\n\n"
        f"BASELINE evidence (before split_time={state.get('split_time')}):\n"
        f"{_fmt(state.get('baseline_chunks', []), limit=4)}\n\n"
        f"RECENT evidence (after split_time={state.get('split_time')}):\n"
        f"{_fmt(state.get('recent_chunks', []), limit=5)}\n\n"
        "CROSS-SERVICE / CLUE DRILLDOWN evidence:\n"
        f"{_fmt(state.get('drilldown_chunks', []), limit=4)}\n\n"
        "Write a concise root-cause analysis (~150 words max). Cite exact chunk IDs, "
        "deploy version changes, error-rate delta from the quantitative telemetry above, "
        "and dominant failing operations/dependencies. State clearly if evidence is insufficient."
    )

    answer_text = llm.generate_text(
        prompt,
        system="You synthesize root-cause explanations strictly from cited log telemetry.",
    )
    if not answer_text:
        answer_text = _deterministic_answer(state)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    steps = list(state.get("agent_steps") or [])
    steps.append(
        {
            "iteration": int(state.get("iteration", 0)),
            "node": "synthesize_answer",
            "action": "answer",
            "detail": f"Generated RCA answer using {llm.provider + ' ' + llm.model if llm.is_live else 'deterministic offline synthesizer'}.",
            "elapsed_ms": elapsed_ms,
        }
    )

    return {
        **state,
        "answer": answer_text,
        "agent_steps": steps,
        "llm_provider": llm.provider if llm.is_live else "stub",
        "llm_model": llm.model if llm.is_live else "deterministic-offline",
        "degraded_reason": llm.degraded_reason or state.get("degraded_reason"),
    }


# ---------------------------------------------------------------------------
# Graph Assembly & Entrypoint
# ---------------------------------------------------------------------------

def build_rca_graph(index: HybridLogIndex, settings: Optional[Settings] = None):
    cfg = settings or getattr(index, "settings", None) or get_settings()
    llm = _AgentLLM(cfg)

    graph = StateGraph(RCAState)
    graph.add_node("plan_investigation", lambda s: plan_investigation(s, index, llm))
    graph.add_node("execute_retrieval", lambda s: execute_retrieval(s, index))
    graph.add_node("evaluate_evidence", lambda s: evaluate_evidence(s, index, llm))
    graph.add_node("synthesize_answer", lambda s: synthesize_answer(s, llm))

    graph.set_entry_point("plan_investigation")
    graph.add_edge("plan_investigation", "execute_retrieval")
    graph.add_edge("execute_retrieval", "evaluate_evidence")
    graph.add_conditional_edges(
        "evaluate_evidence",
        _route_after_evaluation,
        {
            "continue": "execute_retrieval",
            "synthesize": "synthesize_answer",
        },
    )
    graph.add_edge("synthesize_answer", END)

    return graph.compile()


def run_rca(
    index: HybridLogIndex,
    question: str,
    split_time: Optional[str] = None,
    max_iterations: Optional[int] = None,
    top_k: Optional[int] = None,
    settings: Optional[Settings] = None,
) -> RCAState:
    cfg = settings or getattr(index, "settings", None) or get_settings()
    app = build_rca_graph(index, settings=cfg)
    initial: RCAState = {
        "question": question,
        "split_time": split_time,
        "max_iterations": max_iterations or cfg.max_agent_iterations,
        "top_k": top_k or cfg.default_top_k,
    }
    return app.invoke(initial)
