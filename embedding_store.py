"""
embedding_store.py
==================
Incremental hybrid vector + sparse BM25 store with:
  1. Free-tier Google Gemini embeddings (`gemini-embedding-001` via `google-genai`)
     with batching, rate-limit backoff, and query embedding cache
  2. Optional local SentenceTransformer embeddings (`EMBEDDING_PROVIDER=local`)
  3. Deterministic regex-tokenized offline hashing embedder fallback
  4. True incremental inverted-index Okapi BM25 + pre-filtered dense search
     (FAISS when available, exact NumPy cosine fallback otherwise)
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from config import Settings, get_settings
from stream_processor import LogChunk, detect_deploy_transitions

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - pure NumPy fallback handles slim envs
    faiss = None


_TOKEN_RE = re.compile(r"[a-z0-9_.:/=-]+")
_SUBTOKEN_SPLIT_RE = re.compile(r"[._:/=-]+")


def tokenize_log_text(text: str) -> List[str]:
    """Extract whole technical identifiers plus split sub-tokens so symbols like
    `PaymentValidator.validate()` or `card-processor` match cleanly."""
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".:/=-")
        if not cleaned:
            continue
        tokens.append(cleaned)
        parts = [p for p in _SUBTOKEN_SPLIT_RE.split(cleaned) if len(p) >= 2]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    if vecs.size == 0:
        return vecs.astype("float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (vecs / norms).astype("float32")


@dataclass
class IndexedChunk:
    chunk: LogChunk
    vector: np.ndarray


class _HashingFallbackEmbedder:
    """Zero-dependency deterministic token-hash embedder used offline or when
    no API key / local model is available."""

    provider_name = "hashing"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        texts: Sequence[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for token in tokenize_log_text(text):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vecs[i, bucket] += sign
        return _l2_normalize(vecs) if normalize_embeddings else vecs


class _GeminiEmbedder:
    """Free-tier friendly Gemini embedder using `google-genai` batch requests."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dim: int = 384,
        batch_size: int = 10,
        fallback_dim: Optional[int] = None,
    ):
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model_name = model_name
        self.dim = dim
        self.batch_size = batch_size
        self._fallback = _HashingFallbackEmbedder(dim=fallback_dim or dim)
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_limit = 256
        self.last_error: Optional[str] = None
        self.used_fallback = False

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def _call_embed_api(self, batch: List[str]) -> np.ndarray:
        delay = 0.75
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = self._client.models.embed_content(
                    model=self.model_name,
                    contents=batch,
                    config=self._types.EmbedContentConfig(output_dimensionality=self.dim),
                )
                rows = [list(emb.values) for emb in resp.embeddings]
                return _l2_normalize(np.array(rows, dtype="float32"))
            except Exception as exc:  # pragma: no cover - network/API error path
                last_exc = exc
                msg = str(exc)
                low = msg.lower()
                if attempt < 2 and ("429" in low or "quota" in low or "rate" in low or "503" in low):
                    retry_match = re.search(r"retry in ([0-9.]+)s|retryDelay['\"]?:\s*['\"]([0-9.]+)s", msg, re.I)
                    parsed_wait = float(retry_match.group(1) or retry_match.group(2)) if retry_match else delay
                    time.sleep(min(max(parsed_wait + 0.5, delay), 10.0))
                    delay *= 2
                    continue
                raise
        raise last_exc  # type: ignore[misc]

    def encode(
        self,
        texts: Sequence[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")

        # Single-query fast cache for agentic re-ranking / retrieval loops
        if len(texts) == 1 and texts[0] in self._query_cache:
            vec = self._query_cache[texts[0]]
            self._query_cache.move_to_end(texts[0])
            return vec.reshape(1, -1)

        try:
            batches: List[np.ndarray] = []
            text_list = list(texts)
            for start in range(0, len(text_list), self.batch_size):
                batch = text_list[start: start + self.batch_size]
                batches.append(self._call_embed_api(batch))
            result = np.vstack(batches) if batches else np.zeros((0, self.dim), dtype="float32")
            self.last_error = None
            if len(texts) == 1:
                self._query_cache[texts[0]] = result[0]
                if len(self._query_cache) > self._cache_limit:
                    self._query_cache.popitem(last=False)
            return result if normalize_embeddings else result
        except Exception as exc:  # pragma: no cover - graceful runtime fallback
            self.last_error = f"{exc.__class__.__name__}: {exc}"
            self.used_fallback = True
            return self._fallback.encode(texts, normalize_embeddings=normalize_embeddings)


def _load_embedder(settings: Settings):
    """Select embedder according to Settings (`auto` -> Gemini if key else local/hashing)."""
    choice = settings.resolved_embedding_provider
    fallback_reason: Optional[str] = None

    if choice == "gemini" and settings.gemini_api_key:
        try:
            return (
                _GeminiEmbedder(
                    api_key=settings.gemini_api_key,
                    model_name=settings.gemini_embedding_model,
                    dim=settings.gemini_embedding_dim,
                ),
                None,
            )
        except Exception as exc:
            fallback_reason = f"Gemini embedder init failed ({exc.__class__.__name__}: {exc})"

    if choice == "local":
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(settings.local_embedding_model)
            return model, None
        except ImportError:
            if not settings.has_gemini_key and settings.embedding_provider.lower() == "auto":
                fallback_reason = (
                    "No GEMINI_API_KEY set; using offline hashing embeddings "
                    "(set GEMINI_API_KEY for free-tier Gemini embeddings)."
                )
            else:
                fallback_reason = (
                    f"Local embedding model '{settings.local_embedding_model}' unavailable "
                    "(sentence-transformers not installed); using hashing fallback."
                )
        except Exception as exc:
            fallback_reason = (
                f"Local embedding model '{settings.local_embedding_model}' unavailable "
                f"({exc.__class__.__name__}); using hashing fallback."
            )

    if choice == "hashing" and fallback_reason is None:
        fallback_reason = "Hashing offline mode selected (set GEMINI_API_KEY for semantic embeddings)."
    elif fallback_reason is None and not settings.has_gemini_key:
        fallback_reason = "No GEMINI_API_KEY configured; using offline hashing embeddings."

    return _HashingFallbackEmbedder(dim=settings.gemini_embedding_dim), fallback_reason


class IncrementalBM25:
    """True incremental inverted-index Okapi BM25 supporting subset pre-filtering."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_lengths: List[int] = []
        self.total_length: int = 0
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.doc_freqs: Dict[str, int] = defaultdict(int)

    @property
    def num_docs(self) -> int:
        return len(self.doc_lengths)

    @property
    def avg_doc_length(self) -> float:
        return (self.total_length / self.num_docs) if self.num_docs else 0.0

    def add_documents(self, texts: Sequence[str]) -> None:
        for text in texts:
            doc_id = len(self.doc_lengths)
            tokens = tokenize_log_text(text)
            self.doc_lengths.append(len(tokens))
            self.total_length += len(tokens)
            counts = Counter(tokens)
            for term, tf in counts.items():
                self.postings[term].append((doc_id, tf))
                self.doc_freqs[term] += 1

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_indices: Optional[Iterable[int]] = None,
    ) -> List[Tuple[int, float]]:
        if self.num_docs == 0:
            return []
        query_tokens = list(dict.fromkeys(tokenize_log_text(query)))
        if not query_tokens:
            return []

        eligible_set = set(candidate_indices) if candidate_indices is not None else None
        avgdl = self.avg_doc_length or 1.0
        scores: Dict[int, float] = defaultdict(float)

        for term in query_tokens:
            df = self.doc_freqs.get(term, 0)
            if df == 0:
                continue
            # Robertson-Sparck Jones IDF with +1 smoothing to stay non-negative
            idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            for doc_id, tf in self.postings[term]:
                if eligible_set is not None and doc_id not in eligible_set:
                    continue
                dl = self.doc_lengths[doc_id] or 1
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[doc_id] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(
            ((doc_id, score) for doc_id, score in scores.items() if score > 0.0),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_k]


class HybridLogIndex:
    """Hybrid dense + BM25 log chunk store with metadata pre-filtering."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        settings: Optional[Settings] = None,
    ):
        self.settings = settings or get_settings()
        if model_name and model_name != self.settings.local_embedding_model:
            self.settings = Settings(
                **{**self.settings.__dict__, "local_embedding_model": model_name}
            )
        self.embedder, self.degraded_reason = _load_embedder(self.settings)
        self.dim = int(self.embedder.get_sentence_embedding_dimension())
        self.faiss_index = faiss.IndexFlatIP(self.dim) if faiss is not None else None
        self.chunks: List[LogChunk] = []
        self._chunk_ids: set[str] = set()
        self._vectors: Optional[np.ndarray] = None
        self._start_times: List[datetime] = []
        self._end_times: List[datetime] = []
        self.bm25 = IncrementalBM25()

    @property
    def embedding_provider(self) -> str:
        if getattr(self.embedder, "used_fallback", False):
            return "hashing (fallback)"
        return getattr(self.embedder, "provider_name", "local")

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.embedder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        arr = np.array(vecs, dtype="float32")
        if arr.ndim == 1 and len(texts) == 1:
            arr = arr.reshape(1, -1)
        return _l2_normalize(arr)

    def add_chunks(self, chunks: Sequence[LogChunk]) -> int:
        """Incrementally index new LogChunks, skipping duplicate chunk_ids."""
        fresh = [c for c in chunks if c.chunk_id not in self._chunk_ids]
        if not fresh:
            return 0

        bm25_texts = [c.as_text() for c in fresh]
        embed_texts = [c.as_embedding_text() for c in fresh]
        vectors = self._embed(embed_texts)

        if self.faiss_index is not None:
            self.faiss_index.add(vectors)
        self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])

        for chunk in fresh:
            self._chunk_ids.add(chunk.chunk_id)
            self.chunks.append(chunk)
            self._start_times.append(_parse_iso(chunk.start_time))
            self._end_times.append(_parse_iso(chunk.end_time))

        self.bm25.add_documents(bm25_texts)

        if getattr(self.embedder, "last_error", None):
            self.degraded_reason = self.embedder.last_error
        return len(fresh)

    def filter_indices(
        self,
        since: Optional[str] = None,
        until: Optional[str] = None,
        service: Optional[str] = None,
        deploy_version: Optional[str] = None,
    ) -> List[int]:
        """Pre-filter chunk indices by metadata before running similarity scoring."""
        since_dt = _parse_iso(since) if since else None
        until_dt = _parse_iso(until) if until else None
        eligible: List[int] = []

        for idx, chunk in enumerate(self.chunks):
            if service and chunk.service != service:
                continue
            if deploy_version and chunk.deploy_version != deploy_version:
                continue
            end_dt = self._end_times[idx]
            if since_dt is not None and end_dt < since_dt:
                continue
            if until_dt is not None and end_dt >= until_dt:
                continue
            eligible.append(idx)
        return eligible

    def vector_search(
        self,
        query: str,
        top_k: int = 10,
        candidate_indices: Optional[Sequence[int]] = None,
    ) -> List[Tuple[LogChunk, float]]:
        """Return `[(chunk, cosine_score), ...]` scoped to `candidate_indices` if set."""
        if not self.chunks or self._vectors is None:
            return []
        if candidate_indices is not None and len(candidate_indices) == 0:
            return []

        qvec = self._embed([query])
        if candidate_indices is None and self.faiss_index is not None:
            k = min(top_k, len(self.chunks))
            scores, idxs = self.faiss_index.search(qvec, k)
            return [(self.chunks[i], float(s)) for s, i in zip(scores[0], idxs[0], strict=True) if i != -1]

        idx_arr = (
            np.array(candidate_indices, dtype=np.int64)
            if candidate_indices is not None
            else np.arange(len(self.chunks), dtype=np.int64)
        )
        subset_vecs = self._vectors[idx_arr]
        sims = (subset_vecs @ qvec[0]).astype(float)
        k = min(top_k, len(idx_arr))
        top_local = np.argsort(-sims)[:k]
        return [(self.chunks[int(idx_arr[pos])], float(sims[pos])) for pos in top_local]

    def keyword_search(
        self,
        query: str,
        top_k: int = 10,
        candidate_indices: Optional[Sequence[int]] = None,
    ) -> List[Tuple[LogChunk, float]]:
        """Return `[(chunk, bm25_score), ...]` with `score > 0`, pre-filtered."""
        if not self.chunks:
            return []
        if candidate_indices is not None and len(candidate_indices) == 0:
            return []
        hits = self.bm25.search(query, top_k=top_k, candidate_indices=candidate_indices)
        return [(self.chunks[doc_id], float(score)) for doc_id, score in hits]

    def services(self) -> List[str]:
        return sorted({c.service for c in self.chunks})

    def deploy_versions(self) -> List[str]:
        return sorted({c.deploy_version for c in self.chunks})

    def deploy_transitions(self) -> List[dict[str, Any]]:
        return detect_deploy_transitions(self.chunks)

    def chunks_by_trace(self, trace_ids: Sequence[str], limit: int = 8) -> List[LogChunk]:
        wanted = set(trace_ids)
        if not wanted:
            return []
        matched = [
            chunk
            for chunk in self.chunks
            if any(tid in wanted for tid in chunk.trace_ids)
        ]
        matched.sort(key=lambda c: (c.error_count, c.start_time), reverse=True)
        return matched[:limit]

    def summary(self) -> dict[str, Any]:
        total_events = sum(len(c.events) for c in self.chunks)
        total_errors = sum(c.error_count for c in self.chunks)
        return {
            "total_chunks": len(self.chunks),
            "total_events": total_events,
            "total_errors": total_errors,
            "services": self.services(),
            "deploy_versions": self.deploy_versions(),
            "deploy_transitions": self.deploy_transitions(),
            "embedding_provider": self.embedding_provider,
            "embedding_dim": self.dim,
            "faiss_enabled": self.faiss_index is not None,
            "degraded_reason": self.degraded_reason,
        }
