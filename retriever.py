"""
retriever.py
============
Pre-filtered hybrid search combining dense vector similarity + incremental
BM25 keyword retrieval via Reciprocal Rank Fusion (RRF), plus cross-service
trace expansion for multi-hop root-cause investigations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from embedding_store import HybridLogIndex
from stream_processor import LogChunk


@dataclass
class RetrievedChunk:
    """Chunk accompanied by pre-filtered vector, BM25, and fused RRF telemetry."""

    chunk: LogChunk
    rrf_score: float
    vector_score: Optional[float] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        data = self.chunk.to_dict(include_events=False)
        data.update(
            {
                "rrf_score": round(self.rrf_score, 6),
                "vector_score": round(self.vector_score, 4) if self.vector_score is not None else None,
                "vector_rank": self.vector_rank,
                "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else None,
                "bm25_rank": self.bm25_rank,
            }
        )
        return data


def reciprocal_rank_fusion(*ranked_lists: Sequence[Tuple[LogChunk, float]], k: int = 60) -> List[Tuple[LogChunk, float]]:
    """Fuse multiple sorted `[(chunk, score), ...]` lists via RRF."""
    fused_scores: Dict[str, float] = {}
    chunk_lookup: Dict[str, LogChunk] = {}

    for ranked in ranked_lists:
        for rank, (chunk, _score) in enumerate(ranked):
            key = chunk.chunk_id
            chunk_lookup[key] = chunk
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    fused = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [(chunk_lookup[key], score) for key, score in fused]


def hybrid_retrieve_with_scores(
    index: HybridLogIndex,
    query: str,
    top_k: int = 8,
    since: Optional[str] = None,
    until: Optional[str] = None,
    service: Optional[str] = None,
    deploy_version: Optional[str] = None,
) -> List[RetrievedChunk]:
    """Pre-filter eligible chunks first, then score vector + BM25 and fuse with RRF."""
    eligible_indices = index.filter_indices(
        since=since,
        until=until,
        service=service,
        deploy_version=deploy_version,
    )
    if not eligible_indices:
        return []

    candidate_k = min(max(top_k * 4, 24), len(eligible_indices))
    vector_hits = index.vector_search(query, top_k=candidate_k, candidate_indices=eligible_indices)
    keyword_hits = index.keyword_search(query, top_k=candidate_k, candidate_indices=eligible_indices)

    vec_meta = {c.chunk_id: (s, rank + 1) for rank, (c, s) in enumerate(vector_hits)}
    bm25_meta = {c.chunk_id: (s, rank + 1) for rank, (c, s) in enumerate(keyword_hits)}

    fused = reciprocal_rank_fusion(vector_hits, keyword_hits)
    results: List[RetrievedChunk] = []
    for chunk, rrf in fused[:top_k]:
        v_score, v_rank = vec_meta.get(chunk.chunk_id, (None, None))
        k_score, k_rank = bm25_meta.get(chunk.chunk_id, (None, None))
        results.append(
            RetrievedChunk(
                chunk=chunk,
                rrf_score=rrf,
                vector_score=v_score,
                vector_rank=v_rank,
                bm25_score=k_score,
                bm25_rank=k_rank,
            )
        )
    return results


def hybrid_retrieve(
    index: HybridLogIndex,
    query: str,
    top_k: int = 8,
    since: Optional[str] = None,
    until: Optional[str] = None,
    service: Optional[str] = None,
    deploy_version: Optional[str] = None,
) -> List[LogChunk]:
    """Main retrieval entry point returning ranked LogChunks."""
    return [
        item.chunk
        for item in hybrid_retrieve_with_scores(
            index=index,
            query=query,
            top_k=top_k,
            since=since,
            until=until,
            service=service,
            deploy_version=deploy_version,
        )
    ]


def retrieve_related_traces(
    index: HybridLogIndex,
    seed_chunks: Sequence[LogChunk],
    limit: int = 6,
) -> List[LogChunk]:
    """Expand cross-service context by following trace_ids from error-heavy seed chunks."""
    seen_ids = {c.chunk_id for c in seed_chunks}
    error_trace_ids: List[str] = []
    for chunk in sorted(seed_chunks, key=lambda c: c.error_count, reverse=True):
        for event in chunk.events:
            if event.level in {"ERROR", "CRITICAL", "FATAL", "WARN"}:
                error_trace_ids.append(event.trace_id)
        if len(error_trace_ids) >= 12:
            break

    related = index.chunks_by_trace(error_trace_ids, limit=limit + len(seen_ids))
    return [c for c in related if c.chunk_id not in seen_ids][:limit]
