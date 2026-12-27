"""
retriever.py
============
Combines vector search + BM25 + time filtering into a single ranked list.

Fusion method: Reciprocal Rank Fusion (RRF). RRF is used instead of a
weighted score average because vector cosine scores and BM25 scores live on
totally different scales -- RRF sidesteps that by fusing on RANK POSITION,
not raw score magnitude. It's simple, has no tunable weights to overfit,
and is what most production hybrid-search systems (Elasticsearch, Weaviate,
Vespa) use by default.
"""

from datetime import datetime
from typing import List, Optional

from embedding_store import HybridLogIndex
from stream_processor import LogChunk


def _time_filter(chunks_with_score: List[tuple], since: Optional[str], until: Optional[str]) -> List[tuple]:
    if not since and not until:
        return chunks_with_score

    def in_range(chunk: LogChunk) -> bool:
        ts = datetime.fromisoformat(chunk.start_time)
        if since and ts < datetime.fromisoformat(since):
            return False
        if until and ts > datetime.fromisoformat(until):
            return False
        return True

    return [(c, s) for c, s in chunks_with_score if in_range(c)]


def reciprocal_rank_fusion(*ranked_lists: List[tuple], k: int = 60) -> List[tuple]:
    """ranked_lists: each is [(chunk, score), ...] already sorted best-first.
    Returns [(chunk, fused_score), ...] sorted best-first."""
    fused_scores = {}
    chunk_lookup = {}

    for ranked in ranked_lists:
        for rank, (chunk, _score) in enumerate(ranked):
            key = chunk.chunk_id
            chunk_lookup[key] = chunk
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (k + rank + 1)

    fused = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [(chunk_lookup[key], score) for key, score in fused]


def hybrid_retrieve(
    index: HybridLogIndex,
    query: str,
    top_k: int = 8,
    since: Optional[str] = None,
    until: Optional[str] = None,
    service: Optional[str] = None,
) -> List[LogChunk]:
    """Main retrieval entry point used by the RCA agent.

    1. Pull a generous candidate set from vector search AND BM25 separately
    2. Apply time-range filtering (and optional service filter) to each
    3. Fuse the two ranked lists with RRF
    4. Return the top_k fused chunks
    """
    candidate_k = max(top_k * 4, 20)  # over-fetch before filtering/fusing

    vector_hits = index.vector_search(query, top_k=candidate_k)
    keyword_hits = index.keyword_search(query, top_k=candidate_k)

    vector_hits = _time_filter(vector_hits, since, until)
    keyword_hits = _time_filter(keyword_hits, since, until)

    if service:
        vector_hits = [(c, s) for c, s in vector_hits if c.service == service]
        keyword_hits = [(c, s) for c, s in keyword_hits if c.service == service]

    fused = reciprocal_rank_fusion(vector_hits, keyword_hits)
    return [chunk for chunk, _score in fused[:top_k]]
