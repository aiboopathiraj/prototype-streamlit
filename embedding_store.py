"""
embedding_store.py
===================
Embeds LogChunks and stores them in a hybrid index:
  - Dense vector index (FAISS here; swap for Milvus in production - same
    add()/search() shape, just a different client)
  - Sparse keyword index (BM25, stands in for Elasticsearch's inverted index)

Both indexes share chunk metadata (timestamp, service, deploy_version) so
the retriever can apply time-based filtering cheaply before doing the more
expensive vector/keyword scoring.

Why hybrid instead of vector-only:
  - Vector search is great at "logs that mean roughly the same thing"
  - BM25 is great at exact tokens: error codes, stack trace class names,
    transaction IDs -- things embeddings tend to smear together
  - Combining both (via Reciprocal Rank Fusion) beats either alone
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import hashlib

import numpy as np
import faiss
from rank_bm25 import BM25Okapi

from stream_processor import LogChunk


@dataclass
class IndexedChunk:
    chunk: LogChunk
    vector: np.ndarray


class _HashingFallbackEmbedder:
    """Deterministic, dependency-free embedder used ONLY when the real
    sentence-transformers model can't be downloaded (e.g. no internet
    access, air-gapped CI, this sandbox). It hashes tokens into a fixed-size
    vector -- captures keyword overlap, not deep semantics. Swap back to
    SentenceTransformer in any environment with model access; that's the
    intended production path.
    """
    def __init__(self, dim: int = 384):
        self.dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        vecs = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for token in text.lower().split():
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                vecs[i, h % self.dim] += 1.0
            norm = np.linalg.norm(vecs[i])
            if normalize_embeddings and norm > 0:
                vecs[i] /= norm
        return vecs


def _load_embedder(model_name: str):
    """Tries the real embedding model first; falls back to the hashing
    embedder if the model can't be fetched (no network / no HF access)."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except Exception as e:
        print(f"[embedding_store] Could not load '{model_name}' ({e.__class__.__name__}: "
              f"{e}). Falling back to offline hashing embedder -- for real semantic "
              f"quality, ensure the environment can reach huggingface.co.")
        return _HashingFallbackEmbedder()


class HybridLogIndex:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # Small, fast model -- good enough for log semantics and cheap
        # enough to run on every streaming window in real time.
        self.embedder = _load_embedder(model_name)
        self.dim = self.embedder.get_sentence_embedding_dimension()

        self.faiss_index = faiss.IndexFlatIP(self.dim)  # cosine via normalized IP
        self.chunks: List[LogChunk] = []          # positional == faiss row id
        self.bm25: Optional[BM25Okapi] = None
        self._bm25_corpus_tokens: List[List[str]] = []

    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(vecs, dtype="float32")

    def add_chunks(self, chunks: List[LogChunk]):
        """Called continuously as new windows arrive from the stream
        processor -- this is the 'real-time' part: indexing happens
        incrementally, not as a nightly batch job."""
        if not chunks:
            return
        texts = [c.as_text() for c in chunks]
        vectors = self._embed(texts)

        self.faiss_index.add(vectors)
        self.chunks.extend(chunks)

        # Rebuild BM25 corpus (BM25Okapi has no incremental add API;
        # for real ES you'd just index new docs, no rebuild needed)
        self._bm25_corpus_tokens.extend([t.lower().split() for t in texts])
        self.bm25 = BM25Okapi(self._bm25_corpus_tokens)

    def vector_search(self, query: str, top_k: int = 10) -> List[tuple]:
        """Returns [(chunk, score), ...] sorted by cosine similarity."""
        if not self.chunks:
            return []
        qvec = self._embed([query])
        scores, idxs = self.faiss_index.search(qvec, min(top_k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], idxs[0]) if i != -1]

    def keyword_search(self, query: str, top_k: int = 10) -> List[tuple]:
        """Returns [(chunk, bm25_score), ...] sorted by BM25 score."""
        if not self.chunks or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(query.lower().split())
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
