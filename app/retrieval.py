"""Hybrid retrieval: dense (vectors) + sparse (BM25) candidates, fused with RRF, then reranked by a cross-encoder.

The cross-encoder score is the evidence gate: passages below ``min_relevance`` are dropped, and if nothing
survives the question is answered as "not found" without ever invoking the LLM.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from app.config import Settings
from app.db import Chunk, Library
from app.ml import Embedder, Reranker
from app.vectors import VectorIndex

RRF_K = 60


@dataclass(frozen=True)
class Passage:
    chunk: Chunk
    relevance: float  # cross-encoder probability, 0-1


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


class Retriever:
    def __init__(
        self, settings: Settings, library: Library, vectors: VectorIndex, embedder: Embedder, reranker: Reranker
    ):
        self.settings = settings
        self.library = library
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        doc_ids: Sequence[str] | None = None,
        rerank_query: str | None = None,
        min_relevance: float | None = None,
        top_k: int | None = None,
    ) -> list[Passage]:
        """``query`` drives candidate search; ``rerank_query`` (default: same) is what passages are judged against."""
        s = self.settings
        threshold = s.min_relevance if min_relevance is None else min_relevance
        dense = [cid for cid, _ in self.vectors.query(self.embedder.embed_query(query), s.dense_candidates, doc_ids)]
        sparse = self.library.keyword_search(query, s.sparse_candidates, doc_ids)
        candidate_ids = reciprocal_rank_fusion([dense, sparse])[: s.rerank_candidates]

        found = self.library.get_chunks(candidate_ids)  # drops ids of deleted / not-ready documents
        chunks = [found[cid] for cid in candidate_ids if cid in found]
        scores = self.reranker.score(rerank_query or query, [c.text for c in chunks])

        passages = sorted(
            (Passage(c, sc) for c, sc in zip(chunks, scores, strict=True) if sc >= threshold),
            key=lambda p: p.relevance,
            reverse=True,
        )
        return passages[: top_k or s.top_k]
