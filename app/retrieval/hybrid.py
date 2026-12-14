"""Hybrid retrieval: BM25 + cosine similarity, merged with Reciprocal Rank Fusion.

BM25 cannot match across languages, so RRF alone favours same-language chunks.
A few places are therefore reserved for the best embedding hits in the other
language (e.g. a Hebrew passage for an English question).
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from app.retrieval.bm25 import BM25
from app.domain.models import Chunk
from app.interfaces.protocols import Embedder
from app.retrieval.text_tokens import contains_hebrew, tokenize


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        embedder: Embedder,
        *,
        top_k: int = 8,
        reserved_other_language: int = 3,
        rrf_k: int = 60,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not 0 <= reserved_other_language <= top_k:
            raise ValueError("reserved_other_language must be between 0 and top_k")
        self._chunks = list(chunks)
        self._vectors = vectors
        self._embedder = embedder
        self._top_k = top_k
        self._reserved = reserved_other_language
        self._rrf_k = rrf_k
        self._bm25 = BM25([c.text for c in self._chunks], tokenize)
        self._chunk_is_hebrew = [contains_hebrew(c.body) for c in self._chunks]

    async def retrieve(self, question: str) -> list[Chunk]:
        """Best first: fused hits, then the reserved other-language hits."""
        dense = self._dense_ranking(await self._embedder.embed_query(question))
        keyword = self._keyword_ranking(question)
        fused = reciprocal_rank_fusion([dense, keyword], self._rrf_k)

        reserved = self._best_in_other_language(dense, contains_hebrew(question))
        primary = [i for i in fused if i not in reserved][: self._top_k - len(reserved)]
        return [self._chunks[i] for i in primary + reserved]

    def _dense_ranking(self, query_vector: np.ndarray) -> list[int]:
        # Vectors are normalised, so the dot product is cosine similarity.
        return np.argsort(-(self._vectors @ query_vector), kind="stable").tolist()

    def _keyword_ranking(self, question: str) -> list[int]:
        scores = self._bm25.scores(question)
        return [i for i in np.argsort(-scores, kind="stable").tolist() if scores[i] > 0]

    def _best_in_other_language(self, dense: list[int], question_is_hebrew: bool) -> list[int]:
        other = [i for i in dense if self._chunk_is_hebrew[i] != question_is_hebrew]
        return other[: self._reserved]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """score(item) = sum over rankings of 1 / (k + rank). Ties keep the lower index first."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))
