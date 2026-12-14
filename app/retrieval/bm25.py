"""Okapi BM25 keyword scoring over a fixed set of documents."""

import math
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np


class BM25:
    def __init__(
        self,
        documents: Sequence[str],
        tokenize: Callable[[str], list[str]],
        k1: float = 1.5,   # term-frequency saturation
        b: float = 0.75,   # document-length normalisation
    ) -> None:
        self._tokenize = tokenize
        self._k1 = k1
        self._term_counts = [Counter(tokenize(d)) for d in documents]
        lengths = np.array([sum(c.values()) for c in self._term_counts], dtype=float)
        self._length_norm = k1 * (1 - b + b * lengths / lengths.mean())
        n = len(documents)
        doc_freq = Counter(term for counts in self._term_counts for term in counts)
        # "+1" keeps IDF positive even for terms in most documents.
        self._idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def scores(self, query: str) -> np.ndarray:
        """One score per document; 0 means no query term occurs in it."""
        scores = np.zeros(len(self._term_counts))
        for term in set(self._tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([counts.get(term, 0) for counts in self._term_counts], dtype=float)
            scores += idf * tf * (self._k1 + 1) / (tf + self._length_norm)
        return scores
