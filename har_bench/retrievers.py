"""Retrievers share one interface: index(passages), then rank(query) -> doc indices, best first."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from .text import tokenize_char, tokenize_norm, tokenize_raw


class Retriever(Protocol):
    name: str

    def index(self, passages: Sequence[str]) -> None: ...

    def rank(self, queries: Sequence[str]) -> list[list[int]]: ...


class BM25:
    """Okapi BM25 (k1=1.2, b=0.75) over a pluggable tokenizer."""

    def __init__(self, name: str, tokenizer: Callable[[str], list[str]], k1=1.2, b=0.75):
        self.name, self.tokenizer, self.k1, self.b = name, tokenizer, k1, b

    def index(self, passages: Sequence[str]) -> None:
        self.docs = [Counter(self.tokenizer(p)) for p in passages]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.lens.mean()
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for t in set(self.tokenizer(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, d in enumerate(self.docs):
                tf = d.get(t, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                    out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def rank(self, queries: Sequence[str]) -> list[list[int]]:
        """Only passages that share at least one term. A zero-score passage was not retrieved;
        ranking it anyway would hand arbitrary documents to the fusion step."""
        out = []
        for q in queries:
            sc = self.scores(q)
            out.append([int(i) for i in np.argsort(-sc, kind="stable") if sc[i] > 0])
        return out


def bm25_raw() -> BM25:
    return BM25("bm25-raw", tokenize_raw)


def bm25_norm() -> BM25:
    return BM25("bm25-norm", tokenize_norm)


def bm25_char() -> BM25:
    return BM25("bm25-char", tokenize_char)


class Dense:
    """Cosine similarity over embeddings from any encoder with encode(texts, kind)."""

    def __init__(self, name: str, encoder):
        self.name, self.encoder = name, encoder

    def index(self, passages: Sequence[str]) -> None:
        self.matrix = self.encoder.encode(list(passages), kind="passage")

    def scores(self, queries: Sequence[str]) -> np.ndarray:
        q = self.encoder.encode(list(queries), kind="query")
        return q @ self.matrix.T

    def rank(self, queries: Sequence[str]) -> list[list[int]]:
        return [list(np.argsort(-row, kind="stable")) for row in self.scores(queries)]


class Hybrid:
    """Reciprocal rank fusion (k=60) of several retrievers."""

    def __init__(self, name: str, parts: Sequence[Retriever], k: int = 60):
        self.name, self.parts, self.k = name, list(parts), k

    def index(self, passages: Sequence[str]) -> None:
        for p in self.parts:
            p.index(passages)

    def rank(self, queries: Sequence[str]) -> list[list[int]]:
        rankings = [p.rank(queries) for p in self.parts]
        fused = []
        for qi in range(len(queries)):
            score: dict[int, float] = {}
            for r in rankings:
                for pos, doc in enumerate(r[qi]):
                    score[doc] = score.get(doc, 0.0) + 1.0 / (self.k + pos + 1)
            fused.append(sorted(score, key=lambda d: (-score[d], d)))
        return fused
