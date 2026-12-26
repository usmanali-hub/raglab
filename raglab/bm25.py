"""A small BM25 index over chunks (standard library only)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk], token_lists: list[list[str]],
                 *, k1: float = 1.5, b: float = 0.75) -> None:
        if len(chunks) != len(token_lists):
            raise ValueError("chunks and token_lists must align")
        self.chunks = list(chunks)
        self.token_lists = [list(t) for t in token_lists]
        self.k1 = k1
        self.b = b
        self._tf = [Counter(t) for t in self.token_lists]
        self._lengths = [len(t) for t in self.token_lists]
        self.avg_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )
        df: Counter[str] = Counter()
        for tokens in self.token_lists:
            df.update(set(tokens))
        n = len(self.chunks)
        self.idf = {
            term: math.log(1.0 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def __len__(self) -> int:
        return len(self.chunks)

    def score(self, index: int, weighted_terms: dict[str, float]) -> float:
        if not self.chunks or self.avg_length == 0:
            return 0.0
        tf = self._tf[index]
        length = self._lengths[index]
        norm = 1.0 - self.b + self.b * (length / self.avg_length)
        total = 0.0
        for term, weight in weighted_terms.items():
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self.idf.get(term, 0.0)
            total += weight * idf * (freq * (self.k1 + 1.0)) / (
                freq + self.k1 * norm
            )
        return total

    def search(self, weighted_terms: dict[str, float],
               top_k: int = 3) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(chunk, self.score(i, weighted_terms))
            for i, chunk in enumerate(self.chunks)
        ]
        scored = [s for s in scored if s.score > 0.0]
        scored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return scored[:top_k]
