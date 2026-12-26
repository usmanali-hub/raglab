"""A small extractive RAG pipeline with switchable targeted fixes.

Baseline configuration reproduces a plain pipeline: fixed-size chunks with
no overlap, BM25 over stopword-stripped tokens, answer extracted from the
top-ranked chunk, never abstains.  Each fix is one flag, so the harness can
ablate exactly one change per failure mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from .bm25 import BM25Index, ScoredChunk
from .chunking import Chunk, chunk_text
from .tokenize import NEGATIONS, expand_synonyms, tokenize

ABSTAIN_TEXT = "I don't know."


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    title: str = ""
    date: int = 0  # larger is newer; 0 means undated
    group: str | None = None  # versions of one document share a group


@dataclass(frozen=True)
class PipelineConfig:
    chunk_size: int = 16
    overlap: int = 0
    synonym_expansion: bool = False
    recency_dedup: bool = False
    rerank: bool = False
    negation_aware: bool = False
    multi_hop: bool = False
    numeric_normalization: bool = False
    abstain_threshold: float = 0.0  # min query-term coverage in top chunk
    top_k: int = 3

    def with_fix(self, **changes: object) -> "PipelineConfig":
        return replace(self, **changes)  # type: ignore[arg-type]


BASELINE = PipelineConfig()


@dataclass(frozen=True)
class Answer:
    text: str
    abstained: bool
    retrieved: tuple[ScoredChunk, ...] = field(default_factory=tuple)
    coverage: float = 0.0

    @property
    def retrieved_doc_ids(self) -> list[str]:
        seen: list[str] = []
        for scored in self.retrieved:
            if scored.chunk.doc_id not in seen:
                seen.append(scored.chunk.doc_id)
        return seen


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)+\b|\b[A-Z][a-z]{2,}\b")


def extract_entities(text: str, exclude: set[str]) -> list[str]:
    """Capitalised names in ``text`` that are not already in the query."""
    entities: list[str] = []
    for match in _ENTITY_RE.findall(text):
        if any(word.lower() in exclude for word in match.split()):
            continue
        if match in ("The", "This", "That", "Project"):
            continue
        if match not in entities:
            entities.append(match)
    return entities


class RAGPipeline:
    def __init__(self, documents: list[Document],
                 config: PipelineConfig = BASELINE) -> None:
        self.config = config
        docs = list(documents)
        if config.recency_dedup:
            docs = self._dedup_by_recency(docs)
        self.documents = docs
        chunks: list[Chunk] = []
        for doc in docs:
            chunks.extend(
                chunk_text(
                    doc.doc_id, doc.text, size=config.chunk_size,
                    overlap=config.overlap, title=doc.title,
                    date=doc.date, group=doc.group,
                )
            )
        self.chunks = chunks
        self._chunk_tokens = [self._tokens(c.text) for c in chunks]
        self.index = BM25Index(chunks, self._chunk_tokens)

    # -- internals -----------------------------------------------------
    def _tokens(self, text: str) -> list[str]:
        return tokenize(
            text,
            keep_negations=self.config.negation_aware,
            normalize_numbers=self.config.numeric_normalization,
        )

    @staticmethod
    def _dedup_by_recency(docs: list[Document]) -> list[Document]:
        """Keep only the newest document per group.

        Ties (equal or missing dates) keep the first document seen, which
        is exactly how this fix fails when version metadata is absent.
        """
        best: dict[str, Document] = {}
        order: list[str] = []
        ungrouped: list[Document] = []
        for doc in docs:
            if doc.group is None:
                ungrouped.append(doc)
                continue
            if doc.group not in best:
                best[doc.group] = doc
                order.append(doc.group)
            elif doc.date > best[doc.group].date:
                best[doc.group] = doc
        return [best[g] for g in order] + ungrouped

    def _weighted_query(self, query: str) -> tuple[list[str], dict[str, float]]:
        terms = self._tokens(query)
        if self.config.synonym_expansion:
            return terms, expand_synonyms(terms)
        return terms, {term: 1.0 for term in terms}

    def _rerank(self, candidates: list[ScoredChunk],
                query_terms: list[str]) -> list[ScoredChunk]:
        """Phrase, coverage and title bonuses over BM25 candidates."""
        query_set = set(query_terms)
        bigrams = list(zip(query_terms, query_terms[1:]))
        reranked: list[ScoredChunk] = []
        for scored in candidates:
            chunk_tokens = self._tokens(scored.chunk.text)
            token_set = set(chunk_tokens)
            coverage = (
                len(query_set & token_set) / len(query_set) if query_set else 0.0
            )
            chunk_bigrams = set(zip(chunk_tokens, chunk_tokens[1:]))
            phrase_hits = sum(1 for bg in bigrams if bg in chunk_bigrams)
            title_tokens = set(self._tokens(scored.chunk.title))
            title_hits = len(query_set & title_tokens)
            bonus = 2.0 * phrase_hits + 1.5 * coverage + 0.75 * title_hits
            reranked.append(ScoredChunk(scored.chunk, scored.score + bonus))
        reranked.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return reranked

    def _apply_negation(self, candidates: list[ScoredChunk],
                        query_terms: list[str]) -> list[ScoredChunk]:
        if not (set(query_terms) & NEGATIONS):
            return candidates
        adjusted: list[ScoredChunk] = []
        for scored in candidates:
            chunk_terms = set(self._tokens(scored.chunk.text))
            delta = 3.0 if chunk_terms & NEGATIONS else -3.0
            adjusted.append(ScoredChunk(scored.chunk, scored.score + delta))
        adjusted.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return adjusted

    def _retrieve(self, query: str) -> tuple[list[str], list[ScoredChunk]]:
        terms, weighted = self._weighted_query(query)
        pool = max(self.config.top_k, 10) if (
            self.config.rerank or self.config.negation_aware
        ) else self.config.top_k
        candidates = self.index.search(weighted, top_k=pool)
        if self.config.rerank:
            candidates = self._rerank(candidates, terms)
        if self.config.negation_aware:
            candidates = self._apply_negation(candidates, terms)
        return terms, candidates[: self.config.top_k]

    def _extract(self, chunk: Chunk, query_terms: list[str]) -> str:
        sentences = _sentences(chunk.text) or [chunk.text]
        query_set = set(query_terms)

        def sentence_score(sentence: str) -> int:
            return len(query_set & set(self._tokens(sentence)))

        return max(sentences, key=sentence_score)

    def _coverage(self, chunk: Chunk, query_terms: list[str]) -> float:
        query_set = set(query_terms)
        if not query_set:
            return 0.0
        return len(query_set & set(self._tokens(chunk.text))) / len(query_set)

    # -- public API ----------------------------------------------------
    def search(self, query: str) -> list[ScoredChunk]:
        return self._retrieve(query)[1]

    def answer(self, query: str) -> Answer:
        terms, retrieved = self._retrieve(query)
        if not retrieved:
            return Answer(ABSTAIN_TEXT, abstained=True, retrieved=(), coverage=0.0)

        answer_chunk = retrieved[0].chunk
        if self.config.multi_hop:
            retrieved, answer_chunk = self._second_hop(query, terms, retrieved)

        coverage = self._coverage(answer_chunk, terms)
        if coverage < self.config.abstain_threshold:
            return Answer(
                ABSTAIN_TEXT, abstained=True,
                retrieved=tuple(retrieved), coverage=coverage,
            )
        return Answer(
            self._extract(answer_chunk, terms), abstained=False,
            retrieved=tuple(retrieved), coverage=coverage,
        )

    def _second_hop(
        self, query: str, terms: list[str], first: list[ScoredChunk]
    ) -> tuple[list[ScoredChunk], Chunk]:
        """Expand the query with entities from the first hop and re-search.

        Only capitalised names are recognised as bridge entities, so a
        lowercase codename bridge is missed; the harness keeps such cases.
        """
        exclude = {t.lower() for t in terms}
        # A bridge entity is a capitalised name in a first-hop chunk that
        # also appears in a different document: it links the two.  Names
        # appearing only in one retrieved chunk (often the answer itself,
        # when it was already retrieved) are not bridges.
        entities: list[str] = []
        for scored in first:
            for entity in extract_entities(scored.chunk.text, exclude):
                if entity in entities:
                    continue
                entity_tokens = set(self._tokens(entity))
                linked = any(
                    other.chunk_id != scored.chunk.chunk_id
                    and entity_tokens <= set(self._tokens(other.text))
                    for other in self.chunks
                )
                if linked:
                    entities.append(entity)
        if not entities:
            return first, first[0].chunk
        expanded = query + " " + " ".join(entities[:2])
        _, second = self._retrieve(expanded)
        if not second:
            return first, first[0].chunk
        merged: list[ScoredChunk] = [first[0]]
        for scored in second:
            if all(scored.chunk.chunk_id != m.chunk.chunk_id for m in merged):
                merged.append(scored)
            if len(merged) >= self.config.top_k:
                break
        # The answer document mentions a bridge entity plus the asked-for
        # attribute (query terms the bridge document itself does not
        # contain, e.g. "office"/"city").  The bridge document re-ranks
        # highly once its entities are added to the query, so it is
        # excluded explicitly rather than trusted to fall away.
        entity_tokens = {
            token for entity in entities for token in self._tokens(entity)
        }
        # The bridge chunk is the entity-bearing first-hop chunk that
        # overlaps the query most; attribute terms are what it lacks.
        entity_chunks = [
            s for s in first
            if set(self._tokens(s.chunk.text)) & entity_tokens
        ]
        bridge_chunk = max(
            entity_chunks,
            key=lambda s: len(set(terms) & set(self._tokens(s.chunk.text))),
            default=first[0],
        )
        attribute_terms = set(terms) - set(self._tokens(bridge_chunk.chunk.text))
        candidates = [
            s for s in second
            if s.chunk.chunk_id != bridge_chunk.chunk.chunk_id
            and set(self._tokens(s.chunk.text)) & entity_tokens
            and attribute_terms & set(self._tokens(s.chunk.text))
        ]
        if candidates:
            candidates.sort(
                key=lambda s: (
                    -len(attribute_terms & set(self._tokens(s.chunk.text))),
                    -s.score,
                    s.chunk.chunk_id,
                )
            )
            return merged, candidates[0].chunk
        first_ids = {s.chunk.chunk_id for s in first}
        fresh = [s for s in second if s.chunk.chunk_id not in first_ids]
        answer_chunk = fresh[0].chunk if fresh else second[0].chunk
        return merged, answer_chunk
