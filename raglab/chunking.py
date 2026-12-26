"""Word-window chunking, with optional overlap."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    start_word: int
    end_word: int  # exclusive
    title: str = ""
    date: int = 0
    group: str | None = None


def chunk_text(
    doc_id: str,
    text: str,
    *,
    size: int = 16,
    overlap: int = 0,
    title: str = "",
    date: int = 0,
    group: str | None = None,
) -> list[Chunk]:
    """Split ``text`` into word windows of ``size`` words.

    ``overlap`` words are repeated between consecutive windows.  A span of
    evidence that crosses a window boundary is only present whole in some
    chunk when the overlap is large enough to cover the crossing.
    """
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}#{index}",
                text=" ".join(words[start:end]),
                start_word=start,
                end_word=end,
                title=title,
                date=date,
                group=group,
            )
        )
        if end == len(words):
            break
        start += step
        index += 1
    return chunks
