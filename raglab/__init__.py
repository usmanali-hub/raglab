"""raglab: RAG failure cases and targeted fixes, measured per failure mode."""

from .bm25 import BM25Index, ScoredChunk
from .chunking import Chunk, chunk_text
from .corpus import MODES, Case, cases_for_mode, generate_cases
from .harness import FIXES, ModeResult, evaluate_mode, format_table, run_all
from .pipeline import BASELINE, Answer, Document, PipelineConfig, RAGPipeline
from .tokenize import expand_synonyms, tokenize

__all__ = [
    "BASELINE",
    "FIXES",
    "MODES",
    "Answer",
    "BM25Index",
    "Case",
    "Chunk",
    "Document",
    "ModeResult",
    "PipelineConfig",
    "RAGPipeline",
    "ScoredChunk",
    "cases_for_mode",
    "chunk_text",
    "evaluate_mode",
    "expand_synonyms",
    "format_table",
    "generate_cases",
    "run_all",
    "tokenize",
]

__version__ = "0.1.0"
