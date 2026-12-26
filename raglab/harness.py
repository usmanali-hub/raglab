"""Failure-taxonomy harness: baseline vs one targeted fix per mode.

Metrics, per mode, over that mode's labelled cases:

- ``recall@k``: mean fraction of gold documents present in the top-k
  retrieved chunks.  For single-gold cases a gold document only counts
  when a retrieved chunk from it contains the case's evidence phrase, so
  a chunk-boundary split that separates the evidence scores as a miss.
  Unanswerable cases have no gold document and are excluded (``n/a``).
- ``answer accuracy``: fraction of cases whose extracted answer contains
  the expected substring; for unanswerable cases, fraction that abstain.

Each fix changes exactly one pipeline flag relative to the baseline, so
the delta is attributable to that fix on these cases.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import MODES, Case, cases_for_mode
from .pipeline import BASELINE, PipelineConfig, RAGPipeline

FIXES: dict[str, tuple[str, dict[str, object]]] = {
    "chunk_boundary": ("overlap chunking (overlap=8)", {"overlap": 8}),
    "synonym_paraphrase": ("synonym expansion", {"synonym_expansion": True}),
    "stale_duplicate": ("recency dedup", {"recency_dedup": True}),
    "distractor_similar": ("phrase/coverage/title rerank", {"rerank": True}),
    "negation": ("negation-aware scoring", {"negation_aware": True}),
    "multi_hop": ("two-hop entity expansion", {"multi_hop": True}),
    "unanswerable": ("abstention threshold (coverage>=0.70)",
                     {"abstain_threshold": 0.70}),
    "numeric": ("numeric normalisation", {"numeric_normalization": True}),
}


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    variant: str
    recall: float | None
    correct: bool
    answer: str
    retrieved_doc_ids: tuple[str, ...]


@dataclass(frozen=True)
class ModeResult:
    mode: str
    fix_name: str
    n_cases: int
    baseline_recall: float | None
    fix_recall: float | None
    baseline_accuracy: float
    fix_accuracy: float
    baseline_cases: tuple[CaseResult, ...]
    fix_cases: tuple[CaseResult, ...]


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def evaluate_case(case: Case, config: PipelineConfig) -> CaseResult:
    pipeline = RAGPipeline(list(case.documents), config)
    answer = pipeline.answer(case.query)
    if case.expected is None:
        correct = answer.abstained
        recall = None
    else:
        correct = (not answer.abstained) and (
            _normalise(case.expected) in _normalise(answer.text)
        )
        retrieved_ids = answer.retrieved_doc_ids
        if len(case.gold_doc_ids) == 1 and case.evidence:
            evidence = _normalise(case.evidence)
            hit = any(
                scored.chunk.doc_id == case.gold_doc_ids[0]
                and evidence in _normalise(scored.chunk.text)
                for scored in answer.retrieved
            )
            recall = 1.0 if hit else 0.0
        else:
            found = sum(1 for g in case.gold_doc_ids if g in retrieved_ids)
            recall = found / len(case.gold_doc_ids) if case.gold_doc_ids else None
    return CaseResult(
        case_id=case.case_id,
        variant=case.variant,
        recall=recall,
        correct=correct,
        answer=answer.text,
        retrieved_doc_ids=tuple(answer.retrieved_doc_ids),
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_mode(mode: str, top_k: int = 3) -> ModeResult:
    if mode not in FIXES:
        raise ValueError(f"unknown failure mode: {mode}")
    fix_name, changes = FIXES[mode]
    baseline_config = BASELINE.with_fix(top_k=top_k)
    fix_config = BASELINE.with_fix(top_k=top_k, **changes)
    cases = cases_for_mode(mode)
    baseline = tuple(evaluate_case(c, baseline_config) for c in cases)
    fixed = tuple(evaluate_case(c, fix_config) for c in cases)
    return ModeResult(
        mode=mode,
        fix_name=fix_name,
        n_cases=len(cases),
        baseline_recall=_mean([r.recall for r in baseline if r.recall is not None]),
        fix_recall=_mean([r.recall for r in fixed if r.recall is not None]),
        baseline_accuracy=sum(r.correct for r in baseline) / len(baseline),
        fix_accuracy=sum(r.correct for r in fixed) / len(fixed),
        baseline_cases=baseline,
        fix_cases=fixed,
    )


def run_all(top_k: int = 3) -> list[ModeResult]:
    return [evaluate_mode(mode, top_k=top_k) for mode in MODES]


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_table(results: list[ModeResult], top_k: int = 3) -> str:
    lines = [
        f"| Failure mode | Cases | Targeted fix | recall@{top_k} baseline "
        f"| recall@{top_k} fix | Answer acc. baseline | Answer acc. fix |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.mode} | {r.n_cases} | {r.fix_name} "
            f"| {_fmt(r.baseline_recall)} | {_fmt(r.fix_recall)} "
            f"| {r.baseline_accuracy:.3f} | {r.fix_accuracy:.3f} |"
        )
    return "\n".join(lines)


def results_to_dict(results: list[ModeResult]) -> dict[str, object]:
    return {
        "modes": [
            {
                "mode": r.mode,
                "fix": r.fix_name,
                "n_cases": r.n_cases,
                "baseline_recall": r.baseline_recall,
                "fix_recall": r.fix_recall,
                "baseline_accuracy": r.baseline_accuracy,
                "fix_accuracy": r.fix_accuracy,
                "fix_failures": [
                    c.case_id for c in r.fix_cases if not c.correct
                ],
            }
            for r in results
        ]
    }
