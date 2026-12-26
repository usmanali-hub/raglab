"""CLI: python -m raglab [--json] [--top-k N] [--mode MODE]"""

from __future__ import annotations

import argparse
import json
import sys

from .corpus import MODES
from .harness import evaluate_mode, format_table, results_to_dict, run_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="raglab",
        description="Measure a baseline RAG pipeline vs one targeted fix "
                    "per failure mode.",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="run a single failure mode")
    args = parser.parse_args(argv)
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    results = (
        [evaluate_mode(args.mode, top_k=args.top_k)]
        if args.mode else run_all(top_k=args.top_k)
    )
    if args.json:
        print(json.dumps(results_to_dict(results), indent=2))
    else:
        print(format_table(results, top_k=args.top_k))
        for result in results:
            failures = [c.case_id for c in result.fix_cases if not c.correct]
            if failures:
                print(f"\n{result.mode}: fix still fails {failures}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
