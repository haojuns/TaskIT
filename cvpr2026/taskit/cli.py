"""Command line interface for TaskIT planning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import load_importances, load_memory_profile, write_json
from .scheduler import schedule_modules


def _parse_ranks(text: str) -> tuple[int, ...]:
    ranks = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    if not ranks:
        raise argparse.ArgumentTypeError("rank list cannot be empty")
    return ranks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan sparse LoRA insertion with TaskIT.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="run the DP module insertion scheduler")
    plan.add_argument("--profile", required=True, help="memory profile JSON")
    plan.add_argument("--importance", required=True, help="location importance JSON")
    plan.add_argument("--budget-mb", required=True, type=float, help="memory budget in MiB")
    plan.add_argument("--bins", type=int, default=500, help="number of memory bins")
    plan.add_argument("--ranks", type=_parse_ranks, default=(1, 2, 4, 8, 16, 32, 64))
    plan.add_argument("--output", help="optional JSON output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        predictor = load_memory_profile(args.profile)
        importances = load_importances(args.importance)
        result = schedule_modules(
            importances,
            predictor,
            budget_bytes=int(args.budget_mb * 1024**2),
            ranks=args.ranks,
            bins=args.bins,
        )
        payload = {
            "score": result.score,
            "budget_mb": result.budget_mb,
            "estimated_mb": result.estimated_mb,
            "selected": [
                {
                    "location": item.location,
                    "rank": item.rank,
                    "importance": item.importance,
                    "incremental_mb": item.incremental_bytes / 1024**2,
                }
                for item in result.items
            ],
            "strategy": result.strategy,
        }
        if args.output:
            write_json(Path(args.output), payload)
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
