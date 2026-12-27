"""Command-line interface for grpo-reward-audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .audit import (
    audit_overlap,
    audit_rollouts,
    format_overlap_table,
    format_rollout_table,
    load_prompts,
    load_rollouts,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grpo-reward-audit",
        description="Audit GRPO rollout groups, or check train/eval prompt overlap with --train and --eval.",
    )
    parser.add_argument("path", nargs="?", type=Path, help="Rollout JSONL file.")
    parser.add_argument("--k", type=int, default=4, help="k for pass@k. Default 4.")
    parser.add_argument("--success-threshold", type=float, default=1.0)
    parser.add_argument("--train", type=Path, help="Training prompt file for overlap audit.")
    parser.add_argument("--eval", type=Path, help="Evaluation prompt file for overlap audit.")
    parser.add_argument("--n", type=int, default=5, help="Word n-gram size for overlap. Default 5.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.train or args.eval:
            if not args.train or not args.eval:
                raise ValueError("overlap audit requires both --train and --eval")
            if args.path is not None:
                raise ValueError("do not pass a rollout file together with --train/--eval")
            result = audit_overlap(load_prompts(args.train), load_prompts(args.eval), n=args.n)
            if args.json:
                json.dump(result, sys.stdout, indent=2)
                sys.stdout.write("\n")
            else:
                print(format_overlap_table(result))
            return 0

        if args.path is None:
            parser.print_help()
            return 2
        result = audit_rollouts(
            load_rollouts(args.path),
            k=args.k,
            success_threshold=args.success_threshold,
        )
        if args.json:
            json.dump(result, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            print(format_rollout_table(result))
        return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
