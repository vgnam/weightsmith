"""PhysCaP-guided weight-space programming for force-aware policies."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="weightsmith physvla", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="collect guidance and select a portable weight edit on validation seeds")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, required=True, help="new directory for the audit log and frozen edit")
    evaluate = sub.add_parser("evaluate", help="run the frozen policy on independently supplied held-out seeds")
    evaluate.add_argument("config", type=Path)
    evaluate.add_argument("run", type=Path)
    evaluate.add_argument("--seeds", required=True, type=Path, help="JSON with test and retention seed lists")
    evaluate.add_argument("--out", required=True, type=Path, help="new results JSON file")
    evaluate.add_argument("--candidate-only", action="store_true", help="evaluate only the frozen candidate")
    args = parser.parse_args(argv)

    from weightsmith.physvla.experiment import adapt, evaluate_frozen, load_config, read_json

    try:
        config = load_config(args.config)
        if args.command == "run":
            result = adapt(config, args.out)
            print(f"Frozen edit: {args.out / 'final.safetensors'} ({result['accepted']} accepted patches)")
        else:
            evaluate_frozen(config, args.run, read_json(args.seeds), args.out, candidate_only=args.candidate_only)
            print(f"Held-out results: {args.out}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"weightsmith physvla: {exc}", file=sys.stderr)
        return 1
    return 0
