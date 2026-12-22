#!/usr/bin/env python3
"""Public Dev Evaluator for AutoOpt-Bench (process-isolated, cross-platform)."""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench_core import (  # noqa: E402
    DEV_TERRAINS,
    HARD_QUERY_BUDGET,
    MAX_COMPUTE_RATIO,
    ComplianceError,
    IsolatedOptimizerRunner,
    evaluate_instance,
    summarize_results,
)

MAX_DEV_INSTANCE_BUDGET = 800
BUDGET_LOG_NAME = "eval_budget.jsonl"


def read_budget_used(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    total = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            total += int(json.loads(line).get("n_instances", 0))
        except json.JSONDecodeError:
            continue
    return total


def append_budget_log(log_path: Path, record: dict) -> None:
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="AutoOpt-Bench Public Dev Evaluator")
    parser.add_argument("--optimizer", type=Path, default=ROOT / "optimizer.py")
    parser.add_argument("--quick", action="store_true", help="2 seeds per terrain (16 runs)")
    parser.add_argument("--full", action="store_true", help="5 seeds per terrain (40 runs)")
    parser.add_argument("--seeds", type=int, default=None, help="Seeds per terrain")
    parser.add_argument("--seed-offset", type=int, default=0, help="Starting seed index")
    parser.add_argument("--terrains", type=str, default="", help="Comma-separated subset")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--tag", type=str, default="", help="Label logged in eval_budget.jsonl")
    parser.add_argument("--no-budget-log", action="store_true", help="Do not enforce/write budget log")
    parser.add_argument("--budget-status", action="store_true", help="Print budget status and exit")
    args = parser.parse_args()

    log_path = Path.cwd() / BUDGET_LOG_NAME
    used = read_budget_used(log_path)

    if args.budget_status:
        print(json.dumps({
            "budget_used": used,
            "budget_limit": MAX_DEV_INSTANCE_BUDGET,
            "budget_remaining": max(0, MAX_DEV_INSTANCE_BUDGET - used),
        }, indent=2))
        return 0

    n_seeds = args.seeds if args.seeds is not None else (5 if args.full else 2)
    if n_seeds <= 0:
        print("Error: --seeds must be >= 1", file=sys.stderr)
        return 2

    if args.terrains:
        wanted = {t.strip() for t in args.terrains.split(",") if t.strip()}
        specs = [s for s in DEV_TERRAINS if s.name in wanted]
        unknown = wanted - {s.name for s in specs}
        if unknown:
            print(f"Unknown terrain(s): {sorted(unknown)}", file=sys.stderr)
            return 2
    else:
        specs = list(DEV_TERRAINS)

    requested = len(specs) * n_seeds
    if not args.no_budget_log and used + requested > MAX_DEV_INSTANCE_BUDGET:
        print(
            f"BUDGET EXCEEDED: requested {requested}, remaining {max(0, MAX_DEV_INSTANCE_BUDGET - used)}",
            file=sys.stderr,
        )
        return 3

    opt_path = args.optimizer.resolve()
    if not opt_path.exists():
        print(f"Error: optimizer not found: {opt_path}", file=sys.stderr)
        return 2

    opt_sha = hashlib.sha256(opt_path.read_bytes()).hexdigest()[:16]

    try:
        with IsolatedOptimizerRunner(opt_path) as runner:
            # Tiny untimed warmup so NumPy codepaths are hot before run #0
            _ = evaluate_instance(runner, specs[0], seed=999999, budget=64)
            rows = []
            for spec in specs:
                for s_idx in range(args.seed_offset, args.seed_offset + n_seeds):
                    rows.append(
                        evaluate_instance(
                            runner,
                            spec,
                            seed=s_idx,
                            budget=HARD_QUERY_BUDGET,
                            max_compute_ratio=MAX_COMPUTE_RATIO,
                        )
                    )
    except ComplianceError as exc:
        print(f"COMPLIANCE ERROR: {exc}", file=sys.stderr)
        return 4

    summary = summarize_results(rows)
    new_used = used + requested
    if not args.no_budget_log:
        append_budget_log(
            log_path,
            {
                "ts": round(time.time(), 2),
                "tag": args.tag or opt_path.name,
                "optimizer_sha": opt_sha,
                "n_instances": requested,
                "seeds": n_seeds,
                "seed_offset": args.seed_offset,
                "mean_score": summary["mean_score"],
                "raw_mean_score": summary["raw_mean_score"],
                "worst_terrain": summary["worst_terrain"],
                "worst_terrain_mean": summary["worst_terrain_mean"],
                "p95_compute_ratio": summary["p95_compute_ratio"],
                "max_compute_ratio": summary["max_compute_ratio"],
                "compute_violations": summary["compute_violations"],
                "invalid_runs": summary["invalid_runs"],
            },
        )

    print(f"=== AutoOpt-Bench Dev Evaluation ({opt_path.name} sha={opt_sha}) ===")
    print(
        f"Mean: {summary['mean_score']:6.2f} (raw {summary['raw_mean_score']:6.2f}) | "
        f"Worst: {summary['worst_terrain_mean']:6.2f} ({summary['worst_terrain']}) | "
        f"ComputeRatio p50/p95/max: {summary['p50_compute_ratio']:.2f}x/"
        f"{summary['p95_compute_ratio']:.2f}x/{summary['max_compute_ratio']:.2f}x (limit {MAX_COMPUTE_RATIO:.1f}x) | "
        f"Violations: compute={summary['compute_violations']} inv={summary['invalid_runs']}"
    )
    print("-" * 92)
    print(f"{'Terrain':<28} {'Dim':>3} {'Mean':>7} {'Std':>6} {'Min':>7} {'p95x':>7} {'MaxX':>7} {'Viol':>4}")
    for name, st in summary["terrains"].items():
        print(
            f"{name:<28} {st['dim']:>3} {st['mean_score']:>7.2f} {st['std_score']:>6.2f} "
            f"{st['min_score']:>7.2f} {st['p95_compute_ratio']:>7.2f} {st['max_compute_ratio']:>7.2f} {st['violations']:>4}"
        )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"optimizer_sha": opt_sha, "tag": args.tag, "summary": summary, "instances": rows}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
