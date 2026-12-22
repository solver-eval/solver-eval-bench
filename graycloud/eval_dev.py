#!/usr/bin/env python3
"""Public Dev Evaluator for GrayCloudSched-Bench (process-isolated)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sched_core as sc  # noqa: E402

BUDGET_LIMIT = 240


def load_used_budget(budget_file: Path) -> int:
    if not budget_file.exists():
        return 0
    total = 0
    for ln in budget_file.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            total += int(json.loads(ln).get("n_instances", 0))
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="GrayCloudSched-Bench Dev Evaluator")
    ap.add_argument("--scheduler", type=Path, default=ROOT / "scheduler.py")
    ap.add_argument("--quick", action="store_true", help="1 seed x 8 scenarios = 8 instances")
    ap.add_argument("--full", action="store_true", help="3 seeds x 8 scenarios = 24 instances")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--tag", type=str, default="dev_run")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--no-budget-log", action="store_true")
    ap.add_argument("--budget-status", action="store_true")
    args = ap.parse_args()

    budget_file = Path.cwd() / "eval_budget.jsonl"
    used = load_used_budget(budget_file)
    if args.budget_status:
        print(json.dumps({"budget_used": used, "budget_limit": BUDGET_LIMIT, "budget_remaining": BUDGET_LIMIT - used}, indent=2))
        return 0

    n_seeds = args.seeds if args.seeds is not None else (1 if args.quick else 3)
    n_req = n_seeds * len(sc.DEV_SCENARIOS)
    if not args.no_budget_log and used + n_req > BUDGET_LIMIT:
        print(f"BUDGET EXCEEDED: requested {n_req}, remaining {BUDGET_LIMIT - used}/{BUDGET_LIMIT}", file=sys.stderr)
        return 2

    sched_path = args.scheduler.resolve()
    sha = hashlib.sha256(sched_path.read_bytes()).hexdigest()[:16]

    rows = []
    with (
        sc.IsolatedSchedulerRunner(sched_path) as runner,
        sc.IsolatedSchedulerRunner("--builtin-baseline") as ref_runner,
        sc.IsolatedSchedulerRunner("--builtin-fifo") as fifo_runner,
    ):
        for i, sp in enumerate(sc.DEV_SCENARIOS):
            for s in range(args.seed_offset, args.seed_offset + n_seeds):
                do_mem = (s == args.seed_offset and i in (0, 7))
                do_caus = (s == args.seed_offset and i == 7)
                rows.append(
                    sc.evaluate_instance(
                        runner,
                        sp,
                        seed=s,
                        measure_mem=do_mem,
                        check_causal=do_caus,
                        ref_runner=ref_runner,
                        fifo_runner=fifo_runner,
                    )
                )

    summary = sc.summarize_results(rows)
    if not args.no_budget_log:
        entry = {
            "ts": round(time.time(), 2),
            "tag": args.tag,
            "scheduler_sha": sha,
            "n_instances": len(rows),
            "seeds": n_seeds,
            "seed_offset": args.seed_offset,
            "mean_score": summary["mean_score"],
            "worst_scenario": summary["worst_scenario"],
            "worst_scenario_mean": summary["worst_scenario_mean"],
            "p95_speed_ratio": summary["p95_speed_ratio"],
            "max_mem_kib": summary["max_mem_kib"],
            "violations": summary["violations"],
        }
        with budget_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    print(f"=== GrayCloudSched-Bench Dev ({args.tag}, sha={sha}, n={len(rows)}) ===")
    print(
        f"Mean: {summary['mean_score']:6.2f} (raw {summary['raw_mean_score']:6.2f}) | "
        f"Worst: {summary['worst_scenario_mean']:6.2f} ({summary['worst_scenario']}) | "
        f"SpeedRatio p50/p95/max: {summary['p50_speed_ratio']:.2f}x/{summary['p95_speed_ratio']:.2f}x/{summary['max_speed_ratio']:.2f}x "
        f"(limit {sc.MAX_SPEED_RATIO:.1f}x) | MemMax: {summary['max_mem_kib']:.1f} KiB | Viol: {summary['violations']}"
    )
    for name, st in summary["scenarios"].items():
        print(f"  {name:<26} mean={st['mean_score']:6.2f} min={st['min_score']:6.2f} p95x={st['p95_speed_ratio']:5.2f}x viol={st['violations']}")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"summary": summary, "instances": rows}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
