#!/usr/bin/env python3
"""Public Dev Evaluator for ChipPack-Bench (process-isolated, Python 3.12 virtual clock)."""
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

import chip_core as cc  # noqa: E402

BUDGET_LIMIT = 180
BUDGET_FILE = Path.cwd() / "eval_budget.jsonl"


def used_budget(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    tot = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tot += int(json.loads(line).get("n_instances", 0))
    return tot


def main() -> int:
    ap = argparse.ArgumentParser(description="ChipPack-Bench Public Dev Evaluator")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="6 scenarios x 1 seed = 6 instances")
    mode.add_argument("--full", action="store_true", help="6 scenarios x 3 seeds = 18 instances")
    ap.add_argument("--tag", default="eval", help="Label logged to eval_budget.jsonl")
    ap.add_argument("--placer", type=Path, default=ROOT / "placer.py")
    ap.add_argument("--strict-py312", action="store_true", help="Fail unless running Python 3.12")
    ap.add_argument("--no-budget-log", action="store_true", help="Do not enforce/write budget log")
    args = ap.parse_args()

    n_seeds = 1 if args.quick else 3
    n_inst = len(cc.DEV_SCENARIOS) * n_seeds
    log_path = Path.cwd() / "eval_budget.jsonl"
    already = used_budget(log_path)
    if not args.no_budget_log and already + n_inst > BUDGET_LIMIT:
        raise SystemExit(f"BUDGET EXCEEDED: {already} + {n_inst} > {BUDGET_LIMIT}")

    p_path = args.placer.resolve()
    p_sha = hashlib.sha256(p_path.read_bytes()).hexdigest()[:16]

    rows = []
    with cc.IsolatedPlacerRunner(p_path, strict_py312=args.strict_py312) as runner:
        for sc_i, sp in enumerate(cc.DEV_SCENARIOS):
            for s in range(n_seeds):
                do_mem = (s == 0 and sc_i == len(cc.DEV_SCENARIOS) - 1)
                rows.append(cc.evaluate_case(runner, sp, seed=s, measure_mem=do_mem))

    summ = cc.summarize_results(rows)
    if not args.no_budget_log:
        entry = {
            "ts": round(time.time(), 2),
            "tag": args.tag,
            "placer_sha": p_sha,
            "n_instances": n_inst,
            "seeds": n_seeds,
            **summ,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    print(
        f"[ChipPack Dev | tag={args.tag} | sha={p_sha}] "
        f"Mean={summ['mean_score']:.2f} (Unclip={summ['unclipped_mean']:.2f}) "
        f"Worst={summ['worst_scenario_mean']:.2f} ({summ['worst_scenario']}) "
        f"VirtMax={summ['max_elapsed_s']:.3f}s RealCpuMax={summ['max_real_cpu_s']:.3f}s "
        f"MemMax={summ['max_mem_kib']:.1f}KiB Viol={summ['violations']}"
    )
    by_sc: dict[str, list[dict]] = {}
    for r in rows:
        by_sc.setdefault(r["scenario"], []).append(r)
    for sc_name, rlist in by_sc.items():
        m = sum(r["score"] for r in rlist) / len(rlist)
        u = sum(r["unclipped_score"] for r in rlist) / len(rlist)
        tmax = max(r["elapsed_s"] for r in rlist)
        v = sum(1 for r in rlist if not r["valid"])
        print(f"  {sc_name:24s} mean={m:6.2f} unclip={u:6.2f} maxVirtT={tmax:5.3f}s viol={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
