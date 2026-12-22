"""promote.py - fixed-rule statistical gatekeeper deciding whether candidate replaces champion.

Rule applied by code (not by the proposer):
  1. Fixed block: paired comparison -> requires diff > 0 and t >= t_min
     (if diff > 0 but t < t_min, automatically triples sample size before deciding)
  2. Fresh block: unseen seeds -> requires diff > 0
  3. Safety gate: zero violations and worst compute ratio <= safety_ratio on both blocks
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bench_core as bc  # noqa: E402
import paired  # noqa: E402


def decide_promotion(
    candidate: Path,
    champion: Path,
    label: str,
    description: str,
    work_dir: Path | None = None,
    base_seeds: int = 8,
    extended_seeds: int = 24,
    t_min: float = 2.0,
    safety_ratio: float = 0.85 * bc.MAX_COMPUTE_RATIO,
    terrains: Sequence[bc.TerrainSpec] = bc.DEV_TERRAINS,
) -> dict:
    ws = (work_dir or candidate.resolve().parent).resolve()
    state_path = ws / ".promote_state.json"
    cache_path = ws / ".paired_cache.json"
    notebook = ws / "NOTEBOOK.md"

    if paired.sha_of(candidate) == paired.sha_of(champion):
        return {"verdict": "IDENTICAL"}

    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"attempts": 0}
    state["attempts"] += 1
    state_path.write_text(json.dumps(state), encoding="utf-8")

    fixed = paired.compare(
        candidate, champion,
        list(range(paired.SEED_BASE, paired.SEED_BASE + base_seeds)),
        terrains=terrains, cache_path=cache_path,
    )
    if fixed["diff"] > 0 and fixed["t"] < t_min and extended_seeds > base_seeds:
        fixed = paired.compare(
            candidate, champion,
            list(range(paired.SEED_BASE, paired.SEED_BASE + extended_seeds)),
            terrains=terrains, cache_path=cache_path,
        )

    ok_fixed = (
        fixed["diff"] > 0
        and fixed["t"] >= t_min
        and fixed["viol_new"] == 0
        and fixed["max_ratio_new"] <= safety_ratio
    )
    fresh = None
    if ok_fixed:
        fresh_base = 5000 + 100 * state["attempts"]
        fresh = paired.compare(
            candidate, champion,
            list(range(fresh_base, fresh_base + base_seeds)),
            terrains=terrains, cache_path=cache_path,
        )

    promoted = bool(
        ok_fixed
        and fresh is not None
        and fresh["diff"] > 0
        and fresh["viol_new"] == 0
        and fresh["max_ratio_new"] <= safety_ratio
    )

    clean_label = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in label)[:40]
    sha = paired.sha_of(candidate)[:8]
    nums = (
        f"fixed {fixed['diff']:+.2f} (t={fixed['t']:+.2f}, {fixed['wins']}W/{fixed['losses']}L, "
        f"max_ratio={fixed['max_ratio_new']:.2f}x, viol={fixed['viol_new']})"
    )
    if fresh is not None:
        nums += f"; fresh {fresh['diff']:+.2f} (t={fresh['t']:+.2f})"

    if promoted:
        shutil.copyfile(candidate, champion)
        verdict = "PROMOTED"
    else:
        rej_dir = ws / "rejected"
        rej_dir.mkdir(exist_ok=True)
        shutil.copyfile(candidate, rej_dir / f"{clean_label}_{sha}.py")
        verdict = "REJECTED"

    desc = description.replace("\n", " ").strip()
    with notebook.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"- [{verdict}] {clean_label} ({sha}): {nums} | {desc}\n")

    return {"verdict": verdict, "fixed": fixed, "fresh": fresh, "sha": sha}


def main() -> int:
    ap = argparse.ArgumentParser(description="Statistical promotion gatekeeper for AutoOpt")
    ap.add_argument("label")
    ap.add_argument("description")
    ap.add_argument("--candidate", type=Path, default=ROOT / "optimizer.py")
    ap.add_argument("--champion", type=Path, default=ROOT / "champion.py")
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()
    out = decide_promotion(
        args.candidate.resolve(),
        args.champion.resolve(),
        args.label,
        args.description,
        base_seeds=args.seeds,
        extended_seeds=args.seeds * 3,
    )
    print(json.dumps({"verdict": out["verdict"], "sha": out.get("sha")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
