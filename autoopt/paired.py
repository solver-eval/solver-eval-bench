"""paired.py - paired statistical comparison of two AutoOpt solvers on identical (terrain, seed) pairs.

Usage:
  python paired.py --new optimizer.py --ref champion.py --seeds 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bench_core as bc  # noqa: E402

SEED_BASE = 1000


def sha_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _load_cache(cache_path: Path) -> dict:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def measure(
    path: Path,
    seeds: Sequence[int],
    terrains: Sequence[bc.TerrainSpec] = bc.DEV_TERRAINS,
    cache_path: Path | None = None,
) -> dict[tuple[str, int], dict]:
    """Return {(terrain_name, seed): row} for one optimizer file, cached by content SHA."""
    cpath = cache_path or (path.resolve().parent / ".paired_cache.json")
    cache = _load_cache(cpath)
    key = sha_of(path)
    mine = cache.setdefault(key, {})
    todo = [(sp, s) for sp in terrains for s in seeds if f"{sp.name}|{s}" not in mine]
    if todo:
        with bc.IsolatedOptimizerRunner(path) as runner:
            for sp, s in todo:
                r = bc.evaluate_instance(runner, sp, s)
                mine[f"{sp.name}|{s}"] = {
                    "score": r["score"],
                    "raw": r["raw_score"],
                    "ratio": r["compute_ratio"],
                    "ok": bool(r["valid"] and r["compute_ok"]),
                }
        cache = _load_cache(cpath)
        cache.setdefault(key, {}).update(mine)
        cpath.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return {(sp.name, s): mine[f"{sp.name}|{s}"] for sp in terrains for s in seeds}


def compare(
    new: Path,
    ref: Path,
    seeds: Sequence[int],
    terrains: Sequence[bc.TerrainSpec] = bc.DEV_TERRAINS,
    cache_path: Path | None = None,
) -> dict:
    """Compute paired score delta, SE, t-statistic, W/L, and per-terrain breakdown."""
    a = measure(new, seeds, terrains=terrains, cache_path=cache_path)
    b = measure(ref, seeds, terrains=terrains, cache_path=cache_path)
    keys = list(a)
    diffs = [a[k]["score"] - b[k]["score"] for k in keys]
    n = len(diffs)
    mean = sum(diffs) / max(1, n)
    sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / max(1, n - 1))
    se = sd / math.sqrt(max(1, n))
    by_terrain: dict[str, list[float]] = {}
    for (tname, _), d in zip(keys, diffs):
        by_terrain.setdefault(tname, []).append(d)
    return {
        "n": n,
        "mean_new": sum(a[k]["score"] for k in keys) / max(1, n),
        "mean_ref": sum(b[k]["score"] for k in keys) / max(1, n),
        "diff": mean,
        "se": se,
        "t": (mean / se) if se > 0 else 0.0,
        "wins": sum(1 for x in diffs if x > 1e-9),
        "losses": sum(1 for x in diffs if x < -1e-9),
        "by_terrain": {k: sum(v) / len(v) for k, v in by_terrain.items()},
        "viol_new": sum(1 for k in keys if not a[k]["ok"]),
        "max_ratio_new": max((a[k]["ratio"] for k in keys), default=0.0),
        "viol_ref": sum(1 for k in keys if not b[k]["ok"]),
    }


def show(res: dict, new: Path, ref: Path) -> None:
    print(f"{new.name} ({sha_of(new)[:8]}) vs {ref.name} ({sha_of(ref)[:8]}) on {res['n']} paired instances")
    print(f"  mean score: new {res['mean_new']:.2f}  ref {res['mean_ref']:.2f}")
    print(f"  difference: {res['diff']:+.2f}  (SE {res['se']:.2f}, t = {res['t']:+.2f})  wins {res['wins']} / losses {res['losses']}")
    print("  by terrain: " + "  ".join(f"{k} {v:+.1f}" for k, v in res["by_terrain"].items()))
    print(f"  new: violations {res['viol_new']}, worst compute ratio {res['max_ratio_new']:.2f}x (limit {bc.MAX_COMPUTE_RATIO:.1f}x)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Paired comparison of two AutoOpt solvers")
    ap.add_argument("--new", type=Path, default=ROOT / "optimizer.py")
    ap.add_argument("--ref", type=Path, default=ROOT / "champion.py")
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()
    res = compare(args.new.resolve(), args.ref.resolve(), list(range(SEED_BASE, SEED_BASE + args.seeds)))
    show(res, args.new, args.ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
