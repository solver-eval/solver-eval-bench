"""ChipPack-Bench Core Generator, Exact Geometric Verifier & Process-Isolated Evaluator.

Synthetic 2D fixed-outline macro floorplanning benchmark with rotatable macros,
weighted hypergraph HPWL wirelength, fixed boundary I/O pins, 8x8 routing congestion
proxy, and hard thermal hotspot minimum-spacing constraints.

Hardened evaluation model:
  - Runs untrusted placer.py in an isolated OS subprocess (_worker.py) without chip_core.
  - Enforces a strict import allowlist (pure Python stdlib math/containers only).
  - Measures virtual time with a split tamper-resistant sys.monitoring counter that is
    unreachable from solver code.
  - Enforces a dual compute gate (virtual tick limit + calibrated real-CPU ceiling +
    parent wall-clock watchdog) to block uncounted C-layer compute hiding.
  - Requires Python 3.12 for bit-exact virtual tick counts across runs.
"""
from __future__ import annotations

import ast
import json
import math
import random
import subprocess
import sys
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_MEM_KIB = 4096.0
DEFAULT_TIME_BUDGET_S = 0.30
HARD_TIME_LIMIT_S = 0.55
WALL_WATCHDOG_S = 15.0
TOL = 1e-6
TICKS_PER_S = 38_000_000
SCORE_CLIP_HI = 1000.0

ALLOWED_IMPORTS = frozenset({
    "__future__",
    "abc",
    "array",
    "bisect",
    "cmath",
    "collections",
    "copy",
    "dataclasses",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "numbers",
    "operator",
    "random",
    "statistics",
    "time",
    "typing",
    "warnings",
})

BANNED_CALL_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
})

BANNED_ATTR_NAMES = frozenset({
    "__closure__",
    "__globals__",
    "__code__",
    "__dict__",
    "__subclasses__",
    "__builtins__",
    "__self__",
    "_true_ticks",
    "_mirror",
})


class ComplianceError(RuntimeError):
    """Raised when placer.py violates sandbox or import rules."""


@dataclass(frozen=True)
class ChipSpec:
    name: str
    n_blocks: int
    n_nets: int
    n_pins: int
    aspect_ratio: float = 1.0
    whitespace_ratio: float = 0.45
    size_skew: float = 0.65
    macro_frac: float = 0.15
    rotatable_frac: float = 0.85
    hot_frac: float = 0.18
    thermal_gap_mult: float = 0.35
    cluster_strength: float = 0.72
    max_net_deg: int = 5
    w_hpwl: float = 1.0
    w_area: float = 0.18
    w_cong: float = 0.25
    coord_scale: float = 1.0


DEV_SCENARIOS: tuple[ChipSpec, ...] = (
    ChipSpec("dev_balanced_n32", n_blocks=32, n_nets=65, n_pins=12, whitespace_ratio=0.45),
    ChipSpec("dev_dense_nets_n36", n_blocks=36, n_nets=110, n_pins=16, whitespace_ratio=0.48, cluster_strength=0.60),
    ChipSpec("dev_tight_outline_n34", n_blocks=34, n_nets=75, n_pins=12, whitespace_ratio=0.30, thermal_gap_mult=0.30),
    ChipSpec("dev_hot_thermal_n36", n_blocks=36, n_nets=80, n_pins=14, whitespace_ratio=0.52, hot_frac=0.30, thermal_gap_mult=0.50),
    ChipSpec("dev_wide_aspect_n40", n_blocks=40, n_nets=95, n_pins=16, aspect_ratio=2.2, whitespace_ratio=0.46),
    ChipSpec("dev_macro_mix_n48", n_blocks=48, n_nets=125, n_pins=20, macro_frac=0.22, size_skew=0.95, whitespace_ratio=0.48),
)


def generate_instance(spec: ChipSpec, seed: int) -> dict[str, Any]:
    rng = random.Random(seed * 2654435761 + sum(ord(c) * (i + 7) for i, c in enumerate(spec.name)))
    n = spec.n_blocks
    n_macros = max(1, int(round(n * spec.macro_frac)))
    n_hot = max(2, int(round(n * spec.hot_frac)))
    sc = spec.coord_scale

    blocks = []
    sides = []
    tot_area = 0.0
    for i in range(n):
        if i < n_macros:
            base = rng.uniform(16.0, 26.0)
            ar = math.exp(rng.uniform(-0.45, 0.45))
        else:
            base = 6.0 * math.exp(rng.gauss(0.0, spec.size_skew * 0.45))
            base = max(3.0, min(18.0, base))
            ar = math.exp(rng.uniform(-0.55, 0.55))
        w = round(max(2.5, base * math.sqrt(ar)) * sc, 4)
        h = round(max(2.5, base / math.sqrt(ar)) * sc, 4)
        rot = (rng.random() < spec.rotatable_frac)
        blocks.append({"id": i, "w": w, "h": h, "rotatable": rot, "is_hot": False})
        sides.append(math.sqrt(w * h))
        tot_area += w * h

    hot_ids = rng.sample(range(n), min(n, n_hot))
    for hid in hot_ids:
        blocks[hid]["is_hot"] = True

    sides_sorted = sorted(sides)
    med_side = sides_sorted[len(sides_sorted) // 2]
    thermal_gap = round(spec.thermal_gap_mult * med_side, 4)

    hot_area_overhead = n_hot * (thermal_gap * (med_side + thermal_gap))
    target_area = (tot_area + 1.35 * hot_area_overhead) * (1.0 + spec.whitespace_ratio)
    die_w = round(math.sqrt(target_area * spec.aspect_ratio), 4)
    die_h = round(math.sqrt(target_area / spec.aspect_ratio), 4)
    max_dim = max(max(b["w"], b["h"]) for b in blocks)
    die_w = max(die_w, round(max_dim * 1.35, 4))
    die_h = max(die_h, round(max_dim * 1.35, 4))

    io_pins = []
    for p in range(spec.n_pins):
        side = p % 4
        frac = (p // 4 + 0.5) / max(1, (spec.n_pins + 3) // 4)
        frac = min(0.95, max(0.05, frac + rng.uniform(-0.04, 0.04)))
        if side == 0:
            io_pins.append((round(frac * die_w, 4), 0.0))
        elif side == 1:
            io_pins.append((die_w, round(frac * die_h, 4)))
        elif side == 2:
            io_pins.append((round(frac * die_w, 4), die_h))
        else:
            io_pins.append((0.0, round(frac * die_h, 4)))

    n_comm = max(3, int(round(math.sqrt(n) * 0.85)))
    comm_of = [i % n_comm for i in range(n)]
    rng.shuffle(comm_of)
    comm_members: list[list[int]] = [[] for _ in range(n_comm)]
    for i, c in enumerate(comm_of):
        comm_members[c].append(i)

    nets = []
    deg_w = [45, 28, 16, 11, 7, 5, 3]
    for _ in range(spec.n_nets):
        deg = rng.choices(range(2, spec.max_net_deg + 1), weights=deg_w[: spec.max_net_deg - 1])[0]
        c_home = rng.randrange(n_comm)
        chosen: set[int] = set()
        if comm_members[c_home]:
            chosen.add(rng.choice(comm_members[c_home]))
        while len(chosen) < min(deg, n):
            if rng.random() < spec.cluster_strength and len(comm_members[c_home]) > len(chosen):
                chosen.add(rng.choice(comm_members[c_home]))
            else:
                chosen.add(rng.randrange(n))
        pins = []
        if spec.n_pins > 0 and rng.random() < 0.28:
            pins.append(rng.randrange(spec.n_pins))
        weight = round(rng.choices([1.0, 1.5, 2.5, 4.0], weights=[55, 25, 14, 6])[0], 2)
        nets.append({"weight": weight, "blocks": sorted(chosen), "pins": pins})

    die_perim = die_w + die_h
    die_area = die_w * die_h
    return {
        "name": spec.name,
        "seed": seed,
        "die_w": die_w,
        "die_h": die_h,
        "thermal_gap": thermal_gap,
        "blocks": blocks,
        "io_pins": io_pins,
        "nets": nets,
        "weights": {
            "hpwl": spec.w_hpwl / max(1e-6, die_perim),
            "area": spec.w_area * len(nets) * 0.5 / max(1e-6, die_area),
            "cong": spec.w_cong * len(nets) * 0.08,
        },
        "time_budget_s": DEFAULT_TIME_BUDGET_S,
    }


def verify_and_score_placement(instance: dict[str, Any], placement: Any) -> dict[str, Any]:
    """Exact geometric legality + composite objective evaluator."""
    blocks = instance["blocks"]
    n = len(blocks)
    die_w = instance["die_w"]
    die_h = instance["die_h"]
    tgap = instance["thermal_gap"]
    io_pins = instance["io_pins"]
    nets = instance["nets"]
    w_hpwl = instance["weights"]["hpwl"]
    w_area = instance["weights"]["area"]
    w_cong = instance["weights"]["cong"]

    if not isinstance(placement, (list, tuple)) or len(placement) != n:
        return {"legal": False, "error": f"Placement must be sequence of {n} (x, y, rot) tuples"}

    xs = [0.0] * n
    ys = [0.0] * n
    ws = [0.0] * n
    hs = [0.0] * n
    cx = [0.0] * n
    cy = [0.0] * n
    hots: list[int] = []
    min_x, min_y = 1e30, 1e30
    max_x, max_y = -1e30, -1e30

    for i in range(n):
        item = placement[i]
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            return {"legal": False, "error": f"Block {i} must be (x, y, rot)"}
        x, y, r = float(item[0]), float(item[1]), int(item[2])
        if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
            return {"legal": False, "error": f"NaN/Inf coordinates for block {i}"}
        if r not in (0, 1):
            return {"legal": False, "error": f"Invalid rotation {r} for block {i}"}
        b = blocks[i]
        if r == 1 and not b["rotatable"]:
            return {"legal": False, "error": f"Block {i} is not rotatable"}
        bw, bh = (b["h"], b["w"]) if r == 1 else (b["w"], b["h"])
        if x < -TOL or y < -TOL or x + bw > die_w + TOL or y + bh > die_h + TOL:
            return {"legal": False, "error": f"Block {i} out of die bounds [{die_w}x{die_h}]"}
        xs[i], ys[i], ws[i], hs[i] = x, y, bw, bh
        cx[i], cy[i] = x + 0.5 * bw, y + 0.5 * bh
        if b["is_hot"]:
            hots.append(i)
        min_x = min(min_x, x)
        min_y = min(min_y, y)
        max_x = max(max_x, x + bw)
        max_y = max(max_y, y + bh)

    for i in range(n):
        xi, yi, xi2, yi2 = xs[i], ys[i], xs[i] + ws[i], ys[i] + hs[i]
        for j in range(i + 1, n):
            if xi2 > xs[j] + TOL and xs[j] + ws[j] > xi + TOL and yi2 > ys[j] + TOL and ys[j] + hs[j] > yi + TOL:
                return {"legal": False, "error": f"Overlap between block {i} and block {j}"}

    for a_idx in range(len(hots)):
        i = hots[a_idx]
        xi, yi, xi2, yi2 = xs[i], ys[i], xs[i] + ws[i], ys[i] + hs[i]
        for b_idx in range(a_idx + 1, len(hots)):
            j = hots[b_idx]
            gap = max(xi - (xs[j] + ws[j]), xs[j] - xi2, yi - (ys[j] + hs[j]), ys[j] - yi2)
            if gap < tgap - TOL:
                return {"legal": False, "error": f"Thermal gap violation ({gap:.3f} < {tgap:.3f}) between {i} and {j}"}

    G = 8
    inv_gw = G / max(1e-9, die_w)
    inv_gh = G / max(1e-9, die_h)
    grid = [0.0] * (G * G)
    tot_hpwl = 0.0
    for net in nets:
        w_n = net["weight"]
        nx0, ny0, nx1, ny1 = 1e30, 1e30, -1e30, -1e30
        for bi in net["blocks"]:
            bx, by = cx[bi], cy[bi]
            if bx < nx0: nx0 = bx
            if bx > nx1: nx1 = bx
            if by < ny0: ny0 = by
            if by > ny1: ny1 = by
        for pi in net["pins"]:
            px, py = io_pins[pi]
            if px < nx0: nx0 = px
            if px > nx1: nx1 = px
            if py < ny0: ny0 = py
            if py > ny1: ny1 = py
        tot_hpwl += w_n * ((nx1 - nx0) + (ny1 - ny0))
        gx0 = max(0, min(G - 1, int(nx0 * inv_gw)))
        gx1 = max(0, min(G - 1, int(nx1 * inv_gw)))
        gy0 = max(0, min(G - 1, int(ny0 * inv_gh)))
        gy1 = max(0, min(G - 1, int(ny1 * inv_gh)))
        span = max(1, (gx1 - gx0 + 1) * (gy1 - gy0 + 1))
        add = w_n / math.sqrt(span)
        for gy in range(gy0, gy1 + 1):
            base_r = gy * G
            for gx in range(gx0, gx1 + 1):
                grid[base_r + gx] += add

    bbox_area = max(0.0, (max_x - min_x) * (max_y - min_y))
    mean_g = sum(grid) / (G * G)
    top_g = sorted(grid, reverse=True)[:4]
    peak_cong = sum(top_g) / 4.0 / max(1e-6, mean_g)

    cost = w_hpwl * tot_hpwl + w_area * bbox_area + w_cong * peak_cong
    return {
        "legal": True,
        "error": None,
        "cost": round(cost, 6),
        "hpwl": round(tot_hpwl, 3),
        "bbox_area": round(bbox_area, 3),
        "peak_cong": round(peak_cong, 4),
    }


def _pack_skyline_order(
    instance: dict[str, Any],
    order: list[int],
    rots: list[int],
    x_bias: list[float] | None = None,
) -> list[tuple[float, float, int]] | None:
    blocks = instance["blocks"]
    n = len(blocks)
    die_w = instance["die_w"]
    die_h = instance["die_h"]
    tgap = instance["thermal_gap"]

    placed: list[tuple[float, float, float, float, bool]] = []
    out: list[tuple[float, float, int]] = [(0.0, 0.0, 0)] * n
    cand_xs: list[float] = [0.0]

    for bi in order:
        b = blocks[bi]
        r = rots[bi] if b["rotatable"] else 0
        bw, bh = (b["h"], b["w"]) if r == 1 else (b["w"], b["h"])
        is_hot = b["is_hot"]
        best_pos: tuple[float, float] | None = None
        best_key = 1e30
        target_x = x_bias[bi] if x_bias is not None else 0.0

        for cx0 in sorted(set(cand_xs)):
            if cx0 + bw > die_w + 1e-9:
                continue
            cy0 = 0.0
            changed = True
            while changed:
                changed = False
                for px, py, px2, py2, ph in placed:
                    g = tgap if (is_hot and ph) else 0.0
                    if cx0 < px2 + g - 1e-9 and cx0 + bw > px - g + 1e-9:
                        if cy0 < py2 + g - 1e-9 and cy0 + bh > py - g + 1e-9:
                            cy0 = py2 + g
                            changed = True
            if cy0 + bh <= die_h + 1e-9:
                key = cy0 + 0.08 * abs(cx0 - target_x) + 1e-4 * cx0
                if key < best_key:
                    best_key = key
                    best_pos = (cx0, cy0)

        if best_pos is None:
            return None
        px, py = best_pos
        out[bi] = (px, py, r)
        placed.append((px, py, px + bw, py + bh, is_hot))
        cand_xs.append(px + bw)
        if is_hot and tgap > 0:
            cand_xs.append(px + bw + tgap)
    return out


def _baseline_order_rots(instance: dict[str, Any]) -> tuple[list[int], list[int], list[tuple[float, float, int]]]:
    blocks = instance["blocks"]
    n = len(blocks)
    orders = [
        sorted(range(n), key=lambda i: -(blocks[i]["w"] * blocks[i]["h"])),
        sorted(range(n), key=lambda i: (-int(blocks[i]["is_hot"]), -max(blocks[i]["w"], blocks[i]["h"]))),
    ]
    for ord_i in orders:
        for flip in (0, 1):
            rots = [
                (1 if (flip == 1 and b["rotatable"] and b["h"] > b["w"]) else 0)
                for b in blocks
            ]
            sol = _pack_skyline_order(instance, ord_i, rots)
            if sol is not None:
                return list(ord_i), rots, sol
    rng = random.Random(instance["seed"] + 991)
    idx = list(range(n))
    for _ in range(40):
        rng.shuffle(idx)
        rots = [rng.randint(0, 1) if blocks[i]["rotatable"] else 0 for i in range(n)]
        sol = _pack_skyline_order(instance, idx, rots)
        if sol is not None:
            return list(idx), rots, sol
    raise RuntimeError("Baseline failed to find legal packing")


def reference_baseline_solve(instance: dict[str, Any], time_budget_s: float = 0.30) -> list[tuple[float, float, int]]:
    """Starter textbook greedy bottom-left thermal-aware packer (anchored at 0.0)."""
    _ = time_budget_s
    _, _, sol = _baseline_order_rots(instance)
    return sol


def _deterministic_ref_solve(instance: dict[str, Any], n_iters: int | None = None) -> list[tuple[float, float, int]]:
    """Deterministic short SA reference floorplanner (anchored at 100.0; not an optimum)."""
    blocks = instance["blocks"]
    n = len(blocks)
    if n_iters is None:
        n_iters = max(10, min(50, int(1100 // max(1, n))))
    rng = random.Random(instance["seed"] * 7919 + 17)
    cur_order, cur_rots, best_sol = _baseline_order_rots(instance)
    best_cost = verify_and_score_placement(instance, best_sol)["cost"]

    die_w, die_h = instance["die_w"], instance["die_h"]
    io_pins = instance["io_pins"]
    bx = [((i * 37) % n + 0.5) / n * die_w for i in range(n)]
    by = [((i * 53) % n + 0.5) / n * die_h for i in range(n)]
    for _ in range(8):
        sx = [0.02 * die_w] * n
        sy = [0.02 * die_h] * n
        sw = [0.04] * n
        for net in instance["nets"]:
            w = net["weight"]
            b_ids = net["blocks"]
            p_ids = net["pins"]
            cnt = len(b_ids) + len(p_ids)
            if cnt <= 1:
                continue
            mx = (sum(bx[i] for i in b_ids) + sum(io_pins[p][0] for p in p_ids)) / cnt
            my = (sum(by[i] for i in b_ids) + sum(io_pins[p][1] for p in p_ids)) / cnt
            for i in b_ids:
                sx[i] += w * mx
                sy[i] += w * my
                sw[i] += w
        for i in range(n):
            bx[i] = sx[i] / sw[i]
            by[i] = sy[i] / sw[i]

    rx = sorted(range(n), key=lambda i: bx[i])
    ry = sorted(range(n), key=lambda i: by[i])
    for rk, i in enumerate(rx):
        bx[i] = (rk + 0.5) / n * die_w
    for rk, i in enumerate(ry):
        by[i] = (rk + 0.5) / n * die_h

    med_area = sorted(b["w"] * b["h"] for b in blocks)[n // 2]
    cand_orders = [
        sorted(range(n), key=lambda i: (int(4 * by[i] / max(1e-6, die_h)), bx[i], -(blocks[i]["w"] * blocks[i]["h"]))),
        sorted(range(n), key=lambda i: (0 if blocks[i]["w"] * blocks[i]["h"] > 2.2 * med_area else 1, int(4 * by[i] / max(1e-6, die_h)), bx[i])),
        sorted(range(n), key=lambda i: (by[i] + 0.25 * bx[i])),
    ]
    for b_ord in cand_orders:
        sol_b = _pack_skyline_order(instance, b_ord, cur_rots, x_bias=bx)
        if sol_b is not None:
            cb = verify_and_score_placement(instance, sol_b)["cost"]
            if cb < best_cost:
                best_cost, best_sol = cb, sol_b
                cur_order = list(b_ord)

    cur_cost = best_cost
    temp = max(1e-3, best_cost * 0.04)

    for _ in range(n_iters):
        mv = rng.random()
        if mv < 0.65:
            i, j = rng.sample(range(n), 2)
            cur_order[i], cur_order[j] = cur_order[j], cur_order[i]
            sol = _pack_skyline_order(instance, cur_order, cur_rots, x_bias=bx)
            if sol is not None:
                c = verify_and_score_placement(instance, sol)["cost"]
                if c < cur_cost or rng.random() < math.exp(max(-30.0, (cur_cost - c) / max(1e-6, temp))):
                    cur_cost = c
                    if c < best_cost:
                        best_cost, best_sol = c, sol
                else:
                    cur_order[i], cur_order[j] = cur_order[j], cur_order[i]
            else:
                cur_order[i], cur_order[j] = cur_order[j], cur_order[i]
        else:
            i = rng.randrange(n)
            if blocks[i]["rotatable"]:
                cur_rots[i] ^= 1
                sol = _pack_skyline_order(instance, cur_order, cur_rots, x_bias=bx)
                if sol is not None:
                    c = verify_and_score_placement(instance, sol)["cost"]
                    if c < cur_cost or rng.random() < math.exp(max(-30.0, (cur_cost - c) / max(1e-6, temp))):
                        cur_cost = c
                        if c < best_cost:
                            best_cost, best_sol = c, sol
                    else:
                        cur_rots[i] ^= 1
                else:
                    cur_rots[i] ^= 1
        temp *= 0.975
    return best_sol


class ChipBenchmarkCase:
    """Pre-generated chip instance + deterministic baseline (0.0) and short-SA reference (100.0)."""

    def __init__(self, spec: ChipSpec, seed: int):
        self.spec = spec
        self.seed = seed
        self.instance = generate_instance(spec, seed)
        base_sol = reference_baseline_solve(self.instance)
        self.cost_base = verify_and_score_placement(self.instance, base_sol)["cost"]
        ref_sol = _deterministic_ref_solve(self.instance)
        self.cost_ref = min(self.cost_base - 1e-4, verify_and_score_placement(self.instance, ref_sol)["cost"])


def check_source_compliance(path: Path) -> str | None:
    """Strict AST allowlist check (no chip_core, no OS/sys/C-extensions/reflection)."""
    try:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
    except Exception as exc:
        return f"ParseError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return f"Relative import not allowed at line {node.lineno}"
            if node.module:
                root = node.module.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return f"Disallowed from-import: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALL_NAMES:
                return f"Banned call: {node.func.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTR_NAMES:
                return f"Banned attribute: .{node.attr}"
    return None


class IsolatedPlacerRunner:
    """Persistent isolated subprocess runner for ChipPack placer.py."""

    def __init__(
        self,
        placer_path: Path,
        strict_py312: bool = False,
        wall_watchdog_s: float = WALL_WATCHDOG_S,
    ):
        if sys.version_info[:2] != (3, 12):
            msg = (
                f"ChipPack virtual clock tick counts are pinned to Python 3.12 "
                f"(current: {sys.version_info.major}.{sys.version_info.minor}); "
                "Python 3.13/3.14 bytecode changes can alter exact placements."
            )
            if strict_py312:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

        self.path = placer_path.resolve()
        err = check_source_compliance(self.path)
        if err:
            raise ComplianceError(err)
        self.wall_watchdog_s = wall_watchdog_s
        self.wall_per_virt: float = 4.0
        self.py_version: str = ""
        self._proc: subprocess.Popen | None = None
        self._start()

    def _start(self) -> None:
        self.close()
        worker_script = Path(__file__).resolve().parent / "_worker.py"
        self._proc = subprocess.Popen(
            [sys.executable, "-u", str(worker_script), str(self.path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self.close()
            raise ComplianceError(f"ChipPack worker startup failed: {err.strip() or 'no handshake'}")
        resp = json.loads(line)
        if not resp.get("ok"):
            self.close()
            raise ComplianceError(resp.get("error", "Worker init error"))
        self.wall_per_virt = float(resp.get("wall_per_virt", 4.0))
        self.py_version = str(resp.get("py_version", ""))

    def _ensure_alive(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start()

    def run_case(
        self,
        instance: dict[str, Any],
        time_budget_s: float,
        measure_mem: bool = False,
    ) -> dict[str, Any]:
        self._ensure_alive()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        killed = threading.Event()
        timer = threading.Timer(self.wall_watchdog_s, self._kill_on_timeout, args=(killed,))
        timer.daemon = True
        timer.start()
        try:
            self._proc.stdin.write(json.dumps({
                "cmd": "run",
                "instance": instance,
                "time_budget_s": time_budget_s,
                "measure_mem": measure_mem,
            }) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                self.close()
                if killed.is_set():
                    return {"ok": False, "error": f"WallTimeout (>{self.wall_watchdog_s:.1f}s)"}
                return {"ok": False, "error": "Worker crashed unexpectedly"}
            return json.loads(line)
        except Exception as exc:
            self.close()
            return {"ok": False, "error": f"WorkerIPCError: {exc}"}
        finally:
            timer.cancel()

    def _kill_on_timeout(self, flag: threading.Event) -> None:
        flag.set()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
            except OSError:
                pass

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc = None

    def __enter__(self) -> "IsolatedPlacerRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def evaluate_case(
    runner: IsolatedPlacerRunner,
    spec: ChipSpec,
    seed: int,
    measure_mem: bool = False,
    prebuilt_case: ChipBenchmarkCase | None = None,
) -> dict[str, Any]:
    case = prebuilt_case if prebuilt_case is not None else ChipBenchmarkCase(spec, seed)
    budget = case.instance["time_budget_s"]

    res = runner.run_case(case.instance, budget, measure_mem=measure_mem)
    err = None
    mem_kib = float(res.get("mem_kib", 0.0))
    elapsed_s = float(res.get("virtual_s", 0.0))
    real_cpu_s = float(res.get("real_cpu_s", 0.0))
    wall_s = float(res.get("wall_s", 0.0))
    v: dict[str, Any] = {"legal": False, "error": "not run", "cost": 1e9, "hpwl": 0.0, "bbox_area": 0.0, "peak_cong": 0.0}

    if not res.get("ok"):
        err = str(res.get("error", "Runner error"))
    else:
        v = verify_and_score_placement(case.instance, res.get("solution"))
        if not v["legal"]:
            err = v["error"]

    # Dual compute gate:
    # 1) Deterministic virtual clock cap
    time_ok = elapsed_s <= HARD_TIME_LIMIT_S
    # 2) Calibrated monotonic wall-time ceiling preventing heavy uncounted C-layer compute
    #    (uses monotonic perf_counter rather than GetProcessTimes to avoid Windows E-core quantization;
    #     re-measures median-of-3 if tripped so transient host contention does not cause false fails)
    abs_wall_cap = max(4.0, 3.0 * HARD_TIME_LIMIT_S * runner.wall_per_virt)
    rel_wall_cap = max(0.35, 3.5 * elapsed_s * runner.wall_per_virt)
    if err is None and (wall_s > abs_wall_cap or wall_s > rel_wall_cap):
        walls = [wall_s]
        for _ in range(2):
            r2 = runner.run_case(case.instance, budget, measure_mem=False)
            if r2.get("ok"):
                walls.append(float(r2.get("wall_s", wall_s)))
        walls.sort()
        wall_s = walls[len(walls) // 2]
    c_layer_ok = (wall_s <= abs_wall_cap) and (wall_s <= rel_wall_cap)

    mem_ok = mem_kib <= MAX_MEM_KIB
    legal = (err is None) and v["legal"]
    valid = legal and time_ok and c_layer_ok and mem_ok

    if err is None:
        if not time_ok:
            err = f"VirtualTimeout {elapsed_s:.3f}s > {HARD_TIME_LIMIT_S}s"
        elif not c_layer_ok:
            err = (
                f"CLayerComputeViolation wall={wall_s:.3f}s "
                f"(virtual={elapsed_s:.4f}s, rel_cap={rel_wall_cap:.3f}s, abs_cap={abs_wall_cap:.3f}s)"
            )
        elif not mem_ok:
            err = f"MemoryViolation {mem_kib:.1f}KiB > {MAX_MEM_KIB}KiB"

    denom = max(1e-6, case.cost_base - case.cost_ref)
    unclipped = 100.0 * (case.cost_base - v["cost"]) / denom if legal else -50.0
    raw_clip = max(-50.0, min(SCORE_CLIP_HI, unclipped)) if legal else -50.0
    score = raw_clip if valid else -50.0

    return {
        "scenario": spec.name,
        "seed": seed,
        "score": round(score, 4),
        "raw_score": round(raw_clip, 4),
        "unclipped_score": round(unclipped, 4),
        "cost": round(v["cost"], 5) if legal else None,
        "cost_base": round(case.cost_base, 5),
        "cost_ref": round(case.cost_ref, 5),
        "hpwl": v.get("hpwl", 0.0),
        "peak_cong": v.get("peak_cong", 0.0),
        "elapsed_s": round(elapsed_s, 4),
        "real_cpu_s": round(real_cpu_s, 4),
        "wall_s": round(wall_s, 3),
        "mem_kib": round(mem_kib, 2),
        "legal": legal,
        "time_ok": time_ok,
        "c_layer_ok": c_layer_ok,
        "mem_ok": mem_ok,
        "valid": valid,
        "error": err,
    }


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_sc: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_sc.setdefault(r["scenario"], []).append(r)

    sc_means: dict[str, float] = {}
    for name, items in by_sc.items():
        sc_means[name] = sum(x["score"] for x in items) / len(items)
    worst_sc, worst_mean = min(sc_means.items(), key=lambda kv: kv[1])
    elapseds = sorted(r["elapsed_s"] for r in rows)
    return {
        "n_instances": len(rows),
        "mean_score": round(sum(r["score"] for r in rows) / len(rows), 3),
        "unclipped_mean": round(sum(r["unclipped_score"] for r in rows) / len(rows), 3),
        "worst_scenario": worst_sc,
        "worst_scenario_mean": round(worst_mean, 3),
        "p50_elapsed_s": round(elapseds[len(elapseds) // 2], 4),
        "max_elapsed_s": round(max(elapseds), 4),
        "max_real_cpu_s": round(max(r["real_cpu_s"] for r in rows), 4),
        "max_mem_kib": round(max(r["mem_kib"] for r in rows), 2),
        "violations": int(sum(1 for r in rows if not r["valid"])),
    }
