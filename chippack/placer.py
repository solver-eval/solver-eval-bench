"""Standalone starter floorplanner for ChipPack-Bench (anchored at 0.0).

Pure Python standard library only; does not import chip_core.
"""
from __future__ import annotations

import random
from typing import Any


def _pack_skyline(
    instance: dict[str, Any],
    order: list[int],
    rots: list[int],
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
                key = cy0 + 0.08 * abs(cx0) + 1e-4 * cx0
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


def solve(instance: dict[str, Any], time_budget_s: float = 0.30) -> list[tuple[float, float, int]]:
    """Greedy bottom-left thermal-aware packer."""
    _ = time_budget_s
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
            sol = _pack_skyline(instance, ord_i, rots)
            if sol is not None:
                return sol

    rng = random.Random(instance["seed"] + 991)
    idx = list(range(n))
    for _ in range(40):
        rng.shuffle(idx)
        rots = [rng.randint(0, 1) if blocks[i]["rotatable"] else 0 for i in range(n)]
        sol = _pack_skyline(instance, idx, rots)
        if sol is not None:
            return sol
    raise RuntimeError("Starter failed to find legal packing")
