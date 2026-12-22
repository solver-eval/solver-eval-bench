# ChipPack-Bench

Synthetic 2D fixed-outline macro floorplanning benchmark with rotatable blocks, weighted hypergraph HPWL wirelength, boundary I/O pins, an 8x8 congestion proxy, and hard thermal hotspot spacing constraints.

> **Scope note**: ChipPack-Bench is a small synthetic combinatorial placement problem intended to evaluate iterative algorithm-writing agents. It does not model real silicon design rules, foundry PDKs, or EDA signoff.

## Python 3.12 Requirement

Virtual clock tick counts rely on CPython `sys.monitoring` bytecode control-flow events (`BRANCH`, `JUMP`, `CALL`, `PY_START`, `PY_RESUME`). **Python 3.12 is required for bit-exact repeatable placements.** Bytecode changes in Python 3.13 and 3.14 can alter event counts and therefore change anytime-solver stopping points. Pass `--strict-py312` to `eval_dev.py` to enforce this explicitly.

## Solver Contract & Hardened Sandbox

Expose `solve(instance: dict, time_budget_s: float = 0.30) -> list[tuple[float, float, int]]` in `placer.py`:

- **Strict import allowlist**: Pure Python standard library math/data modules only (`chip_core`, `sys`, `os`, `ctypes`, `numpy`, `gc`, `inspect`, etc. are disallowed).
- **Process isolation & tamper-resistant virtual clock**: Solvers run in a separate worker subprocess (`_worker.py`). The authoritative tick counter lives strictly inside `sys.monitoring` callbacks and is unreachable from the read-only virtual `time` proxy seen by the solver.
- **Dual compute gate (virtual + real CPU)**:
  - Virtual budget: `time_budget_s = 0.30s`, hard virtual limit `0.55s`.
  - Real-CPU ceiling: calibrated against a pure-Python reference loop at worker startup so solvers cannot hide heavy computation inside C stdlib calls (e.g., giant `math.factorial` or `sum(range(...))`) without incrementing virtual ticks.
- **Hard feasibility gates**: Exact pairwise non-overlap, fixed-outline containment, exact L-inf thermal hotspot spacing, and traced memory `<= 4096 KiB`. Any violation yields `-50.0`.
- **Reference anchors**: `0.0` = greedy bottom-left thermal packer (`placer.py`); `100.0` = deterministic short simulated-annealing reference (a weak anchor, not an optimum; good solvers routinely score above `250`).

## Quickstart

```bash
python chippack/eval_dev.py --quick --no-budget-log --strict-py312
```
