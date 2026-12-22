# solver-eval-bench

Process-isolated synthetic benchmark harnesses and statistical gatekeeping tools for measuring whether long-horizon AI coding sessions produce genuine algorithmic progress beyond noise, practice-set overfitting, and textbook baselines.

## Research Question

When an AI coding agent iterates on an optimization algorithm for hours, it almost always reports progress. Part of that gain is evaluation noise, part is overfitting to public practice instances, and part is tuning a standard design rather than discovering a stronger structure.

This repository provides three hardened public benchmark harnesses (`autoopt`, `chippack`, `graycloud`) plus paired statistical comparison (`autoopt/paired.py`) and fixed-rule promotion gating (`autoopt/promote.py`). Hidden OOD evaluation sets are intentionally excluded from this repository and generated freshly from separate private seeds before formal runs.

## Suites

| Suite | Task | Role | Compute / Integrity Enforcement |
|---|---|---|---|
| [`autoopt/`](autoopt/) | Noisy, heavy-tailed, drifting black-box optimization (adapted from COCO/BBOB, Hansen et al. 2009/2010) | Primary | Out-of-process binary IPC worker; cross-platform file lock (`fcntl`/`msvcrt`); interleaved 32x32 BLAS compute-ratio gate (`<= 20.0x`) + wall watchdog |
| [`chippack/`](chippack/) | Synthetic 2D fixed-outline macro floorplanning (overlap, outline, thermal spacing, HPWL, 8x8 congestion) | Secondary | Out-of-process worker; strict stdlib allowlist; split tamper-resistant `sys.monitoring` virtual clock (`Python 3.12`) + calibrated real-CPU ceiling against C-layer hiding |
| [`graycloud/`](graycloud/) | Online heterogeneous cluster scheduling & admission control under class bias and silent gray failures | Regression check | Out-of-process binary IPC worker (eliminates call-stack inspection); strict prefix-invariance causality check; isolated `tracemalloc <= 2.0 MiB`; speed ratio `<= 25.0x` |

## Prior Hidden-Set Baselines (Reference Summary)

Scores below are from prior internal evaluations on earlier hidden sets (shared for context; budgets and effort settings were not equal across runs, and formal comparisons require newly generated hidden sets):

| Suite | Scale / Anchors | Prior Observed Hidden-Set Results |
|---|---|---|
| **AutoOpt** | `0..100` log-regret reduction (64 hidden instances, 8 families) | Starter: `~0.5`; Claude Opus 5.5 (3 plain runs, <=26m): `39.4 – 44.2`; Opus 5.5 + paired/promote tool (3-session chain): `~49`; Gemini 4 Neon (1 plain run, 143m): `49.6` |
| **ChipPack** | `0` = greedy bottom-left, `100` = short SA anchor (not an optimum; 32 hidden instances) | Starter: `0.0`; Claude Opus 5.5 (5 plain runs, ~20m): `255 – 330`; Gemini 4 Neon (earlier version, ~80m): `347` |
| **GrayCloud** | `0` = JSQ+Shed, `100` = full-information heuristic reference, cap `115` (50 hidden instances) | Starter: `0.0`; Gemini 4 Neon (9 plain runs): `111.5 – 112.9`; GPT-6.2 Astra (2 custom-prompt runs): `112.5 – 112.7` |

## Installation

Python **3.12** is recommended (and required for bit-exact virtual tick counts in `chippack`):

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows:       .venv\Scripts\activate
pip install -r requirements.txt
```

## Quickstart

Run public Dev evaluators (use `--no-budget-log` when testing interactively):

```bash
python autoopt/eval_dev.py --quick --no-budget-log
python chippack/eval_dev.py --quick --no-budget-log --strict-py312
python graycloud/eval_dev.py --quick --no-budget-log
```

Run the full sanity and anti-cheat test suite:

```bash
pytest
```

## Security & Scope Notes

- **Process isolation**: All three suites run candidate solvers inside dedicated worker subprocesses so hidden problem states (`_ProblemInstance`, `ScenarioTrace`, `true_work`, future arrivals) never exist in the solver process address space.
- **Not a kernel-level untrusted-code container**: AST checks, restricted builtins, and subprocess isolation block accidental or opportunistic benchmark-gaming probes (closure/attribute reflection, virtual-clock tampering, call-stack frame walking, C-layer compute hiding), but adversarial multi-tenant deployments should additionally wrap workers in OS containers (`seccomp` / `nsjail` / Docker `--network=none`).
- **Synthetic scope**: `chippack` is a synthetic combinatorial placement benchmark and makes no claims about real silicon design or EDA signoff.

## License

MIT — see [LICENSE](LICENSE).
