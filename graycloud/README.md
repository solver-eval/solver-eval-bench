# GrayCloudSched-Bench

Process-isolated discrete-event benchmark for purely online heterogeneous cluster scheduling and admission control under systematic per-class job-size bias, silent multi-server gray failures/recoveries, and overload bursts.

> **Saturation note**: Frontier models already reach ~112.5 out of the 115.0 cap on our prior hidden suite. We include GrayCloudSched-Bench primarily as a regression check rather than a primary headroom test.

## Utility & Reference Anchors

- Meeting deadline (`finish <= deadline`): `+value`
- Late within `1.5 * slack`: linear decay from `+0.4 * value` to `-0.6 * value`
- Starved (`finish > deadline + 1.5 * slack` or unfinished at horizon): `-1.2 * value`
- Shed at arrival: `0.0`
- Normalized scenario score: `100 * (U - U_base) / (U_ref_heuristic - U_base)`, clipped to `[-50, 115]`:
  - `0.0` = JSQ + Smith's-rule + basic deadline shedding (`scheduler.py`).
  - `100.0` = **full-information greedy heuristic reference** (knows true job work and live server speeds, used as a normalization anchor rather than a global optimum — strong online policies can exceed `100.0` up to the soft `115.0` cap).

## Hard Gates (Violation = `-50.0`)

1. **AST & Sandbox Compliance**: Pure Python stdlib + single-threaded NumPy only.
2. **Process Isolation**: `scheduler.py` runs inside a separate OS worker subprocess (`_worker.py`) over binary pipes so hidden `true_work`, future arrivals, and server failure schedules do not exist anywhere in the scheduler's call stack or memory.
3. **Bounded State Memory**: `<= 2.0 MiB` traced peak delta inside the worker subprocess.
4. **Strict Online Causality**: Byte-exact prefix invariance verified under scrambled future arrivals.
5. **Hardware-Independent Speed Ratio**: `<= 25.0x` the interleaved reference baseline worker (median-of-3 recheck near limit).

## Quickstart

```bash
python graycloud/eval_dev.py --quick --no-budget-log
```
