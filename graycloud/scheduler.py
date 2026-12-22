"""Starter baseline scheduler: JSQ + Smith's-rule priority + basic shedding (scores 0.0)."""
from __future__ import annotations

from typing import Any


class StarterScheduler:
    def __init__(self, n_servers: int, n_classes: int, seed: int):
        self.n_servers = n_servers
        self.n_classes = n_classes

    def on_arrival(self, job: dict[str, Any], state: dict[str, Any]):
        q_work = state["queued_est_work"]
        in_est = state["in_flight_est_work"]
        best_s = 0
        best_load = q_work[0] + in_est[0]
        for s in range(1, self.n_servers):
            ld = q_work[s] + in_est[s]
            if ld < best_load:
                best_load = ld
                best_s = s
        if best_load + job["est_work"] > job["slack"] * 1.30:
            return ("shed",)
        return ("route", best_s, job["est_work"] / max(0.1, job["value"]))

    def on_complete(self, completion: dict[str, Any], state: dict[str, Any]):
        return None


def create_scheduler(n_servers: int, n_classes: int, seed: int):
    return StarterScheduler(n_servers, n_classes, seed)
