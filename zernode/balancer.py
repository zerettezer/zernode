"""
zernode.balancer — Load balancing strategies.

Available strategies
--------------------
ROUND_ROBIN       — classic circular distribution.
RANDOM            — uniform random selection.
LEAST_CONNECTIONS — worker with fewest in-flight tasks.
WEIGHTED          — proportional to a per-worker weight.
REPUTATION        — proportional to reputation score (best workers get more).
FASTEST           — worker with lowest average latency.
IP_HASH           — sticky routing based on a client identifier hash.
"""

from __future__ import annotations

import hashlib
import random
from enum import Enum
from typing import Callable, Protocol

from .exceptions import WorkerNotFound


# ---------------------------------------------------------------------------
# Worker view (protocol, not the full WorkerStats object to keep things
# loosely coupled)
# ---------------------------------------------------------------------------

class WorkerView(Protocol):
    worker_id:       str
    active_tasks:    int
    avg_latency:     float   # seconds


# ---------------------------------------------------------------------------
# Strategy enum
# ---------------------------------------------------------------------------

class BalancingStrategy(str, Enum):
    ROUND_ROBIN       = "round_robin"
    RANDOM            = "random"
    LEAST_CONNECTIONS = "least_connections"
    WEIGHTED          = "weighted"
    REPUTATION        = "reputation"
    FASTEST           = "fastest"
    IP_HASH           = "ip_hash"


# ---------------------------------------------------------------------------
# Balancer
# ---------------------------------------------------------------------------

class LoadBalancer:
    """
    Selects the next worker for a task according to the configured strategy.

    Parameters
    ----------
    strategy : BalancingStrategy
        The default selection strategy.
    score_fn : Callable[[str], float] | None
        For REPUTATION strategy: a function that returns the reputation
        score [0, 1] for a given worker_id.
    weights : dict[str, float] | None
        For WEIGHTED strategy: a dict of {worker_id: weight}.
    """

    def __init__(
        self,
        strategy: BalancingStrategy = BalancingStrategy.ROUND_ROBIN,
        score_fn:  Callable[[str], float] | None = None,
        weights:   dict[str, float] | None = None,
    ) -> None:
        self.strategy  = strategy
        self._score_fn = score_fn
        self._weights  = weights or {}
        self._rr_index = 0

    # ── main entrypoint ───────────────────────────────────────────────────

    def select(
        self,
        workers: list,   # list of objects with .worker_id / .active_tasks / .avg_latency
        client_id: str = "",
        strategy: BalancingStrategy | None = None,
    ) -> str:
        """
        Return the *worker_id* of the chosen worker.
        Raises :exc:`WorkerNotFound` if *workers* is empty.
        """
        if not workers:
            raise WorkerNotFound("No available workers to select from.")

        strat = strategy or self.strategy
        ids   = [w.worker_id for w in workers]

        if strat == BalancingStrategy.ROUND_ROBIN:
            return self._round_robin(ids)

        if strat == BalancingStrategy.RANDOM:
            return random.choice(ids)

        if strat == BalancingStrategy.LEAST_CONNECTIONS:
            return min(workers, key=lambda w: w.active_tasks).worker_id

        if strat == BalancingStrategy.FASTEST:
            return min(
                workers,
                key=lambda w: w.avg_latency if (w.avg_latency is not None) else float("inf"),
            ).worker_id

        if strat == BalancingStrategy.WEIGHTED:
            return self._weighted(ids)

        if strat == BalancingStrategy.REPUTATION:
            return self._reputation(ids)

        if strat == BalancingStrategy.IP_HASH:
            return self._ip_hash(ids, client_id)

        raise ValueError(f"Unknown balancing strategy: {strat!r}")

    # ── strategy implementations ──────────────────────────────────────────

    def _round_robin(self, ids: list[str]) -> str:
        chosen = ids[self._rr_index % len(ids)]
        self._rr_index += 1
        return chosen

    def _weighted(self, ids: list[str]) -> str:
        weights = [max(self._weights.get(wid, 1.0), 0.0) for wid in ids]
        total   = sum(weights)
        if total == 0:
            return random.choice(ids)
        r = random.uniform(0, total)
        cumulative = 0.0
        for wid, w in zip(ids, weights):
            cumulative += w
            if r <= cumulative:
                return wid
        return ids[-1]

    def _reputation(self, ids: list[str]) -> str:
        if self._score_fn is None:
            return random.choice(ids)
        scores = [max(self._score_fn(wid), 0.001) for wid in ids]
        total  = sum(scores)
        r      = random.uniform(0, total)
        cumulative = 0.0
        for wid, s in zip(ids, scores):
            cumulative += s
            if r <= cumulative:
                return wid
        return ids[-1]

    def _ip_hash(self, ids: list[str], client_id: str) -> str:
        h = int(hashlib.md5(client_id.encode()).hexdigest(), 16)
        return ids[h % len(ids)]

    # ── weight management ─────────────────────────────────────────────────

    def set_weight(self, worker_id: str, weight: float) -> None:
        self._weights[worker_id] = weight

    def remove_weight(self, worker_id: str) -> None:
        self._weights.pop(worker_id, None)

