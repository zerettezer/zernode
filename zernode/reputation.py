"""
zernode.reputation — Worker reputation system.

Every worker accumulates a composite reputation score in [0.0, 1.0]:

    score = w_success * success_rate
          + w_latency * latency_score
          + w_uptime  * uptime_score
          - w_error   * error_penalty

Workers whose score drops below *suspend_threshold* are automatically
suspended and no longer receive new tasks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

class WorkerStatus(str, Enum):
    PENDING    = "pending"      # registered, not yet stress-tested
    TESTING    = "testing"      # stress test in progress
    ACTIVE     = "active"       # healthy, receives tasks
    SUSPENDED  = "suspended"    # low reputation
    OFFLINE    = "offline"      # disconnected


# ---------------------------------------------------------------------------
# Per-worker stats
# ---------------------------------------------------------------------------

@dataclass
class WorkerStats:
    worker_id:       str
    connected_at:    float = field(default_factory=time.time)
    last_seen:       float = field(default_factory=time.time)

    # task counters
    tasks_received:  int   = 0
    tasks_completed: int   = 0
    tasks_failed:    int   = 0
    tasks_timeout:   int   = 0

    # latency (seconds) — exponential moving average
    avg_latency:     float = 0.0
    _ema_alpha:      float = 0.2   # smoothing factor

    # uptime
    downtime_total:  float = 0.0   # accumulated seconds offline
    _went_offline:   float | None  = None

    # stress test
    stress_score:    float = 0.0
    stress_passed:   bool  = False

    # status
    status: WorkerStatus = WorkerStatus.PENDING

    # ── task recording ─────────────────────────────────────────────────────

    def record_task_start(self) -> None:
        self.tasks_received += 1

    def record_success(self, latency: float) -> None:
        self.tasks_completed += 1
        self.last_seen = time.time()
        # EMA latency
        if self.avg_latency == 0.0:
            self.avg_latency = latency
        else:
            self.avg_latency = (
                self._ema_alpha * latency + (1 - self._ema_alpha) * self.avg_latency
            )

    def record_failure(self) -> None:
        self.tasks_failed += 1
        self.last_seen = time.time()

    def record_timeout(self) -> None:
        self.tasks_timeout += 1
        self.tasks_failed += 1
        self.last_seen = time.time()

    def record_disconnect(self) -> None:
        self._went_offline = time.time()
        self.status = WorkerStatus.OFFLINE

    def record_reconnect(self) -> None:
        if self._went_offline is not None:
            self.downtime_total += time.time() - self._went_offline
            self._went_offline = None
        self.last_seen = time.time()

    # ── computed properties ────────────────────────────────────────────────

    @property
    def success_rate(self) -> float:
        total = self.tasks_completed + self.tasks_failed
        if total == 0:
            return 1.0
        return self.tasks_completed / total

    @property
    def error_rate(self) -> float:
        return 1.0 - self.success_rate

    @property
    def uptime_fraction(self) -> float:
        total = time.time() - self.connected_at
        if total <= 0:
            return 1.0
        offline = self.downtime_total
        if self._went_offline is not None:
            offline += time.time() - self._went_offline
        return max(0.0, 1.0 - offline / total)

    @property
    def latency_score(self) -> float:
        """Normalised latency score (1.0 = instant, decays toward 0 for slow workers)."""
        if self.avg_latency <= 0:
            return 1.0
        # score = 1 / (1 + latency_seconds)  →  0.5 at 1 s, ~0.09 at 10 s
        return 1.0 / (1.0 + self.avg_latency)

    def to_dict(self) -> dict:
        return {
            "worker_id":       self.worker_id,
            "status":          self.status.value,
            "tasks_received":  self.tasks_received,
            "tasks_completed": self.tasks_completed,
            "tasks_failed":    self.tasks_failed,
            "tasks_timeout":   self.tasks_timeout,
            "success_rate":    round(self.success_rate, 4),
            "avg_latency_ms":  round(self.avg_latency * 1000, 2),
            "latency_score":   round(self.latency_score, 4),
            "uptime_fraction": round(self.uptime_fraction, 4),
            "stress_score":    round(self.stress_score, 4),
            "stress_passed":   self.stress_passed,
            "connected_at":    self.connected_at,
            "last_seen":       self.last_seen,
        }


# ---------------------------------------------------------------------------
# Reputation manager
# ---------------------------------------------------------------------------

class ReputationManager:
    """
    Manages reputation scores for all registered workers.

    Parameters
    ----------
    w_success : float   Weight for success-rate component (default 0.4).
    w_latency : float   Weight for latency-score component (default 0.3).
    w_uptime  : float   Weight for uptime component        (default 0.2).
    w_stress  : float   Weight for stress-test score       (default 0.1).
    suspend_threshold : float
        Workers with composite score < this value are suspended (default 0.3).
    on_suspend : Callable[[str, float], None] | None
        Optional callback invoked when a worker is suspended.
    """

    def __init__(
        self,
        w_success: float = 0.40,
        w_latency: float = 0.30,
        w_uptime:  float = 0.20,
        w_stress:  float = 0.10,
        suspend_threshold: float = 0.30,
        on_suspend: Callable[[str, float], None] | None = None,
    ) -> None:
        self.w_success          = w_success
        self.w_latency          = w_latency
        self.w_uptime           = w_uptime
        self.w_stress           = w_stress
        self.suspend_threshold  = suspend_threshold
        self._on_suspend        = on_suspend
        self._workers: dict[str, WorkerStats] = {}

    # ── registration ──────────────────────────────────────────────────────

    def register(self, worker_id: str) -> WorkerStats:
        stats = WorkerStats(worker_id=worker_id)
        self._workers[worker_id] = stats
        return stats

    def unregister(self, worker_id: str) -> None:
        self._workers.pop(worker_id, None)

    # ── accessors ─────────────────────────────────────────────────────────

    def get(self, worker_id: str) -> WorkerStats | None:
        return self._workers.get(worker_id)

    def all_stats(self) -> list[dict]:
        return [s.to_dict() for s in self._workers.values()]

    # ── score ─────────────────────────────────────────────────────────────

    def score(self, worker_id: str) -> float:
        s = self._workers.get(worker_id)
        if s is None:
            return 0.0
        return (
            self.w_success * s.success_rate
            + self.w_latency * s.latency_score
            + self.w_uptime  * s.uptime_fraction
            + self.w_stress  * (s.stress_score if s.stress_passed else 0.0)
        )

    def scores(self) -> dict[str, float]:
        return {wid: self.score(wid) for wid in self._workers}

    # ── event recording ───────────────────────────────────────────────────

    def record_success(self, worker_id: str, latency: float) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.record_success(latency)

    def record_failure(self, worker_id: str) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.record_failure()
            self._check_suspension(worker_id)

    def record_timeout(self, worker_id: str) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.record_timeout()
            self._check_suspension(worker_id)

    def record_task_start(self, worker_id: str) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.record_task_start()

    def record_disconnect(self, worker_id: str) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.record_disconnect()

    def record_reconnect(self, worker_id: str) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.record_reconnect()

    def set_stress_result(self, worker_id: str, score: float, passed: bool) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.stress_score  = score
            s.stress_passed = passed
            s.status = WorkerStatus.ACTIVE if passed else WorkerStatus.SUSPENDED

    def set_status(self, worker_id: str, status: WorkerStatus) -> None:
        s = self._workers.get(worker_id)
        if s:
            s.status = status

    # ── suspension logic ──────────────────────────────────────────────────

    def _check_suspension(self, worker_id: str) -> None:
        s = self._workers.get(worker_id)
        if s is None or s.status in (WorkerStatus.SUSPENDED, WorkerStatus.OFFLINE):
            return
        sc = self.score(worker_id)
        # need at least 5 tasks before we can evaluate
        if s.tasks_received < 5:
            return
        if sc < self.suspend_threshold:
            s.status = WorkerStatus.SUSPENDED
            if self._on_suspend:
                self._on_suspend(worker_id, sc)

    def unsuspend(self, worker_id: str) -> None:
        s = self._workers.get(worker_id)
        if s and s.status == WorkerStatus.SUSPENDED:
            s.status = WorkerStatus.ACTIVE

