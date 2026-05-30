"""
zernode.stress — Pre-launch stress testing for workers.

The stress tester runs a battery of async tests against a newly connected
worker and produces a composite score in [0.0, 1.0].

Built-in tests
--------------
latency      — round-trip ping/pong latency (lower is better).
throughput   — number of echo messages processed per second.
error_rate   — fraction of messages that returned an error response.
jitter       — standard deviation of latency samples (lower is better).

Custom benchmarks
-----------------
Pass :class:`CustomBenchmark` instances via ``StressTestConfig.custom_benchmarks``.
Each benchmark is an async callable ``(ping_fn) -> float`` returning a score
in [0.0, 1.0].  See ``zernode.benchmarks`` for ready-made benchmarks:
``fp32_benchmark()``, ``gpu_benchmark()``, ``cpu_benchmark()``, ``memory_benchmark()``.

Configuration
-------------
All tests are configurable via :class:`StressTestConfig`.
Pass / fail is determined by comparing the composite score to *pass_threshold*.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Awaitable


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# Sends one round-trip ping to the worker; returns RTT in seconds.
PingCallable = Callable[[], Awaitable[float]]

# Custom benchmark callable: receives ping_fn, returns score in [0.0, 1.0].
BenchmarkFn  = Callable[[PingCallable], Awaitable[float]]


# ---------------------------------------------------------------------------
# CustomBenchmark descriptor
# ---------------------------------------------------------------------------

@dataclass
class CustomBenchmark:
    """
    Descriptor for a pluggable stress-test benchmark.

    Parameters
    ----------
    name : str
        Human-readable name shown in results (e.g. ``"fp32"``).
    fn : async callable (ping_fn) -> float
        The benchmark function.  Receives the ping callable and must
        return a score in [0.0, 1.0].
    weight : float
        Relative weight among all custom benchmarks (default 1.0).
    description : str
        Optional human-readable description for reports.
    """
    name:        str
    fn:          BenchmarkFn
    weight:      float = 1.0
    description: str   = ""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class StressTestConfig:
    """Parameters for the stress test suite."""

    # ── latency test ──────────────────────────────────────────────────────
    latency_pings:        int   = 20          # number of ping/pong cycles
    latency_max_avg_ms:   float = 500.0       # fail if avg RTT exceeds this (ms)
    latency_max_p95_ms:   float = 1_000.0     # fail if P95 RTT exceeds this (ms)

    # ── throughput test ───────────────────────────────────────────────────
    throughput_messages:  int   = 100         # total messages to send
    throughput_min_rps:   float = 10.0        # fail if achieved RPS < this

    # ── error rate ────────────────────────────────────────────────────────
    max_error_rate:       float = 0.05        # fail if error rate > 5 %

    # ── composite weights (must sum to ≤ 1.0) ────────────────────────────
    w_latency:    float = 0.35
    w_throughput: float = 0.35
    w_jitter:     float = 0.15
    w_error:      float = 0.15

    # ── custom benchmarks ─────────────────────────────────────────────────
    # List of CustomBenchmark objects to run after the standard tests.
    custom_benchmarks: list[CustomBenchmark] = field(default_factory=list)

    # Fraction of the final composite score allocated to custom benchmarks.
    # 0.0 = custom benchmarks are informational only (do not affect score).
    # 0.4 = custom benchmarks contribute 40 %, standard tests contribute 60 %.
    custom_weight: float = 0.0

    # ── pass threshold ────────────────────────────────────────────────────
    pass_threshold: float = 0.50


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class StressTestResult:
    worker_id:        str
    passed:           bool
    composite_score:  float
    latency_avg_ms:   float
    latency_p95_ms:   float
    latency_score:    float
    throughput_rps:   float
    throughput_score: float
    jitter_ms:        float
    jitter_score:     float
    error_rate:       float
    error_score:      float
    # custom benchmark name → score
    custom_scores:    dict[str, float] = field(default_factory=dict)
    custom_composite: float = 0.0
    details:          dict  = field(default_factory=dict)
    duration_s:       float = 0.0

    def to_dict(self) -> dict:
        return {
            "worker_id":        self.worker_id,
            "passed":           self.passed,
            "composite_score":  round(self.composite_score, 4),
            "latency_avg_ms":   round(self.latency_avg_ms, 2),
            "latency_p95_ms":   round(self.latency_p95_ms, 2),
            "latency_score":    round(self.latency_score, 4),
            "throughput_rps":   round(self.throughput_rps, 2),
            "throughput_score": round(self.throughput_score, 4),
            "jitter_ms":        round(self.jitter_ms, 2),
            "jitter_score":     round(self.jitter_score, 4),
            "error_rate":       round(self.error_rate, 4),
            "error_score":      round(self.error_score, 4),
            "custom_scores":    {k: round(v, 4) for k, v in self.custom_scores.items()},
            "custom_composite": round(self.custom_composite, 4),
            "duration_s":       round(self.duration_s, 3),
            "details":          self.details,
        }


# ---------------------------------------------------------------------------
# Core tester
# ---------------------------------------------------------------------------

class StressTester:
    """
    Runs a structured set of stress tests against a worker.

    Parameters
    ----------
    config : StressTestConfig
        Test parameters.
    """

    def __init__(self, config: StressTestConfig | None = None) -> None:
        self.config = config or StressTestConfig()

    # ── public API ────────────────────────────────────────────────────────

    async def run(
        self,
        worker_id: str,
        ping_fn: PingCallable,
    ) -> StressTestResult:
        """
        Execute all stress tests for *worker_id*.

        Parameters
        ----------
        worker_id : str
            Identifier of the worker under test.
        ping_fn : async callable () -> float
            Performs one round-trip to the worker; returns latency in seconds.
            Raises on failure.
        """
        cfg   = self.config
        start = time.monotonic()

        # ── 1. latency + jitter ───────────────────────────────────────────
        latencies: list[float] = []
        errors = 0

        for _ in range(cfg.latency_pings):
            try:
                lat = await ping_fn()
                latencies.append(lat)
            except Exception:
                errors += 1

        if not latencies:
            return self._failed_result(worker_id, "All latency pings failed.")

        avg_ms    = statistics.mean(latencies) * 1000
        p95_ms    = self._percentile(latencies, 95) * 1000
        jitter_ms = (statistics.stdev(latencies) * 1000) if len(latencies) > 1 else 0.0

        # ── 2. throughput ─────────────────────────────────────────────────
        t0        = time.monotonic()
        tp_errors = 0
        tp_ok     = 0
        for _ in range(cfg.throughput_messages):
            try:
                await ping_fn()
                tp_ok += 1
            except Exception:
                tp_errors += 1
        elapsed = time.monotonic() - t0
        rps     = tp_ok / max(elapsed, 1e-9)

        # ── 3. aggregate error rate ───────────────────────────────────────
        total_attempted = cfg.latency_pings + cfg.throughput_messages
        total_errors    = errors + tp_errors
        error_rate      = total_errors / total_attempted

        # ── 4. score standard sub-tests ───────────────────────────────────
        latency_score    = self._score_latency(avg_ms, p95_ms)
        throughput_score = self._score_throughput(rps)
        jitter_score     = self._score_jitter(jitter_ms)
        error_score      = self._score_error(error_rate)

        standard_score = (
            cfg.w_latency    * latency_score
            + cfg.w_throughput * throughput_score
            + cfg.w_jitter     * jitter_score
            + cfg.w_error      * error_score
        )
        standard_score = max(0.0, min(1.0, standard_score))

        # ── 5. run custom benchmarks ──────────────────────────────────────
        custom_scores:    dict[str, float] = {}
        custom_composite: float            = 0.0

        if cfg.custom_benchmarks:
            total_weight = sum(b.weight for b in cfg.custom_benchmarks)
            weighted_sum = 0.0
            for bench in cfg.custom_benchmarks:
                try:
                    score = await bench.fn(ping_fn)
                    score = max(0.0, min(1.0, float(score)))
                except Exception as exc:
                    score = 0.0
                    custom_scores[f"{bench.name}_error"] = str(exc)
                custom_scores[bench.name] = score
                weighted_sum += score * (bench.weight / max(total_weight, 1e-9))
            custom_composite = weighted_sum

        # ── 6. merge into final composite ─────────────────────────────────
        cw        = cfg.custom_weight if cfg.custom_benchmarks else 0.0
        composite = (1.0 - cw) * standard_score + cw * custom_composite
        composite = max(0.0, min(1.0, composite))
        passed    = composite >= cfg.pass_threshold

        return StressTestResult(
            worker_id        = worker_id,
            passed           = passed,
            composite_score  = composite,
            latency_avg_ms   = avg_ms,
            latency_p95_ms   = p95_ms,
            latency_score    = latency_score,
            throughput_rps   = rps,
            throughput_score = throughput_score,
            jitter_ms        = jitter_ms,
            jitter_score     = jitter_score,
            error_rate       = error_rate,
            error_score      = error_score,
            custom_scores    = custom_scores,
            custom_composite = custom_composite,
            duration_s       = time.monotonic() - start,
            details          = {
                "samples":          len(latencies),
                "latency_pings":    cfg.latency_pings,
                "throughput_msgs":  cfg.throughput_messages,
                "pass_threshold":   cfg.pass_threshold,
                "custom_weight":    cw,
                "standard_score":   round(standard_score, 4),
            },
        )

    # ── scoring helpers ───────────────────────────────────────────────────

    def _score_latency(self, avg_ms: float, p95_ms: float) -> float:
        cfg = self.config
        avg_score = max(0.0, 1.0 - avg_ms / cfg.latency_max_avg_ms)
        p95_score = max(0.0, 1.0 - p95_ms / cfg.latency_max_p95_ms)
        return (avg_score + p95_score) / 2

    def _score_throughput(self, rps: float) -> float:
        cfg = self.config
        return min(1.0, rps / (cfg.throughput_min_rps * 5))

    def _score_jitter(self, jitter_ms: float) -> float:
        return max(0.0, 1.0 - jitter_ms / 200.0)

    def _score_error(self, error_rate: float) -> float:
        cfg = self.config
        if error_rate > cfg.max_error_rate:
            return 0.0
        return 1.0 - error_rate / cfg.max_error_rate

    # ── static helpers ────────────────────────────────────────────────────

    @staticmethod
    def _percentile(data: list[float], pct: int) -> float:
        sorted_data = sorted(data)
        k  = (len(sorted_data) - 1) * pct / 100
        lo = int(k)
        hi = min(lo + 1, len(sorted_data) - 1)
        return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)

    @staticmethod
    def _failed_result(worker_id: str, reason: str) -> StressTestResult:
        return StressTestResult(
            worker_id        = worker_id,
            passed           = False,
            composite_score  = 0.0,
            latency_avg_ms   = 0.0,
            latency_p95_ms   = 0.0,
            latency_score    = 0.0,
            throughput_rps   = 0.0,
            throughput_score = 0.0,
            jitter_ms        = 0.0,
            jitter_score     = 0.0,
            error_rate       = 1.0,
            error_score      = 0.0,
            details          = {"reason": reason},
        )

