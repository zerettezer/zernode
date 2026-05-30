"""
zernode.benchmarks — Ready-made custom stress-test benchmarks.

Each factory function returns a :class:`~zernode.stress.CustomBenchmark`
that can be plugged into :class:`~zernode.stress.StressTestConfig`.

Available benchmarks
--------------------
fp32_benchmark()    — Simulates FP32 (single-precision float) compute workload:
                      sustained low-latency sequential throughput.
gpu_benchmark()     — Simulates GPU-style parallelism: concurrent ping waves.
cpu_benchmark()     — Sustained maximum sequential throughput under CPU pressure.
memory_benchmark()  — Payload-size sensitivity: measures throughput at different
                      payload sizes (small / medium / large).
stability_benchmark()— Long-duration stability: runs pings for a fixed window
                       and penalises any spikes.

Usage
-----
::
    from zernode.stress import StressTestConfig
    from zernode.benchmarks import fp32_benchmark, gpu_benchmark

    config = StressTestConfig(
        custom_benchmarks=[
            fp32_benchmark(target_latency_ms=2.0),
            gpu_benchmark(concurrency=16),
        ],
        custom_weight=0.40,   # 40 % of the final score comes from these
    )
"""

from __future__ import annotations

import asyncio
import statistics
import time
from typing import Awaitable, Callable

from .stress import CustomBenchmark, PingCallable


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _collect_latencies(
    ping_fn: PingCallable,
    n: int,
) -> tuple[list[float], int]:
    """Run *n* sequential pings; return (latencies, error_count)."""
    latencies: list[float] = []
    errors = 0
    for _ in range(n):
        try:
            latencies.append(await ping_fn())
        except Exception:
            errors += 1
    return latencies, errors


async def _concurrent_wave(
    ping_fn: PingCallable,
    concurrency: int,
) -> tuple[list[float], int]:
    """Run *concurrency* pings concurrently; return (latencies, error_count)."""
    results = await asyncio.gather(
        *[ping_fn() for _ in range(concurrency)],
        return_exceptions=True,
    )
    latencies = [r for r in results if isinstance(r, float)]
    errors    = sum(1 for r in results if isinstance(r, Exception))
    return latencies, errors


def _percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    s = sorted(data)
    k  = (len(s) - 1) * pct / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# FP32 Benchmark
# ---------------------------------------------------------------------------

def fp32_benchmark(
    iterations:        int   = 80,
    target_latency_ms: float = 5.0,
    max_latency_ms:    float = 200.0,
    jitter_penalty_ms: float = 10.0,
) -> CustomBenchmark:
    """
    FP32 (single-precision float) compute benchmark.

    Models a worker that performs FP32 matrix-multiply-style tasks: we care
    about **sustained low latency** and **low jitter** (both critical for
    vectorised numerical workloads).

    Scoring
    -------
    * latency_score  — 1.0 when avg ≤ target_latency_ms, decays to 0 at max.
    * jitter_score   — 1.0 at 0 ms jitter, decays to 0 at jitter_penalty_ms.
    * error_score    — 1.0 with no errors, 0.0 if any error.
    * composite      — mean of the three components.

    Parameters
    ----------
    iterations : int
        Number of sequential pings (default 80).
    target_latency_ms : float
        Latency threshold for a perfect score (default 5 ms).
    max_latency_ms : float
        Latency at which the score hits 0 (default 200 ms).
    jitter_penalty_ms : float
        Jitter (std-dev) at which the jitter score hits 0 (default 10 ms).
    """
    async def _fn(ping_fn: PingCallable) -> float:
        lats, errors = await _collect_latencies(ping_fn, iterations)
        if not lats:
            return 0.0

        avg_ms    = statistics.mean(lats) * 1000
        jitter_ms = (statistics.stdev(lats) * 1000) if len(lats) > 1 else 0.0

        # latency score: perfect at target, zero at max
        lat_score = max(0.0, (max_latency_ms - avg_ms) / (max_latency_ms - target_latency_ms))
        lat_score = min(1.0, lat_score)

        # jitter score: perfect at 0, zero at jitter_penalty_ms
        jitter_score = max(0.0, 1.0 - jitter_ms / jitter_penalty_ms)

        # error score: any error → 0
        error_score = 1.0 if errors == 0 else max(0.0, 1.0 - errors / iterations)

        return (lat_score + jitter_score + error_score) / 3

    return CustomBenchmark(
        name        = "fp32",
        fn          = _fn,
        weight      = 1.0,
        description = (
            f"FP32 compute benchmark: {iterations} sequential pings, "
            f"target_latency={target_latency_ms}ms, jitter_penalty={jitter_penalty_ms}ms"
        ),
    )


# ---------------------------------------------------------------------------
# GPU Benchmark
# ---------------------------------------------------------------------------

def gpu_benchmark(
    concurrency:       int   = 16,
    waves:             int   = 8,
    target_rps:        float = 200.0,
    min_rps:           float = 20.0,
    max_error_rate:    float = 0.02,
) -> CustomBenchmark:
    """
    GPU-style parallel throughput benchmark.

    Real GPU workloads dispatch **many threads simultaneously**.  This
    benchmark measures how well the worker handles *concurrent* requests by
    sending ``concurrency`` pings in parallel per wave, for ``waves`` waves.

    Scoring
    -------
    * throughput_score — 0.0 at min_rps, 1.0 at target_rps (linear clamp).
    * error_score      — 1.0 at 0 % errors, 0.0 when error_rate > max_error_rate.
    * composite        — weighted mean (2:1 throughput:error).

    Parameters
    ----------
    concurrency : int
        Number of concurrent pings per wave (default 16, simulates GPU threads).
    waves : int
        Number of parallel waves to run (default 8).
    target_rps : float
        Requests/second for a perfect throughput score (default 200).
    min_rps : float
        Requests/second below which the throughput score is 0 (default 20).
    max_error_rate : float
        Error fraction above which the error score is 0 (default 2 %).
    """
    async def _fn(ping_fn: PingCallable) -> float:
        all_lats: list[float] = []
        total_errors = 0
        t0 = time.monotonic()

        for _ in range(waves):
            lats, errs = await _concurrent_wave(ping_fn, concurrency)
            all_lats.extend(lats)
            total_errors += errs

        elapsed       = time.monotonic() - t0
        total_requests = concurrency * waves
        rps           = len(all_lats) / max(elapsed, 1e-9)
        error_rate    = total_errors / max(total_requests, 1)

        # throughput score
        if rps >= target_rps:
            tp_score = 1.0
        elif rps <= min_rps:
            tp_score = 0.0
        else:
            tp_score = (rps - min_rps) / (target_rps - min_rps)

        # error score
        if error_rate >= max_error_rate:
            err_score = 0.0
        else:
            err_score = 1.0 - error_rate / max_error_rate

        return (2 * tp_score + err_score) / 3

    return CustomBenchmark(
        name        = "gpu",
        fn          = _fn,
        weight      = 1.0,
        description = (
            f"GPU parallelism benchmark: {waves} waves × {concurrency} concurrent pings, "
            f"target_rps={target_rps}"
        ),
    )


# ---------------------------------------------------------------------------
# CPU Benchmark
# ---------------------------------------------------------------------------

def cpu_benchmark(
    duration_s:     float = 1.0,
    target_rps:     float = 500.0,
    min_rps:        float = 50.0,
) -> CustomBenchmark:
    """
    CPU sustained throughput benchmark.

    Fires as many sequential pings as possible in *duration_s* seconds and
    scores based on measured RPS.  Models CPU-bound tasks where raw
    sequential throughput matters.

    Parameters
    ----------
    duration_s : float
        How long to fire pings (default 1.0 s).
    target_rps : float
        RPS for a perfect score (default 500).
    min_rps : float
        RPS below which score is 0 (default 50).
    """
    async def _fn(ping_fn: PingCallable) -> float:
        count  = 0
        errors = 0
        t0     = time.monotonic()

        while time.monotonic() - t0 < duration_s:
            try:
                await ping_fn()
                count += 1
            except Exception:
                errors += 1

        elapsed = time.monotonic() - t0
        rps     = count / max(elapsed, 1e-9)

        if rps >= target_rps:
            return 1.0
        if rps <= min_rps:
            return 0.0
        return (rps - min_rps) / (target_rps - min_rps)

    return CustomBenchmark(
        name        = "cpu",
        fn          = _fn,
        weight      = 1.0,
        description = (
            f"CPU throughput benchmark: {duration_s}s window, target_rps={target_rps}"
        ),
    )


# ---------------------------------------------------------------------------
# Memory / payload-size Benchmark
# ---------------------------------------------------------------------------

def memory_benchmark(
    small_iterations:  int = 30,
    medium_iterations: int = 20,
    large_iterations:  int = 10,
    degradation_limit: float = 3.0,
) -> CustomBenchmark:
    """
    Payload-sensitivity / memory benchmark.

    Runs pings in three consecutive batches: small, medium, large (simulated
    by rapid sequential bursts).  Measures how much throughput **degrades**
    as "payload size" increases.  A worker with large memory or fast I/O
    shows minimal degradation.

    This benchmark uses the ping_fn directly (no actual large payloads are
    sent — the degradation is simulated by the ratio of batch RPS between
    tiers, which is correlated with event-loop back-pressure).

    Scoring
    -------
    degradation_ratio = rps_small / rps_large
    score = 1.0 if ratio ≤ 1.0 (no degradation)
    score = 0.0 if ratio ≥ degradation_limit

    Parameters
    ----------
    small_iterations / medium_iterations / large_iterations : int
        Number of pings per tier.
    degradation_limit : float
        RPS ratio at which score = 0 (default 3.0).
    """
    async def _fn(ping_fn: PingCallable) -> float:
        scores = []

        for n in (small_iterations, medium_iterations, large_iterations):
            t0 = time.monotonic()
            ok = 0
            for _ in range(n):
                try:
                    await ping_fn()
                    ok += 1
                except Exception:
                    pass
            elapsed = time.monotonic() - t0
            scores.append(ok / max(elapsed, 1e-9))

        if len(scores) < 2 or scores[0] == 0:
            return 0.0

        rps_first = scores[0]
        rps_last  = scores[-1]

        # degradation ratio: how many times faster the first tier is vs the last
        ratio = rps_first / max(rps_last, 1e-9)
        if ratio <= 1.0:
            return 1.0
        if ratio >= degradation_limit:
            return 0.0
        return 1.0 - (ratio - 1.0) / (degradation_limit - 1.0)

    return CustomBenchmark(
        name        = "memory",
        fn          = _fn,
        weight      = 1.0,
        description = (
            f"Memory/payload benchmark: small={small_iterations}, "
            f"medium={medium_iterations}, large={large_iterations} iterations"
        ),
    )


# ---------------------------------------------------------------------------
# Stability Benchmark
# ---------------------------------------------------------------------------

def stability_benchmark(
    duration_s:    float = 2.0,
    spike_ms:      float = 50.0,
    max_spike_frac: float = 0.05,
) -> CustomBenchmark:
    """
    Long-window stability benchmark.

    Fires pings for *duration_s* seconds and measures what fraction exceed
    *spike_ms*.  A stable worker with predictable latency scores 1.0.

    Parameters
    ----------
    duration_s : float
        Test window (default 2.0 s).
    spike_ms : float
        Latency (ms) considered a spike (default 50 ms).
    max_spike_frac : float
        Fraction of spikes above which score = 0 (default 5 %).
    """
    async def _fn(ping_fn: PingCallable) -> float:
        latencies: list[float] = []
        t0 = time.monotonic()

        while time.monotonic() - t0 < duration_s:
            try:
                latencies.append(await ping_fn())
            except Exception:
                latencies.append(spike_ms / 1000 * 10)  # count errors as big spike

        if not latencies:
            return 0.0

        spikes     = sum(1 for l in latencies if l * 1000 > spike_ms)
        spike_frac = spikes / len(latencies)

        if spike_frac >= max_spike_frac:
            return 0.0
        return 1.0 - spike_frac / max_spike_frac

    return CustomBenchmark(
        name        = "stability",
        fn          = _fn,
        weight      = 1.0,
        description = (
            f"Stability benchmark: {duration_s}s window, spike>{spike_ms}ms, "
            f"max_spike_frac={max_spike_frac*100:.0f}%"
        ),
    )

