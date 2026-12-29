"""
tests/test_stress.py — Stress tester + custom benchmarks (FP32, GPU, CPU, Memory, Stability).
"""
from __future__ import annotations

import asyncio
import pytest

from zernode.stress import StressTester, StressTestConfig, CustomBenchmark
from zernode.benchmarks import (
    fp32_benchmark,
    gpu_benchmark,
    cpu_benchmark,
    memory_benchmark,
    stability_benchmark,
    _percentile,
)
from tests.fixtures import (
    make_fast_ping,
    make_slow_ping,
    make_flaky_ping,
    make_jittery_ping,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fast_config(**kwargs) -> StressTestConfig:
    """StressTestConfig with minimal iterations for fast unit tests."""
    defaults = dict(
        latency_pings=5,
        throughput_messages=5,
        pass_threshold=0.30,
    )
    defaults.update(kwargs)
    return StressTestConfig(**defaults)


# ---------------------------------------------------------------------------
# Standard (built-in) stress tests
# ---------------------------------------------------------------------------

class TestStandardStressTest:
    async def test_fast_worker_passes(self):
        tester = StressTester(fast_config())
        result = await tester.run("w-fast", make_fast_ping(0.001))
        assert result.passed
        assert result.composite_score > 0.5

    async def test_slow_worker_fails(self):
        tester = StressTester(fast_config(latency_max_avg_ms=10.0, pass_threshold=0.70))
        result = await tester.run("w-slow", make_slow_ping(0.5))
        assert not result.passed
        assert result.latency_score < 0.5

    async def test_flaky_worker_has_non_zero_error_rate(self):
        tester = StressTester(fast_config(latency_pings=20, throughput_messages=20))
        result = await tester.run("w-flaky", make_flaky_ping(fail_rate=0.5))
        assert result.error_rate > 0

    async def test_flaky_above_threshold_zero_error_score(self):
        tester = StressTester(fast_config(max_error_rate=0.05))
        result = await tester.run("w-flaky", make_flaky_ping(fail_rate=0.5))
        assert result.error_score == 0.0

    async def test_jittery_worker_lower_jitter_score(self):
        tester_stable  = StressTester(fast_config(latency_pings=20))
        tester_jittery = StressTester(fast_config(latency_pings=20))
        r_stable  = await tester_stable.run("stable",  make_fast_ping(0.001))
        r_jittery = await tester_jittery.run("jittery", make_jittery_ping(0.001, 0.05))
        assert r_stable.jitter_score >= r_jittery.jitter_score

    async def test_all_pings_fail_returns_failed_result(self):
        async def always_fail() -> float:
            raise RuntimeError("always fails")

        tester = StressTester(fast_config())
        result = await tester.run("w-dead", always_fail)
        assert not result.passed
        assert result.composite_score == 0.0
        assert "reason" in result.details

    async def test_result_to_dict_roundtrip(self):
        tester = StressTester(fast_config())
        result = await tester.run("w1", make_fast_ping())
        d = result.to_dict()
        assert d["worker_id"] == "w1"
        assert isinstance(d["composite_score"], float)
        assert isinstance(d["passed"], bool)

    async def test_score_is_clamped_to_0_1(self):
        tester = StressTester(fast_config())
        result = await tester.run("w1", make_fast_ping())
        assert 0.0 <= result.composite_score <= 1.0
        assert 0.0 <= result.latency_score   <= 1.0
        assert 0.0 <= result.throughput_score <= 1.0
        assert 0.0 <= result.jitter_score    <= 1.0
        assert 0.0 <= result.error_score     <= 1.0

    async def test_duration_is_positive(self):
        tester = StressTester(fast_config())
        result = await tester.run("w1", make_fast_ping())
        assert result.duration_s > 0

    @pytest.mark.parametrize("threshold", [0.0, 0.3, 0.5, 0.8, 1.0])
    async def test_threshold_respected(self, threshold):
        tester = StressTester(fast_config(pass_threshold=threshold))
        result = await tester.run("w1", make_fast_ping(0.001))
        assert result.passed == (result.composite_score >= threshold)


# ---------------------------------------------------------------------------
# Custom benchmark: framework
# ---------------------------------------------------------------------------

class TestCustomBenchmarkFramework:
    async def test_custom_benchmark_score_appears_in_result(self):
        bench = CustomBenchmark(
            name="always_perfect",
            fn=lambda _ping: asyncio.coroutine(lambda: 1.0)(),
            weight=1.0,
        )
        # simpler lambda that works in async
        async def perfect_fn(ping_fn) -> float:
            return 1.0

        bench = CustomBenchmark(name="always_perfect", fn=perfect_fn, weight=1.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=0.5)
        result = await StressTester(cfg).run("w1", make_fast_ping())
        assert "always_perfect" in result.custom_scores
        assert result.custom_scores["always_perfect"] == pytest.approx(1.0, abs=0.01)

    async def test_custom_benchmark_zero_weight_does_not_change_score(self):
        """custom_weight=0.0 → custom benchmark is informational only."""
        async def zero_score(ping_fn) -> float:
            return 0.0

        bench = CustomBenchmark(name="zero", fn=zero_score, weight=1.0)
        cfg_without = fast_config()
        cfg_with    = fast_config(custom_benchmarks=[bench], custom_weight=0.0)

        ping = make_fast_ping()
        r_without = await StressTester(cfg_without).run("w1", ping)
        r_with    = await StressTester(cfg_with).run("w1", ping)

        assert r_with.composite_score == pytest.approx(r_without.composite_score, abs=0.05)

    async def test_perfect_custom_benchmark_raises_score(self):
        async def perfect(ping_fn) -> float:
            return 1.0

        bench = CustomBenchmark(name="perfect", fn=perfect, weight=1.0)
        cfg   = fast_config(custom_benchmarks=[bench], custom_weight=0.5)
        result = await StressTester(cfg).run("w1", make_fast_ping())
        assert result.composite_score >= 0.5

    async def test_failing_custom_benchmark_lowers_score(self):
        async def zero(ping_fn) -> float:
            return 0.0

        bench  = CustomBenchmark(name="zero", fn=zero, weight=1.0)
        cfg_no = fast_config()
        cfg_cb = fast_config(custom_benchmarks=[bench], custom_weight=0.8)

        ping = make_fast_ping(0.001)
        r_no = await StressTester(cfg_no).run("w1", ping)
        r_cb = await StressTester(cfg_cb).run("w1", ping)

        assert r_cb.composite_score < r_no.composite_score

    async def test_exception_in_custom_benchmark_scores_zero(self):
        async def crash(ping_fn) -> float:
            raise RuntimeError("benchmark crashed")

        bench  = CustomBenchmark(name="crash", fn=crash, weight=1.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=0.5)
        result = await StressTester(cfg).run("w1", make_fast_ping())
        assert result.custom_scores.get("crash", -1) == 0.0

    async def test_multiple_custom_benchmarks_weighted_avg(self):
        async def score_1(ping_fn) -> float: return 1.0
        async def score_0(ping_fn) -> float: return 0.0

        benches = [
            CustomBenchmark(name="perfect", fn=score_1, weight=1.0),
            CustomBenchmark(name="zero",    fn=score_0, weight=1.0),
        ]
        cfg    = fast_config(custom_benchmarks=benches, custom_weight=1.0)
        result = await StressTester(cfg).run("w1", make_fast_ping())
        # equal weights → avg = 0.5
        assert result.custom_composite == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------------------
# FP32 Benchmark
# ---------------------------------------------------------------------------

class TestFP32Benchmark:
    async def test_fast_worker_scores_high(self):
        bench  = fp32_benchmark(iterations=10, target_latency_ms=5.0, max_latency_ms=200.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-fp32-fast", make_fast_ping(0.001))
        assert result.custom_scores["fp32"] > 0.7

    async def test_slow_worker_scores_low(self):
        bench  = fp32_benchmark(iterations=5, target_latency_ms=1.0, max_latency_ms=20.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-fp32-slow", make_slow_ping(0.5))
        # latency_score must be 0 (500ms >> 20ms max), even if jitter/error are perfect
        fp32_score = result.custom_scores["fp32"]
        # lat_score = 0.0, jitter_score = 1.0, error_score = 1.0 → fp32 = 2/3 ≈ 0.67
        # What matters is that latency dominates: lat_score = 0
        # Verify via reconstructed lat component
        avg_ms = result.latency_avg_ms   # standard result, not fp32's
        # Check composite fp32 score: at most 2/3 (latency fails, rest perfect)
        assert fp32_score <= 2.0 / 3.0 + 0.05   # within 5 % of theoretical max when lat=0

    async def test_jittery_worker_scores_lower_than_stable(self):
        bench = fp32_benchmark(iterations=15, jitter_penalty_ms=5.0)
        cfg   = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        r_stable  = await StressTester(cfg).run("stable",  make_fast_ping(0.001))
        r_jittery = await StressTester(cfg).run("jittery", make_jittery_ping(0.001, 0.02))
        assert r_stable.custom_scores["fp32"] >= r_jittery.custom_scores["fp32"]

    async def test_score_is_in_0_1(self):
        bench  = fp32_benchmark(iterations=10)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        for ping in [make_fast_ping(), make_slow_ping(0.3), make_flaky_ping()]:
            result = await StressTester(cfg).run("w", ping)
            sc = result.custom_scores["fp32"]
            assert 0.0 <= sc <= 1.0

    async def test_description_is_set(self):
        bench = fp32_benchmark()
        assert "fp32" in bench.description.lower() or "fp32" in bench.name

    async def test_all_pings_failing_returns_zero(self):
        async def always_fail() -> float:
            raise RuntimeError("always fails")

        bench = fp32_benchmark(iterations=3)
        assert await bench.fn(always_fail) == 0.0

    def test_percentile_helper(self):
        assert _percentile([], 95) == 0.0
        assert _percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)

    async def test_combined_with_gpu_benchmark(self):
        """FP32 + GPU together: both scores appear, composite blends them."""
        benches = [fp32_benchmark(iterations=5), gpu_benchmark(concurrency=4, waves=3)]
        cfg     = fast_config(custom_benchmarks=benches, custom_weight=0.4)
        result  = await StressTester(cfg).run("w1", make_fast_ping(0.001))
        assert "fp32" in result.custom_scores
        assert "gpu"  in result.custom_scores
        assert 0.0 <= result.composite_score <= 1.0


# ---------------------------------------------------------------------------
# GPU Benchmark
# ---------------------------------------------------------------------------

class TestGPUBenchmark:
    async def test_fast_worker_scores_high(self):
        bench  = gpu_benchmark(concurrency=4, waves=3, target_rps=10.0, min_rps=1.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-gpu-fast", make_fast_ping(0.001))
        assert result.custom_scores["gpu"] > 0.5

    async def test_slow_worker_scores_low(self):
        bench  = gpu_benchmark(concurrency=4, waves=3, target_rps=200.0, min_rps=20.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-gpu-slow", make_slow_ping(0.5))
        assert result.custom_scores["gpu"] < 0.5

    async def test_flaky_worker_penalised(self):
        bench     = gpu_benchmark(concurrency=8, waves=3, max_error_rate=0.01)
        cfg       = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        r_clean   = await StressTester(cfg).run("clean",  make_fast_ping(0.001))
        r_flaky   = await StressTester(cfg).run("flaky",  make_flaky_ping(fail_rate=0.3))
        assert r_clean.custom_scores["gpu"] > r_flaky.custom_scores["gpu"]

    async def test_mid_throughput_scores_between_zero_and_one(self, monkeypatch):
        import zernode.benchmarks as benchmarks_module
        times = iter([0.0, 0.5])
        monkeypatch.setattr(
            benchmarks_module.time, "monotonic", lambda: next(times, 0.5)
        )

        async def ping() -> float:
            return 0.001

        bench = gpu_benchmark(concurrency=1, waves=1, target_rps=10.0, min_rps=1.0)
        score = await bench.fn(ping)
        assert 0.0 < score < 1.0

    async def test_parallelism_faster_than_sequential(self):
        """
        GPU benchmark (concurrent) should finish in less wall-clock time
        than running the same total pings sequentially.
        """
        import time
        bench = gpu_benchmark(concurrency=8, waves=5, target_rps=10.0)

        t0 = time.monotonic()
        ping = make_fast_ping(0.01)
        await bench.fn(ping)
        parallel_s = time.monotonic() - t0

        t1 = time.monotonic()
        for _ in range(8 * 5):
            await ping()
        sequential_s = time.monotonic() - t1

        assert parallel_s < sequential_s * 0.9   # at least 10 % faster


# ---------------------------------------------------------------------------
# CPU Benchmark
# ---------------------------------------------------------------------------

class TestCPUBenchmark:
    async def test_fast_worker_scores_high(self):
        bench  = cpu_benchmark(duration_s=0.1, target_rps=50.0, min_rps=5.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-cpu-fast", make_fast_ping(0.001))
        assert result.custom_scores["cpu"] > 0.5

    async def test_very_slow_worker_scores_zero(self):
        bench  = cpu_benchmark(duration_s=0.1, target_rps=1000.0, min_rps=500.0)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-cpu-slow", make_slow_ping(0.5))
        assert result.custom_scores["cpu"] == 0.0

    async def test_score_in_range(self):
        bench  = cpu_benchmark(duration_s=0.1)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w1", make_fast_ping(0.005))
        assert 0.0 <= result.custom_scores["cpu"] <= 1.0

    async def test_all_pings_failing_scores_zero(self):
        async def always_fail() -> float:
            raise RuntimeError("always fails")

        bench = cpu_benchmark(duration_s=0.01)
        assert await bench.fn(always_fail) == 0.0


# ---------------------------------------------------------------------------
# Memory Benchmark
# ---------------------------------------------------------------------------

class TestMemoryBenchmark:
    @staticmethod
    def _constant_ping(latency_s: float):
        async def ping() -> float:
            return latency_s
        return ping

    @staticmethod
    def _step_ping(fast_calls: int, fast_s: float, slow_s: float, fail_at: int | None = None):
        calls = 0

        async def ping() -> float:
            nonlocal calls
            index = calls
            calls += 1
            if fail_at is not None and index == fail_at:
                raise RuntimeError("simulated ping error")
            return fast_s if index < fast_calls else slow_s
        return ping

    async def test_stable_worker_scores_high(self):
        bench  = memory_benchmark(small_iterations=10, medium_iterations=5, large_iterations=3)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-mem-stable", make_fast_ping(0.001))
        # constant latency has ratio 1.0 and no errors
        assert result.custom_scores["memory"] == pytest.approx(1.0, abs=1e-6)

    async def test_constant_latency_has_no_degradation(self):
        bench = memory_benchmark(small_iterations=10, medium_iterations=10, large_iterations=10)
        score = await bench.fn(self._constant_ping(0.01))
        assert score == pytest.approx(1.0, abs=1e-6)

    async def test_degrading_worker_scores_lower_than_stable(self):
        bench = memory_benchmark(
            small_iterations=10, medium_iterations=10, large_iterations=10,
            degradation_limit=3.0,
        )
        stable_ping    = self._constant_ping(0.001)
        degrading_ping = self._step_ping(fast_calls=20, fast_s=0.001, slow_s=0.005)
        stable_score    = await bench.fn(stable_ping)
        degrading_score = await bench.fn(degrading_ping)
        # 5x slower last tier exceeds degradation_limit=3.0 → score 0.0
        assert degrading_score == 0.0
        assert degrading_score < stable_score

    async def test_partial_degradation_scales_linearly(self):
        bench = memory_benchmark(
            small_iterations=10, medium_iterations=10, large_iterations=10,
            degradation_limit=4.0,
        )
        ping = self._step_ping(fast_calls=20, fast_s=0.001, slow_s=0.002)
        # rps ratio = 2.0 → 1 - (2 - 1) / (4 - 1) = 2/3
        score = await bench.fn(ping)
        assert score == pytest.approx(2.0 / 3.0, abs=1e-6)

    async def test_errors_reduce_score(self):
        bench = memory_benchmark(
            small_iterations=10, medium_iterations=10, large_iterations=10,
            max_error_rate=0.05,
        )
        ping = self._step_ping(
            fast_calls=30, fast_s=0.001, slow_s=0.001, fail_at=15,
        )
        # one error in 30 attempts → error_factor = 1 - (1/30)/0.05 = 1/3
        score = await bench.fn(ping)
        assert score == pytest.approx(1.0 / 3.0, abs=1e-4)

    async def test_all_pings_failing_scores_zero(self):
        async def always_fail() -> float:
            raise RuntimeError("always fails")

        bench = memory_benchmark(small_iterations=5, medium_iterations=5, large_iterations=5)
        assert await bench.fn(always_fail) == 0.0

    async def test_empty_last_tier_scores_zero(self):
        bench = memory_benchmark(small_iterations=5, medium_iterations=5, large_iterations=5)
        calls = 0

        async def fail_last_tier() -> float:
            nonlocal calls
            calls += 1
            if calls > 10:
                raise RuntimeError("last tier fails")
            return 0.001

        assert await bench.fn(fail_last_tier) == 0.0

    async def test_zero_iteration_config_scores_zero(self):
        async def ping() -> float:
            return 0.001

        bench = memory_benchmark(small_iterations=0, medium_iterations=5, large_iterations=5)
        assert await bench.fn(ping) == 0.0

    async def test_score_in_range(self):
        bench  = memory_benchmark(small_iterations=5, medium_iterations=3, large_iterations=2)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        for ping in [make_fast_ping(), make_slow_ping(0.05)]:
            result = await StressTester(cfg).run("w1", ping)
            sc = result.custom_scores["memory"]
            assert 0.0 <= sc <= 1.0

    async def test_zero_max_error_rate_paths(self):
        clean_bench = memory_benchmark(
            small_iterations=2, medium_iterations=2, large_iterations=2,
            max_error_rate=0.0,
        )
        assert await clean_bench.fn(self._constant_ping(0.001)) == pytest.approx(1.0)

        failing_ping = self._step_ping(
            fast_calls=6, fast_s=0.001, slow_s=0.001, fail_at=2,
        )
        assert await clean_bench.fn(failing_ping) == 0.0

    async def test_error_rate_above_limit_scores_zero(self):
        bench = memory_benchmark(
            small_iterations=2, medium_iterations=2, large_iterations=2,
            max_error_rate=0.05,
        )
        ping = self._step_ping(
            fast_calls=6, fast_s=0.001, slow_s=0.001, fail_at=2,
        )
        # one error in six attempts → error_rate 16.7% > max_error_rate 5%
        assert await bench.fn(ping) == 0.0


# ---------------------------------------------------------------------------
# Stability Benchmark
# ---------------------------------------------------------------------------

class TestStabilityBenchmark:
    async def test_stable_worker_scores_near_1(self):
        bench  = stability_benchmark(duration_s=0.2, spike_ms=100.0, max_spike_frac=0.05)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w-stable", make_fast_ping(0.001))
        assert result.custom_scores["stability"] > 0.8

    async def test_jittery_worker_penalised(self):
        bench    = stability_benchmark(duration_s=0.3, spike_ms=10.0, max_spike_frac=0.05)
        cfg      = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        r_stable = await StressTester(cfg).run("stable",  make_fast_ping(0.001))
        r_jitter = await StressTester(cfg).run("jittery", make_jittery_ping(0.001, 0.02))
        assert r_stable.custom_scores["stability"] >= r_jitter.custom_scores["stability"]

    async def test_score_in_range(self):
        bench  = stability_benchmark(duration_s=0.1)
        cfg    = fast_config(custom_benchmarks=[bench], custom_weight=1.0)
        result = await StressTester(cfg).run("w1", make_fast_ping())
        assert 0.0 <= result.custom_scores["stability"] <= 1.0

    async def test_zero_duration_returns_zero(self):
        bench = stability_benchmark(duration_s=0.0)
        assert await bench.fn(make_fast_ping()) == 0.0


# ---------------------------------------------------------------------------
# Combined: FP32 + GPU ("full AI workload profile")
# ---------------------------------------------------------------------------

class TestAIWorkloadProfile:
    """
    Simulate a realistic AI worker that should handle both FP32 compute
    (sequential low-latency) and GPU-style parallel bursts.
    """

    async def test_ai_worker_passes_combined_benchmark(self):
        benches = [
            fp32_benchmark(iterations=10, target_latency_ms=10.0, max_latency_ms=200.0),
            gpu_benchmark(concurrency=4,  waves=4, target_rps=20.0, min_rps=2.0),
            stability_benchmark(duration_s=0.2, spike_ms=100.0),
        ]
        cfg = StressTestConfig(
            latency_pings       = 5,
            throughput_messages = 5,
            custom_benchmarks   = benches,
            custom_weight       = 0.40,   # 40 % from custom, 60 % from standard
            pass_threshold      = 0.40,
        )
        result = await StressTester(cfg).run("ai-worker", make_fast_ping(0.002))

        print("\n[AI Workload Profile]")
        for name, sc in result.custom_scores.items():
            print(f"  {name:12s}: {sc:.4f}")
        print(f"  standard    : {result.details.get('standard_score', '?')}")
        print(f"  custom_comp : {result.custom_composite:.4f}")
        print(f"  COMPOSITE   : {result.composite_score:.4f}  passed={result.passed}")

        assert result.passed
        assert "fp32"      in result.custom_scores
        assert "gpu"       in result.custom_scores
        assert "stability" in result.custom_scores

    async def test_ai_worker_fails_with_slow_ping(self):
        benches = [
            fp32_benchmark(iterations=5,  target_latency_ms=1.0,  max_latency_ms=10.0),
            gpu_benchmark(concurrency=4,  waves=3,  target_rps=500.0, min_rps=100.0),
        ]
        cfg = StressTestConfig(
            latency_pings       = 5,
            throughput_messages = 5,
            latency_max_avg_ms  = 5.0,
            custom_benchmarks   = benches,
            custom_weight       = 0.50,
            pass_threshold      = 0.70,
        )
        result = await StressTester(cfg).run("slow-ai", make_slow_ping(0.5))
        assert not result.passed

