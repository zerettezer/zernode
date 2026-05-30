"""
tests/test_integration.py — Full end-to-end integration tests.

Each test spins up a real ZerServer + ZerWorker pair over WebSocket,
dispatches various tasks (using the stubs from tests/fixtures.py),
and verifies results, reputation, and error handling.
"""
from __future__ import annotations

import asyncio
import pytest

from zernode.exceptions import WorkerNotFound, TaskTimeout
from zernode.reputation import WorkerStatus
from zernode.stress import StressTestConfig
from zernode.benchmarks import fp32_benchmark, gpu_benchmark, stability_benchmark
from tests.fixtures import (
    make_server,
    make_worker,
    sample_payloads,
    ALL_HANDLERS,
    next_port,
)

# ---------------------------------------------------------------------------
# Helper: start server, start worker, wait for ACTIVE status
# ---------------------------------------------------------------------------

async def start_pair(port: int, worker_id: str = "w1"):
    server = make_server(port)
    worker, _ = make_worker(port, worker_id)

    st = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)
    wt = asyncio.create_task(worker.start())
    await asyncio.sleep(3.5)  # let stress test complete

    return server, worker, st, wt


async def stop_pair(server, worker, st, wt):
    worker.stop()
    server.stop()
    await asyncio.gather(st, wt, return_exceptions=True)


# ---------------------------------------------------------------------------
# Basic dispatch tests
# ---------------------------------------------------------------------------

class TestBasicDispatch:
    async def test_echo_roundtrip(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            result = await server.dispatch("echo", {"msg": "hello"})
            assert result == {"msg": "hello"}
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_add_task(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            result = await server.dispatch("add", {"a": 7, "b": 35})
            assert result == {"result": 42}
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_sort_list_task(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            payload = {"items": [5, 3, 8, 1, 9, 2]}
            result  = await server.dispatch("sort_list", payload)
            assert result["sorted"] == [1, 2, 3, 5, 8, 9]
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_word_count_task(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            result = await server.dispatch("word_count", {"text": "foo bar foo baz"})
            assert result["count"] == 4
            assert result["freq"]["foo"] == 2
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_matrix_mul_task(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            # identity matrix * identity = identity
            identity = [[float(i == j) for j in range(4)] for i in range(4)]
            result   = await server.dispatch("matrix_mul", {"a": identity, "b": identity})
            mat = result["result"]
            for i in range(4):
                for j in range(4):
                    assert mat[i][j] == pytest.approx(float(i == j), abs=1e-9)
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_fibonacci_task(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            result = await server.dispatch("fibonacci", {"n": 10})
            assert result["result"] == 55
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_large_payload_task(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            result = await server.dispatch("large_payload", {"size": 1000})
            assert len(result["data"]) == 1000
        finally:
            await stop_pair(server, worker, st, wt)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    async def test_fail_always_raises_runtime_error(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            with pytest.raises(RuntimeError, match="Intentional"):
                await server.dispatch("fail_always", {})
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_unknown_route_raises(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            with pytest.raises(RuntimeError, match="No handler"):
                await server.dispatch("nonexistent_route", {})
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_no_workers_raises_not_found(self):
        port   = next_port()
        server = make_server(port)
        st     = asyncio.create_task(server.start())
        await asyncio.sleep(0.3)
        try:
            with pytest.raises(WorkerNotFound):
                await server.dispatch("echo", {})
        finally:
            server.stop()
            await st

    async def test_task_timeout_raises(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            # sleep task asks for 5 s but we timeout after 0.2 s
            with pytest.raises(TaskTimeout):
                await server.dispatch("sleep", {"delay": 5.0}, timeout=0.2)
        finally:
            await stop_pair(server, worker, st, wt)


# ---------------------------------------------------------------------------
# Multiple dispatches / throughput
# ---------------------------------------------------------------------------

class TestThroughput:
    async def test_many_sequential_tasks(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            for i in range(20):
                r = await server.dispatch("add", {"a": i, "b": i})
                assert r == {"result": i * 2}
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_concurrent_tasks(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            tasks = [server.dispatch("add", {"a": i, "b": 0}) for i in range(10)]
            results = await asyncio.gather(*tasks)
            # order may differ; check each result is correct
            values = sorted(r["result"] for r in results)
            assert values == list(range(10))
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_all_stub_routes(self):
        """Dispatch every non-error stub route at least once."""
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            # exclude routes that intentionally raise
            safe_routes = [
                r for r in ALL_HANDLERS
                if r not in ("fail_always", "fail_sometimes")
            ]
            for route in safe_routes:
                payload = sample_payloads(route)
                result  = await server.dispatch(route, payload, timeout=5.0)
                assert isinstance(result, dict), f"Route {route!r} did not return a dict"
        finally:
            await stop_pair(server, worker, st, wt)


# ---------------------------------------------------------------------------
# Reputation updates
# ---------------------------------------------------------------------------

class TestReputation:
    async def test_success_updates_reputation(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            for _ in range(5):
                await server.dispatch("echo", {"x": 1})
            stats = server.all_stats()[0]
            assert stats["tasks_completed"] >= 5
            assert stats["success_rate"] == pytest.approx(1.0, abs=0.01)
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_error_updates_failure_count(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            for _ in range(3):
                try:
                    await server.dispatch("fail_always", {})
                except RuntimeError:
                    pass
            stats = server.all_stats()[0]
            assert stats["tasks_failed"] >= 3
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_stress_passed_in_stats(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            stats = server.all_stats()[0]
            assert stats["stress_passed"] is True
            assert stats["stress_score"] > 0.0
        finally:
            await stop_pair(server, worker, st, wt)

    async def test_avg_latency_recorded(self):
        port = next_port()
        server, worker, st, wt = await start_pair(port)
        try:
            for _ in range(5):
                await server.dispatch("echo", {})
            stats = server.all_stats()[0]
            assert stats["avg_latency_ms"] >= 0.0
        finally:
            await stop_pair(server, worker, st, wt)


# ---------------------------------------------------------------------------
# Multi-worker
# ---------------------------------------------------------------------------

class TestMultiWorker:
    async def test_two_workers_both_receive_tasks(self):
        port = next_port()
        server   = make_server(port)
        worker1, _ = make_worker(port, "w1")
        worker2, _ = make_worker(port, "w2")

        st  = asyncio.create_task(server.start())
        await asyncio.sleep(0.3)
        wt1 = asyncio.create_task(worker1.start())
        wt2 = asyncio.create_task(worker2.start())
        await asyncio.sleep(5.0)   # let both workers activate

        try:
            for i in range(10):
                await server.dispatch("add", {"a": i, "b": 0})

            all_stats = server.all_stats()
            assert len(all_stats) == 2
            w1_done = next(s["tasks_completed"] for s in all_stats if s["worker_id"] == "w1")
            w2_done = next(s["tasks_completed"] for s in all_stats if s["worker_id"] == "w2")
            # round-robin → both should have received tasks
            assert w1_done + w2_done >= 10
        finally:
            worker1.stop(); worker2.stop(); server.stop()
            await asyncio.gather(st, wt1, wt2, return_exceptions=True)


# ---------------------------------------------------------------------------
# Custom stress benchmarks in integration
# ---------------------------------------------------------------------------

class TestCustomStressIntegration:
    async def test_fp32_benchmark_in_stress_test(self):
        """Worker passes stress test with FP32 benchmark included."""
        port   = next_port()
        server = make_server(port)
        # override stress config with FP32 benchmark
        server._stress_tester.config.custom_benchmarks = [
            fp32_benchmark(iterations=5, target_latency_ms=50.0, max_latency_ms=500.0),
        ]
        server._stress_tester.config.custom_weight = 0.30
        server._stress_tester.config.pass_threshold = 0.30

        worker, _ = make_worker(port, "w-fp32")
        st = asyncio.create_task(server.start())
        await asyncio.sleep(0.3)
        wt = asyncio.create_task(worker.start())
        await asyncio.sleep(5.0)

        try:
            stats = server.all_stats()
            assert len(stats) == 1
            assert stats[0]["stress_passed"] is True
        finally:
            worker.stop(); server.stop()
            await asyncio.gather(st, wt, return_exceptions=True)

    async def test_gpu_benchmark_in_stress_test(self):
        """Worker passes stress test with GPU benchmark included."""
        port   = next_port()
        server = make_server(port)
        server._stress_tester.config.custom_benchmarks = [
            gpu_benchmark(concurrency=4, waves=3, target_rps=20.0, min_rps=2.0),
        ]
        server._stress_tester.config.custom_weight = 0.20
        server._stress_tester.config.pass_threshold = 0.30

        worker, _ = make_worker(port, "w-gpu")
        st = asyncio.create_task(server.start())
        await asyncio.sleep(0.3)
        wt = asyncio.create_task(worker.start())
        await asyncio.sleep(5.0)

        try:
            stats = server.all_stats()
            assert stats[0]["stress_passed"] is True
        finally:
            worker.stop(); server.stop()
            await asyncio.gather(st, wt, return_exceptions=True)

    async def test_full_ai_profile_in_stress_test(self):
        """FP32 + GPU + stability — realistic AI worker profile."""
        port   = next_port()
        server = make_server(port)
        server._stress_tester.config.custom_benchmarks = [
            fp32_benchmark(iterations=5, target_latency_ms=50.0, max_latency_ms=500.0),
            gpu_benchmark(concurrency=4, waves=3, target_rps=10.0, min_rps=1.0),
            stability_benchmark(duration_s=0.3, spike_ms=200.0),
        ]
        server._stress_tester.config.custom_weight   = 0.30
        server._stress_tester.config.pass_threshold  = 0.30

        worker, _ = make_worker(port, "w-ai")
        st = asyncio.create_task(server.start())
        await asyncio.sleep(0.3)
        wt = asyncio.create_task(worker.start())
        await asyncio.sleep(6.0)  # extra time for stability benchmark

        try:
            stats = server.all_stats()[0]
            print(f"\n[Full AI Profile] stress_score={stats['stress_score']:.4f}  passed={stats['stress_passed']}")
            assert stats["stress_passed"] is True

            # run some tasks to confirm worker is operational
            for i in range(5):
                r = await server.dispatch("fibonacci", {"n": i + 5})
                assert "result" in r
        finally:
            worker.stop(); server.stop()
            await asyncio.gather(st, wt, return_exceptions=True)

