"""
Example 05 — Custom stress-test benchmarks
===========================================
Shows how to extend the built-in stress test with your own benchmarks.

Three custom benchmarks are registered:

``fp32_speed``
    Uses the built-in :func:`zernode.benchmarks.fp32_benchmark` factory to
    measure how many FP32 multiply-accumulate operations the worker can do.

``memory_bw``
    Uses :func:`zernode.benchmarks.memory_benchmark` to measure memory
    bandwidth.

``custom_echo_speed``
    A hand-written benchmark that counts how many round-trips fit in 1 second.

The custom benchmarks contribute 40 % of the final composite score
(``custom_weight=0.4``).

Performance flags used
----------------------
``use_uvloop=True``              libuv event loop  (+15 % RPS)

Production (multi-core)
-----------------------
    server = ZerServer(..., num_processes=os.cpu_count())
    server.run()

Run:
    python examples/05_custom_stress_test/run.py
"""

import asyncio
import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from zernode import ZerServer, ZerWorker
from zernode.auth import JWTValidator
from zernode.stress import StressTestConfig, CustomBenchmark
from zernode.benchmarks import fp32_benchmark, memory_benchmark
from zernode.reputation import WorkerStatus

logging.basicConfig(level=logging.WARNING)

SECRET = "example-secret-05-custom-stress-t"  # ≥ 32 bytes for HS256
PORT   = 9104


# ---------------------------------------------------------------------------
# Hand-written benchmark: count round-trips in 1 second
# ---------------------------------------------------------------------------

async def echo_speed_benchmark(ping_fn) -> float:
    deadline = time.monotonic() + 1.0
    count    = 0
    while time.monotonic() < deadline:
        try:
            await ping_fn()
            count += 1
        except Exception:
            pass
    return min(1.0, count / 1000.0)


# ---------------------------------------------------------------------------
# Stress config with custom benchmarks
# ---------------------------------------------------------------------------

stress_config = StressTestConfig(
    latency_pings       = 10,
    throughput_messages = 50,
    pass_threshold      = 0.40,
    custom_weight       = 0.40,
    custom_benchmarks   = [
        fp32_benchmark(),
        memory_benchmark(),
        CustomBenchmark(
            name        = "echo_speed",
            fn          = echo_speed_benchmark,
            weight      = 1.0,
            description = "Round-trips per second (target: 1000 RPS = score 1.0)",
        ),
    ],
)


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

def build_server() -> ZerServer:
    server = ZerServer(
        host="127.0.0.1",
        port=PORT,
        secret=SECRET,
        stress_config=stress_config,
        require_stress_pass=True,
        use_uvloop=True,
    )

    @server.handler("job")
    async def job(payload: dict) -> dict:
        return {"result": payload.get("x", 0) ** 2}

    return server


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def build_worker() -> ZerWorker:
    token  = JWTValidator(secret=SECRET).generate(worker_id="stress-worker")
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}",
        worker_id="stress-worker",
        secret=SECRET,
        token=token,
        reconnect=False,
    )

    @worker.handler("job")
    async def job(payload: dict) -> dict:
        return {"result": payload.get("x", 0) ** 2}

    return worker


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    server = build_server()
    worker = build_worker()

    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)
    worker_task = asyncio.create_task(worker.start())

    print("\nWaiting for stress test to complete …")
    for _ in range(150):
        await asyncio.sleep(0.2)
        s = server.reputation.get("stress-worker")
        if s and s.status in (WorkerStatus.ACTIVE, WorkerStatus.SUSPENDED):
            break

    wid   = "stress-worker"
    stats = server.worker_stats(wid)
    if stats:
        print(f"\n── Stress-test results for '{wid}' ─────────────────────────────")
        print(f"  passed          : {stats['stress_passed']}")
        print(f"  stress_score    : {stats['stress_score']:.4f}")
        print(f"  status          : {stats['status']}")

    if stats and stats["stress_passed"]:
        print("\n── Dispatching tasks ───────────────────────────────────────────")
        for x in [3, 7, 12]:
            r = await server.dispatch("job", {"x": x})
            print(f"  job({x}) = {r['result']}")

    worker.stop()
    await asyncio.sleep(0.2)
    server.stop()
    server_task.cancel()
    worker_task.cancel()
    await asyncio.gather(server_task, worker_task, return_exceptions=True)
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
