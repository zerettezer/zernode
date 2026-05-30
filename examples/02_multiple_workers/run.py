"""
Example 02 — Multiple workers & round-robin balancing
=====================================================
Three workers connect to a single server.  The server dispatches 12 tasks
using the default ROUND_ROBIN strategy so each worker receives exactly 4
tasks.  After all tasks complete the per-worker stats table is printed.

Performance
-----------
``use_uvloop=True``   libuv event loop (+15 % RPS)

Production (multi-core, Linux)
------------------------------
    server = ZerServer(..., num_processes=os.cpu_count(), use_uvloop=True)
    server.run()

Run:
    python examples/02_multiple_workers/run.py
"""

import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from zernode import ZerServer, ZerWorker
from zernode.auth import JWTValidator
from zernode.balancer import BalancingStrategy
from zernode.stress import StressTestConfig
from zernode.reputation import WorkerStatus

logging.basicConfig(level=logging.WARNING)

SECRET      = "example-secret-02-multiple-workers"  # ≥ 32 bytes for HS256
PORT        = 9101
NUM_WORKERS = 3
NUM_TASKS   = 12

_FAST_STRESS = StressTestConfig(
    latency_pings=5,
    throughput_messages=10,
    pass_threshold=0.30,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_server() -> ZerServer:
    server = ZerServer(
        host="127.0.0.1",
        port=PORT,
        secret=SECRET,
        stress_config=_FAST_STRESS,
        use_uvloop=True,
    )

    @server.handler("compute")
    async def compute(payload: dict) -> dict:
        a = payload.get("a", 0)
        b = payload.get("b", 0)
        await asyncio.sleep(0.01)
        return {"result": a + b, "op": "add"}

    return server


def build_worker(worker_id: str) -> ZerWorker:
    token  = JWTValidator(secret=SECRET).generate(worker_id=worker_id)
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}",
        worker_id=worker_id,
        secret=SECRET,
        token=token,
        reconnect=False,
    )

    @worker.handler("compute")
    async def compute(payload: dict) -> dict:
        a = payload.get("a", 0)
        b = payload.get("b", 0)
        await asyncio.sleep(0.01)
        return {"result": a + b, "op": "add", "handled_by": worker_id}

    return worker


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    server  = build_server()
    workers = [build_worker(f"worker-{i+1}") for i in range(NUM_WORKERS)]

    server_task  = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)
    worker_tasks = [asyncio.create_task(w.start()) for w in workers]

    for _ in range(100):
        await asyncio.sleep(0.1)
        active = [
            wid for wid in server.connected_workers
            if server.reputation.get(wid)
            and server.reputation.get(wid).status == WorkerStatus.ACTIVE
        ]
        if len(active) >= NUM_WORKERS:
            break

    active = [
        wid for wid in server.connected_workers
        if server.reputation.get(wid)
        and server.reputation.get(wid).status == WorkerStatus.ACTIVE
    ]
    print(f"\n── {len(active)} workers ACTIVE ──────────────────────────────────────")

    tasks = [
        server.dispatch("compute", {"a": i, "b": i * 2}, strategy=BalancingStrategy.ROUND_ROBIN)
        for i in range(NUM_TASKS)
    ]
    results = await asyncio.gather(*tasks)

    print(f"\n── Results ({NUM_TASKS} tasks) ──────────────────────────────────────────")
    for i, r in enumerate(results):
        print(f"  task {i+1:02d}: a+b = {r['result']:3d}  ({r.get('handled_by', '?')})")

    print("\n── Per-worker stats ────────────────────────────────────────────")
    print(f"  {'worker_id':20s}  {'completed':>9}  {'latency_ms':>10}  {'score':>6}")
    print("  " + "-" * 52)
    for stats in server.all_stats():
        score = server.reputation.score(stats["worker_id"])
        print(
            f"  {stats['worker_id']:20s}  "
            f"{stats['tasks_completed']:>9}  "
            f"{stats['avg_latency_ms']:>10.1f}  "
            f"{score:>6.3f}"
        )

    for w in workers:
        w.stop()
    await asyncio.sleep(0.2)
    server.stop()
    server_task.cancel()
    for t in worker_tasks:
        t.cancel()
    await asyncio.gather(server_task, *worker_tasks, return_exceptions=True)
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
