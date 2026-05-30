"""
Example 06 — Reputation monitoring
====================================
Demonstrates how the ``ReputationManager`` tracks worker health and
automatically suspends unreliable workers.

Performance
-----------
``use_uvloop=True``   libuv event loop (+15 % RPS)

Production (multi-core, Linux)
------------------------------
    server = ZerServer(..., num_processes=os.cpu_count(), use_uvloop=True)
    server.run()

Run:
    python examples/06_reputation_monitoring/run.py
"""

import asyncio
import logging
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from zernode import ZerServer, ZerWorker, ReputationManager
from zernode.auth import JWTValidator
from zernode.exceptions import WorkerNotFound
from zernode.stress import StressTestConfig
from zernode.reputation import WorkerStatus

logging.basicConfig(level=logging.WARNING)
# Silence worker error tracebacks — bad-worker failures are intentional.
logging.getLogger("zernode.worker").setLevel(logging.CRITICAL)

# Secret must be ≥ 32 bytes for HS256 (RFC 7518 §3.2).
SECRET = "example-secret-06-reputation-mon"
PORT   = 9105

suspended_workers: list[str] = []


def on_suspend(worker_id: str, score: float) -> None:
    print(f"\n  ⚠  Worker '{worker_id}' SUSPENDED  (score={score:.3f})")
    suspended_workers.append(worker_id)


_FAST_STRESS = StressTestConfig(
    latency_pings=5,
    throughput_messages=10,
    pass_threshold=0.30,
)


def build_server() -> ZerServer:
    reputation = ReputationManager(
        w_success=0.80,
        w_latency=0.10,
        w_uptime=0.05,
        w_stress=0.05,
        suspend_threshold=0.50,
        on_suspend=on_suspend,
    )
    server = ZerServer(
        host="127.0.0.1",
        port=PORT,
        secret=SECRET,
        reputation=reputation,
        task_timeout=5.0,
        stress_config=_FAST_STRESS,
        use_uvloop=True,
    )

    @server.handler("work")
    async def work(payload: dict) -> dict:
        return {"done": True, "x": payload.get("x")}

    return server


def build_good_worker() -> ZerWorker:
    token  = JWTValidator(secret=SECRET).generate(worker_id="good-worker")
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}", worker_id="good-worker",
        secret=SECRET, token=token, reconnect=False,
    )

    @worker.handler("work")
    async def work(payload: dict) -> dict:
        await asyncio.sleep(0.005)
        return {"done": True, "x": payload.get("x"), "by": "good-worker"}

    return worker


def build_bad_worker() -> ZerWorker:
    token  = JWTValidator(secret=SECRET).generate(worker_id="bad-worker")
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}", worker_id="bad-worker",
        secret=SECRET, token=token, reconnect=False,
    )

    @worker.handler("work")
    async def work(payload: dict) -> dict:
        if random.random() < 0.70:
            raise RuntimeError("bad-worker intentional failure")
        return {"done": True, "x": payload.get("x"), "by": "bad-worker"}

    return worker


def print_stats(server: ZerServer) -> None:
    print(f"\n  {'worker':15s}  {'status':10s}  {'ok':>4}  {'fail':>4}  {'score':>6}")
    print("  " + "-" * 50)
    for s in server.all_stats():
        score = server.reputation.score(s["worker_id"])
        print(
            f"  {s['worker_id']:15s}  "
            f"{s['status']:10s}  "
            f"{s['tasks_completed']:>4}  "
            f"{s['tasks_failed']:>4}  "
            f"{score:>6.3f}"
        )


async def main() -> None:
    random.seed(42)

    server      = build_server()
    good_worker = build_good_worker()
    bad_worker  = build_bad_worker()

    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)
    good_task   = asyncio.create_task(good_worker.start())
    bad_task    = asyncio.create_task(bad_worker.start())

    for _ in range(100):
        await asyncio.sleep(0.1)
        active = [
            wid for wid in ["good-worker", "bad-worker"]
            if server.reputation.get(wid)
            and server.reputation.get(wid).status == WorkerStatus.ACTIVE
        ]
        if len(active) >= 2:
            break

    print(f"\n── Phase 1: both workers active ────────────────────────────────")

    successes = failures = 0
    for i in range(30):
        try:
            await server.dispatch("work", {"x": i})
            successes += 1
        except Exception:
            failures += 1

    print(f"  dispatched 30 tasks  (ok={successes}, err={failures})")
    print_stats(server)

    print(f"\n── Phase 2: after suspension ───────────────────────────────────")
    for i in range(10):
        try:
            r = await server.dispatch("work", {"x": i + 100})
            print(f"  task {i+1:02d}: by={r.get('by', '?')}")
        except (WorkerNotFound, RuntimeError) as exc:
            print(f"  task {i+1:02d}: {type(exc).__name__} — {exc}")

    print_stats(server)

    if "bad-worker" in suspended_workers:
        print(f"\n── Unsuspending 'bad-worker' manually ──────────────────────────")
        server.reputation.unsuspend("bad-worker")
        stats = server.worker_stats("bad-worker")
        print(f"  New status: {stats['status'] if stats else 'N/A'}")

    good_worker.stop()
    bad_worker.stop()
    await asyncio.sleep(0.2)
    server.stop()
    server_task.cancel()
    good_task.cancel()
    bad_task.cancel()
    await asyncio.gather(server_task, good_task, bad_task, return_exceptions=True)
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
