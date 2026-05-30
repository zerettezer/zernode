"""
Example 04 — Load-balancing strategies
=======================================
Five workers connect to a single server.  Each of the seven
``BalancingStrategy`` modes is exercised in turn.

Performance
-----------
``use_uvloop=True``   libuv event loop (+15 % RPS)

Production (multi-core, Linux)
------------------------------
    server = ZerServer(..., num_processes=os.cpu_count(), use_uvloop=True)
    server.run()

Run:
    python examples/04_balancing_strategies/run.py
"""

import asyncio
import logging
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from zernode import ZerServer, ZerWorker
from zernode.auth import JWTValidator
from zernode.balancer import LoadBalancer, BalancingStrategy
from zernode.stress import StressTestConfig
from zernode.reputation import WorkerStatus

logging.basicConfig(level=logging.WARNING)

SECRET      = "example-secret-04-balancing-strat"  # ≥ 32 bytes for HS256
PORT        = 9103
NUM_WORKERS = 5

_FAST_STRESS = StressTestConfig(
    latency_pings=5,
    throughput_messages=10,
    pass_threshold=0.30,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_server() -> ZerServer:
    balancer = LoadBalancer(
        strategy=BalancingStrategy.ROUND_ROBIN,
        weights={f"w{i+1}": float(i + 1) for i in range(NUM_WORKERS)},
    )
    server = ZerServer(
        host="127.0.0.1",
        port=PORT,
        secret=SECRET,
        balancer=balancer,
        stress_config=_FAST_STRESS,
        use_uvloop=True,
    )

    @server.handler("task")
    async def task(payload: dict) -> dict:
        await asyncio.sleep(random.uniform(0.005, 0.020))
        return {"ok": True}

    return server


def build_worker(wid: str) -> ZerWorker:
    token  = JWTValidator(secret=SECRET).generate(worker_id=wid)
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}",
        worker_id=wid, secret=SECRET, token=token, reconnect=False,
    )

    @worker.handler("task")
    async def task(payload: dict) -> dict:
        await asyncio.sleep(random.uniform(0.005, 0.020))
        return {"ok": True, "by": wid}

    return worker


async def dispatch_batch(
    server: ZerServer,
    strategy: BalancingStrategy,
    n: int = 10,
    client_id: str = "",
) -> dict[str, int]:
    counter: dict[str, int] = {}
    for _ in range(n):
        r   = await server.dispatch("task", {}, client_id=client_id, strategy=strategy)
        wid = r.get("by", "?")
        counter[wid] = counter.get(wid, 0) + 1
    return counter


def print_distribution(strategy: BalancingStrategy, counter: dict[str, int], n: int) -> None:
    print(f"\n  [{strategy.value}]  ({n} tasks)")
    for wid in sorted(counter):
        bar   = "█" * counter[wid]
        share = counter[wid] / n * 100
        print(f"    {wid}: {bar:<12} {counter[wid]:2d}  ({share:.0f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    server  = build_server()
    workers = [build_worker(f"w{i+1}") for i in range(NUM_WORKERS)]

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

    print(f"\n── {NUM_WORKERS} workers ACTIVE ─────────────────────────────────────────")
    print("\n── Strategy comparison (10 tasks each) ─────────────────────────")

    c = await dispatch_batch(server, BalancingStrategy.ROUND_ROBIN)
    print_distribution(BalancingStrategy.ROUND_ROBIN, c, 10)

    c = await dispatch_batch(server, BalancingStrategy.RANDOM)
    print_distribution(BalancingStrategy.RANDOM, c, 10)

    c = await dispatch_batch(server, BalancingStrategy.LEAST_CONNECTIONS)
    print_distribution(BalancingStrategy.LEAST_CONNECTIONS, c, 10)

    c = await dispatch_batch(server, BalancingStrategy.FASTEST)
    print_distribution(BalancingStrategy.FASTEST, c, 10)

    c = await dispatch_batch(server, BalancingStrategy.WEIGHTED, n=30)
    print_distribution(BalancingStrategy.WEIGHTED, c, 30)

    c = await dispatch_batch(server, BalancingStrategy.REPUTATION)
    print_distribution(BalancingStrategy.REPUTATION, c, 10)

    print(f"\n  [ip_hash]  (sticky routing demo)")
    for client_id in ["user-alice", "user-bob", "user-alice"]:
        r = await server.dispatch("task", {}, client_id=client_id, strategy=BalancingStrategy.IP_HASH)
        print(f"    client_id={client_id!r:15s} → {r.get('by', '?')}")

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
