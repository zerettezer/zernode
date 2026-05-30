"""
Example 01 — Basic echo
=======================
The simplest possible zernode setup:

* One server on ws://localhost:9100
* One worker that registers an "echo" handler
* The server dispatches three echo tasks and prints the results
* Both sides shut down cleanly

Performance
-----------
``use_uvloop=True``   libuv event loop (+15 % RPS)

Production (multi-core, Linux)
------------------------------
Replace ``asyncio.run(main())`` with::

    server = ZerServer(..., num_processes=os.cpu_count(), use_uvloop=True)
    server.run()   # blocks; forks N processes, all on the same port

Run:
    python examples/01_basic_echo/run.py
"""

import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from zernode import ZerServer, ZerWorker
from zernode.auth import JWTValidator
from zernode.stress import StressTestConfig
from zernode.reputation import WorkerStatus

logging.basicConfig(level=logging.WARNING)

SECRET = "example-secret-01-basic-echo-demo"  # ≥ 32 bytes for HS256
PORT   = 9100

_FAST_STRESS = StressTestConfig(
    latency_pings=5,
    throughput_messages=10,
    pass_threshold=0.30,
)


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

def build_server() -> ZerServer:
    server = ZerServer(
        host="127.0.0.1",
        port=PORT,
        secret=SECRET,
        stress_config=_FAST_STRESS,
        use_uvloop=True,   # libuv event loop (+15 % RPS); safe, no security impact
    )

    @server.handler("echo")
    async def echo(payload: dict) -> dict:
        return payload

    @server.handler("greet")
    async def greet(payload: dict) -> dict:
        return {"message": f"Hello, {payload.get('name', 'World')}!"}

    return server


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def build_worker() -> ZerWorker:
    token  = JWTValidator(secret=SECRET).generate(worker_id="echo-worker-1")
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}",
        worker_id="echo-worker-1",
        secret=SECRET,
        token=token,
        reconnect=False,
    )

    @worker.handler("echo")
    async def echo(payload: dict) -> dict:
        return payload

    @worker.handler("greet")
    async def greet(payload: dict) -> dict:
        return {"message": f"Hello, {payload.get('name', 'World')}!"}

    return worker


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    server = build_server()
    worker = build_worker()

    # Server and worker share the same event loop — dispatch() works correctly.
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)
    worker_task = asyncio.create_task(worker.start())

    # Wait until the worker passes the stress test and becomes ACTIVE.
    for _ in range(100):
        await asyncio.sleep(0.1)
        s = server.reputation.get("echo-worker-1")
        if s and s.status == WorkerStatus.ACTIVE:
            break

    # ── dispatch tasks ────────────────────────────────────────────────────
    print("\n── Dispatching tasks ──────────────────────────────────────────")

    result = await server.dispatch("echo", {"hello": "zernode"})
    print(f"  echo  → {result}")

    result = await server.dispatch("greet", {"name": "Alice"})
    print(f"  greet → {result['message']}")

    result = await server.dispatch("echo", {"numbers": [1, 2, 3], "flag": True})
    print(f"  echo  → {result}")

    print("\n── Worker stats ────────────────────────────────────────────────")
    for stats in server.all_stats():
        print(
            f"  {stats['worker_id']:20s}  "
            f"completed={stats['tasks_completed']}  "
            f"latency={stats['avg_latency_ms']:.1f} ms"
        )

    # ── shutdown ──────────────────────────────────────────────────────────
    worker.stop()
    await asyncio.sleep(0.2)
    server.stop()
    server_task.cancel()
    worker_task.cancel()
    await asyncio.gather(server_task, worker_task, return_exceptions=True)
    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
