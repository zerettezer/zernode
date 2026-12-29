"""
Example 03 — Authentication types
===================================
Demonstrates all four token types supported by zernode:

  * JWT      — signed HS256 tokens with expiry
  * API Key  — static UUID-style keys stored as SHA-256 hashes
  * HMAC     — per-request HMAC-SHA256 signatures with replay protection
  * Bearer   — opaque tokens with an optional TTL

Each worker authenticates with a different token type; the same server
accepts all four via AuthManager's multi-validator fallback chain.

Performance
-----------
``use_uvloop=True``   libuv event loop (+15 % RPS)

Production (multi-core, Linux)
------------------------------
    server = ZerServer(..., num_processes=os.cpu_count(), use_uvloop=True)
    server.run()

Run:
    python examples/03_auth_types/run.py
"""

import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from zernode import ZerServer, ZerWorker
from zernode.auth import (
    AuthManager,
    JWTValidator,
    APIKeyValidator,
    HMACValidator,
    BearerValidator,
    TokenType,
)
from zernode.stress import StressTestConfig
from zernode.reputation import WorkerStatus

logging.basicConfig(level=logging.WARNING)

SECRET = "example-secret-03-auth-types-demo"  # ≥ 32 bytes for HS256
PORT   = 9102

_FAST_STRESS = StressTestConfig(
    latency_pings=5,
    throughput_messages=10,
    pass_threshold=0.30,
)

jwt_validator    = JWTValidator(secret=SECRET)
api_key_val      = APIKeyValidator()
hmac_validator   = HMACValidator(secret=SECRET)
bearer_validator = BearerValidator()


# ---------------------------------------------------------------------------
# Server (accepts every token type)
# ---------------------------------------------------------------------------

def build_server() -> ZerServer:
    auth = (
        AuthManager()
        .add_validator(jwt_validator)
        .add_validator(api_key_val)
        .add_validator(hmac_validator)
        .add_validator(bearer_validator)
    )

    server = ZerServer(
        host="127.0.0.1",
        port=PORT,
        secret=SECRET,
        auth_manager=auth,
        stress_config=_FAST_STRESS,
        use_uvloop=True,
    )

    @server.handler("ping")
    async def ping(payload: dict) -> dict:
        return {"pong": True, "echo": payload}

    return server


# ---------------------------------------------------------------------------
# Workers — one per auth type
# ---------------------------------------------------------------------------

def _add_ping_handler(worker: ZerWorker, name: str) -> None:
    @worker.handler("ping")
    async def ping(payload: dict) -> dict:
        return {"pong": True, "echo": payload, "from": name}


def build_jwt_worker() -> ZerWorker:
    token  = jwt_validator.generate(worker_id="worker-jwt")
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}", worker_id="worker-jwt",
        secret=SECRET, token=token, token_type=TokenType.JWT, reconnect=False,
    )
    _add_ping_handler(worker, "worker-jwt")
    return worker


def build_apikey_worker() -> ZerWorker:
    token  = api_key_val.generate(worker_id="worker-apikey")
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}", worker_id="worker-apikey",
        secret=SECRET, token=token, token_type=TokenType.API_KEY, reconnect=False,
    )
    _add_ping_handler(worker, "worker-apikey")
    return worker


def build_hmac_worker() -> ZerWorker:
    token  = hmac_validator.generate(worker_id="worker-hmac")
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}", worker_id="worker-hmac",
        secret=SECRET, token=token, token_type=TokenType.HMAC,
        token_provider=lambda: hmac_validator.generate(worker_id="worker-hmac"),
        reconnect=False,
    )
    _add_ping_handler(worker, "worker-hmac")
    return worker


def build_bearer_worker() -> ZerWorker:
    token  = bearer_validator.generate(worker_id="worker-bearer", ttl=300)
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{PORT}", worker_id="worker-bearer",
        secret=SECRET, token=token, token_type=TokenType.BEARER, reconnect=False,
    )
    _add_ping_handler(worker, "worker-bearer")
    return worker


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    server  = build_server()
    workers = [
        build_jwt_worker(),
        build_apikey_worker(),
        build_hmac_worker(),
        build_bearer_worker(),
    ]

    server_task  = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)
    worker_tasks = [asyncio.create_task(w.start()) for w in workers]

    worker_ids = [w.worker_id for w in workers]
    for _ in range(100):
        await asyncio.sleep(0.1)
        active = [
            wid for wid in worker_ids
            if server.reputation.get(wid)
            and server.reputation.get(wid).status == WorkerStatus.ACTIVE
        ]
        if len(active) >= len(workers):
            break

    active = [
        wid for wid in worker_ids
        if server.reputation.get(wid)
        and server.reputation.get(wid).status == WorkerStatus.ACTIVE
    ]
    print(f"\n── {len(active)} workers authenticated & ACTIVE ─────────────────────────")

    from zernode.balancer import BalancingStrategy

    print("\n── Dispatching pings ───────────────────────────────────────────")
    for wid in active:
        result = await server.dispatch(
            "ping", {"msg": "hello"},
            client_id=wid, strategy=BalancingStrategy.IP_HASH,
        )
        print(f"  {wid:20s}  → pong={result['pong']}")

    print("\n── Token type summary ──────────────────────────────────────────")
    type_labels = {
        "worker-jwt":    "JWT (HS256, TTL=3600 s)",
        "worker-apikey": "API Key (SHA-256 stored hash)",
        "worker-hmac":   "HMAC-SHA256 (per-request signature)",
        "worker-bearer": "Bearer (opaque token, TTL=300 s)",
    }
    for wid, desc in type_labels.items():
        status = "✓ connected" if wid in server.connected_workers else "✗ not connected"
        print(f"  {wid:20s}  [{desc}]  {status}")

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
