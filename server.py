"""
server.py — Example ZerServer usage.

Run this first, then run worker.py in a separate terminal.
"""

import asyncio
import logging

from zernode import ZerServer, BalancingStrategy
from zernode.auth import JWTValidator, TokenType
from zernode.stress import StressTestConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

SECRET  = "super-secret-passphrase-change-me"
JWT_TTL = 3600  # token valid for 1 hour

# ── Build server ────────────────────────────────────────────────────────────

server = ZerServer(
    host    = "0.0.0.0",
    port    = 9000,
    secret  = SECRET,
    stress_config = StressTestConfig(
        latency_pings       = 10,
        latency_max_avg_ms  = 1_000.0,
        throughput_messages = 20,
        throughput_min_rps  = 5.0,
        pass_threshold      = 0.40,
    ),
    require_stress_pass = True,
    token_type          = TokenType.JWT,
)

# ── Register handlers (server-side routes) ─────────────────────────────────

@server.handler("echo")
async def echo(payload: dict) -> dict:
    return payload


@server.handler("add")
async def add(payload: dict) -> dict:
    a = payload.get("a", 0)
    b = payload.get("b", 0)
    return {"result": a + b}


@server.handler("slow")
async def slow(payload: dict) -> dict:
    await asyncio.sleep(payload.get("delay", 1))
    return {"done": True}


# ── Token generation helper ─────────────────────────────────────────────────

def generate_worker_token(worker_id: str) -> str:
    return JWTValidator(secret=SECRET, default_ttl=JWT_TTL).generate(worker_id=worker_id)


# ── Demo: dispatch tasks after workers connect ──────────────────────────────

async def demo_dispatch():
    await asyncio.sleep(5)
    for i in range(5):
        try:
            result = await server.dispatch("add", {"a": i, "b": i * 2})
            print(f"[server] add({i}, {i*2}) = {result}")
        except Exception as exc:
            print(f"[server] dispatch error: {exc}")
        await asyncio.sleep(0.5)
    print("[server] All worker stats:", server.all_stats())


async def main():
    token = generate_worker_token("worker-1")
    print("=" * 60)
    print("Worker JWT token — copy this into worker.py:")
    print(token)
    print("=" * 60)

    await asyncio.gather(
        server.start(),
        demo_dispatch(),
    )


if __name__ == "__main__":
    asyncio.run(main())

