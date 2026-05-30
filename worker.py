"""
worker.py — Example ZerWorker usage.

1. First run server.py and copy the printed JWT token here.
2. Then run this file in a separate terminal.
"""

import asyncio
import logging

from zernode import ZerWorker
from zernode.auth import TokenType

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

SECRET    = "super-secret-passphrase-change-me"
WORKER_ID = "worker-1"

# Paste the token printed by server.py here:
TOKEN = "PASTE_JWT_TOKEN_HERE"

# ── Build worker ────────────────────────────────────────────────────────────

worker = ZerWorker(
    url             = "ws://localhost:9000",
    worker_id       = WORKER_ID,
    secret          = SECRET,
    token           = TOKEN,
    token_type      = TokenType.JWT,
    reconnect       = True,
    reconnect_delay = 3.0,
    ping_interval   = 15.0,
)

# ── Register task handlers ──────────────────────────────────────────────────

@worker.handler("echo")
async def echo(payload: dict) -> dict:
    print(f"[worker] echo: {payload}")
    return payload


@worker.handler("add")
async def add(payload: dict) -> dict:
    a = payload.get("a", 0)
    b = payload.get("b", 0)
    result = a + b
    print(f"[worker] add({a}, {b}) = {result}")
    return {"result": result}


@worker.handler("slow")
async def slow(payload: dict) -> dict:
    delay = payload.get("delay", 1)
    print(f"[worker] slow task — sleeping {delay}s…")
    await asyncio.sleep(delay)
    print(f"[worker] slow task done.")
    return {"done": True}


# ── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    asyncio.run(worker.start())

