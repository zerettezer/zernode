"""
tests/fixtures.py — Task stubs, shared ping helpers, and server/worker factories.
...
"""
from __future__ import annotations

import asyncio
import itertools
import random
import time
from typing import Any

from zernode import ZerServer, ZerWorker
from zernode.auth import JWTValidator, TokenType
from zernode.stress import StressTestConfig

# ── Shared secret used by all test fixtures ─────────────────────────────────
TEST_SECRET = "zernode-test-secret-fixtures-32b!"

# ── Port allocator ───────────────────────────────────────────────────────────
_PORT_COUNTER = iter(range(19100, 19600))

def next_port() -> int:
    return next(_PORT_COUNTER)


# ---------------------------------------------------------------------------
# Task stub implementations (pure functions — registered as handlers)
# ---------------------------------------------------------------------------

async def handle_echo(payload: dict) -> dict:
    return payload


async def handle_add(payload: dict) -> dict:
    return {"result": payload["a"] + payload["b"]}


async def handle_sort_list(payload: dict) -> dict:
    lst = payload.get("items", [])
    return {"sorted": sorted(lst)}


async def handle_word_count(payload: dict) -> dict:
    text = payload.get("text", "")
    words = text.split()
    freq: dict[str, int] = {}
    for w in words:
        freq[w.lower()] = freq.get(w.lower(), 0) + 1
    return {"count": len(words), "unique": len(freq), "freq": freq}


async def handle_matrix_mul(payload: dict) -> dict:
    """Naïve 4×4 FP32 matrix multiplication."""
    def _matmul(a: list, b: list) -> list:
        n = 4
        result = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    result[i][j] += a[i][k] * b[k][j]
        return result

    a = payload.get("a", [[float(i * 4 + j) for j in range(4)] for i in range(4)])
    b = payload.get("b", [[float(i == j) for j in range(4)] for i in range(4)])
    return {"result": _matmul(a, b)}


async def handle_sleep(payload: dict) -> dict:
    delay = float(payload.get("delay", 0.1))
    await asyncio.sleep(delay)
    return {"slept": delay}


async def handle_large_payload(payload: dict) -> dict:
    size = int(payload.get("size", 1000))
    return {"data": list(range(size))}


async def handle_fail_always(payload: dict) -> dict:
    raise RuntimeError("Intentional failure (fail_always stub)")


_fail_counter = itertools.count()

async def handle_fail_sometimes(payload: dict) -> dict:
    n = next(_fail_counter)
    if n % 5 == 0:   # fail every 5th call (~20 %)
        raise RuntimeError("Intentional intermittent failure")
    return {"ok": True, "call_n": n}


async def handle_fibonacci(payload: dict) -> dict:
    def fib(n: int) -> int:
        if n <= 1:
            return n
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

    n = int(payload.get("n", 20))
    n = min(n, 35)  # safety cap
    return {"n": n, "result": fib(n)}


# Map: route name → handler function
ALL_HANDLERS: dict[str, Any] = {
    "echo":          handle_echo,
    "add":           handle_add,
    "sort_list":     handle_sort_list,
    "word_count":    handle_word_count,
    "matrix_mul":    handle_matrix_mul,
    "sleep":         handle_sleep,
    "large_payload": handle_large_payload,
    "fail_always":   handle_fail_always,
    "fail_sometimes":handle_fail_sometimes,
    "fibonacci":     handle_fibonacci,
}


# ---------------------------------------------------------------------------
# Server / worker factory
# ---------------------------------------------------------------------------

def make_server(port: int, routes: list[str] | None = None) -> ZerServer:
    """Create a ZerServer with the given task stubs registered."""
    server = ZerServer(
        host="127.0.0.1",
        port=port,
        secret=TEST_SECRET,
        stress_config=StressTestConfig(
            latency_pings=5,
            throughput_messages=5,
            pass_threshold=0.3,
        ),
        require_stress_pass=True,
        token_type=TokenType.JWT,
    )
    for route, fn in ALL_HANDLERS.items():
        if routes is None or route in routes:
            server._handlers[route] = fn
    return server


def make_worker(port: int, worker_id: str, routes: list[str] | None = None) -> tuple[ZerWorker, str]:
    """Create a ZerWorker with the given task stubs registered. Returns (worker, token)."""
    token = JWTValidator(secret=TEST_SECRET).generate(worker_id=worker_id, ttl=300)
    worker = ZerWorker(
        url=f"ws://127.0.0.1:{port}",
        worker_id=worker_id,
        secret=TEST_SECRET,
        token=token,
        reconnect=True,
        reconnect_delay=0.3,
        max_reconnects=5,
    )
    for route, fn in ALL_HANDLERS.items():
        if routes is None or route in routes:
            worker._handlers[route] = fn
    return worker, token


# ---------------------------------------------------------------------------
# Ping callable factories (for stress-test unit tests)
# ---------------------------------------------------------------------------

def make_fast_ping(latency_s: float = 0.001) -> Any:
    """Returns an async callable that always succeeds with *latency_s* delay."""
    async def ping() -> float:
        await asyncio.sleep(latency_s)
        return latency_s
    return ping


def make_slow_ping(latency_s: float = 0.5) -> Any:
    """Returns an async callable that always succeeds with *latency_s* delay."""
    async def ping() -> float:
        await asyncio.sleep(latency_s)
        return latency_s
    return ping


def make_flaky_ping(latency_s: float = 0.002, fail_rate: float = 0.2) -> Any:
    """Returns an async callable that fails *fail_rate* fraction of the time."""
    async def ping() -> float:
        if random.random() < fail_rate:
            raise RuntimeError("Simulated ping failure")
        await asyncio.sleep(latency_s)
        return latency_s
    return ping


def make_jittery_ping(base_latency_s: float = 0.002, jitter_s: float = 0.05) -> Any:
    """Returns an async callable with random latency jitter."""
    async def ping() -> float:
        delay = max(0.0, base_latency_s + random.gauss(0, jitter_s))
        await asyncio.sleep(delay)
        return delay
    return ping


# ---------------------------------------------------------------------------
# Sample task payloads
# ---------------------------------------------------------------------------

def sample_payloads(route: str) -> dict:
    """Return a realistic payload for *route*."""
    return {
        "echo":           {"message": "hello zernode", "ts": time.time()},
        "add":            {"a": random.randint(0, 1000), "b": random.randint(0, 1000)},
        "sort_list":      {"items": [random.randint(-100, 100) for _ in range(20)]},
        "word_count":     {"text": "the quick brown fox jumps over the lazy dog " * 5},
        "matrix_mul":     {},  # handler uses defaults
        "sleep":          {"delay": 0.05},
        "large_payload":  {"size": 500},
        "fail_always":    {},
        "fail_sometimes": {},
        "fibonacci":      {"n": random.randint(10, 30)},
    }.get(route, {})


