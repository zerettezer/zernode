"""
tests/conftest.py — Shared pytest fixtures for zernode tests.
"""
from __future__ import annotations

import asyncio
import pytest

from tests.fixtures import make_server, make_worker, next_port


# ── Async server+worker pair fixture ────────────────────────────────────────

@pytest.fixture
async def server_worker_pair():
    """
    Yields a started (server, worker) pair on a unique port.
    Tears down cleanly after the test.
    """
    port   = next_port()
    server = make_server(port)
    worker, _ = make_worker(port, "test-worker")

    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)
    worker_task = asyncio.create_task(worker.start())
    await asyncio.sleep(3.5)

    yield server, worker

    worker.stop()
    server.stop()
    await asyncio.gather(server_task, worker_task, return_exceptions=True)
