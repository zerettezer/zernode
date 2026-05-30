"""
zernode — High-level WebSocket server-worker library.

Quick start
-----------
Server (single process)::

    from zernode import ZerServer

    server = ZerServer(host="0.0.0.0", port=9000, secret="my-secret")

    @server.handler("echo")
    async def echo(payload: dict) -> dict:
        return payload

    server.run()

Server (multi-core — no nginx, no extra scripts)::

    from zernode import ZerServer

    server = ZerServer(
        host="0.0.0.0",
        port=9000,
        secret="my-secret",
        num_processes=4,              # forks 4 workers on the same port (SO_REUSEPORT)
        use_uvloop=True,              # ~+15% RPS via libuv  (pip install uvloop)
        validate_frame_tokens=False,  # ~+20% RPS, skip JWT on data frames
    )

    @server.handler("echo")
    async def echo(payload: dict) -> dict:
        return payload

    server.run()   # Linux only for num_processes > 1

Worker side::

    from zernode import ZerWorker
    from zernode.auth import JWTValidator
    import asyncio

    token = JWTValidator(secret="my-secret").generate(worker_id="w1")

    worker = ZerWorker(
        url="ws://localhost:9000",
        worker_id="w1",
        secret="my-secret",
        token=token,
    )

    @worker.handler("echo")
    async def echo(payload: dict) -> dict:
        return payload

    asyncio.run(worker.start())
"""

from .server import ZerServer
from .worker import ZerWorker
from .auth import (
    AuthManager,
    TokenType,
    JWTValidator,
    APIKeyValidator,
    HMACValidator,
    BearerValidator,
)
from .balancer import LoadBalancer, BalancingStrategy
from .crypto import AESCipher, derive_key, cipher_from_passphrase
from .protocol import Message, MessageType, Frame, make_message
from .reputation import ReputationManager, WorkerStats, WorkerStatus
from .stress import StressTester, StressTestConfig, StressTestResult, CustomBenchmark
from .benchmarks import (
    fp32_benchmark,
    gpu_benchmark,
    cpu_benchmark,
    memory_benchmark,
    stability_benchmark,
)
from .exceptions import (
    ZernodeError,
    AuthenticationError,
    EncryptionError,
    StressTestFailed,
    WorkerNotFound,
    ProtocolError,
    ReputationError,
    TaskTimeout,
)

__all__ = [
    # main classes
    "ZerServer",
    "ZerWorker",
    # auth
    "AuthManager",
    "TokenType",
    "JWTValidator",
    "APIKeyValidator",
    "HMACValidator",
    "BearerValidator",
    # balancer
    "LoadBalancer",
    "BalancingStrategy",
    # crypto
    "AESCipher",
    "derive_key",
    "cipher_from_passphrase",
    # protocol
    "Message",
    "MessageType",
    "Frame",
    "make_message",
    # reputation
    "ReputationManager",
    "WorkerStats",
    "WorkerStatus",
    # stress
    "StressTester",
    "StressTestConfig",
    "StressTestResult",
    "CustomBenchmark",
    # benchmarks
    "fp32_benchmark",
    "gpu_benchmark",
    "cpu_benchmark",
    "memory_benchmark",
    "stability_benchmark",
    # exceptions
    "ZernodeError",
    "AuthenticationError",
    "EncryptionError",
    "StressTestFailed",
    "WorkerNotFound",
    "ProtocolError",
    "ReputationError",
    "TaskTimeout",
]

__version__ = "0.1.0"
