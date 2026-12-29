# zernode — Developer Guide

> **Version:** 0.1.0  
> **Requirements:** Python 3.11+, `pip install websockets pyjwt cryptography`  
> **Optional:** `pip install uvloop` (+15 % RPS)

---

## Table of Contents

1. [What is zernode](#1-what-is-zernode)
2. [How the protocol works](#2-how-the-protocol-works)
3. [Quick start](#3-quick-start)
4. [ZerServer](#4-zerserver)
5. [ZerWorker](#5-zerworker)
6. [Authentication](#6-authentication)
7. [Encryption](#7-encryption)
8. [Load balancing](#8-load-balancing)
9. [Worker stress testing](#9-worker-stress-testing)
10. [Worker reputation](#10-worker-reputation)
11. [Scaling](#11-scaling)
12. [Thread-safe API](#12-thread-safe-api)
13. [Error handling](#13-error-handling)
14. [Pros and cons](#14-pros-and-cons)
15. [When to use](#15-when-to-use)
16. [Anti-patterns](#16-anti-patterns)
17. [Parameter reference](#17-parameter-reference)

---

## 1. What is zernode

zernode is a library for building distributed systems based on the **server + worker pool** model, where all communication happens over WebSocket with mandatory encryption and authentication.

### Computation model

```
  ┌─────────────────────────────────────────┐
  │          Your code / client             │
  │     result = await server.dispatch(…)   │
  └─────────────────────┬───────────────────┘
                        │ TASK (AES-256-GCM)
                        ▼
  ┌─────────────────────────────────────────┐
  │             ZerServer                   │
  │  ┌──────────┐  ┌───────────┐            │
  │  │ AuthMgr  │  │ Balancer  │            │
  │  └──────────┘  └───────────┘            │
  │  ┌──────────┐  ┌───────────┐            │
  │  │ Stress   │  │Reputation │            │
  │  └──────────┘  └───────────┘            │
  └────────────┬────────────────────────────┘
               │ WebSocket (encrypted)
       ┌───────┼────────┐
       ▼       ▼        ▼
   Worker1  Worker2  Worker3
```

**Core idea:** the server does not execute tasks itself — it routes them to workers. Workers are separate processes or machines that register handlers and do the actual work. This enables:

- Horizontal scaling of compute resources
- Isolation of heavy workloads from the server
- Dynamic addition / removal of workers without restarting the system

---

## 2. How the protocol works

### Connection lifecycle

```
Worker                              Server
  │                                    │
  │──── AUTH (token, encrypted) ──────▶│  1. Worker sends its token
  │◀─── AUTH_OK ───────────────────────│  2. Server validates it
  │                                    │
  │◀─── STRESS_START ──────────────────│  3. Stress test begins
  │◀─── STRESS_PING ───────────────────│
  │──── STRESS_PONG ──────────────────▶│  4. Latency / throughput measured
  │◀─── STRESS_PASSED ─────────────────│  5. Worker becomes ACTIVE
  │                                    │
  │◀─── TASK {route, data} ────────────│  6. Server sends a task
  │──── RESULT {…} ───────────────────▶│  7. Worker returns the result
  │                                    │
  │──── HEARTBEAT ────────────────────▶│  8. Worker signals "I'm alive"
  │                                    │
```

### Wire format

Every message on the wire is a JSON object:

```json
{
  "id":    "uuid4",
  "type":  "task",
  "enc":   "base64(AES-256-GCM(payload))",
  "token": "JWT / API-key / HMAC / Bearer"
}
```

- `id` and `type` are sent in plaintext — needed for routing
- `enc` — encrypted body: task data, worker_id, timestamp
- `token` — authentication token of the sender

### Message types

| Type | Direction | Description |
|------|-----------|-------------|
| `auth` | W→S | Start handshake |
| `auth_ok` / `auth_fail` | S→W | Auth result |
| `stress_start/ping/pong/passed/failed` | S↔W | Stress test |
| `task` | S→W | Task for a worker |
| `result` | W→S | Execution result |
| `error` | W→S | Execution error |
| `heartbeat` | W→S | Liveness signal |
| `ping` / `pong` | S↔W | Connectivity check |

---

## 3. Quick start

### Installation

```bash
pip install websockets pyjwt cryptography
pip install uvloop  # optional, +15% RPS
```

### Minimal example

**server.py**
```python
import os
from zernode import ZerServer

server = ZerServer(
    host="0.0.0.0",
    port=9000,
    secret="my-production-secret-key-32-bytes+!",  # ≥ 32 bytes for HS256
    num_processes=os.cpu_count(),                   # use all cores (Linux)
    use_uvloop=True,
)

@server.handler("echo")
async def echo(payload: dict) -> dict:
    return payload

server.run()  # blocks; Ctrl-C shuts down all forked processes cleanly
```

**worker.py**
```python
import asyncio
from zernode import ZerWorker
from zernode.auth import JWTValidator

SECRET = "my-production-secret-key-32-bytes+!"
token  = JWTValidator(secret=SECRET).generate(worker_id="w1")

worker = ZerWorker(
    url="ws://localhost:9000",
    worker_id="w1",
    secret=SECRET,
    token=token,
)

@worker.handler("echo")
async def echo(payload: dict) -> dict:
    return payload

asyncio.run(worker.start())
```

**In-process dispatch** (server and dispatcher share the same event loop)
```python
import asyncio
from zernode import ZerServer

SECRET = "my-production-secret-key-32-bytes+!"

async def main():
    server = ZerServer(secret=SECRET, use_uvloop=True)

    @server.handler("echo")
    async def echo(p): return p

    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)

    # ... connect a worker ...

    result = await server.dispatch("echo", {"hello": "world"})
    print(result)  # {'hello': 'world'}

asyncio.run(main())
```

---

## 4. ZerServer

### Constructor

```python
ZerServer(
    host="0.0.0.0",                    # bind address
    port=9000,                         # bind port
    secret="...",                      # AES-256 passphrase (≥ 32 bytes)
    auth_manager=None,                 # AuthManager or None (default: JWT)
    balancer=None,                     # LoadBalancer or None (default: ROUND_ROBIN)
    reputation=None,                   # ReputationManager or None
    stress_config=None,                # StressTestConfig or None (uses defaults)
    task_timeout=30.0,                 # task timeout in seconds
    require_stress_pass=True,          # disconnect workers that fail stress test
    validate_frame_tokens=True,        # validate JWT on every data frame
    use_uvloop=False,                  # use uvloop event loop
    num_processes=1,                   # number of processes (Linux only for > 1)
)
```

### Key methods

```python
# Register a task handler
@server.handler("route_name")
async def my_handler(payload: dict) -> dict:
    return {"result": ...}

# Dispatch a task to a worker (must be called from the same event loop)
result = await server.dispatch("route_name", {"key": "value"})

# Dispatch with strategy / routing overrides
result = await server.dispatch(
    "route_name", payload,
    strategy=BalancingStrategy.FASTEST,
    client_id="user-123",   # used by IP_HASH strategy
    timeout=5.0,            # per-call timeout override
)

# Introspection
server.connected_workers        # list[str] — currently connected worker IDs
server.all_stats()              # list[dict] — full stats for all workers
server.worker_stats("worker-1") # dict | None — stats for one worker

# Lifecycle
server.run()                    # blocks; forks if num_processes > 1
server.stop()                   # graceful shutdown (from the same event loop)

# Thread-safe API (when server is started via run_in_thread)
server.run_in_thread().wait_ready()
result = server.dispatch_threadsafe("echo", {...})
server.stop_thread()
```

---

## 5. ZerWorker

### Constructor

```python
ZerWorker(
    url="ws://localhost:9000",   # server WebSocket URL
    worker_id="unique-id",       # unique identifier
    secret="...",                # same secret as the server
    token="...",                 # authentication token
    token_type=TokenType.JWT,    # token type
    reconnect=True,              # automatically reconnect on disconnect
    reconnect_delay=5.0,         # delay before reconnect (seconds)
    ping_interval=30.0,          # heartbeat interval (seconds)
    use_uvloop=False,            # use uvloop event loop
)
```

### Key methods

```python
# Register a task handler
@worker.handler("route_name")
async def my_handler(payload: dict) -> dict:
    # payload — data from server.dispatch(...)
    # returned dict — sent back as the result
    return {"result": ...}

# Start the worker (blocks until disconnected)
await worker.start()

# Stop the worker
worker.stop()
```

### Worker lifecycle

```
start() → connect → AUTH → stress test → ACTIVE → handle tasks
                                                  ↕
                                         HEARTBEAT every N sec
                                                  ↓
                                       disconnected → reconnect (if enabled)
```

---

## 6. Authentication

zernode supports 4 token types. The server can accept all 4 simultaneously via `AuthManager`.

### JWT (default)

```python
from zernode.auth import JWTValidator

validator = JWTValidator(
    secret="my-secret-key-at-least-32-bytes+!",
    ttl=3600,           # token lifetime (seconds)
    algorithm="HS256",
)

# Generate a token for a worker
token = validator.generate(worker_id="w1")

# Validate (the server does this automatically)
claims = validator.validate(token)  # → {"worker_id": "w1", "exp": ..., "iat": ...}
```

**When to use:** the primary scenario. JWT carries a cryptographic signature and TTL — safe even over untrusted networks.

### API Key

```python
from zernode.auth import APIKeyValidator

validator = APIKeyValidator()
token = validator.generate(worker_id="w1")
# token is a UUID; stored server-side as a SHA-256 hash
```

**When to use:** static, long-lived workers where key rotation is preferred over JWT expiry.

### HMAC

```python
from zernode.auth import HMACValidator

validator = HMACValidator(secret="my-secret-key-at-least-32-bytes+!")
token = validator.generate(worker_id="w1")
# each token is unique (timestamp + nonce + HMAC-SHA256 signature)
# replay protection is built in

worker = ZerWorker(
    url="ws://localhost:9000",
    worker_id="w1",
    secret="...",
    token=token,
    token_type=TokenType.HMAC,
    token_provider=lambda: validator.generate(worker_id="w1"),
)
```

**When to use:** high-security scenarios requiring protection against token interception and replay attacks.

### Bearer

```python
from zernode.auth import BearerValidator

validator = BearerValidator()
token = validator.generate(worker_id="w1", ttl=300)
# opaque token with TTL, stored in memory
```

**When to use:** integration with external systems that issue opaque tokens.

### Multiple token types on one server

```python
from zernode.auth import AuthManager, JWTValidator, APIKeyValidator, HMACValidator, BearerValidator

auth = (
    AuthManager()
    .add_validator(JWTValidator(secret="..."))
    .add_validator(APIKeyValidator())
    .add_validator(HMACValidator(secret="..."))
    .add_validator(BearerValidator())
    # tries each validator in order until one succeeds
)

server = ZerServer(secret="...", auth_manager=auth)
```

---

## 7. Encryption

Every message body is encrypted with **AES-256-GCM** using a unique random nonce per call.

```python
from zernode.crypto import AESCipher, derive_key, cipher_from_passphrase

# Option 1: derive key from passphrase (PBKDF2-HMAC-SHA256, 200k iterations)
key, salt = derive_key("my-passphrase")
cipher    = AESCipher(key)

# Option 2: convenience factory
cipher, salt = cipher_from_passphrase("my-passphrase")

# Encrypt / decrypt
ciphertext = cipher.encrypt("Hello, World!")
plaintext  = cipher.decrypt(ciphertext)

# Any modification to ciphertext → EncryptionError (GCM auth tag fails)
```

**Properties:**
- Every `encrypt()` call generates a random 96-bit nonce → identical plaintext produces different ciphertext
- GCM authentication tag guarantees integrity — any tampering raises `EncryptionError`
- `derive_key()` is deterministic for a fixed salt — server and worker derive the same AES key from the same passphrase

---

## 8. Load balancing

### 7 strategies

```python
from zernode.balancer import LoadBalancer, BalancingStrategy

balancer = LoadBalancer(
    strategy=BalancingStrategy.ROUND_ROBIN,          # default
    weights={"w1": 1.0, "w2": 2.0, "w3": 3.0},     # used by WEIGHTED
)

server = ZerServer(balancer=balancer, ...)
```

| Strategy | Algorithm | Best for |
|----------|-----------|----------|
| `ROUND_ROBIN` | Strict circular rotation | Uniform tasks, identical workers |
| `RANDOM` | Uniform random pick | When no load information is available |
| `LEAST_CONNECTIONS` | Fewest in-flight tasks | Tasks with variable execution time |
| `FASTEST` | Lowest EMA latency | Workers with different hardware capabilities |
| `WEIGHTED` | Weighted probability | Mixed hardware (GPU vs CPU workers) |
| `REPUTATION` | Reputation-weighted probability | Adaptive production routing |
| `IP_HASH` | Deterministic hash on `client_id` | Sticky sessions, stateful workers |

### Per-call strategy override

```python
# Default strategy
result = await server.dispatch("task", payload)

# Override for a specific call
result = await server.dispatch(
    "task", payload,
    strategy=BalancingStrategy.IP_HASH,
    client_id="user-42",  # all requests from user-42 → same worker
)
```

---

## 9. Worker stress testing

Before a worker can receive real tasks the server automatically runs a **stress test** — measuring latency and throughput.

### Configuration

```python
from zernode.stress import StressTestConfig

config = StressTestConfig(
    latency_pings=20,        # number of ping-pong latency measurements
    throughput_messages=100, # messages for throughput measurement
    pass_threshold=0.60,     # minimum composite score [0.0, 1.0]
    custom_weight=0.0,       # weight of custom benchmarks in the final score
    custom_benchmarks=[],    # list of CustomBenchmark instances
)

server = ZerServer(
    stress_config=config,
    require_stress_pass=True,  # disconnect workers that fail
)
```

### Custom benchmarks

```python
from zernode.stress import CustomBenchmark
from zernode.benchmarks import fp32_benchmark, memory_benchmark, cpu_benchmark

# Built-in benchmark factories
config = StressTestConfig(
    custom_weight=0.4,
    custom_benchmarks=[
        fp32_benchmark(),      # FP32 multiply-accumulate ops per second
        memory_benchmark(),    # memory bandwidth
        cpu_benchmark(),       # integer operations
    ],
)

# Write your own benchmark
async def my_benchmark(ping_fn) -> float:
    """
    ping_fn() — sends one ping to the worker and returns a coroutine.
    Return a float in [0.0, 1.0] — a normalised score.
    """
    import time
    deadline = time.monotonic() + 1.0
    count = 0
    while time.monotonic() < deadline:
        await ping_fn()
        count += 1
    return min(1.0, count / 500.0)  # 500 RPS = score 1.0

config = StressTestConfig(
    custom_benchmarks=[
        CustomBenchmark(
            name="my_speed",
            fn=my_benchmark,
            weight=1.0,
            description="My custom performance metric",
        )
    ]
)
```

### Disabling the stress test

```python
# Minimal stress test — completes as fast as possible
fast_config = StressTestConfig(
    latency_pings=1,
    throughput_messages=1,
    pass_threshold=0.0,  # always passes
)

server = ZerServer(stress_config=fast_config, require_stress_pass=False)
```

---

## 10. Worker reputation

Every worker accumulates a **composite score** in [0.0, 1.0]:

```
score = w_success * success_rate
      + w_latency * latency_score
      + w_uptime  * uptime_score
      + w_stress  * stress_score
```

### Configuration

```python
from zernode import ReputationManager

reputation = ReputationManager(
    w_success=0.60,          # weight of task success rate
    w_latency=0.20,          # weight of latency score
    w_uptime=0.10,           # weight of uptime (no downtime periods)
    w_stress=0.10,           # weight of stress test result
    suspend_threshold=0.40,  # score < threshold → worker suspended
    on_suspend=my_callback,  # called when a worker is suspended
)

server = ZerServer(reputation=reputation)
```

### Suspension callback

```python
def on_suspend(worker_id: str, score: float) -> None:
    print(f"Worker {worker_id} suspended (score={score:.2f})")
    # send an alert, write to DB, etc.

reputation = ReputationManager(on_suspend=on_suspend)
```

### Manual management

```python
# Get stats for a worker
stats = server.reputation.get("worker-1")
print(stats.status)            # WorkerStatus.ACTIVE / SUSPENDED / etc.
print(stats.tasks_completed)
print(stats.avg_latency)

# Get the composite score
score = server.reputation.score("worker-1")  # float [0.0, 1.0]

# Manually lift a suspension
server.reputation.unsuspend("worker-1")

# Iterate all workers
for s in server.all_stats():
    print(s["worker_id"], s["status"], s["tasks_completed"])
```

### Worker statuses

| Status | Description |
|--------|-------------|
| `PENDING` | Registered, stress test not started yet |
| `TESTING` | Stress test in progress |
| `ACTIVE` | Healthy, receives tasks |
| `SUSPENDED` | Score below threshold — no tasks assigned |
| `OFFLINE` | Disconnected |

---

## 11. Scaling

### Single process (development / low load)

```python
server = ZerServer(port=9000, secret="...", use_uvloop=True)
server.run()
```

### Multiple processes on one machine (Linux)

```python
import os
from zernode import ZerServer

server = ZerServer(
    host="0.0.0.0",
    port=9000,
    secret="...",
    num_processes=os.cpu_count(),  # fork N processes
    use_uvloop=True,
)

@server.handler("task")
async def task(payload): return payload

server.run()  # os.fork() + SO_REUSEPORT → kernel balances connections
```

**How it works:**
1. `server.run()` calls `os.fork()` before the event loop starts (safe)
2. All N processes bind the same port via `SO_REUSEPORT`
3. The Linux kernel distributes incoming connections between processes (round-robin)
4. Each process has its own GIL + uvloop + CPU core
5. Linear RPS scaling: 4 cores ≈ 4× throughput
6. `Ctrl-C` → SIGTERM to all child processes → clean shutdown

> ⚠️ **Limitation:** `num_processes > 1` requires Linux (uses `os.fork()` + `SO_REUSEPORT`). On macOS/Windows use `num_processes=1`.

### Multiple servers + nginx (any OS)

```nginx
upstream zernode {
    server 127.0.0.1:9000;
    server 127.0.0.1:9001;
    server 127.0.0.1:9002;
    server 127.0.0.1:9003;
}

server {
    listen 80;
    location / {
        proxy_pass http://zernode;
        proxy_http_version 1.1;
        proxy_set_header Upgrade    $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

```bash
python server.py --port 9000 &
python server.py --port 9001 &
python server.py --port 9002 &
python server.py --port 9003 &
```

### Workers on separate machines

```python
# Worker on machine 192.168.1.10
worker = ZerWorker(
    url="ws://192.168.1.1:9000",  # server address
    worker_id="gpu-worker-01",
    secret="...",
    token=token,
    reconnect=True,               # auto-reconnect
    reconnect_delay=5.0,
)
```

Workers can run anywhere — on the same LAN, in the cloud, inside Docker containers. They only need WebSocket access to the server.

---

## 12. Thread-safe API

Use this API when you need to call `dispatch` from synchronous code or from a different thread:

```python
import threading
from zernode import ZerServer

server = ZerServer(secret="...", use_uvloop=True)

@server.handler("echo")
async def echo(p): return p

# Start in a background daemon thread (single process — no fork)
server.run_in_thread().wait_ready()

# Blocking call from any OS thread
def my_thread():
    result = server.dispatch_threadsafe("echo", {"x": 1})
    print(result)

t = threading.Thread(target=my_thread)
t.start()
t.join()

# From asyncio via asyncio.to_thread (avoids blocking the event loop)
import asyncio
result = await asyncio.to_thread(
    server.dispatch_threadsafe, "echo", {"x": 1}
)

server.stop_thread()
```

> ⚠️ `dispatch_threadsafe()` must **not** be called directly from the asyncio event-loop thread — use `asyncio.to_thread()` or call it from a regular OS thread.

---

## 13. Error handling

```python
from zernode.exceptions import (
    WorkerNotFound,       # no active workers available
    TaskTimeout,          # worker did not respond in time
    AuthenticationError,  # invalid token
    EncryptionError,      # decryption failed (data was tampered)
    StressTestFailed,     # worker failed the stress test
    ProtocolError,        # protocol violation
)

try:
    result = await server.dispatch("task", payload)
except WorkerNotFound:
    # All workers are disconnected or suspended
    # → ensure at least one worker is running
    pass
except TaskTimeout:
    # Worker accepted the task but didn't return a result within task_timeout
    # → increase task_timeout or investigate the worker
    pass
```

### Timeout recommendations

```python
server = ZerServer(
    task_timeout=30.0,  # global default timeout
)

# Per-call override
result = await server.dispatch("slow_task", payload, timeout=120.0)
result = await server.dispatch("fast_task", payload, timeout=2.0)
```

---

## 14. Pros and cons

### ✅ Pros

**Simple API**
```python
server.run()                          # zero-config startup
result = await server.dispatch(...)   # send a task — one line
@worker.handler("route")             # register a handler
```

**Security out of the box**
- AES-256-GCM encryption for all traffic
- JWT / HMAC / API Key / Bearer authentication
- Replay attack protection (HMAC)
- Tamper detection (GCM authentication tag)

**Adaptive routing**
- 7 load-balancing strategies
- Reputation system automatically removes unhealthy workers
- Sticky sessions via IP_HASH

**Built-in QoS**
- Stress test at connection time — a weak worker never enters the pool
- Automatic suspension on performance degradation
- EMA latency tracking for the FASTEST strategy

**Scaling**
- Vertical: `num_processes=os.cpu_count()` — one line, linear RPS growth
- Horizontal: workers connect from any machine over WebSocket
- Hybrid: multiple server processes + workers on different nodes

**Topology-agnostic**
- Workers can be on the same host, in a LAN, or in the cloud
- Workers reconnect automatically after a network interruption
- Workers can be added or removed at runtime without restarting the server

---

### ❌ Cons

**Single point of failure**
- If the server goes down, tasks cannot be routed
- No built-in server-side failover
- Mitigation: multiple servers + nginx/haproxy + a shared task queue

**No task persistence**
- Pending tasks are lost if the server restarts
- No built-in queue (unlike Celery / RabbitMQ)
- Mitigation: add a queue layer (Redis Streams, RabbitMQ) in front of the server

**State is isolated between processes**
- With `num_processes > 1` each fork has its own `_workers` dict
- A worker connected to process 1 is not visible from process 2
- `server.dispatch()` cannot be called from the parent process after forking
- Mitigation: dispatch from inside the worker or via a WebSocket client

**WebSocket-only transport**
- No built-in HTTP REST / gRPC / raw TCP support
- Mitigation: add a FastAPI / aiohttp layer on top

**Static routing topology**
- One server instance only knows about its own workers
- No built-in service discovery
- Mitigation: external registry (Consul, etcd)

**Linux-only multi-process**
- `num_processes > 1` relies on `os.fork()` + `SO_REUSEPORT`
- On macOS/Windows: use `num_processes=1`
- Mitigation on other OSes: run multiple scripts manually + nginx

---

## 15. When to use

### ✅ Good fit

**Distributed computing**
```
Client → [server] → [GPU worker 1, GPU worker 2, CPU worker]
```
Server routes tasks to the right worker. Perfect for ML inference, rendering, data transformation.

**Microservice pool**
```
API Gateway → ZerServer → [auth-worker, payment-worker, notification-worker]
```
Each worker is an isolated service. Automatic failover via the reputation system.

**On-demand task execution**
Workers spin up when needed (e.g. in Docker), connect to the server, process tasks, and disconnect.

**Edge computing**
Workers at edge nodes, server in the centre. Tasks are routed to the nearest / fastest worker.

### ❌ Not a good fit

| Scenario | Better alternative |
|----------|--------------------|
| Guaranteed task delivery | Celery + RabbitMQ / Redis |
| Persistent queues | Apache Kafka / RabbitMQ |
| Hundreds of thousands of connections | Specialised message brokers |
| Simple HTTP API | FastAPI / Flask |
| Fan-out (broadcast to all workers) | NATS / Redis Pub/Sub |

---

## 16. Anti-patterns

### ❌ Secret shorter than 32 bytes

```python
# Wrong — less than 32 bytes → InsecureKeyLengthWarning from PyJWT
server = ZerServer(secret="short")

# Correct
server = ZerServer(secret="my-production-secret-key-32-bytes+!")
```

### ❌ Calling dispatch() from the wrong event loop

```python
# Wrong — server runs in a thread, dispatch() creates a Future in a different loop
server.run_in_thread()
await server.dispatch("echo", {})  # deadlock!

# Correct option A — server and dispatcher share the same loop
server_task = asyncio.create_task(server.start())
result = await server.dispatch("echo", {})  # ✓

# Correct option B — thread-safe API
server.run_in_thread().wait_ready()
result = await asyncio.to_thread(server.dispatch_threadsafe, "echo", {})  # ✓
```

### ❌ Calling dispatch() after fork

```python
# Wrong — server.run() forks; the parent has no workers registered
server = ZerServer(num_processes=4)
server.run()  # forks here
result = await server.dispatch(...)  # WorkerNotFound — parent's _workers is empty!

# Correct — dispatch from workers themselves or via a WebSocket client
```

### ❌ CPU-heavy work directly in an async handler

```python
# Wrong — blocks the event loop for the duration of the computation
@worker.handler("heavy")
async def heavy(payload):
    result = heavy_cpu_computation(payload)  # blocks for seconds
    return result

# Correct — offload to a thread pool executor
import asyncio

@worker.handler("heavy")
async def heavy(payload):
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, heavy_cpu_computation, payload)
    return result
```

### ❌ Not handling WorkerNotFound

```python
# Wrong — will raise an unhandled exception if no workers are available
result = await server.dispatch("task", payload)

# Correct
try:
    result = await server.dispatch("task", payload)
except WorkerNotFound:
    # retry, enqueue, or return an error to the caller
    raise HTTPException(503, "No workers available")
```

### ❌ Disabling frame-token validation on public networks

```python
# Wrong for public-facing deployments
server = ZerServer(validate_frame_tokens=False)  # unsafe!

# Only safe on fully trusted internal networks
server = ZerServer(
    validate_frame_tokens=False,  # only if the network is completely trusted
    host="127.0.0.1",             # and bind to localhost only
)
```

---

## 17. Parameter reference

### ZerServer

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `host` | str | `"0.0.0.0"` | Bind address |
| `port` | int | `9000` | Bind port |
| `secret` | str | — | AES-256 passphrase (≥ 32 bytes) |
| `auth_secret` | str? | `secret` | Signing secret for default JWT/HMAC validators |
| `auth_manager` | AuthManager? | JWT | Authentication manager |
| `balancer` | LoadBalancer? | ROUND_ROBIN | Load balancer |
| `reputation` | ReputationManager? | default | Reputation manager |
| `stress_config` | StressTestConfig? | default | Stress test configuration |
| `task_timeout` | float | `30.0` | Task timeout (seconds) |
| `require_stress_pass` | bool | `True` | Disconnect workers that fail stress test |
| `validate_frame_tokens` | bool | `True` | Validate JWT on every data frame |
| `use_uvloop` | bool | `False` | Use uvloop event loop (+15 % RPS) |
| `num_processes` | int | `1` | Number of forked processes (Linux only for > 1) |

### ZerWorker

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `url` | str | — | Server WebSocket URL |
| `worker_id` | str | — | Unique identifier |
| `secret` | str | — | AES-256 passphrase (same as server) |
| `token` | str | — | Authentication token |
| `token_type` | TokenType | JWT | Token type |
| `token_provider` | Callable? | None | Fresh token per frame (needed for HMAC and short JWT TTL) |
| `reconnect` | bool | `True` | Auto-reconnect on disconnect |
| `reconnect_delay` | float | `5.0` | Delay before reconnect (seconds) |
| `ping_interval` | float | `30.0` | Heartbeat interval (seconds) |
| `use_uvloop` | bool | `False` | Use uvloop event loop |
