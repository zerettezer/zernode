# zernode

> Encrypted WebSocket server-worker framework with built-in auth, load balancing, stress testing, and reputation management.

```python
from zernode import ZerServer
import os

server = ZerServer(
    port=9000,
    secret="my-production-secret-key-32-bytes+!",
    num_processes=os.cpu_count(),   # all CPU cores, Linux
    use_uvloop=True,                # +15% RPS
)

@server.handler("echo")
async def echo(payload: dict) -> dict:
    return payload

server.run()
```

---

## Features

- **Encrypted transport** — AES-256-GCM on every message, unique nonce per call
- **4 auth methods** — JWT · API Key · HMAC-SHA256 · Bearer, all stackable on one server
- **7 balancing strategies** — Round-Robin · Random · Least-Connections · Fastest · Weighted · Reputation · IP-Hash
- **Stress test at connect** — workers are benchmarked before entering the pool
- **Reputation system** — automatic suspension of degrading workers, configurable weights
- **Multi-core** — `num_processes=N` forks N processes on the same port via `SO_REUSEPORT` (Linux)
- **Zero config** — sane defaults for everything; override only what you need

---

## Installation

```bash
pip install websockets pyjwt cryptography
pip install uvloop          # optional — +15% RPS via libuv
```

---

## Quick start

### Server

```python
# server.py
import os
from zernode import ZerServer

server = ZerServer(
    host="0.0.0.0",
    port=9000,
    secret="my-production-secret-key-32-bytes+!",
    num_processes=os.cpu_count(),
    use_uvloop=True,
)

@server.handler("add")
async def add(payload: dict) -> dict:
    return {"result": payload["a"] + payload["b"]}

server.run()   # Ctrl-C → clean shutdown of all forked processes
```

### Worker

```python
# worker.py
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

@worker.handler("add")
async def add(payload: dict) -> dict:
    return {"result": payload["a"] + payload["b"]}

asyncio.run(worker.start())
```

### Dispatch

```python
# From the same process (server and dispatcher share the event loop)
import asyncio
from zernode import ZerServer

async def main():
    server = ZerServer(secret="my-production-secret-key-32-bytes+!")

    @server.handler("add")
    async def add(p): return {"result": p["a"] + p["b"]}

    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.3)   # wait for socket to bind

    # ... start a worker ...

    result = await server.dispatch("add", {"a": 3, "b": 4})
    print(result)   # {'result': 7}

asyncio.run(main())
```

---

## Authentication

All four types can be accepted simultaneously on one server:

```python
from zernode.auth import AuthManager, JWTValidator, APIKeyValidator, HMACValidator, BearerValidator

auth = (
    AuthManager()
    .add_validator(JWTValidator(secret="..."))
    .add_validator(APIKeyValidator())
    .add_validator(HMACValidator(secret="..."))
    .add_validator(BearerValidator())
)

server = ZerServer(secret="...", auth_manager=auth)
```

The default validators sign JWTs and HMAC tokens with `auth_secret`.
Set `auth_secret` to a different value from `secret` so workers that know
the encryption passphrase cannot mint tokens:

```python
server = ZerServer(secret="...", auth_secret="separate-signing-secret-32b")
```

| Type | How |
|------|-----|
| **JWT** | `JWTValidator(secret).generate(worker_id="w1")` |
| **API Key** | `APIKeyValidator().generate(worker_id="w1")` |
| **HMAC** | `HMACValidator(secret).generate(worker_id="w1")` with `token_provider` on the worker |
| **Bearer** | `BearerValidator().generate(worker_id="w1", ttl=300)` |

---

## Load balancing

```python
from zernode.balancer import LoadBalancer, BalancingStrategy

server = ZerServer(
    balancer=LoadBalancer(
        strategy=BalancingStrategy.WEIGHTED,
        weights={"gpu-worker": 4.0, "cpu-worker": 1.0},
    ),
    ...
)

# Override per call
result = await server.dispatch(
    "task", payload,
    strategy=BalancingStrategy.IP_HASH,
    client_id="user-42",   # always routes to the same worker
)
```

| Strategy | Description |
|----------|-------------|
| `ROUND_ROBIN` | Strict circular rotation |
| `RANDOM` | Uniform random pick |
| `LEAST_CONNECTIONS` | Fewest in-flight tasks |
| `FASTEST` | Lowest EMA latency |
| `WEIGHTED` | Probability proportional to weight |
| `REPUTATION` | Probability proportional to score |
| `IP_HASH` | Deterministic sticky routing |

---

## Reputation & automatic suspension

```python
from zernode import ReputationManager

def on_suspend(worker_id: str, score: float) -> None:
    print(f"Worker {worker_id} suspended — score={score:.2f}")

server = ZerServer(
    reputation=ReputationManager(
        w_success=0.60,          # task success rate
        w_latency=0.20,          # latency score
        w_uptime=0.10,           # uptime
        w_stress=0.10,           # stress test result
        suspend_threshold=0.40,  # score < threshold → suspended
        on_suspend=on_suspend,
    ),
    ...
)

# Manual unsuspend
server.reputation.unsuspend("worker-1")
```

---

## Stress testing

Workers are benchmarked at connect time. Only workers that pass enter the task pool.

```python
from zernode.stress import StressTestConfig, CustomBenchmark
from zernode.benchmarks import fp32_benchmark, memory_benchmark

async def my_benchmark(ping_fn) -> float:
    import time
    deadline = time.monotonic() + 1.0
    count = 0
    while time.monotonic() < deadline:
        await ping_fn()
        count += 1
    return min(1.0, count / 500.0)   # 500 RPS = score 1.0

server = ZerServer(
    stress_config=StressTestConfig(
        latency_pings=20,
        throughput_messages=100,
        pass_threshold=0.60,
        custom_weight=0.40,
        custom_benchmarks=[
            fp32_benchmark(),
            memory_benchmark(),
            CustomBenchmark(name="rps", fn=my_benchmark, weight=1.0),
        ],
    ),
    ...
)
```

---

## Scaling

### All cores on one machine (Linux)

```python
server = ZerServer(
    port=9000,
    secret="...",
    num_processes=os.cpu_count(),   # os.fork() + SO_REUSEPORT
    use_uvloop=True,
)
server.run()
```

`os.fork()` is called **before** the event loop starts (safe). The kernel distributes incoming connections between all N processes. Each process has its own GIL + event loop + CPU core → linear RPS scaling.

> `num_processes > 1` requires **Linux**. On macOS/Windows keep `num_processes=1`.

### Multiple machines

```python
# Worker on a remote GPU machine
worker = ZerWorker(
    url="ws://server-host:9000",
    worker_id="gpu-node-01",
    secret="...",
    token=token,
    reconnect=True,
)
```

Workers reconnect automatically if the network drops.

### Thread-safe API (synchronous callers)

```python
server.run_in_thread().wait_ready()

# Blocking call from any OS thread
result = server.dispatch_threadsafe("echo", {"x": 1})

# From asyncio without blocking the loop
result = await asyncio.to_thread(server.dispatch_threadsafe, "echo", {"x": 1})

server.stop_thread()
```

---

## Encryption

```python
from zernode.crypto import cipher_from_passphrase

cipher, salt = cipher_from_passphrase("my-passphrase")
ct = cipher.encrypt('{"key": "value"}')
pt = cipher.decrypt(ct)   # any tampering → EncryptionError
```

- **AES-256-GCM** — authenticated encryption; tamper-detection built in
- **Random 96-bit nonce** per call — same plaintext → different ciphertext every time
- **PBKDF2-HMAC-SHA256** key derivation (200 000 iterations)

---

## Error handling

```python
from zernode.exceptions import WorkerNotFound, TaskTimeout, EncryptionError

try:
    result = await server.dispatch("task", payload, timeout=5.0)
except WorkerNotFound:
    pass   # no active workers
except TaskTimeout:
    pass   # worker didn't respond in time
```

---

## Examples

| # | Example | What it shows |
|---|---------|---------------|
| 01 | `examples/01_basic_echo/` | Minimal server + worker + dispatch |
| 02 | `examples/02_multiple_workers/` | 3 workers, round-robin distribution |
| 03 | `examples/03_auth_types/` | JWT / API Key / HMAC / Bearer |
| 04 | `examples/04_balancing_strategies/` | All 7 balancing strategies |
| 05 | `examples/05_custom_stress_test/` | Custom benchmark functions |
| 06 | `examples/06_reputation_monitoring/` | Suspension & unsuspend |
| 07 | `examples/07_crypto_standalone/` | AES-256-GCM standalone usage |
| 08 | `examples/08_benchmark_rps/` | RPS benchmark & multi-process scaling |

```bash
python examples/01_basic_echo/run.py
```

Full guide: [`docs/guide.md`](docs/guide.md)

---

## Requirements

| Package | Version |
|---------|---------|
| Python | ≥ 3.11 |
| websockets | ≥ 11.0 |
| PyJWT | ≥ 2.8 |
| cryptography | ≥ 41.0 |
| uvloop *(optional)* | ≥ 0.19 |

---

## License

MIT

