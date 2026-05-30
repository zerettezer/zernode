# zernode — Examples

A collection of runnable examples that cover every major feature of the library.

## Prerequisites

```bash
pip install -r requirements.txt
```

---

## Examples

| # | Directory | What it shows |
|---|-----------|---------------|
| 1 | [`01_basic_echo/`](01_basic_echo/) | Minimal server + worker: echo task |
| 2 | [`02_multiple_workers/`](02_multiple_workers/) | Multiple workers, round-robin balancing |
| 3 | [`03_auth_types/`](03_auth_types/) | JWT · API Key · HMAC · Bearer tokens |
| 4 | [`04_balancing_strategies/`](04_balancing_strategies/) | All seven `BalancingStrategy` modes |
| 5 | [`05_custom_stress_test/`](05_custom_stress_test/) | Custom benchmarks in the stress test |
| 6 | [`06_reputation_monitoring/`](06_reputation_monitoring/) | Reputation scoring, suspension & recovery |
| 7 | [`07_crypto_standalone/`](07_crypto_standalone/) | AES-256-GCM cipher used on its own |
| 8 | [`08_benchmark_rps/`](08_benchmark_rps/) | RPS benchmark · threading model · `run_in_thread()` |

---

## Concurrency model

zernode runs on a **single asyncio event loop** (one OS thread).  All I/O is
non-blocking, so thousands of WebSocket connections are multiplexed
cooperatively — the same model as Node.js.

| Scenario | API | Notes |
|----------|-----|-------|
| Pure asyncio | `await server.dispatch(…)` | Most efficient — ~3 700 RPS on a laptop |
| Background thread | `server.run_in_thread()` | Lets you use the server from sync code |
| Sync callers | `server.dispatch_threadsafe(…)` | Call from any OS thread via thread pool |
| Multi-core | N processes + nginx/HAProxy | Each process has its own event loop |

---

## How to run

Every example folder contains a `run.py` that starts the server and one or
more workers in the same process (using `asyncio.TaskGroup`), dispatches a
few tasks, prints results and shuts down cleanly.

```bash
cd examples/01_basic_echo
python run.py
```


