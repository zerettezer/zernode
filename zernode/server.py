"""
zernode.server — ZerServer: the WebSocket server.

Lifecycle
---------
1. Worker connects → auth handshake (token validated).
2. Stress test runs; worker is registered only if it passes.
3. Server routes tasks to workers via the configured load-balancing strategy.
4. Results are returned to the caller (via asyncio.Future).
5. Reputation is updated on every success/failure/timeout.

Public API
----------
Single process::

    server = ZerServer(host="0.0.0.0", port=9000, secret="my-aes-passphrase")

    @server.handler("greet")
    async def greet(payload: dict) -> dict:
        return {"hello": payload["name"]}

    server.run()

Multi-core (all processes on the same port, OS load-balances)::

    server = ZerServer(
        host="0.0.0.0",
        port=9000,
        secret="my-aes-passphrase",
        num_processes=4,
        use_uvloop=True,
        validate_frame_tokens=False,
    )

    @server.handler("greet")
    async def greet(payload: dict) -> dict:
        return {"hello": payload["name"]}

    server.run()
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from typing import Any, Callable, Awaitable

import websockets
from websockets.asyncio.server import ServerConnection, serve

from .auth import AuthManager, TokenType
from .balancer import LoadBalancer, BalancingStrategy
from .crypto import AESCipher, derive_key
from .exceptions import (
    AuthenticationError,
    StressTestFailed,
    WorkerNotFound,
    ProtocolError,
    TaskTimeout,
)
from .protocol import Frame, Message, MessageType, make_message
from .reputation import ReputationManager, WorkerStatus
from .stress import StressTester, StressTestConfig

logger = logging.getLogger("zernode.server")


# ---------------------------------------------------------------------------
# Internal worker handle
# ---------------------------------------------------------------------------

class _WorkerHandle:
    """Tracks a live WebSocket connection to a worker."""

    def __init__(self, worker_id: str, ws: ServerConnection) -> None:
        self.worker_id    = worker_id
        self.ws           = ws
        self.active_tasks = 0
        self.avg_latency  = 0.0
        self._lock        = asyncio.Lock()

    async def send_frame(self, frame: Frame) -> None:
        await self.ws.send(frame.to_json())


# ---------------------------------------------------------------------------
# ZerServer
# ---------------------------------------------------------------------------

class ZerServer:
    """
    High-level WebSocket server for the zernode framework.

    Parameters
    ----------
    host : str
        Bind address (default "0.0.0.0").
    port : int
        Bind port (default 9000).
    secret : str
        AES-256 passphrase used to encrypt all messages. Required.
    auth_secret : str | None
        Signing secret for the default JWT/HMAC validators. Give it a value
        different from *secret* so workers that know the encryption
        passphrase cannot mint tokens. Falls back to *secret* when omitted.
    auth_manager : AuthManager | None
        Pre-configured auth manager.  If None, a default one with JWT
        (using *auth_secret* as the signing key) is created automatically.
    balancer : LoadBalancer | None
        Pre-configured balancer (default: ROUND_ROBIN).
    reputation : ReputationManager | None
        Pre-configured reputation manager.
    stress_config : StressTestConfig | None
        Stress test parameters (None = use defaults).
    task_timeout : float
        Seconds to wait for a task result before raising TaskTimeout (default 30).
    require_stress_pass : bool
        If True (default), workers that fail the stress test are disconnected.
    token_type : TokenType
        Default token type to use for auth (default JWT).
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9000,
        secret: str | None = None,
        auth_secret: str | None = None,
        auth_manager: AuthManager | None = None,
        balancer: LoadBalancer | None = None,
        reputation: ReputationManager | None = None,
        stress_config: StressTestConfig | None = None,
        task_timeout: float = 30.0,
        require_stress_pass: bool = True,
        token_type: TokenType = TokenType.JWT,
        validate_frame_tokens: bool = True,
        use_uvloop: bool = False,
        num_processes: int = 1,
    ) -> None:
        """
        Parameters
        ----------
        validate_frame_tokens : bool
            If True (default), every incoming data frame is JWT-validated.
            Set to False for maximum throughput in trusted internal networks
            (auth still runs at connection time).
        use_uvloop : bool
            If True, install uvloop as the event loop policy before starting.
            Requires ``pip install uvloop``.  Gives ~15-20% throughput gain.
        num_processes : int
            Number of worker processes to spawn (default 1 = single process).
            When > 1, call :meth:`run` instead of ``asyncio.run(server.start())``.
            All processes share the same port via ``SO_REUSEPORT`` — the OS
            kernel load-balances connections between them.
            Linux only (uses ``os.fork()`` before the event loop starts).
        """
        if not isinstance(secret, str) or not secret:
            raise ValueError("ZerServer requires a non-empty secret.")
        if secret == "zernode-default-secret-CHANGE-ME":
            raise ValueError("Refusing to use the built-in placeholder secret.")

        self.host               = host
        self.port               = port
        self._secret            = secret
        self._auth_secret       = auth_secret or secret
        self.task_timeout       = task_timeout
        self.require_stress_pass = require_stress_pass
        self._token_type        = token_type
        self._validate_frame_tokens = validate_frame_tokens
        self._use_uvloop        = use_uvloop
        self.num_processes      = num_processes

        # AES cipher
        key, salt = derive_key(secret)
        self._cipher = AESCipher(key)
        logger.debug("AES-256-GCM cipher initialised (salt=%s)", salt.hex())

        # Auth
        self.auth = auth_manager or self._default_auth()

        # Balancer
        self.balancer = balancer or LoadBalancer(BalancingStrategy.ROUND_ROBIN)

        # Reputation
        self.reputation = reputation or ReputationManager(
            on_suspend=self._on_worker_suspended,
        )
        # wire reputation score_fn into balancer if strategy=REPUTATION
        self.balancer._score_fn = self.reputation.score

        # Stress tester
        self._stress_tester = StressTester(stress_config)

        # Internal state
        self._workers:  dict[str, _WorkerHandle] = {}   # id → handle
        # task_id -> (future, worker_id that owns the task)
        self._pending:  dict[str, tuple[asyncio.Future, str]] = {}
        self._handlers: dict[str, Callable]       = {}  # route → coroutine

        # Server-token cache: re-use the same JWT until it's about to expire
        # (avoids a jwt.encode() call on every outgoing frame)
        self._cached_token:  str   = ""
        self._cached_token_exp: float = 0.0   # unix timestamp of last refresh

        # asyncio event for clean shutdown
        self._stop_event = asyncio.Event()

        # Thread support
        self._thread: threading.Thread | None = None
        self._thread_loop: asyncio.AbstractEventLoop | None = None
        self._thread_ready = threading.Event()

    # ── handler registration ───────────────────────────────────────────────

    def handler(self, route: str):
        """
        Decorator to register a task handler on the server side.

        The handler receives the task payload dict and must return a dict.

        Example::

            @server.handler("add")
            async def add(payload: dict) -> dict:
                return {"result": payload["a"] + payload["b"]}
        """
        def decorator(fn: Callable[[dict], Awaitable[dict]]) -> Callable:
            self._handlers[route] = fn
            return fn
        return decorator

    # ── public: send task to a worker ─────────────────────────────────────

    async def dispatch(
        self,
        route: str,
        payload: dict | None = None,
        client_id: str = "",
        strategy: BalancingStrategy | None = None,
        timeout: float | None = None,
    ) -> dict:
        """
        Send a task to an available worker and await the result.

        Parameters
        ----------
        route : str
            Logical task name / route identifier.
        payload : dict | None
            Task data.
        client_id : str
            Client identifier used by IP_HASH strategy.
        strategy : BalancingStrategy | None
            Override the default balancing strategy for this call.
        timeout : float | None
            Per-call timeout override (seconds).

        Returns
        -------
        dict
            The result payload returned by the worker.

        Raises
        ------
        WorkerNotFound
            No active workers available.
        TaskTimeout
            Worker did not respond within the timeout.
        """
        active = self._active_workers()
        worker_id = self.balancer.select(active, client_id=client_id, strategy=strategy)
        handle    = self._workers[worker_id]

        task_id = str(uuid.uuid4())
        msg     = make_message(
            MessageType.TASK,
            payload={"route": route, "data": payload or {}},
            worker_id=worker_id,
        )
        msg.id = task_id

        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[task_id] = (future, worker_id)

        self.reputation.record_task_start(worker_id)
        handle.active_tasks += 1

        t0 = time.monotonic()
        try:
            frame = self._encode(msg, token=self._make_server_token())
            await handle.send_frame(frame)
            result = await asyncio.wait_for(future, timeout=timeout or self.task_timeout)
            lat = time.monotonic() - t0
            handle.active_tasks = max(0, handle.active_tasks - 1)
            handle.avg_latency  = 0.2 * lat + 0.8 * handle.avg_latency
            self.reputation.record_success(worker_id, lat)
            return result
        except asyncio.TimeoutError:
            handle.active_tasks = max(0, handle.active_tasks - 1)
            self.reputation.record_timeout(worker_id)
            self._pending.pop(task_id, None)
            raise TaskTimeout(task_id, timeout or self.task_timeout)
        except Exception:
            handle.active_tasks = max(0, handle.active_tasks - 1)
            self.reputation.record_failure(worker_id)
            self._pending.pop(task_id, None)
            if not future.done():
                future.cancel()
            raise

    # ── server lifecycle ───────────────────────────────────────────────────

    def run(self) -> None:
        """
        **Primary entry point** — start the server, optionally across multiple
        processes.

        * ``num_processes=1`` (default): equivalent to ``asyncio.run(server.start())``.
        * ``num_processes=N``: forks N-1 child processes **before** the event
          loop starts, then runs the server in every process on the same port
          using ``SO_REUSEPORT``.  The OS kernel load-balances new WebSocket
          connections between all N processes.

        Example::

            server = ZerServer(port=9000, secret="s3cr3t", num_processes=4,
                               use_uvloop=True, validate_frame_tokens=False)

            @server.handler("echo")
            async def echo(payload): return payload

            server.run()   # blocks; Ctrl+C shuts down all processes cleanly

        Linux only for ``num_processes > 1`` (uses ``os.fork()``).
        On macOS/Windows use ``num_processes=1`` and start multiple scripts.
        """
        if self.num_processes > 1:
            self._fork_and_run()
        else:
            self._run_event_loop(reuse_port=False)

    async def start(self) -> None:
        """
        Async entry point for single-process usage.

        For multi-process mode use :meth:`run` instead.
        """
        if self._use_uvloop:
            try:
                import uvloop
                uvloop.install()
                logger.debug("uvloop installed as asyncio event loop policy.")
            except ImportError:
                logger.warning("uvloop not installed — falling back to asyncio default loop.")
        logger.info("ZerServer starting on ws://%s:%d", self.host, self.port)
        async with serve(self._connection_handler, self.host, self.port):
            await self._stop_event.wait()
        logger.info("ZerServer stopped.")

    def stop(self) -> None:
        """Signal the server to shut down gracefully."""
        self._stop_event.set()

    # ── multiprocessing internals ──────────────────────────────────────────

    def _run_event_loop(self, reuse_port: bool = False) -> None:
        """Run the server's async loop in the current process."""
        async def _start() -> None:
            if self._use_uvloop:
                try:
                    import uvloop
                    uvloop.install()
                except ImportError:
                    pass
            pid = __import__("os").getpid()
            logger.info("[PID %d] ZerServer starting on ws://%s:%d", pid, self.host, self.port)
            kw = {"reuse_port": True} if reuse_port else {}
            async with serve(self._connection_handler, self.host, self.port, **kw):
                await self._stop_event.wait()
            logger.info("[PID %d] ZerServer stopped.", pid)

        if self._use_uvloop:
            try:
                import uvloop
                uvloop.run(_start())
                return
            except ImportError:
                pass
        asyncio.run(_start())

    def _reset_process_state(self) -> None:
        """Reset all asyncio/mutable state after os.fork() in a child process."""
        # Each child has its own connections — start clean.
        self._workers          = {}
        self._pending          = {}
        self._cached_token     = ""
        self._cached_token_exp = 0.0
        # asyncio.Event objects are not safe across fork; replaced in _run_event_loop
        self._stop_event       = asyncio.Event()
        self._thread           = None
        self._thread_loop      = None
        self._thread_ready     = threading.Event()

    def _fork_and_run(self) -> None:
        """
        Fork ``num_processes - 1`` child processes and run the server in all
        of them (including the parent) on the same port via ``SO_REUSEPORT``.
        """
        import os
        import signal as _signal

        children: list[int] = []

        def _terminate_children(sig, frame) -> None:  # noqa: ARG001
            self.stop()
            for pid in children:
                try:
                    os.kill(pid, _signal.SIGTERM)
                except ProcessLookupError:
                    pass

        _signal.signal(_signal.SIGINT,  _terminate_children)
        _signal.signal(_signal.SIGTERM, _terminate_children)

        for _ in range(self.num_processes - 1):
            pid = os.fork()
            if pid == 0:
                # ── child process ──────────────────────────────────────────
                children.clear()   # child is not responsible for any siblings
                _signal.signal(_signal.SIGINT,  _signal.SIG_DFL)
                _signal.signal(_signal.SIGTERM, _signal.SIG_DFL)
                self._reset_process_state()
                self._run_event_loop(reuse_port=True)
                os._exit(0)
            else:
                # ── parent keeps track ─────────────────────────────────────
                children.append(pid)
                logger.info("Spawned worker process PID=%d", pid)

        # Parent also runs the server.
        try:
            self._run_event_loop(reuse_port=True)
        finally:
            for pid in children:
                try:
                    os.kill(pid, _signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for pid in children:
                try:
                    os.waitpid(pid, 0)
                except ChildProcessError:
                    pass
            logger.info("All %d worker processes stopped.", self.num_processes)

    # ── connection handler ─────────────────────────────────────────────────

    async def _connection_handler(self, ws: ServerConnection) -> None:
        worker_id: str | None = None
        handle: _WorkerHandle | None = None
        try:
            worker_id = await self._handshake(ws)
            if worker_id is None:
                return

            handle = self._workers.get(worker_id)
            if handle is None or handle.ws is not ws:
                worker_id = None
                handle = None
                return

            # stress test
            passed = await self._run_stress_test(worker_id, handle)
            if not passed and self.require_stress_pass:
                await ws.close()
                if self._workers.get(worker_id) is handle:
                    self._workers.pop(worker_id, None)
                return

            self.reputation.set_status(worker_id, WorkerStatus.ACTIVE)
            logger.info("Worker '%s' is ACTIVE.", worker_id)

            await self._message_loop(worker_id, handle)

        except websockets.exceptions.ConnectionClosed:
            logger.info("Worker '%s' disconnected.", worker_id)
        except Exception as exc:
            logger.exception("Unexpected error for worker '%s': %s", worker_id, exc)
        finally:
            if worker_id:
                self._on_worker_disconnect(worker_id, handle)

    # ── auth handshake ─────────────────────────────────────────────────────

    async def _handshake(self, ws: ServerConnection) -> str | None:
        """
        Await an AUTH message from the newly connected worker.
        Returns worker_id on success, None on failure.
        """
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
        except asyncio.TimeoutError:
            logger.warning("Auth timeout — closing connection.")
            await ws.close()
            return None

        reserved_handle: _WorkerHandle | None = None
        reserved_wid: str | None = None
        try:
            frame = Frame.from_json(raw)
            if frame.type != MessageType.AUTH.value:
                raise ProtocolError(f"Expected AUTH, got {frame.type!r}")

            # validate token and derive identity only from signed claims
            claims = self.auth.validate(frame.token)
            token_wid = claims.get("worker_id") or claims.get("sub")
            if (
                not isinstance(token_wid, str)
                or not token_wid
                or token_wid == "__server__"
            ):
                raise AuthenticationError("Token does not identify a worker.")

            # decrypt authenticated body
            body = json.loads(self._cipher.decrypt(frame.enc, aad=frame.aad()))
            if not isinstance(body, dict):
                raise ProtocolError("AUTH body must be a JSON object.")
            body_wid = body.get("worker_id")
            if body_wid is not None and body_wid != token_wid:
                raise AuthenticationError("Worker ID does not match token.")
            wid = token_wid

            if wid in self._workers:
                raise AuthenticationError("Worker ID is already connected.")

            # Reserve identity atomically before awaiting the send.
            reserved_handle = _WorkerHandle(wid, ws)
            reserved_wid = wid
            self._workers[wid] = reserved_handle

            # register in reputation
            self.reputation.register(wid)
            self.reputation.set_status(wid, WorkerStatus.TESTING)

            # send AUTH_OK
            ok_msg = make_message(MessageType.AUTH_OK, {"worker_id": wid}, worker_id=wid)
            await ws.send(self._encode(ok_msg, token=self._make_server_token()).to_json())
            logger.info("Worker '%s' authenticated.", wid)
            return wid

        except AuthenticationError as exc:
            self._release_reservation(reserved_wid, reserved_handle)
            logger.warning("Auth failed: %s", exc)
            fail_msg = make_message(MessageType.AUTH_FAIL, {"reason": "Authentication failed."})
            try:
                await ws.send(self._encode(fail_msg, token="").to_json())
            except Exception:
                pass
            await ws.close()
            return None

        except Exception as exc:
            self._release_reservation(reserved_wid, reserved_handle)
            logger.exception("Handshake error: %s", exc)
            await ws.close()
            return None

    def _release_reservation(
        self, worker_id: str | None, handle: _WorkerHandle | None
    ) -> None:
        if (
            worker_id is not None
            and handle is not None
            and self._workers.get(worker_id) is handle
        ):
            self._workers.pop(worker_id, None)
            self.reputation.unregister(worker_id)

    # ── stress test ────────────────────────────────────────────────────────

    async def _run_stress_test(self, worker_id: str, handle: _WorkerHandle) -> bool:
        logger.info("Running stress test for worker '%s'…", worker_id)

        # Notify worker that stress test is starting
        start_msg = make_message(MessageType.STRESS_START, {}, worker_id=worker_id)
        await handle.send_frame(self._encode(start_msg, self._make_server_token()))

        # Define the ping function
        async def ping() -> float:
            ping_msg = make_message(MessageType.STRESS_PING, {"ts": time.time()}, worker_id=worker_id)
            t0 = time.monotonic()
            await handle.send_frame(self._encode(ping_msg, self._make_server_token()))
            # wait for pong
            raw   = await asyncio.wait_for(handle.ws.recv(), timeout=5.0)
            frame = Frame.from_json(raw)
            # Decrypt even though the payload is ignored: AAD authenticates
            # the frame header and ciphertext.
            self._cipher.decrypt(frame.enc, aad=frame.aad())
            if frame.type != MessageType.STRESS_PONG.value:
                raise ProtocolError(f"Expected STRESS_PONG, got {frame.type!r}")
            if frame.id != ping_msg.id:
                raise ProtocolError("STRESS_PONG id does not match STRESS_PING.")
            return time.monotonic() - t0

        result = await self._stress_tester.run(worker_id, ping)

        # Update reputation
        self.reputation.set_stress_result(worker_id, result.composite_score, result.passed)

        # Send result to worker
        result_msg = make_message(
            MessageType.STRESS_PASSED if result.passed else MessageType.STRESS_FAILED,
            result.to_dict(),
            worker_id=worker_id,
        )
        await handle.send_frame(self._encode(result_msg, self._make_server_token()))

        if result.passed:
            logger.info(
                "Worker '%s' PASSED stress test (score=%.2f).",
                worker_id, result.composite_score,
            )
        else:
            logger.warning(
                "Worker '%s' FAILED stress test (score=%.2f < threshold=%.2f).",
                worker_id, result.composite_score, self._stress_tester.config.pass_threshold,
            )
        return result.passed

    # ── main message loop ──────────────────────────────────────────────────

    async def _message_loop(self, worker_id: str, handle: _WorkerHandle) -> None:
        async for raw in handle.ws:
            try:
                await self._handle_raw(worker_id, handle, raw)
            except Exception as exc:
                logger.warning("Error processing message from '%s': %s", worker_id, exc)

    async def _handle_raw(self, worker_id: str, handle: _WorkerHandle, raw: str) -> None:
        frame = Frame.from_json(raw)

        # validate token (optional — can be disabled for trusted high-throughput deployments)
        if self._validate_frame_tokens:
            try:
                claims = self.auth.validate(frame.token)
            except AuthenticationError as exc:
                logger.warning("Token rejected from '%s': %s", worker_id, exc)
                return
            claim_wid = claims.get("worker_id") or claims.get("sub")
            if claim_wid is not None and claim_wid != worker_id:
                logger.warning(
                    "Token for '%s' used on connection '%s'.", claim_wid, worker_id
                )
                return

        # decrypt authenticated body
        body = json.loads(self._cipher.decrypt(frame.enc, aad=frame.aad()))
        if not isinstance(body, dict):
            logger.warning("Invalid body from '%s'.", worker_id)
            return
        msg  = Message.from_dict({**body, "id": frame.id, "type": frame.type})
        if msg.worker_id and msg.worker_id != worker_id:
            logger.warning(
                "Worker ID mismatch from '%s': body claims '%s'.",
                worker_id, msg.worker_id,
            )
            return

        match msg.type:
            case MessageType.RESULT:
                self._resolve_pending(msg.id, msg.payload, worker_id)

            case MessageType.ERROR:
                entry = self._pending.get(msg.id)
                if entry and entry[1] == worker_id:
                    self._pending.pop(msg.id, None)
                    future = entry[0]
                    if not future.done():
                        future.set_exception(
                            RuntimeError(msg.payload.get("error", "Worker error"))
                        )

            case MessageType.PING:
                pong = make_message(MessageType.PONG, {}, worker_id=worker_id)
                pong.id = msg.id
                await handle.send_frame(self._encode(pong, self._make_server_token()))

            case MessageType.HEARTBEAT:
                stats = self.reputation.get(worker_id)
                if stats:
                    stats.last_seen = time.time()

            case MessageType.TASK:
                # Server-side handlers (if registered)
                await self._execute_handler(handle, msg)

            case _:
                logger.debug("Unhandled message type '%s' from '%s'", msg.type, worker_id)

    async def _execute_handler(self, handle: _WorkerHandle, msg: Message) -> None:
        route = msg.payload.get("route", "")
        fn    = self._handlers.get(route)
        if fn is None:
            err_msg = make_message(
                MessageType.ERROR,
                {"error": f"No handler for route '{route}'"},
                worker_id=handle.worker_id,
            )
            err_msg.id = msg.id
            await handle.send_frame(self._encode(err_msg, self._make_server_token()))
            return
        try:
            result  = await fn(msg.payload.get("data", {}))
            res_msg = make_message(MessageType.RESULT, result, worker_id=handle.worker_id)
            res_msg.id = msg.id
            await handle.send_frame(self._encode(res_msg, self._make_server_token()))
        except Exception:
            logger.exception(
                "Server handler for route '%s' raised an error.", route
            )
            err_msg = make_message(
                MessageType.ERROR,
                {"error": "Server handler failed."},
                worker_id=handle.worker_id,
            )
            err_msg.id = msg.id
            await handle.send_frame(self._encode(err_msg, self._make_server_token()))

    # ── helpers ────────────────────────────────────────────────────────────

    def _active_workers(self) -> list[_WorkerHandle]:
        active = []
        for wid, handle in self._workers.items():
            stats = self.reputation.get(wid)
            if stats and stats.status == WorkerStatus.ACTIVE:
                active.append(handle)
        if not active:
            raise WorkerNotFound("No active workers available.")
        return active

    def _resolve_pending(self, task_id: str, payload: dict, worker_id: str = "") -> None:
        entry = self._pending.get(task_id)
        if entry is None:
            return
        future, owner = entry
        if worker_id and owner != worker_id:
            logger.warning(
                "Worker '%s' tried to resolve task '%s' owned by '%s'.",
                worker_id, task_id, owner,
            )
            return
        self._pending.pop(task_id, None)
        if not future.done():
            future.set_result(payload)

    def _encode(self, msg: Message, token: str) -> Frame:
        frame = Frame(id=msg.id, type=msg.type.value, enc="", token=token)
        frame.enc = self._cipher.encrypt(msg.to_json(), aad=frame.aad())
        return frame

    def _make_server_token(self) -> str:
        """Return a cached server JWT, regenerating only when it's about to expire."""
        now = time.monotonic()
        if self._cached_token and now < self._cached_token_exp:
            return self._cached_token
        try:
            token = self.auth.generate(self._token_type, worker_id="__server__")
            validator = self.auth.get_validator(self._token_type)
            ttl = getattr(validator, "_ttl", 3_600)
            # Refresh ~60 s before the token's TTL.
            self._cached_token     = token
            self._cached_token_exp = now + max(1, ttl - 60)
            return token
        except Exception:
            return ""

    def _on_worker_disconnect(
        self, worker_id: str, handle: _WorkerHandle | None = None
    ) -> None:
        if handle is not None and self._workers.get(worker_id) is not handle:
            return
        self._workers.pop(worker_id, None)
        self.reputation.record_disconnect(worker_id)
        # fail pending tasks that belong to this worker only
        for task_id, (future, owner) in list(self._pending.items()):
            if owner != worker_id:
                continue
            self._pending.pop(task_id, None)
            if not future.done():
                future.set_exception(WorkerNotFound(f"Worker '{worker_id}' disconnected."))
        logger.info("Worker '%s' removed.", worker_id)

    def _on_worker_suspended(self, worker_id: str, score: float) -> None:
        logger.warning(
            "Worker '%s' suspended (reputation score=%.2f).", worker_id, score
        )

    def _default_auth(self) -> AuthManager:
        from .auth import JWTValidator, APIKeyValidator, HMACValidator, BearerValidator
        if self._auth_secret == self._secret:
            logger.warning(
                "auth_secret equals secret; set auth_secret to a different value "
                "so workers cannot mint tokens."
            )
        return (
            AuthManager()
            .add_validator(JWTValidator(secret=self._auth_secret))
            .add_validator(APIKeyValidator())
            .add_validator(HMACValidator(secret=self._auth_secret))
            .add_validator(BearerValidator())
        )

    # ── introspection ──────────────────────────────────────────────────────

    @property
    def connected_workers(self) -> list[str]:
        return list(self._workers.keys())

    def worker_stats(self, worker_id: str) -> dict | None:
        stats = self.reputation.get(worker_id)
        return stats.to_dict() if stats else None

    def all_stats(self) -> list[dict]:
        return self.reputation.all_stats()


    # ── thread support ─────────────────────────────────────────────────────

    def run_in_thread(self, daemon: bool = True) -> "ZerServer":
        """
        Start the server in a **background OS thread** with its own event loop.

        This lets you use the server from synchronous code or alongside another
        asyncio loop.  Call :meth:`dispatch_threadsafe` to submit tasks from
        any thread.

        Parameters
        ----------
        daemon : bool
            Make the thread a daemon so it exits with the main process.

        Returns
        -------
        ZerServer
            Returns *self* for chaining.

        Example::

            server = ZerServer(port=9000, secret="s3cr3t").run_in_thread()
            server.wait_ready()
            result = server.dispatch_threadsafe("echo", {"x": 1})
            server.stop_thread()
        """
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Server thread is already running.")

        self._thread_ready.clear()

        def _run() -> None:
            if self._use_uvloop:
                try:
                    import uvloop
                    loop = uvloop.new_event_loop()
                except ImportError:
                    loop = asyncio.new_event_loop()
            else:
                loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._thread_loop = loop
            self._stop_event  = asyncio.Event()   # re-create for new loop
            self._thread_ready.set()
            loop.run_until_complete(self.start())
            loop.close()

        self._thread = threading.Thread(target=_run, daemon=daemon, name="zernode-server")
        self._thread.start()
        return self

    def wait_ready(self, timeout: float = 10.0) -> "ZerServer":
        """
        Block until the server thread's event loop is running.

        Should be called after :meth:`run_in_thread` before dispatching tasks.
        """
        if not self._thread_ready.wait(timeout=timeout):
            raise TimeoutError("Server thread did not become ready in time.")
        # Give the server coroutine a moment to bind the socket.
        time.sleep(0.3)
        return self

    def stop_thread(self) -> None:
        """Stop the server that was started via :meth:`run_in_thread`."""
        if self._thread_loop is not None:
            self._thread_loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._thread      = None
        self._thread_loop = None

    def dispatch_threadsafe(
        self,
        route: str,
        payload: dict | None = None,
        client_id: str = "",
        strategy=None,
        timeout: float | None = None,
    ) -> dict:
        """
        **Synchronous** wrapper around :meth:`dispatch` — safe to call from any
        OS thread (including the main thread or a thread pool).

        Requires the server to have been started via :meth:`run_in_thread`.

        Returns
        -------
        dict
            The result payload.

        Raises
        ------
        RuntimeError
            If the server was not started with :meth:`run_in_thread`.
        """
        loop = self._thread_loop
        if loop is None or not loop.is_running():
            raise RuntimeError(
                "dispatch_threadsafe() requires the server to be started "
                "via run_in_thread()."
            )
        future = asyncio.run_coroutine_threadsafe(
            self.dispatch(route, payload, client_id=client_id,
                          strategy=strategy, timeout=timeout),
            loop,
        )
        return future.result(timeout=timeout or self.task_timeout + 1)

