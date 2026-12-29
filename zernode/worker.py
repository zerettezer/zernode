"""
zernode.worker — ZerWorker: the WebSocket worker client.

Lifecycle
---------
1. Worker connects to the server.
2. Sends AUTH frame with its token.
3. Responds to STRESS_PING messages during the stress test phase.
4. If stress test passes → enters the task processing loop.
5. For each TASK frame: decrypts, calls the registered handler, sends RESULT.

Public API
----------
::
    worker = ZerWorker(
        url="ws://localhost:9000",
        worker_id="worker-1",
        secret="my-aes-passphrase",
        token="<jwt>",
        token_type=TokenType.JWT,
    )

    @worker.handler("greet")
    async def greet(payload: dict) -> dict:
        return {"hello": payload["name"]}

    asyncio.run(worker.start())
"""

from __future__ import annotations

import asyncio
import sys

# asyncio.TaskGroup is only available on Python 3.11+. Fall back to the
# `taskgroup` backport (pip install taskgroup) on older interpreters so the
# worker also runs on 3.10.
if sys.version_info < (3, 11):  # pragma: no cover
    try:
        from taskgroup import TaskGroup as _TaskGroup  # type: ignore[import-not-found]
        asyncio.TaskGroup = _TaskGroup  # type: ignore[attr-defined]
    except ImportError:
        pass
import json
import logging
import time
from typing import Callable, Awaitable, Any

import websockets
from websockets.asyncio.client import connect, ClientConnection

from .auth import TokenType
from .crypto import AESCipher, derive_key
from .exceptions import AuthenticationError, StressTestFailed, ProtocolError
from .protocol import Frame, Message, MessageType, make_message

logger = logging.getLogger("zernode.worker")


class ZerWorker:
    """
    High-level WebSocket worker for the zernode framework.

    Parameters
    ----------
    url : str
        Server WebSocket URL (e.g. ``"ws://localhost:9000"``).
    worker_id : str
        Unique identifier for this worker.
    secret : str
        AES-256 passphrase — must match the server's.
    token : str
        Authentication token (JWT / API key / HMAC / Bearer).
    token_type : TokenType
        Type of the provided token (default JWT).
    token_provider : Callable[[], str] | None
        Optional callable that returns a fresh token per frame. Use it for
        HMAC and short-lived JWT tokens. Defaults to the static *token*.
    reconnect : bool
        Automatically reconnect on disconnect (default True).
    reconnect_delay : float
        Seconds between reconnection attempts (default 3.0).
    max_reconnects : int
        Maximum reconnection attempts (0 = unlimited, default 0).
    ping_interval : float
        How often to send heartbeat pings (seconds, default 15).
    """

    def __init__(
        self,
        url: str,
        worker_id: str,
        secret: str,
        token: str,
        token_type: TokenType = TokenType.JWT,
        token_provider: Callable[[], str] | None = None,
        reconnect: bool = True,
        reconnect_delay: float = 3.0,
        max_reconnects: int = 0,
        ping_interval: float = 15.0,
        use_uvloop: bool = False,
    ) -> None:
        self.url             = url
        self.worker_id       = worker_id
        self._token          = token
        self._token_type     = token_type
        self._token_provider = token_provider
        self.reconnect       = reconnect
        self.reconnect_delay = reconnect_delay
        self.max_reconnects  = max_reconnects
        self.ping_interval   = ping_interval
        self._use_uvloop     = use_uvloop

        # AES cipher
        key, _ = derive_key(secret)
        self._cipher = AESCipher(key)

        # Task handlers: route -> coroutine
        self._handlers: dict[str, Callable[[dict], Awaitable[dict]]] = {}

        # State
        self._ws: ClientConnection | None = None
        self._running = False
        self._stop_event = asyncio.Event()

    # ── handler registration ───────────────────────────────────────────────

    def handler(self, route: str):
        """
        Decorator to register a handler for a specific task route.

        Example::

            @worker.handler("add")
            async def add(payload: dict) -> dict:
                return {"result": payload["a"] + payload["b"]}
        """
        def decorator(fn: Callable[[dict], Awaitable[dict]]) -> Callable:
            self._handlers[route] = fn
            return fn
        return decorator

    # ── lifecycle ──────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Connect to the server and start processing tasks."""
        if self._use_uvloop:
            try:
                import uvloop
                uvloop.install()
            except ImportError:
                logger.warning("uvloop not installed — using default asyncio loop.")
        self._running = True
        attempt = 0
        while self._running:
            try:
                await self._run_session()
                # clean exit (e.g. server sent DISCONNECT)
                if not self.reconnect:
                    break
            except (websockets.exceptions.ConnectionClosed,
                    OSError, asyncio.TimeoutError) as exc:
                logger.warning("Connection lost: %s", exc)
                if not self.reconnect:
                    break
                attempt += 1
                if self.max_reconnects and attempt >= self.max_reconnects:
                    logger.error("Max reconnects (%d) reached.", self.max_reconnects)
                    break
                logger.info("Reconnecting in %.1fs (attempt %d)…", self.reconnect_delay, attempt)
                await asyncio.sleep(self.reconnect_delay)
            except StressTestFailed as exc:
                logger.error("Stress test failed — not reconnecting: %s", exc)
                break
            except Exception as exc:
                logger.exception("Fatal worker error: %s", exc)
                break
        self._running = False
        logger.info("Worker '%s' stopped.", self.worker_id)

    def stop(self) -> None:
        """Signal the worker to stop after the current task."""
        self._running = False
        self._stop_event.set()

    # ── session ────────────────────────────────────────────────────────────

    async def _run_session(self) -> None:
        logger.info("Worker '%s' connecting to %s…", self.worker_id, self.url)
        async with connect(self.url) as ws:
            self._ws = ws
            logger.info("Connected.")

            # auth
            await self._do_auth(ws)

            # stress test response loop
            await self._stress_phase(ws)

            # task loop + heartbeat
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._task_loop(ws))
                tg.create_task(self._heartbeat_loop(ws))

    # ── auth ───────────────────────────────────────────────────────────────

    async def _do_auth(self, ws: ClientConnection) -> None:
        auth_msg = make_message(
            MessageType.AUTH,
            {"worker_id": self.worker_id},
            worker_id=self.worker_id,
        )
        frame = self._encode(auth_msg)
        await ws.send(frame.to_json())
        logger.debug("AUTH sent.")

        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
        resp = Frame.from_json(raw)
        body = json.loads(self._cipher.decrypt(resp.enc, aad=resp.aad()))

        if resp.type == MessageType.AUTH_FAIL.value:
            reason = body.get("payload", {}).get("reason", "Auth failed")
            raise AuthenticationError(reason)
        if resp.type != MessageType.AUTH_OK.value:
            raise ProtocolError(f"Expected AUTH_OK, got {resp.type!r}")

        logger.info("Authentication successful.")

    # ── stress test phase ──────────────────────────────────────────────────

    async def _stress_phase(self, ws: ClientConnection) -> None:
        """
        Handle the stress test phase:
          1. Wait for STRESS_START.
          2. Reply to every STRESS_PING with a STRESS_PONG.
          3. Wait for STRESS_PASSED or STRESS_FAILED.
        """
        logger.info("Waiting for stress test…")

        # wait for STRESS_START
        raw  = await asyncio.wait_for(ws.recv(), timeout=30.0)
        frame = Frame.from_json(raw)
        self._cipher.decrypt(frame.enc, aad=frame.aad())
        if frame.type != MessageType.STRESS_START.value:
            raise ProtocolError(f"Expected STRESS_START, got {frame.type!r}")
        logger.debug("Stress test started.")

        # respond to pings until we get a result
        while True:
            raw   = await asyncio.wait_for(ws.recv(), timeout=60.0)
            frame = Frame.from_json(raw)
            body  = json.loads(self._cipher.decrypt(frame.enc, aad=frame.aad()))
            payload = body.get("payload", {}) if isinstance(body, dict) else {}
            if not isinstance(payload, dict):
                payload = {}

            if frame.type == MessageType.STRESS_PING.value:
                pong = make_message(
                    MessageType.STRESS_PONG,
                    {"ts": time.time()},
                    worker_id=self.worker_id,
                )
                pong.id = frame.id
                await ws.send(self._encode(pong).to_json())

            elif frame.type == MessageType.STRESS_PASSED.value:
                logger.info(
                    "Stress test PASSED (score=%.2f). Worker is now ACTIVE.",
                    payload.get("composite_score", 0),
                )
                return

            elif frame.type == MessageType.STRESS_FAILED.value:
                raise StressTestFailed(
                    worker_id=self.worker_id,
                    score=payload.get("composite_score", 0),
                    threshold=payload.get("details", {}).get("pass_threshold", 0),
                    details=payload,
                )
            else:
                logger.debug("Unexpected frame type during stress test: %s", frame.type)

    # ── task loop ──────────────────────────────────────────────────────────

    async def _task_loop(self, ws: ClientConnection) -> None:
        async for raw in ws:
            try:
                await self._handle_frame(ws, raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Error processing frame: %s", exc)

    async def _handle_frame(self, ws: ClientConnection, raw: str) -> None:
        frame = Frame.from_json(raw)
        body  = json.loads(self._cipher.decrypt(frame.enc, aad=frame.aad()))
        if not isinstance(body, dict):
            raise ProtocolError("Message body must be a JSON object.")
        msg   = Message.from_dict({**body, "id": frame.id, "type": frame.type})
        if msg.worker_id and msg.worker_id != self.worker_id:
            logger.warning(
                "Ignoring message addressed to '%s' on worker '%s'.",
                msg.worker_id, self.worker_id,
            )
            return

        match msg.type:
            case MessageType.TASK | MessageType.TASK_ACK:
                await self._execute_task(ws, msg)

            case MessageType.PING:
                pong = make_message(MessageType.PONG, {}, worker_id=self.worker_id)
                pong.id = msg.id
                await ws.send(self._encode(pong).to_json())

            case MessageType.SUSPEND:
                logger.warning("Server suspended this worker. Stopping.")
                self.stop()

            case MessageType.DISCONNECT:
                logger.info("Server requested disconnect.")
                self.stop()

            case MessageType.RESULT:
                # Server pushed a result back (server-initiated call)
                logger.debug("Received RESULT from server: %s", msg.payload)

            case _:
                logger.debug("Unhandled message type '%s'", msg.type)

    async def _execute_task(self, ws: ClientConnection, msg: Message) -> None:
        route = msg.payload.get("route", "")
        data  = msg.payload.get("data", {})
        fn    = self._handlers.get(route)

        if fn is None:
            err = make_message(
                MessageType.ERROR,
                {"error": f"No handler registered for route '{route}'"},
                worker_id=self.worker_id,
            )
            err.id = msg.id
            await ws.send(self._encode(err).to_json())
            return

        try:
            result   = await fn(data)
            res_msg  = make_message(MessageType.RESULT, result or {}, worker_id=self.worker_id)
            res_msg.id = msg.id
            await ws.send(self._encode(res_msg).to_json())
        except Exception as exc:
            logger.exception("Handler '%s' raised: %s", route, exc)
            err = make_message(
                MessageType.ERROR,
                {"error": str(exc)},
                worker_id=self.worker_id,
            )
            err.id = msg.id
            await ws.send(self._encode(err).to_json())

    # ── heartbeat ──────────────────────────────────────────────────────────

    async def _heartbeat_loop(self, ws: ClientConnection) -> None:
        while self._running:
            await asyncio.sleep(self.ping_interval)
            try:
                hb = make_message(MessageType.HEARTBEAT, {}, worker_id=self.worker_id)
                await ws.send(self._encode(hb).to_json())
            except Exception:
                break

    # ── encoding ───────────────────────────────────────────────────────────

    def _current_token(self) -> str:
        if self._token_provider is not None:
            return self._token_provider()
        return self._token

    def _encode(self, msg: Message) -> Frame:
        frame = Frame(id=msg.id, type=msg.type.value, enc="", token=self._current_token())
        frame.enc = self._cipher.encrypt(msg.to_json(), aad=frame.aad())
        return frame

