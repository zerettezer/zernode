"""
tests/test_edge_branches.py — Remaining error and lifecycle branches.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import zernode.server as server_module
from zernode import ZerServer, ZerWorker
from zernode.auth import JWTValidator
from zernode.exceptions import ProtocolError, StressTestFailed
from zernode.protocol import Frame, MessageType, make_message
from zernode.server import _WorkerHandle
from tests.fixtures import TEST_SECRET, next_port
from tests.test_security_extra import _decode, _FailingSendWS, _ScriptedWS, _make_worker


class _AsyncIterWS(_ScriptedWS):
    def __init__(self, frames: list[str] | None = None, error: Exception | None = None) -> None:
        super().__init__(frames)
        self._error = error

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if self._error is not None:
            exc = self._error
            self._error = None
            raise exc
        if not self._frames:
            raise StopAsyncIteration
        return self._frames.pop(0)


def _server_for_frames() -> ZerServer:
    return ZerServer(secret=TEST_SECRET)


def _frame_for(server: ZerServer, msg_type: MessageType, payload: dict | None = None,
               worker_id: str = "w1", token: str = "") -> str:
    return server._encode(
        make_message(msg_type, payload or {}, worker_id=worker_id), token=token
    ).to_json()


# ---------------------------------------------------------------------------
# Worker lifecycle and frame branches
# ---------------------------------------------------------------------------

class TestWorkerStartBranches:
    async def test_start_uvloop_missing_warns_and_runs(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "uvloop", None)
        worker = _make_worker("w1", use_uvloop=True, reconnect=False)
        calls = []

        async def fake_session() -> None:
            calls.append(1)
            worker.stop()

        monkeypatch.setattr(worker, "_run_session", fake_session)
        await worker.start()
        assert calls == [1]

    async def test_start_uvloop_installed(self, monkeypatch):
        installs = []
        fake_uvloop = SimpleNamespace(install=lambda: installs.append(1))
        monkeypatch.setitem(sys.modules, "uvloop", fake_uvloop)
        worker = _make_worker("w1", use_uvloop=True, reconnect=False)

        async def fake_session() -> None:
            worker.stop()

        monkeypatch.setattr(worker, "_run_session", fake_session)
        await worker.start()
        assert installs == [1]

    async def test_start_connection_error_without_reconnect(self, monkeypatch):
        worker = _make_worker("w1", reconnect=False)
        calls = []

        async def fake_session() -> None:
            calls.append(1)
            raise OSError("down")

        monkeypatch.setattr(worker, "_run_session", fake_session)
        await worker.start()
        assert calls == [1]

    async def test_start_stops_at_max_reconnects(self, monkeypatch):
        worker = _make_worker(
            "w1", reconnect=True, reconnect_delay=0, max_reconnects=1
        )
        calls = []

        async def fake_session() -> None:
            calls.append(1)
            raise OSError("down")

        monkeypatch.setattr(worker, "_run_session", fake_session)
        await worker.start()
        assert calls == [1]

    async def test_start_stops_on_stress_test_failed(self, monkeypatch):
        worker = _make_worker("w1", reconnect=True, reconnect_delay=0)
        calls = []

        async def fake_session() -> None:
            calls.append(1)
            raise StressTestFailed("w1", 0.1, 0.5, {})

        monkeypatch.setattr(worker, "_run_session", fake_session)
        await worker.start()
        assert calls == [1]
        assert worker._running is False


class TestWorkerFrameBranches:
    async def test_do_auth_unexpected_type(self):
        server = _server_for_frames()
        frame = _frame_for(server, MessageType.PING)
        worker = _make_worker("w1")
        with pytest.raises(ProtocolError):
            await worker._do_auth(_ScriptedWS([frame]))

    async def test_stress_phase_unexpected_start_type(self):
        server = _server_for_frames()
        frame = _frame_for(server, MessageType.PING)
        worker = _make_worker("w1")
        with pytest.raises(ProtocolError):
            await worker._stress_phase(_ScriptedWS([frame]))

    async def test_stress_phase_non_dict_payload_and_unknown_frame(self):
        server = _server_for_frames()
        start = _frame_for(server, MessageType.STRESS_START)
        unknown = _frame_for(server, MessageType.PING)
        # Build a valid PASSED frame with a non-dict payload.
        passed_msg = make_message(MessageType.STRESS_PASSED, {}, worker_id="w1")
        passed_msg.payload = []  # type: ignore[assignment]
        passed_frame = server._encode(passed_msg, token="")
        worker = _make_worker("w1")

        await worker._stress_phase(
            _ScriptedWS([start, unknown, passed_frame.to_json()])
        )

    async def test_handle_frame_non_object_body(self):
        worker = _make_worker("w1")
        frame = Frame(id="id-1", type="ping", enc="", token="")
        frame.enc = worker._cipher.encrypt(json.dumps([]), aad=frame.aad())
        with pytest.raises(ProtocolError):
            await worker._handle_frame(_ScriptedWS(), frame.to_json())

    async def test_handle_frame_ping_returns_pong(self):
        server = _server_for_frames()
        worker = _make_worker("w1")
        msg = make_message(MessageType.PING, {}, worker_id="w1")
        frame = server._encode(msg, token="")
        ws = _ScriptedWS()

        await worker._handle_frame(ws, frame.to_json())

        assert len(ws.sent) == 1
        resp, _ = _decode(server, ws.sent[0])
        assert resp.type == "pong"
        assert resp.id == msg.id

    async def test_handle_frame_suspend_and_disconnect_stop_worker(self):
        server = _server_for_frames()
        for msg_type in (MessageType.SUSPEND, MessageType.DISCONNECT):
            worker = _make_worker("w1")
            frame = _frame_for(server, msg_type)
            await worker._handle_frame(_ScriptedWS(), frame)
            assert worker._stop_event.is_set()

    async def test_handle_frame_result_and_unhandled_message(self):
        server = _server_for_frames()
        worker = _make_worker("w1")
        for msg_type in (MessageType.RESULT, MessageType.AUTH_OK):
            frame = _frame_for(server, msg_type, {"x": 1})
            await worker._handle_frame(_ScriptedWS(), frame)

    async def test_task_loop_reraises_cancelled_error(self, monkeypatch):
        worker = _make_worker("w1")

        async def cancelled(*args, **kwargs):
            raise asyncio.CancelledError

        monkeypatch.setattr(worker, "_handle_frame", cancelled)
        ws = _AsyncIterWS(["raw"])
        with pytest.raises(asyncio.CancelledError):
            await worker._task_loop(ws)


# ---------------------------------------------------------------------------
# Server connection and handshake branches
# ---------------------------------------------------------------------------

class TestConnectionBranches:
    async def test_connection_handler_handshake_none(self, monkeypatch):
        server = _server_for_frames()
        ws = _ScriptedWS()

        async def fake_handshake(_ws) -> None:
            return None

        monkeypatch.setattr(server, "_handshake", fake_handshake)
        await server._connection_handler(ws)  # type: ignore[arg-type]

    async def test_connection_handler_missing_handle(self, monkeypatch):
        server = _server_for_frames()
        ws = _ScriptedWS()

        async def fake_handshake(_ws) -> str:
            return "w1"

        monkeypatch.setattr(server, "_handshake", fake_handshake)
        await server._connection_handler(ws)  # type: ignore[arg-type]

    async def test_connection_handler_stress_failure_removes_worker(self, monkeypatch):
        server = _server_for_frames()
        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]

        async def fake_handshake(_ws) -> str:
            server._workers["w1"] = handle
            return "w1"

        async def fake_stress(_wid, _handle) -> bool:
            return False

        monkeypatch.setattr(server, "_handshake", fake_handshake)
        monkeypatch.setattr(server, "_run_stress_test", fake_stress)
        await server._connection_handler(ws)  # type: ignore[arg-type]

        assert ws.closed is True
        assert "w1" not in server._workers

    async def test_connection_handler_catches_connection_closed(self, monkeypatch):
        server = _server_for_frames()
        import websockets.exceptions
        ws = _AsyncIterWS(error=websockets.exceptions.ConnectionClosed(None, None))
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]

        async def fake_handshake(_ws) -> str:
            server._workers["w1"] = handle
            return "w1"

        async def fake_stress(_wid, _handle) -> bool:
            return True

        monkeypatch.setattr(server, "_handshake", fake_handshake)
        monkeypatch.setattr(server, "_run_stress_test", fake_stress)
        await server._connection_handler(ws)  # type: ignore[arg-type]
        assert "w1" not in server._workers

    async def test_connection_handler_catches_generic_exception(self, monkeypatch):
        server = _server_for_frames()
        ws = _AsyncIterWS(error=RuntimeError("boom"))
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]

        async def fake_handshake(_ws) -> str:
            server._workers["w1"] = handle
            return "w1"

        async def fake_stress(_wid, _handle) -> bool:
            return True

        monkeypatch.setattr(server, "_handshake", fake_handshake)
        monkeypatch.setattr(server, "_run_stress_test", fake_stress)
        await server._connection_handler(ws)  # type: ignore[arg-type]
        assert "w1" not in server._workers

    async def test_message_loop_catches_processing_error(self):
        server = _server_for_frames()
        ws = _AsyncIterWS(["not-json"])
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        await server._message_loop("w1", handle)


class TestHandshakeBranches:
    async def test_auth_timeout_closes(self):
        class _TimeoutWS(_ScriptedWS):
            async def recv(self) -> str:
                raise asyncio.TimeoutError

        server = _server_for_frames()
        ws = _TimeoutWS()
        assert await server._handshake(ws) is None  # type: ignore[arg-type]
        assert ws.closed is True

    async def test_wrong_auth_message_type(self):
        server = _server_for_frames()
        raw = _frame_for(server, MessageType.PING)
        ws = _ScriptedWS([raw])
        assert await server._handshake(ws) is None  # type: ignore[arg-type]
        assert ws.closed is True

    async def test_token_without_identity(self):
        server = _server_for_frames()
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="")
        raw = _frame_for(server, MessageType.AUTH, {"worker_id": ""}, token=token)
        ws = _ScriptedWS([raw])
        assert await server._handshake(ws) is None  # type: ignore[arg-type]
        assert ws.closed is True

    async def test_auth_body_non_object(self):
        server = _server_for_frames()
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        frame = Frame(id="auth-1", type="auth", enc="", token=token)
        frame.enc = server._cipher.encrypt(json.dumps([]), aad=frame.aad())
        ws = _ScriptedWS([frame.to_json()])
        assert await server._handshake(ws) is None  # type: ignore[arg-type]
        assert ws.closed is True

    async def test_auth_fail_send_error_is_swallowed(self):
        server = _server_for_frames()
        raw = _frame_for(server, MessageType.AUTH, {"worker_id": "w1"}, token="bad")
        ws = _FailingSendWS([raw])
        assert await server._handshake(ws) is None  # type: ignore[arg-type]
        assert ws.closed is True


class TestHandleRawBranches:
    async def test_invalid_token_rejected(self):
        server = _server_for_frames()
        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        frame = Frame(id="id-1", type="heartbeat", enc="junk", token="bad")
        await server._handle_raw("w1", handle, frame.to_json())
        assert ws.sent == []

    async def test_worker_id_mismatch_ignored(self):
        server = _server_for_frames()
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        frame = _frame_for(server, MessageType.HEARTBEAT, worker_id="w2", token=token)
        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        await server._handle_raw("w1", handle, frame)
        assert ws.sent == []

    async def test_heartbeat_updates_last_seen(self):
        server = _server_for_frames()
        stats = server.reputation.register("w1")
        stats.last_seen = 0.0
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        frame = _frame_for(server, MessageType.HEARTBEAT, token=token)
        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        await server._handle_raw("w1", handle, frame)
        assert stats.last_seen > 0.0

    def test_resolve_missing_pending_is_noop(self):
        server = _server_for_frames()
        server._resolve_pending("missing", {}, "w1")
        assert server._pending == {}


# ---------------------------------------------------------------------------
# Server lifecycle branches
# ---------------------------------------------------------------------------

class TestServerLifecycleBranches:
    def test_on_worker_suspended_logs(self, caplog):
        server = _server_for_frames()
        with caplog.at_level(logging.WARNING):
            server._on_worker_suspended("w1", 0.2)
        assert "suspended" in caplog.text

    def test_introspection_helpers(self):
        server = _server_for_frames()
        server._workers["w1"] = object()  # type: ignore[assignment]
        assert server.connected_workers == ["w1"]
        assert server.worker_stats("w1") is None
        server.reputation.register("w1")
        stats = server.worker_stats("w1")
        assert stats is not None
        assert stats["worker_id"] == "w1"

    def test_wait_ready_timeout(self):
        server = _server_for_frames()
        with pytest.raises(TimeoutError):
            server.wait_ready(timeout=0.0)

    def test_fork_and_run_ignores_dead_children(self, monkeypatch):
        server = ZerServer(secret=TEST_SECRET, num_processes=2)
        monkeypatch.setattr(os, "fork", lambda: 77)
        monkeypatch.setattr(signal, "signal", lambda sig, handler: None)
        monkeypatch.setattr(
            os, "kill",
            lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()),
        )
        monkeypatch.setattr(
            os, "waitpid",
            lambda pid, opts: (_ for _ in ()).throw(ChildProcessError()),
        )
        server._run_event_loop = lambda reuse_port=False: None  # type: ignore[method-assign]
        server._fork_and_run()

    def test_fork_signal_handler_ignores_dead_child(self, monkeypatch):
        server = ZerServer(secret=TEST_SECRET, num_processes=2)
        handlers = {}
        monkeypatch.setattr(
            signal, "signal", lambda sig, handler: handlers.__setitem__(sig, handler)
        )
        monkeypatch.setattr(os, "fork", lambda: 99)
        monkeypatch.setattr(
            os,
            "kill",
            lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()),
        )
        monkeypatch.setattr(os, "waitpid", lambda pid, opts: (pid, 0))
        server._run_event_loop = lambda reuse_port=False: None  # type: ignore[method-assign]

        server._fork_and_run()
        handlers[signal.SIGINT](signal.SIGINT, None)

        assert server._stop_event.is_set()

    def test_fork_and_run_signal_handler_stops_and_kills(self, monkeypatch):
        server = ZerServer(secret=TEST_SECRET, num_processes=2)
        handlers = {}
        monkeypatch.setattr(
            signal, "signal", lambda sig, handler: handlers.__setitem__(sig, handler)
        )
        monkeypatch.setattr(os, "fork", lambda: 88)
        killed = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))
        monkeypatch.setattr(os, "waitpid", lambda pid, opts: (pid, 0))
        server._run_event_loop = lambda reuse_port=False: None  # type: ignore[method-assign]

        server._fork_and_run()
        handlers[signal.SIGINT](signal.SIGINT, None)

        assert server._stop_event.is_set()
        assert (88, signal.SIGTERM) in killed

    def test_run_event_loop_runs_with_fake_serve(self, monkeypatch):
        server = ZerServer(host="127.0.0.1", port=12345, secret=TEST_SECRET)
        captured = []

        @asynccontextmanager
        async def fake_serve(handler, host, port, **kwargs):
            captured.append((host, port, kwargs))
            server.stop()
            yield

        monkeypatch.setattr(server_module, "serve", fake_serve)
        server._run_event_loop(reuse_port=True)
        assert captured == [("127.0.0.1", 12345, {"reuse_port": True})]

    def test_run_event_loop_uvloop_missing_inside_start(self, monkeypatch):
        server = ZerServer(
            host="127.0.0.1", port=12347, secret=TEST_SECRET, use_uvloop=True
        )
        captured = []

        @asynccontextmanager
        async def fake_serve(handler, host, port, **kwargs):
            captured.append((host, port, kwargs))
            server.stop()
            yield

        monkeypatch.setattr(server_module, "serve", fake_serve)
        monkeypatch.setitem(sys.modules, "uvloop", None)
        server._run_event_loop(reuse_port=False)
        assert captured == [("127.0.0.1", 12347, {})]

    def test_run_event_loop_uvloop_run_path(self, monkeypatch):
        server = ZerServer(
            host="127.0.0.1", port=12346, secret=TEST_SECRET, use_uvloop=True
        )
        captured = []

        @asynccontextmanager
        async def fake_serve(handler, host, port, **kwargs):
            captured.append((host, port, kwargs))
            server.stop()
            yield

        fake_uvloop = SimpleNamespace(
            install=lambda: None,
            run=lambda coro: asyncio.run(coro),
        )
        monkeypatch.setattr(server_module, "serve", fake_serve)
        monkeypatch.setitem(sys.modules, "uvloop", fake_uvloop)
        server._run_event_loop(reuse_port=False)
        assert captured == [("127.0.0.1", 12346, {})]

    async def test_start_uvloop_installed_path(self, monkeypatch):
        installs = []
        fake_uvloop = SimpleNamespace(install=lambda: installs.append(1))
        monkeypatch.setitem(sys.modules, "uvloop", fake_uvloop)
        server = ZerServer(
            host="127.0.0.1",
            port=next_port(),
            secret=TEST_SECRET,
            use_uvloop=True,
        )
        task = asyncio.create_task(server.start())
        await asyncio.sleep(0.15)
        server.stop()
        await asyncio.wait_for(task, 2.0)
        assert installs == [1]

    def test_run_in_thread_default_loop(self):
        server = ZerServer(
            host="127.0.0.1", port=next_port(), secret=TEST_SECRET
        )
        server.run_in_thread()
        server.wait_ready()
        server.stop_thread()
        assert server._thread is None

    def test_run_in_thread_with_fake_uvloop(self, monkeypatch):
        fake_uvloop = SimpleNamespace(
            install=lambda: None,
            new_event_loop=lambda: asyncio.new_event_loop(),
        )
        monkeypatch.setitem(sys.modules, "uvloop", fake_uvloop)
        server = ZerServer(
            host="127.0.0.1",
            port=next_port(),
            secret=TEST_SECRET,
            use_uvloop=True,
        )
        server.run_in_thread()
        server.wait_ready()
        server.stop_thread()
        assert server._thread is None
