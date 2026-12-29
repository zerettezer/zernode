"""
tests/test_security_extra.py — Coverage for worker, server edge paths and process isolation.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from zernode import ZerServer, ZerWorker
from zernode.auth import (
    APIKeyValidator,
    AuthManager,
    BearerValidator,
    HMACValidator,
    JWTValidator,
    TokenType,
)
from zernode.exceptions import (
    AuthenticationError,
    EncryptionError,
    StressTestFailed,
)
from zernode.protocol import Frame, MessageType, make_message
from zernode.reputation import WorkerStatus
from zernode.server import _WorkerHandle
from zernode.stress import StressTestConfig
from tests.fixtures import TEST_SECRET, make_server, make_worker, next_port


class _ScriptedWS:
    def __init__(self, raw_frames: list[str] | None = None) -> None:
        self._frames = list(raw_frames or [])
        self.sent: list[str] = []
        self.closed = False

    async def recv(self) -> str:
        return self._frames.pop(0)

    async def send(self, data: str) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True


class _FailingSendWS(_ScriptedWS):
    async def send(self, data: str) -> None:
        raise RuntimeError("send failed")


def _decode(server: ZerServer, raw: str) -> tuple[Frame, dict]:
    frame = Frame.from_json(raw)
    body = json.loads(server._cipher.decrypt(frame.enc, aad=frame.aad()))
    return frame, body


async def _wait_active(server: ZerServer, worker_id: str, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        stats = server.reputation.get(worker_id)
        if stats and stats.status == WorkerStatus.ACTIVE:
            return True
        await asyncio.sleep(0.02)
    return False


def _make_worker(worker_id: str = "w1", **kwargs) -> ZerWorker:
    params = dict(
        url="ws://127.0.0.1:9",
        worker_id=worker_id,
        secret=TEST_SECRET,
        token="test-token",
        reconnect=False,
        ping_interval=0.05,
    )
    params.update(kwargs)
    return ZerWorker(**params)


# ---------------------------------------------------------------------------
# Worker-side security paths
# ---------------------------------------------------------------------------

class TestWorkerSideSecurity:
    async def test_handle_frame_ignores_wrong_worker_id(self):
        worker = _make_worker("w1")
        called = []

        @worker.handler("echo")
        async def echo(payload: dict) -> dict:
            called.append(payload)
            return payload

        msg = make_message(
            MessageType.TASK, {"route": "echo", "data": {"x": 1}}, worker_id="other"
        )
        frame = worker._encode(msg)
        ws = _ScriptedWS()

        await worker._handle_frame(ws, frame.to_json())

        assert called == []
        assert ws.sent == []

    async def test_handle_frame_rejects_tampered_header(self):
        worker = _make_worker("w1")
        msg = make_message(MessageType.PING, {}, worker_id="w1")
        frame = worker._encode(msg)
        tampered = Frame(
            id=frame.id, type="result", enc=frame.enc, token=frame.token
        )

        with pytest.raises(EncryptionError):
            await worker._handle_frame(_ScriptedWS(), tampered.to_json())

    async def test_do_auth_reads_auth_fail_reason(self):
        server = ZerServer(secret=TEST_SECRET)
        fail = make_message(
            MessageType.AUTH_FAIL, {"reason": "token expired"}, worker_id="w1"
        )
        frame = server._encode(fail, token="")
        ws = _ScriptedWS([frame.to_json()])
        worker = _make_worker("w1")

        with pytest.raises(AuthenticationError, match="token expired"):
            await worker._do_auth(ws)

    async def test_stress_phase_rejects_tampered_header(self):
        server = ZerServer(secret=TEST_SECRET)
        start = server._encode(
            make_message(MessageType.STRESS_START, {}, worker_id="w1"), token=""
        )
        ping = server._encode(
            make_message(MessageType.STRESS_PING, {}, worker_id="w1"), token=""
        )
        tampered = Frame(
            id=ping.id, type="stress_passed", enc=ping.enc, token=ping.token
        )
        ws = _ScriptedWS([start.to_json(), tampered.to_json()])
        worker = _make_worker("w1")

        with pytest.raises(EncryptionError):
            await worker._stress_phase(ws)

    async def test_stress_phase_raises_stress_test_failed(self):
        server = ZerServer(secret=TEST_SECRET)
        start = server._encode(
            make_message(MessageType.STRESS_START, {}, worker_id="w1"), token=""
        )
        failed = server._encode(
            make_message(
                MessageType.STRESS_FAILED,
                {"composite_score": 0.12, "details": {"pass_threshold": 0.5}},
                worker_id="w1",
            ),
            token="",
        )
        ws = _ScriptedWS([start.to_json(), failed.to_json()])
        worker = _make_worker("w1")

        with pytest.raises(StressTestFailed) as exc:
            await worker._stress_phase(ws)
        assert exc.value.score == pytest.approx(0.12)
        assert exc.value.threshold == pytest.approx(0.5)

    async def test_start_stops_on_authentication_error(self, monkeypatch):
        worker = _make_worker("w1", reconnect=True, reconnect_delay=0)
        calls = []

        async def fake_session() -> None:
            calls.append(1)
            raise AuthenticationError("bad auth")

        monkeypatch.setattr(worker, "_run_session", fake_session)

        await worker.start()

        assert calls == [1]
        assert worker._running is False

    async def test_start_reconnects_after_connection_error(self, monkeypatch):
        worker = _make_worker(
            "w1", reconnect=True, reconnect_delay=0, max_reconnects=2
        )
        calls = []

        async def fake_session() -> None:
            calls.append(1)
            if len(calls) == 1:
                raise OSError("connection dropped")
            worker.stop()

        monkeypatch.setattr(worker, "_run_session", fake_session)

        await worker.start()

        assert len(calls) == 2
        assert worker._running is False


# ---------------------------------------------------------------------------
# Server message and handler paths
# ---------------------------------------------------------------------------

class TestHandleRawExtra:
    async def test_handle_raw_rejects_token_for_other_worker(self):
        server = ZerServer(secret=TEST_SECRET)
        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        server._pending["task-1"] = (future, "w1")

        token_w2 = JWTValidator(secret=TEST_SECRET).generate(worker_id="w2")
        msg = make_message(MessageType.RESULT, {"x": 1}, worker_id="w1")
        msg.id = "task-1"
        frame = server._encode(msg, token=token_w2)

        await server._handle_raw("w1", handle, frame.to_json())

        assert not future.done()
        assert "task-1" in server._pending

    async def test_handle_raw_rejects_non_object_body(self):
        server = ZerServer(secret=TEST_SECRET)
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        frame = Frame(id="id-1", type="heartbeat", enc="", token=token)
        frame.enc = server._cipher.encrypt(json.dumps([]), aad=frame.aad())
        handle = _WorkerHandle("w1", _ScriptedWS())  # type: ignore[arg-type]

        assert await server._handle_raw("w1", handle, frame.to_json()) is None

    async def test_handle_raw_rejects_non_object_payload(self):
        server = ZerServer(secret=TEST_SECRET)
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        body = {
            "id": "id-1",
            "type": "heartbeat",
            "payload": [],
            "worker_id": "w1",
            "timestamp": time.time(),
        }
        frame = Frame(id="id-1", type="heartbeat", enc="", token=token)
        frame.enc = server._cipher.encrypt(json.dumps(body), aad=frame.aad())
        handle = _WorkerHandle("w1", _ScriptedWS())  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            await server._handle_raw("w1", handle, frame.to_json())

    async def test_validate_frame_tokens_false_processes_ping(self):
        server = ZerServer(secret=TEST_SECRET, validate_frame_tokens=False)
        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        msg = make_message(MessageType.PING, {}, worker_id="w1")
        frame = server._encode(msg, token="definitely-invalid")

        await server._handle_raw("w1", handle, frame.to_json())

        assert len(ws.sent) == 1
        resp_frame, _ = _decode(server, ws.sent[0])
        assert resp_frame.type == "pong"
        assert resp_frame.id == msg.id

    async def test_handle_raw_runs_server_handler(self):
        server = ZerServer(secret=TEST_SECRET)

        @server.handler("ok")
        async def ok(payload: dict) -> dict:
            return {"got": payload}

        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        msg = make_message(
            MessageType.TASK, {"route": "ok", "data": {"x": 1}}, worker_id="w1"
        )
        frame = server._encode(msg, token=token)

        await server._handle_raw("w1", handle, frame.to_json())

        resp_frame, body = _decode(server, ws.sent[0])
        assert resp_frame.type == "result"
        assert resp_frame.id == msg.id
        assert body["payload"] == {"got": {"x": 1}}

    async def test_unknown_route_returns_error(self):
        server = ZerServer(secret=TEST_SECRET)
        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        msg = make_message(
            MessageType.TASK, {"route": "missing", "data": {}}, worker_id="w1"
        )

        await server._execute_handler(handle, msg)

        resp_frame, body = _decode(server, ws.sent[0])
        assert resp_frame.type == "error"
        assert "No handler" in body["payload"]["error"]

    async def test_handler_error_details_are_hidden(self):
        server = ZerServer(secret=TEST_SECRET)

        @server.handler("boom")
        async def boom(payload: dict) -> dict:
            raise RuntimeError("internal detail")

        ws = _ScriptedWS()
        handle = _WorkerHandle("w1", ws)  # type: ignore[arg-type]
        msg = make_message(
            MessageType.TASK, {"route": "boom", "data": {}}, worker_id="w1"
        )

        await server._execute_handler(handle, msg)

        resp_frame, body = _decode(server, ws.sent[0])
        assert resp_frame.type == "error"
        assert body["payload"]["error"] == "Server handler failed."
        assert "internal detail" not in body["payload"]["error"]

    async def test_handshake_releases_reservation_on_send_failure(self):
        server = ZerServer(secret=TEST_SECRET)
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        msg = make_message(MessageType.AUTH, {"worker_id": "w1"}, worker_id="w1")
        frame = server._encode(msg, token=token)
        ws = _FailingSendWS([frame.to_json()])

        result = await server._handshake(ws)

        assert result is None
        assert ws.closed is True
        assert "w1" not in server._workers
        assert server.reputation.get("w1") is None


# ---------------------------------------------------------------------------
# Stress ping id check and token cache
# ---------------------------------------------------------------------------

class TestServerHelpers:
    async def test_stress_pong_with_wrong_id_fails_stress(self):
        server = ZerServer(
            secret=TEST_SECRET,
            stress_config=StressTestConfig(
                latency_pings=1, throughput_messages=1, pass_threshold=0.1
            ),
        )
        server.reputation.register("w1")

        class _PongWS:
            def __init__(self) -> None:
                self.sent: list[str] = []

            async def send(self, data: str) -> None:
                self.sent.append(data)

            async def recv(self) -> str:
                pong = make_message(
                    MessageType.STRESS_PONG, {"ts": 0.0}, worker_id="w1"
                )
                pong.id = "wrong-pong-id"
                return server._encode(pong, token="").to_json()

            async def close(self) -> None:
                pass

        handle = _WorkerHandle("w1", _PongWS())  # type: ignore[arg-type]

        passed = await server._run_stress_test("w1", handle)

        assert passed is False
        stats = server.reputation.get("w1")
        assert stats is not None
        assert stats.stress_passed is False

    async def test_stress_pong_with_wrong_type_fails_stress(self):
        server = ZerServer(
            secret=TEST_SECRET,
            stress_config=StressTestConfig(
                latency_pings=1, throughput_messages=1, pass_threshold=0.1
            ),
        )
        server.reputation.register("w1")

        class _WrongTypeWS:
            async def send(self, data: str) -> None:
                pass

            async def recv(self) -> str:
                msg = make_message(MessageType.RESULT, {"x": 1}, worker_id="w1")
                return server._encode(msg, token="").to_json()

            async def close(self) -> None:
                pass

        handle = _WorkerHandle("w1", _WrongTypeWS())  # type: ignore[arg-type]
        assert await server._run_stress_test("w1", handle) is False

    def test_make_server_token_caches_and_refreshes(self):
        validator = JWTValidator(secret=TEST_SECRET, default_ttl=120)
        calls = []
        original = validator.generate

        def counted(*args, **kwargs) -> str:
            calls.append(1)
            return original(*args, **kwargs)

        validator.generate = counted  # type: ignore[method-assign]
        server = ZerServer(
            secret=TEST_SECRET,
            auth_manager=AuthManager().add_validator(validator),
        )

        t1 = server._make_server_token()
        t2 = server._make_server_token()
        assert t1 == t2
        assert len(calls) == 1
        remaining = server._cached_token_exp - time.monotonic()
        assert 50.0 < remaining <= 60.01

        server._cached_token_exp = 0.0
        server._make_server_token()
        assert len(calls) == 2

    def test_make_server_token_without_validator_returns_empty(self):
        server = ZerServer(secret=TEST_SECRET, auth_manager=AuthManager())
        assert server._make_server_token() == ""

    def test_auth_manager_hmac_auto_detect_and_replay(self):
        manager = AuthManager().add_validator(HMACValidator(secret=TEST_SECRET))
        token = manager.generate(TokenType.HMAC, worker_id="w1")

        claims = manager.validate(token)
        assert claims["worker_id"] == "w1"
        with pytest.raises(AuthenticationError):
            manager.validate(token)


# ---------------------------------------------------------------------------
# Lifecycle: state reset, run branches, thread API, uvloop fallback
# ---------------------------------------------------------------------------

class TestLifecycleCoverage:
    def test_reset_process_state_clears_state(self):
        server = ZerServer(secret=TEST_SECRET)
        old_event = server._stop_event
        server._workers["w1"] = object()  # type: ignore[assignment]
        server._pending["t1"] = (object(), "w1")  # type: ignore[assignment]
        server._cached_token = "cached"
        server._cached_token_exp = 123.0
        server._thread = object()  # type: ignore[assignment]
        server._thread_loop = object()  # type: ignore[assignment]

        server._reset_process_state()

        assert server._workers == {}
        assert server._pending == {}
        assert server._cached_token == ""
        assert server._cached_token_exp == 0.0
        assert server._thread is None
        assert server._thread_loop is None
        assert server._stop_event is not old_event

    def test_run_selects_single_or_fork_path(self):
        single = ZerServer(secret=TEST_SECRET, num_processes=1)
        single_calls = []
        single._run_event_loop = (  # type: ignore[method-assign]
            lambda reuse_port=False: single_calls.append(reuse_port)
        )
        single.run()
        assert single_calls == [False]

        multi = ZerServer(secret=TEST_SECRET, num_processes=4)
        multi_calls = []
        multi._fork_and_run = lambda: multi_calls.append("fork")  # type: ignore[method-assign]
        multi.run()
        assert multi_calls == ["fork"]

    def test_fork_and_run_parent_path(self, monkeypatch):
        server = ZerServer(secret=TEST_SECRET, num_processes=3)
        forks = []
        pids = iter([101, 102])

        def fake_fork() -> int:
            forks.append(1)
            return next(pids)

        monkeypatch.setattr(os, "fork", fake_fork)
        monkeypatch.setattr(signal, "signal", lambda sig, handler: None)
        killed = []
        waited = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))
        monkeypatch.setattr(
            os, "waitpid", lambda pid, opts: waited.append(pid) or (pid, 0)
        )
        ran = []
        server._run_event_loop = (  # type: ignore[method-assign]
            lambda reuse_port=False: ran.append(reuse_port)
        )

        server._fork_and_run()

        assert len(forks) == 2
        assert ran == [True]
        assert killed == [(101, signal.SIGTERM), (102, signal.SIGTERM)]
        assert waited == [101, 102]

    def test_fork_and_run_child_path(self, monkeypatch):
        server = ZerServer(secret=TEST_SECRET, num_processes=2)
        server._workers["old"] = object()  # type: ignore[assignment]
        monkeypatch.setattr(os, "fork", lambda: 0)
        monkeypatch.setattr(signal, "signal", lambda sig, handler: None)

        def fake_exit(code: int) -> None:
            raise SystemExit(code)

        monkeypatch.setattr(os, "_exit", fake_exit)
        ran = []
        server._run_event_loop = (  # type: ignore[method-assign]
            lambda reuse_port=False: ran.append(reuse_port)
        )

        with pytest.raises(SystemExit) as exc:
            server._fork_and_run()
        assert exc.value.code == 0
        assert ran == [True]
        assert server._workers == {}

    def test_dispatch_threadsafe_requires_thread_server(self):
        server = ZerServer(secret=TEST_SECRET)
        with pytest.raises(RuntimeError):
            server.dispatch_threadsafe("echo", {})

    def test_run_event_loop_falls_back_when_uvloop_missing(self, monkeypatch):
        server = ZerServer(secret=TEST_SECRET, use_uvloop=True)
        monkeypatch.setitem(sys.modules, "uvloop", None)
        called = []

        def fake_run(coro) -> None:
            called.append(True)
            coro.close()

        monkeypatch.setattr(asyncio, "run", fake_run)
        server._run_event_loop(reuse_port=False)
        assert called == [True]

    async def test_start_falls_back_when_uvloop_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "uvloop", None)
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

    async def test_run_in_thread_and_dispatch_threadsafe(self):
        port = next_port()
        server = make_server(port)
        server._use_uvloop = True
        worker, _ = make_worker(port, "w-thread")
        worker.ping_interval = 0.05
        worker.reconnect = False

        server.run_in_thread()
        server.wait_ready()
        worker_task = asyncio.create_task(worker.start())
        try:
            assert await _wait_active(server, "w-thread")
            with pytest.raises(RuntimeError):
                server.run_in_thread()
            result = await asyncio.to_thread(
                server.dispatch_threadsafe, "add", {"a": 2, "b": 3}
            )
            assert result == {"result": 5}
        finally:
            worker.stop()
            server.stop_thread()
            await asyncio.wait_for(worker_task, 2.0)
        assert server._thread is None

    def test_process_local_hmac_cache_and_registries(self):
        repo_root = Path(__file__).resolve().parents[1]
        validator = HMACValidator(secret=TEST_SECRET)
        token = validator.generate(worker_id="w1")
        assert validator.validate(token)["worker_id"] == "w1"

        script = (
            "import sys\n"
            "from zernode.auth import HMACValidator, APIKeyValidator, BearerValidator\n"
            "v = HMACValidator(secret=sys.argv[1])\n"
            "print('hmac', v.validate(sys.argv[2])['worker_id'])\n"
            "print('api', APIKeyValidator().generate(worker_id='w1'))\n"
            "print('bearer', BearerValidator().generate(worker_id='w1'))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script, TEST_SECRET, token],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = proc.stdout.strip().splitlines()
        assert lines[0] == "hmac w1"
        api_key = lines[1].split(" ", 1)[1]
        bearer = lines[2].split(" ", 1)[1]

        with pytest.raises(AuthenticationError):
            APIKeyValidator().validate(api_key)
        with pytest.raises(AuthenticationError):
            BearerValidator().validate(bearer)

    async def test_hmac_worker_end_to_end_with_token_provider(self):
        port = next_port()
        auth_secret = "hmac-auth-secret-32-bytes-long!!"
        validator = HMACValidator(secret=auth_secret)
        server = ZerServer(
            host="127.0.0.1",
            port=port,
            secret=TEST_SECRET,
            auth_secret=auth_secret,
            auth_manager=AuthManager().add_validator(validator),
            stress_config=StressTestConfig(
                latency_pings=2, throughput_messages=2, pass_threshold=0.1
            ),
        )

        @server.handler("echo")
        async def echo(payload: dict) -> dict:
            return payload

        worker = ZerWorker(
            url=f"ws://127.0.0.1:{port}",
            worker_id="w-hmac",
            secret=TEST_SECRET,
            token=validator.generate(worker_id="w-hmac"),
            token_type=TokenType.HMAC,
            token_provider=lambda: validator.generate(worker_id="w-hmac"),
            reconnect=False,
            ping_interval=0.05,
        )

        @worker.handler("echo")
        async def worker_echo(payload: dict) -> dict:
            return payload

        server_task = asyncio.create_task(server.start())
        await asyncio.sleep(0.2)
        worker_task = asyncio.create_task(worker.start())
        try:
            assert await _wait_active(server, "w-hmac")
            result = await server.dispatch("echo", {"x": 1}, timeout=2.0)
            assert result == {"x": 1}
        finally:
            worker.stop()
            server.stop()
            await asyncio.gather(
                server_task, worker_task, return_exceptions=True
            )
