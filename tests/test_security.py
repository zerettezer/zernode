"""
tests/test_security.py — Regression tests for security hardening.
"""
from __future__ import annotations

import asyncio
import json
import jwt as pyjwt
import pytest

from zernode.auth import (
    APIKeyValidator,
    BearerValidator,
    HMACValidator,
    JWTValidator,
)
from zernode.crypto import AESCipher, derive_key
from zernode.exceptions import (
    AuthenticationError,
    EncryptionError,
    WorkerNotFound,
)
from zernode.protocol import Frame, MessageType, make_message
from zernode.reputation import WorkerStatus
from zernode.server import ZerServer, _WorkerHandle
from zernode.worker import ZerWorker
from tests.fixtures import TEST_SECRET


class _FakeWS:
    def __init__(self, raw: str) -> None:
        self._raw = raw
        self.sent: list[str] = []
        self.closed = False

    async def recv(self) -> str:
        return self._raw

    async def send(self, data: str) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True


class _YieldingWS(_FakeWS):
    async def send(self, data: str) -> None:
        await asyncio.sleep(0)
        await super().send(data)


# ---------------------------------------------------------------------------
# Frame header authentication (AAD)
# ---------------------------------------------------------------------------

class TestFrameAAD:
    @pytest.fixture(autouse=True)
    def cipher(self):
        key, _ = derive_key("aad-test-secret")
        self.cipher = AESCipher(key)

    def test_header_fields_are_authenticated(self):
        msg = make_message(MessageType.TASK, {"route": "echo"})
        frame = Frame(id=msg.id, type="task", enc="", token="tok")
        frame.enc = self.cipher.encrypt(msg.to_json(), aad=frame.aad())

        tampered_type = Frame(id=frame.id, type="result", enc=frame.enc, token=frame.token)
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(tampered_type.enc, aad=tampered_type.aad())

        tampered_id = Frame(id="other-id", type=frame.type, enc=frame.enc, token=frame.token)
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(tampered_id.enc, aad=tampered_id.aad())

    def test_aad_mismatch_rejected_without_aad(self):
        enc = self.cipher.encrypt("payload", aad=b"header")
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(enc)
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(enc, aad=b"wrong")
        assert self.cipher.decrypt(enc, aad=b"header") == "payload"

    def test_aad_is_unambiguous_for_null_bytes(self):
        f1 = Frame(id="a\x00b", type="c", enc="")
        f2 = Frame(id="a", type="b\x00c", enc="")
        assert f1.aad() != f2.aad()


# ---------------------------------------------------------------------------
# Authentication hardening
# ---------------------------------------------------------------------------

class TestAuthHardening:
    def test_jwt_requires_exp_claim(self):
        validator = JWTValidator(secret=TEST_SECRET)
        token = pyjwt.encode({"sub": "w1"}, TEST_SECRET, algorithm="HS256")
        with pytest.raises(AuthenticationError):
            validator.validate(token)

    def test_jwt_rejects_none_algorithm(self):
        with pytest.raises(ValueError):
            JWTValidator(secret=TEST_SECRET, algorithm="none")

    def test_hmac_replay_rejected(self):
        validator = HMACValidator(secret=TEST_SECRET)
        token = validator.generate(worker_id="w1")
        assert validator.validate(token)["worker_id"] == "w1"
        with pytest.raises(AuthenticationError, match="replay"):
            validator.validate(token)

    def test_hmac_malformed_timestamp_raises_auth_error(self):
        validator = HMACValidator(secret=TEST_SECRET)
        with pytest.raises(AuthenticationError, match="Malformed"):
            validator.validate("w1:not-a-number:nonce:signature")

    def test_bearer_tokens_are_hashed_at_rest(self):
        validator = BearerValidator()
        token = validator.generate(worker_id="w1")
        assert token not in validator._registry
        assert validator.validate(token)["worker_id"] == "w1"
        validator.revoke(token)
        with pytest.raises(AuthenticationError):
            validator.validate(token)

    def test_validator_results_are_copies(self):
        api = APIKeyValidator()
        key = api.generate(worker_id="w1")
        claims = api.validate(key)
        claims["worker_id"] = "attacker"
        assert api.validate(key)["worker_id"] == "w1"

        bearer = BearerValidator()
        token = bearer.generate(worker_id="w1")
        claims = bearer.validate(token)
        claims["worker_id"] = "attacker"
        assert bearer.validate(token)["worker_id"] == "w1"


# ---------------------------------------------------------------------------
# Server hardening
# ---------------------------------------------------------------------------

class TestWorkerHardening:
    def test_token_provider_refreshes_hmac_tokens(self):
        validator = HMACValidator(secret=TEST_SECRET)
        worker = ZerWorker(
            url="ws://127.0.0.1:9",
            worker_id="w1",
            secret=TEST_SECRET,
            token=validator.generate(worker_id="w1"),
            token_provider=lambda: validator.generate(worker_id="w1"),
        )
        f1 = worker._encode(make_message(MessageType.PING))
        f2 = worker._encode(make_message(MessageType.PING))

        assert f1.token != f2.token
        assert validator.validate(f1.token)["worker_id"] == "w1"
        assert validator.validate(f2.token)["worker_id"] == "w1"
        with pytest.raises(AuthenticationError, match="replay"):
            validator.validate(f1.token)


class TestServerHardening:
    def test_default_secret_is_rejected(self):
        with pytest.raises(ValueError):
            ZerServer()
        with pytest.raises(ValueError):
            ZerServer(secret="zernode-default-secret-CHANGE-ME")

    def test_auth_secret_separates_signing_from_encryption(self):
        other = "separate-auth-signing-secret-32b"
        server = ZerServer(secret=TEST_SECRET, auth_secret=other)
        good = JWTValidator(secret=other).generate(worker_id="w1")
        bad = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        assert server.auth.validate(good)["sub"] == "w1"
        with pytest.raises(AuthenticationError):
            server.auth.validate(bad)

    async def test_handshake_rejects_worker_id_mismatch(self):
        server = ZerServer(secret=TEST_SECRET)
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="attacker")
        msg = make_message(MessageType.AUTH, {"worker_id": "victim"}, worker_id="victim")
        frame = server._encode(msg, token=token)
        ws = _FakeWS(frame.to_json())

        result = await server._handshake(ws)

        assert result is None
        assert ws.closed
        assert "victim" not in server._workers
        assert server.reputation.get("victim") is None

    async def test_handshake_rejects_duplicate_worker_id(self):
        server = ZerServer(secret=TEST_SECRET)
        existing = _WorkerHandle("w1", None)  # type: ignore[arg-type]
        server._workers["w1"] = existing
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        msg = make_message(MessageType.AUTH, {"worker_id": "w1"}, worker_id="w1")
        frame = server._encode(msg, token=token)
        ws = _FakeWS(frame.to_json())

        result = await server._handshake(ws)

        assert result is None
        assert ws.closed
        assert server._workers["w1"] is existing

    async def test_handshake_accepts_valid_identity(self):
        server = ZerServer(secret=TEST_SECRET)
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        msg = make_message(MessageType.AUTH, {"worker_id": "w1"}, worker_id="w1")
        frame = server._encode(msg, token=token)
        ws = _FakeWS(frame.to_json())

        assert await server._handshake(ws) == "w1"
        assert not ws.closed
        assert server._workers["w1"].ws is ws
        assert server.reputation.get("w1") is not None

    async def test_concurrent_duplicate_handshake_keeps_one_connection(self):
        server = ZerServer(secret=TEST_SECRET)
        token = JWTValidator(secret=TEST_SECRET).generate(worker_id="w1")
        msg = make_message(MessageType.AUTH, {"worker_id": "w1"}, worker_id="w1")
        frame = server._encode(msg, token=token)
        ws1 = _YieldingWS(frame.to_json())
        ws2 = _YieldingWS(frame.to_json())

        r1, r2 = await asyncio.gather(
            server._handshake(ws1),
            server._handshake(ws2),
        )

        assert sum(r is not None for r in (r1, r2)) == 1
        accepted = ws1 if r1 is not None else ws2
        rejected = ws2 if r1 is not None else ws1
        assert server._workers["w1"].ws is accepted
        assert rejected.closed

    async def test_auth_fail_reason_is_generic(self):
        server = ZerServer(secret=TEST_SECRET)
        bad_token = JWTValidator(secret="other-secret-32-bytes-long-enough").generate("w1")
        msg = make_message(MessageType.AUTH, {"worker_id": "w1"}, worker_id="w1")
        frame = server._encode(msg, token=bad_token)
        ws = _FakeWS(frame.to_json())

        assert await server._handshake(ws) is None
        assert ws.sent
        fail_frame = Frame.from_json(ws.sent[0])
        body = json.loads(
            server._cipher.decrypt(fail_frame.enc, aad=fail_frame.aad())
        )
        assert body["payload"]["reason"] == "Authentication failed."

    async def test_result_from_wrong_worker_ignored(self):
        server = ZerServer(secret=TEST_SECRET)
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        server._pending["task-1"] = (future, "w1")

        server._resolve_pending("task-1", {"x": 1}, worker_id="w2")
        assert not future.done()
        assert "task-1" in server._pending

        server._resolve_pending("task-1", {"x": 1}, worker_id="w1")
        assert future.result() == {"x": 1}
        assert "task-1" not in server._pending

    async def test_disconnect_fails_only_owner_tasks(self):
        server = ZerServer(secret=TEST_SECRET)
        handle = _WorkerHandle("w1", None)  # type: ignore[arg-type]
        server._workers["w1"] = handle
        server.reputation.register("w1")

        loop = asyncio.get_running_loop()
        f1 = loop.create_future()
        f2 = loop.create_future()
        server._pending["t1"] = (f1, "w1")
        server._pending["t2"] = (f2, "w2")

        server._on_worker_disconnect("w1", handle)

        assert isinstance(f1.exception(), WorkerNotFound)
        assert not f2.done()
        assert "t2" in server._pending
        assert "w1" not in server._workers

    async def test_stale_handle_disconnect_does_not_remove_new_connection(self):
        server = ZerServer(secret=TEST_SECRET)
        old = _WorkerHandle("w1", None)  # type: ignore[arg-type]
        new = _WorkerHandle("w1", None)  # type: ignore[arg-type]
        server._workers["w1"] = new

        server._on_worker_disconnect("w1", old)

        assert server._workers["w1"] is new

    async def test_dispatch_cleans_state_when_send_fails(self):
        server = ZerServer(secret=TEST_SECRET)
        server.reputation.register("w1")
        server.reputation.set_status("w1", WorkerStatus.ACTIVE)

        class _FailingHandle:
            worker_id = "w1"
            active_tasks = 0
            avg_latency = 0.0

            async def send_frame(self, frame) -> None:
                raise RuntimeError("send failed")

        handle = _FailingHandle()
        server._workers["w1"] = handle  # type: ignore[assignment]

        with pytest.raises(RuntimeError, match="send failed"):
            await server.dispatch("echo", {})

        assert server._pending == {}
        assert handle.active_tasks == 0
        stats = server.reputation.get("w1")
        assert stats.tasks_received == 1
        assert stats.tasks_failed == 1
