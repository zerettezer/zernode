"""
zernode.protocol — Message protocol, types, and (de)serialization.

Every message is a JSON object (before encryption):
{
    "id":         str   — UUID4 unique message identifier
    "type":       str   — MessageType value
    "payload":    dict  — arbitrary task/result data
    "worker_id":  str   — sender/target worker identifier (optional)
    "timestamp":  float — Unix time of creation
}

Over the wire the frame looks like:
{
    "id":      str   — same UUID (not encrypted, for routing)
    "type":    str   — same type  (not encrypted, for routing)
    "enc":     str   — base64(AES-256-GCM(json(payload + worker_id + timestamp)))
    "tag":     str   — base64 GCM auth tag (embedded inside enc blob)
    "token":   str   — auth token attached by sender
}
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------

class MessageType(str, Enum):
    # ── auth handshake ──────────────────────────────────────────────────────
    AUTH         = "auth"
    AUTH_OK      = "auth_ok"
    AUTH_FAIL    = "auth_fail"

    # ── worker registration ─────────────────────────────────────────────────
    REGISTER     = "register"
    REGISTER_OK  = "register_ok"
    REGISTER_FAIL = "register_fail"

    # ── stress testing ──────────────────────────────────────────────────────
    STRESS_START  = "stress_start"
    STRESS_PING   = "stress_ping"
    STRESS_PONG   = "stress_pong"
    STRESS_RESULT = "stress_result"
    STRESS_PASSED = "stress_passed"
    STRESS_FAILED = "stress_failed"

    # ── tasks ───────────────────────────────────────────────────────────────
    TASK         = "task"
    TASK_ACK     = "task_ack"
    RESULT       = "result"
    ERROR        = "error"

    # ── health ──────────────────────────────────────────────────────────────
    PING         = "ping"
    PONG         = "pong"
    HEARTBEAT    = "heartbeat"

    # ── lifecycle ───────────────────────────────────────────────────────────
    DISCONNECT   = "disconnect"
    SUSPEND      = "suspend"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Message:
    """Internal (decrypted) message representation."""
    type: MessageType
    payload: dict[str, Any] = field(default_factory=dict)
    worker_id: str = ""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "Message":
        payload = d.get("payload", {})
        if not isinstance(payload, dict):
            raise ValueError("Message payload must be a JSON object.")
        worker_id = d.get("worker_id", "")
        if not isinstance(worker_id, str):
            raise ValueError("Message worker_id must be a string.")
        return cls(
            id=d.get("id", str(uuid.uuid4())),
            type=MessageType(d["type"]),
            payload=payload,
            worker_id=worker_id,
            timestamp=d.get("timestamp", time.time()),
        )

    @classmethod
    def from_json(cls, raw: str) -> "Message":
        return cls.from_dict(json.loads(raw))


@dataclass
class Frame:
    """Wire-level frame (partially encrypted)."""
    id: str
    type: str
    enc: str          # base64 AES-256-GCM ciphertext (includes nonce+tag)
    token: str = ""

    def aad(self) -> bytes:
        """Authenticated header bytes bound to the encrypted body."""
        return json.dumps(
            [self.id, self.type],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()

    def to_json(self) -> str:
        return json.dumps({
            "id":    self.id,
            "type":  self.type,
            "enc":   self.enc,
            "token": self.token,
        })

    @classmethod
    def from_json(cls, raw: str) -> "Frame":
        d = json.loads(raw)
        if not isinstance(d, dict):
            raise ValueError("Frame must be a JSON object.")
        frame_id = d["id"]
        frame_type = d["type"]
        enc = d["enc"]
        token = d.get("token", "")
        if not all(isinstance(v, str) for v in (frame_id, frame_type, enc, token)):
            raise ValueError("Frame fields must be strings.")
        return cls(
            id=frame_id,
            type=frame_type,
            enc=enc,
            token=token,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_message(
    msg_type: MessageType,
    payload: dict | None = None,
    worker_id: str = "",
) -> Message:
    return Message(type=msg_type, payload=payload or {}, worker_id=worker_id)

