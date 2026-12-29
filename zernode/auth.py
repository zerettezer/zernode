"""
zernode.auth — Token management.

Supported token types
---------------------
JWT       — signed with HS256/RS256, carry claims + expiry.
API_KEY   — static UUIDs stored in a registry; fast O(1) lookup.
HMAC      — per-request HMAC-SHA256 signature of (worker_id + timestamp + nonce).
BEARER    — opaque bearer tokens (stored in a registry, same mechanics as API_KEY).

Each TokenValidator exposes:
    generate(**kwargs) -> str          — produce a new token
    validate(token, **kwargs) -> dict  — return claims or raise AuthenticationError
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
import uuid
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import jwt as pyjwt

from .exceptions import AuthenticationError


class TokenType(str, Enum):
    JWT     = "jwt"
    API_KEY = "api_key"
    HMAC    = "hmac"
    BEARER  = "bearer"


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class TokenValidator(ABC):
    token_type: TokenType

    @abstractmethod
    def generate(self, **kwargs) -> str: ...

    @abstractmethod
    def validate(self, token: str, **kwargs) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------

class JWTValidator(TokenValidator):
    """
    HMAC-SHA256 signed JWTs.

    Parameters
    ----------
    secret : str
        Shared secret for signing.
    algorithm : str
        Signing algorithm (default HS256).
    default_ttl : int
        Default token lifetime in seconds (default 3600).
    """
    token_type = TokenType.JWT

    def __init__(
        self,
        secret: str,
        algorithm: str = "HS256",
        default_ttl: int = 3_600,
    ) -> None:
        if not algorithm or algorithm.lower() == "none":
            raise ValueError("JWT algorithm must not be 'none'.")
        self._secret    = secret
        self._algorithm = algorithm
        self._ttl       = default_ttl

    def generate(self, worker_id: str = "", ttl: int | None = None, **extra) -> str:
        now = int(time.time())
        payload = {
            "sub": worker_id,
            "iat": now,
            "exp": now + (ttl or self._ttl),
            **extra,
        }
        return pyjwt.encode(payload, self._secret, algorithm=self._algorithm)

    def validate(self, token: str, **_) -> dict[str, Any]:
        try:
            return pyjwt.decode(
                token,
                self._secret,
                algorithms=[self._algorithm],
                options={"verify_exp": True, "require": ["exp"]},
            )
        except pyjwt.ExpiredSignatureError:
            raise AuthenticationError("JWT token has expired.")
        except pyjwt.InvalidTokenError as exc:
            raise AuthenticationError(f"Invalid JWT: {exc}")


# ---------------------------------------------------------------------------
# API Key
# ---------------------------------------------------------------------------

class APIKeyValidator(TokenValidator):
    """
    Static API-key registry.  Keys are stored as SHA-256 hashes.

    Parameters
    ----------
    keys : list[str] | None
        Pre-seeded API keys.  Add more with :meth:`add_key`.
    """
    token_type = TokenType.API_KEY

    def __init__(self, keys: list[str] | None = None) -> None:
        # store sha256 hex digests to avoid keeping raw keys in memory
        self._hashes: dict[str, dict] = {}
        for k in (keys or []):
            self._register(k, {})

    # ── public ────────────────────────────────────────────────────────────

    def generate(self, worker_id: str = "", **meta) -> str:
        key = f"zn_{secrets.token_urlsafe(32)}"
        self._register(key, {"worker_id": worker_id, **meta})
        return key

    def validate(self, token: str, **_) -> dict[str, Any]:
        h = self._hash(token)
        if h not in self._hashes:
            raise AuthenticationError("Unknown API key.")
        return dict(self._hashes[h])

    def add_key(self, key: str, meta: dict | None = None) -> None:
        self._register(key, meta or {})

    def revoke_key(self, key: str) -> None:
        self._hashes.pop(self._hash(key), None)

    # ── private ───────────────────────────────────────────────────────────

    def _register(self, key: str, meta: dict) -> None:
        self._hashes[self._hash(key)] = meta

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()


# ---------------------------------------------------------------------------
# HMAC
# ---------------------------------------------------------------------------

class HMACValidator(TokenValidator):
    """
    Per-request HMAC-SHA256 signatures.

    Token format (URL-safe base64 is NOT used here — kept as hex for readability):
        "<worker_id>:<timestamp>:<nonce>:<hmac_hex>"

    The timestamp must be within *max_drift* seconds of server time and
    every nonce is accepted once, which rejects replayed tokens.
    """
    token_type = TokenType.HMAC

    def __init__(self, secret: str, max_drift: int = 30) -> None:
        self._secret    = secret.encode()
        self._max_drift = max_drift
        # nonce -> expiry unix timestamp
        self._seen_nonces: dict[str, float] = {}

    def generate(self, worker_id: str = "", **_) -> str:
        ts    = str(int(time.time()))
        nonce = secrets.token_hex(8)
        sig   = self._sign(worker_id, ts, nonce)
        return f"{worker_id}:{ts}:{nonce}:{sig}"

    def validate(self, token: str, **_) -> dict[str, Any]:
        try:
            worker_id, ts_str, nonce, given_sig = token.rsplit(":", 3)
        except ValueError:
            raise AuthenticationError("Malformed HMAC token.")

        try:
            ts = int(ts_str)
        except ValueError:
            raise AuthenticationError("Malformed HMAC timestamp.")

        now = time.time()
        if abs(now - ts) > self._max_drift:
            raise AuthenticationError(
                f"HMAC token timestamp drift exceeds {self._max_drift}s."
            )

        expected = self._sign(worker_id, ts_str, nonce)
        if not hmac.compare_digest(expected, given_sig):
            raise AuthenticationError("HMAC signature mismatch.")

        expired_before = now - self._max_drift
        self._seen_nonces = {
            n: expiry for n, expiry in self._seen_nonces.items()
            if expiry >= expired_before
        }
        if nonce in self._seen_nonces:
            raise AuthenticationError("HMAC token replay detected.")
        self._seen_nonces[nonce] = ts + self._max_drift

        return {"worker_id": worker_id, "timestamp": ts, "nonce": nonce}

    def _sign(self, worker_id: str, ts: str, nonce: str) -> str:
        msg = f"{worker_id}:{ts}:{nonce}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()


# ---------------------------------------------------------------------------
# Bearer
# ---------------------------------------------------------------------------

class BearerValidator(TokenValidator):
    """
    Opaque bearer tokens stored in an in-memory registry.
    Similar to API keys but with an optional TTL.
    """
    token_type = TokenType.BEARER

    def __init__(self) -> None:
        # sha256(token) -> {"worker_id": ..., "exp": float | None, ...}
        self._registry: dict[str, dict] = {}

    def generate(self, worker_id: str = "", ttl: int | None = None, **meta) -> str:
        token = secrets.token_urlsafe(48)
        exp   = (time.time() + ttl) if (ttl is not None and ttl > 0) else None
        self._registry[self._hash(token)] = {"worker_id": worker_id, "exp": exp, **meta}
        return token

    def validate(self, token: str, **_) -> dict[str, Any]:
        h = self._hash(token)
        info = self._registry.get(h)
        if info is None:
            raise AuthenticationError("Unknown bearer token.")
        if info.get("exp") is not None and time.time() > info["exp"]:
            del self._registry[h]
            raise AuthenticationError("Bearer token has expired.")
        return dict(info)

    def revoke(self, token: str) -> None:
        self._registry.pop(self._hash(token), None)

    @staticmethod
    def _hash(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()


# ---------------------------------------------------------------------------
# AuthManager — facade
# ---------------------------------------------------------------------------

class AuthManager:
    """
    Multi-strategy authentication manager.

    Example
    -------
    ::
        auth = AuthManager()
        auth.add_validator(JWTValidator(secret="s3cr3t"))
        auth.add_validator(APIKeyValidator())

        token = auth.generate(TokenType.JWT, worker_id="w1")
        claims = auth.validate(token)   # auto-detects type
    """

    def __init__(self) -> None:
        self._validators: dict[TokenType, TokenValidator] = {}

    # ── configuration ─────────────────────────────────────────────────────

    def add_validator(self, validator: TokenValidator) -> "AuthManager":
        self._validators[validator.token_type] = validator
        return self

    # ── public ────────────────────────────────────────────────────────────

    def generate(self, token_type: TokenType, **kwargs) -> str:
        v = self._get(token_type)
        return v.generate(**kwargs)

    def validate(self, token: str, token_type: TokenType | None = None) -> dict[str, Any]:
        """
        Validate *token*.  If *token_type* is omitted, try all registered
        validators in insertion order and return the first successful result.
        Raises :exc:`AuthenticationError` if every validator rejects the token.
        """
        if token_type is not None:
            return self._get(token_type).validate(token)

        last_exc: Exception | None = None
        for v in self._validators.values():
            try:
                return v.validate(token)
            except AuthenticationError as exc:
                last_exc = exc
        raise AuthenticationError(
            f"Token rejected by all validators. Last error: {last_exc}"
        )

    def get_validator(self, token_type: TokenType) -> TokenValidator:
        return self._get(token_type)

    # ── private ───────────────────────────────────────────────────────────

    def _get(self, token_type: TokenType) -> TokenValidator:
        v = self._validators.get(token_type)
        if v is None:
            raise AuthenticationError(
                f"No validator registered for token type '{token_type}'."
            )
        return v

