"""
tests/test_auth.py — Token management tests (JWT, APIKey, HMAC, Bearer, AuthManager).
"""
from __future__ import annotations

import time
import pytest

from zernode.auth import (
    AuthManager,
    TokenType,
    JWTValidator,
    APIKeyValidator,
    HMACValidator,
    BearerValidator,
)
from zernode.exceptions import AuthenticationError


# ---------------------------------------------------------------------------
# JWTValidator
# ---------------------------------------------------------------------------

class TestJWTValidator:
    @pytest.fixture(autouse=True)
    def validator(self):
        self.v = JWTValidator(secret="test-secret-jwt-32bytes-padded!!", default_ttl=3600)

    def test_generate_returns_string(self):
        tok = self.v.generate(worker_id="w1")
        assert isinstance(tok, str)
        assert len(tok) > 10

    def test_validate_returns_claims(self):
        tok    = self.v.generate(worker_id="w42")
        claims = self.v.validate(tok)
        assert claims["sub"] == "w42"

    def test_validate_checks_expiry(self):
        tok = self.v.generate(worker_id="w1", ttl=-1)   # already expired
        with pytest.raises(AuthenticationError, match="expired"):
            self.v.validate(tok)

    def test_validate_rejects_wrong_secret(self):
        other = JWTValidator(secret="completely-different-secret-XYZYZ")
        tok   = self.v.generate(worker_id="w1")
        with pytest.raises(AuthenticationError):
            other.validate(tok)

    def test_validate_rejects_garbage(self):
        with pytest.raises(AuthenticationError):
            self.v.validate("not.a.jwt.token")

    def test_custom_claims_preserved(self):
        tok    = self.v.generate(worker_id="w1", role="admin", region="eu")
        claims = self.v.validate(tok)
        assert claims["role"] == "admin"
        assert claims["region"] == "eu"

    def test_iat_and_exp_present(self):
        tok    = self.v.generate(worker_id="w1")
        claims = self.v.validate(tok)
        assert "iat" in claims
        assert "exp" in claims
        assert claims["exp"] > claims["iat"]


# ---------------------------------------------------------------------------
# APIKeyValidator
# ---------------------------------------------------------------------------

class TestAPIKeyValidator:
    @pytest.fixture(autouse=True)
    def validator(self):
        self.v = APIKeyValidator()

    def test_generate_returns_prefixed_key(self):
        key = self.v.generate(worker_id="w1")
        assert key.startswith("zn_")

    def test_validate_returns_meta(self):
        key  = self.v.generate(worker_id="w2", region="us")
        meta = self.v.validate(key)
        assert meta["worker_id"] == "w2"
        assert meta["region"] == "us"

    def test_validate_unknown_key_raises(self):
        with pytest.raises(AuthenticationError, match="Unknown"):
            self.v.validate("zn_nonexistent_key")

    def test_revoke_key(self):
        key = self.v.generate(worker_id="w3")
        self.v.validate(key)   # ok
        self.v.revoke_key(key)
        with pytest.raises(AuthenticationError):
            self.v.validate(key)

    def test_add_external_key(self):
        key = "zn_external_manually_added_key"
        self.v.add_key(key, {"worker_id": "w-ext"})
        meta = self.v.validate(key)
        assert meta["worker_id"] == "w-ext"

    def test_multiple_keys_independent(self):
        k1 = self.v.generate(worker_id="w1")
        k2 = self.v.generate(worker_id="w2")
        assert self.v.validate(k1)["worker_id"] == "w1"
        assert self.v.validate(k2)["worker_id"] == "w2"

    def test_keys_stored_as_hashes(self):
        """Raw key must not appear in internal dict."""
        key = self.v.generate(worker_id="w1")
        assert key not in self.v._hashes

    def test_preseeded_keys(self):
        raw_key = "zn_preseeded_key_value"
        v = APIKeyValidator(keys=[raw_key])
        result = v.validate(raw_key)
        assert result == {}  # no meta for pre-seeded keys


# ---------------------------------------------------------------------------
# HMACValidator
# ---------------------------------------------------------------------------

class TestHMACValidator:
    @pytest.fixture(autouse=True)
    def validator(self):
        self.v = HMACValidator(secret="hmac-test-secret", max_drift=30)

    def test_generate_and_validate(self):
        tok    = self.v.generate(worker_id="w1")
        claims = self.v.validate(tok)
        assert claims["worker_id"] == "w1"

    def test_validate_returns_timestamp_and_nonce(self):
        tok    = self.v.generate(worker_id="w2")
        claims = self.v.validate(tok)
        assert "timestamp" in claims
        assert "nonce" in claims

    def test_tampered_signature_rejected(self):
        tok  = self.v.generate(worker_id="w1")
        bad  = tok[:-4] + "0000"
        with pytest.raises(AuthenticationError, match="mismatch"):
            self.v.validate(bad)

    def test_expired_token_rejected(self):
        # Validate with the SAME validator (max_drift=1) after sleeping >1 s
        v_short = HMACValidator(secret="hmac-test-secret", max_drift=1)
        tok     = v_short.generate(worker_id="w1")
        time.sleep(1.5)
        with pytest.raises(AuthenticationError, match="drift"):
            v_short.validate(tok)

    def test_malformed_token_rejected(self):
        with pytest.raises(AuthenticationError, match="Malformed"):
            self.v.validate("not:enough:parts")

    def test_wrong_secret_rejected(self):
        other = HMACValidator(secret="totally-different-secret")
        tok   = self.v.generate(worker_id="w1")
        with pytest.raises(AuthenticationError):
            other.validate(tok)


# ---------------------------------------------------------------------------
# BearerValidator
# ---------------------------------------------------------------------------

class TestBearerValidator:
    @pytest.fixture(autouse=True)
    def validator(self):
        self.v = BearerValidator()

    def test_generate_and_validate(self):
        tok    = self.v.generate(worker_id="w1")
        claims = self.v.validate(tok)
        assert claims["worker_id"] == "w1"

    def test_unknown_token_rejected(self):
        with pytest.raises(AuthenticationError, match="Unknown"):
            self.v.validate("nonexistent_token")

    def test_expired_token_rejected(self):
        tok = self.v.generate(worker_id="w1", ttl=1)   # 1-second TTL
        time.sleep(1.1)
        with pytest.raises(AuthenticationError, match="expired"):
            self.v.validate(tok)

    def test_revoke_token(self):
        tok = self.v.generate(worker_id="w1")
        self.v.validate(tok)   # ok
        self.v.revoke(tok)
        with pytest.raises(AuthenticationError):
            self.v.validate(tok)

    def test_multiple_tokens_independent(self):
        t1 = self.v.generate(worker_id="w1")
        t2 = self.v.generate(worker_id="w2")
        assert self.v.validate(t1)["worker_id"] == "w1"
        assert self.v.validate(t2)["worker_id"] == "w2"

    def test_token_without_ttl_does_not_expire(self):
        tok = self.v.generate(worker_id="w1")   # no ttl → no expiry
        claims = self.v.validate(tok)
        assert claims.get("exp") is None


# ---------------------------------------------------------------------------
# AuthManager
# ---------------------------------------------------------------------------

class TestAuthManager:
    @pytest.fixture(autouse=True)
    def manager(self):
        self.am = (
            AuthManager()
            .add_validator(JWTValidator(secret="auth-manager-secret-32bytes!!"))
            .add_validator(APIKeyValidator())
            .add_validator(HMACValidator(secret="auth-manager-secret-32bytes!!"))
            .add_validator(BearerValidator())
        )

    def test_generate_jwt(self):
        tok = self.am.generate(TokenType.JWT, worker_id="w1")
        assert tok

    def test_generate_api_key(self):
        key = self.am.generate(TokenType.API_KEY, worker_id="w2")
        assert key.startswith("zn_")

    def test_validate_jwt(self):
        tok    = self.am.generate(TokenType.JWT, worker_id="w1")
        claims = self.am.validate(tok, token_type=TokenType.JWT)
        assert claims["sub"] == "w1"

    def test_auto_detect_jwt(self):
        tok    = self.am.generate(TokenType.JWT, worker_id="w1")
        claims = self.am.validate(tok)   # no explicit type
        assert "sub" in claims

    def test_auto_detect_api_key(self):
        key    = self.am.generate(TokenType.API_KEY, worker_id="w2")
        meta   = self.am.validate(key)
        assert meta["worker_id"] == "w2"

    def test_auto_detect_bearer(self):
        tok    = self.am.generate(TokenType.BEARER, worker_id="w3")
        claims = self.am.validate(tok)
        assert claims["worker_id"] == "w3"

    def test_unknown_token_raises(self):
        with pytest.raises(AuthenticationError):
            self.am.validate("completely_random_garbage_token_xyz")

    def test_missing_validator_raises(self):
        am = AuthManager()
        with pytest.raises(AuthenticationError, match="No validator"):
            am.generate(TokenType.JWT, worker_id="w1")

    def test_add_validator_returns_self(self):
        am  = AuthManager()
        ret = am.add_validator(JWTValidator(secret="x" * 32))
        assert ret is am

