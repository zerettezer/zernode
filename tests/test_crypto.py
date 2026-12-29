"""
tests/test_crypto.py — AES-256-GCM encryption / decryption tests.
"""
from __future__ import annotations

import base64
import os
import pytest

from zernode.crypto import AESCipher, derive_key, cipher_from_passphrase
from zernode.exceptions import EncryptionError


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------

class TestDeriveKey:
    def test_returns_32_byte_key(self):
        key, salt = derive_key("test-passphrase")
        assert len(key) == 32

    def test_deterministic_with_same_input(self):
        key1, salt1 = derive_key("same-pass")
        key2, salt2 = derive_key("same-pass")
        # default salt is fixed → same passphrase always gives same key
        assert key1 == key2
        assert salt1 == salt2

    def test_different_passphrase_gives_different_key(self):
        key1, _ = derive_key("pass-A")
        key2, _ = derive_key("pass-B")
        assert key1 != key2

    def test_custom_salt_is_honoured(self):
        custom_salt = b"custom-salt-16by"
        key1, s1 = derive_key("p", custom_salt)
        key2, s2 = derive_key("p", custom_salt)
        assert key1 == key2
        assert s1 == custom_salt

    def test_custom_salt_differs_from_default(self):
        key_default, _ = derive_key("p")
        key_custom,  _ = derive_key("p", os.urandom(16))
        assert key_default != key_custom


# ---------------------------------------------------------------------------
# AESCipher construction
# ---------------------------------------------------------------------------

class TestAESCipherConstruction:
    def test_accepts_32_byte_key(self):
        key, _ = derive_key("valid-key")
        cipher = AESCipher(key)
        assert cipher is not None

    def test_rejects_short_key(self):
        with pytest.raises(EncryptionError, match="32-byte"):
            AESCipher(b"short")

    def test_rejects_long_key(self):
        with pytest.raises(EncryptionError, match="32-byte"):
            AESCipher(b"x" * 64)


# ---------------------------------------------------------------------------
# Encrypt / decrypt round-trip
# ---------------------------------------------------------------------------

class TestEncryptDecrypt:
    @pytest.fixture(autouse=True)
    def cipher(self):
        key, _ = derive_key("round-trip-test")
        self.cipher = AESCipher(key)

    def test_roundtrip_string(self):
        plain = "hello, zernode!"
        enc   = self.cipher.encrypt(plain)
        dec   = self.cipher.decrypt(enc)
        assert dec == plain

    def test_roundtrip_bytes(self):
        # encrypt() accepts bytes, decrypt() returns str (UTF-8 decode).
        # Only UTF-8-compatible byte sequences can roundtrip as str.
        plain = b"binary payload \x00\x41\x42"   # valid UTF-8 bytes
        enc   = self.cipher.encrypt(plain)
        dec   = self.cipher.decrypt(enc)
        assert dec == plain.decode("utf-8")

    def test_roundtrip_non_utf8_bytes_raises(self):
        """Raw bytes with invalid UTF-8 (e.g. \xff) raise EncryptionError on decrypt."""
        enc = self.cipher.encrypt(b"bad \xff byte")
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(enc)

    def test_roundtrip_empty_string(self):
        enc = self.cipher.encrypt("")
        dec = self.cipher.decrypt(enc)
        assert dec == ""

    def test_roundtrip_json(self):
        import json
        data = json.dumps({"worker_id": "w1", "payload": {"a": 1, "b": [2, 3]}})
        dec  = self.cipher.decrypt(self.cipher.encrypt(data))
        assert json.loads(dec) == json.loads(data)

    def test_roundtrip_unicode(self):
        plain = "Привет, мир! 🌍"
        dec   = self.cipher.decrypt(self.cipher.encrypt(plain))
        assert dec == plain

    def test_roundtrip_large_payload(self):
        plain = "A" * 100_000
        dec   = self.cipher.decrypt(self.cipher.encrypt(plain))
        assert dec == plain

    def test_ciphertexts_are_unique(self):
        """Same plaintext must produce different ciphertexts (random nonce)."""
        plain = "same input"
        enc1  = self.cipher.encrypt(plain)
        enc2  = self.cipher.encrypt(plain)
        assert enc1 != enc2

    def test_decrypt_with_wrong_key_raises(self):
        key1, _ = derive_key("key-one")
        key2, _ = derive_key("key-two", b"different-salt!")
        c1 = AESCipher(key1)
        c2 = AESCipher(key2)
        enc = c1.encrypt("secret")
        with pytest.raises(EncryptionError):
            c2.decrypt(enc)

    def test_decrypt_tampered_data_raises(self):
        enc  = self.cipher.encrypt("hello")
        blob = bytearray(base64.b64decode(enc))
        blob[-1] ^= 0xFF   # flip last byte
        bad  = base64.b64encode(bytes(blob)).decode()
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(bad)

    def test_decrypt_garbage_raises(self):
        with pytest.raises(EncryptionError):
            self.cipher.decrypt("not-valid-base64!!!")

    def test_decrypt_truncated_blob_raises(self):
        enc  = self.cipher.encrypt("hello")
        blob = base64.b64decode(enc)[:5]   # only nonce prefix
        trunc = base64.b64encode(blob).decode()
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(trunc)

    def test_string_aad_is_supported(self):
        enc = self.cipher.encrypt("payload", aad="header")
        assert self.cipher.decrypt(enc, aad="header") == "payload"
        with pytest.raises(EncryptionError):
            self.cipher.decrypt(enc, aad="wrong")

    def test_encryption_failure_is_wrapped(self):
        class _Broken:
            def encrypt(self, *args):
                raise RuntimeError("boom")

        cipher = AESCipher(derive_key("broken")[0])
        cipher._aesgcm = _Broken()
        with pytest.raises(EncryptionError, match="Encryption failed"):
            cipher.encrypt("x")


# ---------------------------------------------------------------------------
# cipher_from_passphrase factory
# ---------------------------------------------------------------------------

class TestCipherFromPassphrase:
    def test_returns_cipher_and_salt(self):
        cipher, salt = cipher_from_passphrase("p@ssw0rd")
        assert isinstance(cipher, AESCipher)
        assert isinstance(salt, bytes)

    def test_reproduces_same_key(self):
        _, salt = derive_key("p@ssw0rd")
        c1, _  = cipher_from_passphrase("p@ssw0rd", salt)
        c2, _  = cipher_from_passphrase("p@ssw0rd", salt)
        msg    = "identical keys"
        assert c1.decrypt(c1.encrypt(msg)) == msg
        # cross-decrypt must work too
        enc = c1.encrypt(msg)
        assert c2.decrypt(enc) == msg

