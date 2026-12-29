"""
zernode.crypto — AES-256-GCM encryption / decryption.

Layout of the encrypted blob (all base64-encoded as one string):
    [ 12-byte nonce ][ 16-byte GCM tag ][ ciphertext... ]

The shared secret (32 bytes) is derived from a human-readable passphrase
via PBKDF2-HMAC-SHA256 with a configurable salt.
"""

from __future__ import annotations

import base64
import hashlib
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .exceptions import EncryptionError

_NONCE_SIZE = 12   # 96-bit nonce (GCM recommendation)
_KEY_SIZE   = 32   # 256-bit key


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------

def derive_key(passphrase: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    """
    Derive a 256-bit key from *passphrase* using PBKDF2-HMAC-SHA256.

    If *salt* is None a fixed application-level salt is used so that the same
    passphrase always produces the same key on every side of the connection
    (server and worker share only the passphrase string).

    Pass an explicit *salt* only when you need an independent key derivation
    (e.g. for generating user-specific keys).

    Returns (key, salt).
    """
    if salt is None:
        # Deterministic salt: allows server and worker to derive the same key
        # from the same passphrase without out-of-band salt exchange.
        salt = b"zernode-aes256-v1"
    key = hashlib.pbkdf2_hmac(
        "sha256",
        passphrase.encode(),
        salt,
        iterations=200_000,
        dklen=_KEY_SIZE,
    )
    return key, salt


# ---------------------------------------------------------------------------
# Core encrypt / decrypt
# ---------------------------------------------------------------------------

class AESCipher:
    """
    Stateless AES-256-GCM cipher.

    Parameters
    ----------
    key : bytes
        32-byte (256-bit) secret key. Use :func:`derive_key` to create one
        from a passphrase.
    """

    def __init__(self, key: bytes) -> None:
        if len(key) != _KEY_SIZE:
            raise EncryptionError(
                f"AES-256 requires a 32-byte key, got {len(key)} bytes."
            )
        self._aesgcm = AESGCM(key)

    # ------------------------------------------------------------------
    @staticmethod
    def _aad_bytes(aad: str | bytes | None) -> bytes | None:
        if aad is None:
            return None
        if isinstance(aad, str):
            return aad.encode()
        return bytes(aad)

    # ------------------------------------------------------------------
    def encrypt(self, plaintext: str | bytes, aad: str | bytes | None = None) -> str:
        """
        Encrypt *plaintext* and return a single base64 string:
            base64(nonce + ciphertext_with_embedded_tag)

        GCM automatically appends the 16-byte auth tag to the ciphertext.
        *aad* is authenticated but not encrypted. Pass the frame header here
        so tampering with routing fields breaks decryption.
        """
        if isinstance(plaintext, str):
            plaintext = plaintext.encode()
        nonce = os.urandom(_NONCE_SIZE)
        try:
            ct = self._aesgcm.encrypt(
                nonce, plaintext, self._aad_bytes(aad)
            )  # ct includes tag
        except Exception as exc:
            raise EncryptionError(f"Encryption failed: {exc}") from exc
        blob = nonce + ct
        return base64.b64encode(blob).decode()

    # ------------------------------------------------------------------
    def decrypt(self, enc_b64: str, aad: str | bytes | None = None) -> str:
        """
        Decrypt a base64 blob produced by :meth:`encrypt`.
        Returns the plaintext as a string.
        Raises :exc:`EncryptionError` on any failure (wrong key, tampered data…).
        The *aad* value must match the value used during encryption.
        """
        try:
            blob = base64.b64decode(enc_b64, validate=True)
            nonce = blob[:_NONCE_SIZE]
            ct    = blob[_NONCE_SIZE:]
            plain = self._aesgcm.decrypt(nonce, ct, self._aad_bytes(aad))
            return plain.decode()
        except Exception as exc:
            raise EncryptionError(f"Decryption failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def cipher_from_passphrase(passphrase: str, salt: bytes | None = None) -> tuple["AESCipher", bytes]:
    """
    Build an :class:`AESCipher` from a human-readable passphrase.

    Returns (cipher, salt).  Store *salt* alongside the passphrase so that
    the same key can be reproduced on the other side.
    """
    key, salt = derive_key(passphrase, salt)
    return AESCipher(key), salt

