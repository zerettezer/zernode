"""
Example 07 — Standalone crypto usage
======================================
The ``zernode.crypto`` module can be used independently of the server/worker
stack — useful for encrypting data at rest, signing payloads, or building
custom transports.

Topics covered
--------------
1. Deriving a 256-bit key from a human-readable passphrase with
   PBKDF2-HMAC-SHA256 (:func:`derive_key`).
2. Encrypting and decrypting arbitrary strings / bytes with AES-256-GCM
   (:class:`AESCipher`).
3. The convenience factory :func:`cipher_from_passphrase`.
4. Tamper-detection: modified ciphertext raises :exc:`EncryptionError`.
5. Different passphrases → different ciphertexts and failed decryption.
6. Encrypting structured data (JSON payloads).

Run:
    python examples/07_crypto_standalone/run.py
"""

import base64
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from zernode.crypto import AESCipher, derive_key, cipher_from_passphrase
from zernode.exceptions import EncryptionError


def separator(title: str) -> None:
    print(f"\n── {title} {'─' * (55 - len(title))}")


# ---------------------------------------------------------------------------
# 1. Key derivation
# ---------------------------------------------------------------------------

separator("Key derivation")

passphrase = "super-secret-passphrase-42"

key, salt = derive_key(passphrase)
print(f"  passphrase : {passphrase!r}")
print(f"  key (hex)  : {key.hex()[:32]}…  ({len(key)} bytes)")
print(f"  salt       : {salt!r}")

# Same passphrase → same key (deterministic salt).
key2, _   = derive_key(passphrase)
assert key == key2, "Key derivation must be deterministic"
print(f"  deterministic: ✓  (key2 == key)")

# Custom salt → different key.
key3, salt3 = derive_key(passphrase, salt=b"my-custom-salt-01")
assert key != key3, "Different salt should produce different key"
print(f"  custom salt  : ✓  (key3 != key)")


# ---------------------------------------------------------------------------
# 2. Encrypt / decrypt
# ---------------------------------------------------------------------------

separator("Encrypt / Decrypt")

cipher     = AESCipher(key)
plaintext  = "Hello, zernode! 🔒"

ciphertext = cipher.encrypt(plaintext)
decrypted  = cipher.decrypt(ciphertext)

print(f"  plaintext  : {plaintext!r}")
print(f"  ciphertext : {ciphertext[:40]}…  ({len(ciphertext)} chars, base64)")
print(f"  decrypted  : {decrypted!r}")
assert decrypted == plaintext
print(f"  round-trip : ✓")

# Each call produces a different ciphertext (random nonce).
ct2 = cipher.encrypt(plaintext)
assert ciphertext != ct2, "Nonces must be unique per encryption"
print(f"  unique nonce: ✓  (ct1 != ct2 even for same plaintext)")


# ---------------------------------------------------------------------------
# 3. cipher_from_passphrase convenience factory
# ---------------------------------------------------------------------------

separator("cipher_from_passphrase")

cipher2, salt2 = cipher_from_passphrase("another-passphrase")
msg      = "Built with the convenience factory."
ct       = cipher2.encrypt(msg)
assert cipher2.decrypt(ct) == msg
print(f"  message    : {msg!r}")
print(f"  round-trip : ✓")


# ---------------------------------------------------------------------------
# 4. Tamper detection (GCM authentication tag)
# ---------------------------------------------------------------------------

separator("Tamper detection")

ct_bytes    = bytearray(base64.b64decode(ciphertext))
ct_bytes[20] ^= 0xFF                          # flip 8 bits in the ciphertext
tampered    = base64.b64encode(bytes(ct_bytes)).decode()

try:
    cipher.decrypt(tampered)
    print("  ✗  TAMPER NOT DETECTED — this should not happen!")
except EncryptionError as exc:
    print(f"  ✓  Tamper detected: {exc}")


# ---------------------------------------------------------------------------
# 5. Wrong key → decryption fails
# ---------------------------------------------------------------------------

separator("Wrong key")

wrong_key, _  = derive_key("completely-different-passphrase")
wrong_cipher  = AESCipher(wrong_key)
ct_ok         = cipher.encrypt("secret data")

try:
    wrong_cipher.decrypt(ct_ok)
    print("  ✗  Wrong key accepted — this should not happen!")
except EncryptionError as exc:
    print(f"  ✓  Wrong key rejected: {exc}")


# ---------------------------------------------------------------------------
# 6. Encrypting structured data (JSON payload)
# ---------------------------------------------------------------------------

separator("Structured data (JSON)")

payload = {
    "worker_id": "w1",
    "task":      "matrix_multiply",
    "shape":     [128, 128],
    "flags":     {"fp16": True, "async": False},
}

ct_payload = cipher.encrypt(json.dumps(payload))
recovered  = json.loads(cipher.decrypt(ct_payload))

assert recovered == payload
print(f"  original : {json.dumps(payload, separators=(',', ':'))[:60]}…")
print(f"  ciphertext length: {len(ct_payload)} chars")
print(f"  round-trip JSON : ✓")

print("\nAll crypto examples passed.\n")

