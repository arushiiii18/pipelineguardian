"""
security.py — password hashing, email/password validation, and token hashing.

Uses Python standard-library scrypt (memory-hard RFC 7914), SHA-256 token digests
(raw bearer and reset tokens are never stored in the database), and constant-time
comparisons via hmac.compare_digest.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets

_EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MIN_PASSWORD_LEN = 8
_MAX_PASSWORD_LEN = 128
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 64


def get_session_ttl_seconds() -> int:
    try:
        val = int(os.environ.get("AUTH_SESSION_TTL_SECONDS", "86400"))
        return max(60, val)
    except ValueError:
        return 86400


def get_reset_token_ttl_seconds() -> int:
    try:
        val = int(os.environ.get("AUTH_RESET_TOKEN_TTL_SECONDS", "900"))
        return max(60, val)
    except ValueError:
        return 900


def normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please provide a valid email address.")
    return cleaned


def validate_password(password: str) -> None:
    if not isinstance(password, str) or len(password) < _MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {_MIN_PASSWORD_LEN} characters long.")
    if len(password) > _MAX_PASSWORD_LEN:
        raise ValueError(f"Password must not exceed {_MAX_PASSWORD_LEN} characters.")


def hash_password(password: str) -> str:
    validate_password(password)
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    if not password or not stored_hash:
        return False
    try:
        algo, n_str, r_str, p_str, salt_hex, expected_hex = stored_hash.split("$")
        if algo != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hex)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def generate_token(prefix: str = "pga") -> str:
    return f"{prefix}_{secrets.token_urlsafe(32)}"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
