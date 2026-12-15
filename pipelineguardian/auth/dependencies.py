"""FastAPI dependencies for verifying Bearer session tokens on protected routes."""

from __future__ import annotations

from typing import Optional
from fastapi import Header, HTTPException, status

from pipelineguardian.auth import db
from pipelineguardian.auth.security import hash_token


def _extract_bearer_token(authorization: Optional[str]) -> str:
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required to access audit functionality.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return parts[1].strip()


def require_authenticated_user(authorization: Optional[str] = Header(default=None)) -> dict:
    """Validate Bearer session token against SQLite sessions table."""
    db.init_db()
    raw_token = _extract_bearer_token(authorization)
    token_digest = hash_token(raw_token)
    result = db.get_active_session_with_user(token_digest)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is invalid, expired, or has been logged out.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    session, user = result
    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled.",
        )
    return {
        "id": user["id"],
        "email": user["email"],
        "full_name": user["full_name"],
        "email_verified": user["email_verified"],
        "session_id": session["id"],
        "session_expires_at": session["expires_at"],
    }
