"""FastAPI router for email/password authentication and password reset."""

from __future__ import annotations

import os
from urllib.parse import quote

from fastapi import APIRouter, Depends, Header, HTTPException, status

from pipelineguardian.auth import db
from pipelineguardian.auth.dependencies import require_authenticated_user
from pipelineguardian.auth.mailer import is_smtp_configured, send_password_reset_email
from pipelineguardian.auth.schemas import (
    AuthTokenResponse,
    ForgotPasswordRequest,
    LoginRequest,
    RegisterRequest,
    ResetPasswordRequest,
    UserOut,
)
from pipelineguardian.auth.security import (
    generate_token,
    get_reset_token_ttl_seconds,
    get_session_ttl_seconds,
    hash_password,
    hash_token,
    normalize_email,
    validate_password,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _get_frontend_base_url() -> str:
    configured = os.environ.get("FRONTEND_URL", "").strip().rstrip("/")
    return configured or "http://localhost:3000"


def _to_user_out(user: dict) -> UserOut:
    return UserOut(
        id=user["id"],
        email=user["email"],
        full_name=user.get("full_name"),
        email_verified=bool(user.get("email_verified")),
    )


def _issue_session_response(user: dict) -> AuthTokenResponse:
    raw_token = generate_token("pga")
    session = db.create_session(
        user_id=user["id"],
        token_hash=hash_token(raw_token),
        ttl_seconds=get_session_ttl_seconds(),
    )
    return AuthTokenResponse(
        access_token=raw_token,
        token_type="bearer",
        expires_at=session["expires_at"],
        user=_to_user_out(user),
    )


@router.get("/config")
def auth_config():
    return {
        "smtp_configured": is_smtp_configured(),
        "session_ttl_seconds": get_session_ttl_seconds(),
    }


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest):
    db.init_db()
    try:
        email = normalize_email(payload.email)
        validate_password(payload.password)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    if db.get_user_by_email(email) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = db.create_user(
        email=email,
        full_name=payload.full_name,
        password_hash=hash_password(payload.password),
        email_verified=False,
    )
    return _issue_session_response(user)


@router.post("/login", response_model=AuthTokenResponse)
def login(payload: LoginRequest):
    db.init_db()
    try:
        email = normalize_email(payload.email)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    user = db.get_user_by_email(email)
    if user is None or not verify_password(payload.password, user.get("password_hash")):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    if not user["is_active"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="User account is disabled.")

    return _issue_session_response(user)


@router.get("/me", response_model=UserOut)
def get_me(current_user: dict = Depends(require_authenticated_user)):
    return UserOut(
        id=current_user["id"],
        email=current_user["email"],
        full_name=current_user.get("full_name"),
        email_verified=current_user["email_verified"],
    )


@router.post("/logout")
def logout(authorization: str | None = Header(default=None)):
    db.init_db()
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        if token:
            db.revoke_session_by_token_hash(hash_token(token))
    return {"status": "logged_out"}


@router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordRequest):
    db.init_db()
    try:
        email = normalize_email(payload.email)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    user = db.get_user_by_email(email)
    delivered = False
    if user is not None and user["is_active"]:
        raw_reset_token = generate_token("pgr")
        db.create_reset_token(
            user_id=user["id"],
            token_hash=hash_token(raw_reset_token),
            ttl_seconds=get_reset_token_ttl_seconds(),
        )
        reset_url = f"{_get_frontend_base_url()}/auth?mode=reset&token={quote(raw_reset_token)}"
        try:
            delivered = send_password_reset_email(to_email=user["email"], reset_url=reset_url)
        except Exception:
            delivered = False

    return {
        "status": "ok",
        "message": "If an account with that email exists, password reset instructions have been issued.",
        "email_sent": delivered,
    }


@router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest):
    db.init_db()
    try:
        validate_password(payload.new_password)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    user_id = db.consume_reset_token(hash_token(payload.token.strip()))
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset token is invalid or has expired.",
        )

    db.update_user_password(user_id, hash_password(payload.new_password))
    db.revoke_all_user_sessions(user_id)
    return {"status": "password_reset", "message": "Password updated. You may now sign in."}
