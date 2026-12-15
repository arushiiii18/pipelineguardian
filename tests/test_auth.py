"""Tests for email/password authentication, password reset, session security, and /audit protection."""

from __future__ import annotations

import os
import sqlite3
import time
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from pipelineguardian.api import app
from pipelineguardian.tools.llm_only_auditor import LLMAuditResult, LLMFinding
from pipelineguardian.models import Category, Severity

client = TestClient(app)
HERE = os.path.dirname(__file__)
FIXTURES_DIR = os.path.join(HERE, "..", "eval", "synthetic_notebooks")


@pytest.fixture(autouse=True)
def isolated_auth_db(tmp_path, monkeypatch):
    db_file = tmp_path / "auth_test.db"
    monkeypatch.setenv("PIPELINEGUARDIAN_DB_PATH", str(db_file))
    monkeypatch.setenv("FRONTEND_URL", "http://localhost:3000")
    yield db_file


def test_public_endpoints_do_not_require_auth():
    assert client.get("/health").status_code == 200
    caps = client.get("/capabilities")
    assert caps.status_code == 200
    assert caps.json()["auth_required_for_audit"] is True
    cfg = client.get("/auth/config")
    assert cfg.status_code == 200
    assert "session_ttl_seconds" in cfg.json()


def test_register_hashes_password_and_session_token(isolated_auth_db):
    raw_pw = "ResearchSecret123!"
    r = client.post(
        "/auth/register",
        json={"email": "  Researcher@Lab.ORG ", "password": raw_pw, "full_name": "Ada Lovelace"},
    )
    assert r.status_code == 201
    body = r.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "researcher@lab.org"
    assert body["user"]["full_name"] == "Ada Lovelace"
    token = body["access_token"]

    conn = sqlite3.connect(str(isolated_auth_db))
    row = conn.execute("SELECT email, password_hash FROM users WHERE email = ?", ("researcher@lab.org",)).fetchone()
    assert row is not None
    assert row[1].startswith("scrypt$")
    assert raw_pw not in row[1]

    sess_row = conn.execute("SELECT token_hash FROM sessions").fetchone()
    conn.close()
    assert sess_row is not None
    assert sess_row[0] != token


def test_register_validation_and_duplicate_email_rejected():
    bad_email = client.post("/auth/register", json={"email": "not-an-email", "password": "ValidPassword123"})
    assert bad_email.status_code == 400

    short_pw = client.post("/auth/register", json={"email": "a@example.com", "password": "short"})
    assert short_pw.status_code == 400

    ok = client.post("/auth/register", json={"email": "dup@example.com", "password": "ValidPassword123"})
    assert ok.status_code == 201

    dup = client.post("/auth/register", json={"email": "DUP@example.com", "password": "ValidPassword123"})
    assert dup.status_code == 409


def test_login_logout_and_invalid_credentials():
    client.post("/auth/register", json={"email": "user@example.com", "password": "ValidPassword123"})

    bad_pw = client.post("/auth/login", json={"email": "user@example.com", "password": "WrongPassword99"})
    assert bad_pw.status_code == 401

    unknown = client.post("/auth/login", json={"email": "nobody@example.com", "password": "ValidPassword123"})
    assert unknown.status_code == 401

    good = client.post("/auth/login", json={"email": "user@example.com", "password": "ValidPassword123"})
    assert good.status_code == 200
    token = good.json()["access_token"]

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "user@example.com"

    out = client.post("/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert out.status_code == 200

    after = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert after.status_code == 401


def test_expired_and_disabled_sessions_rejected(isolated_auth_db):
    reg = client.post("/auth/register", json={"email": "exp@example.com", "password": "ValidPassword123"})
    token = reg.json()["access_token"]
    user_id = reg.json()["user"]["id"]

    conn = sqlite3.connect(str(isolated_auth_db))
    conn.execute("UPDATE sessions SET expires_at = ?", (int(time.time()) - 10,))
    conn.commit()
    conn.close()

    r_exp = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r_exp.status_code == 401

    login = client.post("/auth/login", json={"email": "exp@example.com", "password": "ValidPassword123"})
    fresh_token = login.json()["access_token"]
    conn = sqlite3.connect(str(isolated_auth_db))
    conn.execute("UPDATE users SET is_active = 0 WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()

    r_disabled = client.get("/auth/me", headers={"Authorization": f"Bearer {fresh_token}"})
    assert r_disabled.status_code == 403


def test_forgot_and_reset_password_workflow(monkeypatch):
    reg = client.post("/auth/register", json={"email": "reset@example.com", "password": "OldPassword123"})
    old_token = reg.json()["access_token"]

    captured: list[str] = []

    def fake_send(*, to_email: str, reset_url: str) -> bool:
        captured.append(reset_url)
        return True

    monkeypatch.setattr("pipelineguardian.auth.router.send_password_reset_email", fake_send)

    unk = client.post("/auth/forgot-password", json={"email": "missing@example.com"})
    assert unk.status_code == 200
    assert captured == []

    known = client.post("/auth/forgot-password", json={"email": "reset@example.com"})
    assert known.status_code == 200
    assert known.json()["email_sent"] is True
    assert len(captured) == 1

    reset_token = parse_qs(urlparse(captured[0]).query)["token"][0]
    done = client.post(
        "/auth/reset-password",
        json={"token": reset_token, "new_password": "NewStrongPassword456"},
    )
    assert done.status_code == 200

    assert client.get("/auth/me", headers={"Authorization": f"Bearer {old_token}"}).status_code == 401
    reuse = client.post(
        "/auth/reset-password",
        json={"token": reset_token, "new_password": "AnotherPassword789"},
    )
    assert reuse.status_code == 400
    assert client.post("/auth/login", json={"email": "reset@example.com", "password": "OldPassword123"}).status_code == 401
    assert client.post("/auth/login", json={"email": "reset@example.com", "password": "NewStrongPassword456"}).status_code == 200


def test_audit_protected_and_supports_all_conditions(monkeypatch):
    path = os.path.join(FIXTURES_DIR, "01_scaler_leak.py")
    with open(path, "rb") as f:
        unauth = client.post("/audit", files={"source_file": ("01_scaler_leak.py", f, "text/x-python")})
    assert unauth.status_code == 401

    reg = client.post("/auth/register", json={"email": "auditor@example.com", "password": "ValidPassword123"})
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = LLMAuditResult(
        findings=[
            LLMFinding(
                category=Category.PREPROCESSING,
                severity=Severity.HIGH,
                message="Scaler fit before split.",
                evidence="scaler.fit_transform(X)",
                line=11,
                suggested_fix="Fit on training split only.",
            )
        ]
    )
    monkeypatch.setattr("pipelineguardian.tools.llm_only_auditor.build_default_llm", lambda: mock_llm)
    monkeypatch.setattr("pipelineguardian.tools.llm_context_auditor.build_default_llm", lambda: mock_llm)

    for cond in ("production", "rule_only", "llm_only", "llm_with_context", "hybrid"):
        with open(path, "rb") as f:
            r = client.post(
                "/audit",
                files={"source_file": ("01_scaler_leak.py", f, "text/x-python")},
                data={"condition": cond},
                headers=headers,
            )
        assert r.status_code == 200
        assert len(r.json()["issues"]) >= 1

    client.post("/auth/logout", headers=headers)
    with open(path, "rb") as f:
        after_logout = client.post(
            "/audit",
            files={"source_file": ("01_scaler_leak.py", f, "text/x-python")},
            headers=headers,
        )
    assert after_logout.status_code == 401
