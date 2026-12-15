import io
import json
import os
import pytest
from fastapi.testclient import TestClient
from pipelineguardian.api import app

client = TestClient(app)

HERE = os.path.dirname(__file__)
FIXTURES_DIR = os.path.join(HERE, "..", "eval", "synthetic_notebooks")


@pytest.fixture
def auth_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINEGUARDIAN_DB_PATH", str(tmp_path / "api_test.db"))
    r = client.post(
        "/auth/register",
        json={"email": "apitest@example.com", "password": "StrongPassword123"},
    )
    assert r.status_code == 201
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_capabilities():
    r = client.get("/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert body["default_condition"] == "production"
    assert "rule_only" in body["conditions"]
    assert "llm_only" in body["conditions"]
    assert isinstance(body["llm_configured"], bool)
    assert body["auth_required_for_audit"] is True


def test_audit_endpoint_rejects_unauthenticated_requests():
    path = os.path.join(FIXTURES_DIR, "10_all_clean_baseline.py")
    with open(path, "rb") as f:
        r = client.post("/audit", files={"source_file": ("10_all_clean_baseline.py", f, "text/x-python")})
    assert r.status_code == 401


def test_audit_endpoint_detects_issue(auth_headers):
    path = os.path.join(FIXTURES_DIR, "05_target_in_features.py")
    with open(path, "rb") as f:
        r = client.post(
            "/audit",
            files={"source_file": ("05_target_in_features.py", f, "text/x-python")},
            headers=auth_headers,
        )
    assert r.status_code == 200
    body = r.json()
    assert any(i["check_name"] == "target_column_in_feature_list" for i in body["issues"])
    # server tempfile path must never leak to the client
    assert body["source_path"] == "05_target_in_features.py"
    assert "tmp" not in body["source_path"].lower()


def test_audit_endpoint_clean_file_no_issues(auth_headers):
    path = os.path.join(FIXTURES_DIR, "10_all_clean_baseline.py")
    with open(path, "rb") as f:
        r = client.post(
            "/audit",
            files={"source_file": ("10_all_clean_baseline.py", f, "text/x-python")},
            headers=auth_headers,
        )
    assert r.status_code == 200
    assert r.json()["issues"] == []


def test_audit_endpoint_ipynb_rule_only_detects_overlap(auth_headers):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from sklearn.linear_model import LogisticRegression\n",
                    "clf = LogisticRegression(random_state=42)\n",
                    "clf.fit(X, y)\n",
                    "acc = clf.score(X, y)\n",
                ],
            }
        ],
    }
    buf = io.BytesIO(json.dumps(nb).encode("utf-8"))
    r = client.post(
        "/audit",
        files={"source_file": ("overlap_test.ipynb", buf, "application/x-ipynb+json")},
        data={"condition": "rule_only"},
        headers=auth_headers,
    )
    assert r.status_code == 200
    body = r.json()
    assert any(i["check_name"] == "no_split_before_fit_eval" for i in body["issues"])
    assert "overlap_detector" in body["tools_run"]


def test_audit_endpoint_llm_condition_reports_unavailable_without_key(monkeypatch, auth_headers):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr("pipelineguardian.api.load_dotenv", lambda: None)
    path = os.path.join(FIXTURES_DIR, "01_scaler_leak.py")
    with open(path, "rb") as f:
        r = client.post(
            "/audit",
            files={"source_file": ("01_scaler_leak.py", f, "text/x-python")},
            data={"condition": "llm_only"},
            headers=auth_headers,
        )
    assert r.status_code == 503
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_audit_endpoint_rejects_wrong_file_type(auth_headers):
    r = client.post(
        "/audit",
        files={"source_file": ("evil.exe", b"nope", "application/octet-stream")},
        headers=auth_headers,
    )
    assert r.status_code == 400


def test_audit_endpoint_accepts_uppercase_extensions(auth_headers):
    path = os.path.join(FIXTURES_DIR, "05_target_in_features.py")
    with open(path, "rb") as f:
        r = client.post(
            "/audit",
            files={"source_file": ("TARGET.PY", f, "text/x-python")},
            headers=auth_headers,
        )
    assert r.status_code == 200
    assert any(i["check_name"] == "target_column_in_feature_list" for i in r.json()["issues"])


def test_audit_endpoint_missing_cell_source_degrades_gracefully(auth_headers):
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": []},
        ],
    }
    buf = io.BytesIO(json.dumps(nb).encode("utf-8"))
    r = client.post(
        "/audit",
        files={"source_file": ("MISSING_SOURCE.IPYNB", buf, "application/x-ipynb+json")},
        data={"condition": "rule_only"},
        headers=auth_headers,
    )
    assert r.status_code == 200
    assert r.json()["issues"] == []


def test_audit_endpoint_malformed_ipynb_on_llm_returns_422(monkeypatch, auth_headers):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    r = client.post(
        "/audit",
        files={"source_file": ("bad.ipynb", b"{not valid json", "application/x-ipynb+json")},
        data={"condition": "llm_only"},
        headers=auth_headers,
    )
    assert r.status_code == 422


def test_audit_endpoint_llm_failures_return_503(monkeypatch, auth_headers):
    from unittest.mock import MagicMock
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")

    for exc in (
        TimeoutError("Request timed out"),
        ConnectionError("Network unreachable"),
        ValueError("Invalid JSON from model"),
    ):
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = exc
        monkeypatch.setattr("pipelineguardian.tools.llm_only_auditor.build_default_llm", lambda m=mock_llm: m)
        r = client.post(
            "/audit",
            files={"source_file": ("clean.py", b"x = 1\n", "text/x-python")},
            data={"condition": "llm_only"},
            headers=auth_headers,
        )
        assert r.status_code == 503
        assert "LLM dependency unavailable" in r.json()["detail"]

    empty_llm = MagicMock()
    empty_llm.invoke.return_value = None
    monkeypatch.setattr("pipelineguardian.tools.llm_only_auditor.build_default_llm", lambda: empty_llm)
    r_empty = client.post(
        "/audit",
        files={"source_file": ("clean.py", b"x = 1\n", "text/x-python")},
        data={"condition": "llm_only"},
        headers=auth_headers,
    )
    assert r_empty.status_code == 503
    assert "empty response" in r_empty.json()["detail"].lower()
