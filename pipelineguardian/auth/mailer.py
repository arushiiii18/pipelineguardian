"""
mailer.py — optional SMTP password-reset delivery without leaking tokens to logs.
"""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage


def is_smtp_configured() -> bool:
    return bool(os.environ.get("SMTP_HOST", "").strip() and os.environ.get("SMTP_FROM", "").strip())


def send_password_reset_email(*, to_email: str, reset_url: str) -> bool:
    """Send password reset link if SMTP is configured; returns True when delivered."""
    host = os.environ.get("SMTP_HOST", "").strip()
    sender = os.environ.get("SMTP_FROM", "").strip()
    if not host or not sender:
        return False

    port = int(os.environ.get("SMTP_PORT", "587"))
    username = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASSWORD", "").strip()
    use_tls = os.environ.get("SMTP_USE_TLS", "true").strip().lower() in ("1", "true", "yes")

    msg = EmailMessage()
    msg["Subject"] = "PipelineGuardian Password Reset"
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(
        "A password reset was requested for your PipelineGuardian account.\n\n"
        f"Open the link below within 15 minutes to set a new password:\n{reset_url}\n\n"
        "If you did not request this, you can safely ignore this message.\n"
    )

    with smtplib.SMTP(host, port, timeout=15) as smtp:
        if use_tls:
            smtp.starttls()
        if username and password:
            smtp.login(username, password)
        smtp.send_message(msg)
    return True
