import hashlib
import hmac
import os
import secrets
import smtplib
from email.message import EmailMessage


def load_local_env():
    """Load key=value pairs from backend/.env if the file exists."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    salt, expected = stored_hash.split("$", 1)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), expected)


def generate_otp() -> str:
    return f"{secrets.randbelow(900000) + 100000}"


def send_otp_email(to_email: str, code: str, purpose: str) -> tuple[bool, str]:
    """Send OTP via SMTP if configured in environment or backend/.env.
    Returns (sent_via_smtp, info_message).
    """
    load_local_env()
    host = os.environ.get("SMTP_HOST", "").strip()
    port = int(os.environ.get("SMTP_PORT", "587") or 587)
    user = os.environ.get("SMTP_USER", "").strip()
    pwd = os.environ.get("SMTP_PASS", "").strip()
    sender = os.environ.get("SMTP_FROM", user).strip()

    if not host or not user or not pwd or "your_email" in user:
        print(f"[AdSync OTP - {purpose}] To: {to_email} | Code: {code}", flush=True)
        return False, "SMTP not configured"

    subject = (
        "AdSync Password Reset OTP"
        if purpose == "reset"
        else "AdSync Registration Verification OTP"
    )
    body = (
        f"Hello,\n\n"
        f"Your AdSync verification OTP is: {code}\n\n"
        f"This code expires in 10 minutes.\n"
        f"If you did not request this, please ignore this email.\n"
    )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to_email
    msg.set_content(body)

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=15) as server:
            server.login(user, pwd)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls()
            server.login(user, pwd)
            server.send_message(msg)
    return True, "Email sent"
