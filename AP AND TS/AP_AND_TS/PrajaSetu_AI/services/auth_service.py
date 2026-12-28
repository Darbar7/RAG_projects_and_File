from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage

import requests


class AuthError(Exception):
    """User-safe authentication error."""


def _secret(key: str, default: str = "") -> str:
    try:
        import streamlit as st
        return str(st.secrets.get(key, default) or default)
    except Exception:
        return os.getenv(key, default)


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000)
    return salt.hex(), digest.hex()


def _verify_password(password: str, salt_hex: str, digest_hex: str) -> bool:
    return hmac.compare_digest(_hash_password(password, salt_hex)[1], digest_hex)


class AuthService:
    """
    Supabase REST-backed account starter.

    Keep SUPABASE_SERVICE_ROLE_KEY only in Streamlit secrets. The SQL schema
    creates a server-only table with RLS enabled and no public policies.
    OTP delivery uses SMTP for email or Twilio for SMS.
    """

    MAX_OTP_ATTEMPTS = 5

    def __init__(self) -> None:
        self.url = _secret("SUPABASE_URL").rstrip("/")
        self.key = _secret("SUPABASE_SERVICE_ROLE_KEY")
        # Do not fail during app startup: Guest Preview must work without account secrets.
        # The first account action will show a clear configuration error instead.

    def channels(self) -> list[str]:
        """Sign-up channels that have everything they need in Secrets."""
        if not (self.url and self.key):
            return []
        ready = []
        if all(_secret(k) for k in ("SMTP_HOST", "SMTP_USERNAME", "SMTP_PASSWORD")):
            ready.append("Email")
        if all(_secret(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER")):
            ready.append("Mobile")
        return ready

    def _headers(self) -> dict[str, str]:
        headers = {
            "apikey": self.key,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        # New sb_secret_ keys go in apikey only; legacy JWT keys also need Bearer.
        if not self.key.startswith("sb_"):
            headers["Authorization"] = f"Bearer {self.key}"
        return headers

    def _request(self, method: str, path: str, **kwargs):
        if not self.url or not self.key:
            raise AuthError(
                "Account sign-in is not configured yet. Add SUPABASE_URL and "
                "SUPABASE_SERVICE_ROLE_KEY in Streamlit Secrets. Guest Preview remains available."
            )
        try:
            response = requests.request(
                method, f"{self.url}/rest/v1/{path}",
                headers=self._headers(), timeout=20, **kwargs
            )
            if response.status_code >= 400:
                raise AuthError("Account service rejected the request. Check Supabase setup and try again.")
            return response.json() if response.content else []
        except requests.RequestException as exc:
            raise AuthError("Could not reach the account service. Please try again.") from exc

    @staticmethod
    def _normalise(identifier: str, channel: str) -> str:
        value = identifier.strip()
        if channel == "email":
            value = value.lower()
            if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", value):
                raise AuthError("Enter a valid email address.")
        else:
            digits = re.sub(r"\D", "", value)
            if len(digits) == 10:
                digits = "91" + digits
            if not (10 <= len(digits) <= 15):
                raise AuthError("Enter a valid mobile number with country code, for example +91XXXXXXXXXX.")
            value = "+" + digits
        return value

    def _find(self, identifier: str) -> dict | None:
        safe = identifier.replace('"', '\\"')
        rows = self._request(
            "GET", "app_users",
            params={"identifier": f'eq.{safe}', "select": "*", "limit": "1"},
        )
        return rows[0] if rows else None

    def _send_email(self, destination: str, code: str, purpose: str) -> None:
        host = _secret("SMTP_HOST")
        user = _secret("SMTP_USERNAME")
        password = _secret("SMTP_PASSWORD")
        sender = _secret("SMTP_FROM", user)
        port = int(_secret("SMTP_PORT", "587"))
        if not all([host, user, password, sender]):
            raise AuthError("Email OTP is not configured. Add SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD and SMTP_FROM.")
        message = EmailMessage()
        message["Subject"] = f"PrajaSetu AI verification code — {purpose}"
        message["From"] = sender
        message["To"] = destination
        message.set_content(
            f"Your PrajaSetu AI verification code is {code}.\n"
            "It expires in 5 minutes. Do not share this code with anyone."
        )
        try:
            with smtplib.SMTP(host, port, timeout=20) as server:
                server.starttls()
                server.login(user, password)
                server.send_message(message)
        except Exception as exc:
            raise AuthError("Could not send email OTP. Check SMTP credentials and provider settings.") from exc

    def _send_sms(self, destination: str, code: str, purpose: str) -> None:
        sid = _secret("TWILIO_ACCOUNT_SID")
        token = _secret("TWILIO_AUTH_TOKEN")
        sender = _secret("TWILIO_FROM_NUMBER")
        if not all([sid, token, sender]):
            raise AuthError("SMS OTP is not configured. Add your Twilio SID, token and sender number.")
        try:
            response = requests.post(
                f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                auth=(sid, token),
                data={
                    "From": sender, "To": destination,
                    "Body": f"PrajaSetu AI {purpose} code: {code}. Expires in 5 minutes. Do not share it.",
                },
                timeout=20,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise AuthError("Could not send SMS OTP. Check Twilio credentials and destination permissions.") from exc

    def _send_code(self, user: dict, purpose: str) -> None:
        sent_at = int(user.get("otp_expires_at") or 0) - 300
        if int(time.time()) - sent_at < 60:
            raise AuthError("Please wait a minute before requesting another code.")
        code = f"{secrets.randbelow(1_000_000):06d}"
        salt = secrets.token_bytes(16)
        code_hash = hashlib.pbkdf2_hmac("sha256", code.encode(), salt, 120_000).hex()
        self._request(
            "PATCH", "app_users",
            params={"id": f"eq.{user['id']}"},
            json={
                "otp_salt": salt.hex(),
                "otp_hash": code_hash,
                "otp_expires_at": int(time.time()) + 300,
                "otp_purpose": purpose,
                "otp_attempts": 0,
            },
        )
        channel = user["channel"]
        if channel == "email":
            self._send_email(user["identifier"], code, purpose)
        else:
            self._send_sms(user["identifier"], code, purpose)

    def register(self, identifier: str, channel: str, password: str, name: str) -> dict:
        identifier = self._normalise(identifier, channel)
        if len(password) < 10:
            raise AuthError("Password must contain at least 10 characters.")
        if self._find(identifier):
            raise AuthError("An account already exists for this email or mobile number.")
        salt, digest = _hash_password(password)
        rows = self._request(
            "POST", "app_users",
            json={
                "identifier": identifier, "channel": channel, "name": name.strip(),
                "password_salt": salt, "password_hash": digest,
            },
        )
        if not rows:
            raise AuthError("Could not create the account.")
        self._send_code(rows[0], "signup verification")
        return rows[0]

    def start_login(self, identifier: str, channel: str, password: str) -> dict:
        identifier = self._normalise(identifier, channel)
        user = self._find(identifier)
        if not user or not _verify_password(password, user["password_salt"], user["password_hash"]):
            raise AuthError("Invalid email/mobile number or password.")
        self._send_code(user, "sign-in verification")
        return user

    def start_password_reset(self, identifier: str, channel: str) -> None:
        identifier = self._normalise(identifier, channel)
        user = self._find(identifier)
        if user:
            try:
                self._send_code(user, "password reset")
            except AuthError:
                pass  # Same response for every address.
        # Avoid revealing whether an account exists.
        return None

    def _verify_code(self, identifier: str, code: str, purpose: str) -> dict:
        user = self._find(identifier)
        if not user:
            raise AuthError("Invalid or expired verification code.")
        if user.get("otp_purpose") != purpose or int(user.get("otp_expires_at") or 0) < int(time.time()):
            raise AuthError("Verification code expired. Request a new code.")
        attempts = int(user.get("otp_attempts") or 0)
        if attempts >= self.MAX_OTP_ATTEMPTS:
            raise AuthError("Too many wrong attempts. Request a new code.")
        # Count the attempt first. Matching on the old value stops parallel guesses.
        counted = self._request(
            "PATCH", "app_users",
            params={"id": f"eq.{user['id']}", "otp_attempts": f"eq.{attempts}"},
            json={"otp_attempts": attempts + 1},
        )
        if not counted:
            raise AuthError("Please try again.")
        salt = bytes.fromhex(user["otp_salt"])
        supplied = hashlib.pbkdf2_hmac("sha256", code.encode(), salt, 120_000).hex()
        if not hmac.compare_digest(supplied, user["otp_hash"]):
            raise AuthError("Incorrect verification code.")
        return user

    def verify_otp(self, identifier: str, code: str) -> dict:
        identifier = self._normalise(identifier, "email" if "@" in identifier else "mobile")
        user = self._find(identifier)
        if not user or user.get("otp_purpose") not in {"signup verification", "sign-in verification"}:
            raise AuthError("Invalid or expired verification code.")
        user = self._verify_code(identifier, code, user["otp_purpose"])
        self._request(
            "PATCH", "app_users",
            params={"id": f"eq.{user['id']}"},
            json={"otp_hash": None, "otp_salt": None, "otp_expires_at": None, "otp_purpose": None},
        )
        return {"id": user["id"], "identifier": user["identifier"], "channel": user["channel"], "name": user.get("name", "")}

    def complete_password_reset(self, identifier: str, code: str, new_password: str) -> None:
        identifier = self._normalise(identifier, "email" if "@" in identifier else "mobile")
        if len(new_password) < 10:
            raise AuthError("New password must contain at least 10 characters.")
        user = self._verify_code(identifier, code, "password reset")
        salt, digest = _hash_password(new_password)
        self._request(
            "PATCH", "app_users",
            params={"id": f"eq.{user['id']}"},
            json={
                "password_salt": salt, "password_hash": digest,
                "otp_hash": None, "otp_salt": None,
                "otp_expires_at": None, "otp_purpose": None,
            },
        )
