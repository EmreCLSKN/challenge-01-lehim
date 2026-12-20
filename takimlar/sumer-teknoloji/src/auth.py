"""Panel login: form-based session management (Python standard library only).

- Credentials are read from the `--auth-file` file ('user:password', single line).
- A successful login creates a random session token, issued as an `HttpOnly; SameSite=Strict` cookie.
  Sessions live in memory (a panel restart closes all sessions); default lifetime is 12 hours.
- Brute-force protection: after 5 failed attempts from one client address within 5 minutes, login is
  locked for 5 minutes.
- Non-browser tools (scripts) may also send an HTTP Basic header; the browser is never shown a password
  dialog (no WWW-Authenticate header is sent).
"""
from __future__ import annotations

import base64
import hmac
import secrets
import threading
import time

COOKIE = "t3_session"


class SessionManager:
    def __init__(self, credentials: bytes | None, lifetime_s: int = 12 * 3600,
                 max_failures: int = 5, lockout_s: int = 300):
        self.credentials = credentials             # b"user:password", or None (login disabled)
        self.user = credentials.split(b":", 1)[0].decode(errors="replace") if credentials else ""
        self.lifetime = lifetime_s
        self.max_failures = max_failures
        self.lockout_s = lockout_s
        self._sessions: dict[str, tuple[str, float]] = {}
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """Is login required?"""
        return self.credentials is not None

    # --- login / logout ---
    def locked_for(self, client: str) -> int:
        """Remaining lockout seconds, or 0 if not locked."""
        now = time.time()
        with self._lock:
            f = [t for t in self._failures.get(client, []) if now - t < self.lockout_s]
            self._failures[client] = f
            if len(f) >= self.max_failures:
                return int(self.lockout_s - (now - f[0])) + 1
        return 0

    def login(self, client: str, user: str, password: str) -> str | None:
        """Returns a session token if the credentials are correct."""
        if not self.enabled:
            return None
        given = f"{user}:{password}".encode()
        if hmac.compare_digest(given, self.credentials):
            token = secrets.token_urlsafe(32)
            with self._lock:
                self._sessions[token] = (user, time.time() + self.lifetime)
                self._failures.pop(client, None)
            return token
        with self._lock:
            self._failures.setdefault(client, []).append(time.time())
        return None

    def logout(self, token: str | None):
        if token:
            with self._lock:
                self._sessions.pop(token, None)

    # --- request authentication ---
    def authenticate(self, cookie_header: str | None, auth_header: str | None) -> str | None:
        """Returns the request's user, or None if unauthorized. With login disabled every request passes."""
        if not self.enabled:
            return "local"
        token = read_cookie(cookie_header)
        if token:
            with self._lock:
                s = self._sessions.get(token)
                if s and s[1] > time.time():
                    return s[0]
                self._sessions.pop(token, None)
        if auth_header and auth_header.startswith("Basic "):
            try:
                if hmac.compare_digest(base64.b64decode(auth_header[6:]), self.credentials):
                    return self.user
            except ValueError:
                pass
        return None

    def cookie(self, token: str) -> str:
        return f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={self.lifetime}"

    @staticmethod
    def clear_cookie() -> str:
        return f"{COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"


def read_cookie(header: str | None) -> str | None:
    if not header:
        return None
    for part in header.split(";"):
        name, _, value = part.strip().partition("=")
        if name == COOKIE and value:
            return value
    return None
