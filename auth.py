"""
auth.py
=======
Production Authentication, Role-Based Access Control (RBAC), Audit Logging,
and live BYOK (Bring Your Own Gemini API Key) verification.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional

from config import Settings, get_settings

VALID_ROLES = ("viewer", "analyst", "admin")

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    "viewer": frozenset({"logs:read", "rag:search"}),
    "analyst": frozenset({"logs:read", "rag:search", "rag:investigate", "logs:ingest", "byok:use"}),
    "admin": frozenset(
        {
            "logs:read",
            "rag:search",
            "rag:investigate",
            "logs:ingest",
            "byok:use",
            "stream:rebuild",
            "users:manage",
        }
    ),
}


def has_permission(role: str, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash password with PBKDF2-HMAC-SHA256 (200,000 iterations)."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    actual_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), actual_salt, 200_000)
    return f"pbkdf2_sha256$200000${actual_salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded_hash: str) -> bool:
    try:
        scheme, iter_str, salt_hex, hash_hex = encoded_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


@dataclass(frozen=True)
class AuthenticatedUser:
    id: int
    username: str
    email: str
    role: str
    is_active: bool
    created_at: str

    @property
    def permissions(self) -> List[str]:
        return sorted(ROLE_PERMISSIONS.get(self.role, frozenset()))

    def can(self, permission: str) -> bool:
        return self.is_active and has_permission(self.role, permission)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "role": self.role,
            "is_active": self.is_active,
            "permissions": self.permissions,
            "created_at": self.created_at,
        }


class AuthError(ValueError):
    """Raised when authentication or authorization fails."""


class AuthManager:
    """SQLite-backed user store, HMAC token issuer, and RBAC audit trail."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self.db_path = Path(self.settings.auth_db_path)
        if not self.db_path.is_absolute():
            self.db_path = Path(__file__).resolve().parent / self.db_path
        self._init_db()
        self._bootstrap_admin()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT NOT NULL UNIQUE,
                        email TEXT NOT NULL DEFAULT '',
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL,
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        username TEXT NOT NULL,
                        action TEXT NOT NULL,
                        detail TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def _bootstrap_admin(self) -> None:
        if not self.settings.auth_admin_password:
            return
        with self._lock:
            if self.user_count() == 0:
                self.create_user(
                    username=self.settings.auth_admin_username,
                    password=self.settings.auth_admin_password,
                    email="admin@local",
                    role="admin",
                    actor="system-bootstrap",
                )

    def _record_audit(self, conn: sqlite3.Connection, username: str, action: str, detail: str) -> None:
        conn.execute(
            "INSERT INTO audit_events (timestamp, username, action, detail) VALUES (?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), username, action, detail),
        )

    def log_audit(self, username: str, action: str, detail: str) -> None:
        with self._lock, self._connect() as conn:
            self._record_audit(conn, username, action, detail)
            conn.commit()

    def user_count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return int(row["cnt"]) if row else 0

    def create_user(
        self,
        username: str,
        password: str,
        email: str = "",
        role: str = "analyst",
        actor: str = "self-register",
    ) -> AuthenticatedUser:
        clean_name = username.strip().lower()
        if not clean_name or len(clean_name) < 3 or not clean_name.replace("_", "").replace("-", "").isalnum():
            raise AuthError("Username must be at least 3 alphanumeric characters ('-' and '_' allowed).")
        if role not in VALID_ROLES:
            raise AuthError(f"Invalid role '{role}'. Must be one of: {', '.join(VALID_ROLES)}.")

        pw_hash = hash_password(password)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._connect() as conn:
                existing = conn.execute("SELECT id FROM users WHERE username = ?", (clean_name,)).fetchone()
                if existing:
                    raise AuthError(f"Username '{clean_name}' already exists.")
                cur = conn.execute(
                    "INSERT INTO users (username, email, password_hash, role, is_active, created_at) "
                    "VALUES (?, ?, ?, ?, 1, ?)",
                    (clean_name, email.strip(), pw_hash, role, now),
                )
                self._record_audit(conn, actor, "user:create", f"Created '{clean_name}' with role '{role}'")
                conn.commit()
                user_id = int(cur.lastrowid)
        return AuthenticatedUser(
            id=user_id,
            username=clean_name,
            email=email.strip(),
            role=role,
            is_active=True,
            created_at=now,
        )

    def register_user(self, username: str, password: str, email: str = "") -> AuthenticatedUser:
        """Self-signup: first user becomes admin if no users exist, else default signup role."""
        with self._lock:
            is_first = self.user_count() == 0
            if not is_first and not self.settings.auth_allow_signup:
                raise AuthError("Self-registration is disabled by administrator.")
            role = "admin" if is_first else self.settings.auth_default_signup_role
            return self.create_user(
                username=username,
                password=password,
                email=email,
                role=role,
                actor="bootstrap-first-user" if is_first else "self-signup",
            )

    def authenticate(self, username: str, password: str) -> AuthenticatedUser:
        clean_name = username.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_name,)).fetchone()
            if not row or not verify_password(password, row["password_hash"]):
                self._record_audit(conn, clean_name or "unknown", "auth:failed", "Invalid credentials")
                conn.commit()
                raise AuthError("Invalid username or password.")
            if not bool(row["is_active"]):
                self._record_audit(conn, clean_name, "auth:blocked", "Account deactivated")
                conn.commit()
                raise AuthError("Account is deactivated. Contact an administrator.")
            self._record_audit(conn, clean_name, "auth:login", f"Authenticated as {row['role']}")
            conn.commit()
            return self._row_to_user(row)

    def get_user(self, username: str) -> Optional[AuthenticatedUser]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
            return self._row_to_user(row) if row else None

    def list_users(self) -> List[AuthenticatedUser]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
            return [self._row_to_user(r) for r in rows]

    def update_user(
        self,
        username: str,
        *,
        role: Optional[str] = None,
        is_active: Optional[bool] = None,
        actor: str = "admin",
    ) -> AuthenticatedUser:
        clean_name = username.strip().lower()
        if role is not None and role not in VALID_ROLES:
            raise AuthError(f"Invalid role '{role}'.")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_name,)).fetchone()
            if not row:
                raise AuthError(f"User '{clean_name}' not found.")

            new_role = role if role is not None else row["role"]
            new_active = int(is_active) if is_active is not None else int(row["is_active"])

            # Prevent locking out the last active admin
            if row["role"] == "admin" and (new_role != "admin" or new_active == 0):
                other_admins = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND is_active = 1 AND username != ?",
                    (clean_name,),
                ).fetchone()
                if not other_admins or int(other_admins["cnt"]) == 0:
                    raise AuthError("Cannot demote or deactivate the last active admin.")

            conn.execute(
                "UPDATE users SET role = ?, is_active = ? WHERE username = ?",
                (new_role, new_active, clean_name),
            )
            self._record_audit(
                conn,
                actor,
                "user:update",
                f"Updated '{clean_name}' -> role={new_role}, active={bool(new_active)}",
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM users WHERE username = ?", (clean_name,)).fetchone()
            return self._row_to_user(updated)

    def list_audit_events(self, limit: int = 50) -> List[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, timestamp, username, action, detail FROM audit_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def issue_token(self, user: AuthenticatedUser) -> str:
        """Create an HMAC-SHA256 signed stateless bearer token."""
        now = int(time.time())
        payload = {
            "sub": user.username,
            "role": user.role,
            "iat": now,
            "exp": now + self.settings.auth_token_ttl_minutes * 60,
        }
        header_b64 = _b64u_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
        payload_b64 = _b64u_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        sig = hmac.new(self.settings.auth_secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
        return f"{header_b64}.{payload_b64}.{_b64u_encode(sig)}"

    def verify_token(self, token: str) -> AuthenticatedUser:
        parts = token.strip().split(".")
        if len(parts) != 3:
            raise AuthError("Malformed bearer token.")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(self.settings.auth_secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
        try:
            provided_sig = _b64u_decode(sig_b64)
        except Exception as exc:
            raise AuthError("Invalid token encoding.") from exc
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise AuthError("Invalid token signature.")
        try:
            payload = json.loads(_b64u_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise AuthError("Corrupt token payload.") from exc
        if int(payload.get("exp", 0)) < int(time.time()):
            raise AuthError("Token expired. Please log in again.")
        user = self.get_user(str(payload.get("sub", "")))
        if not user or not user.is_active:
            raise AuthError("Account not found or deactivated.")
        return user

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> AuthenticatedUser:
        return AuthenticatedUser(
            id=int(row["id"]),
            username=str(row["username"]),
            email=str(row["email"]),
            role=str(row["role"]),
            is_active=bool(row["is_active"]),
            created_at=str(row["created_at"]),
        )


def verify_gemini_api_key(
    api_key: str,
    model_name: Optional[str] = None,
    embedding_model: Optional[str] = None,
    embedding_dim: Optional[int] = None,
) -> dict[str, Any]:
    """Perform a live verification call against Google Gemini using the user's BYOK key."""
    cleaned = api_key.strip()
    if not cleaned:
        return {"valid": False, "error": "API key cannot be empty."}

    cfg = get_settings()
    llm_m = model_name or cfg.gemini_model
    emb_m = embedding_model or cfg.gemini_embedding_model
    dim = embedding_dim or cfg.gemini_embedding_dim

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=cleaned)
        # 1. Verify embedding endpoint works (cheap single-string call)
        emb_resp = client.models.embed_content(
            model=emb_m,
            contents=["byok-verification"],
            config=types.EmbedContentConfig(output_dimensionality=dim),
        )
        vec_len = len(emb_resp.embeddings[0].values) if emb_resp.embeddings else 0
        # 2. Verify LLM model metadata access (zero generation tokens consumed)
        model_info = client.models.get(model=llm_m)
        resolved_model = getattr(model_info, "name", llm_m)
        return {
            "valid": True,
            "llm_model": resolved_model,
            "embedding_model": emb_m,
            "embedding_dim": vec_len,
            "detail": f"Verified live against Google Gemini ({resolved_model}, {vec_len}d embeddings).",
        }
    except Exception as exc:
        return {
            "valid": False,
            "llm_model": llm_m,
            "embedding_model": emb_m,
            "error": f"{exc.__class__.__name__}: {exc}",
        }


_AUTH_LOCK = threading.Lock()
_AUTH_INSTANCE: Optional[AuthManager] = None


def get_auth_manager() -> AuthManager:
    global _AUTH_INSTANCE
    if _AUTH_INSTANCE is None:
        with _AUTH_LOCK:
            if _AUTH_INSTANCE is None:
                _AUTH_INSTANCE = AuthManager()
    return _AUTH_INSTANCE


def reset_auth_manager(manager: Optional[AuthManager] = None) -> AuthManager:
    global _AUTH_INSTANCE
    with _AUTH_LOCK:
        _AUTH_INSTANCE = manager or AuthManager()
        return _AUTH_INSTANCE
