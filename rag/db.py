"""WiseNtry v6 persistence: Supabase Postgres primary, SQLite fallback.

Primary backend is Supabase Postgres reached through its PostgREST
REST API with stdlib ``urllib`` only. The service-role key comes only
from server environment variables (``SUPABASE_URL`` +
``SUPABASE_SERVICE_ROLE_KEY``, set by the operator in the Render
dashboard); it is never sent to the browser, never asked for in the
UI/chat, and never logged or echoed in errors/health.

When Supabase env vars are absent, a local SQLite database
(``WISENTRY_DB_PATH``, default ``data/knov.db``) provides the
exact same interface for development. Both backends implement
:class:`Store`, so the web layer does not care which is active.

Auth is app-level on both backends: PBKDF2-HMAC-SHA256 password
hashes (200k iterations, per-user salt) and opaque session tokens
stored only as SHA-256 hashes. Every query that touches user data
filters by ``user_id`` — isolation is enforced in the store, not
just in the handler. On Supabase, RLS is enabled with no anon
policies (see ``supabase/schema.sql``); the service role bypasses
RLS, which is exactly why the key must stay server-side.
"""

from __future__ import annotations

from .envcompat import env_get

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from pathlib import Path

SESSION_TTL_DAYS = 30
PBKDF2_ITERATIONS = 200_000
DEFAULT_SQLITE_PATH = "data/knov.db"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class DbError(Exception):
    """Persistence failure reduced to a safe category.

    Categories: ``unavailable`` (network/timeout), ``auth``
    (bad service key), ``conflict`` (unique violation),
    ``not_found`` / ``schema_missing``, ``bad_request``,
    ``provider_error``, ``config``. The provider body and any key
    are never stored on the exception.
    """

    def __init__(self, category: str, http_status: int | None = None):
        super().__init__(category)
        self.category = category
        self.http_status = http_status


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Passwords / session tokens / validation (shared by both backends)
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"),
            bytes.fromhex(salt_hex), int(iterations),
        )
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(candidate.hex(), digest_hex)


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def valid_email(email: object) -> str | None:
    """Normalised email, or None when invalid."""
    if not isinstance(email, str):
        return None
    email = email.strip().lower()
    if len(email) > 254 or not _EMAIL_RE.match(email):
        return None
    return email


def public_user(user: dict | None) -> dict | None:
    if not user:
        return None
    return {
        "id": user["id"],
        "email": user["email"],
        "name": user.get("name") or "",
    }


# ---------------------------------------------------------------------------
# Store interface
# ---------------------------------------------------------------------------

class Store(ABC):
    """Same interface for SupabaseStore and SqliteStore.

    Records are plain dicts. Ids are ints (SQLite) or uuid strings
    (Supabase); callers must treat them as opaque. Timestamps are
    ISO-8601 strings. Every user-data method takes ``user_id`` and
    filters on it.
    """

    kind = "none"

    # -- users / sessions ------------------------------------------------
    @abstractmethod
    def create_user(self, email: str, name: str, password_hash: str) -> dict: ...

    @abstractmethod
    def get_user_by_email(self, email: str) -> dict | None: ...

    @abstractmethod
    def get_user_by_id(self, user_id) -> dict | None: ...

    @abstractmethod
    def create_session(self, user_id, token_hash: str, expires_at: str) -> None: ...

    @abstractmethod
    def get_session(self, token_hash: str) -> dict | None: ...

    @abstractmethod
    def delete_session(self, token_hash: str) -> None: ...

    def user_for_token(self, token: str | None) -> dict | None:
        """Resolve a raw session token to its user (expiry checked)."""
        if not token or not isinstance(token, str) or len(token) > 200:
            return None
        token_hash = hash_token(token)
        session = self.get_session(token_hash)
        if not session:
            return None
        expires = _parse_iso(session.get("expires_at"))
        if expires is None or expires <= utcnow():
            try:
                self.delete_session(token_hash)
            except DbError:
                pass
            return None
        return self.get_user_by_id(session["user_id"])

    # -- chats / messages --------------------------------------------------
    @abstractmethod
    def create_chat(self, user_id, title: str) -> dict: ...

    @abstractmethod
    def list_chats(self, user_id) -> list[dict]: ...

    @abstractmethod
    def get_chat(self, user_id, chat_id) -> dict | None: ...

    @abstractmethod
    def delete_chat(self, user_id, chat_id) -> bool: ...

    @abstractmethod
    def update_chat(self, user_id, chat_id, *, title: str | None = None) -> None:
        """Touch updated_at (and optionally retitle) an owned chat."""

    @abstractmethod
    def add_message(self, user_id, chat_id, role: str, content: str) -> dict: ...

    @abstractmethod
    def list_messages(self, user_id, chat_id) -> list[dict]: ...

    @abstractmethod
    def recent_messages(self, user_id, limit: int = 200) -> list[dict]: ...

    # -- documents ---------------------------------------------------------
    @abstractmethod
    def upsert_document(
        self, user_id, filename: str, text: str, chunks: int
    ) -> dict: ...

    @abstractmethod
    def list_documents(self, user_id, *, include_text: bool = False) -> list[dict]: ...

    @abstractmethod
    def delete_document(self, user_id, document_id) -> bool: ...

    # -- memories ------------------------------------------------------------
    @abstractmethod
    def create_memory(self, user_id, text: str) -> dict: ...

    @abstractmethod
    def list_memories(self, user_id, limit: int = 200) -> list[dict]: ...

    @abstractmethod
    def delete_memory(self, user_id, memory_id) -> bool: ...

    # -- stats / health ------------------------------------------------------
    @abstractmethod
    def stats(self, user_id) -> dict: ...

    @abstractmethod
    def ping(self) -> bool: ...


def _recent_entry(kind: str, title: str, created_at) -> dict:
    return {"type": kind, "title": str(title or "")[:120],
            "created_at": created_at}


def _merge_recent(groups: list[list[dict]], limit: int = 8) -> list[dict]:
    merged = [entry for group in groups for entry in group]
    merged.sort(key=lambda e: str(e.get("created_at") or ""), reverse=True)
    return merged[:limit]


# ---------------------------------------------------------------------------
# SQLite fallback
# ---------------------------------------------------------------------------

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'New chat',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user','assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    text TEXT NOT NULL,
    characters INTEGER NOT NULL DEFAULT 0,
    chunks INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (user_id, filename)
);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, created_at);
CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
"""


def _as_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class SqliteStore(Store):
    """Thread-safe SQLite store (one connection + lock, WAL for files)."""

    kind = "sqlite"

    def __init__(self, path: str | Path = DEFAULT_SQLITE_PATH):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            with self._lock:
                if self.path != ":memory:":
                    self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA foreign_keys=ON")
                self._conn.executescript(_SQLITE_SCHEMA)
                self._conn.commit()
        except sqlite3.Error as exc:
            raise DbError("config") from exc

    def _query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.Error as exc:
                raise DbError("provider_error") from exc
            return [dict(row) for row in rows]

    def _execute(self, sql: str, params: tuple = ()) -> int:
        """Run a write; returns lastrowid (rowcount via _execute_count)."""
        with self._lock:
            try:
                cursor = self._conn.execute(sql, params)
                self._conn.commit()
                return cursor.lastrowid
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise DbError("conflict") from exc
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise DbError("provider_error") from exc

    def _execute_count(self, sql: str, params: tuple = ()) -> int:
        with self._lock:
            try:
                cursor = self._conn.execute(sql, params)
                self._conn.commit()
                return cursor.rowcount
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise DbError("conflict") from exc
            except sqlite3.Error as exc:
                self._conn.rollback()
                raise DbError("provider_error") from exc

    def ping(self) -> bool:
        try:
            self._query("SELECT 1 AS ok")
            return True
        except DbError:
            return False

    # users / sessions
    def create_user(self, email, name, password_hash):
        user_id = self._execute(
            "INSERT INTO users (email, name, password_hash, created_at) "
            "VALUES (?, ?, ?, ?)",
            (email, name, password_hash, iso(utcnow())),
        )
        return self.get_user_by_id(user_id)

    def get_user_by_email(self, email):
        rows = self._query("SELECT * FROM users WHERE email = ?", (email,))
        return rows[0] if rows else None

    def get_user_by_id(self, user_id):
        uid = _as_int(user_id)
        if uid is None:
            return None
        rows = self._query("SELECT * FROM users WHERE id = ?", (uid,))
        return rows[0] if rows else None

    def create_session(self, user_id, token_hash, expires_at):
        self._execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) "
            "VALUES (?, ?, ?, ?)",
            (token_hash, _as_int(user_id), expires_at, iso(utcnow())),
        )

    def get_session(self, token_hash):
        rows = self._query(
            "SELECT * FROM sessions WHERE token_hash = ?", (token_hash,))
        return rows[0] if rows else None

    def delete_session(self, token_hash):
        self._execute_count(
            "DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    # chats / messages
    def create_chat(self, user_id, title):
        now = iso(utcnow())
        chat_id = self._execute(
            "INSERT INTO chats (user_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (_as_int(user_id), title, now, now),
        )
        return self.get_chat(user_id, chat_id)

    def list_chats(self, user_id):
        return self._query(
            "SELECT c.id, c.title, c.created_at, c.updated_at, "
            "COUNT(m.id) AS message_count FROM chats c "
            "LEFT JOIN messages m ON m.chat_id = c.id "
            "WHERE c.user_id = ? GROUP BY c.id "
            "ORDER BY c.updated_at DESC",
            (_as_int(user_id),),
        )

    def get_chat(self, user_id, chat_id):
        cid = _as_int(chat_id)
        if cid is None:
            return None
        rows = self._query(
            "SELECT id, title, created_at, updated_at FROM chats "
            "WHERE id = ? AND user_id = ?",
            (cid, _as_int(user_id)),
        )
        return rows[0] if rows else None

    def delete_chat(self, user_id, chat_id):
        cid = _as_int(chat_id)
        if cid is None:
            return False
        return self._execute_count(
            "DELETE FROM chats WHERE id = ? AND user_id = ?",
            (cid, _as_int(user_id)),
        ) > 0

    def update_chat(self, user_id, chat_id, *, title=None):
        cid = _as_int(chat_id)
        if cid is None:
            return
        if title is not None:
            self._execute_count(
                "UPDATE chats SET title = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ?",
                (title, iso(utcnow()), cid, _as_int(user_id)),
            )
        else:
            self._execute_count(
                "UPDATE chats SET updated_at = ? WHERE id = ? AND user_id = ?",
                (iso(utcnow()), cid, _as_int(user_id)),
            )

    def add_message(self, user_id, chat_id, role, content):
        message_id = self._execute(
            "INSERT INTO messages (chat_id, user_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (_as_int(chat_id), _as_int(user_id), role, content, iso(utcnow())),
        )
        rows = self._query(
            "SELECT id, role, content, created_at FROM messages WHERE id = ?",
            (message_id,),
        )
        return rows[0]

    def list_messages(self, user_id, chat_id):
        cid = _as_int(chat_id)
        if cid is None:
            return []
        return self._query(
            "SELECT id, role, content, created_at FROM messages "
            "WHERE chat_id = ? AND user_id = ? ORDER BY created_at, id",
            (cid, _as_int(user_id)),
        )

    def recent_messages(self, user_id, limit=200):
        return self._query(
            "SELECT id, chat_id, role, content, created_at FROM messages "
            "WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ?",
            (_as_int(user_id), int(limit)),
        )

    # documents
    def upsert_document(self, user_id, filename, text, chunks):
        now = iso(utcnow())
        self._execute(
            "INSERT INTO documents "
            "(user_id, filename, text, characters, chunks, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id, filename) DO UPDATE SET "
            "text = excluded.text, characters = excluded.characters, "
            "chunks = excluded.chunks, created_at = excluded.created_at",
            (_as_int(user_id), filename, text, len(text), int(chunks), now),
        )
        rows = self._query(
            "SELECT id, filename, characters, chunks, created_at FROM documents "
            "WHERE user_id = ? AND filename = ?",
            (_as_int(user_id), filename),
        )
        return rows[0]

    def list_documents(self, user_id, *, include_text=False):
        columns = "id, filename, characters, chunks, created_at"
        if include_text:
            columns += ", text"
        return self._query(
            f"SELECT {columns} FROM documents WHERE user_id = ? "
            "ORDER BY created_at DESC",
            (_as_int(user_id),),
        )

    def delete_document(self, user_id, document_id):
        did = _as_int(document_id)
        if did is None:
            return False
        return self._execute_count(
            "DELETE FROM documents WHERE id = ? AND user_id = ?",
            (did, _as_int(user_id)),
        ) > 0

    # memories
    def create_memory(self, user_id, text):
        existing = self._query(
            "SELECT id, text, created_at FROM memories "
            "WHERE user_id = ? AND lower(text) = lower(?)",
            (_as_int(user_id), text),
        )
        if existing:
            return existing[0]
        memory_id = self._execute(
            "INSERT INTO memories (user_id, text, created_at) VALUES (?, ?, ?)",
            (_as_int(user_id), text, iso(utcnow())),
        )
        rows = self._query(
            "SELECT id, text, created_at FROM memories WHERE id = ?",
            (memory_id,),
        )
        return rows[0]

    def list_memories(self, user_id, limit=200):
        return self._query(
            "SELECT id, text, created_at FROM memories WHERE user_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT ?",
            (_as_int(user_id), int(limit)),
        )

    def delete_memory(self, user_id, memory_id):
        mid = _as_int(memory_id)
        if mid is None:
            return False
        return self._execute_count(
            "DELETE FROM memories WHERE id = ? AND user_id = ?",
            (mid, _as_int(user_id)),
        ) > 0

    def stats(self, user_id):
        uid = _as_int(user_id)

        def count(table):
            rows = self._query(
                f"SELECT COUNT(*) AS n FROM {table} WHERE user_id = ?", (uid,))
            return int(rows[0]["n"]) if rows else 0

        recent = _merge_recent([
            [_recent_entry("chat", r["title"], r["created_at"]) for r in self._query(
                "SELECT title, created_at FROM chats WHERE user_id = ? "
                "ORDER BY created_at DESC LIMIT 5", (uid,))],
            [_recent_entry("document", r["filename"], r["created_at"])
             for r in self._query(
                "SELECT filename, created_at FROM documents WHERE user_id = ? "
                "ORDER BY created_at DESC LIMIT 5", (uid,))],
            [_recent_entry("memory", r["text"], r["created_at"]) for r in self._query(
                "SELECT text, created_at FROM memories WHERE user_id = ? "
                "ORDER BY created_at DESC LIMIT 5", (uid,))],
        ])
        return {
            "chats": count("chats"),
            "documents": count("documents"),
            "messages": count("messages"),
            "memories": count("memories"),
            "recent": recent,
        }


# ---------------------------------------------------------------------------
# Supabase Postgres via PostgREST
# ---------------------------------------------------------------------------

class SupabaseStore(Store):
    """PostgREST client (stdlib urllib). Service-role key, server only."""

    kind = "supabase"

    def __init__(self, url: str, service_role_key: str, *, timeout: float = 3.5):
        base = (url or "").strip().rstrip("/")
        parsed = urllib.parse.urlparse(base)
        host = (parsed.hostname or "").lower()
        is_local = host in ("localhost", "127.0.0.1", "::1")
        if not host or parsed.username or parsed.password or not (
            parsed.scheme == "https" or (parsed.scheme == "http" and is_local)
        ):
            raise DbError("config")
        if not service_role_key or len(service_role_key) > 1000:
            raise DbError("config")
        # Accept the project URL, or a URL already ending in /rest/v1.
        if base.endswith("/rest/v1"):
            self._base = base
        else:
            self._base = f"{base}/rest/v1"
        self._key = service_role_key.strip()
        self._timeout = timeout

    # -- transport ---------------------------------------------------------
    def _request(self, method: str, table: str, *, params=None, payload=None,
                 prefer: str | None = None):
        query = urllib.parse.urlencode(params or [])
        url = f"{self._base}/{table}" + (f"?{query}" if query else "")
        headers = {
            "apikey": self._key,
            "Authorization": f"Bearer {self._key}",
            "Accept": "application/json",
            "User-Agent": "WiseNtryAI/6.0",
        }
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if prefer:
            headers["Prefer"] = prefer
        request = urllib.request.Request(
            url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                raw = resp.read()
                resp_headers = resp.headers
        except urllib.error.HTTPError as exc:
            raise DbError(self._category_for(exc.code), exc.code) from None
        except (TimeoutError, urllib.error.URLError):
            raise DbError("unavailable") from None
        if method == "HEAD":
            return resp_headers
        if not raw:
            return []
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except ValueError:
            raise DbError("provider_error") from None
        return parsed if isinstance(parsed, list) else [parsed]

    @staticmethod
    def _category_for(status: int) -> str:
        if status in (401, 403):
            return "auth"
        if status == 404:
            return "schema_missing"
        if status == 409:
            return "conflict"
        if status == 400:
            return "bad_request"
        if status >= 500:
            return "unavailable"
        return "provider_error"

    @staticmethod
    def _eq(value) -> str:
        """PostgREST eq filter; quote values with , ( ) or spaces."""
        text = str(value)
        if re.search(r'[,()\s"]', text):
            escaped = text.replace("\\", "\\\\").replace('"', '\\"')
            return f'eq."{escaped}"'
        return f"eq.{text}"

    def _select(self, table, *, filters=(), select="*", order=None, limit=None):
        params = [("select", select)]
        params.extend(filters)
        if order:
            params.append(("order", order))
        if limit is not None:
            params.append(("limit", str(int(limit))))
        return self._request("GET", table, params=params)

    def _insert(self, table, payload: dict) -> dict:
        rows = self._request(
            "POST", table, payload=payload, prefer="return=representation")
        if not rows:
            raise DbError("provider_error")
        return rows[0]

    def _patch(self, table, filters, payload: dict) -> list[dict]:
        return self._request(
            "PATCH", table, params=list(filters), payload=payload,
            prefer="return=representation")

    def _delete(self, table, filters) -> bool:
        rows = self._request(
            "DELETE", table, params=list(filters),
            prefer="return=representation")
        return bool(rows)

    def _count(self, table, user_id) -> int:
        headers = self._request(
            "HEAD", table,
            params=[("select", "id"), ("user_id", self._eq(user_id))],
            prefer="count=exact",
        )
        content_range = ""
        try:
            content_range = headers.get("Content-Range", "") or ""
        except AttributeError:
            content_range = ""
        total = content_range.rsplit("/", 1)[-1].strip()
        return int(total) if total.isdigit() else 0

    def ping(self) -> bool:
        try:
            self._select("users", select="id", limit=1)
            return True
        except DbError:
            return False

    # users / sessions
    def create_user(self, email, name, password_hash):
        return self._insert("users", {
            "email": email, "name": name, "password_hash": password_hash,
        })

    def get_user_by_email(self, email):
        rows = self._select(
            "users", filters=[("email", self._eq(email))], limit=1)
        return rows[0] if rows else None

    def get_user_by_id(self, user_id):
        rows = self._select(
            "users", filters=[("id", self._eq(user_id))], limit=1)
        return rows[0] if rows else None

    def create_session(self, user_id, token_hash, expires_at):
        self._insert("sessions", {
            "token_hash": token_hash, "user_id": user_id,
            "expires_at": expires_at,
        })

    def get_session(self, token_hash):
        rows = self._select(
            "sessions", filters=[("token_hash", self._eq(token_hash))], limit=1)
        return rows[0] if rows else None

    def delete_session(self, token_hash):
        self._delete("sessions", [("token_hash", self._eq(token_hash))])

    # chats / messages
    def create_chat(self, user_id, title):
        row = self._insert("chats", {"user_id": user_id, "title": title})
        row.setdefault("message_count", 0)
        return row

    def list_chats(self, user_id):
        # PostgREST embedding: messages(count) via the chat_id FK.
        rows = self._select(
            "chats",
            filters=[("user_id", self._eq(user_id))],
            select="id,title,created_at,updated_at,messages(count)",
            order="updated_at.desc",
        )
        chats = []
        for row in rows:
            embedded = row.pop("messages", None)
            count = 0
            if isinstance(embedded, list) and embedded:
                count = int(embedded[0].get("count") or 0)
            chats.append({**row, "message_count": count})
        return chats

    def get_chat(self, user_id, chat_id):
        rows = self._select(
            "chats",
            filters=[("id", self._eq(chat_id)), ("user_id", self._eq(user_id))],
            select="id,title,created_at,updated_at",
            limit=1,
        )
        return rows[0] if rows else None

    def delete_chat(self, user_id, chat_id):
        return self._delete(
            "chats",
            [("id", self._eq(chat_id)), ("user_id", self._eq(user_id))])

    def update_chat(self, user_id, chat_id, *, title=None):
        payload = {"updated_at": iso(utcnow())}
        if title is not None:
            payload["title"] = title
        self._patch(
            "chats",
            [("id", self._eq(chat_id)), ("user_id", self._eq(user_id))],
            payload,
        )

    def add_message(self, user_id, chat_id, role, content):
        row = self._insert("messages", {
            "chat_id": chat_id, "user_id": user_id,
            "role": role, "content": content,
        })
        return {k: row.get(k) for k in ("id", "role", "content", "created_at")}

    def list_messages(self, user_id, chat_id):
        return self._select(
            "messages",
            filters=[("chat_id", self._eq(chat_id)),
                     ("user_id", self._eq(user_id))],
            select="id,role,content,created_at",
            order="created_at.asc",
        )

    def recent_messages(self, user_id, limit=200):
        return self._select(
            "messages",
            filters=[("user_id", self._eq(user_id))],
            select="id,chat_id,role,content,created_at",
            order="created_at.desc",
            limit=limit,
        )

    # documents
    def upsert_document(self, user_id, filename, text, chunks):
        payload = {
            "text": text, "characters": len(text),
            "chunks": int(chunks), "created_at": iso(utcnow()),
        }
        existing = self._select(
            "documents",
            filters=[("user_id", self._eq(user_id)),
                     ("filename", self._eq(filename))],
            select="id",
            limit=1,
        )
        if existing:
            rows = self._patch(
                "documents",
                [("id", self._eq(existing[0]['id'])),
                 ("user_id", self._eq(user_id))],
                payload,
            )
            row = rows[0] if rows else {**existing[0], **payload}
        else:
            row = self._insert("documents", {
                "user_id": user_id, "filename": filename, **payload,
            })
        return {k: row.get(k) for k in
                ("id", "filename", "characters", "chunks", "created_at")} | {
            "filename": filename}

    def list_documents(self, user_id, *, include_text=False):
        select = "id,filename,characters,chunks,created_at"
        if include_text:
            select += ",text"
        return self._select(
            "documents",
            filters=[("user_id", self._eq(user_id))],
            select=select,
            order="created_at.desc",
        )

    def delete_document(self, user_id, document_id):
        return self._delete(
            "documents",
            [("id", self._eq(document_id)), ("user_id", self._eq(user_id))])

    # memories
    def create_memory(self, user_id, text):
        for existing in self.list_memories(user_id):
            if existing["text"].lower() == text.lower():
                return existing
        row = self._insert("memories", {"user_id": user_id, "text": text})
        return {k: row.get(k) for k in ("id", "text", "created_at")}

    def list_memories(self, user_id, limit=200):
        return self._select(
            "memories",
            filters=[("user_id", self._eq(user_id))],
            select="id,text,created_at",
            order="created_at.desc",
            limit=limit,
        )

    def delete_memory(self, user_id, memory_id):
        return self._delete(
            "memories",
            [("id", self._eq(memory_id)), ("user_id", self._eq(user_id))])

    def stats(self, user_id):
        def recent(table, kind, field):
            rows = self._select(
                table,
                filters=[("user_id", self._eq(user_id))],
                select=f"{field},created_at",
                order="created_at.desc",
                limit=5,
            )
            return [_recent_entry(kind, r.get(field), r.get("created_at"))
                    for r in rows]

        return {
            "chats": self._count("chats", user_id),
            "documents": self._count("documents", user_id),
            "messages": self._count("messages", user_id),
            "memories": self._count("memories", user_id),
            "recent": _merge_recent([
                recent("chats", "chat", "title"),
                recent("documents", "document", "filename"),
                recent("memories", "memory", "text"),
            ]),
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def store_from_env(env: dict | None = None) -> Store:
    """Supabase when configured, else the SQLite dev fallback.

    ``WISENTRY_DB_PATH`` of ``none``/``off`` disables persistence
    (raises DbError('config')); the web layer then reports
    ``db: "none"`` and guest mode keeps working.
    """
    env = os.environ if env is None else env
    supabase_url = (env.get("SUPABASE_URL") or "").strip()
    service_key = (env.get("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    if supabase_url and service_key:
        return SupabaseStore(supabase_url, service_key)
    if supabase_url or service_key:
        # Half-configured: fail loudly as "none" rather than silently
        # writing production accounts into an ephemeral SQLite file.
        raise DbError("config")
    path = (env_get("WISENTRY_DB_PATH", env=env) or "").strip() or DEFAULT_SQLITE_PATH
    if path.lower() in ("none", "off", "disabled"):
        raise DbError("config")
    return SqliteStore(path)


def session_expiry() -> str:
    return iso(utcnow() + timedelta(days=SESSION_TTL_DAYS))
