"""WiseNtry Enterprise: API keys, knowledge bases, cited RAG, webhooks.

Self-contained (stdlib + SQLite) so it works identically hosted or
on-prem. Data lives in ``WISENTRY_ENTERPRISE_DB_PATH`` (default
``data/enterprise.db``); mount that path on a volume on-prem.

Security rules:
- API keys are shown exactly once at creation; only a SHA-256 hash
  plus a short prefix are stored. Keys carry scopes (``ask``,
  ``search``, ``ingest``) and can be revoked instantly.
- Every knowledge base, key, webhook and analytics row is owned by
  one user id; all queries filter by owner (isolation in the store).
- Webhook URLs must be https and must not resolve to private /
  loopback / reserved addresses (SSRF guard). Deliveries are signed
  with HMAC-SHA256 (``X-WiseNtry-Signature: sha256=<hex>``) using a
  per-webhook secret shown once. ``WISENTRY_WEBHOOK_ALLOW_LOCAL=1``
  relaxes the guard for on-prem development only.
- Answers are extractive and cited: every claim sentence comes from
  a retrieved chunk and carries its ``[n]`` citation; when nothing
  relevant is found the API abstains instead of inventing.
"""

from __future__ import annotations

from .envcompat import env_get

import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

from .ingest import Chunk
from .retrieval import HybridRetriever

SCOPES = ("ask", "search", "ingest")
EVENTS = ("kb.created", "kb.document.added", "kb.deleted",
          "api.ask", "api.search", "key.created", "key.revoked",
          "webhook.test")
MAX_DOC_CHARS = 2_000_000
MAX_BULK_DOCS = 100
CHUNK_CHARS = 1200


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _id() -> str:
    return uuid.uuid4().hex


def chunk_text(text: str, *, size: int = CHUNK_CHARS) -> list[str]:
    """Paragraph-aware chunks with sentence fallback, no overlap loss."""
    text = (text or "").strip()
    if not text:
        return []
    chunks: list[str] = []
    current = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        pieces = [para] if len(para) <= size else [
            s.strip() for s in re.findall(r"[^.!?\n]+[.!?]*", para)
            if s.strip()]
        for piece in pieces:
            while len(piece) > size:  # very long sentence: hard split
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(piece[:size])
                piece = piece[size:]
            if current and len(current) + 1 + len(piece) > size:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def webhook_url_error(url: object, *, resolve: bool = True) -> str | None:
    """None when the webhook URL is safe to POST to, else a reason."""
    if not isinstance(url, str) or len(url) > 2048:
        return "url is required"
    parsed = urllib.parse.urlparse(url)
    allow_local = env_get("WISENTRY_WEBHOOK_ALLOW_LOCAL") == "1"
    if parsed.scheme != "https" and not (
            allow_local and parsed.scheme == "http"):
        return "webhook url must use https"
    host = parsed.hostname or ""
    if not host or parsed.username or parsed.password:
        return "webhook url is invalid"
    if host in ("localhost",) and not allow_local:
        return "webhook url must be public"
    addresses: list[str] = []
    try:
        addresses = [str(ipaddress.ip_address(host))]
    except ValueError:
        if resolve:
            try:
                addresses = sorted({info[4][0] for info in
                                    socket.getaddrinfo(host, None)})
            except OSError:
                return "webhook host does not resolve"
    for addr in addresses:
        ip = ipaddress.ip_address(addr)
        if not allow_local and (ip.is_private or ip.is_loopback
                                or ip.is_link_local or ip.is_reserved
                                or ip.is_multicast or ip.is_unspecified):
            return "webhook url must be public"
    return None


class EnterpriseStore:
    def __init__(self, path: str | None = None):
        self.path = path or env_get("WISENTRY_ENTERPRISE_DB_PATH", "data/enterprise.db")
        if self.path != ":memory:":
            parent = os.path.dirname(self.path)
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS api_keys(
              id TEXT PRIMARY KEY, owner TEXT, name TEXT, prefix TEXT,
              key_hash TEXT UNIQUE, scopes TEXT, created_at TEXT,
              last_used_at TEXT, revoked_at TEXT);
            CREATE TABLE IF NOT EXISTS knowledge_bases(
              id TEXT PRIMARY KEY, owner TEXT, name TEXT,
              description TEXT, created_at TEXT);
            CREATE TABLE IF NOT EXISTS kb_documents(
              id TEXT PRIMARY KEY, kb_id TEXT, owner TEXT, title TEXT,
              source TEXT, characters INTEGER, created_at TEXT);
            CREATE TABLE IF NOT EXISTS kb_chunks(
              id TEXT PRIMARY KEY, kb_id TEXT, document_id TEXT,
              idx INTEGER, heading TEXT, text TEXT);
            CREATE TABLE IF NOT EXISTS webhooks(
              id TEXT PRIMARY KEY, owner TEXT, url TEXT, events TEXT,
              secret_hash TEXT, created_at TEXT, disabled_at TEXT);
            CREATE TABLE IF NOT EXISTS webhook_deliveries(
              id TEXT PRIMARY KEY, webhook_id TEXT, event TEXT,
              status INTEGER, attempts INTEGER, created_at TEXT);
            CREATE TABLE IF NOT EXISTS usage_events(
              id TEXT PRIMARY KEY, owner TEXT, endpoint TEXT,
              kb_id TEXT, status INTEGER, latency_ms REAL,
              created_at TEXT);
            """)
            self._conn.commit()
        self._retrievers: dict[str, HybridRetriever] = {}

    # -- helpers ------------------------------------------------------
    def _rows(self, sql, params=()):
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params)]

    def _exec(self, sql, params=()):
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.rowcount

    # -- API keys -----------------------------------------------------
    def create_key(self, owner, name, scopes):
        scopes = [s for s in (scopes or ["ask", "search"]) if s in SCOPES]
        if not scopes:
            return None, "scopes must include ask, search or ingest"
        raw = "wisentry_" + secrets.token_urlsafe(32)
        row = {"id": _id(), "owner": str(owner),
               "name": str(name or "API key")[:80],
               "prefix": raw[:12], "scopes": scopes,
               "created_at": _now(), "last_used_at": None,
               "revoked_at": None}
        self._exec(
            "INSERT INTO api_keys VALUES (?,?,?,?,?,?,?,?,?)",
            (row["id"], row["owner"], row["name"], row["prefix"],
             hashlib.sha256(raw.encode()).hexdigest(),
             json.dumps(scopes), row["created_at"], None, None))
        self.record(owner, "key.created")
        self.emit(owner, "key.created", {"key_id": row["id"],
                                         "name": row["name"]})
        return {**row, "key": raw}, None  # raw shown exactly once

    def list_keys(self, owner):
        rows = self._rows(
            "SELECT id,owner,name,prefix,scopes,created_at,"
            "last_used_at,revoked_at FROM api_keys WHERE owner=?"
            " ORDER BY created_at DESC", (str(owner),))
        for r in rows:
            r["scopes"] = json.loads(r["scopes"])
        return rows

    def revoke_key(self, owner, key_id) -> bool:
        changed = self._exec(
            "UPDATE api_keys SET revoked_at=? WHERE id=? AND owner=?"
            " AND revoked_at IS NULL", (_now(), key_id, str(owner)))
        if changed:
            self.emit(owner, "key.revoked", {"key_id": key_id})
        return bool(changed)

    def authenticate(self, raw_key, scope):
        """(key_row, error_status) — constant-shape failures."""
        if not raw_key or not raw_key.startswith(("wisentry_", "knov_")):  # knov_ = legacy keys
            return None, 401
        digest = hashlib.sha256(raw_key.encode()).hexdigest()
        rows = self._rows("SELECT * FROM api_keys WHERE key_hash=?",
                          (digest,))
        if not rows or rows[0]["revoked_at"]:
            return None, 401
        row = rows[0]
        row["scopes"] = json.loads(row["scopes"])
        if scope not in row["scopes"]:
            return None, 403
        self._exec("UPDATE api_keys SET last_used_at=? WHERE id=?",
                   (_now(), row["id"]))
        return row, None

    # -- knowledge bases ---------------------------------------------
    def create_kb(self, owner, name, description=""):
        name = str(name or "").strip()[:120]
        if not name:
            return None, "name is required"
        row = {"id": _id(), "owner": str(owner), "name": name,
               "description": str(description or "")[:500],
               "created_at": _now()}
        self._exec("INSERT INTO knowledge_bases VALUES (?,?,?,?,?)",
                   tuple(row.values()))
        self.emit(owner, "kb.created", {"kb_id": row["id"],
                                        "name": name})
        return {**row, "documents": 0, "chunks": 0}, None

    def list_kbs(self, owner):
        return self._rows(
            "SELECT kb.*, (SELECT COUNT(*) FROM kb_documents d"
            " WHERE d.kb_id=kb.id) documents,"
            " (SELECT COUNT(*) FROM kb_chunks c WHERE c.kb_id=kb.id)"
            " chunks FROM knowledge_bases kb WHERE owner=?"
            " ORDER BY created_at DESC", (str(owner),))

    def get_kb(self, owner, kb_id):
        rows = self._rows(
            "SELECT * FROM knowledge_bases WHERE id=? AND owner=?",
            (kb_id, str(owner)))
        return rows[0] if rows else None

    def delete_kb(self, owner, kb_id) -> bool:
        if not self.get_kb(owner, kb_id):
            return False
        for table in ("kb_chunks", "kb_documents"):
            self._exec(f"DELETE FROM {table} WHERE kb_id=?", (kb_id,))
        self._exec("DELETE FROM knowledge_bases WHERE id=?", (kb_id,))
        self._retrievers.pop(kb_id, None)
        self.emit(owner, "kb.deleted", {"kb_id": kb_id})
        return True

    def add_document(self, owner, kb_id, title, text, source=""):
        if not self.get_kb(owner, kb_id):
            return None, "knowledge base not found"
        text = str(text or "")
        if not text.strip():
            return None, "text is required"
        if len(text) > MAX_DOC_CHARS:
            return None, "document too large"
        title = str(title or "Untitled")[:200]
        doc_id = _id()
        pieces = chunk_text(text)
        self._exec("INSERT INTO kb_documents VALUES (?,?,?,?,?,?,?)",
                   (doc_id, kb_id, str(owner), title,
                    str(source or "")[:500], len(text), _now()))
        with self._lock:
            self._conn.executemany(
                "INSERT INTO kb_chunks VALUES (?,?,?,?,?,?)",
                [(_id(), kb_id, doc_id, i, title, piece)
                 for i, piece in enumerate(pieces)])
            self._conn.commit()
        self._retrievers.pop(kb_id, None)
        self.emit(owner, "kb.document.added",
                  {"kb_id": kb_id, "document_id": doc_id,
                   "title": title, "chunks": len(pieces)})
        return {"id": doc_id, "kb_id": kb_id, "title": title,
                "characters": len(text), "chunks": len(pieces)}, None

    def list_documents(self, owner, kb_id):
        if not self.get_kb(owner, kb_id):
            return None
        return self._rows(
            "SELECT id,kb_id,title,source,characters,created_at,"
            " (SELECT COUNT(*) FROM kb_chunks c"
            "  WHERE c.document_id=kb_documents.id) chunks"
            " FROM kb_documents WHERE kb_id=? ORDER BY created_at",
            (kb_id,))

    def _retriever(self, kb_id) -> HybridRetriever | None:
        if kb_id in self._retrievers:
            return self._retrievers[kb_id]
        rows = self._rows(
            "SELECT c.*, d.title, d.source FROM kb_chunks c"
            " JOIN kb_documents d ON d.id=c.document_id"
            " WHERE c.kb_id=? ORDER BY c.idx", (kb_id,))
        if not rows:
            return None
        chunks = [Chunk(chunk_id=r["id"],
                        source=r["source"] or r["title"],
                        title=r["title"], heading=r["heading"],
                        text=r["text"], index=r["idx"],
                        metadata={"document_id": r["document_id"]})
                  for r in rows]
        retriever = HybridRetriever(chunks)
        self._retrievers[kb_id] = retriever
        return retriever

    def search(self, owner, kb_id, query, top_k=5):
        if not self.get_kb(owner, kb_id):
            return None, "knowledge base not found"
        retriever = self._retriever(kb_id)
        if retriever is None:
            return [], None
        results = retriever.search(str(query or ""),
                                   top_k=max(1, min(int(top_k or 5), 20)))
        return [{
            "citation": i + 1, "title": r.chunk.title,
            "source": r.chunk.source, "heading": r.chunk.heading,
            "text": r.chunk.text, "score": round(r.score, 4),
            "document_id": r.chunk.metadata.get("document_id"),
        } for i, r in enumerate(results)], None

    def ask(self, owner, kb_id, question, top_k=5):
        """Extractive cited answer; abstains with no relevant chunk."""
        hits, error = self.search(owner, kb_id, question, top_k)
        if error:
            return None, error
        if not hits:
            return {"answer": "I could not find relevant evidence in "
                              "this knowledge base to answer that.",
                    "citations": [], "grounded": False}, None
        sentences = []
        for hit in hits[:3]:
            first = re.split(r"(?<=[.!?])\s+", hit["text"].strip())[0]
            sentences.append(f"{first.strip()} [{hit['citation']}]")
        return {"answer": " ".join(sentences), "citations": hits,
                "grounded": True}, None

    # -- webhooks (ERP/CRM integration) -------------------------------
    def create_webhook(self, owner, url, events):
        error = webhook_url_error(url)
        if error:
            return None, error
        events = [e for e in (events or list(EVENTS)) if e in EVENTS]
        if not events:
            return None, "events must be known WiseNtry events"
        secret = "whsec_" + secrets.token_urlsafe(24)
        row = {"id": _id(), "owner": str(owner), "url": url,
               "events": events, "created_at": _now(),
               "disabled_at": None}
        # Secret stored hashed for verification display; delivery
        # needs the raw secret, kept only in memory of this process
        # via _webhook_secrets. On-prem restarts: rotate to re-enable
        # signing (documented). Hash proves ownership in listings.
        self._exec("INSERT INTO webhooks VALUES (?,?,?,?,?,?,?)",
                   (row["id"], row["owner"], url, json.dumps(events),
                    hashlib.sha256(secret.encode()).hexdigest(),
                    row["created_at"], None))
        self._secrets()[row["id"]] = secret
        return {**row, "secret": secret}, None  # shown exactly once

    def _secrets(self):
        if not hasattr(self, "_webhook_secrets"):
            self._webhook_secrets: dict[str, str] = {}
        return self._webhook_secrets

    def list_webhooks(self, owner):
        rows = self._rows(
            "SELECT id,owner,url,events,created_at,disabled_at"
            " FROM webhooks WHERE owner=? ORDER BY created_at DESC",
            (str(owner),))
        for r in rows:
            r["events"] = json.loads(r["events"])
            r["signing"] = r["id"] in self._secrets()
        return rows

    def delete_webhook(self, owner, webhook_id) -> bool:
        changed = self._exec(
            "DELETE FROM webhooks WHERE id=? AND owner=?",
            (webhook_id, str(owner)))
        self._secrets().pop(webhook_id, None)
        return bool(changed)

    def emit(self, owner, event, payload, *, deliver=None):
        """Fan out to the owner's subscribed webhooks (best effort)."""
        hooks = [h for h in self.list_webhooks(owner)
                 if event in h["events"] and not h["disabled_at"]]
        results = []
        for hook in hooks:
            results.append(self._deliver(hook, event, payload,
                                         deliver=deliver))
        return results

    def _deliver(self, hook, event, payload, *, deliver=None):
        body = json.dumps({"event": event, "created_at": _now(),
                           "data": payload},
                          ensure_ascii=False).encode()
        secret = self._secrets().get(hook["id"], "")
        signature = hmac.new(secret.encode(), body,
                             hashlib.sha256).hexdigest()
        headers = {"Content-Type": "application/json",
                   "X-WiseNtry-Event": event,
                   "X-WiseNtry-Signature": f"sha256={signature}",
                   # Legacy header kept so existing receivers keep verifying.
                   "X-Knov-Signature": f"sha256={signature}",
                   "X-Knov-Event": event}
        status, attempts = 0, 0
        for attempts in range(1, 4):
            try:
                if deliver is not None:
                    status = int(deliver(hook["url"], body, headers))
                else:
                    if webhook_url_error(hook["url"]):
                        status = 0
                        break
                    request = urllib.request.Request(
                        hook["url"], data=body, headers=headers,
                        method="POST")
                    with urllib.request.urlopen(request,
                                                timeout=5) as resp:
                        status = resp.status
            except urllib.error.HTTPError as exc:
                status = exc.code
            except Exception:
                status = 0
            if 200 <= status < 300:
                break
            if attempts < 3:
                time.sleep(0.2 * attempts)
        self._exec("INSERT INTO webhook_deliveries VALUES (?,?,?,?,?,?)",
                   (_id(), hook["id"], event, status, attempts, _now()))
        return {"webhook_id": hook["id"], "status": status,
                "attempts": attempts}

    # -- analytics ------------------------------------------------------
    def record(self, owner, endpoint, kb_id=None, status=200,
               latency_ms=0.0):
        try:
            self._exec("INSERT INTO usage_events VALUES (?,?,?,?,?,?,?)",
                       (_id(), str(owner), endpoint, kb_id, status,
                        float(latency_ms), _now()))
        except Exception:
            pass  # analytics must never break a request

    def analytics(self, owner, *, admin=False):
        where, params = ("", ()) if admin else ("WHERE owner=?",
                                                (str(owner),))
        total = self._rows(
            f"SELECT COUNT(*) n, AVG(latency_ms) avg_ms"
            f" FROM usage_events {where}", params)[0]
        by_endpoint = self._rows(
            f"SELECT endpoint, COUNT(*) n FROM usage_events {where}"
            " GROUP BY endpoint ORDER BY n DESC", params)
        by_day = self._rows(
            f"SELECT substr(created_at,1,10) day, COUNT(*) n"
            f" FROM usage_events {where} GROUP BY day ORDER BY day",
            params)
        errors = self._rows(
            f"SELECT COUNT(*) n FROM usage_events {where}"
            + (" AND" if where else " WHERE") + " status>=400",
            params)[0]["n"]
        counts = {}
        for name, table in (("api_keys", "api_keys"),
                            ("knowledge_bases", "knowledge_bases"),
                            ("documents", "kb_documents"),
                            ("webhooks", "webhooks")):
            counts[name] = self._rows(
                f"SELECT COUNT(*) n FROM {table} {where}", params)[0]["n"]
        return {"scope": "admin" if admin else "owner",
                "requests": total["n"],
                "avg_latency_ms": round(total["avg_ms"] or 0, 2),
                "errors": errors, "by_endpoint": by_endpoint,
                "by_day": by_day, **counts}


def enterprise_status() -> dict:
    return {"enterprise": True,
            "enterprise_api": ["/api/v1/ask", "/api/v1/search"],
            "enterprise_scopes": list(SCOPES)}


def is_admin(user: dict | None) -> bool:
    emails = {e.strip().lower() for e in
              env_get("WISENTRY_ADMIN_EMAILS", "").split(",")
              if e.strip()}
    return bool(user and str(user.get("email", "")).lower() in emails)
