# WiseNtry AI — Database

## Today
Two interchangeable stores behind one interface (`rag/db.py`):

- **Supabase Postgres** (production): PostgREST with the
  service-role key from the server only. Schema:
  `supabase/schema.sql`. Activate by running that file in the
  Supabase SQL editor and setting `SUPABASE_URL` +
  `SUPABASE_SERVICE_ROLE_KEY` in Render (never in browser/git/chat).
  Verify `GET /api/health` → `features.db == "supabase"`.
- **SQLite fallback** (local/dev): `WISENTRY_DB_PATH`, default
  `data/knov.db`. On Render the disk is ephemeral, so accounts
  need Supabase in production. Half-configured Supabase → auth
  returns 503 rather than silently losing data.

## Tables (both stores)
| Table | Purpose | Key fields |
|---|---|---|
| `users` | accounts | id, email (unique, lowercased), name, PBKDF2 password_hash |
| `chats` | conversations | id, user_id FK cascade, title, created/updated |
| `messages` | turns | id, chat_id + denormalised user_id FKs, role, content |
| `documents` | uploaded doc text | id, user_id, filename, text, characters, chunks; unique(user, filename) |
| `memories` | user-controlled facts | id, user_id, text ≤1000 chars |
| `sessions` | login sessions | SHA-256 token_hash PK, user_id, expires_at (30d) |

Original file bytes are not stored — extracted text only.
Guest chats/documents live in browser localStorage / server
memory (session TTL ~2h), never in the DB. Privacy Mode skips
DB/memory entirely. Pinned chats (v12) are a browser preference
(`wisentry_pinned_chats`), not yet a DB column.

## Security model
RLS enabled on every table with **no** anon/authenticated
policies and privileges revoked from those roles; service role
bypasses RLS, so isolation is enforced in every app query
(`user_id` filter, cross-user access returns 404, tested).
Passwords PBKDF2-HMAC-SHA256 (200k rounds); session tokens stored
only as SHA-256 hashes; HttpOnly SameSite cookie, Secure on
HTTPS; CSRF header required for authenticated writes.

## Planned (roadmap, not built)
- `pinned` + `project_id` on chats; `projects`/`workspaces`,
  `workspace_members` (roles) for teams.
- `embeddings` via pgvector for Knowledge Vault semantic search.
- `agents` (custom assistants), `artifacts` (generated media/
  exports in object storage, metadata in DB), `usage_events`
  (tokens/cost per user), `api_keys` (hashed), `audit_log`.
- Billing tables only when a payment provider is chosen.
Each addition ships with schema migration + isolation tests.
