-- WiseNtry AI v6 — Supabase Postgres schema (dashboard persistence).
--
-- Setup (one time, by the project owner):
--   1. Create a project at https://supabase.com (free tier is fine).
--   2. Open the project's SQL Editor, paste this whole file, Run.
--   3. In Supabase: Project Settings -> API, copy the Project URL
--      and the *service_role* key.
--   4. In the Render dashboard for the WiseNtry service, set:
--        SUPABASE_URL=https://<your-project-ref>.supabase.co
--        SUPABASE_SERVICE_ROLE_KEY=<service_role key>
--      (server environment only — never in the browser, never in
--      git, never in chat). Redeploy / restart the service.
--   5. Check GET /api/health -> features.db == "supabase" and
--      features.db_status == "ok".
--
-- Without those env vars the app falls back to a local SQLite file
-- (WISENTRY_DB_PATH, default data/knov.db) with the same
-- interface — fine for local development, but on Render the disk is
-- ephemeral, so production accounts/chats need Supabase.
--
-- Security model:
--   * The app talks to PostgREST with the service-role key from the
--     server only. The service role BYPASSES row-level security, so
--     RLS here is defence-in-depth: it is enabled on every table
--     with NO policies for anon/authenticated, and table privileges
--     are revoked from those roles. If the anon key ever leaks,
--     these tables are still unreachable through the API.
--   * The service-role policies below document intent; they are not
--     what grants the server access (the bypass does).
--   * User isolation is enforced in every app query (user_id
--     filter) — see rag/db.py SupabaseStore.
--   * Passwords are PBKDF2-HMAC-SHA256 hashes (app-level auth);
--     session tokens are stored only as SHA-256 hashes.

create extension if not exists pgcrypto;

-- ---------------------------------------------------------------------
-- Tables
-- ---------------------------------------------------------------------

create table if not exists public.users (
    id            uuid primary key default gen_random_uuid(),
    email         text not null,
    name          text not null default '',
    password_hash text not null,
    created_at    timestamptz not null default now()
);
-- Case-insensitive unique email (app also normalises to lowercase).
create unique index if not exists users_email_lower_idx
    on public.users (lower(email));

create table if not exists public.chats (
    id         uuid primary key default gen_random_uuid(),
    user_id    uuid not null references public.users(id) on delete cascade,
    title      text not null default 'New chat',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);
create index if not exists chats_user_updated_idx
    on public.chats (user_id, updated_at desc);

create table if not exists public.messages (
    id         uuid primary key default gen_random_uuid(),
    chat_id    uuid not null references public.chats(id) on delete cascade,
    -- Denormalised user_id: every query filters on it directly, so
    -- isolation never depends on a join.
    user_id    uuid not null references public.users(id) on delete cascade,
    role       text not null check (role in ('user', 'assistant')),
    content    text not null,
    created_at timestamptz not null default now()
);
create index if not exists messages_chat_created_idx
    on public.messages (chat_id, created_at);
create index if not exists messages_user_created_idx
    on public.messages (user_id, created_at desc);

create table if not exists public.documents (
    id         uuid primary key default gen_random_uuid(),
    user_id    uuid not null references public.users(id) on delete cascade,
    filename   text not null,
    -- Extracted text (the original file bytes are not stored).
    text       text not null,
    characters integer not null default 0,
    chunks     integer not null default 0,
    created_at timestamptz not null default now(),
    unique (user_id, filename)
);
create index if not exists documents_user_created_idx
    on public.documents (user_id, created_at desc);

create table if not exists public.memories (
    id         uuid primary key default gen_random_uuid(),
    user_id    uuid not null references public.users(id) on delete cascade,
    text       text not null check (char_length(text) <= 1000),
    created_at timestamptz not null default now()
);
create index if not exists memories_user_created_idx
    on public.memories (user_id, created_at desc);

create table if not exists public.sessions (
    -- SHA-256 hash of the opaque cookie token; the raw token is
    -- never stored.
    token_hash text primary key,
    user_id    uuid not null references public.users(id) on delete cascade,
    expires_at timestamptz not null,
    created_at timestamptz not null default now()
);
create index if not exists sessions_user_idx
    on public.sessions (user_id);
create index if not exists sessions_expires_idx
    on public.sessions (expires_at);

-- Keep chats.updated_at fresh even if a future client forgets.
create or replace function public.touch_updated_at()
returns trigger
language plpgsql
as $$
begin
    new.updated_at = now();
    return new;
end;
$$;

drop trigger if exists chats_touch_updated_at on public.chats;
create trigger chats_touch_updated_at
    before update on public.chats
    for each row execute function public.touch_updated_at();

-- ---------------------------------------------------------------------
-- Row-level security: enabled everywhere, service-role only.
-- No anon/authenticated policies are created on purpose.
-- ---------------------------------------------------------------------

alter table public.users     enable row level security;
alter table public.chats     enable row level security;
alter table public.messages  enable row level security;
alter table public.documents enable row level security;
alter table public.memories  enable row level security;
alter table public.sessions  enable row level security;

revoke all on public.users, public.chats, public.messages,
    public.documents, public.memories, public.sessions
    from anon, authenticated;

grant all on public.users, public.chats, public.messages,
    public.documents, public.memories, public.sessions
    to service_role;

-- Documented intent (service role bypasses RLS regardless).
drop policy if exists "service role only" on public.users;
create policy "service role only" on public.users
    for all to service_role using (true) with check (true);

drop policy if exists "service role only" on public.chats;
create policy "service role only" on public.chats
    for all to service_role using (true) with check (true);

drop policy if exists "service role only" on public.messages;
create policy "service role only" on public.messages
    for all to service_role using (true) with check (true);

drop policy if exists "service role only" on public.documents;
create policy "service role only" on public.documents
    for all to service_role using (true) with check (true);

drop policy if exists "service role only" on public.memories;
create policy "service role only" on public.memories
    for all to service_role using (true) with check (true);

drop policy if exists "service role only" on public.sessions;
create policy "service role only" on public.sessions
    for all to service_role using (true) with check (true);
