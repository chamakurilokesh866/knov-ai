# WiseNtry Voice

Real-time, full-duplex conversational voice mode (orb UI,
barge-in, live transcript, tool calling) powered by an external
third-party voice provider. WiseNtry text answers stay WiseNtry.

## Enable

Set in the server environment (Render dashboard) only — never
in the browser or chat:

- `VOICE_API_KEY` — provider API key (required).
- Optional overrides: `VOICE_MODEL`, `VOICE_FALLBACK_MODEL`,
  `VOICE_TOKEN_URL`, `VOICE_WS_URL`, `VOICE_KEY_HEADER`.

Without the key, `/api/health` reports `voice_live: false` and
`POST /api/voice/session` returns 503 with setup guidance; the
rest of WiseNtry is unaffected.

## How it works

1. Browser asks `POST /api/voice/session` (CSRF header,
   rate-limited 10/min/IP, voice + model slot validated).
2. Server mints a short-lived ephemeral token locked to the
   model slot, AUDIO responses, chosen voice and WiseNtry system
   instruction; returns token + encoded WebSocket URL/setup.
3. Browser streams 16 kHz mono PCM mic audio (echo cancellation,
   noise suppression, auto gain, ~32 ms chunks) and plays back
   24 kHz PCM through a jitter-buffered AudioWorklet queue.
4. Barge-in: provider activity handling interrupts, and local
   mic energy flushes playback instantly.
5. Session resumption handles are saved; GoAway/drop triggers
   reconnect with backoff; primary model failure falls back to
   the fallback slot once. Idle >100 s pauses cleanly.
6. Tools: `search_sources` (cited sources endpoint),
   `get_current_time`, `calculate`, with Searching/Checking
   status and no audio freeze.

Voices: Aoede (default), Puck, Charon, Kore, Fenrir.
