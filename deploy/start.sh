#!/bin/sh
# WiseNtry container entrypoint: Indic LID sidecar + WiseNtry web app.
#
# The llama-server sidecar (altslate/indic-chat-lid-small Q8_0 GGUF,
# third-party, Apache-2.0) listens on 127.0.0.1 only and is reached
# by rag/lid.py through WISENTRY_LID_URL.  It is OPTIONAL: if it is
# disabled, missing, slow to start, or crashes, the app still serves
# and language detection falls back to the deterministic detector
# (250 ms hard timeout in rag/lid.py).  The app therefore starts
# immediately and never waits for the sidecar.
#
# Disable with WISENTRY_LID_ENABLED=0 (also clears WISENTRY_LID_URL for the
# app, so /api/health reports indic_lid_configured=false).
# If the app exits, the container exits with the app's code so the
# host (Render) restarts it; a crashed sidecar is restarted here
# with a short backoff and never takes the app down.
set -u

PORT="${PORT:-8000}"
LID_ENABLED="${WISENTRY_LID_ENABLED:-${KNOV_LID_ENABLED:-1}}"
LID_PORT="${WISENTRY_LID_PORT:-${KNOV_LID_PORT:-18080}}"
LID_BIN="${WISENTRY_LID_BIN:-${KNOV_LID_BIN:-/opt/llama/llama-server}}"
LID_MODEL="${WISENTRY_LID_MODEL:-${KNOV_LID_MODEL:-/opt/lid/indic-chat-lid-small-Q8_0.gguf}}"
LID_THREADS="${WISENTRY_LID_THREADS:-${KNOV_LID_THREADS:-2}}"
LID_CTX="${WISENTRY_LID_CTX:-${KNOV_LID_CTX:-512}}"

lid_pid=""
app_pid=""

stop_children() {
    [ -n "$lid_pid" ] && kill "$lid_pid" 2>/dev/null
    [ -n "$app_pid" ] && kill "$app_pid" 2>/dev/null
}
trap 'stop_children; exit 143' TERM
trap 'stop_children; exit 130' INT

run_lid() {
    # Restart loop: embedding-only, one slot, small context (LID
    # input is truncated to 500 chars in rag/lid.py), localhost only.
    # TERM kills the server child too — no orphan holding the port.
    child=""
    trap '[ -n "$child" ] && kill "$child" 2>/dev/null; exit 0' TERM INT
    while :; do
        LD_LIBRARY_PATH="$(dirname "$LID_BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$LID_BIN" \
            -m "$LID_MODEL" \
            --embedding --pooling mean \
            --host 127.0.0.1 --port "$LID_PORT" \
            -c "$LID_CTX" --parallel 1 \
            -t "$LID_THREADS" -tb "$LID_THREADS" \
            --no-webui --no-slots &
        child=$!
        wait "$child"
        echo "[lid] llama-server exited ($?); restarting in 2s" >&2
        sleep 2 &
        child=$!
        wait "$child"
    done
}

if [ "$LID_ENABLED" != "0" ] && [ -x "$LID_BIN" ] && [ -f "$LID_MODEL" ]; then
    export WISENTRY_LID_URL="${WISENTRY_LID_URL:-${KNOV_LID_URL:-http://127.0.0.1:$LID_PORT}}"
    export KNOV_LID_URL="$WISENTRY_LID_URL"
    run_lid &
    lid_pid=$!
    echo "[lid] sidecar starting on 127.0.0.1:$LID_PORT (WISENTRY_LID_URL=$WISENTRY_LID_URL)" >&2
else
    # No sidecar: make sure the app does not try to call one.
    export WISENTRY_LID_URL=""
    export KNOV_LID_URL=""
    echo "[lid] sidecar disabled or missing; deterministic language detection only" >&2
fi

# WISENTRY_APP_CMD (legacy KNOV_APP_CMD) is a test hook; production runs the WiseNtry web app.
APP_CMD="${WISENTRY_APP_CMD:-${KNOV_APP_CMD:-}}"
if [ -n "$APP_CMD" ]; then
    sh -c "$APP_CMD" &
else
    python3 -m rag serve --host 0.0.0.0 --port "$PORT" &
fi
app_pid=$!

wait "$app_pid"
app_status=$?
stop_children
exit "$app_status"
