#!/usr/bin/env bash
# Start the OpenCode compat shim (WSL/Linux). Idempotent: an already-healthy
# listener on the address is left alone.
# Usage: start.sh [PORT] [HOST]. The started process's PID goes to .run/shim-PORT.pid,
# which the backend uses to stop only a shim it started.
set -u
PORT="${1:-18788}"
HOST="${2:-127.0.0.1}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${TMPDIR:-/tmp}/oc_proxy.log"
RUN="$SRC/.run"

if curl -s -m 3 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
  echo "already listening on $HOST:$PORT"
  exit 0
fi

mkdir -p "$RUN"
nohup "$SRC/.venv/bin/python" "$SRC/opencode_proxy.py" --host "$HOST" --port "$PORT" >"$LOG" 2>&1 &
echo $! >"$RUN/shim-$PORT.pid"
disown

for i in $(seq 1 20); do
  sleep 1
  if curl -s -m 3 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "up after ${i}s"
    curl -s -m 5 "http://$HOST:$PORT/health"
    echo
    exit 0
  fi
done

echo "FAILED to start"
tail -20 "$LOG" 2>/dev/null
exit 1
