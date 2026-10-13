#!/usr/bin/env bash
set -euo pipefail

# Starts three cloudflared quick tunnels in a tmux session and prints each
# public URL mapped to its corresponding localhost service.
#
# Usage:
#   ./start_cloudflared_tmux_tunnels.sh
#
# Requirements:
#   - tmux installed
#   - cloudflared installed and available in PATH
#   - local services running on ports 8008, 8010, and 8011

SESSION_NAME="cloudflared_tunnels"
LOG_DIR="${TMPDIR:-/tmp}/cloudflared-tunnels"
TIMEOUT_SECONDS="60"

mkdir -p "$LOG_DIR"

PORTS=(8008 8010 8011)

command -v tmux >/dev/null 2>&1 || {
  echo "ERROR: tmux is not installed or not found in PATH." >&2
  exit 1
}

command -v cloudflared >/dev/null 2>&1 || {
  echo "ERROR: cloudflared is not installed or not found in PATH." >&2
  exit 1
}

# Clean old logs from previous runs.
for port in "${PORTS[@]}"; do
  : > "$LOG_DIR/port_${port}.log"
done

# Restart session if already present, so URLs/logs are fresh.
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "Existing tmux session '$SESSION_NAME' found. Restarting it..."
  tmux kill-session -t "$SESSION_NAME"
fi

# Create first detached window.
first_port="${PORTS[0]}"
tmux new-session -d -s "$SESSION_NAME" -n "port_$first_port" \
  "cloudflared tunnel --url http://localhost:${first_port} 2>&1 | tee '$LOG_DIR/port_${first_port}.log'"

# Create remaining windows.
for port in "${PORTS[@]:1}"; do
  tmux new-window -t "$SESSION_NAME" -n "port_$port" \
    "cloudflared tunnel --url http://localhost:${port} 2>&1 | tee '$LOG_DIR/port_${port}.log'"
done

extract_url() {
  local log_file="$1"
  grep -Eo 'https://[-a-zA-Z0-9.]+\.trycloudflare\.com' "$log_file" | tail -n 1 || true
}

echo "Waiting for Cloudflare public URLs..."

start_time="$(date +%s)"
declare -A URLS=()

while true; do
  all_ready=true

  for port in "${PORTS[@]}"; do
    if [[ -z "${URLS[$port]:-}" ]]; then
      url="$(extract_url "$LOG_DIR/port_${port}.log")"
      if [[ -n "$url" ]]; then
        URLS[$port]="$url"
      else
        all_ready=false
      fi
    fi
  done

  if [[ "$all_ready" == "true" ]]; then
    break
  fi

  now="$(date +%s)"
  elapsed=$((now - start_time))
  if (( elapsed >= TIMEOUT_SECONDS )); then
    echo "WARNING: Timed out waiting for one or more tunnel URLs after ${TIMEOUT_SECONDS}s." >&2
    break
  fi

  sleep 1
done

echo
echo "Cloudflared tunnel mapping:"
echo "==========================="
for port in "${PORTS[@]}"; do
  local_address="http://localhost:${port}"
  public_url="${URLS[$port]:-NOT_READY_CHECK_LOG_$LOG_DIR/port_${port}.log}"
  printf '%-24s -> %s\n' "$local_address" "$public_url"
done

echo
echo "tmux session: $SESSION_NAME"
echo "Attach with:  tmux attach -t $SESSION_NAME"
echo "Stop with:    tmux kill-session -t $SESSION_NAME"
echo "Logs stored:  $LOG_DIR"
