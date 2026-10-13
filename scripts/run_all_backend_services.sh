#!/usr/bin/env bash
set -euo pipefail

# Run all local backend services for the NAP/PON thesis prototype:
#   - Geometry/audit API      : mobile_audit_api:app              on 8008
#   - Provisioning workflow   : services.provisioning_service.app on 8010
#   - NIMS CRUD/admin service : services.nims_service.app         on 8011
#
# Usage:
#   ./scripts/run_all_backend_services.sh
#   HOST=127.0.0.1 AUDIT_PORT=8008 PROVISIONING_PORT=8010 NIMS_PORT=8011 ./scripts/run_all_backend_services.sh
#   PYTHON=/path/to/python ./scripts/run_all_backend_services.sh
#
# Optional env vars:
#   PROJECT_DIR          Defaults to this repository root.
#   PYTHON               Python interpreter. Auto-detects .venv, /tmp/pon_roi_venv, then python3.
#   HOST                 Defaults to 0.0.0.0 for phone/LAN access.
#   AUDIT_PORT           Defaults to 8008.
#   PROVISIONING_PORT    Defaults to 8010.
#   NIMS_PORT            Defaults to 8011.
#   LOG_DIR              Defaults to .backend-logs under the repo.
#   NIMS_DB_PATH         Optional shared SQLite path; forwarded to all services. Defaults to test_nims.db.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
HOST="${HOST:-0.0.0.0}"
AUDIT_PORT="${AUDIT_PORT:-8008}"
PROVISIONING_PORT="${PROVISIONING_PORT:-8010}"
NIMS_PORT="${NIMS_PORT:-8011}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/.backend-logs}"

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PY="$PROJECT_DIR/.venv/bin/python"
elif [[ -x "/tmp/pon_roi_venv/bin/python" ]]; then
  PY="/tmp/pon_roi_venv/bin/python"
else
  PY="$(command -v python3 || true)"
fi

if [[ -z "$PY" || ! -x "$PY" ]]; then
  echo "ERROR: Python interpreter not found." >&2
  echo "Set PYTHON=/path/to/python and retry." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
cd "$PROJECT_DIR"

# Keep all services on the same DB. By default, use the existing demo DB
# created by tools/init_nims_db.py and documented in services/README.md.
export NIMS_DB_PATH="${NIMS_DB_PATH:-$PROJECT_DIR/test_nims.db}"
mkdir -p "$(dirname "$NIMS_DB_PATH")"

# New-dataset-only model policy for mobile testing.
# The old status-classifier models were trained from the bad dataset and must not
# be loaded accidentally from a stale shell export.
OLD_MODEL_MARKERS=(
  "nap_port_status_cls_balanced_3000_safe_resume_20260619_142843"
  "nap_port_status_cls_blur_filtered_v1"
  "nap_side_face_pose_blur_filtered_v1"
  "nap_side_face_pose_gpu"
)
for marker in "${OLD_MODEL_MARKERS[@]}"; do
  for var_name in NAP_POSE_MODEL NAP_PORT_DETECT_MODEL NAP_CLS_MODEL; do
    var_value="${!var_name:-}"
    if [[ "$var_value" == *"$marker"* ]]; then
      echo "ERROR: $var_name points to an old/bad-dataset model:" >&2
      echo "  $var_value" >&2
      echo "Unset it and restart, or leave $var_name unset to use the current v3 default." >&2
      exit 2
    fi
  done
done
export NAP_POSE_MODEL="${NAP_POSE_MODEL:-$PROJECT_DIR/runs/v3_comparison_20260705_163227/four_point_pose_163227/weights/best.pt}"
export NAP_PORT_DETECT_MODEL="${NAP_PORT_DETECT_MODEL:-$PROJECT_DIR/runs/v3_comparison_20260705_163227/traditional_detection_164916/weights/best.pt}"
export NAP_CLS_MODEL="${NAP_CLS_MODEL:-$PROJECT_DIR/runs/classify/runs/classify/nap_port_status_cls_feedback_loop_1000_500_500_exact80_20_20260708_041730/weights/best.pt}"

PIDS=()
NAMES=()
PORTS=()

cleanup() {
  local code=$?
  echo
  echo "Stopping backend services..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done
  wait >/dev/null 2>&1 || true
  echo "Logs saved in: $LOG_DIR"
  exit "$code"
}
trap cleanup INT TERM EXIT

require_port_free() {
  local port="$1"
  if command -v ss >/dev/null 2>&1 && ss -ltn "sport = :$port" | awk 'NR>1 {found=1} END{exit !found}'; then
    echo "ERROR: port $port is already in use." >&2
    echo "Stop the existing service or override the port with AUDIT_PORT/PROVISIONING_PORT/NIMS_PORT." >&2
    exit 2
  fi
}

start_service() {
  local name="$1"
  local module="$2"
  local port="$3"
  local log_file="$LOG_DIR/${name}.log"

  require_port_free "$port"
  : > "$log_file"
  echo "Starting $name on http://$HOST:$port -> $module"
  "$PY" -m uvicorn "$module" --host "$HOST" --port "$port" >"$log_file" 2>&1 &
  local pid=$!
  PIDS+=("$pid")
  NAMES+=("$name")
  PORTS+=("$port")
}

wait_for_health() {
  local name="$1"
  local port="$2"
  local url="http://127.0.0.1:$port/health"
  local log_file="$LOG_DIR/${name}.log"

  for _ in $(seq 1 40); do
    if curl -fsS --max-time 1 "$url" >/dev/null 2>&1; then
      echo "OK: $name health check passed at $url"
      return 0
    fi
    if ! kill -0 "${PIDS[-1]}" >/dev/null 2>&1; then
      echo "ERROR: $name exited before health check passed. Log:" >&2
      sed -n '1,160p' "$log_file" >&2 || true
      exit 3
    fi
    sleep 0.5
  done

  echo "ERROR: $name did not become healthy at $url. Log:" >&2
  sed -n '1,160p' "$log_file" >&2 || true
  exit 4
}

echo "== NAP/PON backend service launcher =="
echo "Project       : $PROJECT_DIR"
echo "Python        : $PY"
echo "Host          : $HOST"
echo "NIMS_DB_PATH  : $NIMS_DB_PATH"
echo "Pose model    : $NAP_POSE_MODEL"
echo "Port detector : $NAP_PORT_DETECT_MODEL"
echo "Status cls    : $NAP_CLS_MODEL"
echo "Logs          : $LOG_DIR"
echo

start_service "audit-api" "mobile_audit_api:app" "$AUDIT_PORT"
wait_for_health "audit-api" "$AUDIT_PORT"

start_service "provisioning-api" "services.provisioning_service.app:app" "$PROVISIONING_PORT"
wait_for_health "provisioning-api" "$PROVISIONING_PORT"

start_service "nims-api" "services.nims_service.app:app" "$NIMS_PORT"
wait_for_health "nims-api" "$NIMS_PORT"

cat <<EOF

All backend services are running.

Geometry/audit API:
  http://127.0.0.1:$AUDIT_PORT/health
  http://<laptop-lan-ip>:$AUDIT_PORT

Provisioning API / dispatcher:
  http://127.0.0.1:$PROVISIONING_PORT/health
  http://127.0.0.1:$PROVISIONING_PORT/jobs
  http://<laptop-lan-ip>:$PROVISIONING_PORT

NIMS CRUD/admin UI:
  http://127.0.0.1:$NIMS_PORT/health
  http://127.0.0.1:$NIMS_PORT/
  http://<laptop-lan-ip>:$NIMS_PORT

Flutter app defaults usually use:
  Geometry API URL     : http://<laptop-lan-ip>:$AUDIT_PORT
  Provisioning API URL : http://<laptop-lan-ip>:$PROVISIONING_PORT

Press Ctrl+C to stop all services.
EOF

# Keep this launcher alive while any service is running.
wait
