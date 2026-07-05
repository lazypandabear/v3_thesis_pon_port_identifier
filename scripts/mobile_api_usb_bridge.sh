#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8008}"
PROJECT_DIR="/home/lazypandabear/vscode/v2_thesis_pon_port_identifier"
PY="$PROJECT_DIR/.venv/bin/python"

echo "== NAP Geometry-Aware Mobile API USB Bridge =="
echo "Project: $PROJECT_DIR"
echo "Port: $PORT"
echo

if ! curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "API is not reachable on 127.0.0.1:$PORT. Start it in another terminal with:"
  echo "  cd $PROJECT_DIR"
  echo "  $PY -m uvicorn mobile_audit_api:app --host 0.0.0.0 --port $PORT"
  exit 1
fi

echo "API health: OK"

if ! command -v adb >/dev/null 2>&1; then
  echo "adb was not found in WSL PATH. Run adb reverse from Windows PowerShell instead:"
  echo "  adb reverse tcp:$PORT tcp:$PORT"
  exit 2
fi

echo "Connected Android devices:"
adb devices -l
if ! adb devices | awk 'NR>1 && $2=="device" {found=1} END{exit !found}'; then
  echo
  echo "No authorized Android device found. Enable Developer Options + USB debugging, connect USB, then accept the RSA prompt."
  exit 3
fi

adb reverse "tcp:$PORT" "tcp:$PORT"
echo

echo "USB reverse tunnel created. In the Flutter app, use:"
echo "  http://127.0.0.1:$PORT"
echo

echo "To remove later:"
echo "  adb reverse --remove tcp:$PORT"
