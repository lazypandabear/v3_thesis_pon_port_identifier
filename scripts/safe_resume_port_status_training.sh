#!/usr/bin/env bash
set -euo pipefail
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
PY=/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/.venv/bin/python
DATA=/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/datasets/port_status_balanced_3000
PREV=/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/runs/classify/nap_port_status_cls_balanced_3000_e50_20260619_141555/weights/last.pt
PROJECT=/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/runs/classify
NAME=nap_port_status_cls_balanced_3000_safe_resume_$(date +%Y%m%d_%H%M%S)
MAX_TEMP=${MAX_TEMP:-78}
CHECK_SECONDS=${CHECK_SECONDS:-20}
LOG_DIR=/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/runs/classify/${NAME}_watchdog
mkdir -p "$LOG_DIR"
echo "[INFO] Safe resume run: $NAME"
echo "[INFO] Max GPU temp before stopping: ${MAX_TEMP}C"
echo "[INFO] Previous checkpoint: $PREV"
echo "[INFO] Dataset: $DATA"
echo "[INFO] GPU before training:"
nvidia-smi --query-gpu=name,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu --format=csv || true
"$PY" - <<PY &
from ultralytics import YOLO
import torch
model = YOLO('$PREV')
print('[INFO] torch cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('[INFO] GPU:', torch.cuda.get_device_name(0))
model.train(
    data='$DATA',
    epochs=30,
    imgsz=192,
    batch=8,
    patience=8,
    workers=0,
    device=0 if torch.cuda.is_available() else 'cpu',
    project='$PROJECT',
    name='$NAME',
    pretrained=True,
    optimizer='auto',
    seed=20260619,
    deterministic=True,
    amp=False,
    cache=False,
    degrees=8.0,
    translate=0.08,
    scale=0.15,
    shear=3.0,
    perspective=0.0008,
    fliplr=0.25,
    hsv_h=0.015,
    hsv_s=0.35,
    hsv_v=0.25,
    erasing=0.15,
    mixup=0.04,
    cutmix=0.04,
    verbose=True,
)
PY
TRAIN_PID=$!
echo "$TRAIN_PID" > "$LOG_DIR/train.pid"
STOPPED=0
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  ts=$(date '+%Y-%m-%d %H:%M:%S')
  line=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
  echo "[$ts] gpu temp/power/mem/util: $line" | tee -a "$LOG_DIR/gpu_watch.log"
  temp=$(echo "$line" | awk -F, '{gsub(/ /,"",$1); print $1}' | head -1)
  if [[ "$temp" =~ ^[0-9]+$ ]] && (( temp >= MAX_TEMP )); then
    echo "[$ts] WARNING: GPU temp ${temp}C >= ${MAX_TEMP}C. Stopping training safely to avoid shutdown." | tee -a "$LOG_DIR/gpu_watch.log"
    kill -INT "$TRAIN_PID" 2>/dev/null || true
    STOPPED=1
    break
  fi
  sleep "$CHECK_SECONDS"
done
wait "$TRAIN_PID" || TRAIN_EXIT=$?
TRAIN_EXIT=${TRAIN_EXIT:-0}
echo "[INFO] Training process exit code: $TRAIN_EXIT"
echo "[INFO] Watchdog stopped training: $STOPPED"
echo "[INFO] Recent runs:"
find "$PROJECT" -maxdepth 1 -type d -name "${NAME}*" -printf '%TY-%Tm-%Td %TH:%TM %p\n' | sort
exit "$TRAIN_EXIT"
