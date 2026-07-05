# ROI V2 Port Status Classifier Retraining

This project copy uses the updated ROI logic in `app/nap_grid_axes.py`. Because the ROI crop framing changed, the port status classifier was retrained from crops regenerated with the new ROI configuration.

## Commands Run

```bash
cd /home/lazypandabear/vscode/v2_thesis_pon_port_identifier
source .venv/bin/activate

# Verify syntax
python -m compileall -q app tools build_status_dataset_balanced.py run_full_audit.py

# Backup old ROI crops/json, then regenerate crops using updated ROI logic
mkdir -p dataset/backups
mv dataset/crops dataset/backups/crops_old_roi_<timestamp>
mv dataset/pose_json dataset/backups/pose_json_old_roi_<timestamp>
mkdir -p dataset/crops dataset/pose_json
python app/batch_make_crops.py

# Rebuild Ultralytics classification dataset
python build_status_dataset_balanced.py

# Retrain classifier
yolo classify train \
  model=yolov8n-cls.pt \
  data=status_dataset \
  epochs=100 \
  patience=30 \
  batch=64 \
  imgsz=224 \
  device=0 \
  workers=4 \
  name=nap_port_status_cls_roi_v2 \
  exist_ok=True \
  plots=True

# Run audit with retrained classifier
python run_full_audit.py \
  --image data/nap_image/from_this_nap.jpg \
  --db test_nims.db \
  --nap_code "ACC001 LP1 NP1" \
  --out audit.jpg \
  --json audit.json
```

## Current Artifacts

- New ROI crops: `dataset/crops/`
- Crop JSON: `dataset/pose_json/`
- Old crop backup: `dataset/backups/crops_old_roi_20260528_135721/`
- Old JSON backup: `dataset/backups/pose_json_old_roi_20260528_135721/`
- Training dataset: `status_dataset/`
- Retrained classifier: `runs/classify/nap_port_status_cls_roi_v2/weights/best.pt`
- Smoke-test output: `audit.jpg`, `audit.json`

## Training Result

- Valid labeled samples available after new ROI crop generation: 5,265
- Classification dataset copied: 1,470 images
- Train split: 417 balanced images
  - occupied: 139
  - vacant_with_dustcap: 139
  - vacant_without_dustcap: 139
- Validation split: 1,053 natural-distribution images
  - occupied: 363
  - vacant_with_dustcap: 655
  - vacant_without_dustcap: 35
- Best epoch: 35
- Best validation top-1 accuracy: 0.78632
- Final validation top-1 accuracy after early stop: 0.786

## Code Changes Made

- `build_status_dataset_balanced.py`
  - Normalizes Windows-style crop paths from `dataset/labels.csv` for WSL/Linux.
  - Clears `status_dataset/` before rebuilding to avoid mixing old and new crops.
  - Reports skipped invalid labels and missing crops.

- `app/batch_make_crops.py`
  - Adds resume/skip behavior when an image already has 24 crops and JSON output.
  - This prevents restarting from zero if crop generation times out.

- `run_full_audit.py`
  - Uses the retrained classifier path:
    `runs/classify/nap_port_status_cls_roi_v2/weights/best.pt`
