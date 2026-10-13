# Dataset6 Dustcap-Focused High-Resolution Classifier Dataset

Date: 2026-07-08

## Purpose

Dataset6 is a follow-up to Dataset5. Dataset5 showed that occupied-vs-vacant recognition is strong, but vacant_with_dustcap vs vacant_without_dustcap is the bottleneck. Dataset6 therefore focuses only on vacant ports and increases crop resolution to preserve small dustcap/open-port visual cues.

## Dataset folder

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls
```

## Classes

- `vacant_with_dustcap`
- `vacant_without_dustcap`

## Crop strategy

- Source ROI: corrected geometry-aware per-port rotated polygon.
- Dustcap focus: tighter centered scale factors `[0.50, 0.60, 0.75]`.
- Output image size: `448x448`.
- Split policy: split by full source image before crop generation to avoid train/validation leakage.
- Seed: `20260705`, same as Dataset5 for comparability.

Important limitation: this is a geometry-derived tight ROI dataset, not a manually annotated micro-ROI dataset. If Dataset6 still performs poorly, the next step is manual dustcap/opening micro-ROI annotation.

## Counts

```json
{
  "output_dir": "/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls",
  "source_manifest": "/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/manifest.csv",
  "images_dir": "/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/images_cvat",
  "crop_mode": "rotated-polygon",
  "image_size": 448,
  "scale_factors": [
    0.5,
    0.6,
    0.75
  ],
  "classes": [
    "vacant_with_dustcap",
    "vacant_without_dustcap"
  ],
  "source_rows": 4320,
  "crops_written": 8640,
  "failures": [],
  "failure_count": 0,
  "source_images": 180,
  "train_source_images": 144,
  "val_source_images": 36,
  "class_counts": {
    "vacant_with_dustcap": 4320,
    "vacant_without_dustcap": 4320
  },
  "source_status_counts": {
    "vacant_with_dustcap": 4320,
    "vacant_without_dustcap": 4320
  },
  "scale_counts": {
    "0.5": 2880,
    "0.6": 2880,
    "0.75": 2880
  },
  "split_class_counts": {
    "train/vacant_with_dustcap": 3456,
    "train/vacant_without_dustcap": 3456,
    "val/vacant_with_dustcap": 864,
    "val/vacant_without_dustcap": 864
  },
  "split_class_scale_counts": {
    "train/vacant_with_dustcap/scale_0.5": 1152,
    "train/vacant_with_dustcap/scale_0.6": 1152,
    "train/vacant_with_dustcap/scale_0.75": 1152,
    "train/vacant_without_dustcap/scale_0.5": 1152,
    "train/vacant_without_dustcap/scale_0.6": 1152,
    "train/vacant_without_dustcap/scale_0.75": 1152,
    "val/vacant_with_dustcap/scale_0.5": 288,
    "val/vacant_with_dustcap/scale_0.6": 288,
    "val/vacant_with_dustcap/scale_0.75": 288,
    "val/vacant_without_dustcap/scale_0.5": 288,
    "val/vacant_without_dustcap/scale_0.6": 288,
    "val/vacant_without_dustcap/scale_0.75": 288
  }
}
```

## Recommended training command

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
.venv/bin/python scripts/train_dataset5_two_stage_cls.py   --dataset datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls   --model yolov8n-cls.pt   --epochs 80   --imgsz 448   --batch 16   --patience 15   --workers 4   --project runs/classify   --name dataset6_stage2_dustcap_highres_448_mildaug   --export-onnx
```

Use batch 16 first for GPU memory safety. If VRAM is sufficient, try batch 32.
