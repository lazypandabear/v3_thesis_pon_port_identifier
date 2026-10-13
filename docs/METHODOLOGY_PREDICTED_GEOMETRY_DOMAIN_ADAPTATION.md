# Domain Adaptation of the Port-Status Classifier via Predicted-Geometry Crops

**Date:** 2026-07-07
**Model:** `runs/classify/runs/classify/nap_port_status_cls_dataset3_2_s26calib_20260706_014101/weights/best.pt` (v3, fine-tuned in place from v2)
**Dataset:** `datasets/port_status_dataset3_4_gt_plus_predgeom_20260707/`
**Generator script:** `scripts/build_gt_plus_predicted_geometry_status_dataset.py`

---

## 1. Problem statement

The port-status classifier (v2) was trained exclusively on image crops cut from
**hand-labeled CVAT audit ROI polygons** — i.e., crops derived from ground-truth
four-point (`nap_face`) annotations. Every training and validation crop was
therefore perfectly centered on its port.

At inference time, however, the system has no ground-truth annotation. Crops are
produced by the live geometry pipeline: the four-point **pose model** predicts the
splitter-face corners, `cv.solvePnP` projects the 24-port grid, and rotated ROI
crops are extracted from the projected polygons. Pose prediction carries noise —
a few pixels of corner error becomes a vertical pitch error that accumulates
toward the bottom rows — so inference-time crops are frequently off-center,
tilted, or partially contain a neighboring port.

This is a classic **train/test domain gap**: validation accuracy measured on
ground-truth-geometry crops (93.75% on the V2 validation set) substantially
overstated field performance, where the classifier received crop distributions
it had never seen. Field symptoms included confidently wrong predictions
(softmax confidence ≥ 0.9 on misaligned crops), particularly on tilted or
low-light captures.

## 2. Approach: augment training with predicted-geometry crops

Rather than replacing the ground-truth crops, the training set was **doubled**
by adding, for every training source image, a second set of 24 crops produced by
the *exact inference-time geometry path*. Each predicted-geometry crop inherits
the ground-truth status label of its port position (the geometry pipeline
assigns deterministic port identities NP1_P1…NP3_P8, so the label transfer
requires no new annotation).

For each of the 180 training source images, the generator replicates
`run_full_audit.py` step by step:

1. **Undistort** the image with the S26 Ultra camera intrinsics
   (`calibration/S26ultra20260421_calibration.npz`).
2. **Predict the four corners** with the v3 pose model
   (`runs/v3_comparison_20260705_163227/four_point_pose_163227`), reordering the
   model's TL,TR,BR,BL keypoints to the pipeline's TR,BR,BL,TL convention.
3. **Sub-pixel corner refinement** (`refine_corners_subpix`): the refined quad is
   kept only if it improves the geometry quality score by more than 2.0
   (identical selection rule to production).
4. **Project the 24-port grid** with `overlay_ports_from_side` (PnP solve from
   the physical splitter dimensions in mm).
5. **Detector-anchored grid refinement** (`refine_ports_with_detections`): the
   direct one-class port detector
   (`runs/v3_comparison_20260705_163227/traditional_detection_164916`) snaps the
   projected grid's vertical placement onto detected port boxes when ≥16
   confident one-to-one matches exist.
6. **Rotated ROI crop** of each projected port polygon
   (`_safe_rotated_or_bbox_crop`, perspective-warped to a rectangle), resized to
   224 × 224.
7. **Label transfer:** each crop is labeled with the ground-truth status of that
   (image, port_id) pair from the corrected training manifest
   (`outputs/_extracted_train_corrected_status/manifest.csv`).

Because steps 2–6 use the production models and thresholds, the generated crops
carry authentic inference-time noise. Of the 180 source images, the pose-quality
validator flagged **98 images as `needs_review`** and detector-anchored grid
refinement engaged on **90 images** — confirming the added crops span the range
from well-aligned to visibly drifted geometry. One image
(`T10_Sunlight_Angled_Left.jpg`) produced no pose detection and contributed no
predicted crops.

## 3. Dataset composition

| Split | Source | occupied | vacant_with_dustcap | vacant_without_dustcap | Total |
|---|---|---|---|---|---|
| Train | Ground-truth-geometry crops (v2 set) | 1,440 | 1,440 | 1,440 | 4,320 |
| Train | Predicted-geometry crops (new) | 1,432 | 1,432 | 1,432 | 4,296 |
| **Train total** | | **2,872** | **2,872** | **2,872** | **8,616** |
| Val | Ground-truth-geometry crops, Validation V3 (60 images, 3 classes) | 663 | 490 | 287 | 1,440 |

The validation set is unchanged from the Validation V3 evaluation
(`datasets/port_status_dataset3_3_valV3_20260707/val`), keeping v2 → v3 results
directly comparable. Train/val splits remain separated by source photograph, so
no NAP photo contributes crops to both splits.

## 4. Training configuration and performance

Two training runs produced the final model. The **first training (v2)** learned
port-status appearance from scratch (ImageNet-pretrained backbone) on
ground-truth-geometry crops only. The **second training (v3)** fine-tuned the v2
checkpoint on the doubled dataset, preserving the features learned from clean
crops while adapting them to the noisy predicted-geometry distribution.

| Parameter | First training (v2) | Fine-tune (v3) |
|---|---|---|
| Architecture | YOLOv8n-cls (1.44 M parameters) | same |
| Initial weights | `yolov8n-cls.pt` (ImageNet-pretrained) | v2 `best.pt` (epoch-20 checkpoint) |
| Training crops | 4,320 (GT geometry only) | 8,616 (4,320 GT + 4,296 predicted-geometry) |
| Training-time validation set | V2: 960 crops, 40 images, **2 classes** (no `vacant_without_dustcap`) | V3: 1,440 crops, 60 images, 3 classes |
| Input size / batch | 224 × 224 / 64 | same |
| Max epochs / patience | 200 / 50 | same |
| Optimizer / LR | Ultralytics auto (SGD, lr0 = 0.01, lrf = 0.01) | same |
| Augmentation | Ultralytics classify defaults (RandAugment, random erasing 0.4, fliplr 0.5, scale 0.5, translate 0.1) | same |
| Hardware | NVIDIA GeForce RTX 5090 Laptop GPU (CUDA), AMP | same |
| Early stop / best epoch | Stopped at epoch 70, best at epoch 20 | Stopped at epoch 66, best at epoch 16 |
| Training time | ≈ 4.5 minutes | ≈ 8 minutes |
| Best training-time top-1 | 93.75% (on the easier 2-class V2 set) | 90.90% (on the 3-class V3 set) |

**First training dynamics (v2).** Validation top-1 peaked early at 93.75%
(epoch 20) and never recovered past it, while validation loss bottomed at
≈ 0.145 (epoch 20) and climbed to ≈ 0.43 by epoch 70 as training loss kept
falling — a classic memorization onset, correctly caught by early stopping
(the epoch-20 weights were kept). Two properties of this run motivated the
present work: its validation set contained no `vacant_without_dustcap` crops,
so the 93.75% could not measure the third class at all; and both its training
and validation crops came from ground-truth geometry, so the score did not
reflect the predicted-geometry crops the deployed pipeline actually produces.
Re-evaluated after the fact on the 3-class Validation V3 set, the v2 checkpoint
scored 89.10% — with a 14-point accuracy gap between the original and newer
capture sessions.

**Fine-tune dynamics (v3).** Because training started from the v2 weights,
epoch 1 already scored 89.10% on Validation V3; the fine-tune's job was
adaptation, not learning from scratch. Top-1 peaked at 90.90% by epoch 16 and
did not exceed it in the following 50 epochs, so early stopping kept the
epoch-16 checkpoint. The two headline numbers (93.75% vs 90.90%) are **not
comparable** — they are measured against different validation sets; on the
common yardstick (3-class Validation V3) the ordering is 89.10% (v2) →
90.83% (v3, final weights).

The resulting weights **overwrite the v2 model in place** at the same path, so
`run_full_audit.py`, the mobile audit API, and all test scripts pick up v3 with
no configuration change.

## 5. Results (Validation V3, 1,440 crops, 60 images)

| Metric | v2 (GT-only training) | v3 (GT + predicted-geometry) | Δ |
|---|---|---|---|
| Overall top-1 accuracy | 89.10% | **90.83%** | +1.73 |
| Macro F1 | 0.853 | **0.884** | +0.031 |
| occupied recall | 99.1% | **100.0%** | +0.9 |
| vacant_with_dustcap recall | 89.0% | 81.0% | −8.0 |
| vacant_without_dustcap recall | 66.2% | **86.4%** | +20.2 |
| Occupancy accuracy (occupied vs vacant) | 99.51% | 99.31% | −0.20 |
| Original-session accuracy (40 images) | 93.75% | 90.31% | −3.44 |
| New-session accuracy (20 images) | 79.79% | **91.88%** | +12.09 |

v3 confusion matrix (rows = truth, columns = prediction):

| | occupied | vacant_with_dustcap | vacant_without_dustcap |
|---|---|---|---|
| **occupied** (663) | 663 | 0 | 0 |
| **vacant_with_dustcap** (490) | 7 | 397 | 86 |
| **vacant_without_dustcap** (287) | 3 | 36 | 248 |

Key observations:

- **The capture-session gap closed.** v2 scored 14 points worse on the newer,
  harder captures than on the original shoot (79.79% vs 93.75%) — evidence of
  memorizing one session's conditions. v3 performs uniformly (90.31% vs 91.88%).
- **Occupancy error direction flipped to the safe side.** v2 missed 6 occupied
  ports (reported them free); v3 misses none, and instead calls 10 vacant ports
  occupied. For port-guidance, over-reporting occupancy is the conservative
  failure: the app never directs a technician to a taken port.
- **Errors remain concentrated on the vacant/vacant boundary** (122 of 132
  errors), consistent with off-center crops truncating the dust cap. Errors
  self-flag by confidence: mean top-1 confidence is 0.95 on correct predictions
  vs 0.76 on errors, enabling a manual-review threshold.

## 6. Limitations

- The validation set is still built from ground-truth geometry; a
  predicted-geometry validation set would measure the deployed
  crop distribution end-to-end (the session-gap closure is indirect evidence
  of the same effect).
- Predicted-geometry crops inherit the pose model's failure modes on the
  training captures only; field imagery with different enclosure types,
  cameras, or calibration will still present unseen geometry error.
- Label transfer assumes the projected port identity is correct even when the
  grid drifts; on severely misaligned images this injects a controlled amount
  of label noise (accepted deliberately as regularization).

## 7. Reproduction

```bash
# 1. Generate the combined dataset (pose + detector inference on 180 train images)
.venv/bin/python scripts/build_gt_plus_predicted_geometry_status_dataset.py \
    --output-dir datasets/port_status_dataset3_4_gt_plus_predgeom_20260707

# 2. Fine-tune from the v2 checkpoint on GPU (overwrites the run dir in place)
.venv/bin/python -c "
from ultralytics import YOLO
YOLO('runs/classify/runs/classify/nap_port_status_cls_dataset3_2_s26calib_20260706_014101/weights/best.pt').train(
    data='datasets/port_status_dataset3_4_gt_plus_predgeom_20260707',
    epochs=200, patience=50, batch=64, imgsz=224, device=0, workers=8,
    project='runs/classify/runs/classify',
    name='nap_port_status_cls_dataset3_2_s26calib_20260706_014101', exist_ok=True)"

# 3. Spot-check the deployed pipeline end to end
.venv/bin/python scripts/test_fourpoint_and_port_status.py --image data/nap_image/from_this_nap.jpg
```

Full per-image generation statistics (pose confidence, needs_review flags,
refinement decisions) are recorded in
`datasets/port_status_dataset3_4_gt_plus_predgeom_20260707/dataset_summary.json`.
