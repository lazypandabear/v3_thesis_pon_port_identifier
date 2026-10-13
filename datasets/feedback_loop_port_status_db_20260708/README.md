# Feedback-Loop Port Status Database — High-Confidence Clean Dataset

Date: 2026-07-08  
Project: NAP/PON port-status classifier  
Dataset name: `feedback_loop_port_status_db_20260708`

## Purpose

This dataset was created as a **feedback-loop cleaning dataset**. The goal is to reduce label noise by using the best available teacher classifier to filter the existing crop dataset and keep only samples where:

1. the teacher model prediction agrees with the folder label; and
2. the teacher confidence is at least `85%`.

This follows the agreed rule:

```text
Keep:    predicted_label == folder_label AND confidence >= 0.85
Reject:  predicted_label != folder_label OR confidence < 0.85
```

The rejected images are not deleted. They are preserved in metadata manifests so they can be manually reviewed later.

## Source dataset

```text
datasets/port_status_dataset3_3_valV3_20260707
```

Source image count:

```text
5,760 crop images
```

Original source layout:

```text
train/occupied:                 1,440
train/vacant_with_dustcap:      1,440
train/vacant_without_dustcap:   1,440
val/occupied:                     663
val/vacant_with_dustcap:          490
val/vacant_without_dustcap:       287
```

## Teacher model used

```text
runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843/weights/best.pt
```

Teacher inference settings:

```text
imgsz: 192
confidence threshold: 0.85
```

## Feedback-loop filtering result

From `5,760` source images:

```text
Kept:     2,477
Rejected: 3,283
```

Rejected reason counts:

```text
confidence_below_threshold:   1,198
prediction_label_mismatch:    2,085
```

Kept high-confidence agreement samples by class:

```text
occupied:                  1,664
vacant_with_dustcap:         652
vacant_without_dustcap:      161
```

## Important dataset warning

The filtered dataset is highly imbalanced. Most high-confidence samples are `occupied`, while `vacant_without_dustcap` has only `161` total retained samples.

This means the feedback-loop model is useful as a cleaned baseline, but it should not be interpreted as final field readiness by validation accuracy alone. A manually checked field-test set is still required.

## Source-leakage prevention

The new train/validation split was made by `source_id`, not by individual crop.

The `source_id` is extracted from the filename before the first double underscore.

Example:

```text
T01_Lighting01_Angled_Left__NP1_P1__occupied.jpg
```

Source ID:

```text
T01_Lighting01_Angled_Left
```

Leakage rule:

```text
A source_id cannot appear in both train and validation.
```

Verified leakage result:

```text
Train/val source_id overlap: 0
```

## New dataset path

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/feedback_loop_port_status_db_20260708
```

Dataset structure:

```text
feedback_loop_port_status_db_20260708/
  train/
    occupied/
    vacant_with_dustcap/
    vacant_without_dustcap/
  val/
    occupied/
    vacant_with_dustcap/
    vacant_without_dustcap/
  metadata/
    summary.json
    inference_manifest_all.csv
    kept_high_confidence_agreement.csv
    rejected_lowconf_or_mismatch.csv
    new_split_manifest.csv
```

## New train/validation counts

Training split:

```text
train/occupied:                 1,322
train/vacant_with_dustcap:        519
train/vacant_without_dustcap:     121
```

Validation split:

```text
val/occupied:                    342
val/vacant_with_dustcap:         133
val/vacant_without_dustcap:       40
```

## Training command used

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier

.venv/bin/yolo classify train \
  model=runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843/weights/best.pt \
  data=datasets/feedback_loop_port_status_db_20260708 \
  epochs=80 \
  patience=12 \
  batch=16 \
  imgsz=192 \
  workers=4 \
  device=0 \
  project=runs/classify \
  name=nap_port_status_feedback_loop_db_20260708 \
  seed=20260708 \
  deterministic=True \
  cache=False \
  amp=True \
  plots=True
```

## Training result

Training stopped early:

```text
Requested maximum epochs: 80
Actual completed epochs: 15
Best epoch: 3
Best validation top-1 accuracy on feedback-loop validation: 100.00%
Final validation top-1 accuracy: 99.806%
```

Validation on the filtered feedback-loop validation set:

```text
top1_acc: 1.000
top5_acc: 1.000
```

Additional validation against the original Dataset3 validation folder:

```text
Dataset: datasets/port_status_dataset3_3_valV3_20260707
Validation images: 1,440
top1_acc: 0.988
top5_acc: 1.000
```

Important interpretation:

> The feedback-loop validation is a teacher-agreement validation, not a fully independent field validation. The high score confirms that the new student model learned the filtered high-confidence subset, but it does not prove that the model will solve all real test-set failures.

## New model artifacts

Training run:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708
```

Best PyTorch model:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708/weights/best.pt
```

Last PyTorch model:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708/weights/last.pt
```

ONNX export:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708/weights/best.onnx
```

Artifact checksums, first 16 hex characters:

```text
best.pt:    26dad31d4e1e1a77
last.pt:    25d10c9f5a11ae68
best.onnx:  6f5143859fac8ed3
```

## Dataset creation command

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier

.venv/bin/python scripts/build_feedback_loop_dataset.py \
  --source-dataset datasets/port_status_dataset3_3_valV3_20260707 \
  --model runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843/weights/best.pt \
  --output datasets/feedback_loop_port_status_db_20260708 \
  --conf-threshold 0.85 \
  --imgsz 192 \
  --batch 64 \
  --val-ratio 0.20
```

## Single-image test command

A helper script was created:

```text
scripts/predict_single_port_status.py
```

Run one crop image:

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier

.venv/bin/python scripts/predict_single_port_status.py \
  /path/to/one_port_crop.jpg \
  --model runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708/weights/best.pt \
  --imgsz 192 \
  --review-conf 0.85 \
  --review-margin 0.15 \
  --json
```

Example verified command:

```bash
.venv/bin/python scripts/predict_single_port_status.py \
  datasets/feedback_loop_port_status_db_20260708/val/occupied/20260706_195216__NP1_P3__occupied.jpg \
  --json
```

Verified output summary:

```text
prediction: occupied
confidence: 99.99994%
needs_human_review: false
```

## Recommended mobile app readiness policy

Use the new model as a candidate model, but add a review gate.

Recommended review rule:

```text
needs_human_review = confidence < 0.85 OR top1_confidence - top2_confidence < 0.15
```

Mobile/API response should include:

```json
{
  "port_id": "NP1_P1",
  "predicted_status": "occupied",
  "confidence": 0.96,
  "top2_status": "vacant_with_dustcap",
  "top2_confidence": 0.03,
  "margin": 0.93,
  "needs_human_review": false,
  "model_name": "nap_port_status_feedback_loop_db_20260708",
  "model_path": "runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708/weights/best.pt"
}
```

## Thesis-safe explanation

Suggested wording:

> A feedback-loop cleaning dataset was generated by applying the best-performing existing classifier to the Dataset3 crop set. Only samples where the predicted class agreed with the existing label and the confidence was at least 85% were retained. Samples with label disagreement or low confidence were excluded from the new training set and preserved for manual audit. The resulting dataset was split by source image identifier to prevent source leakage between training and validation. A new classifier was fine-tuned from the previous best model using this cleaned high-confidence subset.

## Critical limitation

This method removes suspected noisy labels, but it does not automatically correct them. Images rejected due to prediction-label mismatch should be manually reviewed later. Some rejected images may have incorrect folder labels, while some may be true model mistakes.

Recommended next manual QA step:

```text
Open metadata/rejected_lowconf_or_mismatch.csv
Review prediction_label_mismatch rows first
Correct labels into a manually verified Dataset8/test set
```

## Recommendation

Use this model as the next **candidate mobile/backend classifier**, but not as the final thesis claim until it is tested against an independent, manually verified field-test set.
