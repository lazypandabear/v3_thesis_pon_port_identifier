# Dataset6 Dustcap-Focused High-Resolution Experiment: Single-Image Test and Mobile App Readiness

Prepared for: Masteral in IT NAP/PON port-status audit pipeline  
Date: 2026-07-08

## 1. What was created

Dataset6 was created as a dustcap-focused high-resolution follow-up to Dataset5.

Dataset root:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708
```

Classifier dataset:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls
```

Purpose:

- Use only vacant ports.
- Improve the hard class boundary between:
  - `vacant_with_dustcap`
  - `vacant_without_dustcap`
- Preserve more visual detail by resizing crops to `448x448` instead of `224x224`.
- Use tighter ROI scale factors: `0.50`, `0.60`, and `0.75`.

Important note:

This dataset is still geometry-derived from the corrected per-port ROI polygons. It is not yet a manually annotated dustcap/opening micro-ROI dataset. If performance remains low, the next research action is manual micro-ROI labeling around the dustcap/opening area.

## 2. Dataset6 verified counts

Generated crop count: `8,640`

Failures: `0`

Class counts:

- `vacant_with_dustcap`: `4,320`
- `vacant_without_dustcap`: `4,320`

Split counts:

- `train/vacant_with_dustcap`: `3,456`
- `train/vacant_without_dustcap`: `3,456`
- `val/vacant_with_dustcap`: `864`
- `val/vacant_without_dustcap`: `864`

Supporting files:

```text
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/README.md
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/dataset6_summary.json
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls/contact_sheet.jpg
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls/manifest.csv
/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls/dataset_summary.json
```

## 3. Recommended Dataset6 training command

Run from the project root:

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier

.venv/bin/python scripts/train_dataset5_two_stage_cls.py \
  --dataset datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls \
  --model yolov8n-cls.pt \
  --epochs 80 \
  --imgsz 448 \
  --batch 16 \
  --patience 15 \
  --workers 4 \
  --project runs/classify \
  --name dataset6_stage2_dustcap_highres_448_mildaug \
  --export-onnx
```

Why batch `16`:

- Dataset6 uses `448x448` crops, which require more VRAM than `224x224` crops.
- Start with batch `16` for safety.
- If GPU memory is sufficient, retry with `--batch 32`.

Expected model output path after training:

```text
runs/classify/dataset6_stage2_dustcap_highres_448_mildaug_<timestamp>/weights/best.pt
```

Expected ONNX output after export:

```text
runs/classify/dataset6_stage2_dustcap_highres_448_mildaug_<timestamp>/weights/best.onnx
```

## 4. Single-image test: Dataset6 dustcap crop classifier only

Use this when testing a single crop image, not a full NAP image.

Example crop image:

```text
datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls/val/vacant_with_dustcap/<sample>.jpg
```

After Dataset6 is trained, run:

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier

.venv/bin/yolo classify predict \
  model=runs/classify/dataset6_stage2_dustcap_highres_448_mildaug_<timestamp>/weights/best.pt \
  source=datasets/dataset6_dustcap_focused_highres_20260708/dataset6_vacant_dustcap_highres_cls/val/vacant_with_dustcap/<sample>.jpg \
  imgsz=448 \
  save=True \
  project=runs/predict \
  name=dataset6_single_crop_test
```

Interpretation:

- Predicted class should be either:
  - `vacant_with_dustcap`
  - `vacant_without_dustcap`
- This test does not determine whether a port is occupied.
- This test only checks the second-stage dustcap classifier.

## 5. Single full-NAP image test: current backend-compatible path

Use this when testing a real/full NAP image through the existing geometry audit pipeline.

The current `run_full_audit.py` backend accepts one 3-class status classifier through `--cls_model`. It does not yet natively support two separate classifiers for Stage 1 and Stage 2.

Current backend-compatible test command:

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier

.venv/bin/python run_full_audit.py \
  --image outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/images_cvat/T12_Sunlight_Straight.jpg \
  --db test_nims.db \
  --nap_code "ACC001 LP1 NP1" \
  --out outputs/single_image_tests/T12_dataset4_or_dataset5_overlay.jpg \
  --json outputs/single_image_tests/T12_dataset4_or_dataset5_audit.json \
  --cls_model runs/classify/runs/classify/nap_port_status_cls_dataset4_multiscale_context_200ep_20260707_232401/weights/best.pt
```

Alternative using Dataset5 Stage 2 directly is not valid for a full-NAP audit because Dataset5 Stage 2/Dataset6 only knows two vacant classes. It cannot classify `occupied`.

For a full two-stage test, backend code must be updated to load both:

```text
Stage 1 occupancy model:
runs/classify/dataset5_stage1_occupancy_mildaug_20260708_002133/weights/best.pt

Stage 2 dustcap model after Dataset6 training:
runs/classify/dataset6_stage2_dustcap_highres_448_mildaug_<timestamp>/weights/best.pt
```

## 6. Required backend logic for true two-stage full-image inference

For each projected port ROI:

1. Generate Stage 1 occupancy crop.
   - ROI scale: `1.00` or `1.15`
   - Image size: `224`
   - Model classes: `occupied`, `vacant`
2. If Stage 1 predicts `occupied`, final status is:

```text
occupied
```

3. If Stage 1 predicts `vacant`, generate Stage 2 dustcap crop.
   - ROI scale: `0.50`, `0.60`, or `0.75`
   - Image size: `448`
   - Model classes: `vacant_with_dustcap`, `vacant_without_dustcap`
4. If Stage 2 confidence is acceptable, final status is one of:

```text
vacant_with_dustcap
vacant_without_dustcap
```

5. If confidence, margin, or multiscale agreement is weak, final status should be:

```text
needs_human_review
```

Suggested conservative thresholds:

```text
Stage 1 occupied/vacant minimum confidence: 0.80
Stage 2 dustcap minimum confidence: 0.70
Stage 2 top1-top2 margin minimum: 0.15
Multiscale agreement minimum: 0.67
```

## 7. Mobile app readiness status

Current status: **dataset-ready, training-ready, not yet two-stage mobile-ready**.

Reason:

- Dataset6 has been created and verified.
- The existing mobile backend currently exposes `/audit` and `/provisioning/validate` using the existing audit pipeline.
- The existing `run_full_audit.py` accepts a single 3-class classifier model through `--cls_model` / `NAP_CLS_MODEL`.
- A true Dataset5/Dataset6 two-stage deployment needs backend integration for two classifiers.

Mobile app readiness checklist:

1. Train Dataset6 and export ONNX.
2. Add backend environment variables:

```bash
NAP_STAGE1_OCCUPANCY_MODEL=/absolute/path/to/dataset5_stage1_best.pt
NAP_STAGE2_DUSTCAP_MODEL=/absolute/path/to/dataset6_stage2_best.pt
NAP_STAGE1_IMGSZ=224
NAP_STAGE2_IMGSZ=448
NAP_STAGE1_ROI_FACTORS=1.00,1.15
NAP_STAGE2_ROI_FACTORS=0.50,0.60,0.75
```

3. Update `run_full_audit.py` or a new `run_full_audit_two_stage.py` to:
   - load both classifiers;
   - classify occupancy first;
   - classify dustcap only when vacant;
   - preserve the existing JSON response keys: `status`, `raw_status`, `conf`, `review_required`, and `review_reasons`.
4. Keep the mobile API response contract unchanged so the Flutter app does not need major UI changes.
5. Run `/health` endpoint.
6. Run `/audit` with one full image.
7. Confirm JSON includes 24 ports.
8. Confirm overlay image is generated.
9. Confirm ports with weak dustcap evidence are marked `needs_human_review` rather than forced to a wrong class.
10. Only after the above should the Flutter app be considered ready for field-style testing.

## 8. Mobile API smoke test commands

Start the backend API:

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier

NAP_CLS_MODEL=runs/classify/runs/classify/nap_port_status_cls_dataset4_multiscale_context_200ep_20260707_232401/weights/best.pt \
.venv/bin/uvicorn mobile_audit_api:app \
  --host 0.0.0.0 \
  --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Single-image API audit test:

```bash
curl -X POST http://127.0.0.1:8000/audit \
  -F 'nap_code=ACC001 LP1 NP1' \
  -F 'db_path=test_nims.db' \
  -F 'image=@outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/images_cvat/T12_Sunlight_Straight.jpg' \
  -o outputs/single_image_tests/mobile_api_dataset4_response.json
```

Provisioning validation endpoint test:

```bash
curl -X POST http://127.0.0.1:8000/provisioning/validate \
  -F 'nap_code=ACC001 LP1 NP1' \
  -F 'db_path=test_nims.db' \
  -F 'target_port_label=NP1_P1' \
  -F 'image=@outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/images_cvat/T12_Sunlight_Straight.jpg' \
  -o outputs/single_image_tests/mobile_api_provisioning_response.json
```

## 9. Recommended next implementation step

After Dataset6 training completes, implement the backend two-stage model loader and classifier function.

Recommended file strategy:

- Preserve current `run_full_audit.py` as the stable single-classifier baseline.
- Create or patch a two-stage path:
  - `run_full_audit_two_stage.py`, or
  - feature-gated logic inside `run_full_audit.py` using `NAP_STAGE1_OCCUPANCY_MODEL` and `NAP_STAGE2_DUSTCAP_MODEL`.

Thesis-safe framing:

> Dataset6 operationalizes the finding from Dataset5 by isolating the unresolved fine-grained dustcap/no-dustcap classification task and increasing the visual resolution of the vacant-port crop. The dataset is intended to test whether higher-resolution localized crops improve the model's ability to distinguish dustcap presence from an open vacant port.
