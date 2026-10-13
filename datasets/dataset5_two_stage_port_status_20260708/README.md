# Dataset5 Two-Stage Port-Status Classification Datasets

Purpose: test whether splitting the status problem improves generalization after Dataset4 widened multi-scale crops showed rising validation loss and vacant-class confusion.

## Stage 1: `dataset5_occupancy_cls`

- Classes: `occupied`, `vacant`
- Mapping: `vacant_with_dustcap` and `vacant_without_dustcap` are merged into `vacant`.
- Crop strategy: moderate context, scale factors `[1.0, 1.15]`.
- Intended use: first determine whether a drop cable is present.

## Stage 2: `dataset5_vacant_dustcap_cls`

- Classes: `vacant_with_dustcap`, `vacant_without_dustcap`
- Input rows: only ports originally labeled as vacant.
- Crop strategy: tight port-face crops, scale factors `[0.6, 0.75, 0.85]`.
- Intended use: classify dustcap presence only after Stage 1 predicts `vacant`.

## Shared rules

- Source manifest: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/manifest.csv`
- Images directory: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/images_cvat`
- Split policy: split by full source image before cropping to prevent train/validation leakage.
- Image size: `224`
- Seed: `20260705`

## Counts

See each dataset's `dataset_summary.json`, `manifest.csv`, and `contact_sheet.jpg`.
