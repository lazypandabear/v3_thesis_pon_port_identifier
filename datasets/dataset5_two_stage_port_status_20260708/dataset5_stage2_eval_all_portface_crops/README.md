# Review-First Multi-Scale Port-Status Crop Dataset

- Source manifest: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/manifest.csv`
- Images directory: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/images_cvat`
- Crop mode: `rotated-polygon`
- Crop scale factors: `[0.6, 0.75, 0.85]`
- Expected crops per source image: `72`
- Image size: `224`
- Classes: `occupied`, `vacant_with_dustcap`, `vacant_without_dustcap`
- Split policy: source full images are split before crops to avoid train/validation leakage.
- Training status: review-only dataset; do not train until visual QA is approved.

See `dataset_summary.json`, `manifest.csv`, and `contact_sheet.jpg` for counts and traceability.
