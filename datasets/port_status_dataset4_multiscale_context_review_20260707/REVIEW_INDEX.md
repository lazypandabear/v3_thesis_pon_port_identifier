# Review-First Multi-Scale Port-Status Crop Dataset

Training status: **NOT TRAINED YET**. This dataset is for visual QA/review before retraining the classifier.

## Dataset Location

- Dataset root: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707`

- Manifest: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/manifest.csv`

- Summary: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/dataset_summary.json`

- Main contact sheet: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/contact_sheet.jpg`

- Per-class/per-scale sheets: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets`

## Crop Design

- Crop source: corrected audit ROI polygon manifest.

- Crop mode: rotated polygon perspective crop.

- Crop scales: `0.90`, `1.10`, `1.35`.

- Output size: `224x224`.

- Purpose: compare tight, normal/context, and wider context crops before training.

## Verified Counts

- Source rows: `4320`

- Valid rows: `4320`

- Source full images: `180`

- Expected crops per source image: `72`

- Crops written: `12960`

- Failure count: `0`

- Source images with missing/extra crops: `0`

## Class Balance

- `occupied`: `4320` crops

- `vacant_with_dustcap`: `4320` crops

- `vacant_without_dustcap`: `4320` crops

## Scale Balance

- scale `0.9`: `4320` crops

- scale `1.1`: `4320` crops

- scale `1.35`: `4320` crops

## Review Instructions

1. Open `review_contact_sheets/` first. Review each class at each scale.

2. Confirm that the target port remains centered/dominant, especially at scale `1.35`.

3. Check if neighboring ports add useful context or cause confusion.

4. If scale `1.35` includes too much neighbor content, remove it or replace with a smaller scale before training.

5. After approval, use this dataset root as classifier training input.

## Review Contact Sheets

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/occupied_scale_0p9_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/occupied_scale_1p1_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/occupied_scale_1p35_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/vacant_with_dustcap_scale_0p9_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/vacant_with_dustcap_scale_1p1_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/vacant_with_dustcap_scale_1p35_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/vacant_without_dustcap_scale_0p9_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/vacant_without_dustcap_scale_1p1_contact_sheet.jpg`

- `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/port_status_dataset4_multiscale_context_review_20260707/review_contact_sheets/vacant_without_dustcap_scale_1p35_contact_sheet.jpg`
