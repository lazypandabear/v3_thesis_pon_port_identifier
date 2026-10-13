# Feedback-loop Port Status Dataset 1000/500/500 Lowered VWD — 2026-07-08

This dataset was created from:

`datasets/feedback_loop_port_status_db_20260708/metadata/inference_manifest_all.csv`

Target class counts:

- `occupied`: 1000
- `vacant_with_dustcap`: 500
- `vacant_without_dustcap`: 500
- Total: 2000

## Selection policy

- `occupied`: selected the top 1000 rows where teacher prediction matched the folder label and confidence was at least 0.85.
- `vacant_with_dustcap`: selected the top 500 rows where teacher prediction matched the folder label and confidence was at least 0.85.
- `vacant_without_dustcap`: lowered the class-specific confidence requirement to include all available teacher/folder agreement rows.

Important caveat:

The manifest had only 473 `vacant_without_dustcap` rows where teacher prediction matched the folder label at any confidence level. Therefore, to reach exactly 500, the final 27 rows were taken from the highest-confidence teacher-predicted `vacant_without_dustcap` rows whose original folder label differed. These 27 rows are tagged as `teacher_pseudo_label_mismatch_fill` and should be manually reviewed if this dataset becomes the thesis-final training set.

## Actual counts

- Selected total: 2000
- `occupied`: 1000
- `vacant_with_dustcap`: 500
- `vacant_without_dustcap`: 500

Split counts:

- `train/occupied`: 788
- `train/vacant_with_dustcap`: 399
- `train/vacant_without_dustcap`: 398
- `val/occupied`: 212
- `val/vacant_with_dustcap`: 101
- `val/vacant_without_dustcap`: 102

## Metadata files

- `metadata/summary.json` — full build summary and warning.
- `metadata/selected_manifest.csv` — all 2000 selected rows.
- `metadata/vacant_without_dustcap_fill_manifest.csv` — all 500 rows assigned to `vacant_without_dustcap`.
- `metadata/teacher_pseudo_label_mismatch_fill.csv` — the 27 pseudo-labeled mismatch rows used to reach 500.

## Rebuild command

From repository root:

```bash
python scripts/build_feedback_loop_1000_500_500_lowered_vwd.py \
  --manifest datasets/feedback_loop_port_status_db_20260708/metadata/inference_manifest_all.csv \
  --output datasets/feedback_loop_port_status_db_1000_500_500_lowered_vwd_20260708
```

The script refuses to overwrite an existing output folder.

## Thesis-safe wording

A pragmatic class-balanced feedback-loop dataset was constructed with 1000 occupied samples and 500 samples for each vacant subclass. For `vacant_without_dustcap`, the confidence threshold was lowered to recover additional teacher/folder agreement samples. Because only 473 agreement samples were available at any confidence level, 27 highest-confidence teacher-predicted `vacant_without_dustcap` samples with folder-label disagreement were included as pseudo-labeled candidates and flagged for manual audit.
