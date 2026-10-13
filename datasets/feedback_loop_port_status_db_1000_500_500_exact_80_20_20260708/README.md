# Feedback-loop Port Status Dataset 1000/500/500 Exact 80/20 Split — 2026-07-08

Created from `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier/datasets/feedback_loop_port_status_db_1000_500_500_lowered_vwd_20260708`.

Exact split requested by Sir Master Chief:

- occupied: 800 train / 200 val
- vacant_with_dustcap: 400 train / 100 val
- vacant_without_dustcap: 400 train / 100 val

Important caveat: this exact split is per-image. Source-ID grouped split was not enforced because the requested exact class counts are the priority.

Metadata:

- `metadata/summary.json`
- `metadata/selected_manifest.csv`
- `metadata/teacher_pseudo_label_mismatch_fill.csv`
