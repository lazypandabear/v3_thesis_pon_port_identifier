# Migration notes: v2_thesis_pon_port_identifier → v3_thesis_pon_port_identifier (2026-07-05)

v3 is a curated copy of v2, built to cut ~37GB down to ~3.5GB and remove cruft accumulated
during a week of debugging. **v2 was not deleted or modified** — every path below still exists
there if you need to pull something back.

## What changed (not just moved)

1. **`resolve_image_source()`** (`scripts/generate_dataset3_traditional_roi_boxes_cvat.py`) now
   also checks `extracted_dir / "images" / name` — the raw images bundled inside
   `dataset/four_point_annotation_train_dataset.zip` (under `images/All_Lighting_T-Setting_First/`)
   resolve automatically now, so the previously-separately-maintained
   `dataset/four_point_annotation_train_dataset_raw/` extracted copy (293MB, pure duplicate of
   data already in the zip) was dropped.
2. `generate_dataset3_traditional_audit_roi_polygons_cvat.py`'s `--images-dir` default is now
   `""` (falls through to fix #1) instead of pointing at the now-removed raw folder.
3. All 8 hardcoded calibration filename defaults (`S26ultra20260421_calibration.npz`,
   `ZTE_NUBIA_1X_calibration.npz`, `samsungs25ultracalibration.npz`) across `run_full_audit.py`,
   `app/batch_make_crops.py`, `app/validate_pose_keypoints.py`, and 4 `scripts/generate_dataset3_*`
   files now point at `calibration/<filename>.npz` — the files were moved into a new
   `calibration/` folder.
4. `training/nap_side_face_pose_blur_filtered.yaml`'s `path:` was an absolute path into v2;
   changed to a relative path (`yolo_pose_dataset_blur_filtered`), matching
   `nap_side_face_pose.yaml`'s style.
5. `training/yolo_pose_dataset_blur_filtered/images/{train,val}/*` and
   `labels/{train,val}/*` were **absolute symlinks pointing into v2**
   (`/home/lazypandabear/vscode/v2_thesis_pon_port_identifier/training/yolo_pose_dataset/...`).
   All 306 were repointed to the equivalent v3 path — if you ever see a broken symlink under
   `training/yolo_pose_dataset_blur_filtered/`, this is almost certainly the same class of bug
   recurring (e.g. from a future v3→v4 copy done with a plain `cp` that doesn't rewrite
   symlink targets).
6. `app/make_ref_json.py.py` (stray double extension) renamed to `app/make_ref_json.py`.
7. `requirements.txt` regenerated from what's actually imported across the codebase, cross
   checked against the v2 `.venv`'s installed package versions (`pip freeze`) — the old file
   was 8 unpinned lines missing `torch`/`torchvision` (pulled transitively before, now explicit),
   `python-multipart` (Starlette file uploads), `matplotlib` (used only by the debug notebook),
   and `python-docx` (used only by the chapter-doc-builder scripts, previously tracked in a
   separate `.venv_docx` that wasn't carried over).
8. Fresh `git init` — v2's single-commit history (`c90ff72 Initial project checkpoint...`) was
   not carried over, per your choice; it's untouched in v2 if ever needed.

## What was dropped, and why

| Dropped (v2 path) | Size | Reason |
|---|---|---|
| `.venv/`, `.venv-linux/`, `.venv_services/`, `.venv_docx/`, `training/thesis_py311/` | ~22GB | Regenerable via `pip install -r requirements.txt`. |
| `outputs/traditional_detection_train_dataset3_1_180_{roi_boxes,roi_boxes_2d,polygon,nap_grid_axes,EXPECTED_FIC_ROI,20260704}/`, `outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_{20260704,FRAMEFIX_20260704}/`, `outputs/traditional_detection_train_20260704_{135835,140130}/` | ~10GB | Generated *before* the 4 geometry bugs (see the lessons-learned doc) were fixed — superseded by `..._CORRECTEDSTATUS_20260705`. |
| `outputs/mobile_api/`, `outputs/tmp_probe_zip/` | ~362MB | Ad-hoc API test runs / scratch probe, not referenced by any script. |
| `status_dataset/`, `status_dataset_regenerated_20260615_212534/`, `status_dataset_regenerated_20260616_061447/` | ~54MB | Built by the dropped root-level `build_status_dataset_balanced.py`; you confirmed this crop-classifier pipeline is superseded. |
| `dataset/crops/`, `dataset/crops_regenerated_*/`, `dataset/pose_json/`, `dataset/pose_json_regenerated_*/`, `dataset/backups/`, `dataset/labels_regenerated_*.csv`, `dataset/crop_manifest_regenerated_*.csv`, `dataset/regen_errors_*.txt` | ~250MB | Same superseded crop/pose-json annotation pipeline. |
| `dataset/four_point_annotation_train_dataset_raw/` | ~293MB | Made redundant by script fix #1 above. |
| `runs/pose/train`, `train2`, `train3`, `runs/pose/outputs`, `runs/pose/runs` | ~73MB | Zero references anywhere in the codebase (verified by grepping every `runs/pose/...` string literal in the repo). |
| `runs/classify/nap_port_status_cls_balanced_3000_e50_20260619_141555`, `..._20260619_135553`, `nap_port_status_cls_roi_v2`, `nap_port_status_cls_roi_regenerated_20260616_061447(_val)`, `runs/classify/outputs`, `runs/classify/val`, `val-2`, the `_watchdog` file | ~64MB | Same: zero references anywhere in the codebase. |
| `data/nims.sqlite` | 20KB | Empty (0 rows both tables) — a stub. `test_nims.db` (264 ports, 18 jobs, kept) is the real one. |
| Root: `arrangement.jpg`, `audit.jpg`, `audit_clean.jpg`, `audit_guidance.jpg`, `audit.json`, `final.jpg`, `nap_overlay.jpg`, `overlay.jpg` | ~19MB | One-off debug outputs, regenerable by re-running `run_full_audit.py`. |
| `build_status_dataset_balanced.py` (root) | 2.9KB | Stale duplicate of `scripts/build_balanced_port_status_dataset.py`. |
| `constants.yml` | 532B | Zero references anywhere in the codebase. |
| `yolo11n.pt`, `yolo26n.pt`, `yolov8n-cls.pt`, `yolov8n-pose.pt` | ~22MB | Generic Ultralytics starting checkpoints, auto-downloaded by name if missing. |
| `app/tempCodeRunnerFile.py`, `app/debug_nap/`, `app/test_model`, `app/dataset/{crops,overlays,pose_json}/` (empty) | small | Editor scratch file, stray debug image, a scratch test script, empty gitignored dirs. |
| `.backend-logs/`, all `__pycache__/` | small | Stale logs / regenerable bytecode cache. |
| `.git/` | 5.2MB | Fresh init instead, per your choice. |

## Explicitly *not* dropped despite looking adjacent to dropped items

`datasets/port_status_balanced_3000/` (123MB) is **kept**, even though it looks like it belongs
to the same family as the dropped `status_dataset/`. It's the training data behind
`runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843`, which
`run_full_audit.py`'s `BALANCED_CLS_MODEL` actively loads — the crop-classifier *pipeline* being
superseded doesn't mean the classifier *model currently in production use* should lose its
training data.

## Known pre-existing issues not addressed by this migration

- `app/blender_import_json.py` has a hardcoded Windows path
  (`C:\Users\Dennis\VSCode\thesis_pon_port_identifier\data\nap_3d_data.json`) referencing an
  entirely different, older project directory name. Already broken in v2; not touched here.
- `readMe.md`'s example commands referenced `audit_viewer.html`, which doesn't actually exist in
  either v2 or v3 — never fix up, just noting it's a pre-existing gap, not something this
  migration lost.
- `generate_dataset3_traditional_cvat.py`, `generate_dataset3_traditional_polygon_cvat.py`, and
  `generate_dataset3_traditional_roi_boxes_2d_cvat.py` still have their own inline copies of the
  old 3-class-cycling / formula-derived-column bugs described in the lessons-learned doc — only
  the actively-used `audit_roi_polygons` generator path was fixed.
