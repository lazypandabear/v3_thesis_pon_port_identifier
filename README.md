# PON/NAP Port Audit — Geometry-Aware vs. Traditional Detection (Thesis Project)

Computer-vision pipeline for auditing fiber PON/NAP splitter port status (occupied /
vacant-with-dustcap / vacant-without-dustcap) from a phone photo. The thesis compares two
detection approaches for locating the 24 port regions in a photo: a **traditional** approach
and a **geometry-aware** approach (4-point side-face pose → projected per-port ROI polygons).

This is `v3`, a cleaned-up copy of `v2_thesis_pon_port_identifier` — see
[`docs/MIGRATION_NOTES_v2_to_v3.md`](docs/MIGRATION_NOTES_v2_to_v3.md) if something you expect
isn't here.

## Start here if you're picking this up fresh (new session, new agent, "Hermes", etc.)

Read **[`docs/GEOMETRY_AWARE_ROI_PIPELINE_LESSONS_LEARNED.md`](docs/GEOMETRY_AWARE_ROI_PIPELINE_LESSONS_LEARNED.md)**
first. It documents four real, silent bugs found and fixed in the geometry-aware ROI pipeline
(wrong port-status source data, wrong column/splitter formula, mirrored 4-point corner order,
double-undistorted images) and the general lessons from finding them — all still relevant to
anything you do with `app/nap_grid_axes.py`, `run_full_audit.py`, or the
`scripts/generate_dataset3_traditional_*` family.

## Directory map

| Path | Purpose |
|---|---|
| `app/` | Core library: `nap_grid_axes.py` (geometry/pose projection, used by both the CVAT generators and `run_full_audit.py`), crop/label tooling, Blender import scripts. |
| `scripts/` | Dataset generation (`generate_dataset3_traditional_*_cvat.py`), classifier training (`train_balanced_port_status_cls.py`), thesis chapter doc builders. |
| `services/` | Local backend stack (NIMS + provisioning services) — see `services/README.md` for ports/run instructions. |
| `tools/` | `init_nims_db.py`, `build_chapter4_with_survey.py` (reads `runs/*/results.csv`). |
| `deliverables/` | Thesis chapter `.docx`/`.md` drafts. |
| `docs/` | Narrative documentation (this project's history/setup/retrain notes). |
| `calibration/` | Per-device camera calibration `.npz` files (Samsung S26 Ultra, ZTE Nubia, Samsung S25 Ultra). |
| `dataset/` | `four_point_annotation_train_dataset.zip` — the 180-image, 4-point `nap_face` CVAT annotation export (canonical raw source); `quality/` (blur-filter QA data, active work). |
| `training/` | YOLO pose training data (`yolo_pose_dataset/`, `yolo_pose_dataset_blur_filtered/` — the latter is a symlinked, blur-filtered subset, in-progress retraining work) and `.yaml` configs. |
| `datasets/` | `port_status_balanced_3000/` — training data for the active port-status classifier. |
| `runs/` | Trained model checkpoints — only the ones actually referenced by current code (see below). |
| `outputs/` | Generated CVAT packages and audit run history. The current correct training package is `outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_CORRECTEDSTATUS_20260705/`. |
| `data/` | Sample images/reference JSON used in documented example commands. |
| `test_nims.db` | The real (populated) demo NIMS database — 264 ports, 18 provisioning jobs. |

## Active model checkpoints

| Checkpoint | Loaded by |
|---|---|
| `runs/pose/nap_side_face_pose_gpu/weights/best.pt` | `app/nap_grid_axes.py`, `app/validate_pose_keypoints.py` (default) |
| `runs/pose/nap_side_face_pose_blur_filtered_v1/weights/best.pt` | `run_full_audit.py` (`DEFAULT_POSE_MODEL`) |
| `runs/classify/nap_port_status_cls_blur_filtered_v1/weights/best.pt` | `run_full_audit.py` (`LEGACY_CLS_MODEL`) |
| `runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843/weights/best.pt` | `run_full_audit.py` (`BALANCED_CLS_MODEL`) — trained from `datasets/port_status_balanced_3000/` |

`runs/pose/nap_side_face_pose` and `runs/classify/nap_port_status_cls_balanced` are also kept —
referenced by `scripts/generate_dataset3_traditional_cvat.py` and
`tools/build_chapter4_with_survey.py` respectively.

## Setup

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # see requirements.txt for a CUDA/torch install note
```

See [`docs/SETUP.md`](docs/SETUP.md) for the original v1→v2 setup history and smoke-test
commands (paths there still say `v2_thesis_pon_port_identifier` in places — adjust to your
current directory).

## Regenerating the corrected geometry-aware training package

```bash
source .venv/bin/activate
OUTDIR="outputs/traditional_detection_train_dataset3_1_180_audit_roi_polygons_$(date +%Y%m%d_%H%M%S)"
python scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py \
  --fourpoint-zip dataset/train/four_point_annotation_train_dataset.zip \
  --xlsx outputs/dataset_planning/NAP_PORT_CONFIGURATION_FOR_DATASET_CREATION_T01-T12_20260704.xlsx \
  --calibration calibration/S26ultra20260421_calibration.npz \
  --output-dir "$OUTDIR" \
  --task-name "TRAIN SET FOR TRADITIONAL DETECTION"
```

```bash
python app/nap_grid_axes.py  --image data/nap_image/107.jpg  --calib calibration/S26ultra20260421_calibration.npz  --click_geometry  --arrow_to NP2_P5  --guide_offset_x_ports 1.5  --guide_offset_y_ports -0.8  --save_guidance /tmp/np2_p5_guidance.jpg
```

Note `--images-dir` is no longer required — the generator now resolves raw images directly out
of `--fourpoint-zip`'s own `images/` folder (see
`docs/MIGRATION_NOTES_v2_to_v3.md` § script fixes). Expect `"images": 180`, `"polygons": 4320`,
no `bad` records, and a `status_counts` of 1440/1440/1440 in the printed summary.

## Other docs

- [`docs/RETRAIN_ROI.md`](docs/RETRAIN_ROI.md) — earlier ROI retraining notes.
- [`docs/thesis_chapter4_5_draft.md`](docs/thesis_chapter4_5_draft.md) — thesis chapter draft.
- [`services/README.md`](services/README.md) — backend services setup (ports, DB path, run script).
- [`outputs/dataset_planning/NAP_PORT_CONFIGURATION_FOR_DATASET_CREATION_T01-T12_EXPLANATION.md`](outputs/dataset_planning/NAP_PORT_CONFIGURATION_FOR_DATASET_CREATION_T01-T12_EXPLANATION.md) — how to read the port-status configuration workbook.



netsh interface portproxy add v4tov4 listenaddress=192.168.50.121 listenport=8765 connectaddress=172.21.217.33 connectport=8765

New-NetFirewallRule -DisplayName "NAP Audit Webapp 8765" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8765

netsh interface portproxy add v4tov4 listenaddress=192.168.50.121 listenport=8008 connectaddress=172.21.217.33 connectport=8008