# Project Tools and Web Applications Inventory

**Thesis / Project:** Identification of Physical Port in Passive Optical Network (PON) with Geometry-Aware Vision AI  
**Primary repositories:**

- Backend / CV pipeline: `/home/lazypandabear/vscode/v3_thesis_pon_port_identifier`
- Mobile app: `/home/lazypandabear/vscode/nap_audit_mobile`

**Generated:** 2026-07-09 16:16:50 CST  
**Prepared for:** Sir Master Chief Dennis Garcia  

---

## 1. Purpose of This Document

This document inventories the tools, scripts, web applications, mobile application, backend services, dataset utilities, and model utilities used in the PON/NAP thesis project. It is intended for:

- thesis manuscript appendices or system documentation;
- adviser/panel explanation of implementation artifacts;
- future continuation by another developer or research assistant;
- deployment and testing reference.

The project is an applied IT/computer-vision system that combines image acquisition, four-point NAP side-face localization, geometry-aware 24-port ROI reconstruction, port-status classification, NIMS/inventory comparison, provisioning workflow support, and mobile audit reporting.

---

## 2. High-Level System Toolchain

### 2.1 Programming and Runtime Tools

- **Python 3.11 / 3.x** — main backend, computer-vision, dataset generation, training, evaluation, reporting, and local service runtime.
- **Flutter / Dart** — Android mobile application for field capture, NAP audit, provisioning workflow, report generation, and user interaction.
- **Bash / PowerShell** — service launchers, Android USB bridge helpers, WSL-to-Windows networking fixes, training resume helpers, and tunneling utilities.
- **SQLite** — local NIMS/provisioning prototype database used by the backend microservices.

### 2.2 Machine Learning and Computer-Vision Tools

- **Ultralytics YOLO (`ultralytics==8.4.56`)** — used for model training and inference, including pose/four-point localization and classification/detection experiments.
- **PyTorch / TorchVision** — model runtime dependency for YOLO training/inference.
- **OpenCV (`opencv-python`)** — image processing, geometry, crop generation, overlays, and dataset preparation.
- **NumPy** — numeric geometry and image-coordinate computation.
- **Pillow** — image file handling, conversion, and generation of visual artifacts.
- **Matplotlib** — notebook/debug visualization support.

### 2.3 Web / API Tools

- **Starlette** — lightweight API framework used for the mobile audit API, NIMS service, and provisioning service.
- **Uvicorn** — ASGI server for running Starlette services locally.
- **Streamlit** — development webapps for labeling, validation, and full audit testing.
- **Python standard-library HTTP server** — used by the manual four-point port target calibration webapp to avoid extra dependencies.
- **Cloudflared + tmux** — optional public quick tunnels for exposing local backend services.

### 2.4 Dataset and Annotation Tools

- **CVAT** — annotation workflow target/source for four-point `nap_face`, port polygons, traditional detection boxes, and dataset validation packages.
- **YOLO dataset format** — training layout for pose, detection, and classification datasets.
- **Custom dataset scripts** — conversion, crop generation, CVAT XML generation, validation labels, feedback-loop dataset creation, and baseline comparison.

### 2.5 Thesis Deliverable Tools

- **python-docx** — DOCX generation and thesis chapter automation.
- **ReportLab / PDF-generation workflow** through project scripts — fillable TTF survey form generation.
- **Markdown / HTML** — documentation, validation reports, methodology notes, and project handoff documents.

---

## 3. Mobile Application

### 3.1 NAP Audit Mobile App

- **Repository:** `/home/lazypandabear/vscode/nap_audit_mobile`
- **Main file:** `lib/main.dart`
- **Project type:** Flutter mobile app
- **Purpose:** Field-facing application for NAP/PON image capture, AI-assisted audit, provisioning support, and report export.

**Core functions:**

- Capture or upload NAP images from a phone.
- Submit images to the geometry-aware audit API.
- Display generated port count, status counts, confidence, and ordered port predictions.
- Display annotated overlay and guide images.
- Support zoom/review of audit images.
- Support manual review/correction workflow for AI predictions.
- Compare AI-observed status with NIMS/inventory records.
- Export JSON, CSV, and PDF evidence.
- Support provisioning job-order workflow separately from NAP audit QA workflow.

**Important design separation:**

- **Provisioning** is job-order-driven and supports installation/assignment/closure.
- **NAP Audit** is QA/data-cleanup driven and supports validation of port status and inventory alignment.

**Key dependencies from `pubspec.yaml`:**

- `camera` — camera capture.
- `image_picker` — gallery/multi-image upload.
- `http` — API communication.
- `mobile_scanner` — QR scanning support.
- `permission_handler` — runtime permissions.
- `geolocator` — optional location evidence.
- `pdf` — PDF report generation.
- `share_plus` — sharing/export.
- `image`, `path_provider`, `path`, `uuid`, `intl` — local processing, file handling, IDs, and formatting.

**Related documents:**

- `README.md`
- `NAP_AUDIT_MOBILE_APP_WORKFLOW.md`
- `GEOMETRY_AWARE_MOBILE_TESTING.md`

---

## 4. Backend Services and APIs

### 4.1 Geometry-Aware Mobile Audit API

- **File:** `mobile_audit_api.py`
- **Default port:** `8008`
- **Framework:** Starlette/Uvicorn
- **Purpose:** Backend API used by the mobile app for NAP image audit.

**Observed routes:**

- `GET /health` — service health check.
- `POST /audit` — upload NAP image and return audit results.
- `POST /provisioning/validate` — validation endpoint used in the provisioning workflow.

**Responsibilities:**

- Accept mobile image upload.
- Run geometry-aware NAP/PON audit pipeline.
- Return port predictions, overlay/guidance images, NIMS comparison fields, and calibration metadata.
- Provide results consumable by the Flutter app.

**Typical run command:**

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
python -m uvicorn mobile_audit_api:app --host 0.0.0.0 --port 8008
```

### 4.2 Provisioning Job-Order API

- **File:** `services/provisioning_service/app.py`
- **Default port:** `8010`
- **Framework:** Starlette/Uvicorn
- **Purpose:** Local job-order/provisioning prototype service.

**Observed routes:**

- `GET /` — simple browser UI.
- `GET /health` — service health check.
- `GET /jobs` — list job orders.
- `POST /jobs` — create job order.
- `GET /jobs/{job_id}` — retrieve job order.
- `PUT /jobs/{job_id}` — update job order.
- `DELETE /jobs/{job_id}` — delete job order.
- `POST /jobs/{job_id}/complete` — complete job order.
- `GET /recommend` — recommend an available port.
- `POST /assign` — assign a NIMS/provisioning port.

**Thesis role:** Demonstrates operational integration of the AI audit system with a provisioning workflow while keeping provisioning separate from audit QA.

### 4.3 NIMS CRUD/Admin API

- **File:** `services/nims_service/app.py`
- **Default port:** `8011`
- **Framework:** Starlette/Uvicorn
- **Purpose:** Local NIMS-like CRUD/admin service for prototype inventory records.

**Observed routes:**

- `GET /` — simple browser UI.
- `GET /health` — service health check.
- `GET /ports` — list/query ports.
- `POST /ports` / `PUT /ports` — create or update port records.
- `POST /ports/bulk-container` — bulk container/port setup.
- `GET /ports/{nap_container:path}/{port_label}` — retrieve a specific port.
- `DELETE /ports/{nap_container:path}/{port_label}` — delete a specific port.

**Shared database helper:** `services/shared/nims_db.py`

**Thesis role:** Provides simulated inventory/NIMS records for audit agreement and discrepancy analysis.

### 4.4 All-Backend Launcher

- **File:** `scripts/run_all_backend_services.sh`
- **Purpose:** Runs all three local backend services together.

**Services launched:**

- Geometry/audit API on `8008`.
- Provisioning workflow API on `8010`.
- NIMS CRUD/admin service on `8011`.

**Typical command:**

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
./scripts/run_all_backend_services.sh
```

**Optional environment variables:**

- `HOST`
- `AUDIT_PORT`
- `PROVISIONING_PORT`
- `NIMS_PORT`
- `PYTHON`
- `NIMS_DB_PATH`
- `LOG_DIR`

---

## 5. Web Applications and Interactive Tools

### 5.1 Full Audit Webapp

- **File:** `app/full_audit_webapp.py`
- **Framework:** Streamlit
- **Purpose:** Browser-based full NAP/PON audit testing with uploaded YOLO models/images.

**Use in thesis:**

- Tests end-to-end audit behavior outside the mobile app.
- Allows controlled experiments with uploaded models and images.
- Supports debugging of the full audit pipeline before mobile integration.

### 5.2 Manual Port Target / Mobile Offset Calibrator

- **File:** `app/manual_port_target_webapp.py`
- **Framework:** Python standard-library HTTP server + browser canvas
- **Default port:** `8765`
- **Purpose:** Manual four-point NAP target calibration and mobile guide-offset tuning.

**Core functions:**

- Load a NAP image locally in the browser.
- Click four side-face points in order: `TR → BR → BL → TL`.
- Select target port via radio buttons.
- Draw mobile-style red arrow and transparent yellow target circle.
- Drag the arrow start point.
- Display the resulting guide offset as port-width/height multipliers.
- Export/copy JSON calibration values.

**Typical command:**

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
python3 app/manual_port_target_webapp.py --host 127.0.0.1 --port 8765
```

**Thesis role:** Supports calibration of mobile guide overlays and demonstrates human-in-the-loop geometric correction.

### 5.3 Crop Labeling App

- **File:** `app/label_crops_app.py`
- **Framework:** Streamlit + streamlit-drawable-canvas
- **Purpose:** Manual crop labeling/review app for port-status datasets.

**Thesis role:** Supports dataset cleaning, label correction, and creation of improved training data for the port-status classifier.

### 5.4 Pose Keypoint Validation Tool

- **File:** `app/validate_pose_keypoints.py`
- **Framework:** Streamlit/CLI-style validation utility
- **Purpose:** Validate and optionally refine NAP side-face four-point localization.

**Thesis role:** Helps verify the first stage of the geometry-aware pipeline: side-face reference-point localization.

### 5.5 NAP Grid / Axes / Overlay Tool

- **File:** `app/nap_grid_axes.py`
- **Purpose:** Core geometry, pose projection, grid/axis reconstruction, overlay, and guidance logic.

**Thesis role:** Central implementation file for converting side-face geometry into ordered 24-port ROI predictions and visual overlays.

### 5.6 Pose and Port Debug App / Notebook

- **Files:**
  - `app/nap_pose_and_ports.py`
  - `app/nap_pose_and_ports_debug.ipynb`
- **Purpose:** Debugging and visual validation of pose, side-face localization, and port layout reconstruction.

### 5.7 Blender Geometry Tools

- **Files:**
  - `app/blender.py`
  - `app/blender_import_json.py`
- **Runtime:** Blender Python (`bpy`, `bmesh`, `mathutils`)
- **Purpose:** NAP 3D geometry construction/import for physical-model visualization.

**Thesis role:** Supports explanation and visualization of the physical NAP geometry underlying the geometry-aware method.

---

## 6. Main Audit and Geometry Pipeline Tools

### 6.1 Full Audit CLI

- **File:** `run_full_audit.py`
- **Purpose:** End-to-end geometry-aware NAP/PON audit from image to overlay/JSON output.

**Observed CLI options:**

- `--image` — input NAP image.
- `--db` — SQLite/NIMS database path.
- `--nap_code` — target NAP container/code.
- `--out` — output annotated image path.
- `--json` — output JSON report path.
- `--pose_model` — four-point localization model.
- `--port_detector_model` — optional/traditional detector model.
- `--cls_model` — port-status classifier model.
- `--calib` — camera calibration file.

**Thesis role:** Primary command-line evidence generator for audit results, overlays, and JSON outputs.

### 6.2 Batch Audit Runner

- **File:** `scripts/run_audit_on_test_set.py`
- **Purpose:** Batch-run `run_full_audit.py` over test images.

**Thesis role:** Produces repeatable end-to-end outputs for review, error analysis, and Chapter 4 evidence.

### 6.3 Geometry vs Traditional Comparison

- **File:** `scripts/compare_geometry_vs_traditional.py`
- **Purpose:** Visual comparison between geometry-aware port reconstruction and traditional detection.

**Thesis role:** Supports baseline comparison between the proposed geometry-aware approach and direct/traditional detection.

### 6.4 Four-Point and Port Status Test

- **File:** `scripts/test_fourpoint_and_port_status.py`
- **Purpose:** CLI test for four-point pose detector and port-status classifier.

### 6.5 Port Guidance Four-Point Test

- **File:** `scripts/test_port_guidance_fourpoint.py`
- **Purpose:** Tests port-guidance geometry using ground-truth four-point labels.

---

## 7. Dataset Generation and Annotation Utilities

### 7.1 YOLO Dataset Preparation

- **File:** `scripts/prepare_v3_yolo_datasets.py`
- **Purpose:** Prepare YOLO datasets from V3 CVAT ZIP exports.
- **Thesis role:** Converts annotation exports into training-ready YOLO datasets.

### 7.2 Image Conversion and CVAT Image Copying

- **Files:**
  - `scripts/convert_images_to_jpg.py`
  - `scripts/copy_cvat_zip_images.py`
  - `scripts/copy_cvat_zip_images_for_traditional_validation_v3.py`
- **Purpose:** Normalize images and stage CVAT ZIP images into dataset folders.

### 7.3 Traditional Detection CVAT Generators

- **Files:**
  - `scripts/generate_traditional_cvat_annotations.py`
  - `scripts/generate_dataset3_traditional_cvat.py`
  - `scripts/generate_dataset3_traditional_polygon_cvat.py`
  - `scripts/generate_dataset3_traditional_roi_boxes_cvat.py`
  - `scripts/generate_dataset3_traditional_roi_boxes_2d_cvat.py`
  - `scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py`
  - `scripts/create_traditional_validation_dataset_from_four_point_zip.py`
  - `scripts/create_traditional_validation_dataset_v3.py`
- **Purpose:** Generate CVAT-compatible annotations for traditional/direct detection and audit ROI validation datasets.

**Thesis role:** Provides baseline/traditional detection datasets and validation artifacts.

### 7.4 Port-Status Crop Dataset Builders

- **Files:**
  - `scripts/build_port_status_crops_v2.py`
  - `scripts/create_port_status_crops_from_audit_roi_polygons.py`
  - `scripts/build_balanced_port_status_dataset.py`
  - `scripts/build_gt_plus_predicted_geometry_status_dataset.py`
  - `scripts/build_feedback_loop_dataset.py`
  - `scripts/build_feedback_loop_1000_500_500_lowered_vwd.py`
  - `scripts/build_dataset5_two_stage_port_status.py`
- **Purpose:** Create classification crop datasets from geometry-derived ROIs, ground-truth polygons, predicted geometry, and feedback-loop data.

**Thesis role:** Supports classifier training for `occupied`, `vacant_with_dustcap`, and `vacant_without_dustcap` port-status recognition.

### 7.5 Validation Label and Pipeline Regeneration Tools

- **Files:**
  - `scripts/create_port_status_validation_labels.py`
  - `scripts/execute_regenerated_status_pipeline.py`
  - `app/prepare_blur_filtered_dataset.py`
- **Purpose:** Generate validation labels, rebuild status pipeline outputs, and filter image datasets based on blur/quality.

---

## 8. Training and Model Evaluation Utilities

### 8.1 Four-Point Pose / Traditional Model Training

- **File:** `scripts/train_validate_compare_v3_models.py`
- **Purpose:** Train and validate V3 four-point pose and traditional detection models.

### 8.2 Port-Status Classifier Training

- **Files:**
  - `scripts/train_balanced_port_status_cls.py`
  - `scripts/train_dataset5_two_stage_cls.py`
  - `scripts/safe_resume_port_status_training.sh`
- **Purpose:** Train/resume YOLO classification models for NAP port status.

### 8.3 Evaluation and Smoke Testing

- **Files:**
  - `scripts/evaluate_dataset5_two_stage_pipeline.py`
  - `scripts/predict_single_port_status.py`
  - `scripts/test_fourpoint_and_port_status.py`
- **Purpose:** Evaluate classifier pipelines and test single-image/single-crop predictions.

---

## 9. Networking, Mobile Connectivity, and Tunneling Utilities

### 9.1 Android USB Reverse Bridge

- **File:** `scripts/mobile_api_usb_bridge.sh`
- **Purpose:** Creates an `adb reverse` tunnel so a USB-connected Android phone can access the local geometry API.

**Typical app URL after bridge:**

```text
http://127.0.0.1:8008
```

### 9.2 Windows/WSL Mobile API Network Fix

- **File:** `scripts/fix_mobile_api_windows_network.ps1`
- **Purpose:** Windows PowerShell helper for portproxy/firewall setup so a phone can reach a WSL-hosted API through the Windows LAN IP.

### 9.3 Cloudflared Tunnel Launcher

- **File:** `scripts/start_cloudflared_tmux_tunnels.sh`
- **Purpose:** Starts cloudflared quick tunnels in tmux for ports `8008`, `8010`, and `8011`.

**Thesis role:** Supports remote/phone testing when LAN/WSL networking is difficult.

---

## 10. Thesis Writing, Survey, and Documentation Utilities

### 10.1 Chapter 3 DOCX Generator and Updaters

- **Files:**
  - `scripts/create_chapter3_docx.py`
  - `scripts/update_chapter3_known_details.py`
  - `scripts/update_chapter3_known_details_v2.py`
  - `scripts/update_chapter3_baseline_comparison.py`
- **Purpose:** Generate and update methodology/chapter documentation.

### 10.2 Chapter 4 Builder

- **File:** `tools/build_chapter4_with_survey.py`
- **Purpose:** Build Chapter 4 content from experimental artifacts and survey results.

### 10.3 TTF Survey Form Generator

- **File:** `scripts/create_ttf_survey_form_pdf.py`
- **Output:** `docs/TTF_Survey_Form_NAP_Port_Audit_App_v2.pdf`
- **Purpose:** Generate the fillable Task-Technology Fit survey form for mobile app evaluation.

### 10.4 Existing Project Documentation

Important documentation already present in the backend repository includes:

- `docs/GEOMETRY_AWARE_ROI_PIPELINE_LESSONS_LEARNED.md`
- `docs/PORT_ROI_CONSTRUCTION_AND_LABELING.md`
- `docs/RETRAIN_ROI.md`
- `docs/MIGRATION_NOTES_v2_to_v3.md`
- `docs/LABEL_CROPS_APP_GUIDE.md`
- `docs/DATASET6_SINGLE_IMAGE_AND_MOBILE_READINESS.md`
- `docs/FEEDBACK_LOOP_PORT_STATUS_DB_20260708.md`
- `docs/METHODOLOGY_PREDICTED_GEOMETRY_DOMAIN_ADAPTATION.md`
- `docs/METHODOLOGY_WHAT_WORKS_AND_MULTI_TAKE_AUDIT_NOTES_20260708.md`

---

## 11. Dataset and Model Artifacts

### 11.1 Key Dataset Areas

- `dataset/` — canonical source data and quality outputs, including four-point annotation exports and image quality lists.
- `training/` — YOLO pose training data and dataset YAML files.
- `datasets/` — generated classification/detection datasets, feedback-loop datasets, and staged experiments.
- `outputs/` — generated audit, webapp, and experimental outputs.
- `runs/` — YOLO training/validation runs.
- `artifacts/` — archived model/image handoff packages.

### 11.2 Model Types in the Project

- **Four-point pose/localization model** — localizes the NAP side-face reference points.
- **Traditional/direct detector model** — baseline detector for comparison against geometry-aware reconstruction.
- **Port-status classifier model** — classifies cropped/ROI port images into thesis status categories.
- **Two-stage classifier experiments** — experimental classifier workflows for occupancy and dustcap-focused decisions.

---

## 12. Suggested Thesis Appendix Placement

This inventory can be used as:

- **Appendix A:** System Implementation Tools and Software Environment.
- **Appendix B:** Dataset Generation and Annotation Utilities.
- **Appendix C:** Backend API and Mobile Application Components.
- **Appendix D:** Model Training and Evaluation Scripts.

For the main manuscript, avoid listing every script in Chapter 3. Instead, summarize only the functional groups: mobile app, audit API, geometry-aware pipeline, NIMS/provisioning services, dataset preparation utilities, and model training/evaluation tools.

---

## 13. Quick Start Reference

### Start backend services

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
./scripts/run_all_backend_services.sh
```

### Start audit API only

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
python -m uvicorn mobile_audit_api:app --host 0.0.0.0 --port 8008
```

### Run full audit CLI

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
python run_full_audit.py \
  --image data/nap_image/from_this_nap.jpg \
  --db test_nims.db \
  --nap_code "ACC001 LP1 NP1" \
  --out audit.jpg \
  --json audit.json
```

### Start manual calibration webapp

```bash
cd /home/lazypandabear/vscode/v3_thesis_pon_port_identifier
python3 app/manual_port_target_webapp.py --host 127.0.0.1 --port 8765
```

### Run Flutter checks

```bash
cd /home/lazypandabear/vscode/nap_audit_mobile
dart format lib/main.dart test/session_model_test.dart test/widget_test.dart
flutter analyze
flutter test
```

---

## 14. Notes and Limitations

- Some scripts are experimental or historical and should be validated before use in final thesis reporting.
- Generated datasets, outputs, and YOLO runs may be large and are not fully enumerated in this document.
- NIMS/provisioning services are local prototype services for thesis demonstration and should not be described as production OSS/BSS integration unless production integration is actually implemented and validated.
- NIMS agreement should be interpreted as audit agreement/discrepancy analysis, not pure AI accuracy, because mismatches can come from inventory error, image ambiguity, geometry error, or classifier error.
