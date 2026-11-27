# Graph Report - v3_thesis_pon_port_identifier  (2026-11-21)

## Corpus Check
- Large corpus: 1063 files · ~158,244 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 1116 nodes · 3035 edges · 57 communities (47 shown, 10 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 123 edges (avg confidence: 0.87)
- Token cost: 296,886 input · 0 output

## Community Hubs (Navigation)
- Provisioning & NIMS Services
- Crop Labeling App
- Backend Runtime Config
- Model Archive & Dataset QA
- NAP Grid Axes Geometry
- Feedback-Loop Dataset Method
- Chapter 3 DOCX Builder
- Full Audit Pipeline
- Balanced Dataset Builder
- Pose & Port Array Tools
- Pose Keypoint Validation
- Traditional Validation CVAT
- Dataset5 Builder
- Dataset3 ROI Box Generator
- TTF Survey PDF Builder
- v2 ROI Classifier Lineage
- Dataset3 Audit ROI Polygons
- Dataset3 Polygon CVAT
- Blender NAP Import
- Classifier Experiment Reports
- Chapter 4 Results & RQs
- Port Config & Status Maps
- Dataset3 Traditional CVAT
- v3 Model Comparison Training
- Tools & Webapps Inventory
- Detector-Anchored ROI Refinement
- Inference Animation
- Four-Point Corner Conversion
- Manual Target HTTP Handler
- Traditional CVAT Annotations
- Blender NAP Model
- CVAT Copy & Classifier Training
- Local Backend Service Stack
- Reference Point Clicking
- Two-Stage & Mobile Readiness
- ROI Pipeline Bug Lessons
- Geometry vs Traditional Compare
- Blur-Filter Dataset Prep
- Lowered-VWD Dataset Builder
- Traditional Val Dataset v3
- Dataset5 Two-Stage Eval
- Manual Port Target Webapp
- HEIC Image Conversion
- Status Validation Labels
- Side-Face Click Collector
- TTF Survey Framework
- Predicted-Geometry Adaptation
- Dataset5 Classifier Training
- WSL Network Setup
- Cloudflared Tunnels
- USB Bridge Script
- Safe-Resume Training Script
- Guidance Arrow Config
- Rejected Train Images
- Rejected Val Images
- Starlette Backend Note
- Streamlit Dev Tooling

## God Nodes (most connected - your core abstractions)
1. `Project Tools and Webapps Inventory` - 55 edges
2. `overlay_ports_from_side()` - 48 edges
3. `main()` - 37 edges
4. `main()` - 28 edges
5. `CameraIntrinsics` - 26 edges
6. `main()` - 25 edges
7. `connect()` - 22 edges
8. `Port ROI Construction and Labeling` - 20 edges
9. `geometry_metrics()` - 19 edges
10. `normalize_container()` - 19 edges

## Surprising Connections (you probably didn't know these)
- `Technology Acceptance Model (TAM: PEOU, PU, Attitude, Behavioral Intention)` --semantically_similar_to--> `Task-Technology Fit (TTF) Framework`  [INFERRED] [semantically similar]
  deliverables/chapter4_results_and_discussion_with_survey_20260623.md → docs/TTF_Survey_Form_NAP_Port_Audit_App_v2.pdf
- `attrs_from_port_id()` --conceptually_related_to--> `Bug 2: Formula-Derived Column/Splitter`  [AMBIGUOUS]
  scripts/generate_dataset3_traditional_audit_roi_polygons_cvat.py → docs/GEOMETRY_AWARE_ROI_PIPELINE_LESSONS_LEARNED.md
- `Port label (splitter NP1-3, P1-8, status)` --semantically_similar_to--> `Port Status Classes (occupied / vacant_with_dustcap / vacant_without_dustcap)`  [INFERRED] [semantically similar]
  training/labels.yaml → README.md
- `overlay_ports_from_side()` --implements--> `Physical NAP Tray Model (24 ports, 2x12)`  [EXTRACTED]
  app/nap_grid_axes.py → docs/PORT_ROI_CONSTRUCTION_AND_LABELING.md
- `Geometry-Aware ROI Pipeline Lessons Learned` --references--> `overlay_ports_from_side()`  [EXTRACTED]
  docs/GEOMETRY_AWARE_ROI_PIPELINE_LESSONS_LEARNED.md → app/nap_grid_axes.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Port-status crop dataset evolution (Dataset3.1 -> 4 -> 5 -> 6)** — datasets_port_status_dataset3_1_crops_20260705_222832_readme_dataset3_1_crops, datasets_port_status_dataset4_multiscale_context_review_20260707_readme_dataset4_multiscale_context, datasets_dataset5_two_stage_port_status_20260708_readme_dataset5_occupancy_cls, datasets_dataset5_two_stage_port_status_20260708_readme_dataset5_vacant_dustcap_cls, datasets_dataset6_dustcap_focused_highres_20260708_readme_dataset6_vacant_dustcap_highres_cls [INFERRED 0.85]
- **Feedback-loop label-cleaning dataset chain** — datasets_feedback_loop_port_status_db_20260708_readme_feedback_loop_db, datasets_feedback_loop_port_status_db_1000_500_500_lowered_vwd_20260708_readme_lowered_vwd_dataset, datasets_feedback_loop_port_status_db_1000_500_500_exact_80_20_20260708_readme_exact_80_20_dataset, artifacts_model_image_archive_20260708_051428_cst_readme_feedback_loop_exact80_20_active_classifier, datasets_feedback_loop_port_status_db_20260708_readme_teacher_confidence_filtering [EXTRACTED 1.00]
- **Blur-filter image quality QA for pose retraining** — dataset_batch_status_blur_filter_batch_run, dataset_quality_accepted_images_train_accepted_train_manifest, dataset_quality_accepted_images_val_accepted_val_manifest, dataset_quality_rejected_images_train_rejected_train_manifest, dataset_quality_rejected_images_val_rejected_val_manifest, training_nap_side_face_pose_blur_filtered_blur_filtered_pose_dataset_config [INFERRED 0.85]
- **Silent Geometry Pipeline Bugs** — docs_geometry_aware_roi_pipeline_lessons_learned_bug1_status_cycling, docs_geometry_aware_roi_pipeline_lessons_learned_bug2_formula_column, docs_geometry_aware_roi_pipeline_lessons_learned_bug3_corner_order, docs_geometry_aware_roi_pipeline_lessons_learned_bug4_double_undistortion, docs_geometry_aware_roi_pipeline_lessons_learned_clean_run_not_correct [EXTRACTED 1.00]
- **overlay_ports_from_side ROI Algorithm** — app_nap_grid_axes_overlay_ports_from_side, app_nap_grid_axes_side_plane_corners_mm, app_nap_grid_axes_solve_pnp, app_nap_grid_axes_labels_right_then_left_by_8, app_nap_grid_axes_fic_aligned_roi, app_nap_grid_axes_roi_axis_from_side_points_at_fraction, app_nap_grid_axes_choose_z_ext_sign, app_nap_grid_axes_rotated_roi_crop [EXTRACTED 1.00]
- **Local Backend Service Stack** — mobile_audit_api, services_provisioning_service_app, services_nims_service_app, scripts_run_all_backend_services, nap_audit_mobile_app [EXTRACTED 1.00]
- **Port-Status Classifier Experiment Lineage** — docs_port_status_classifier_v2___validation_v3_performance_report_port_status_classifier_v2, docs_port_status_classifier_v2___validation_v3_performance_report_nap_port_status_cls_dataset3_2_s26calib, docs_port_status_classifier_dataset4_multiscale_context_validation_nap_port_status_cls_dataset4_multiscale_context_200ep, docs_port_status_classifier_feedbackloop_1000_500_500_exact80_20_training_validation_nap_port_status_cls_feedback_loop_1000_500_500_exact80_20, deliverables_chapter4_results_and_discussion_with_survey_20260623_augmented_balanced_classifier [INFERRED 0.85]
- **Local Backend Microservice Stack (8008/8010/8011)** — docs_project_tools_and_webapps_mobile_audit_api, docs_project_tools_and_webapps_provisioning_service, docs_project_tools_and_webapps_nims_service, docs_project_tools_and_webapps_nims_db, docs_project_tools_and_webapps_run_all_backend_services [EXTRACTED 1.00]
- **Thesis User Evaluation Instruments (TAM and TTF)** — docs_ttf_survey_form_nap_port_audit_app_v2, docs_ttf_survey_form_nap_port_audit_app_v2_task_technology_fit_framework, deliverables_chapter4_results_and_discussion_with_survey_20260623_technology_acceptance_model, deliverables_chapter4_results_and_discussion_with_survey_20260623_rq4_tam_user_acceptance [INFERRED 0.75]

## Communities (57 total, 10 thin omitted)

### Community 0 - "Provisioning & NIMS Services"
Cohesion: 0.06
Nodes (50): _complete_validated_provisioning(), NAP_CLS_MODEL, NAP_PORT_DETECT_MODEL, NAP_POSE_MODEL, NIMS_DB_PATH, require_port_free(), run_all_backend_services.sh script, start_service() (+42 more)

### Community 1 - "Crop Labeling App"
Cohesion: 0.05
Nodes (47): main(), assign(), build_cvat_annotations(), build_import_lookup(), cvat_canvas_stroke_points(), cvat_count_statuses(), cvat_draw_overlay(), cvat_get_attr() (+39 more)

### Community 2 - "Backend Runtime Config"
Cohesion: 0.07
Nodes (30): load_config(), save_config(), update_config(), arrow_safe_rows(), copy_existing_path(), ports_table(), resolve_model(), safe_filename() (+22 more)

### Community 3 - "Model Archive & Dataset QA"
Cohesion: 0.06
Nodes (47): ACTIVE Classifier nap_port_status_cls_feedback_loop_1000_500_500_exact80_20 (top1 0.9825), Model and Training Image Archive 20260708, NAP Port Geometry Config (port size/gaps in mm), ROI Sizing Config (width/height to port-height ratio), Blur-Filter QA Batch Run Log (123 train images), Blur-Filter Accepted Train Images (123), Blur-Filter Accepted Val Images (30), Dataset5 Stage2 Eval All Port-Face Crops (+39 more)

### Community 4 - "NAP Grid Axes Geometry"
Cohesion: 0.10
Nodes (27): adjust_rvec_local_axes(), _axis_angle_rotation_matrix(), choose_z_ext_sign(), detect_side_points(), draw_guidance_arrow(), export_port_crops(), fic_aligned_roi(), labels_right_then_left_by_8() (+19 more)

### Community 5 - "Feedback-Loop Dataset Method"
Cohesion: 0.09
Nodes (33): Feedback-Loop Port Status DB, Feedback-Loop Cleaned Dataset, nap_port_status_feedback_loop_db_20260708 Model, Dataset3 port_status_dataset3_3_valV3, Teacher Classifier (balanced_3000_safe_resume), Predicted-Geometry Domain Adaptation Methodology, Detector-Anchored Grid Refinement, Dataset3.4 GT + Predicted Geometry (+25 more)

### Community 6 - "Chapter 3 DOCX Builder"
Cohesion: 0.09
Nodes (16): add_table(), set_cell_shading(), set_cell_text(), format_run(), insert_after(), set_body_para(), set_lead_para(), format_run() (+8 more)

### Community 7 - "Full Audit Pipeline"
Cohesion: 0.09
Nodes (22): apply_geometry_overrides(), build_side_panel(), build_target_panel_order(), _center_inside_xyxy(), _classification_result_from_probs(), classify_ports_multiscale_batched(), compare_ai_vs_nims(), _iou_xyxy() (+14 more)

### Community 8 - "Balanced Dataset Builder"
Cohesion: 0.13
Nodes (23): build_dataset(), collect_sources(), color_noise(), geometric(), imread_rgb(), main(), make_augmented(), mixup_or_cutmix() (+15 more)

### Community 9 - "Pose & Port Array Tools"
Cohesion: 0.10
Nodes (17): build_port_array_units(), CameraIntrinsics, click_points_scaled(), distance_between_points(), draw_arrangement_two_col_3x8(), draw_cubes(), draw_uv_grid_distorted(), estimate_pose_from_port() (+9 more)

### Community 10 - "Pose Keypoint Validation"
Cohesion: 0.14
Nodes (15): CameraIntrinsics, undistort(), _angle_deg(), _angle_diff_deg(), _dist(), draw_debug(), geometry_metrics(), _is_convex_quad() (+7 more)

### Community 11 - "Traditional Validation CVAT"
Cohesion: 0.18
Nodes (16): load_cvat_annotations_from_path(), add_port_shapes(), add_text(), attrs_for_port(), bilinear(), build_cvat_root(), create_import_zip(), format_points() (+8 more)

### Community 12 - "Dataset5 Builder"
Cohesion: 0.15
Nodes (16): build_dataset(), main(), parse_roi_poly(), parse_scale_factors(), resolve_path(), rotated_roi_crop(), safe_name(), scale_roi_poly() (+8 more)

### Community 13 - "Dataset3 ROI Box Generator"
Cohesion: 0.17
Nodes (21): add(), add_text(), attrs_for_rel(), build_root(), dot(), draw_overlay(), interp(), load_status() (+13 more)

### Community 15 - "v2 ROI Classifier Lineage"
Cohesion: 0.15
Nodes (18): Four-Point Pose Model, v3 Curated Copy of v2, Physical NAP Tray Model (24 ports, 2x12), ROI V2 Classifier Retraining, build_status_dataset_balanced.py, nap_port_status_cls_roi_v2 Classifier, status_dataset (balanced), V2 Setup Guide (+10 more)

### Community 16 - "Dataset3 Audit ROI Polygons"
Cohesion: 0.18
Nodes (12): attrs_from_port_id(), build_polygon_root(), draw_overlay(), fallback_status_for_relative(), load_status_by_image_from_zip(), main(), polygon_points_text(), add_text() (+4 more)

### Community 17 - "Dataset3 Polygon CVAT"
Cohesion: 0.20
Nodes (14): add_text(), attrs_for_relative(), bilinear(), build_cvat_root(), draw_overlay(), format_points(), load_threeclass_status_map(), load_xlsx_cells() (+6 more)

### Community 18 - "Blender NAP Import"
Cohesion: 0.21
Nodes (7): main(), list_test_images(), main(), run_one(), ensure_dims(), main(), write_yolo_pose_label()

### Community 19 - "Classifier Experiment Reports"
Cohesion: 0.15
Nodes (18): Augmented/Balanced Port-Status Classifier (nap_port_status_cls_augmented_remote_e150), nap_port_status_cls_augmented_remote_e150_20260621 model/metrics, Port-Status Classifier Dataset4 Multiscale Context Validation Performance Report (duplicate), Port-Status Classifier Dataset4 Multiscale Context Validation Report, Dataset4 Multi-Scale/Context Crops (T01-T12, 3 scales per port), Dustcap Boundary Confusion (vacant_with vs vacant_without dustcap), Dataset4 Multiscale Context Classifier (YOLOv8n-cls, 78.01% top-1), Occupancy-Only Evaluation (occupied vs vacant merged) (+10 more)

### Community 20 - "Chapter 4 Results & RQs"
Cohesion: 0.16
Nodes (16): Chapter 4 Results and Discussion with Survey, Blur-Filtered Pose Dataset, Regenerated Processing Pipeline (123 images, 2952 crops), RQ1: NAP Reference Point Localization (pose P 99.80%, R 100%, mAP50-95 99.50%), RQ2: Port-Array Inference and Status Classification (augmented/balanced classifier 98.57% top-1), RQ3: Inventory Matching and Audit Agreement (66.67% current vs 83.33% legacy), RQ4: TAM User Acceptance (overall weighted mean 4.44, Very High Acceptance, n=9), Chapter 4 Source Artifacts Used (+8 more)

### Community 21 - "Port Config & Status Maps"
Cohesion: 0.22
Nodes (13): NAP Port Configuration T01-T12 Workbook, attrs_for_relative(), draw_overlay(), fallback_status_for_relative(), _load_full_status_matrix(), load_port_config(), load_status_map(), _load_threeclass_status_matrix() (+5 more)

### Community 22 - "Dataset3 Traditional CVAT"
Cohesion: 0.21
Nodes (12): add_text(), attrs_for_relative(), build_cvat_root(), count_valid_cvat_boxes(), iter_side_face_candidates(), load_threeclass_status_map(), load_xlsx_cells(), main() (+4 more)

### Community 23 - "v3 Model Comparison Training"
Cohesion: 0.27
Nodes (11): coerce_num(), flatten_metrics(), fmt(), json_safe(), main(), metric_get(), read_last_results_csv(), run_cmd() (+3 more)

### Community 24 - "Tools & Webapps Inventory"
Cohesion: 0.18
Nodes (15): Project Tools and Webapps Inventory, Android USB Reverse Bridge, Cloudflared Quick Tunnels, Geometry vs Traditional Comparison (scripts/compare_geometry_vs_traditional.py), CVAT Annotation Tool, Four-Point Pose/Localization Model, Full Audit Webapp (Streamlit, app/full_audit_webapp.py), Geometry-Aware Mobile Audit API (+7 more)

### Community 25 - "Detector-Anchored ROI Refinement"
Cohesion: 0.15
Nodes (7): clamp_bbox(), classify_crops_batched(), draw_port_overlay(), refine_ports_with_detections(), _safe_rotated_or_bbox_crop(), predicted_geometry_crops(), process_image()

### Community 26 - "Inference Animation"
Cohesion: 0.29
Nodes (12): add_frame(), base_frame(), draw_boxes_on_image(), draw_legend(), draw_side_panel(), ease(), fit_image(), main() (+4 more)

### Community 27 - "Four-Point Corner Conversion"
Cohesion: 0.20
Nodes (6): convert_cvat_face_to_audit_order(), parse_points(), undistort_points_for_overlay(), load_annotations(), main(), read_image_from_zip()

### Community 28 - "Manual Target HTTP Handler"
Cohesion: 0.21
Nodes (5): api_defaults(), api_set_image(), _decode_data_url(), _encode_jpeg_b64(), Handler

### Community 29 - "Traditional CVAT Annotations"
Cohesion: 0.29
Nodes (9): add_text(), build_cvat_root(), load_side_points_from_yolo_pose(), load_status_labels(), main(), maybe_undistort_points(), numeric_key(), port_attributes() (+1 more)

### Community 30 - "Blender NAP Model"
Cohesion: 0.26
Nodes (7): add_cuboid(), add_text(), build_nap_array(), get_or_make_mat(), _labels_from_indices(), make_fic(), make_port()

### Community 31 - "CVAT Copy & Classifier Training"
Cohesion: 0.19
Nodes (5): is_image_member(), main(), parse_args(), count_images(), main()

### Community 32 - "Local Backend Service Stack"
Cohesion: 0.31
Nodes (12): Geometry-Aware Mobile Audit API (mobile_audit_api.py, port 8008), NAP Audit Mobile App (Flutter, lib/main.dart), Shared NIMS DB Helper (services/shared/nims_db.py), NIMS CRUD/Admin API (services/nims_service/app.py, port 8011), Provisioning Job-Order API (services/provisioning_service/app.py, port 8010), All-Backend Launcher (scripts/run_all_backend_services.sh), Starlette / Uvicorn, PON/NAP Thesis Microservices README (+4 more)

### Community 33 - "Reference Point Clicking"
Cohesion: 0.21
Nodes (4): main(), main(), resolve_path(), main()

### Community 34 - "Two-Stage & Mobile Readiness"
Cohesion: 0.26
Nodes (9): Dataset6 Single-Image and Mobile Readiness, Dataset5 Two-Stage Dataset, Dataset6 Dustcap-Focused High-Res Dataset, Mobile App Readiness Checklist, What Works and Multi-Take Audit Notes, Balanced Feedback-Loop 1000/500/500 Dataset, Human-in-the-Loop Assistive Audit, Review Reduction Rate Metric (+1 more)

### Community 35 - "ROI Pipeline Bug Lessons"
Cohesion: 0.20
Nodes (9): Geometry-Aware ROI Pipeline Lessons Learned, Bug 1: 3-Config Mod-3 Status Cycling, Bug 2: Formula-Derived Column/Splitter, Bug 4: Double Undistortion, CORRECTEDSTATUS_20260705 Output Package, Migration Notes v2 to v3, Absolute Symlink Repointing, calibration/ Folder (+1 more)

### Community 36 - "Geometry vs Traditional Compare"
Cohesion: 0.29
Nodes (7): detect_ports(), predict_side_points(), add_title_bar(), draw_traditional_detections(), main(), pad_to_h(), pick_random_image()

### Community 37 - "Blur-Filter Dataset Prep"
Cohesion: 0.35
Nodes (7): focus_metrics(), ImageQuality, iter_images(), main(), percentile(), read_gray(), safe_link_or_copy()

### Community 38 - "Lowered-VWD Dataset Builder"
Cohesion: 0.36
Nodes (8): choose_val_sources(), conf(), main(), read_rows(), safe_link_or_copy(), select_rows(), sort_key(), write_csv()

### Community 39 - "Traditional Val Dataset v3"
Cohesion: 0.35
Nodes (5): copy_tree_files(), count_xml_shapes(), main(), resolve_path(), main()

### Community 40 - "Dataset5 Two-Stage Eval"
Cohesion: 0.35
Nodes (6): image_path_from_row(), key(), main(), probs_for_rows(), read_manifest(), resolve()

### Community 41 - "Manual Port Target Webapp"
Cohesion: 0.22
Nodes (3): api_project(), main(), _pin_geometry_to_clicked_edge()

### Community 42 - "HEIC Image Conversion"
Cohesion: 0.36
Nodes (5): convert_one(), iter_images(), main(), unique_output_path(), write_csv()

### Community 43 - "Status Validation Labels"
Cohesion: 0.36
Nodes (6): image_size(), iter_images(), main(), splitter_for_relative_port(), status_for_relative_port(), write_csv()

### Community 45 - "TTF Survey Framework"
Cohesion: 0.43
Nodes (8): TTF Survey Form Generator (scripts/create_ttf_survey_form_pdf.py), Task-Technology Fit (TTF) Survey Form - NAP/PON Port Audit Application, TTF Section 4: Performance Impact (PI1-PI4), TTF Section 1: Task Characteristics (TC1-TC4), TTF Section 3: Fit (FIT1-FIT4), Task-Technology Fit (TTF) Framework, TTF Section 2: Technology Characteristics (TEC1-TEC5), TTF Section 5: Willingness to Use incl. human-in-the-loop (U1-U2)

### Community 46 - "Predicted-Geometry Adaptation"
Cohesion: 0.29
Nodes (4): Live Inference Geometry Path (pose 4-point -> sub-pixel refinement -> PnP -> detector-anchored grid -> rotated ROI crop), METHODOLOGY_PREDICTED_GEOMETRY_DOMAIN_ADAPTATION.md, GT + Predicted Geometry Status Dataset Builder (scripts/build_gt_plus_predicted_geometry_status_dataset.py), NAP Grid/Axes/Overlay Core Geometry (app/nap_grid_axes.py)

### Community 47 - "Dataset5 Classifier Training"
Cohesion: 0.43
Nodes (3): count_images(), main(), summarize_results_csv()

### Community 49 - "Cloudflared Tunnels"
Cohesion: 0.67
Nodes (3): extract_url(), start_cloudflared_tmux_tunnels.sh script, URLS

## Ambiguous Edges - Review These
- `attrs_from_port_id()` → `Bug 2: Formula-Derived Column/Splitter`  [AMBIGUOUS]
  docs/PORT_ROI_CONSTRUCTION_AND_LABELING.md · relation: conceptually_related_to
- `build_status_dataset_balanced.py` → `audit_viewer.html`  [AMBIGUOUS]
  docs/SETUP.md · relation: conceptually_related_to

## Knowledge Gaps
- **31 isolated node(s):** `mobile_api_usb_bridge.sh script`, `NIMS_DB_PATH`, `NAP_POSE_MODEL`, `NAP_PORT_DETECT_MODEL`, `NAP_CLS_MODEL` (+26 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 251 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `attrs_from_port_id()` and `Bug 2: Formula-Derived Column/Splitter`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `Project Tools and Webapps Inventory` connect `Tools & Webapps Inventory` to `Provisioning & NIMS Services`, `Crop Labeling App`, `Backend Runtime Config`, `NAP Grid Axes Geometry`, `Feedback-Loop Dataset Method`, `Full Audit Pipeline`, `Pose Keypoint Validation`, `Dataset5 Builder`, `v2 ROI Classifier Lineage`, `Classifier Experiment Reports`, `Chapter 4 Results & RQs`, `Local Backend Service Stack`, `Reference Point Clicking`, `Two-Stage & Mobile Readiness`, `ROI Pipeline Bug Lessons`, `Manual Port Target Webapp`, `TTF Survey Framework`, `Predicted-Geometry Adaptation`, `Dataset5 Classifier Training`, `WSL Network Setup`?**
  _High betweenness centrality (0.140) - this node is a cross-community bridge._
- **What connects `mobile_api_usb_bridge.sh script`, `NIMS_DB_PATH`, `NAP_POSE_MODEL` to the rest of the system?**
  _31 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Provisioning & NIMS Services` be split into smaller, more focused modules?**
  _Cohesion score 0.06386554621848739 - nodes in this community are weakly interconnected._
- **What is the exact relationship between `build_status_dataset_balanced.py` and `audit_viewer.html`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `overlay_ports_from_side()` connect `NAP Grid Axes Geometry` to `Crop Labeling App`, `ROI Pipeline Bug Lessons`, `Geometry vs Traditional Compare`, `Feedback-Loop Dataset Method`, `Full Audit Pipeline`, `Manual Port Target Webapp`, `Pose Keypoint Validation`, `Side-Face Click Collector`, `v2 ROI Classifier Lineage`, `Dataset3 Audit ROI Polygons`, `Port Config & Status Maps`, `Dataset3 Traditional CVAT`, `Detector-Anchored ROI Refinement`, `Four-Point Corner Conversion`, `Traditional CVAT Annotations`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `Crop Labeling App` be split into smaller, more focused modules?**
  _Cohesion score 0.053946053946053944 - nodes in this community are weakly interconnected._