# Model and Training Image Archive — 20260708_051428_CST

Purpose: one place to find prior model weights and training/validation artifacts, with the current working classifier clearly marked.

## Current active classifier

- Run: `runs/classify/runs/classify/nap_port_status_cls_feedback_loop_1000_500_500_exact80_20_20260708_041730`
- Weight: `runs/classify/runs/classify/nap_port_status_cls_feedback_loop_1000_500_500_exact80_20_20260708_041730/weights/best.pt`
- Dataset: exact 1000/500/500, exact 80/20 split
- Validation top-1: 0.9825 at epoch 22

## Index

- **OLD/REFERENCE** `runs/classify/dataset5_stage1_occupancy_mildaug_20260708_002133` — top1 `0.9809`, epoch `38`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/dataset5_stage1_occupancy_mildaug_20260708_002133/best.pt`
- **OLD/REFERENCE** `runs/classify/dataset5_stage2_vacant_dustcap_tight_mildaug_20260708_002533` — top1 `0.63831`, epoch `21`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/dataset5_stage2_vacant_dustcap_tight_mildaug_20260708_002533/best.pt`
- **OLD/REFERENCE** `runs/classify/dataset6_stage2_dustcap_highres_448_mildaug_20260708_012557` — top1 `0.63368`, epoch `13`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/dataset6_stage2_dustcap_highres_448_mildaug_20260708_012557/best.pt`
- **OLD/REFERENCE** `runs/classify/nap_port_status_cls_balanced` — top1 `0.83473`, epoch `80`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/nap_port_status_cls_balanced/best.pt`
- **OLD/REFERENCE** `runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843` — top1 `0.98571`, epoch `1`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/nap_port_status_cls_balanced_3000_safe_resume_20260619_142843/best.pt`
- **OLD/REFERENCE** `runs/classify/nap_port_status_cls_blur_filtered_v1` — top1 `0.81772`, epoch `21`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/nap_port_status_cls_blur_filtered_v1/best.pt`
- **OLD/REFERENCE** `runs/classify/runs/classify/nap_port_status_cls_dataset3_1_crops_20260705_222928` — top1 `0.78588`, epoch `34`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/runs/classify/nap_port_status_cls_dataset3_1_crops_20260705_222928/best.pt`
- **OLD/REFERENCE** `runs/classify/runs/classify/nap_port_status_cls_dataset3_2_s26calib_20260706_014101` — top1 `0.90903`, epoch `16`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/runs/classify/nap_port_status_cls_dataset3_2_s26calib_20260706_014101/best.pt`
- **OLD/REFERENCE** `runs/classify/runs/classify/nap_port_status_cls_dataset4_multiscale_context_200ep_20260707_232401` — top1 `0.77971`, epoch `30`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/runs/classify/nap_port_status_cls_dataset4_multiscale_context_200ep_20260707_232401/best.pt`
- **ACTIVE** `runs/classify/runs/classify/nap_port_status_cls_feedback_loop_1000_500_500_exact80_20_20260708_041730` — top1 `0.9825`, epoch `22`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/runs/classify/nap_port_status_cls_feedback_loop_1000_500_500_exact80_20_20260708_041730/best.pt`
- **OLD/REFERENCE** `runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708` — top1 `1`, epoch `3`; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708/best.pt`
- **OLD/REFERENCE** `runs/pose/nap_side_face_pose` — top1 ``, epoch ``; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/pose/nap_side_face_pose/best.pt`
- **OLD/REFERENCE** `runs/pose/nap_side_face_pose_blur_filtered_v1` — top1 ``, epoch ``; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/pose/nap_side_face_pose_blur_filtered_v1/best.pt`
- **OLD/REFERENCE** `runs/pose/nap_side_face_pose_gpu` — top1 ``, epoch ``; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/pose/nap_side_face_pose_gpu/best.pt`
- **OLD/REFERENCE** `runs/v3_comparison_20260705_163227/four_point_pose_163227` — top1 ``, epoch ``; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/v3_comparison_20260705_163227/four_point_pose_163227/best.pt`
- **OLD/REFERENCE** `runs/v3_comparison_20260705_163227/traditional_detection_164916` — top1 ``, epoch ``; archived weight `artifacts/model_image_archive_20260708_051428_CST/models/runs/v3_comparison_20260705_163227/traditional_detection_164916/best.pt`

## Files

- CSV index: `metadata/archive_index.csv`
- Copied model weights: `models/`
- Copied training/validation plots and image artifacts: `training_validation_images/`

Note: copied artifacts are archival references; release code points to the original active best model path, not the archive copy.