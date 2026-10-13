#!/usr/bin/env python3
"""Streamlit web app for full NAP/PON audit testing with uploaded YOLO models/images.

Launch:
    streamlit run app/full_audit_webapp.py --server.address 0.0.0.0 --server.port 8501
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_full_audit import main as run_full_audit  # noqa: E402

APP_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "full_audit_webapp"
DEFAULT_CLASSIFIER = PROJECT_ROOT / "runs/classify/runs/classify/nap_port_status_cls_feedback_loop_1000_500_500_exact80_20_20260708_041730/weights/best.pt"
DEFAULT_POSE = PROJECT_ROOT / "runs/v3_comparison_20260705_163227/four_point_pose_163227/weights/best.pt"
DEFAULT_PORT_DETECTOR = PROJECT_ROOT / "runs/v3_comparison_20260705_163227/traditional_detection_164916/weights/best.pt"
DEFAULT_CALIBRATION = PROJECT_ROOT / "calibration/S26ultra20260421_calibration.npz"
DEFAULT_DB = PROJECT_ROOT / "test_nims.db"
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def safe_filename(name: str, fallback: str) -> str:
    raw = Path(name or fallback).name
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return stem or fallback


def save_uploaded_file(uploaded: Any, out_dir: Path, fallback: str) -> Path | None:
    if uploaded is None:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / safe_filename(uploaded.name, fallback)
    path.write_bytes(uploaded.getbuffer())
    return path


def resolve_model(label: str, uploaded: Any, path_text: str, out_dir: Path, fallback_name: str) -> Path | None:
    uploaded_path = save_uploaded_file(uploaded, out_dir, fallback_name)
    if uploaded_path is not None:
        return uploaded_path
    text = (path_text or "").strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"{label} path does not exist: {path}")
    return path


def summarize_json(json_path: Path) -> dict[str, Any]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    ports = data.get("ports", [])
    return {
        "image": data.get("image"),
        "nap_code": data.get("nap_code"),
        "recommended_port_label": data.get("recommended_port_label"),
        "status_counts": (data.get("status_summary") or {}).get("status_counts", {}),
        "raw_status_counts": (data.get("status_summary") or {}).get("raw_status_counts", {}),
        "review_required_count": (data.get("status_summary") or {}).get("review_required_count"),
        "port_count": len(ports),
        "models": data.get("models", {}),
        "port_status_classifier_model": (data.get("models") or {}).get("port_status_classifier_model"),
        "pose_score": (((data.get("pose_quality") or {}).get("selected_metrics") or {}).get("score_lower_is_better")),
        "pose_flags": (((data.get("pose_quality") or {}).get("selected_metrics") or {}).get("flags")),
    }


def arrow_safe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert nested/list values to display strings for Streamlit/Arrow tables."""
    safe_rows: list[dict[str, Any]] = []
    for row in rows:
        safe_row: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, (dict, list, tuple)):
                safe_row[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
            else:
                safe_row[key] = value
        safe_rows.append(safe_row)
    return safe_rows


def ports_table(json_path: Path) -> list[dict[str, Any]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for port in data.get("ports", []):
        rows.append(
            {
                "port": port.get("label"),
                "final_status": port.get("status"),
                "raw_status": port.get("raw_status"),
                "confidence": port.get("conf"),
                "review_required": port.get("review_required"),
                "review_reasons": ", ".join(port.get("review_reasons") or []),
                "margin": port.get("top1_top2_margin"),
                "multiscale_agreement": port.get("multiscale_agreement"),
                "nims_status": (port.get("nims") or {}).get("port_status"),
                "compare": (port.get("compare") or {}).get("mismatch_type") or (port.get("compare") or {}).get("aligned_with_nims"),
            }
        )
    return rows


def copy_existing_path(path_text: str, out_dir: Path, fallback: str) -> Path | None:
    text = (path_text or "").strip()
    if not text:
        return None
    src = Path(text).expanduser()
    if not src.is_absolute():
        src = PROJECT_ROOT / src
    if not src.exists():
        raise FileNotFoundError(f"File does not exist: {src}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / safe_filename(src.name, fallback)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst


st.set_page_config(page_title="NAP Full Audit Test", layout="wide")
st.title("NAP/PON Full Audit Web App")
st.caption("Upload a YOLO port-status classifier and one or more full NAP images to run the thesis full-audit pipeline.")

with st.sidebar:
    st.header("Models")
    st.caption("Upload .pt files or use existing paths. The classifier is your newly trained 3-class port-status model.")
    classifier_upload = st.file_uploader("Port-status classifier .pt", type=["pt"], key="classifier")
    classifier_path_text = st.text_input("Classifier path", value=str(DEFAULT_CLASSIFIER.relative_to(PROJECT_ROOT)))

    with st.expander("Optional full-audit model overrides", expanded=False):
        pose_upload = st.file_uploader("Pose/keypoint model .pt", type=["pt"], key="pose")
        pose_path_text = st.text_input("Pose model path", value=str(DEFAULT_POSE.relative_to(PROJECT_ROOT)))
        detector_upload = st.file_uploader("Port detector model .pt", type=["pt"], key="detector")
        detector_path_text = st.text_input("Port detector path", value=str(DEFAULT_PORT_DETECTOR.relative_to(PROJECT_ROOT)))

    st.header("Audit settings")
    nap_code = st.text_input("NAP code for NIMS comparison", value="ACC001 LP1 NP1")
    db_path_text = st.text_input("NIMS SQLite DB path", value=str(DEFAULT_DB.relative_to(PROJECT_ROOT)))
    calib_upload = st.file_uploader("Camera calibration .npz/.yaml/.json", type=["npz", "yaml", "yml", "json", "xml"], key="calib")
    calib_path_text = st.text_input("Calibration path", value=str(DEFAULT_CALIBRATION.relative_to(PROJECT_ROOT)))

    st.header("Decision thresholds")
    st.caption("These are read by run_full_audit.py from environment only if set before process start. Current app uses the repository defaults unless launched with env vars.")

images = st.file_uploader(
    "Upload full NAP image(s)",
    type=[ext.lstrip(".") for ext in sorted(ALLOWED_IMAGE_EXTS)],
    accept_multiple_files=True,
)

run_button = st.button("Run full audit", type="primary", disabled=not images)

if run_button:
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = APP_OUTPUT_ROOT / run_id
    upload_dir = run_dir / "uploads"
    image_dir = upload_dir / "images"
    model_dir = upload_dir / "models"
    result_dir = run_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    try:
        classifier_path = resolve_model("Classifier", classifier_upload, classifier_path_text, model_dir, "classifier.pt")
        pose_path = resolve_model("Pose model", pose_upload, pose_path_text, model_dir, "pose.pt")
        detector_path = resolve_model("Port detector", detector_upload, detector_path_text, model_dir, "port_detector.pt")
        calib_path = save_uploaded_file(calib_upload, upload_dir, "calibration.npz") or copy_existing_path(calib_path_text, upload_dir, "calibration.npz")
        db_path = copy_existing_path(db_path_text, upload_dir, "nims.db")

        if classifier_path is None:
            st.error("Please upload or provide a classifier .pt path.")
            st.stop()
        if db_path is None:
            st.error("Please provide a NIMS SQLite DB path.")
            st.stop()
        if calib_path is None:
            st.error("Please upload or provide a camera calibration file.")
            st.stop()

        st.info(f"Run folder: {run_dir}")
        st.write(
            {
                "classifier": str(classifier_path),
                "pose_model": str(pose_path),
                "port_detector": str(detector_path),
                "calibration": str(calib_path),
                "db": str(db_path),
                "nap_code": nap_code,
            }
        )

        batch_summaries: list[dict[str, Any]] = []
        for idx, uploaded_image in enumerate(images, start=1):
            image_path = save_uploaded_file(uploaded_image, image_dir, f"image_{idx}.jpg")
            if image_path is None:
                continue
            if image_path.suffix.lower() not in ALLOWED_IMAGE_EXTS:
                st.warning(f"Skipping unsupported image: {image_path.name}")
                continue

            stem = image_path.stem
            out_img = result_dir / f"{idx:03d}_{stem}_audit.jpg"
            out_json = result_dir / f"{idx:03d}_{stem}_audit.json"

            st.subheader(f"Audit {idx}: {image_path.name}")
            log_buffer = io.StringIO()
            started = time.time()
            try:
                with st.spinner(f"Running full audit for {image_path.name}..."):
                    with contextlib.redirect_stdout(log_buffer), contextlib.redirect_stderr(log_buffer):
                        run_full_audit(
                            image_path=str(image_path),
                            db_path=str(db_path),
                            nap_code=nap_code,
                            out_path=str(out_img),
                            export_json=str(out_json),
                            calib_path=str(calib_path),
                            cls_model_path=str(classifier_path),
                            pose_model_path=str(pose_path) if pose_path else None,
                            port_detector_model_path=str(detector_path) if detector_path else None,
                        )
                elapsed = time.time() - started
                summary = summarize_json(out_json)
                summary["runtime_sec"] = round(elapsed, 2)
                summary["overlay_path"] = str(out_img)
                summary["json_path"] = str(out_json)
                batch_summaries.append(summary)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Ports", summary["port_count"])
                c2.metric("Review required", summary.get("review_required_count") or 0)
                c3.metric("Recommended port", summary.get("recommended_port_label") or "None")
                c4.metric("Runtime", f"{elapsed:.1f}s")

                st.image(str(out_img), caption="Audit overlay", use_container_width=True)
                st.write("Status counts", summary.get("status_counts"))
                st.write("Raw status counts", summary.get("raw_status_counts"))
                st.dataframe(arrow_safe_rows(ports_table(out_json)), use_container_width=True)

                with out_json.open("rb") as f:
                    st.download_button("Download audit JSON", f, file_name=out_json.name, mime="application/json")
                with out_img.open("rb") as f:
                    st.download_button("Download audit overlay JPG", f, file_name=out_img.name, mime="image/jpeg")

                with st.expander("Pipeline log"):
                    st.code(log_buffer.getvalue() or "No log output.")
            except Exception as exc:
                st.error(f"Audit failed for {image_path.name}: {exc}")
                with st.expander("Failure details", expanded=True):
                    st.code(log_buffer.getvalue() + "\n" + traceback.format_exc())

        if batch_summaries:
            summary_path = run_dir / "batch_summary.json"
            summary_path.write_text(json.dumps(batch_summaries, indent=2), encoding="utf-8")
            st.success(f"Completed {len(batch_summaries)} audit(s).")
            st.subheader("Batch summary")
            st.dataframe(arrow_safe_rows(batch_summaries), use_container_width=True)
            with summary_path.open("rb") as f:
                st.download_button("Download batch summary JSON", f, file_name=summary_path.name, mime="application/json")
        else:
            st.warning("No audits completed successfully.")

    except Exception as exc:
        st.error(str(exc))
        st.code(traceback.format_exc())
else:
    st.info("Choose the classifier model and upload one or more full NAP images, then click **Run full audit**.")
    st.markdown(
        f"""
        **Default classifier path**  
        `{DEFAULT_CLASSIFIER}`

        **Important:** Use full NAP images for this audit page. Port-crop images should be tested with `scripts/predict_single_port_status.py` instead.
        """
    )
