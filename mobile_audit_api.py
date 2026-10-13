#!/usr/bin/env python3
"""Mobile API for the geometry-aware NAP/PON port audit pipeline.

Runs the thesis pipeline for one or more uploaded images and returns per-image
port status predictions plus a base64-encoded annotated audit image that the
Flutter app can render directly.

Start for phone testing on the same Wi-Fi/LAN:
    .venv/bin/python -m uvicorn mobile_audit_api:app --host 0.0.0.0 --port 8008
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

import run_full_audit as audit_pipeline
from run_full_audit import main as run_geometry_audit
from app.backend_config import load_config as load_backend_config, update_config as update_backend_config
from services.shared.nims_db import connect, normalize_container, row_to_dict, utc_now

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB = PROJECT_ROOT / "test_nims.db"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "mobile_api"
MOBILE_CALIBRATION_ROOT = PROJECT_ROOT / "calibrations" / "mobile"
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
NO_NAP_CONFIDENCE_THRESHOLD_PERCENT = 70.0
MAX_ACCEPTABLE_POSE_SCORE = 45.0
REQUIRED_PORT_COUNT = 24


def _safe_filename(name: str, fallback: str) -> str:
    raw = Path(name or fallback).name
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return stem or fallback


def _safe_calibration_id(value: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", (value or "")).strip("._")


def _calibration_path_for_id(calibration_id: str | None) -> Path | None:
    """Return the solved intrinsic file registered for this phone calibration ID.

    The Flutter app keeps the active profile on-device and sends only the ID and
    camera metadata with audit requests. The backend uses that ID only when an
    operator has already solved/registered the matching .npz/.yaml/.json file in
    calibrations/mobile/<calibration_id>/ or calibrations/mobile/.
    """
    safe_id = _safe_calibration_id(calibration_id)
    if not safe_id:
        return None
    candidates: list[Path] = []
    for ext in (".npz", ".yaml", ".yml", ".json", ".xml"):
        candidates.append(MOBILE_CALIBRATION_ROOT / safe_id / f"intrinsics{ext}")
        candidates.append(MOBILE_CALIBRATION_ROOT / f"{safe_id}{ext}")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _nested_get(data: dict[str, Any], paths: list[list[str]]) -> Any:
    for path in paths:
        current: Any = data
        for key in path:
            if not isinstance(current, dict) or key not in current:
                current = None
                break
            current = current[key]
        if current is not None:
            return current
    return None


def _write_inline_phone_intrinsics(calibration_manifest_json: str, run_dir: Path) -> Path | None:
    """Persist solved phone-owned intrinsics from the active profile as .npz.

    Device-local calibration is the preferred mobile contract: the phone stores
    its active calibration profile and sends it with each audit. When the profile
    includes solved K/distortion values, this API uses them immediately for the
    run. Backend-registered intrinsics remain a fallback for profiles that only
    send a calibration_id and metadata.
    """
    if not calibration_manifest_json:
        return None
    try:
        manifest = json.loads(calibration_manifest_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(manifest, dict):
        return None

    K = _nested_get(
        manifest,
        [
            ["intrinsics", "K"],
            ["intrinsics", "camera_matrix"],
            ["intrinsics", "cameraMatrix"],
            ["cameraIntrinsics", "K"],
            ["cameraIntrinsics", "camera_matrix"],
            ["K"],
            ["camera_matrix"],
        ],
    )
    dist = _nested_get(
        manifest,
        [
            ["intrinsics", "dist"],
            ["intrinsics", "distCoeffs"],
            ["intrinsics", "distortion"],
            ["cameraIntrinsics", "dist"],
            ["cameraIntrinsics", "distCoeffs"],
            ["dist"],
            ["distCoeffs"],
            ["distortion"],
        ],
    )
    if K is None:
        return None

    try:
        K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
        dist_arr = np.asarray(dist if dist is not None else [0, 0, 0, 0, 0], dtype=np.float64).ravel()
    except Exception:
        return None

    width = _nested_get(
        manifest,
        [["intrinsics", "image_width"], ["cameraIntrinsics", "image_width"], ["image_width"]],
    ) or 0
    height = _nested_get(
        manifest,
        [["intrinsics", "image_height"], ["cameraIntrinsics", "image_height"], ["image_height"]],
    ) or 0

    out_path = run_dir / "phone_local_intrinsics.npz"
    np.savez(
        out_path,
        K=K_arr,
        dist=dist_arr,
        image_width=int(width or 0),
        image_height=int(height or 0),
    )
    return out_path


def _parse_port_number(label: str) -> int | None:
    # NP1_P8 -> 8, NP2_P3 -> 11, NP3_P1 -> 17; stable 1..24 physical order.
    match = re.fullmatch(r"NP(\d+)_P(\d+)", label or "")
    if not match:
        return None
    splitter = int(match.group(1))
    port = int(match.group(2))
    return (splitter - 1) * 8 + port


def _extract_selected_pose_metrics(pose_quality: dict[str, Any]) -> dict[str, Any]:
    return (pose_quality or {}).get("selected_metrics") or {}


def _assess_nap_presence(
    *,
    generated_port_count: int,
    average_confidence_percent: float,
    pose_quality: dict[str, Any],
) -> dict[str, Any]:
    """Conservative NAP-present gate for mobile inference.

    Port classifiers can be confidently wrong on out-of-distribution/random
    objects.  Therefore the app must not trust average port confidence unless
    the upstream 4-point NAP side-face localization is geometrically plausible.
    """
    metrics = _extract_selected_pose_metrics(pose_quality)
    pose_score = metrics.get("score_lower_is_better")
    pose_flags = list(metrics.get("flags") or [])
    pose_needs_review = bool(metrics.get("needs_review"))
    if pose_score is not None and float(pose_score) > MAX_ACCEPTABLE_POSE_SCORE:
        pose_needs_review = True
        if "pose_score_above_threshold" not in pose_flags:
            pose_flags.append("pose_score_above_threshold")

    reasons = []
    if generated_port_count != REQUIRED_PORT_COUNT:
        reasons.append(f"expected_{REQUIRED_PORT_COUNT}_ports_but_generated_{generated_port_count}")
    if pose_needs_review:
        reasons.append("nap_side_face_pose_not_reliable")

    low_confidence = average_confidence_percent < NO_NAP_CONFIDENCE_THRESHOLD_PERCENT
    confidence_is_reliable = generated_port_count == REQUIRED_PORT_COUNT and not pose_needs_review
    nap_detected = confidence_is_reliable
    return {
        "nap_detected": nap_detected,
        "no_nap_detected": not nap_detected,
        "confidence_is_reliable": confidence_is_reliable,
        "low_confidence": low_confidence,
        "no_nap_confidence_threshold_percent": NO_NAP_CONFIDENCE_THRESHOLD_PERCENT,
        "average_confidence_percent": round(average_confidence_percent, 2),
        "nap_presence_reasons": reasons,
        "pose_needs_review": pose_needs_review,
        "pose_score": pose_score,
        "pose_flags": pose_flags,
    }


def _no_nap_audit_result(filename: str, elapsed_ms: float, error: str) -> dict[str, Any]:
    return {
        "ok": True,
        "image": filename,
        "runtime_ms": round(elapsed_ms, 2),
        "generated_port_count": 0,
        "status_counts": {},
        "aligned_with_nims": 0,
        "mismatch_with_nims": 0,
        "pose_quality": {},
        "ports": [],
        "overlay_image_base64": None,
        "overlay_image_mime": "image/jpeg",
        "nap_detected": False,
        "no_nap_detected": True,
        "confidence_is_reliable": False,
        "low_confidence": True,
        "no_nap_confidence_threshold_percent": NO_NAP_CONFIDENCE_THRESHOLD_PERCENT,
        "average_confidence_percent": 0.0,
        "nap_presence_reasons": ["pose_model_failed_no_keypoints"],
        "pose_needs_review": True,
        "pose_score": None,
        "pose_flags": ["pose_model_failed_no_keypoints"],
        "warning": "No NAP detected. The model could not localize the NAP side face.",
        "error": error,
    }


def _summarize_audit(json_path: Path, image_path: Path, elapsed_ms: float) -> dict[str, Any]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    ports = []
    counts: dict[str, int] = {}
    aligned = 0
    mismatched = 0

    for p in data.get("ports", []):
        status = p.get("status", "unknown")
        counts[status] = counts.get(status, 0) + 1
        compare = p.get("compare") or {}
        if compare.get("aligned_with_nims") is True:
            aligned += 1
        elif compare.get("aligned_with_nims") is False:
            mismatched += 1
        ports.append(
            {
                "label": p.get("label"),
                "port_number": _parse_port_number(p.get("label")),
                "status": status,
                "confidence": float(p.get("conf", 0.0)),
                "confidence_percent": round(float(p.get("conf", 0.0)) * 100.0, 2),
                "bbox_2d": p.get("bbox_2d"),
                "roi_poly_2d": p.get("roi_poly_2d"),
                "port_center_2d": p.get("port_center_2d"),
                "port_face_pts_2d": p.get("port_face_pts_2d"),
                "guide_arrow_start_2d": p.get("guide_arrow_start_2d"),
                "nims_status": (p.get("nims") or {}).get("port_status"),
                "aligned_with_nims": compare.get("aligned_with_nims"),
                "mismatch_type": compare.get("mismatch_type"),
            }
        )

    ports.sort(key=lambda x: (x.get("port_number") is None, x.get("port_number") or 999))
    generated_port_count = len(ports)
    average_confidence_percent = (
        sum(float(port.get("confidence_percent") or 0.0) for port in ports) / generated_port_count
        if generated_port_count
        else 0.0
    )
    pose_quality = data.get("pose_quality", {})
    presence = _assess_nap_presence(
        generated_port_count=generated_port_count,
        average_confidence_percent=average_confidence_percent,
        pose_quality=pose_quality,
    )
    overlay_base64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    clean_image_base64 = None
    clean_image_path = data.get("clean_image_path")
    if clean_image_path:
        clean_path = Path(clean_image_path)
        if clean_path.exists():
            clean_image_base64 = base64.b64encode(clean_path.read_bytes()).decode("ascii")
    guidance_image_base64 = None
    guidance_image_path = data.get("guidance_image_path")
    if guidance_image_path:
        guidance_path = Path(guidance_image_path)
        if guidance_path.exists():
            guidance_image_base64 = base64.b64encode(guidance_path.read_bytes()).decode("ascii")
    return {
        "ok": True,
        "image": data.get("image"),
        "nap_code": data.get("nap_code"),
        "calibration": data.get("calibration"),
        "runtime_ms": round(elapsed_ms, 2),
        "generated_port_count": generated_port_count,
        "status_counts": counts,
        "aligned_with_nims": aligned,
        "mismatch_with_nims": mismatched,
        "pose_quality": pose_quality,
        "geometry_refinement": data.get("geometry_refinement"),
        "models": data.get("models", {}),
        "guidance_config": data.get("guidance_config"),
        **presence,
        "ports": ports,
        "overlay_image_base64": overlay_base64,
        "overlay_image_mime": "image/jpeg",
        "clean_image_base64": clean_image_base64,
        "guidance_image_base64": guidance_image_base64,
        "recommended_port_label": data.get("recommended_port_label"),
        "server_output_image": str(image_path),
        "server_output_json": str(json_path),
    }


def _audit_pipeline_model_info() -> dict[str, Any]:
    """Expose the exact models loaded by the mobile Audit API.

    This makes the Flutter Settings > Test connection result auditable. It also
    prevents confusion where the web app is using the new classifier but the
    phone is pointed at another/stale Audit API host.
    """
    pose_model = audit_pipeline._resolve_project_path(audit_pipeline.POSE_MODEL)
    port_detector_model = audit_pipeline._resolve_project_path(audit_pipeline.PORT_DETECT_MODEL)
    classifier_model = (
        audit_pipeline._resolve_project_path(audit_pipeline.CLS_MODEL)
        if audit_pipeline.CLS_MODEL
        else None
    )
    return {
        "pose_model": pose_model,
        "pose_model_exists": Path(pose_model).is_file(),
        "port_detector_model": port_detector_model,
        "port_detector_model_exists": Path(port_detector_model).is_file(),
        "port_status_classifier_model": classifier_model,
        "port_status_classifier_model_exists": Path(classifier_model).is_file() if classifier_model else False,
    }


async def health(request: Request) -> JSONResponse:
    model_info = _audit_pipeline_model_info()
    return JSONResponse(
        {
            "ok": True,
            "service": "geometry-aware-nap-audit-api",
            "db_exists": DEFAULT_DB.exists(),
            "output_root": str(OUTPUT_ROOT),
            "models": model_info,
            "port_status_classifier_model": model_info["port_status_classifier_model"],
            "port_status_classifier_model_exists": model_info["port_status_classifier_model_exists"],
        }
    )


def _target_label_from_number(port_number: int) -> str:
    splitter = ((port_number - 1) // 8) + 1
    port = ((port_number - 1) % 8) + 1
    return f"NP{splitter}_P{port}"


def _target_number_from_label(label: str | None) -> int | None:
    return _parse_port_number((label or "").strip().upper())


def _validation_message(*, validated: bool, target_label: str, status: str, confidence: float) -> str:
    if validated:
        return f"VALIDATED: Technician used {target_label}. AI sees the target port as {status} at {confidence:.1f}% confidence."
    return (
        f"NOT VALIDATED: Target {target_label} is {status} at {confidence:.1f}% confidence. "
        f"Confirm the drop cable is installed on {target_label}, then retake the AFTER photo."
    )


def _complete_validated_provisioning(form: Any, nap_code: str, target_label: str) -> dict[str, Any]:
    """Finalize provisioning after AFTER-photo validation passes.

    The mobile flow may carry both requested_port_label and assigned_port_label.
    Only the assigned/target port is activated here; the requested port is never
    updated unless it is also the assigned port.
    """
    job_id = str(form.get("job_id") or "").strip()
    assigned_label = str(form.get("assigned_port_label") or target_label).strip().upper()
    account = str(form.get("subscriber_account_number") or "").strip()
    subscriber_name = str(form.get("subscriber_name") or form.get("client_name") or "").strip() or None
    nap_container = normalize_container(nap_code)
    now = utc_now()

    with connect() as con:
        job = None
        if job_id:
            job = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job is not None:
                nap_container = normalize_container(job["nap_container"] or nap_container)
                assigned_label = str(job["assigned_port_label"] or assigned_label).strip().upper()
                account = account or str(job["subscriber_account_number"] or "").strip()
                subscriber_name = subscriber_name or job["subscriber_name"]
                con.execute(
                    """
                    UPDATE provisioning_jobs
                    SET assigned_port_label = ?, job_status = 'Drop Cable Installed', updated_at = ?
                    WHERE job_id = ?
                    """,
                    (assigned_label, now, job_id),
                )

        con.execute(
            """
            UPDATE nims_ports
            SET port_status = 'ACTIVE',
                account_number = COALESCE(NULLIF(?, ''), account_number),
                client_name = COALESCE(NULLIF(?, ''), client_name),
                updated_at = CURRENT_TIMESTAMP
            WHERE nap_container = ? AND port_label = ?
            """,
            (account, subscriber_name or "", nap_container, assigned_label),
        )
        port = con.execute(
            "SELECT * FROM nims_ports WHERE nap_container = ? AND port_label = ?",
            (nap_container, assigned_label),
        ).fetchone()
        updated_job = None
        if job_id:
            updated_job = con.execute("SELECT * FROM provisioning_jobs WHERE job_id = ?", (job_id,)).fetchone()

    return {
        "job_order_updated": row_to_dict(updated_job) if updated_job is not None else None,
        "nims_port_updated": row_to_dict(port) if port is not None else None,
        "completed_status": "Drop Cable Installed",
        "nims_status": "ACTIVE",
        "updated_assigned_port_label": assigned_label,
    }


async def audit(request: Request) -> JSONResponse:
    form = await request.form()
    nap_code = str(form.get("nap_code") or "ACC001 LP1 NP1").strip()
    db_path = Path(str(form.get("db_path") or DEFAULT_DB)).expanduser()
    # Prefer the new API contract used by the Flutter app, but accept the
    # earlier device_* field names so older builds still bind to the same
    # per-phone calibration profile instead of silently falling back to the
    # shared/default intrinsics.
    calibration_id = _safe_calibration_id(
        str(form.get("calibration_id") or form.get("device_calibration_id") or "")
    )
    calibration_manifest_json = str(
        form.get("calibration_manifest") or form.get("device_calibration_profile") or ""
    ).strip()
    backend_calibration_path = _calibration_path_for_id(calibration_id)
    uploads: list[UploadFile] = []

    for key, value in form.multi_items():
        if isinstance(value, UploadFile):
            uploads.append(value)

    if not uploads:
        return JSONResponse({"ok": False, "error": "No image files uploaded."}, status_code=400)

    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = OUTPUT_ROOT / run_id
    upload_dir = run_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    if calibration_manifest_json:
        try:
            (run_dir / "phone_calibration_manifest.json").write_text(
                json.dumps(json.loads(calibration_manifest_json), indent=2),
                encoding="utf-8",
            )
        except json.JSONDecodeError:
            (run_dir / "phone_calibration_manifest.txt").write_text(
                calibration_manifest_json,
                encoding="utf-8",
            )
    phone_inline_calibration_path = _write_inline_phone_intrinsics(calibration_manifest_json, run_dir)
    calibration_path = phone_inline_calibration_path or backend_calibration_path

    audits: list[dict[str, Any]] = []
    for index, upload in enumerate(uploads, start=1):
        filename = _safe_filename(upload.filename or "", f"image_{index}.jpg")
        ext = Path(filename).suffix.lower() or ".jpg"
        if ext not in ALLOWED_EXTS:
            audits.append({"ok": False, "image": filename, "error": f"Unsupported file type: {ext}"})
            continue

        input_path = upload_dir / f"{index:02d}_{filename}"
        with input_path.open("wb") as f:
            shutil.copyfileobj(upload.file, f)

        out_image = run_dir / f"audit_{index:02d}.jpg"
        out_json = run_dir / f"audit_{index:02d}.json"
        started = time.perf_counter()
        try:
            run_geometry_audit(
                image_path=str(input_path),
                db_path=str(db_path),
                nap_code=nap_code,
                out_path=str(out_image),
                export_json=str(out_json),
                calib_path=str(calibration_path) if calibration_path else None,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            summary = _summarize_audit(out_json, out_image, elapsed_ms)
            summary["phone_calibration"] = {
                "calibration_id": calibration_id or None,
                "phone_local_intrinsics_used": phone_inline_calibration_path is not None,
                "phone_local_intrinsics_path": str(phone_inline_calibration_path) if phone_inline_calibration_path else None,
                "backend_calibration_registered": backend_calibration_path is not None,
                "backend_calibration_path": str(backend_calibration_path) if backend_calibration_path else None,
                "fallback_default_calibration_used": calibration_path is None,
            }
            audits.append(summary)
        except Exception as exc:  # keep processing remaining selected images
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            error_text = str(exc)
            if "no keypoints detected" in error_text.lower() or "pose model failed" in error_text.lower():
                audits.append(_no_nap_audit_result(filename, elapsed_ms, error_text))
                continue
            audits.append(
                {
                    "ok": False,
                    "image": filename,
                    "error": str(exc),
                    "traceback": traceback.format_exc(limit=3),
                }
            )

    ok_count = sum(1 for item in audits if item.get("ok"))
    return JSONResponse(
        {
            "ok": ok_count > 0,
            "run_id": run_id,
            "nap_code": nap_code,
            "phone_calibration": {
                "calibration_id": calibration_id or None,
                "phone_local_intrinsics_used": phone_inline_calibration_path is not None,
                "phone_local_intrinsics_path": str(phone_inline_calibration_path) if phone_inline_calibration_path else None,
                "backend_calibration_registered": backend_calibration_path is not None,
                "backend_calibration_path": str(backend_calibration_path) if backend_calibration_path else None,
                "fallback_default_calibration_used": calibration_path is None,
            },
            "image_count": len(uploads),
            "successful_count": ok_count,
            "failed_count": len(audits) - ok_count,
            "audits": audits,
        }
    )


async def provisioning_validate(request: Request) -> JSONResponse:
    """Dedicated provisioning endpoint for AFTER-photo target-port validation.

    This intentionally does not use the generic /audit contract. The Flutter
    provisioning flow sends the target/assigned port and receives a direct answer
    to the field question: did the technician use the correct port?
    """
    form = await request.form()
    nap_code = str(form.get("nap_code") or "ACC001 LP1 NP1").strip()
    target_number_raw = str(form.get("target_port_number") or "").strip()
    target_label = str(form.get("target_port_label") or "").strip().upper()
    target_port_number = int(target_number_raw) if target_number_raw.isdigit() else None
    if target_port_number is None:
        target_port_number = _target_number_from_label(target_label)
    if target_port_number is None or target_port_number < 1 or target_port_number > REQUIRED_PORT_COUNT:
        return JSONResponse(
            {"ok": False, "error": "target_port_number or target_port_label is required for provisioning validation."},
            status_code=400,
        )
    target_label = target_label or _target_label_from_number(target_port_number)

    db_path = Path(str(form.get("db_path") or DEFAULT_DB)).expanduser()
    calibration_id = _safe_calibration_id(
        str(form.get("calibration_id") or form.get("device_calibration_id") or "")
    )
    calibration_manifest_json = str(
        form.get("calibration_manifest") or form.get("device_calibration_profile") or ""
    ).strip()
    backend_calibration_path = _calibration_path_for_id(calibration_id)

    uploads = [value for _, value in form.multi_items() if isinstance(value, UploadFile)]
    if not uploads:
        return JSONResponse({"ok": False, "error": "No AFTER image file uploaded."}, status_code=400)

    upload = uploads[0]
    filename = _safe_filename(upload.filename or "", "after_image.jpg")
    ext = Path(filename).suffix.lower() or ".jpg"
    if ext not in ALLOWED_EXTS:
        return JSONResponse({"ok": False, "error": f"Unsupported file type: {ext}"}, status_code=400)

    run_id = "provisioning_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = OUTPUT_ROOT / run_id
    upload_dir = run_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    if calibration_manifest_json:
        try:
            (run_dir / "phone_calibration_manifest.json").write_text(
                json.dumps(json.loads(calibration_manifest_json), indent=2),
                encoding="utf-8",
            )
        except json.JSONDecodeError:
            (run_dir / "phone_calibration_manifest.txt").write_text(
                calibration_manifest_json,
                encoding="utf-8",
            )
    phone_inline_calibration_path = _write_inline_phone_intrinsics(calibration_manifest_json, run_dir)
    calibration_path = phone_inline_calibration_path or backend_calibration_path

    input_path = upload_dir / f"after_{filename}"
    with input_path.open("wb") as f:
        shutil.copyfileobj(upload.file, f)

    out_image = run_dir / "provisioning_after_overlay.jpg"
    out_json = run_dir / "provisioning_after_audit.json"
    started = time.perf_counter()
    try:
        run_geometry_audit(
            image_path=str(input_path),
            db_path=str(db_path),
            nap_code=nap_code,
            out_path=str(out_image),
            export_json=str(out_json),
            calib_path=str(calibration_path) if calibration_path else None,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        audit_summary = _summarize_audit(out_json, out_image, elapsed_ms)
        target = next(
            (port for port in audit_summary.get("ports", []) if port.get("port_number") == target_port_number),
            None,
        )
        if target is None:
            return JSONResponse(
                {
                    "ok": False,
                    "run_id": run_id,
                    "error": f"Target port {target_label} was not detected in the AFTER image.",
                    "audit": audit_summary,
                },
                status_code=422,
            )
        status = str(target.get("status") or "unknown").lower()
        confidence = float(target.get("confidence_percent") or 0.0)
        validated = status.startswith("occupied") and confidence > 90.0
        message = _validation_message(
            validated=validated,
            target_label=target_label,
            status=status,
            confidence=confidence,
        )
        workflow_update = None
        result = {
            "ok": True,
            "run_id": run_id,
            "job_id": str(form.get("job_id") or "").strip() or None,
            "nap_code": nap_code,
            "validation_phase": str(form.get("validation_phase") or "after_install"),
            "target_port_number": target_port_number,
            "target_port_label": target_label,
            "assigned_port_label": str(form.get("assigned_port_label") or target_label).strip().upper(),
            "target_status": status,
            "confidence_percent": confidence,
            "validation_threshold_percent": 90.0,
            "validated": validated,
            "message": message,
            "workflow_completed": False,
            "workflow_update": workflow_update,
            "target_port": target,
            "audit": audit_summary,
            "server_after_image": str(input_path),
            "phone_calibration": {
                "calibration_id": calibration_id or None,
                "phone_local_intrinsics_used": phone_inline_calibration_path is not None,
                "phone_local_intrinsics_path": str(phone_inline_calibration_path) if phone_inline_calibration_path else None,
                "backend_calibration_registered": backend_calibration_path is not None,
                "backend_calibration_path": str(backend_calibration_path) if backend_calibration_path else None,
                "fallback_default_calibration_used": calibration_path is None,
            },
        }
        return JSONResponse(result)
    except Exception as exc:
        return JSONResponse(
            {
                "ok": False,
                "run_id": run_id,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=3),
            },
            status_code=500,
        )


async def guidance_config_endpoint(request: Request) -> JSONResponse:
    """GET returns config.yaml; POST deep-merges known keys into it.

    run_full_audit.main() hot-reloads the config per request, so a POST here is
    live for the very next /audit call — no restart needed. The Flutter app
    receives the applied values back in every audit response
    (`guidance_config` + per-port `guide_arrow_start_2d`).
    """
    if request.method == "POST":
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "Body must be a JSON object"}, status_code=400)
        cfg = update_backend_config(body)
        return JSONResponse({"ok": True, "config": cfg, "applies": "next audit request"})
    return JSONResponse({"ok": True, "config": load_backend_config()})


SETTINGS_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NAP Audit Backend Settings</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; font-family: system-ui, sans-serif; background:#030712; color:#f9fafb; }
  header { padding:12px 16px; border-bottom:1px solid #1f2937; background:#020617; }
  h1 { margin:0; font-size:18px; } h2 { font-size:14px; margin:18px 0 8px; color:#facc15; }
  main { max-width:640px; margin:0 auto; padding:16px; }
  .row { display:grid; grid-template-columns:220px 1fr 90px; gap:10px; align-items:center; margin:8px 0; }
  .row label { font-size:13px; color:#d1d5db; }
  .row code { color:#fde68a; font-size:11px; display:block; }
  input[type="range"] { width:100%; accent-color:#facc15; }
  input[type="number"] { width:100%; padding:6px; border-radius:8px; border:1px solid #374151; background:#020617; color:#f9fafb; }
  button { padding:10px 18px; border-radius:8px; border:1px solid #374151; background:#1f2937; color:#f9fafb; cursor:pointer; margin-top:16px; }
  button:hover { background:#374151; }
  .hint { color:#9ca3af; font-size:12px; line-height:1.5; }
  #status { margin-top:10px; font-size:13px; }
  .ok { color:#22c55e; } .bad { color:#f87171; }
</style>
</head>
<body>
<header><h1>NAP Audit Backend Settings — applied live to the next audit request</h1></header>
<main>
  <p class="hint">These values live in <b>config.yaml</b> and are hot-reloaded by the audit pipeline on every request, so saving here changes the mobile app's arrow and geometry immediately — no restarts. Arrow offsets are in multiples of the average projected port-face size (calibrate them visually with <b>app/manual_port_target_webapp.py</b>).</p>
  <div id="fields"></div>
  <button id="save">Save to config.yaml</button>
  <div id="status"></div>
</main>
<script>
const FIELDS = [
  ['guidance','offset_x_ports','Arrow tail X offset','ports-width multiples',-10,10,0.05],
  ['guidance','offset_y_ports','Arrow tail Y offset','ports-height multiples',-10,10,0.05],
  ['geometry','port_ht_mm','Port height','mm',5,15,0.1],
  ['geometry','v_gap_mm','Row gap','mm',0,8,0.1],
  ['geometry','port_len_mm','Port width','mm',8,20,0.1],
  ['geometry','h_gap_mm','Stack gap','mm',0,25,0.1],
  ['geometry','port_depth_mm','Side-face depth','mm',5,20,0.1],
  ['geometry','side_top_margin_mm','Quad top margin','mm',0,5,0.1],
  ['geometry','side_bottom_margin_mm','Quad bottom margin','mm',0,5,0.1],
  ['roi','width_to_port_height_ratio','ROI width ratio','x port height',1,5,0.05],
  ['roi','height_to_port_height_ratio','ROI height ratio','x port height',0.5,3,0.05],
  ['roi','ext_mm','ROI sideways extension','mm',0,60,1],
];
let cfg = {};
function fid(s,k){ return `f_${s}_${k}`; }
function build(){
  document.getElementById('fields').innerHTML = FIELDS.map(([s,k,name,unit,min,max,step]) => {
    const v = (cfg[s]||{})[k];
    return `<div class="row">
      <label>${name} <code>${s}.${k} (${unit})</code></label>
      <input type="range" id="rng_${fid(s,k)}" min="${min}" max="${max}" step="${step}" value="${v}" />
      <input type="number" id="num_${fid(s,k)}" step="${step}" value="${v}" />
    </div>`;
  }).join('');
  for (const [s,k] of FIELDS.map(f=>[f[0],f[1]])) {
    const rng = document.getElementById(`rng_${fid(s,k)}`);
    const num = document.getElementById(`num_${fid(s,k)}`);
    rng.addEventListener('input', () => { num.value = rng.value; });
    num.addEventListener('input', () => { rng.value = num.value; });
  }
}
async function loadCfg(){
  const r = await fetch('/guidance-config'); const d = await r.json();
  cfg = d.config || {}; build();
}
document.getElementById('save').addEventListener('click', async () => {
  const updates = {};
  for (const [s,k] of FIELDS.map(f=>[f[0],f[1]])) {
    const v = Number(document.getElementById(`num_${fid(s,k)}`).value);
    if (!isFinite(v)) continue;
    (updates[s] = updates[s] || {})[k] = v;
  }
  const st = document.getElementById('status');
  try {
    const r = await fetch('/guidance-config', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(updates)});
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'save failed');
    cfg = d.config; build();
    st.innerHTML = '<span class="ok">Saved. Applies to the next audit request (mobile app included).</span>';
  } catch (err) {
    st.innerHTML = `<span class="bad">${err.message}</span>`;
  }
});
loadCfg();
</script>
</body>
</html>
"""


async def settings_page(request: Request) -> Response:
    return Response(SETTINGS_HTML, media_type="text/html; charset=utf-8")


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/audit", audit, methods=["POST"]),
    Route("/provisioning/validate", provisioning_validate, methods=["POST"]),
    Route("/guidance-config", guidance_config_endpoint, methods=["GET", "POST"]),
    Route("/settings", settings_page, methods=["GET"]),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def not_found(request: Request, exc: Exception) -> Response:
    return JSONResponse({"ok": False, "error": "Not found"}, status_code=404)
