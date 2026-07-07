#!/usr/bin/env python3
"""Batch-run the full audit pipeline (run_full_audit.main) over every image in
dataset/test, so you can eyeball the end-to-end geometry-aware audit (pose ->
projected ROI grid -> traditional-detector confirmation -> overlay + guidance
image + JSON) without invoking run_full_audit.py once per image by hand.

The dataset/test photos are not tied to any specific NIMS container, so the
--nap_code you pass just selects which 24-row NIMS record the audit compares
against. The AI-vs-NIMS "aligned" column will not be physically meaningful for
these images (it's comparing detector confirmations to an unrelated NAP's
provisioning data) -- what this exercises is the pipeline mechanics: does pose
localization succeed, does the detector confirm ~24 ROIs, does the overlay/
guidance/JSON export work, on every image in the test set.

Usage:
    python scripts/run_audit_on_test_set.py
    python scripts/run_audit_on_test_set.py --nap_code "ACC001 LP1 NP1"
    python scripts/run_audit_on_test_set.py --image dataset/test/20260705_215614.jpg
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import run_full_audit  # noqa: E402

DEFAULT_TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "test")
DEFAULT_DB = os.path.join(PROJECT_ROOT, "test_nims.db")
DEFAULT_CALIB = os.path.join(PROJECT_ROOT, "calibration", "S26ultra20260421_calibration.npz")


def list_test_images(test_dir: str) -> list[str]:
    return sorted(
        os.path.join(test_dir, f) for f in os.listdir(test_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def run_one(image_path: str, db_path: str, nap_code: str, calib_path: str, out_dir: str) -> dict:
    stem = os.path.splitext(os.path.basename(image_path))[0]
    image_out_dir = os.path.join(out_dir, stem)
    os.makedirs(image_out_dir, exist_ok=True)
    out_path = os.path.join(image_out_dir, f"{stem}_audit.jpg")
    json_path = os.path.join(image_out_dir, f"{stem}_audit.json")

    result = {"image": os.path.basename(image_path), "ok": False}
    try:
        run_full_audit.main(
            image_path=image_path,
            db_path=db_path,
            nap_code=nap_code,
            out_path=out_path,
            export_json=json_path,
            calib_path=calib_path,
        )
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        ports = data["ports"]
        status_counts: dict[str, int] = {}
        for p in ports:
            status_counts[p["status"]] = status_counts.get(p["status"], 0) + 1
        result.update({
            "ok": True,
            "audit_image": out_path,
            "audit_json": json_path,
            "num_ports_projected": len(ports),
            "status_counts": status_counts,
            "pose_points_source": data["pose_quality"]["selected_points_source"],
            "pose_needs_review": data["pose_quality"]["selected_metrics"].get("needs_review"),
            "recommended_port_label": data.get("recommended_port_label"),
        })
    except Exception as exc:  # noqa: BLE001 - want every image's failure captured, not a hard stop
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", default=DEFAULT_TEST_DIR)
    ap.add_argument("--image", default=None, help="Run a single image instead of the whole test-dir")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--nap_code", default="ACC001 LP1 NP1")
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    images = [args.image] if args.image else list_test_images(args.test_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {args.test_dir}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(PROJECT_ROOT, "outputs", f"audit_test_run_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[INFO] Running full audit on {len(images)} image(s)")
    print(f"[INFO] DB: {args.db}  nap_code: {args.nap_code!r}  calib: {args.calib}")
    print(f"[INFO] Output dir: {out_dir}\n")

    results = []
    for image_path in images:
        print(f"--- {os.path.basename(image_path)} ---")
        r = run_one(image_path, args.db, args.nap_code, args.calib, out_dir)
        results.append(r)
        if r["ok"]:
            counts = ", ".join(f"{k}={v}" for k, v in sorted(r["status_counts"].items()))
            print(
                f"  OK  projected={r['num_ports_projected']} [{counts}] "
                f"pose_source={r['pose_points_source']} needs_review={r['pose_needs_review']} "
                f"recommended={r['recommended_port_label']}"
            )
        else:
            print(f"  FAIL  {r['error']}")

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    n_ok = sum(1 for r in results if r["ok"])
    print(f"\n[SUMMARY] {n_ok}/{len(results)} audits completed successfully.")
    print(f"[SUMMARY] Per-image outputs + summary.json: {out_dir}")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
