#!/usr/bin/env python3
"""Regenerate NAP port crops, manifest, status dataset, and contact sheet.

This script uses the current ROI generator in app/nap_grid_axes.py in-process so
its YOLO pose model is loaded once. It then maps labels from dataset/labels.csv
onto regenerated crops and builds an Ultralytics classification dataset with the
same split/balancing policy used by build_status_dataset_balanced.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2 as cv  # noqa: E402
from app.nap_grid_axes import CameraIntrinsics, export_port_crops, overlay_ports_from_side  # noqa: E402

VALID_CLASSES = {"occupied", "vacant_with_dustcap", "vacant_without_dustcap"}


def normalize_path(value: str) -> Path:
    return PROJECT_ROOT / value.strip().replace("\\", "/")


def load_accepted_images(manifest: Path, fallback_dir: Path) -> list[Path]:
    if manifest.exists():
        images = [PROJECT_ROOT / line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        return sorted({p for p in images if p.exists()})
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(p for p in fallback_dir.iterdir() if p.suffix.lower() in exts)


def load_labels(labels_csv: Path) -> dict[tuple[str, str], str]:
    labels: dict[tuple[str, str], str] = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            image_id = str(row.get("image_id", "")).strip()
            port_id = str(row.get("port_id", "")).strip()
            label = str(row.get("label", "")).strip()
            if image_id and port_id and label:
                labels[(image_id, port_id)] = label
    return labels


def write_contact_sheet(crops_dir: Path, out_path: Path, max_images: int = 96) -> None:
    crops = sorted(crops_dir.glob("*.jpg"))[:max_images]
    if not crops:
        return
    thumb_w, thumb_h = 160, 96
    label_h = 20
    cols = 8
    rows = (len(crops) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, crop_path in enumerate(crops):
        try:
            im = Image.open(crop_path).convert("RGB")
            im.thumbnail((thumb_w, thumb_h))
            x = (idx % cols) * thumb_w + (thumb_w - im.width) // 2
            y = (idx // cols) * (thumb_h + label_h)
            sheet.paste(im, (x, y))
            draw.text(((idx % cols) * thumb_w + 2, y + thumb_h + 2), crop_path.stem[-18:], fill=(0, 0, 0))
        except Exception as exc:
            x = (idx % cols) * thumb_w
            y = (idx // cols) * (thumb_h + label_h)
            draw.text((x + 2, y + 2), f"ERR {crop_path.name}: {exc}", fill=(160, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def build_dataset(rows: list[dict[str, str]], out_root: Path, val_ratio: float, seed: int) -> dict[str, object]:
    random.seed(seed)
    usable: list[tuple[Path, str]] = []
    skipped_invalid = 0
    skipped_missing = 0
    for row in rows:
        label = row["label"].strip()
        crop_path = PROJECT_ROOT / row["crop_path"]
        if label not in VALID_CLASSES:
            skipped_invalid += 1
            continue
        if not crop_path.exists():
            skipped_missing += 1
            continue
        usable.append((crop_path, label))
    if not usable:
        raise RuntimeError("No usable labeled regenerated crops found.")
    random.shuffle(usable)
    n_val = int(len(usable) * val_ratio)
    val_rows = usable[:n_val]
    train_rows = usable[n_val:]
    by_class: dict[str, list[Path]] = defaultdict(list)
    for crop, label in train_rows:
        by_class[label].append(crop)
    min_count = min(len(v) for v in by_class.values())
    balanced_train: list[tuple[Path, str]] = []
    for label, crops in by_class.items():
        sampled = random.sample(crops, min_count)
        balanced_train.extend((crop, label) for crop in sampled)
    if out_root.exists():
        shutil.rmtree(out_root)
    copied = 0
    for split, data in [("train", balanced_train), ("val", val_rows)]:
        for src, label in data:
            dst_dir = out_root / split / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_dir / src.name)
            copied += 1
    return {
        "usable_labeled_samples": len(usable),
        "train_balanced_samples": len(balanced_train),
        "val_samples": len(val_rows),
        "copied_files": copied,
        "skipped_invalid": skipped_invalid,
        "skipped_missing": skipped_missing,
        "train_class_counts": dict(Counter(label for _, label in balanced_train)),
        "val_class_counts": dict(Counter(label for _, label in val_rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--accepted-manifest", default="dataset/quality/accepted_images_train.txt")
    parser.add_argument("--images-dir", default="training/yolo_pose_dataset/images/train")
    parser.add_argument("--labels-csv", default="dataset/labels.csv")
    parser.add_argument("--calib", default="calibration/S26ultra20260421_calibration.npz")
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ts = args.timestamp
    crops_dir = PROJECT_ROOT / f"dataset/crops_regenerated_{ts}"
    json_dir = PROJECT_ROOT / f"dataset/pose_json_regenerated_{ts}"
    labels_out = PROJECT_ROOT / f"dataset/labels_regenerated_{ts}.csv"
    manifest_out = PROJECT_ROOT / f"dataset/crop_manifest_regenerated_{ts}.csv"
    status_root = PROJECT_ROOT / f"status_dataset_regenerated_{ts}"
    contact_sheet = PROJECT_ROOT / f"outputs/regenerated_crop_contact_sheet_{ts}.jpg"
    summary_path = PROJECT_ROOT / f"outputs/regenerated_pipeline_summary_{ts}.json"

    crops_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    images = load_accepted_images(PROJECT_ROOT / args.accepted_manifest, PROJECT_ROOT / args.images_dir)
    labels = load_labels(PROJECT_ROOT / args.labels_csv)
    intr = CameraIntrinsics.from_npz_or_yaml(str(PROJECT_ROOT / args.calib))

    rows: list[dict[str, str]] = []
    ok = 0
    failed: list[dict[str, str]] = []
    for i, image_path in enumerate(images, start=1):
        rel_image = image_path.relative_to(PROJECT_ROOT).as_posix()
        try:
            img = cv.imread(str(image_path), cv.IMREAD_COLOR)
            if img is None:
                raise IOError(f"Could not read image: {image_path}")
            out, ports, pose = overlay_ports_from_side(img_bgr=img, K=intr.K, dist=intr.dist, cols=2, rows=12, draw_depth=False)
            export_port_crops(img, ports, str(image_path), str(crops_dir))
            pose_payload = {"image": rel_image, "pose": pose, "ports": ports}
            (json_dir / f"{image_path.stem}.json").write_text(json.dumps(pose_payload, indent=2), encoding="utf-8")
            for port in ports:
                port_id = str(port["label"])
                crop_rel = (crops_dir / f"{image_path.stem}__{port_id}.jpg").relative_to(PROJECT_ROOT).as_posix()
                label = labels.get((image_path.stem, port_id), "")
                rows.append({
                    "crop_path": crop_rel,
                    "source_image_path": rel_image,
                    "image_id": image_path.stem,
                    "port_id": port_id,
                    "label": label,
                    "source_label": args.labels_csv,
                    "label_source_type": "existing_manual_or_traditional_label_csv",
                    "verification_status": "needs_manual_subset_verification",
                    "regenerated_batch": ts,
                    "pose_json_path": (json_dir / f"{image_path.stem}.json").relative_to(PROJECT_ROOT).as_posix(),
                    "bbox_2d": json.dumps(port.get("bbox_2d")),
                    "roi_poly_2d": json.dumps(port.get("roi_poly_2d")),
                })
            ok += 1
            print(f"[{i}/{len(images)}] OK {rel_image} ports={len(ports)}", flush=True)
        except Exception as exc:
            failed.append({"image": rel_image, "error": str(exc)})
            print(f"[{i}/{len(images)}] FAIL {rel_image}: {exc}", flush=True)

    fieldnames = ["crop_path", "image_id", "port_id", "label", "source_label", "regenerated_batch"]
    with labels_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})

    manifest_fields = [
        "crop_path", "source_image_path", "image_id", "port_id", "label", "source_label",
        "label_source_type", "verification_status", "regenerated_batch", "pose_json_path",
        "bbox_2d", "roi_poly_2d",
    ]
    with manifest_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(rows)

    dataset_summary = build_dataset(rows, status_root, args.val_ratio, args.seed)
    write_contact_sheet(crops_dir, contact_sheet)
    summary = {
        "timestamp": ts,
        "images_attempted": len(images),
        "images_ok": ok,
        "images_failed": len(failed),
        "failures": failed,
        "regenerated_crop_count": len(list(crops_dir.glob("*.jpg"))),
        "pose_json_count": len(list(json_dir.glob("*.json"))),
        "manifest_rows": len(rows),
        "label_class_counts": dict(Counter(row["label"] for row in rows if row["label"])),
        "paths": {
            "crops_dir": str(crops_dir),
            "pose_json_dir": str(json_dir),
            "labels_csv": str(labels_out),
            "crop_manifest_csv": str(manifest_out),
            "status_dataset": str(status_root),
            "contact_sheet": str(contact_sheet),
        },
        "dataset_summary": dataset_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
