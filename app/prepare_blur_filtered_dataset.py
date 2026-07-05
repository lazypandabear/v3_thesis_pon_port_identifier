#!/usr/bin/env python3
"""Assess image blur and prepare blur-filtered pose/crop manifests.

The script keeps the original dataset intact. It writes:
- audit CSV/JSON with blur metrics and keep/reject decisions
- accepted image manifests for crop generation
- a YOLO pose dataset copy/symlink tree containing accepted images/labels only

Blur metric: variance of Laplacian on grayscale image. Lower = blurrier.
Default threshold is conservative: max(abs_threshold, percentile of dataset scores).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Iterable

import cv2 as cv
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class ImageQuality:
    split: str
    image_path: str
    label_path: str
    image_id: str
    width: int
    height: int
    laplacian_var: float
    tenengrad: float
    threshold: float
    decision: str
    reason: str


def iter_images(root: Path, split: str) -> Iterable[Path]:
    d = root / "images" / split
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def read_gray(path: Path) -> np.ndarray | None:
    img = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    return img


def focus_metrics(gray: np.ndarray) -> tuple[float, float]:
    lap = cv.Laplacian(gray, cv.CV_64F).var()
    gx = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=3)
    gy = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=3)
    ten = np.mean(gx * gx + gy * gy)
    return float(lap), float(ten)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(np.percentile(arr, pct))


def safe_link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="training/yolo_pose_dataset", help="Original YOLO pose dataset root")
    ap.add_argument("--out", default="training/yolo_pose_dataset_blur_filtered", help="Filtered YOLO pose dataset root")
    ap.add_argument("--audit-dir", default="dataset/quality", help="Directory for audit CSV/JSON/manifests")
    ap.add_argument("--abs-threshold", type=float, default=100.0, help="Minimum Laplacian variance allowed")
    ap.add_argument("--percentile-threshold", type=float, default=10.0, help="Also reject the blurriest N percentile")
    ap.add_argument("--splits", nargs="+", default=["train", "val"], help="Dataset splits to scan")
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking into filtered dataset")
    args = ap.parse_args()

    source = Path(args.source)
    out = Path(args.out)
    audit_dir = Path(args.audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    raw: list[tuple[str, Path, Path, int, int, float, float, str]] = []
    scores: list[float] = []

    for split in args.splits:
        for img_path in iter_images(source, split):
            label_path = source / "labels" / split / f"{img_path.stem}.txt"
            gray = read_gray(img_path)
            if gray is None:
                raw.append((split, img_path, label_path, 0, 0, 0.0, 0.0, "unreadable"))
                continue
            lap, ten = focus_metrics(gray)
            h, w = gray.shape[:2]
            raw.append((split, img_path, label_path, w, h, lap, ten, ""))
            scores.append(lap)

    if not raw:
        raise RuntimeError(f"No images found under {source}/images for splits {args.splits}")

    pct_threshold = percentile(scores, args.percentile_threshold)
    threshold = max(float(args.abs_threshold), pct_threshold)

    records: list[ImageQuality] = []
    accepted_by_split: dict[str, list[str]] = {s: [] for s in args.splits}
    rejected_by_split: dict[str, list[str]] = {s: [] for s in args.splits}

    # Reset filtered output split folders.
    for split in args.splits:
        for sub in (out / "images" / split, out / "labels" / split):
            if sub.exists():
                shutil.rmtree(sub)
            sub.mkdir(parents=True, exist_ok=True)

    for split, img_path, label_path, w, h, lap, ten, read_reason in raw:
        reason = ""
        decision = "keep"
        if read_reason:
            decision = "reject"
            reason = read_reason
        elif not label_path.exists():
            decision = "reject"
            reason = "missing_pose_label"
        elif not math.isfinite(lap) or lap < threshold:
            decision = "reject"
            reason = "blurry_laplacian_below_threshold"
        else:
            reason = "accepted"

        rec = ImageQuality(
            split=split,
            image_path=str(img_path),
            label_path=str(label_path),
            image_id=img_path.stem,
            width=w,
            height=h,
            laplacian_var=round(lap, 6),
            tenengrad=round(ten, 6),
            threshold=round(threshold, 6),
            decision=decision,
            reason=reason,
        )
        records.append(rec)

        manifest_line = str(img_path)
        if decision == "keep":
            accepted_by_split.setdefault(split, []).append(manifest_line)
            safe_link_or_copy(img_path, out / "images" / split / img_path.name, args.copy)
            safe_link_or_copy(label_path, out / "labels" / split / label_path.name, args.copy)
        else:
            rejected_by_split.setdefault(split, []).append(manifest_line)

    csv_path = audit_dir / "blur_quality_audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    for split in args.splits:
        (audit_dir / f"accepted_images_{split}.txt").write_text("\n".join(accepted_by_split.get(split, [])) + "\n", encoding="utf-8")
        (audit_dir / f"rejected_images_{split}.txt").write_text("\n".join(rejected_by_split.get(split, [])) + "\n", encoding="utf-8")

    summary = {
        "source": str(source),
        "filtered_dataset": str(out),
        "audit_csv": str(csv_path),
        "abs_threshold": args.abs_threshold,
        "percentile_threshold": args.percentile_threshold,
        "computed_percentile_threshold": round(pct_threshold, 6),
        "selected_threshold": round(threshold, 6),
        "score_min": round(min(scores), 6) if scores else None,
        "score_median": round(median(scores), 6) if scores else None,
        "score_max": round(max(scores), 6) if scores else None,
        "splits": {},
    }
    for split in args.splits:
        split_records = [r for r in records if r.split == split]
        kept = [r for r in split_records if r.decision == "keep"]
        rejected = [r for r in split_records if r.decision != "keep"]
        summary["splits"][split] = {
            "total": len(split_records),
            "kept": len(kept),
            "rejected": len(rejected),
            "rejected_by_reason": {},
            "accepted_manifest": str(audit_dir / f"accepted_images_{split}.txt"),
            "rejected_manifest": str(audit_dir / f"rejected_images_{split}.txt"),
        }
        for r in rejected:
            d = summary["splits"][split]["rejected_by_reason"]
            d[r.reason] = d.get(r.reason, 0) + 1

    json_path = audit_dir / "blur_quality_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    yaml_path = out.parent / "nap_side_face_pose_blur_filtered.yaml"
    yaml_path.write_text(
        f"path: {out.name}\ntrain: images/train\nval: images/val\n\nnc: 1\nnames: [\"nap_side_face\"]\n\nkpt_shape: [4, 3]\n",
        encoding="utf-8",
    )

    print("[OK] Blur quality audit complete")
    print(f"[THRESHOLD] selected={threshold:.3f} abs={args.abs_threshold:.3f} percentile_{args.percentile_threshold:g}={pct_threshold:.3f}")
    for split, info in summary["splits"].items():
        print(f"[{split}] total={info['total']} kept={info['kept']} rejected={info['rejected']} reasons={info['rejected_by_reason']}")
    print(f"[CSV] {csv_path}")
    print(f"[JSON] {json_path}")
    print(f"[POSE_DATA] {out}")
    print(f"[POSE_YAML] {yaml_path}")


if __name__ == "__main__":
    main()
