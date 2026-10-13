#!/usr/bin/env python3
"""Build a high-confidence feedback-loop YOLO classification dataset.

Policy:
- Run a trusted classifier over all images in an existing YOLO-cls dataset.
- Keep only images where predicted class == folder label and confidence >= threshold.
- Reject low-confidence and label/prediction disagreements into metadata only.
- Split kept images by source image id to prevent source leakage.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CLASSES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]


@dataclass
class PredictionRecord:
    source_path: str
    original_split: str
    folder_label: str
    predicted_label: str
    confidence: float
    top2_label: str
    top2_confidence: float
    keep: bool
    reject_reason: str
    source_id: str
    port_id: str
    np_group: str
    port_number: str
    filename: str


def parse_source_and_port(path: Path) -> tuple[str, str, str, str]:
    stem = path.stem
    parts = stem.split("__")
    source_id = parts[0] if parts else stem
    port_id = parts[1] if len(parts) > 1 else "UNKNOWN"
    m = re.match(r"(NP\d+)_P(\d+)", port_id)
    np_group = m.group(1) if m else "UNKNOWN"
    port_number = m.group(2) if m else "UNKNOWN"
    return source_id, port_id, np_group, port_number


def iter_images(dataset: Path) -> Iterable[Path]:
    for split in ["train", "val", "test"]:
        split_dir = dataset / split
        if not split_dir.exists():
            continue
        for cls_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            for p in sorted(cls_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    yield p


def ensure_dirs(root: Path, classes: list[str]):
    for split in ["train", "val"]:
        for cls in classes:
            (root / split / cls).mkdir(parents=True, exist_ok=True)
    (root / "metadata").mkdir(parents=True, exist_ok=True)


def class_name_map(model: YOLO) -> dict[int, str]:
    names = model.names
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def predict_records(model_path: Path, dataset: Path, classes: list[str], conf_threshold: float, imgsz: int, batch: int) -> list[PredictionRecord]:
    model = YOLO(str(model_path))
    names = class_name_map(model)
    image_paths = list(iter_images(dataset))
    if not image_paths:
        raise SystemExit(f"No images found under {dataset}")

    records: list[PredictionRecord] = []
    # When predicting from a Python list, Ultralytics may report synthetic paths such as
    # image0.jpg. Preserve the original image path by zipping results with image_paths.
    results_iter = model.predict(source=[str(p) for p in image_paths], imgsz=imgsz, batch=batch, verbose=False, stream=True)
    for src_path, result in zip(image_paths, results_iter):
        p = src_path
        rel = p.relative_to(dataset)
        original_split = rel.parts[0]
        folder_label = rel.parts[1]
        probs = result.probs
        top_indices = probs.top5[:2]
        top1_i = int(top_indices[0])
        top2_i = int(top_indices[1]) if len(top_indices) > 1 else top1_i
        top1_conf = float(probs.data[top1_i].item())
        top2_conf = float(probs.data[top2_i].item()) if top2_i != top1_i else 0.0
        pred_label = names.get(top1_i, str(top1_i))
        top2_label = names.get(top2_i, str(top2_i))
        source_id, port_id, np_group, port_number = parse_source_and_port(p)
        keep = pred_label == folder_label and top1_conf >= conf_threshold
        if pred_label != folder_label:
            reason = "prediction_label_mismatch"
        elif top1_conf < conf_threshold:
            reason = "confidence_below_threshold"
        else:
            reason = "kept_high_confidence_agreement"
        records.append(PredictionRecord(
            source_path=str(p), original_split=original_split, folder_label=folder_label,
            predicted_label=pred_label, confidence=top1_conf, top2_label=top2_label,
            top2_confidence=top2_conf, keep=keep, reject_reason=reason,
            source_id=source_id, port_id=port_id, np_group=np_group, port_number=port_number,
            filename=p.name,
        ))
    return records


def choose_val_sources(kept: list[PredictionRecord], val_ratio: float, seed: int) -> set[str]:
    by_source: dict[str, list[PredictionRecord]] = defaultdict(list)
    for r in kept:
        by_source[r.source_id].append(r)
    total_by_class = Counter(r.folder_label for r in kept)
    target_val_by_class = {c: max(1, round(n * val_ratio)) for c, n in total_by_class.items()}
    sources = list(by_source)
    random.Random(seed).shuffle(sources)

    val_sources: set[str] = set()
    val_counts = Counter()
    # Greedy select sources that reduce class-count deficit while keeping all ports from same source together.
    while sources:
        deficits = {c: target_val_by_class[c] - val_counts[c] for c in target_val_by_class}
        if all(v <= 0 for v in deficits.values()):
            break
        best_src = None
        best_score = None
        for src in sources:
            counts = Counter(r.folder_label for r in by_source[src])
            score = sum(max(0, deficits.get(c, 0)) * counts[c] for c in counts)
            # Light penalty for overshooting too far.
            overshoot = sum(max(0, val_counts[c] + counts[c] - target_val_by_class.get(c, 0)) for c in counts)
            score -= overshoot * 0.25
            if best_score is None or score > best_score:
                best_score = score
                best_src = src
        if best_src is None or best_score is None or best_score <= 0:
            break
        val_sources.add(best_src)
        val_counts.update(r.folder_label for r in by_source[best_src])
        sources.remove(best_src)

    # Ensure val is non-empty for every class if possible.
    for cls in total_by_class:
        if val_counts[cls] == 0:
            candidates = [s for s in sources if any(r.folder_label == cls for r in by_source[s])]
            if candidates:
                s = candidates[0]
                val_sources.add(s)
                val_counts.update(r.folder_label for r in by_source[s])
                sources.remove(s)
    return val_sources


def materialize(records: list[PredictionRecord], output: Path, classes: list[str], val_ratio: float, seed: int, use_hardlinks: bool):
    if output.exists():
        raise SystemExit(f"Output exists; refusing to overwrite: {output}")
    ensure_dirs(output, classes)
    meta = output / "metadata"
    kept = [r for r in records if r.keep]
    val_sources = choose_val_sources(kept, val_ratio=val_ratio, seed=seed)
    split_records = []
    for r in kept:
        split = "val" if r.source_id in val_sources else "train"
        src = Path(r.source_path)
        dst = output / split / r.folder_label / src.name
        if use_hardlinks:
            os.link(src, dst)
        else:
            shutil.copy2(src, dst)
        d = asdict(r)
        d["new_split"] = split
        d["new_path"] = str(dst)
        split_records.append(d)

    def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
        if not fieldnames and rows:
            fieldnames = list(rows[0].keys())
        elif not fieldnames:
            fieldnames = [f.name for f in PredictionRecord.__dataclass_fields__.values()]
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in rows:
                w.writerow(row)

    all_rows = [asdict(r) for r in records]
    keep_rows = [asdict(r) for r in records if r.keep]
    reject_rows = [asdict(r) for r in records if not r.keep]
    write_csv(meta / "inference_manifest_all.csv", all_rows)
    write_csv(meta / "kept_high_confidence_agreement.csv", keep_rows)
    write_csv(meta / "rejected_lowconf_or_mismatch.csv", reject_rows)
    write_csv(meta / "new_split_manifest.csv", split_records)

    summary = {
        "dataset_name": output.name,
        "source_dataset": str(args.source_dataset),
        "teacher_model": str(args.model),
        "confidence_threshold": args.conf_threshold,
        "prediction_imgsz": args.imgsz,
        "source_images_total": len(records),
        "kept_total": len(keep_rows),
        "rejected_total": len(reject_rows),
        "rejected_by_reason": dict(Counter(r.reject_reason for r in records if not r.keep)),
        "kept_by_class": dict(Counter(r.folder_label for r in records if r.keep)),
        "new_split_counts": {},
        "source_ids_total": len(set(r.source_id for r in records)),
        "source_ids_kept": len(set(r.source_id for r in records if r.keep)),
        "source_ids_val": len(val_sources),
        "source_ids_train": len(set(r.source_id for r in kept) - val_sources),
        "val_source_ids": sorted(val_sources),
        "leakage_policy": "source_id grouped split; a source_id cannot appear in both train and val",
        "source_id_rule": "filename before first double underscore, e.g. T01_Lighting01_Angled_Left from T01_Lighting01_Angled_Left__NP1_P1__occupied.jpg",
    }
    for split in ["train", "val"]:
        for cls in classes:
            n = len(list((output / split / cls).glob("*")))
            summary["new_split_counts"][f"{split}/{cls}"] = n
    (meta / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conf-threshold", type=float, default=0.85)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of hardlinking")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    args = parser.parse_args()

    records = predict_records(args.model, args.source_dataset, args.classes, args.conf_threshold, args.imgsz, args.batch)
    summary = materialize(records, args.output, args.classes, args.val_ratio, args.seed, use_hardlinks=not args.copy)
    print(json.dumps(summary, indent=2))
