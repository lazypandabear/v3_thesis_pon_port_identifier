#!/usr/bin/env python3
"""Build a 1000/500/500 feedback-loop port-status dataset.

Policy used for the 2026-07-08 emergency balance pass:
- occupied: keep top 1000 high-confidence teacher/folder agreements from the existing manifest.
- vacant_with_dustcap: keep top 500 high-confidence teacher/folder agreements from the existing manifest.
- vacant_without_dustcap: start with all teacher/folder agreements available after lowering the
  class-specific confidence threshold, then add the minimum number of teacher-predicted
  vacant_without_dustcap mismatch rows required to reach 500.

Important caveat: the existing manifest contains only 473 teacher/folder agreements for
vacant_without_dustcap at any confidence level, so an exact 500 cannot be reached from
agreement rows alone. The final 27 rows are clearly tagged as teacher-pseudo-labeled mismatch
rows in metadata for manual audit / thesis reporting.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]
TARGETS = {"occupied": 1000, "vacant_with_dustcap": 500, "vacant_without_dustcap": 500}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def conf(row: dict) -> float:
    return float(row["confidence"])


def sort_key(row: dict):
    return (-conf(row), row["source_id"], row["port_id"], row["filename"])


def select_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    selected: list[dict] = []
    notes: dict = {"selection_policy": {}, "selection_counts": {}}

    for cls in ["occupied", "vacant_with_dustcap"]:
        candidates = [
            r for r in rows
            if r["folder_label"] == cls and r["predicted_label"] == cls and conf(r) >= 0.85
        ]
        candidates = sorted(candidates, key=sort_key)[:TARGETS[cls]]
        if len(candidates) < TARGETS[cls]:
            raise SystemExit(f"Not enough {cls}: need {TARGETS[cls]}, got {len(candidates)}")
        for r in candidates:
            d = dict(r)
            d["selected_label"] = cls
            d["selection_policy"] = "high_confidence_teacher_folder_agreement"
            d["class_specific_threshold"] = "0.85"
            selected.append(d)
        notes["selection_policy"][cls] = "top target count from pred==folder and confidence>=0.85"
        notes["selection_counts"][cls] = len(candidates)

    cls = "vacant_without_dustcap"
    agreement = sorted([
        r for r in rows if r["folder_label"] == cls and r["predicted_label"] == cls
    ], key=sort_key)
    agreement_take = agreement[:min(len(agreement), TARGETS[cls])]
    remaining = TARGETS[cls] - len(agreement_take)
    for r in agreement_take:
        d = dict(r)
        d["selected_label"] = cls
        d["selection_policy"] = "lowered_confidence_teacher_folder_agreement"
        d["class_specific_threshold"] = f">={conf(agreement_take[-1]):.12f}" if agreement_take else "NA"
        selected.append(d)

    mismatch_take: list[dict] = []
    if remaining > 0:
        mismatch_candidates = sorted([
            r for r in rows
            if r["predicted_label"] == cls and r["folder_label"] != cls
        ], key=sort_key)
        mismatch_take = mismatch_candidates[:remaining]
        if len(mismatch_take) < remaining:
            raise SystemExit(f"Cannot reach {TARGETS[cls]} {cls}; still short {remaining - len(mismatch_take)}")
        for r in mismatch_take:
            d = dict(r)
            d["selected_label"] = cls
            d["selection_policy"] = "teacher_pseudo_label_mismatch_fill"
            d["class_specific_threshold"] = f">={conf(mismatch_take[-1]):.12f} for mismatch fill"
            selected.append(d)

    notes["selection_policy"][cls] = (
        "all pred==folder agreements sorted by confidence; because only 473 exist at any confidence, "
        "added the top 27 teacher-predicted vacant_without_dustcap mismatches as tagged pseudo-labels"
    )
    notes["selection_counts"][cls] = {
        "agreement_rows": len(agreement_take),
        "teacher_pseudo_label_mismatch_rows": len(mismatch_take),
        "total": len(agreement_take) + len(mismatch_take),
        "agreement_min_confidence": min((conf(r) for r in agreement_take), default=None),
        "mismatch_fill_min_confidence": min((conf(r) for r in mismatch_take), default=None),
    }
    return selected, notes


def choose_val_sources(selected: list[dict], val_ratio: float, seed: int) -> set[str]:
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in selected:
        by_source[r["source_id"]].append(r)
    total_by_class = Counter(r["selected_label"] for r in selected)
    target_val_by_class = {c: round(n * val_ratio) for c, n in total_by_class.items()}
    sources = list(by_source)
    random.Random(seed).shuffle(sources)
    val_sources: set[str] = set()
    val_counts = Counter()
    while sources:
        deficits = {c: target_val_by_class[c] - val_counts[c] for c in target_val_by_class}
        if all(v <= 0 for v in deficits.values()):
            break
        best_src = None
        best_score = None
        for src in sources:
            counts = Counter(r["selected_label"] for r in by_source[src])
            score = sum(max(0, deficits.get(c, 0)) * counts[c] for c in counts)
            overshoot = sum(max(0, val_counts[c] + counts[c] - target_val_by_class.get(c, 0)) for c in counts)
            score -= overshoot * 0.25
            if best_score is None or score > best_score:
                best_score = score
                best_src = src
        if best_src is None or best_score is None or best_score <= 0:
            break
        val_sources.add(best_src)
        val_counts.update(r["selected_label"] for r in by_source[best_src])
        sources.remove(best_src)
    return val_sources


def safe_link_or_copy(src: Path, dst: Path, hardlink: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    final = dst
    if final.exists():
        stem, suffix = dst.stem, dst.suffix
        i = 1
        while final.exists():
            final = dst.with_name(f"{stem}__dup{i}{suffix}")
            i += 1
    if hardlink:
        os.link(src, final)
    else:
        shutil.copy2(src, final)
    return final


def write_csv(path: Path, rows: list[dict]):
    fieldnames = sorted({k for r in rows for k in r.keys()})
    preferred = [
        "source_path", "new_path", "original_split", "new_split", "folder_label", "predicted_label",
        "selected_label", "confidence", "top2_label", "top2_confidence", "selection_policy",
        "class_specific_threshold", "source_id", "port_id", "np_group", "port_number", "filename",
    ]
    fieldnames = [f for f in preferred if f in fieldnames] + [f for f in fieldnames if f not in preferred]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--val-ratio", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=20260708)
    ap.add_argument("--copy", action="store_true")
    args = ap.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output exists; refusing to overwrite: {args.output}")
    rows = read_rows(args.manifest)
    selected, notes = select_rows(rows)
    val_sources = choose_val_sources(selected, args.val_ratio, args.seed)

    for split in ["train", "val"]:
        for cls in CLASSES:
            (args.output / split / cls).mkdir(parents=True, exist_ok=True)
    meta = args.output / "metadata"
    meta.mkdir(parents=True, exist_ok=True)

    materialized = []
    for r in selected:
        split = "val" if r["source_id"] in val_sources else "train"
        src = Path(r["source_path"])
        dst = args.output / split / r["selected_label"] / src.name
        final = safe_link_or_copy(src, dst, hardlink=not args.copy)
        d = dict(r)
        d["new_split"] = split
        d["new_path"] = str(final)
        materialized.append(d)

    write_csv(meta / "selected_manifest.csv", materialized)
    write_csv(meta / "vacant_without_dustcap_fill_manifest.csv", [r for r in materialized if r["selected_label"] == "vacant_without_dustcap"])
    write_csv(meta / "teacher_pseudo_label_mismatch_fill.csv", [r for r in materialized if r["selection_policy"] == "teacher_pseudo_label_mismatch_fill"])

    summary = {
        "dataset_name": args.output.name,
        "source_manifest": str(args.manifest),
        "source_images_total_in_manifest": len(rows),
        "target_counts": TARGETS,
        "selected_total": len(materialized),
        "selected_by_class": dict(Counter(r["selected_label"] for r in materialized)),
        "selected_by_policy": dict(Counter(r["selection_policy"] for r in materialized)),
        "split_counts": {},
        "source_ids_total_selected": len(set(r["source_id"] for r in materialized)),
        "source_ids_val": len(val_sources),
        "source_ids_train": len(set(r["source_id"] for r in materialized) - val_sources),
        "val_source_ids": sorted(val_sources),
        "leakage_policy": "source_id grouped split; a source_id cannot appear in both train and val",
        "notes": notes,
        "warning": "Exact 500 vacant_without_dustcap could not be reached from teacher/folder agreement rows alone; 27 teacher-predicted mismatch rows were added and tagged for manual audit.",
    }
    for split in ["train", "val"]:
        for cls in CLASSES:
            summary["split_counts"][f"{split}/{cls}"] = len(list((args.output / split / cls).glob("*")))
    (meta / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
