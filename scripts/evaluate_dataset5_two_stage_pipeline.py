#!/usr/bin/env python3
"""Evaluate Dataset5 two-stage pipeline on original 3-class validation ports.

Aggregation rule:
- Stage 1: average occupied/vacant probabilities across moderate-context crops for each port.
- If Stage 1 predicts occupied: final = occupied.
- If Stage 1 predicts vacant: average dustcap subclass probabilities across tight crops.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THREE_CLASSES = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]


def resolve(p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT_ROOT / q


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def key(row: dict[str, str]) -> tuple[str, str]:
    return (row['source_image'], row['port_id'])


def image_path_from_row(row: dict[str, str]) -> Path:
    return resolve(row['crop_path'])


def probs_for_rows(model: YOLO, rows: list[dict[str, str]], batch: int, imgsz: int, device) -> dict[tuple[str, str], list[np.ndarray]]:
    paths = [str(image_path_from_row(r)) for r in rows]
    out: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    if not paths:
        return out
    results = model.predict(paths, imgsz=imgsz, batch=batch, device=device, verbose=False, stream=False)
    for row, res in zip(rows, results):
        if res.probs is None:
            raise RuntimeError(f'No classification probabilities returned for {row.get("crop_path", "")}' )
        data = res.probs.data
        if hasattr(data, 'detach'):
            probs = data.detach().cpu().numpy().astype(float)  # type: ignore[attr-defined]
        else:
            probs = np.asarray(data, dtype=float)
        out[key(row)].append(probs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1-model', required=True)
    ap.add_argument('--stage2-model', required=True)
    ap.add_argument('--stage1-manifest', required=True)
    ap.add_argument('--stage2-manifest', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--imgsz', type=int, default=224)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--device', default='0')
    args = ap.parse_args()

    out_dir = resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_rows_all = read_manifest(resolve(args.stage1_manifest))
    stage2_rows_all = read_manifest(resolve(args.stage2_manifest))
    stage1_rows = [r for r in stage1_rows_all if r['split'] == 'val']
    stage2_rows = [r for r in stage2_rows_all if r['split'] == 'val']

    stage1_model = YOLO(str(resolve(args.stage1_model)))
    stage2_model = YOLO(str(resolve(args.stage2_model)))
    stage1_names = stage1_model.names
    stage2_names = stage2_model.names

    s1_probs = probs_for_rows(stage1_model, stage1_rows, args.batch, args.imgsz, args.device)
    s2_probs = probs_for_rows(stage2_model, stage2_rows, args.batch, args.imgsz, args.device)

    # One record per original val port using Stage 1 manifest. Truth is source_status.
    truth_by_key = {}
    source_meta = {}
    for r in stage1_rows:
        k = key(r)
        truth_by_key[k] = r['source_status']
        source_meta[k] = {kk: r.get(kk, '') for kk in ['source_image', 'config', 'port_id', 'port_number', 'relative_port_number']}

    per_port = []
    confusion = Counter()
    correct = 0
    total = 0
    stage1_correct = 0
    stage1_total = 0
    stage2_correct_when_truth_vacant = 0
    stage2_total_truth_vacant = 0
    vacant_gate_missed = 0

    for k in sorted(truth_by_key):
        true_status = truth_by_key[k]
        true_occ = 'occupied' if true_status == 'occupied' else 'vacant'
        avg1 = np.mean(np.stack(s1_probs[k]), axis=0)
        pred1_idx = int(avg1.argmax())
        pred1 = stage1_names[pred1_idx]
        stage1_total += 1
        if pred1 == true_occ:
            stage1_correct += 1

        pred2 = ''
        avg2_list = None
        if pred1 == 'occupied':
            final = 'occupied'
            if true_occ == 'vacant':
                vacant_gate_missed += 1
        else:
            if k not in s2_probs:
                raise RuntimeError(f'Missing Stage 2 crops for vacant-predicted port {k}')
            avg2 = np.mean(np.stack(s2_probs[k]), axis=0)
            avg2_list = [float(x) for x in avg2]
            pred2 = stage2_names[int(avg2.argmax())]
            final = pred2

        if true_occ == 'vacant':
            stage2_total_truth_vacant += 1
            # Evaluate Stage 2 independently using its prediction if available from true vacant rows.
            if k in s2_probs:
                avg2_truth = np.mean(np.stack(s2_probs[k]), axis=0)
                independent_pred2 = stage2_names[int(avg2_truth.argmax())]
                if independent_pred2 == true_status:
                    stage2_correct_when_truth_vacant += 1

        total += 1
        if final == true_status:
            correct += 1
        confusion[(true_status, final)] += 1
        per_port.append({
            **source_meta[k],
            'true_status': true_status,
            'true_occupancy': true_occ,
            'stage1_pred': pred1,
            'stage1_probs': {stage1_names[i]: float(avg1[i]) for i in range(len(avg1))},
            'stage2_pred_if_used': pred2,
            'stage2_probs_if_used': {stage2_names[i]: avg2_list[i] for i in range(len(avg2_list))} if avg2_list is not None else {},
            'final_pred': final,
            'correct': final == true_status,
        })

    summary = {
        'total_val_ports': total,
        'end_to_end_accuracy': correct / total if total else 0,
        'stage1_occupancy_accuracy_on_ports': stage1_correct / stage1_total if stage1_total else 0,
        'stage2_independent_accuracy_on_true_vacant_ports': stage2_correct_when_truth_vacant / stage2_total_truth_vacant if stage2_total_truth_vacant else 0,
        'vacant_ports_missed_by_stage1_gate': vacant_gate_missed,
        'confusion_matrix_true_pred': {f'{t}->{p}': n for (t, p), n in sorted(confusion.items())},
        'stage1_model': str(resolve(args.stage1_model)),
        'stage2_model': str(resolve(args.stage2_model)),
        'stage1_names': stage1_names,
        'stage2_names': stage2_names,
    }
    (out_dir / 'two_stage_eval_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'two_stage_eval_per_port.csv').open('w', encoding='utf-8', newline='') as f:
        fieldnames = ['source_image', 'config', 'port_id', 'port_number', 'relative_port_number', 'true_status', 'true_occupancy', 'stage1_pred', 'stage2_pred_if_used', 'final_pred', 'correct', 'stage1_probs', 'stage2_probs_if_used']
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in per_port:
            rr = dict(r)
            rr['stage1_probs'] = json.dumps(rr['stage1_probs'])
            rr['stage2_probs_if_used'] = json.dumps(rr['stage2_probs_if_used'])
            w.writerow(rr)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
