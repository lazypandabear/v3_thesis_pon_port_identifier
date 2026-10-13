#!/usr/bin/env python3
"""Train one Dataset5 NAP/PON two-stage classification model.

Designed for:
- Dataset5 Stage 1 occupancy: occupied vs vacant
- Dataset5 Stage 2 vacant dustcap: vacant_with_dustcap vs vacant_without_dustcap

Uses mild augmentation because the dustcap/no-dustcap visual cue is small and can be
hurt by heavy cutmix/mixup/erasing.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def count_images(dataset: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for split in ['train', 'val']:
        split_dir = dataset / split
        out[split] = {}
        for cls_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            out[split][cls_dir.name] = sum(1 for p in cls_dir.rglob('*') if p.suffix.lower() in IMAGE_EXTS)
    return out


def summarize_results_csv(path: Path) -> dict:
    if not path.exists():
        return {'results_csv_found': False}
    with path.open('r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {'results_csv_found': True, 'rows': 0}

    def fval(row: dict, preferred: list[str]) -> float | None:
        for key in preferred:
            if key in row and row[key] not in {'', None}:
                try:
                    return float(row[key])
                except ValueError:
                    pass
        return None

    # Ultralytics column names may contain spaces.
    top1_keys = ['metrics/accuracy_top1', ' metrics/accuracy_top1', 'accuracy_top1']
    val_loss_keys = ['val/loss', ' val/loss']
    train_loss_keys = ['train/loss', ' train/loss']

    enriched = []
    for r in rows:
        enriched.append({
            'epoch': int(float(r.get('epoch', r.get('                  epoch', len(enriched) + 1)))) if any(k.strip() == 'epoch' for k in r) else len(enriched) + 1,
            'top1': fval(r, top1_keys),
            'val_loss': fval(r, val_loss_keys),
            'train_loss': fval(r, train_loss_keys),
        })
    best_top1 = max((r for r in enriched if r['top1'] is not None), key=lambda r: r['top1'], default=None)
    best_val_loss = min((r for r in enriched if r['val_loss'] is not None), key=lambda r: r['val_loss'], default=None)
    last = enriched[-1]
    return {
        'results_csv_found': True,
        'rows': len(rows),
        'best_top1_epoch': best_top1,
        'best_val_loss_epoch': best_val_loss,
        'last_epoch': last,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--model', default='yolov8n-cls.pt')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--imgsz', type=int, default=224)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--project', default='runs/classify')
    ap.add_argument('--name', required=True)
    ap.add_argument('--seed', type=int, default=20260708)
    ap.add_argument('--export-onnx', action='store_true')
    args = ap.parse_args()

    dataset = Path(args.dataset).resolve()
    project = Path(args.project).resolve()
    model_path = str(Path(args.model).resolve()) if Path(args.model).exists() else args.model
    run_name = f'{args.name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'

    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('[WARN] CUDA is not available; training will use CPU')
    else:
        print(f'[INFO] Using GPU: {torch.cuda.get_device_name(0)}')

    counts = count_images(dataset)
    print('[INFO] Dataset counts:')
    print(json.dumps(counts, indent=2))

    model = YOLO(model_path)
    model.train(
        data=str(dataset),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        device=device,
        project=str(project),
        name=run_name,
        pretrained=True,
        optimizer='auto',
        seed=args.seed,
        deterministic=True,
        amp=True,
        cache=False,
        # Mild augmentation only. Avoid mixup/cutmix/erasing for subtle dustcap boundary.
        degrees=4.0,
        translate=0.04,
        scale=0.08,
        shear=1.0,
        perspective=0.0003,
        fliplr=0.0,
        hsv_h=0.01,
        hsv_s=0.20,
        hsv_v=0.15,
        erasing=0.0,
        mixup=0.0,
        cutmix=0.0,
        verbose=True,
    )

    if model.trainer is None:
        raise RuntimeError('Ultralytics trainer is unavailable after training')
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / 'weights' / 'best.pt'
    last = save_dir / 'weights' / 'last.pt'
    eval_weights = best if best.exists() else last
    best_model = YOLO(str(eval_weights))
    metrics = best_model.val(data=str(dataset), imgsz=args.imgsz, batch=args.batch, device=device, project=str(project), name=f'{run_name}_val')

    export_path = None
    if args.export_onnx:
        try:
            export_path = best_model.export(format='onnx', imgsz=args.imgsz, device=device, simplify=True)
        except Exception as exc:
            print(f'[WARN] ONNX export failed: {exc}')

    results_summary = summarize_results_csv(save_dir / 'results.csv')
    summary = {
        'dataset': str(dataset),
        'class_counts': counts,
        'run_dir': str(save_dir),
        'best_weights': str(best),
        'last_weights': str(last),
        'eval_weights': str(eval_weights),
        'export_onnx': str(export_path) if export_path else None,
        'device': str(device),
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'epochs_requested': args.epochs,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'patience': args.patience,
        'validation_top1': float(getattr(metrics, 'top1', 0.0)),
        'validation_top5': float(getattr(metrics, 'top5', 0.0)),
        'results_csv_summary': results_summary,
    }
    with (save_dir / 'TRAINING_SUMMARY.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with (save_dir / 'README_MODEL_RUN.md').open('w', encoding='utf-8') as f:
        f.write(f'# Dataset5 Classification Run: {args.name}\n\n')
        f.write(f'- Dataset: `{dataset}`\n')
        f.write(f'- Device: {summary["gpu_name"] or "CPU"}\n')
        f.write(f'- Best weights: `{best}`\n')
        f.write(f'- Validation top-1: {summary["validation_top1"]:.4f}\n')
        f.write(f'- Validation top-5: {summary["validation_top5"]:.4f}\n')
        f.write(f'- Results CSV summary: `{results_summary}`\n\n')
        f.write('## Dataset counts\n\n```json\n')
        f.write(json.dumps(counts, indent=2))
        f.write('\n```\n')
    print('[INFO] Final summary:')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
