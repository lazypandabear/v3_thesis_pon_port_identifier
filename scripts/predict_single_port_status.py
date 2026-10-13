#!/usr/bin/env python3
"""Single-image classifier smoke test for NAP/PON port-status crops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path, help="Path to one port-crop image")
    ap.add_argument("--model", type=Path, default=Path("runs/classify/runs/classify/nap_port_status_feedback_loop_db_20260708/weights/best.pt"))
    ap.add_argument("--imgsz", type=int, default=192)
    ap.add_argument("--review-conf", type=float, default=0.85)
    ap.add_argument("--review-margin", type=float, default=0.15)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    model = YOLO(str(args.model))
    result = model.predict(str(args.image), imgsz=args.imgsz, verbose=False)[0]
    names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}
    probs = result.probs
    top = [int(i) for i in probs.top5[:3]]
    items = []
    for idx in top:
        items.append({"class_id": idx, "label": str(names[idx]), "confidence": float(probs.data[idx].item())})
    top1 = items[0]
    top2 = items[1] if len(items) > 1 else {"confidence": 0.0, "label": None}
    margin = float(top1["confidence"] - top2["confidence"])
    needs_review = bool(top1["confidence"] < args.review_conf or margin < args.review_margin)
    payload = {
        "image": str(args.image),
        "model": str(args.model),
        "imgsz": args.imgsz,
        "prediction": top1["label"],
        "confidence": top1["confidence"],
        "top2_label": top2["label"],
        "top2_confidence": top2["confidence"],
        "margin": margin,
        "needs_human_review": needs_review,
        "review_policy": {
            "confidence_threshold": args.review_conf,
            "margin_threshold": args.review_margin,
            "rule": "review if top1 confidence below threshold OR top1-top2 margin below threshold",
        },
        "top3": items,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Image: {payload['image']}")
        print(f"Prediction: {payload['prediction']} ({payload['confidence']:.2%})")
        print(f"Top-2: {payload['top2_label']} ({payload['top2_confidence']:.2%})")
        print(f"Margin: {payload['margin']:.2%}")
        print(f"Needs human review: {payload['needs_human_review']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
