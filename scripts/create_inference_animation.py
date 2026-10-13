#!/usr/bin/env python3
"""Create an explanatory animated MP4 showing the NAP inference pipeline."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_ROOT / "outputs/inference_animation_20260705_215447"
SRC_DIR = RUN_DIR / "source_inference"
IMAGE_PATH = PROJECT_ROOT / "dataset/test/20260705_215447.jpg"
JSON_PATH = SRC_DIR / "20260705_215447_result.json"
FOURPOINT_PATH = SRC_DIR / "20260705_215447_fourpoint.jpg"
STATUS_PATH = SRC_DIR / "20260705_215447_status.jpg"
OUT_PATH = RUN_DIR / "NAP_inference_explainer_20260705_215447.mp4"

W, H = 1280, 720
FPS = 24

COLORS = {
    "occupied": (60, 120, 255),              # BGR orange/red-ish
    "vacant_with_dustcap": (80, 220, 80),   # green
    "vacant_without_dustcap": (255, 180, 60),# cyan/blue-ish
    "no_crop": (180, 180, 180),
}
LABELS = {
    "occupied": "Occupied",
    "vacant_with_dustcap": "Vacant + dustcap",
    "vacant_without_dustcap": "Vacant no dustcap",
    "no_crop": "No crop",
}


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def fit_image(img: np.ndarray, box_w: int, box_h: int, bg=(16, 18, 24)) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(box_w / w, box_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv.resize(img, (nw, nh), interpolation=cv.INTER_AREA)
    canvas = np.full((box_h, box_w, 3), bg, dtype=np.uint8)
    x = (box_w - nw) // 2
    y = (box_h - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas, scale, x, y


def paste_fit(dst: np.ndarray, img: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[float, int, int]:
    fitted, s, ox, oy = fit_image(img, w, h)
    dst[y:y+h, x:x+w] = fitted
    return s, x + ox, y + oy


def put_text(img, text, org, scale=0.65, color=(245,245,245), thickness=1, max_width=None, line_gap=8):
    x, y = org
    if max_width is None:
        cv.putText(img, text, (x,y), cv.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv.LINE_AA)
        return y + int(28*scale) + line_gap
    words = text.split()
    line = ""
    for word in words:
        test = (line + " " + word).strip()
        tw, th = cv.getTextSize(test, cv.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
        if tw > max_width and line:
            cv.putText(img, line, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv.LINE_AA)
            y += th + line_gap + 8
            line = word
        else:
            line = test
    if line:
        cv.putText(img, line, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv.LINE_AA)
        y += cv.getTextSize(line, cv.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][1] + line_gap + 8
    return y


def rounded_panel(img, x, y, w, h, color=(28,31,42), alpha=0.92):
    overlay = img.copy()
    cv.rectangle(overlay, (x, y), (x+w, y+h), color, -1, cv.LINE_AA)
    cv.addWeighted(overlay, alpha, img, 1-alpha, 0, img)


def base_frame(title: str, subtitle: str | None = None) -> np.ndarray:
    frame = np.full((H, W, 3), (12, 14, 20), dtype=np.uint8)
    cv.rectangle(frame, (0, 0), (W, 74), (20, 27, 43), -1)
    cv.putText(frame, title, (34, 44), cv.FONT_HERSHEY_SIMPLEX, 0.92, (255,255,255), 2, cv.LINE_AA)
    if subtitle:
        cv.putText(frame, subtitle, (34, 66), cv.FONT_HERSHEY_SIMPLEX, 0.45, (180,200,230), 1, cv.LINE_AA)
    return frame


def draw_side_panel(frame, lines, x=875, y=98, w=370, h=570):
    rounded_panel(frame, x, y, w, h)
    yy = y + 42
    for kind, text in lines:
        if kind == "h":
            yy = put_text(frame, text, (x+24, yy), 0.68, (255,255,255), 2, w-48)
            yy += 6
        elif kind == "bullet":
            cv.circle(frame, (x+34, yy-6), 4, (88, 180, 255), -1, cv.LINE_AA)
            yy = put_text(frame, text, (x+50, yy), 0.50, (225,230,238), 1, w-74)
            yy += 2
        elif kind == "small":
            yy = put_text(frame, text, (x+24, yy), 0.45, (170,180,195), 1, w-48)
            yy += 4
        elif kind == "space":
            yy += int(text)


def draw_legend(frame, x=42, y=615):
    items = ["occupied", "vacant_with_dustcap", "vacant_without_dustcap"]
    xx = x
    for key in items:
        cv.rectangle(frame, (xx, y), (xx+24, y+16), COLORS[key], -1)
        cv.rectangle(frame, (xx, y), (xx+24, y+16), (255,255,255), 1)
        cv.putText(frame, LABELS[key], (xx+32, y+14), cv.FONT_HERSHEY_SIMPLEX, 0.46, (235,235,235), 1, cv.LINE_AA)
        xx += 235


def sort_key(port):
    # NP1_P1 -> (1,1)
    label = port["label"]
    a, b = label.replace("NP", "").split("_P")
    return int(a), int(b)


def draw_boxes_on_image(img, ports, limit=None, show_labels=False, line_thick=5):
    out = img.copy()
    ports_sorted = sorted(ports, key=sort_key)
    if limit is not None:
        ports_sorted = ports_sorted[:limit]
    for p in ports_sorted:
        x, y, w, h = p["bbox_2d"]
        color = COLORS.get(p.get("status"), (180, 180, 180))
        cv.rectangle(out, (x,y), (x+w, y+h), color, line_thick, cv.LINE_AA)
        if show_labels:
            txt = f"{p['label']} {p['status'].replace('_',' ')} {p['conf']:.2f}"
            cv.rectangle(out, (x, max(0,y-36)), (x+min(520, len(txt)*18), y), color, -1)
            cv.putText(out, txt, (x+8, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0,0,0), 2, cv.LINE_AA)
    return out


def add_frame(writer, img, repeats=1):
    for _ in range(repeats):
        writer.write(img)


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(JSON_PATH.read_text())
    original = cv.imread(str(IMAGE_PATH), cv.IMREAD_COLOR)
    fourpoint = cv.imread(str(FOURPOINT_PATH), cv.IMREAD_COLOR)
    status_img = cv.imread(str(STATUS_PATH), cv.IMREAD_COLOR)
    if original is None or fourpoint is None or status_img is None:
        raise SystemExit("Missing image input(s). Run test_fourpoint_and_port_status.py first.")
    ports = sorted(data["ports"], key=sort_key)
    counts = data["status_counts"]

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    writer = cv.VideoWriter(str(OUT_PATH), fourcc, FPS, (W, H))
    if not writer.isOpened():
        raise SystemExit("Could not open VideoWriter")

    # 1. Title / original image
    for i in range(FPS * 4):
        t = ease(i / (FPS * 4 - 1))
        frame = base_frame("How NAP Port Inference Works", "Input image: 20260705_215447.jpg")
        # subtle zoom by cropping original
        h, w = original.shape[:2]
        zoom = 1.0 + 0.08 * t
        cw, ch = int(w/zoom), int(h/zoom)
        cx, cy = w//2, h//2
        crop = original[max(0,cy-ch//2):min(h,cy+ch//2), max(0,cx-cw//2):min(w,cx+cw//2)]
        paste_fit(frame, crop, 36, 96, 795, 570)
        draw_side_panel(frame, [
            ("h", "Pipeline overview"),
            ("bullet", "Load the field photo captured by the mobile app."),
            ("bullet", "Detect the NAP side reference using four keypoints."),
            ("bullet", "Project the fixed 24-port layout."),
            ("bullet", "Crop each port ROI and classify its status."),
            ("bullet", "Return annotated image, counts, and confidence values."),
        ])
        add_frame(writer, frame)

    # 2. Pose detection / 4 points
    for i in range(FPS * 5):
        t = ease(i / (FPS * 5 - 1))
        frame = base_frame("Stage 1: Four-point NAP side detection", "The pose model finds TR, BR, BL, and TL reference points.")
        blended = cv.addWeighted(original, 1-t, fourpoint, t, 0)
        paste_fit(frame, blended, 36, 96, 795, 570)
        q = data["fourpoint"]["selected_metrics"]
        pose = data["pose"]
        draw_side_panel(frame, [
            ("h", "Detected geometry"),
            ("bullet", f"Object confidence: {pose['pose_object_confidence']:.4f}"),
            ("bullet", f"Minimum keypoint confidence: {pose['min_keypoint_confidence']:.4f}"),
            ("bullet", f"Geometry score: {q['score_lower_is_better']:.3f}"),
            ("bullet", f"Needs review: {q['needs_review']}"),
            ("space", "16"),
            ("small", "These four points become the geometric anchor for the entire fixed-port grid."),
        ])
        add_frame(writer, frame)

    # 3. ROI grid projection progressive
    for i in range(FPS * 6):
        t = ease(i / (FPS * 6 - 1))
        n = max(1, int(round(len(ports) * t)))
        frame = base_frame("Stage 2: Project the 24 expected port ROIs", "The app does not guess random boxes; it derives an ordered fixed layout.")
        roi_img = draw_boxes_on_image(original, ports, limit=n, show_labels=False, line_thick=7)
        paste_fit(frame, roi_img, 36, 96, 795, 570)
        draw_side_panel(frame, [
            ("h", f"Projected ROIs: {n}/24"),
            ("bullet", "Ports are ordered as NP1_P1 to NP3_P8."),
            ("bullet", "Each projected box becomes one classifier crop."),
            ("bullet", "Fixed layout helps preserve port identity and sequence."),
            ("space", "14"),
            ("small", "This is the geometry-aware part of the proposed method."),
        ])
        add_frame(writer, frame)

    # 4. Classification sweep
    for i in range(FPS * 7):
        t = ease(i / (FPS * 7 - 1))
        n = max(1, int(round(len(ports) * t)))
        frame = base_frame("Stage 3: Crop and classify each port", "The classifier predicts occupied, vacant with dustcap, or vacant without dustcap.")
        cls_img = draw_boxes_on_image(original, ports, limit=n, show_labels=True, line_thick=7)
        paste_fit(frame, cls_img, 36, 96, 795, 500)
        draw_legend(frame, 46, 630)
        current = ports[min(n-1, len(ports)-1)]
        draw_side_panel(frame, [
            ("h", "Current crop result"),
            ("bullet", f"Port: {current['label']}"),
            ("bullet", f"Prediction: {LABELS.get(current['status'], current['status'])}"),
            ("bullet", f"Confidence: {current['conf']:.3f}"),
            ("space", "12"),
            ("small", "The status results are accumulated into the final audit summary."),
        ])
        add_frame(writer, frame)

    # 5. Final overlay and counts
    for i in range(FPS * 6):
        t = ease(i / (FPS * 6 - 1))
        frame = base_frame("Stage 4: Final annotated inference result", "The app returns the overlay and machine-readable per-port result JSON.")
        # Fade from drawn boxes to actual status output from pipeline
        boxed = draw_boxes_on_image(original, ports, show_labels=False, line_thick=7)
        blended = cv.addWeighted(boxed, 1-t, status_img, t, 0)
        paste_fit(frame, blended, 36, 96, 795, 500)
        draw_legend(frame, 46, 630)
        draw_side_panel(frame, [
            ("h", "Result summary"),
            ("bullet", f"Occupied: {counts.get('occupied', 0)}"),
            ("bullet", f"Vacant with dustcap: {counts.get('vacant_with_dustcap', 0)}"),
            ("bullet", f"Vacant without dustcap: {counts.get('vacant_without_dustcap', 0)}"),
            ("bullet", "Total expected ports: 24"),
            ("space", "12"),
            ("small", "This result can be compared with the provisioning/NIMS record for audit or field guidance."),
        ])
        add_frame(writer, frame)

    # 6. Closing architecture card
    for i in range(FPS * 4):
        frame = base_frame("Inference flow used by the thesis prototype", "Computer vision-assisted NAP port audit")
        rounded_panel(frame, 80, 126, 1120, 455, (26,30,42), 0.95)
        steps = [
            ("1", "Input image", "Mobile app or test dataset photo"),
            ("2", "Four-point localization", "Find the NAP reference geometry"),
            ("3", "ROI generation", "Create 24 ordered port regions"),
            ("4", "Status classifier", "Predict per-port condition"),
            ("5", "Audit output", "Overlay, counts, JSON, guidance"),
        ]
        x0, y0 = 130, 285
        gap = 210
        for idx, (num, head, sub) in enumerate(steps):
            x = x0 + idx * gap
            cv.circle(frame, (x, y0), 46, (65, 145, 255), -1, cv.LINE_AA)
            cv.putText(frame, num, (x-13, y0+13), cv.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3, cv.LINE_AA)
            cv.putText(frame, head, (x-74, y0+86), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv.LINE_AA)
            put_text(frame, sub, (x-82, y0+118), 0.42, (185,195,210), 1, 164)
            if idx < len(steps)-1:
                cv.arrowedLine(frame, (x+55, y0), (x+gap-58, y0), (110, 210, 255), 3, cv.LINE_AA, tipLength=0.2)
        add_frame(writer, frame)

    writer.release()
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
