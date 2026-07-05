# click_points_ref_json.py
# Usage:
#   python -u click_points_ref_json.py --image data/nap_image/from_this_nap.jpg --out data/nap_image/points_ref.json

import cv2 as cv
import json
import argparse

# Labels you’ll click in order
LABELS = ["REF_A", "REF_B", "REF_C", "E", "REF_RIGHT_A", "REF_NEXT_A"]

def main():
    ap = argparse.ArgumentParser("Click REF points and save JSON")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    img = cv.imread(args.image, cv.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read {args.image}")

    h, w = img.shape[:2]
    scale = min(1800 / w, 1200 / h, 1.0)
    disp = cv.resize(img, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)

    pts = {}
    idx = 0
    draw = disp.copy()
    win = "Click Points (ENTER=save, ESC=cancel)"

    def on_mouse(event, x, y, flags, param):
        nonlocal idx, draw
        if event == cv.EVENT_LBUTTONDOWN and idx < len(LABELS):
            k = LABELS[idx]
            ox, oy = int(round(x / scale)), int(round(y / scale))
            pts[k] = [ox, oy]
            cv.circle(draw, (x, y), 6, (0, 0, 255), -1, cv.LINE_AA)
            cv.putText(draw, k, (x + 8, y - 8),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv.LINE_AA)
            idx += 1

    cv.namedWindow(win, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(win, on_mouse)

    while True:
        frame = draw.copy()
        nxt = LABELS[idx] if idx < len(LABELS) else "done"
        cv.putText(frame, f"Next: {nxt}", (12, 24),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA)
        cv.putText(frame, f"Preview scale {scale:.3f} (orig {w}x{h})",
                   (12, 50), cv.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv.LINE_AA)
        cv.imshow(win, frame)
        k = cv.waitKey(20) & 0xFF
        if k in (13, 10):  # Enter
            break
        if k == 27:  # Esc
            pts.clear()
            break

    cv.destroyWindow(win)

    if len(pts) == len(LABELS):
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(pts, f, indent=2)
        print(f"[OK] saved {args.out}")
    else:
        print("[WARN] not all points were clicked; JSON not saved")

if __name__ == "__main__":
    main()
