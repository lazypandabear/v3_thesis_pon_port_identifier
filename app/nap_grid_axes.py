# nap_grid_axes.py
# Python 3.10+
# pip install opencv-python numpy

from __future__ import annotations
import argparse, os, json, math
from dataclasses import dataclass
from typing import List, Tuple
import cv2 as cv
import numpy as np
from ultralytics import YOLO

# ----------------------------
# Dimensions (mm)
# ----------------------------
PORT_LEN_MM   = 13.0   # front-face width (X)
PORT_HT_MM    = 9.5    # front-face height (Y)
PORT_DEPTH_MM = 9.5    # side width (Z) — depth
H_GAP_MM      = 12.0   # gap between stacks (front X)
V_GAP_MM      = 3.0    # gap between rows (front Y)

# ----------------------------
# Camera intrinsics loader
# ----------------------------
@dataclass
class CameraIntrinsics:
    K: np.ndarray
    dist: np.ndarray
    image_size: Tuple[int,int]

    @staticmethod
    def from_npz_or_yaml(path: str) -> "CameraIntrinsics":
        if not os.path.isfile(path):
            # Enhanced error message to help locate the file
            d = os.path.dirname(path) or "."
            msg = f"Calibration file not found: {path}"
            if os.path.isdir(d):
                files = [f for f in os.listdir(d) if f.lower().endswith(('.npz','.yaml','.yml','.json','.xml'))]
                if files:
                    msg += f"\n  Found these potential calibration files in '{d}': {files}"
                else:
                    msg += f"\n  No calibration-like files found in '{d}'."
            else:
                msg += f"\n  Directory '{d}' does not exist."
            raise FileNotFoundError(msg)

        ext = os.path.splitext(path)[1].lower()
        if ext == ".npz":
            data = np.load(path, allow_pickle=True)
            files = list(data.files)

            def pick(keys, required=True):
                for k in keys:
                    if k in data.files:
                        return data[k]
                if required:
                    raise KeyError(f"None of {keys} found. Available keys: {files}")
                return None

            K = pick(["K","camera_matrix","cameraMatrix","mtx","camMatrix"])
            dist = pick(["dist","distCoeffs","distCoefficients","distortion","distCoeff"], required=False)
            if dist is None:
                dist = np.zeros(5, dtype=np.float64)
            w = int(data["image_width"]) if "image_width" in data.files else 0
            h = int(data["image_height"]) if "image_height" in data.files else 0
            return CameraIntrinsics(K=np.array(K, dtype=np.float64),
                                    dist=np.array(dist, dtype=np.float64).ravel(),
                                    image_size=(w,h))
        else:
            fs = cv.FileStorage(path, cv.FILE_STORAGE_READ)
            if not fs.isOpened():
                raise IOError(f"Cannot open calibration file: {path}")
            K = (fs.getNode("K").mat() or fs.getNode("camera_matrix").mat()
                 or fs.getNode("cameraMatrix").mat() or fs.getNode("mtx").mat()
                 or fs.getNode("camMatrix").mat())
            dist = (fs.getNode("dist").mat() or fs.getNode("distCoeffs").mat()
                    or fs.getNode("distCoeff").mat() or fs.getNode("distortion").mat())
            w = int(fs.getNode("image_width").real() or 0)
            h = int(fs.getNode("image_height").real() or 0)
            fs.release()
            if K is None:
                raise KeyError("No camera matrix found in YAML.")
            if dist is None:
                dist = np.zeros(5, dtype=np.float64)
            return CameraIntrinsics(K=np.array(K, dtype=np.float64),
                                    dist=np.array(dist, dtype=np.float64).ravel(),
                                    image_size=(w,h))

# ----------------------------
# Click UI with magnifier (fits to screen)
# ----------------------------
class ClickCollector:
    """
    Click the SIDE face of the RIGHT stack in this order:
    1) TOP-RIGHT  2) BOTTOM-RIGHT  3) BOTTOM-LEFT  4) TOP-LEFT
    """
    def __init__(self, img_bgr: np.ndarray, window="Pick SIDE Face (TR, BR, BL, TL)",
                 mag_size: int=160, zoom: int=5, fit=(1280,720)):
        self.orig = img_bgr
        self.window = window
        self.mag_size = mag_size
        self.zoom = zoom
        self.points: List[Tuple[int,int]] = []
        self.cursor = (0,0)

        self.scale, self.disp = self._fit(self.orig, fit)
        cv.namedWindow(self.window, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        cv.imshow(self.window, self.disp)
        cv.setMouseCallback(self.window, self._on_mouse)

        self.mag_name = "Magnifier (Top-Right)"
        cv.namedWindow(self.mag_name, cv.WINDOW_NORMAL)
        cv.resizeWindow(self.mag_name, mag_size*2, mag_size*2)

    @staticmethod
    def _fit(img, fit_hw):
        screen_w, screen_h = fit_hw
        h, w = img.shape[:2]
        s = min(screen_w / w, screen_h / h, 1.0)
        disp = cv.resize(img, (int(w*s), int(h*s)), interpolation=cv.INTER_AREA) if s < 1.0 else img.copy()
        return s, disp

    def _to_fullres(self, x, y):
        return int(round(x / self.scale)), int(round(y / self.scale))

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv.EVENT_MOUSEMOVE:
            self.cursor = (x,y)
        elif event == cv.EVENT_LBUTTONDOWN:
            X, Y = self._to_fullres(x,y)
            self.points.append((X,Y))

    def _draw_overlay(self):
        out = self.disp.copy()
        for i,(X,Y) in enumerate(self.points):
            x, y = int(X*self.scale), int(Y*self.scale)
            cv.circle(out, (x,y), 6, (0,255,255), -1, cv.LINE_AA)
            cv.putText(out, f"{i+1}", (x+8, y-8), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv.LINE_AA)

        msg1 = "Click SIDE face corners: TR, BR, BL, TL"
        msg2 = "Press ENTER to confirm / r to reset / Esc to cancel"
        for i, s in enumerate([msg1, msg2]):
            cv.putText(out, s, (20, 30+24*i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv.LINE_AA)
            cv.putText(out, s, (20, 30+24*i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv.LINE_AA)
        return out

    def _update_magnifier(self):
        x,y = self.cursor
        X,Y = self._to_fullres(x,y)
        hs = self.mag_size//self.zoom
        x0, y0 = max(0, X-hs), max(0, Y-hs)
        x1, y1 = min(self.orig.shape[1], X+hs), min(self.orig.shape[0], Y+hs)
        roi = self.orig[y0:y1, x0:x1]
        if roi.size == 0:
            roi = np.zeros((self.mag_size, self.mag_size, 3), dtype=np.uint8)
        mag = cv.resize(roi, (self.mag_size*2, self.mag_size*2), interpolation=cv.INTER_NEAREST)
        cy, cx = mag.shape[0]//2, mag.shape[1]//2
        cv.drawMarker(mag, (cx, cy), (0,255,0), markerType=cv.MARKER_CROSS, markerSize=20, thickness=1)
        cv.imshow(self.mag_name, mag)

    def collect(self) -> List[Tuple[int,int]]:
        while True:
            disp = self._draw_overlay()
            cv.imshow(self.window, disp)
            self._update_magnifier()
            key = cv.waitKey(20) & 0xFF
            if key in (10,13):  # Enter
                if len(self.points) == 4:
                    break
            elif key == ord('r'):
                self.points.clear()
            elif key == 27:
                self.points.clear()
                break
        cv.destroyWindow(self.window)
        cv.destroyWindow(self.mag_name)
        return self.points

# ----------------------------
# Geometry helpers
# ----------------------------

def _port_pixel_size(port: dict) -> Tuple[float, float]:
    """Estimate projected port width/height in pixels from a port face polygon."""
    face_pts = port.get("port_face_pts_2d") or []
    if len(face_pts) >= 4:
        pts = np.asarray(face_pts, dtype=np.float64).reshape(4, 2)
        # Existing order is projected TR, BR, BL, TL.
        tr, br, bl, tl = pts[:4]
        width = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
        height = 0.5 * (np.linalg.norm(tr - br) + np.linalg.norm(tl - bl))
        return max(1.0, float(width)), max(1.0, float(height))
    return 40.0, 30.0


def draw_guidance_arrow(
    und: np.ndarray,
    port_data_list: List[dict],
    arrow_to: str,
    offset_x_ports: float = 1.5,
    offset_y_ports: float = -0.8,
    arrow_color: Tuple[int, int, int] = (0, 0, 220),
) -> np.ndarray:
    """
    Draw a mobile-style guidance arrow on the clean undistorted image.

    The arrow start point is computed from the selected port center plus a
    configurable offset measured in average projected port dimensions:

        start = center + (offset_x_ports * avgPortWidthPx,
                          offset_y_ports * avgPortHeightPx)

    This mirrors the Flutter guideOffset tuning workflow, so this desktop tool
    can be used to measure/test values such as Offset(1.5*w, -0.8*h).
    """
    target = next((p for p in port_data_list if str(p.get("label", "")).upper() == arrow_to.upper()), None)
    if target is None:
        valid = ", ".join(str(p.get("label")) for p in port_data_list)
        raise ValueError(f"Port label for --arrow_to not found: {arrow_to}. Valid labels: {valid}")

    img = und.copy()
    h, w = img.shape[:2]

    center = target.get("port_center_2d")
    face_pts = target.get("port_face_pts_2d")
    if center is None:
        return img

    cx, cy = float(center[0]), float(center[1])

    sizes = [_port_pixel_size(p) for p in port_data_list]
    avg_port_width_px = float(np.mean([s[0] for s in sizes])) if sizes else 40.0
    avg_port_height_px = float(np.mean([s[1] for s in sizes])) if sizes else 30.0
    selected_w_px, selected_h_px = _port_pixel_size(target)

    if face_pts and len(face_pts) >= 3:
        pts = np.array(face_pts, dtype=np.int32).reshape(-1, 1, 2)
        overlay = img.copy()
        cv.fillPoly(overlay, [pts], (0, 220, 220), lineType=cv.LINE_AA)
        img = cv.addWeighted(overlay, 0.30, img, 0.70, 0)
        cv.polylines(img, [pts], True, arrow_color, 2, cv.LINE_AA)

    sx = cx + (offset_x_ports * avg_port_width_px)
    sy = cy + (offset_y_ports * avg_port_height_px)
    sx = float(np.clip(sx, 12, w - 12))
    sy = float(np.clip(sy, 12, h - 12))

    dx, dy = cx - sx, cy - sy
    length = max(1.0, (dx * dx + dy * dy) ** 0.5)
    gap = max(8.0, min(selected_w_px, selected_h_px) * 0.35)
    tx = float(cx - dx / length * gap)
    ty = float(cy - dy / length * gap)

    cv.arrowedLine(
        img,
        (int(round(sx)), int(round(sy))),
        (int(round(tx)), int(round(ty))),
        arrow_color,
        3,
        cv.LINE_AA,
        tipLength=0.22,
    )
    cv.circle(img, (int(round(cx)), int(round(cy))), 5, arrow_color, -1, cv.LINE_AA)

    label = (
        f"{target['label']}  offset=({offset_x_ports:.2f}w, {offset_y_ports:.2f}h)  "
        f"avg=({avg_port_width_px:.1f}px,{avg_port_height_px:.1f}px)"
    )
    cv.putText(img, label, (20, 36), cv.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(img, label, (20, 36), cv.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv.LINE_AA)

    target["guidance_arrow"] = {
        "offset_x_ports": float(offset_x_ports),
        "offset_y_ports": float(offset_y_ports),
        "avg_port_width_px": round(avg_port_width_px, 3),
        "avg_port_height_px": round(avg_port_height_px, 3),
        "selected_port_width_px": round(selected_w_px, 3),
        "selected_port_height_px": round(selected_h_px, 3),
        "center_px": [round(cx, 3), round(cy, 3)],
        "start_px": [round(sx, 3), round(sy, 3)],
        "tip_px": [round(tx, 3), round(ty, 3)],
    }
    print(
        "[GUIDE] "
        f"{target['label']} center=({cx:.1f},{cy:.1f}) "
        f"start=({sx:.1f},{sy:.1f}) tip=({tx:.1f},{ty:.1f}) "
        f"avgPort=({avg_port_width_px:.1f}px,{avg_port_height_px:.1f}px) "
        f"guideOffset=Offset({offset_x_ports}*avgPortWidthPx, {offset_y_ports}*avgPortHeightPx)"
    )

    return img

def undistort(img: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    h,w = img.shape[:2]
    newK, _ = cv.getOptimalNewCameraMatrix(K, dist, (w,h), 0)
    map1, map2 = cv.initUndistortRectifyMap(K, dist, None, newK, (w,h), cv.CV_16SC2)
    return cv.remap(img, map1, map2, cv.INTER_LINEAR)

# The annotated/predicted side-face quad nominally spans exactly the 12 port
# rows, but hand-clicked (and pose-predicted) bottom corners carry noise.
# Measured over all 60 validation images by fitting the projected grid to
# direct-detector port boxes (see session notes / test_port_guidance_fourpoint):
# implied bottom margin median = +0.8mm, per-image spread roughly -1.5..+2.6mm
# (45/60 validation images, detector-anchored rank pairing). The annotated quad
# therefore spans the port rows almost exactly; the constant corrects the small
# systematic part and runtime detector-anchored refinement in run_full_audit.py
# absorbs the per-image noise.
SIDE_TOP_MARGIN_MM = 0.0
SIDE_BOTTOM_MARGIN_MM = 1.0

def side_plane_corners_mm(
    rows: int,
    top_margin_mm: float | None = None,
    bottom_margin_mm: float | None = None,
) -> np.ndarray:
    """
    SIDE face (right stack). World axes:
      Y: down, Z: left across side width, X: out of the side plane.
    Plane is X=0. Order: TR, BR, BL, TL.

    The returned corners are the annotated side-face quad's corners in the
    port-grid frame (row 0 top edge at y=0): the quad top sits top_margin_mm
    above the first port row and the quad bottom sits bottom_margin_mm below
    the last port row.
    """
    tm = SIDE_TOP_MARGIN_MM if top_margin_mm is None else top_margin_mm
    bm = SIDE_BOTTOM_MARGIN_MM if bottom_margin_mm is None else bottom_margin_mm
    H_tot = rows*PORT_HT_MM + (rows-1)*V_GAP_MM
    W_side = PORT_DEPTH_MM
    TR = (0.0, -tm,          0.0)
    BR = (0.0, H_tot + bm,   0.0)
    BL = (0.0, H_tot + bm,   W_side)
    TL = (0.0, -tm,          W_side)
    return np.array([TR, BR, BL, TL], dtype=np.float64)

def _solve_pnp(obj3d: np.ndarray, img2d: np.ndarray, K: np.ndarray, dist: np.ndarray):
    assert obj3d.shape[0] == img2d.shape[0] >= 4
    ok, rvec, tvec = cv.solvePnP(obj3d, img2d, K, dist, flags=cv.SOLVEPNP_ITERATIVE)
    if not ok:
        ok, rvec, tvec = cv.solvePnP(obj3d, img2d, K, dist, flags=cv.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            raise RuntimeError("solvePnP failed.")
    return rvec, tvec


def _axis_angle_rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    """Return a 3x3 rotation matrix for a local object-axis adjustment."""
    a = math.radians(float(degrees))
    c, s = math.cos(a), math.sin(a)
    axis = axis.lower()
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    raise ValueError(f"Unknown axis: {axis}")


def adjust_rvec_local_axes(rvec: np.ndarray, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> np.ndarray:
    """
    Apply small manual pose corrections around the NAP/object local axes.

    OpenCV uses X_camera = R * X_object + t.  Post-multiplying by the manual
    delta rotates the object geometry in its own local coordinate system, which
    is convenient for hand-calibrating a nearly-correct pose from 4 clicked
    points without moving the clicked anchor points themselves.
    """
    R, _ = cv.Rodrigues(rvec)
    R_delta = (
        _axis_angle_rotation_matrix("x", rx_deg)
        @ _axis_angle_rotation_matrix("y", ry_deg)
        @ _axis_angle_rotation_matrix("z", rz_deg)
    )
    adjusted, _ = cv.Rodrigues(R @ R_delta)
    return adjusted


def rotate_points_2d(points: np.ndarray, center: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate projected image-space geometry around a pixel center."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if abs(float(degrees)) < 1e-9:
        return pts.copy()
    a = math.radians(float(degrees))
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    ctr = np.asarray(center, dtype=np.float64).reshape(1, 2)
    return ((pts - ctr) @ R.T) + ctr


def rotate_axis_2d(axis: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate a 2D unit axis by degrees and return it normalized."""
    if abs(float(degrees)) < 1e-9:
        return _unit_vec(axis)
    rotated = rotate_points_2d(np.asarray(axis, dtype=np.float64).reshape(1, 2), np.zeros(2), degrees)[0]
    return _unit_vec(rotated)


# ===== Numbering FIX =====
def labels_right_then_left_by_8(cols:int, rows:int) -> List[str]:
    """
    Stack 1 = RIGHT column, top→bottom.
    Stack 2 = LEFT  column, top→bottom.
    Splitter groups of 8 (NP1_P1..NP1_P8, NP2_..., NP3_...).
    After finishing RIGHT 12 rows, continue at LEFT top.
    """
    total = cols*rows
    labels = []
    idx = 0
    # c=0 → RIGHT, c=1 → LEFT (we will auto-swap if pose flips; see overlay)
    for c in range(cols):          # right stack first, then left
        for r in range(rows):      # top → bottom
            split = idx // 8 + 1
            p = idx % 8 + 1
            labels.append(f"NP{split}_P{p}")
            idx += 1
    return labels


ROI_EXT_MM = 35.0  # extension to include FIC/dustcap (tune: 25–45mm)
ROI_WANT_IMAGE_DIR = "right"  # "right" or "left" depending where FIC appears in the image

# Classification/FIC ROI policy:
# NAP geometry is deterministic: 12 port rows with the same physical layout.
# The side-face pose gives the row angle; each classifier/FIC ROI should stay in
# the same local row band instead of growing from a free-form projected depth box.
#
# Policy:
#   - ROI local horizontal axis follows TL→TR / BL→BR from the 4 keypoints.
#   - ROI local height equals the projected height of that specific port row.
#   - ROI local width is deterministic from that same port height.
#   - PnP depth projection is used only to choose which side to extend toward,
#     not to determine ROI size. This prevents row/neighbor overlap.
# Slightly wider than the port row height so the crop reaches the FIC tip and
# includes a small beginning segment of the drop cable, while still staying
# deterministic from the projected port height.
ROI_WIDTH_TO_PORT_HEIGHT_RATIO = 3.05
ROI_HEIGHT_TO_PORT_HEIGHT_RATIO = 1.15

def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float64)
    return np.array(v, dtype=np.float64) / n

def roi_axis_from_side_points(pts_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return one global ROI axis from the 4 side-face keypoints.

    Kept for backward compatibility only.  For per-port ROI generation, prefer
    roi_axis_from_side_points_at_fraction(...), because the top and bottom side
    edges are often not parallel in the image.  A single averaged angle can look
    visibly off from both TL→TR and BL→BR.
    """
    return roi_axis_from_side_points_at_fraction(pts_img, 0.5)


def roi_axis_from_side_points_at_fraction(pts_img: np.ndarray, y_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return local ROI axes at a specific vertical position on the side face.

    Keypoint order is TR, BR, BL, TL.  The ROI horizontal axis follows the
    side-face row angle at y_fraction:
      - 0.0 -> exactly TL→TR
      - 1.0 -> exactly BL→BR
      - between -> interpolated side-face row direction

    This fixes the visible angle mismatch caused by using one averaged angle for
    every port row when the detected top and bottom side-face edges are not
    parallel due to perspective or keypoint noise.
    """
    pts = np.asarray(pts_img, dtype=np.float64).reshape(4, 2)
    tr, br, bl, tl = pts
    f = float(np.clip(y_fraction, 0.0, 1.0))
    right = tr + f * (br - tr)
    left = tl + f * (bl - tl)
    u = _unit_vec(right - left)  # local TL/BL -> TR/BR at this row
    v = np.array([-u[1], u[0]], dtype=np.float64)
    return u, v

def rotated_roi_crop(img_bgr: np.ndarray, roi_poly_2d, border_value=(0, 0, 0)) -> np.ndarray:
    """Perspective-warp a rotated ROI polygon to a rectangular classifier crop.

    roi_poly_2d order must be: top-left, top-right, bottom-right, bottom-left
    in the ROI's own local coordinate system.
    """
    poly = np.asarray(roi_poly_2d, dtype=np.float32).reshape(4, 2)
    width = int(round(max(np.linalg.norm(poly[1] - poly[0]), np.linalg.norm(poly[2] - poly[3]))))
    height = int(round(max(np.linalg.norm(poly[3] - poly[0]), np.linalg.norm(poly[2] - poly[1]))))
    width = max(1, width)
    height = max(1, height)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv.getPerspectiveTransform(poly, dst)
    return cv.warpPerspective(
        img_bgr, M, (width, height),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=border_value,
    )

model = YOLO(r"runs/pose/nap_side_face_pose_gpu/weights/best.pt")

def detect_side_points(image_bgr):
    res = model.predict(image_bgr, imgsz=640, conf=0.25, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints) == 0:
        return None
    kpts = res.keypoints.xy[0].cpu().numpy()  # (4,2) order must match your label order
    return kpts.tolist()

# ----------------------------
# Main overlay: SIDE → FRONT
# ----------------------------
def overlay_ports_from_side(
    img_bgr: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    cols:int=2,
    rows:int=12,
    draw_depth: bool=True,
    side_points: np.ndarray | None = None,
    arrow_to: str | None = None,  # port label to highlight, e.g. "NP1_P5"
    force_click_geometry: bool = False,
    guide_offset_x_ports: float = 1.5,
    guide_offset_y_ports: float = -0.8,
    pose_rx_deg: float = 0.0,
    pose_ry_deg: float = 0.0,
    pose_rz_deg: float = 0.0,
    geometry_angle_deg: float = 0.0,
    roi_angle_offset_deg: float = 0.0,
) -> Tuple[np.ndarray, List[dict], dict]:
    und = undistort(img_bgr, K, dist)

    # Geometry is drawn/exported on the clean undistorted image (`und`).
    # Therefore all PnP solving and projections below must use the same camera
    # frame: newK with zero distortion.  Using original K/dist here produces a
    # systematic horizontal offset in CVAT because the polygons are projected in
    # distorted/original-image coordinates but displayed on undistorted images.
    _h_und, _w_und = und.shape[:2]
    _newK, _ = cv.getOptimalNewCameraMatrix(K, dist, (_w_und, _h_und), 0)
    K_geom = _newK
    dist_geom = np.zeros((5, 1), dtype=np.float64)

    # If points are provided by the caller, use them. Otherwise detect/ask.
    # Do not overwrite caller-provided points; run_full_audit.py already predicts them.
    # --click_geometry forces manual TR, BR, BL, TL corner picking even if YOLO can detect points.
    if side_points is None and not force_click_geometry:
        side_points = detect_side_points(und)

    if side_points is not None:
        pts_img = np.array(side_points, dtype=np.float64)
    else:
        clicker = ClickCollector(und)
        pts_img = clicker.collect()
        if len(pts_img) != 4:
            raise RuntimeError("Need exactly 4 clicks (TR, BR, BL, TL) on the SIDE face.")
        pts_img = np.array(pts_img, dtype=np.float64)

    # Pose from SIDE plane
    obj_side = side_plane_corners_mm(rows)
    rvec, tvec = _solve_pnp(obj_side, pts_img, K_geom, dist_geom)
    if any(abs(v) > 1e-9 for v in (pose_rx_deg, pose_ry_deg, pose_rz_deg)):
        rvec = adjust_rvec_local_axes(rvec, pose_rx_deg, pose_ry_deg, pose_rz_deg)
        print(
            "[CALIB] Applied local pose angle adjustment: "
            f"rx={pose_rx_deg:.3f}°, ry={pose_ry_deg:.3f}°, rz={pose_rz_deg:.3f}°"
        )

    # Optional final 2D image-space geometry angle adjustment.  This is useful
    # when the 3D pose is close but the rendered overlay/arrow needs a small
    # clockwise/counter-clockwise correction for manual offset measurement.
    geometry_center_px = np.mean(pts_img.reshape(-1, 2), axis=0)

    def _geom_pts(points: np.ndarray) -> np.ndarray:
        return rotate_points_2d(points, geometry_center_px, geometry_angle_deg)

    if abs(geometry_angle_deg) > 1e-9:
        print(
            "[CALIB] Applied image-space geometry angle adjustment: "
            f"{geometry_angle_deg:.3f}° around ({geometry_center_px[0]:.1f}, {geometry_center_px[1]:.1f})"
        )

    #Projects a small “probe” step in +Z and -Z
    def cuboid_port_roi(x0, x1, y0, y1, z_ext):
    # 8 corners: front face z=0, extended face z=z_ext
        return np.array([
            [x0, y0, 0.0],
            [x0, y1, 0.0],
            [x1, y1, 0.0],
            [x1, y0, 0.0],
            [x0, y0, z_ext],
            [x0, y1, z_ext],
            [x1, y1, z_ext],
            [x1, y0, z_ext],
        ], dtype=np.float64)
    
    def choose_z_ext_sign(center3d: np.ndarray) -> float:
        base = np.array([center3d], dtype=np.float64)

        tip_pos = np.array([center3d + np.array([0.0, 0.0, +ROI_EXT_MM])], dtype=np.float64)

        b2d, _ = cv.projectPoints(base, rvec, tvec, K_geom, dist_geom)
        p2d, _ = cv.projectPoints(tip_pos, rvec, tvec, K_geom, dist_geom)
        b2d = _geom_pts(b2d.reshape(1, 2))
        p2d = _geom_pts(p2d.reshape(1, 2))

        bx = float(b2d.reshape(2)[0])
        px = float(p2d.reshape(2)[0])

        # "Right" means larger image x; "Left" means smaller image x.
        if ROI_WANT_IMAGE_DIR == "right":
            return +ROI_EXT_MM if (px > bx) else -ROI_EXT_MM
        else:
            return +ROI_EXT_MM if (px < bx) else -ROI_EXT_MM

    side_face_h_mm = rows * PORT_HT_MM + (rows - 1) * V_GAP_MM

    def fic_aligned_roi(port_pts2d: np.ndarray, center3d: np.ndarray, z_ext: float):
        """
        Build a classifier/FIC ROI anchored to the projected port rectangle.

        The ROI is no longer image-axis aligned.  Its local horizontal axis is
        inherited from the initial four side-face keypoints at this port row:
        top rows follow TL→TR, bottom rows follow BL→BR, and middle rows use the
        interpolated side-face row angle.  This avoids the visible mismatch that
        happens when one global averaged angle is applied to every row.
        """
        pts = np.asarray(port_pts2d, dtype=np.float64).reshape(-1, 2)

        # Use the side-face angle at this exact port row.  This makes top rows
        # match TL→TR, bottom rows match BL→BR, and middle rows follow the
        # interpolated side-face direction instead of one global averaged angle.
        y_fraction = float(center3d[1] / max(1e-6, side_face_h_mm))
        u, v = roi_axis_from_side_points_at_fraction(pts_img, y_fraction)
        total_roi_angle = float(geometry_angle_deg) + float(roi_angle_offset_deg)
        if abs(total_roi_angle) > 1e-9:
            u = rotate_axis_2d(u, total_roi_angle)
            v = rotate_axis_2d(v, total_roi_angle)

        # Project port corners into the ROI's local axes.
        proj_u = pts @ u
        proj_v = pts @ v
        u0, u1 = float(np.min(proj_u)), float(np.max(proj_u))
        v0, v1 = float(np.min(proj_v)), float(np.max(proj_v))

        base = np.array([center3d], dtype=np.float64)
        tip = np.array([center3d + np.array([0.0, 0.0, z_ext], dtype=np.float64)], dtype=np.float64)
        b2d, _ = cv.projectPoints(base, rvec, tvec, K_geom, dist_geom)
        t2d, _ = cv.projectPoints(tip, rvec, tvec, K_geom, dist_geom)
        b = _geom_pts(b2d.reshape(1, 2))[0]
        t = _geom_pts(t2d.reshape(1, 2))[0]

        # Deterministic ROI sizing:
        # Use the projected height of this port row as the single scale source.
        # This keeps all 12 row ROIs in their own local bands and avoids overlap
        # caused by perspective/depth-extension estimates.
        port_w = max(1.0, u1 - u0)
        port_h = max(1.0, v1 - v0)
        roi_w = max(port_w, port_h * ROI_WIDTH_TO_PORT_HEIGHT_RATIO)
        roi_h = port_h * ROI_HEIGHT_TO_PORT_HEIGHT_RATIO

        # Extension direction is measured along the ROI local horizontal axis,
        # but the magnitude is fixed by port_h instead of projected depth.
        du = float(np.dot(t - b, u))
        vc = 0.5 * (v0 + v1)
        rv0, rv1 = vc - 0.5 * roi_h, vc + 0.5 * roi_h

        if du >= 0:
            ru0, ru1 = u0, u0 + roi_w
        else:
            ru0, ru1 = u1 - roi_w, u1

        # Polygon order: top-left, top-right, bottom-right, bottom-left in ROI coordinates.
        poly = np.array([
            (ru0 * u) + (rv0 * v),
            (ru1 * u) + (rv0 * v),
            (ru1 * u) + (rv1 * v),
            (ru0 * u) + (rv1 * v),
        ], dtype=np.float64)

        x, y, bw, bh = cv.boundingRect(np.round(poly).astype(np.int32))
        return int(x), int(y), int(bw), int(bh), np.round(poly, 2).tolist()

    # FRONT columns X ranges — RIGHT (Stack 1) shares edge with side (x=0)
    col_right_x0 = 0.0
    col_right_x1 = PORT_LEN_MM
    col_left_x0  = PORT_LEN_MM + H_GAP_MM
    col_left_x1  = col_left_x0 + PORT_LEN_MM

    row_step = PORT_HT_MM + V_GAP_MM
    font = cv.FONT_HERSHEY_SIMPLEX
    labels = labels_right_then_left_by_8(cols, rows)

    def rect_front(x0,x1,y0,y1):
        # order: TR, BR, BL, TL (to match drawing convention)
        return np.array([
            [x0, y0, 0.0],
            [x0, y1, 0.0],
            [x1, y1, 0.0],
            [x1, y0, 0.0],
        ], dtype=np.float64)

    # --- AUTO safeguard: if pose flips horizontally, ensure "Stack 1" is the visually rightmost ---
    # Compare image x of the centers of top cells for both columns and pick order accordingly.
    top_y0, top_y1 = 0.0, PORT_HT_MM
    right_top = np.array([[(col_right_x0+col_right_x1)/2.0, (top_y0+top_y1)/2.0, 0.0]], np.float64)
    left_top  = np.array([[(col_left_x0 +col_left_x1 )/2.0, (top_y0+top_y1)/2.0, 0.0]], np.float64)
    rt2d,_ = cv.projectPoints(right_top, rvec, tvec, K_geom, dist_geom)
    lt2d,_ = cv.projectPoints(left_top,  rvec, tvec, K_geom, dist_geom)
    rt2d = _geom_pts(rt2d.reshape(1, 2))
    lt2d = _geom_pts(lt2d.reshape(1, 2))
    right_is_visual_right = rt2d.reshape(2)[0] > lt2d.reshape(2)[0]

    # Column world definitions mapped to drawing order (Stack 1 first)
    if right_is_visual_right:
        col_defs = [(col_right_x0, col_right_x1), (col_left_x0, col_left_x1)]   # RIGHT then LEFT
    else:
        # swap if projection inverted (rare but possible depending on pose)
        col_defs = [(col_left_x0, col_left_x1), (col_right_x0, col_right_x1)]

    out = und.copy()
    port_data_list = []
    idx = 0
    for c in range(cols):       # Stack 1 then Stack 2
        x0, x1 = col_defs[c]
        for r in range(rows):   # top → bottom
            y0 = r * row_step
            y1 = y0 + PORT_HT_MM

            rect3d = rect_front(x0,x1,y0,y1)
            pts2d, _ = cv.projectPoints(rect3d, rvec, tvec, K_geom, dist_geom)
            pts2d = np.round(_geom_pts(pts2d.reshape(-1, 2))).astype(int)
            cv.polylines(out, [pts2d], True, (0,255,0), 2, cv.LINE_AA)
            
            # Calculate 2D Bounding Box for Status Classification Model.
            # Anchor the FIC/dustcap ROI to the initial projected port row, then
            # extend sideways toward the likely connector location.
            center3d = np.array([ (x0+x1)/2.0, (y0+y1)/2.0, 0.0 ], dtype=np.float64)
            z_ext = choose_z_ext_sign(center3d)
            bx, by, bw, bh, roi_poly = fic_aligned_roi(pts2d, center3d, z_ext)


            # label at center (column-major, grouped by 8)
            center3d = np.array([ (x0+x1)/2.0, (y0+y1)/2.0, 0.0 ], dtype=np.float64)
            c2d, _ = cv.projectPoints(np.array([center3d]), rvec, tvec, K_geom, dist_geom)
            c2d_geom = _geom_pts(c2d.reshape(1, 2))
            cx, cy = c2d_geom.reshape(2).astype(int)
            lbl = labels[idx]
            cv.putText(out, lbl, (cx-18, cy+6), font, 0.5, (0,0,0), 3, cv.LINE_AA)
            cv.putText(out, lbl, (cx-18, cy+6), font, 0.5, (255,255,255), 1, cv.LINE_AA)

            # Use the same displayed geometry coordinates for JSON/guidance so the
            # saved arrow image matches what you calibrated visually.
            _cx_und, _cy_und = c2d_geom.reshape(2)
            _pts2d_und = pts2d.astype(np.float64)
            port_data_list.append({
                "label": lbl,
                "x": float(center3d[0]),
                "y": float(center3d[1]),
                "z": float(center3d[2]),
                "bbox_2d": [int(bx), int(by), int(bw), int(bh)],
                "roi_poly_2d": roi_poly,
                "port_center_2d": [round(float(_cx_und)), round(float(_cy_und))],
                "port_face_pts_2d": [[round(float(p[0])), round(float(p[1]))] for p in _pts2d_und],
            })

            if draw_depth:
                base  = center3d
                tip = center3d + np.array([0.0, 0.0, z_ext], dtype=np.float64)
                b2, _ = cv.projectPoints(np.array([base]), rvec, tvec, K_geom, dist_geom)
                t2, _ = cv.projectPoints(np.array([tip]),  rvec, tvec, K_geom, dist_geom)
                b = tuple(np.round(_geom_pts(b2.reshape(1, 2))[0]).astype(int))
                t = tuple(np.round(_geom_pts(t2.reshape(1, 2))[0]).astype(int))
                cv.arrowedLine(out, b, t, (0,200,255), 2, tipLength=0.25)

            idx += 1

    # show the clicked SIDE quad
    cv.polylines(out, [pts_img.astype(int)], True, (50,200,255), 2, cv.LINE_AA)

    # Annotate stacks (bottom)
    h, w = out.shape[:2]
    cv.putText(out, "Stack 1 (Right)", (30, h-40), font, 0.7, (0,0,0), 3, cv.LINE_AA)
    cv.putText(out, "Stack 1 (Right)", (30, h-40), font, 0.7, (255,255,255), 1, cv.LINE_AA)
    cv.putText(out, "Stack 2 (Left)",  (30, h-12), font, 0.7, (0,0,0), 3, cv.LINE_AA)
    cv.putText(out, "Stack 2 (Left)",  (30, h-12), font, 0.7, (255,255,255), 1, cv.LINE_AA)

    pose_data = {
        "rvec": rvec.flatten().tolist(),
        "tvec": tvec.flatten().tolist(),
        "manual_calibration": {
            "pose_rx_deg": float(pose_rx_deg),
            "pose_ry_deg": float(pose_ry_deg),
            "pose_rz_deg": float(pose_rz_deg),
            "geometry_angle_deg": float(geometry_angle_deg),
            "roi_angle_offset_deg": float(roi_angle_offset_deg),
            "geometry_center_px": [round(float(geometry_center_px[0]), 3), round(float(geometry_center_px[1]), 3)],
        },
        "_clean_und": und,  # clean undistorted frame; callers may pop this
    }

    if arrow_to:
        pose_data["_guidance_img"] = draw_guidance_arrow(
            und,
            port_data_list,
            arrow_to,
            offset_x_ports=guide_offset_x_ports,
            offset_y_ports=guide_offset_y_ports,
        )

    return out, port_data_list, pose_data

# ----------------------------
# Export port crops
# ----------------------------
def export_port_crops(
    img_bgr: np.ndarray,
    ports: List[dict],
    image_path: str,
    out_dir: str
):
    os.makedirs(out_dir, exist_ok=True)

    h, w = img_bgr.shape[:2]
    base = os.path.splitext(os.path.basename(image_path))[0]

    for p in ports:
        if "roi_poly_2d" in p:
            crop = rotated_roi_crop(img_bgr, p["roi_poly_2d"])
        else:
            x, y, bw, bh = p["bbox_2d"]

            # clip safely
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(w, x + bw)
            y1 = min(h, y + bh)
            crop = img_bgr[y0:y1, x0:x1]

        if crop.size == 0:
            continue

        fname = f"{base}__{p['label']}.jpg"
        cv.imwrite(os.path.join(out_dir, fname), crop)



# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Click SIDE face; infer FRONT 2x12 with margins.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--no_depth", action="store_true")
    ap.add_argument("--save", default="")
    ap.add_argument("--export_json", default="", help="Path to save 3D data (pose + port coords)")
    ap.add_argument("--fitw", type=int, default=1280)
    ap.add_argument("--fith", type=int, default=720)
    ap.add_argument("--export_crops",default="",help="Directory to auto-export per-port ROI crops")
    ap.add_argument("--no_ui", action="store_true", help="Disable imshow/waitKey for batch runs")
    ap.add_argument(
        "--click_geometry",
        action="store_true",
        help="Force manual TR, BR, BL, TL side-face clicks instead of YOLO keypoint detection",
    )
    ap.add_argument(
        "--arrow_to",
        default="",
        help="Optional port label to highlight with a mobile-style guidance arrow, e.g. NP2_P5",
    )
    ap.add_argument(
        "--guide_offset_x_ports",
        type=float,
        default=1.5,
        help="Arrow start X offset in average port widths; Flutter equivalent: guideOffset.dx / avgPortWidthPx",
    )
    ap.add_argument(
        "--guide_offset_y_ports",
        type=float,
        default=-0.8,
        help="Arrow start Y offset in average port heights; Flutter equivalent: guideOffset.dy / avgPortHeightPx",
    )
    ap.add_argument(
        "--save_guidance",
        default="",
        help="Optional path to save the clean guidance image with only the selected-port arrow",
    )
    ap.add_argument(
        "--pose_rx_deg",
        type=float,
        default=0.0,
        help="Manual pose correction in degrees around NAP local X axis; use small +/- values to calibrate projection",
    )
    ap.add_argument(
        "--pose_ry_deg",
        type=float,
        default=0.0,
        help="Manual pose correction in degrees around NAP local Y axis; use small +/- values to calibrate projection",
    )
    ap.add_argument(
        "--pose_rz_deg",
        type=float,
        default=0.0,
        help="Manual pose correction in degrees around NAP local Z axis; use small +/- values to calibrate projection",
    )
    ap.add_argument(
        "--geometry_angle_deg",
        type=float,
        default=0.0,
        help="Rotate the final displayed 2D geometry/arrow around the clicked side-face center in degrees; useful for quick manual visual alignment",
    )
    ap.add_argument(
        "--roi_angle_offset_deg",
        type=float,
        default=0.0,
        help="Extra 2D angle offset in degrees for FIC/connector ROI crop polygons only; combines with --geometry_angle_deg",
    )


    args = ap.parse_args()

    try:
        intr = CameraIntrinsics.from_npz_or_yaml(args.calib)
    except Exception:
        if args.calib.lower().endswith(".npz"):
            try:
                data = np.load(args.calib); print("[Loader] .npz keys:", list(data.files))
            except Exception: pass
        raise

    img = cv.imread(args.image, cv.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read image: {args.image}")

    out, port_data, pose_data = overlay_ports_from_side(
        img_bgr=img,
        K=intr.K,
        dist=intr.dist,
        cols=args.cols,
        rows=args.rows,
        draw_depth=not args.no_depth,
        arrow_to=args.arrow_to or None,
        force_click_geometry=args.click_geometry,
        guide_offset_x_ports=args.guide_offset_x_ports,
        guide_offset_y_ports=args.guide_offset_y_ports,
        pose_rx_deg=args.pose_rx_deg,
        pose_ry_deg=args.pose_ry_deg,
        pose_rz_deg=args.pose_rz_deg,
        geometry_angle_deg=args.geometry_angle_deg,
        roi_angle_offset_deg=args.roi_angle_offset_deg,
    )
    if args.export_crops:
        export_port_crops(
            img_bgr=img,
            ports=port_data,
            image_path=args.image,
            out_dir=args.export_crops
        )
        print(f"[OK] Exported {len(port_data)} port crops to {args.export_crops}")

    guidance_img = pose_data.get("_guidance_img")
    if args.save_guidance:
        if guidance_img is None:
            raise ValueError("--save_guidance requires --arrow_to NPx_Py")
        cv.imwrite(args.save_guidance, guidance_img)
        print(f"[OK] Saved guidance image to {args.save_guidance}")

    if args.save:
        cv.imwrite(args.save, out)
        print(f"[OK] Saved overlay to {args.save}")

    if args.export_json:
        export_pose_data = {k: v for k, v in pose_data.items() if not k.startswith("_")}
        data = {
            "pose": export_pose_data,
            "ports": port_data
        }
        with open(args.export_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[OK] Saved 3D data to {args.export_json}")

    # fit display to screen
    if not args.no_ui:
        h, w = out.shape[:2]
        s = min(args.fitw / w, args.fith / h, 1.0)
        disp = cv.resize(out, (int(w*s), int(h*s)), interpolation=cv.INTER_AREA)
        cv.namedWindow("NAP Overlay", cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        cv.imshow("NAP Overlay", disp)
        print("[INFO] Press any key to close…")
        cv.waitKey(0)
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
