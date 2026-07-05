# app/nap_pose_and_ports.py
# Python 3.10+
# pip install opencv-python numpy

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import argparse, json, os, sys, math

import cv2 as cv
import numpy as np

# ======================================
# Camera intrinsics (NPZ / YAML loader)
# ======================================

@dataclass
class CameraIntrinsics:
    K: np.ndarray
    dist: np.ndarray
    image_size: Tuple[int, int] = (0, 0)

    @staticmethod
    def _pick(data, candidates: List[str], required=True):
        for k in candidates:
            if hasattr(data, "files") and k in data.files:
                return data[k]
        if required:
            avail = list(data.files) if hasattr(data, "files") else []
            raise KeyError(f"None of {candidates} found. Available keys: {avail}")
        return None

    @staticmethod
    def from_npz_or_yaml(path: str) -> "CameraIntrinsics":
        ext = os.path.splitext(path)[1].lower()
        if ext == ".npz":
            data = np.load(path, allow_pickle=True)
            K = CameraIntrinsics._pick(
                data, ["mtx","K","camera_matrix","cam_matrix","intrinsics","A","K_mat","camMatrix"]
            ).astype(np.float64)
            if K.shape != (3,3): K = K.reshape(3,3)
            dist = CameraIntrinsics._pick(data, ["dist","distCoeffs","distCoeff","D"]).astype(np.float64)
            dist = dist.ravel().reshape(-1,1)
            w = CameraIntrinsics._pick(data, ["img_w","width"], required=False)
            h = CameraIntrinsics._pick(data, ["img_h","height"], required=False)
            size = (int(w), int(h)) if (w is not None and h is not None) else (0,0)
            return CameraIntrinsics(K=K, dist=dist, image_size=size)

        if ext in (".yml",".yaml"):
            fs = cv.FileStorage(path, cv.FILE_STORAGE_READ)
            if not fs.isOpened(): raise IOError(f"Cannot open calibration yaml: {path}")
            K = None
            for k in ["camera_matrix","K","mtx","intrinsics","camMatrix"]:
                node = fs.getNode(k)
                if not node.empty():
                    K = node.mat().astype(np.float64); break
            if K is None: raise KeyError("camera matrix not found in yaml")
            dist = None
            for k in ["distortion_coefficients","distCoeffs","dist","D","dist_coeff","distCoeff"]:
                node = fs.getNode(k)
                if not node.empty():
                    dist = node.mat().astype(np.float64).reshape(-1,1); break
            if dist is None: raise KeyError("distortion coeffs not found in yaml")
            w = fs.getNode("image_width").real()
            h = fs.getNode("image_height").real()
            fs.release()
            size = (int(w), int(h)) if (w and h) else (0,0)
            return CameraIntrinsics(K=K, dist=dist, image_size=size)

        raise ValueError(f"Unsupported calibration type: {ext}")

# =========================
# Small helpers
# =========================

def distance_between_points(p1, p2) -> float:
    x1, y1 = p1; x2, y2 = p2
    return math.hypot(x2 - x1, y2 - y1)

def load_points_json(path: str) -> Dict[str, Tuple[float,float]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: (float(v[0]), float(v[1])) for k,v in raw.items()
            if isinstance(v, (list,tuple)) and len(v)==2}

def save_points_json(path: str, pts: Dict[str, Tuple[float,float]]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pts, f, indent=2)

def _get_screen_size() -> Tuple[int,int]:
    try:
        import ctypes
        u = ctypes.windll.user32
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        try:
            import tkinter as tk
            rt = tk.Tk(); rt.withdraw()
            w, h = rt.winfo_screenwidth(), rt.winfo_screenheight()
            rt.destroy()
            return int(w), int(h)
        except Exception:
            return 1920, 1080

# ===== Top-right magnifier + crosshair clicker =====

def click_points_scaled(image_bgr: np.ndarray, labels: List[str], window_title: str) -> Dict[str, Tuple[float,float]]:
    """
    Click points with a live magnifier + crosshair at TOP-RIGHT to pinpoint pixels.
    """
    H, W = image_bgr.shape[:2]
    sw, sh = _get_screen_size()
    max_w, max_h = int(sw*0.92), int(sh*0.9)
    scale = min(max_w/W, max_h/H, 1.0)
    disp = cv.resize(image_bgr, (int(W*scale), int(H*scale)), interpolation=cv.INTER_AREA)

    pts: Dict[str, Tuple[float,float]] = {}
    idx = 0
    mouse_xy = (0,0)
    draw = disp.copy()
    cv.namedWindow(window_title, cv.WINDOW_AUTOSIZE)

    def make_magnifier(mx, my):
        ox = int(round(mx/scale)); oy = int(round(my/scale))
        half = 18
        x0 = max(0, ox-half); y0 = max(0, oy-half)
        x1 = min(W, ox+half);  y1 = min(H, oy+half)
        patch = image_bgr[y0:y1, x0:x1]
        zoom = 6
        mag = cv.resize(patch, (patch.shape[1]*zoom, patch.shape[0]*zoom), interpolation=cv.INTER_NEAREST)
        mh, mw = mag.shape[:2]
        cv.line(mag, (mw//2, 0), (mw//2, mh-1), (50,255,50), 1, cv.LINE_AA)
        cv.line(mag, (0, mh//2), (mw-1, mh//2), (50,255,50), 1, cv.LINE_AA)
        cv.rectangle(mag, (0,0), (mw-1,mh-1), (40,40,40), 1, cv.LINE_AA)
        return mag

    def on_mouse(event, x, y, flags, param):
        nonlocal idx, draw, mouse_xy
        mouse_xy = (x,y)
        if event == cv.EVENT_LBUTTONDOWN and idx < len(labels):
            k = labels[idx]
            ox, oy = int(round(x/scale)), int(round(y/scale))
            pts[k] = (float(ox), float(oy))
            cv.circle(draw, (x,y), 6, (0,0,255), -1, cv.LINE_AA)
            cv.putText(draw, k, (x+8,y-8), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv.LINE_AA)
            idx += 1

    cv.setMouseCallback(window_title, on_mouse)
    while True:
        frame = draw.copy()
        nxt = labels[idx] if idx < len(labels) else "done"
        cv.putText(frame, f"Next: {nxt}   (ENTER=save, ESC=cancel)", (12, 26),
                   cv.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv.LINE_AA)
        cv.putText(frame, f"Preview scale {scale:.3f}  (orig {W}x{H})", (12, 50),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1, cv.LINE_AA)

        mx, my = mouse_xy
        mag = make_magnifier(mx, my)
        mh, mw = mag.shape[:2]
        pad = 10
        x0 = frame.shape[1] - pad - mw   # top-right
        y0 = pad
        frame[y0:y0+mh, x0:x0+mw] = mag

        cv.drawMarker(frame, (mx, my), (60,255,60), markerType=cv.MARKER_CROSS, markerSize=14, thickness=1)
        cv.imshow(window_title, frame)
        key = cv.waitKey(20) & 0xFF
        if key in (13,10): break
        if key == 27: pts.clear(); break
        if idx >= len(labels): break
    cv.destroyWindow(window_title)
    return pts

# =========================
# Pose estimation from a single port (correct scale)
# =========================

def estimate_pose_from_port(pts_img: Dict[str, Tuple[float,float]],
                            port_w: float, port_h: float, port_d: float,
                            K: np.ndarray, dist: np.ndarray):
    mapping = {
        "A": (0,0,0), "B": (port_w,0,0), "C": (0,port_h,0), "D": (port_w,port_h,0),
        "E": (0,0,port_d), "F": (port_w,0,port_d), "G": (0,port_h,port_d), "H": (port_w,port_h,port_d),
    }
    keys = [k for k in ["A","B","C","D","E","F","G","H"] if k in pts_img]
    if len(keys) < 4:
        raise ValueError("Need at least 4 reference points among A,B,C,D,E,F,G,H")

    obj = np.array([mapping[k] for k in keys], np.float64).reshape(-1,1,3)
    img = np.array([pts_img[k] for k in keys], np.float64).reshape(-1,1,2)

    if len(keys) >= 6:
        ok, rvec, tvec = cv.solvePnP(obj, img, K, dist, flags=cv.SOLVEPNP_ITERATIVE)
    else:
        ok, rvec, tvec, _ = cv.solvePnPRansac(obj, img, K, dist,
                                              iterationsCount=300, reprojectionError=4.0,
                                              confidence=0.999, flags=cv.SOLVEPNP_AP3P)
    if not ok: raise RuntimeError("solvePnP failed")

    reproj, _ = cv.projectPoints(obj.reshape(-1,3), rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(reproj.reshape(-1,2) - img.reshape(-1,2), axis=1)))
    return rvec, tvec, err

def image_points_to_plane_uv(pts_xy, K, dist, rvec, tvec):
    """
    Map image pixels -> panel plane (u,v) using the solved pose.
    Plane is z=0 in object coords. Returns an array of shape (N,2).
    """
    R, _ = cv.Rodrigues(rvec)
    t = tvec.reshape(3,1)
    n_cam = R[:,2:3]  # plane normal in camera frame (3x1)

    pts = np.asarray(pts_xy, np.float64).reshape(-1,1,2)
    rays = cv.undistortPoints(pts, K, dist).reshape(-1,2)
    rays_h = np.column_stack([rays, np.ones(len(rays))]).astype(np.float64)  # (N,3)

    num = float((n_cam.T @ t).item())
    den = (rays_h @ n_cam).ravel()
    s   = num / den
    Xc  = (rays_h * s[:,None])
    Xo  = (R.T @ (Xc.T - t)).T
    return Xo[:, :2]

def infer_axis_signs_and_right_col(
    K, dist, rvec, tvec,
    port_w, port_h,
    A_xy, P1_xy, P2_xy
):
    """
    Align +u with P1 (right-adjacent) and +v with P2 (below). Also decide which column is visually on the right.
    """
    def proj(pt3):
        p2,_ = cv.projectPoints(np.array([pt3], np.float64), rvec, tvec, K, dist)
        return p2.reshape(-1,2)[0]

    A2d  = proj((0,0,0))
    U2d  = proj((port_w,0,0))
    V2d  = proj((0,port_h,0))
    u2d  = U2d - A2d
    v2d  = V2d - A2d

    P1v  = np.array(P1_xy, np.float64) - np.array(A_xy, np.float64)
    P2v  = np.array(P2_xy, np.float64) - np.array(A_xy, np.float64)

    s_u = 1.0 if float(np.dot(P1v, u2d)) >= 0.0 else -1.0
    s_v = 1.0 if float(np.dot(P2v, v2d)) >= 0.0 else -1.0

    center_ci0 = proj(( port_w/2,  port_h/2, 0.0))
    center_ci1 = proj(( s_u*(port_w+0.0) + port_w/2, port_h/2, 0.0))
    right_is_ci1 = (center_ci1[0] > center_ci0[0])
    return s_u, s_v, right_is_ci1

# =========================
# ID scheme: three 1:8 splitters across 2×12 panel
# =========================

def id_pair_for_row_3x8(row_1based: int) -> Tuple[str,str]:
    """
    (left_id, right_id) for row 1..12:

     1 : NP2_5, NP1_1
     2 : NP2_6, NP1_2
     3 : NP2_7, NP1_3
     4 : NP2_8, NP1_4
     5 : NP3_1, NP1_5
     6 : NP3_2, NP1_6
     7 : NP3_3, NP1_7
     8 : NP3_4, NP1_8
     9 : NP3_5, NP2_1
    10 : NP3_6, NP2_2
    11 : NP3_7, NP2_3
    12 : NP3_8, NP2_4
    """
    mapping = [
        ("NP2_5","NP1_1"), ("NP2_6","NP1_2"), ("NP2_7","NP1_3"), ("NP2_8","NP1_4"),
        ("NP3_1","NP1_5"), ("NP3_2","NP1_6"), ("NP3_3","NP1_7"), ("NP3_4","NP1_8"),
        ("NP3_5","NP2_1"), ("NP3_6","NP2_2"), ("NP3_7","NP2_3"), ("NP3_8","NP2_4"),
    ]
    if not (1 <= row_1based <= 12):
        raise ValueError("row_1based must be in 1..12 for the 3×8 scheme")
    return mapping[row_1based-1]

# =========================
# 3D-first array (with margins; anchor = clicked port)
# =========================

def build_port_array_units(
    port_w: float, port_h: float, port_d: float,
    stacks: int, rows: int,
    h_margin: float, v_margin: float,
    *, s_u: float, s_v: float,
    ref_row: int,
    right_is_ci1: bool
):
    """
    Anchor at the clicked port (row=ref_row, column=ci=0). The other column is ci=1,
    positioned along s_u (aligned to P1−A). Rows grow along s_v (aligned to P2−A).
    Labels start from the visually right column.
    """
    ids: List[str] = []
    cubes = []

    # decide which ci is "right"
    if right_is_ci1:
        col_to_role = {0: "left", 1: "right"}
    else:
        col_to_role = {0: "right", 1: "left"}

    for r in range(rows):
        dy_steps = (r - (ref_row - 1))
        y0 = s_v * dy_steps * (port_h + v_margin)

        left_id, right_id = id_pair_for_row_3x8(r+1)

        for ci in range(stacks):  # 0 = clicked column, 1 = the other along s_u
            x0 = s_u * ci * (port_w + h_margin)

            TL = (x0,          y0,          0.0)
            TR = (x0+port_w,   y0,          0.0)
            BR = (x0+port_w,   y0+port_h,   0.0)
            BL = (x0,          y0+port_h,   0.0)
            TLb=(x0,          y0,          port_d)
            TRb=(x0+port_w,   y0,          port_d)
            BRb=(x0+port_w,   y0+port_h,   port_d)
            BLb=(x0,          y0+port_h,   port_d)

            cubes.append(np.array([TL,TR,BR,BL, TLb,TRb,BRb,BLb], np.float64))

            role = col_to_role[ci]
            pid = right_id if role == "right" else left_id  # start labels from the right
            ids.append(pid)

    return ids, np.stack(cubes)

# =========================
# Drawing
# =========================

def draw_cubes(img: np.ndarray, ids: List[str], verts2d_all: np.ndarray, show_ids=True):
    out = img.copy()
    N = len(ids)
    for i in range(N):
        verts = verts2d_all[i*8:(i+1)*8]
        F = verts[:4].astype(int)
        B = verts[4:].astype(int)

        for k in range(4):
            cv.line(out, tuple(F[k]), tuple(F[(k+1)%4]), (40,220,140), 2, cv.LINE_AA)
            cv.line(out, tuple(B[k]), tuple(B[(k+1)%4]), (160,210,255), 1, cv.LINE_AA)
            cv.line(out, tuple(F[k]), tuple(B[k]), (200,200,200), 1, cv.LINE_AA)

        if show_ids:
            cx, cy = np.mean(F, axis=0).astype(int)
            cv.putText(out, ids[i], (cx-18, cy), cv.FONT_HERSHEY_SIMPLEX, 0.46, (0,255,120), 1, cv.LINE_AA)
    return out

def draw_arrangement_two_col_3x8(rows: int = 12,
                                 canvas_size=(420, 980),
                                 title="2D Augmented Port Arrangement"):
    w,h = canvas_size
    panel = np.ones((h,w,3), np.uint8)*255
    cv.rectangle(panel, (6,6), (w-6,h-6), (240,240,240), -1, cv.LINE_AA)

    cv.putText(panel, "2D Augmented", (24, 56), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 2, cv.LINE_AA)
    cv.putText(panel, "Port",         (24, 86), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 2, cv.LINE_AA)
    cv.putText(panel, "Arrangement",  (24,116), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 2, cv.LINE_AA)

    cv.putText(panel, "NP2/NP3", (60,160),  cv.FONT_HERSHEY_SIMPLEX, 0.75, (60,60,60), 2, cv.LINE_AA)
    cv.putText(panel, "NP1/NP2", (230,160), cv.FONT_HERSHEY_SIMPLEX, 0.75, (60,60,60), 2, cv.LINE_AA)

    y0 = 200
    row_h = 48
    for r in range(rows):
        y = y0 + r*row_h
        left_id, right_id = id_pair_for_row_3x8(r+1)
        cv.rectangle(panel, (30, y-22), (160, y+16), (220,255,220), -1)
        cv.rectangle(panel, (30, y-22), (160, y+16), (170,220,170), 1, cv.LINE_AA)
        cv.putText(panel, left_id, (40, y), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,100,0), 1, cv.LINE_AA)

        cv.rectangle(panel, (200, y-22), (330, y+16), (220,255,220), -1)
        cv.rectangle(panel, (200, y-22), (330, y+16), (170,220,170), 1, cv.LINE_AA)
        cv.putText(panel, right_id, (210, y), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,100,0), 1, cv.LINE_AA)
    return panel

def side_by_side(left_bgr: np.ndarray, right_bgr: np.ndarray, margin: int = 24) -> np.ndarray:
    h = max(left_bgr.shape[0], right_bgr.shape[0])
    def pad_to(img, H):
        if img.shape[0] == H: return img
        top = (H - img.shape[0])//2
        bottom = H - img.shape[0] - top
        return cv.copyMakeBorder(img, top, bottom, 0, 0, cv.BORDER_CONSTANT, value=(255,255,255))
    L = pad_to(left_bgr, h); R = pad_to(right_bgr, h)
    canvas = np.ones((h, L.shape[1] + margin + R.shape[1], 3), np.uint8)*255
    canvas[:, :L.shape[1]] = L
    canvas[:, L.shape[1]+margin:] = R
    return canvas

# =========================
# Distortion-aware chessboard overlay
# =========================

def uv_grid_points_3d(cols: int, rows: int, cell_w: float, cell_h: float,
                      origin_uv=(0.0, 0.0), s_u=1.0, s_v=1.0) -> np.ndarray:
    """
    Return 3D points (u,v,0) for all (cols+1)*(rows+1) UV intersections.
    """
    u0, v0 = origin_uv
    uu, vv = np.meshgrid(
        u0 + s_u * np.arange(cols+1) * cell_w,
        v0 + s_v * np.arange(rows+1) * cell_h
    )
    pts3 = np.stack([uu.ravel(), vv.ravel(), np.zeros_like(uu).ravel()], axis=-1)
    return pts3.astype(np.float64)  # (N,3)

def draw_uv_grid_distorted(img: np.ndarray, K: np.ndarray, dist: np.ndarray,
                           rvec: np.ndarray, tvec: np.ndarray,
                           cols: int, rows: int, cell_w: float, cell_h: float,
                           origin_uv=(0.0, 0.0), s_u=1.0, s_v=1.0) -> np.ndarray:
    """
    Draw a UV lattice by projecting each grid intersection with full distortion.
    """
    out = img.copy()
    pts3 = uv_grid_points_3d(cols, rows, cell_w, cell_h, origin_uv, s_u, s_v)
    pts2, _ = cv.projectPoints(pts3, rvec, tvec, K, dist)
    pts2 = pts2.reshape(-1, 2)

    nX, nY = cols + 1, rows + 1

    # points
    for x, y in pts2:
        cv.circle(out, (int(round(x)), int(round(y))), 2, (0, 0, 255), -1, cv.LINE_AA)

    # vertical polylines
    for cx in range(nX):
        col = pts2[cx*nY:(cx+1)*nY].astype(int)
        cv.polylines(out, [col], False, (0, 150, 255), 1, cv.LINE_AA)

    # horizontal polylines
    for ry in range(nY):
        row = pts2[ry::nY].astype(int)
        cv.polylines(out, [row], False, (0, 200, 120), 1, cv.LINE_AA)

    return out

# =========================
# Main
# =========================

def main():
    ap = argparse.ArgumentParser("PON NAP Pose + Ports (3D-first, calibrated, 3×8 scheme)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--calib", required=True, help="NPZ or YAML with K, dist")
    ap.add_argument("--grid", nargs=2, type=int, default=[2,12], metavar=("STACKS","ROWS"))
    ap.add_argument("--points_json", default="", help="JSON with A,B,C,E,P1,P2")
    ap.add_argument("--save_points_json", default="")
    ap.add_argument("--ref_row", type=int, default=1, help="Row index (1..rows) of clicked reference port; default=1 (top).")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--save", default="nap_overlay.jpg")
    ap.add_argument("--arrange_save", default="arrangement.jpg")
    ap.add_argument("--composite_save", default="final.jpg")
    args = ap.parse_args()

    img = cv.imread(args.image, cv.IMREAD_COLOR)
    if img is None:
        print(f"Cannot read image: {args.image}"); sys.exit(1)

    intr = CameraIntrinsics.from_npz_or_yaml(args.calib)
    K, dist = intr.K, intr.dist
    stacks, rows = args.grid

    if not (1 <= args.ref_row <= rows):
        print(f"[WARN] --ref_row {args.ref_row} outside 1..{rows}, clamping.")
        args.ref_row = max(1, min(rows, int(args.ref_row)))

    # ---- load or click points
    pts: Dict[str, Tuple[float,float]] = {}
    need = ["A","B","C","E","P1","P2"]
    if args.points_json and os.path.isfile(args.points_json):
        try:
            pts = load_points_json(args.points_json)
            print(f"[UI] Loaded points: {sorted(list(pts.keys()))}")
        except Exception as e:
            print(f"[UI] Failed to load points json: {e}")
    if any(k not in pts for k in need):
        print("[UI] Click in order: A (TL), B (TR), C (BL), E (back TL), P1 (A of right-adjacent port), P2 (A of next-below port).")
        clicked = click_points_scaled(img, need, "Click A,B,C,E,P1,P2  (with magnifier)")
        if not clicked: print("Cancelled."); sys.exit(0)
        pts.update(clicked)

    # 1) crude pixel-based guess to get an initial pose
    port_w0 = distance_between_points(pts["A"], pts["B"])
    port_h0 = distance_between_points(pts["A"], pts["C"])
    port_d0 = 0.40 * port_h0

    rvec0, tvec0, _ = estimate_pose_from_port(pts, port_w0, port_h0, port_d0, K, dist)

    # 2) convert clicks to panel (u,v) using the provisional pose
    Auv, Buv, Cuv, P1uv, P2uv = image_points_to_plane_uv(
        [pts["A"], pts["B"], pts["C"], pts["P1"], pts["P2"]],
        K, dist, rvec0, tvec0
    )

    # 3) measure sizes & margins in the plane (perspective-correct)
    u_hat = (Buv - Auv); u_hat /= max(1e-9, np.linalg.norm(u_hat))
    v_hat = (Cuv - Auv); v_hat /= max(1e-9, np.linalg.norm(v_hat))

    port_w   = float(np.dot(Buv - Auv, u_hat))
    port_h   = float(np.dot(Cuv - Auv, v_hat))
    h_margin = max(0.0, float(np.dot(P1uv - Buv, u_hat)))
    v_margin = max(0.0, float(np.dot(P2uv - Cuv, v_hat)))
    port_d   = 0.40 * port_h

    print(f"[UV units] port_w={port_w:.3f} port_h={port_h:.3f} h_margin={h_margin:.3f} v_margin={v_margin:.3f}")

    # 4) re-solve pose with refined port size (consistent scale)
    rvec, tvec, err = estimate_pose_from_port(pts, port_w, port_h, port_d, K, dist)
    print(f"[Pose@RefinedPort] Reproj err: {err:.3f}px")

    # --- infer axis directions and which column is visually right
    s_u, s_v, right_is_ci1 = infer_axis_signs_and_right_col(
        K, dist, rvec, tvec,
        port_w, port_h,
        pts["A"], pts["P1"], pts["P2"]
    )

    # --- build the array anchored at the clicked port
    ids, cubes3d = build_port_array_units(
        port_w, port_h, port_d,
        stacks, rows,
        h_margin, v_margin,
        s_u=float(s_u), s_v=float(s_v),
        ref_row=int(args.ref_row),
        right_is_ci1=right_is_ci1
    )

    # ---- project all vertices (with distortion) for 3D cube overlay
    all3d = cubes3d.reshape(-1,3)
    all2d, _ = cv.projectPoints(all3d, rvec, tvec, K, dist)
    verts2d = all2d.reshape(-1,2)

    # ---- draw 3D overlay
    overlay = draw_cubes(img, ids, verts2d, show_ids=True)

    # ---- rhombus chessboard overlay from pose & margins (distortion-aware)
    cell_w = port_w + h_margin
    cell_h = port_h + v_margin
    chess = draw_uv_grid_distorted(
        overlay, K, dist, rvec, tvec,
        cols=stacks, rows=rows,
        cell_w=cell_w, cell_h=cell_h,
        origin_uv=(0.0, 0.0), s_u=float(s_u), s_v=float(s_v)
    )

    arrange = draw_arrangement_two_col_3x8(rows=rows)
    composite = side_by_side(chess, arrange, margin=28)

    # ---- save (optional scaling)
    def maybe_scale(im):
        s = float(np.clip(args.scale, 0.2, 2.0))
        if abs(s-1.0) < 1e-6: return im
        nh, nw = int(im.shape[0]*s), int(im.shape[1]*s)
        return cv.resize(im, (nw, nh), interpolation=cv.INTER_AREA if s<1.0 else cv.INTER_CUBIC)

    cv.imwrite(args.save,           maybe_scale(chess))
    cv.imwrite(args.arrange_save,   maybe_scale(arrange))
    cv.imwrite(args.composite_save, maybe_scale(composite))

    if args.save_points_json:
        try:
            save_points_json(args.save_points_json, pts)
            print(f"[UI] Saved points to {args.save_points_json}")
        except Exception as e:
            print(f"[UI] Failed to save points json: {e}")

    print(f"[OK] Saved: {args.save}, {args.arrange_save}, {args.composite_save}")

if __name__ == "__main__":
    main()
