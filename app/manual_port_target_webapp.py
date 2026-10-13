#!/usr/bin/env python3
"""Manual NAP port guidance-arrow offset calibrator.

Launch (from the repo root; system python3 lacks cv2, use the venv):
    .venv/bin/python app/manual_port_target_webapp.py --port 8765

Then open http://localhost:8765 in the Windows browser. The server binds
0.0.0.0 by default because WSL2 does not reliably forward 127.0.0.1-bound
services to Windows (same reason mobile_audit_api runs on 0.0.0.0).

Purpose:
    Load a NAP photo, click the 4 side-face (nap_face) corners, and the backend
    reconstructs the 24 FRONT-face port polygons with the SAME production
    geometry used by run_full_audit.py and the mobile API
    (app.nap_grid_axes.overlay_ports_from_side: side-quad PnP -> 3D front-face
    projection). Port labels/columns therefore match the mobile app exactly
    (Stack 1 = visually RIGHT column = NP1_P1..NP2_P4).

    The arrow emulates the Flutter TargetPortArrowPainter
    (/home/lazypandabear/vscode/nap_audit_mobile/lib/main.dart):
        tail/start = target_center + Offset(X * avgPortWidthPx, Y * avgPortHeightPx)
    Drag the tail/head to the desired position and read back the Dart offset
    constants to paste into the mobile app.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import cv2 as cv  # noqa: E402

# app.nap_grid_axes loads a YOLO pose model at import time; this tool only uses
# the click-driven geometry, so stub ultralytics like the CVAT generators do.
if "ultralytics" not in sys.modules:
    dummy = types.ModuleType("ultralytics")
    dummy.YOLO = lambda *a, **k: None
    sys.modules["ultralytics"] = dummy

import app.nap_grid_axes as nga  # noqa: E402
from app.nap_grid_axes import (  # noqa: E402
    CameraIntrinsics,
    _port_pixel_size,
    overlay_ports_from_side,
    undistort,
)

DEFAULT_CALIB = REPO_ROOT / "calibration/S26ultra20260421_calibration.npz"
SAMPLE_DIR = REPO_ROOT / "outputs/audit_test_run_20260706_015059/20260705_215719"
SAMPLE_IMAGE = SAMPLE_DIR / "20260705_215719_audit.jpg"
SAMPLE_CLEAN_IMAGE = SAMPLE_DIR / "20260705_215719_audit_clean.jpg"
SAMPLE_JSON = SAMPLE_DIR / "20260705_215719_audit.json"

INTRINSICS: CameraIntrinsics | None = None

# Physical NAP model dimensions that the UI may override per projection to
# validate/capture the mm parameters that align the grid to the real NAP face.
DIM_KEYS = ("PORT_HT_MM", "V_GAP_MM", "PORT_LEN_MM", "H_GAP_MM", "PORT_DEPTH_MM")


def api_defaults() -> dict:
    return {
        "dims_mm": {k: float(getattr(nga, k)) for k in DIM_KEYS},
        "top_margin_mm": 0.0,
        "bottom_margin_mm": 0.0,
    }

# Single-user local tool: one current image kept server-side so /api/project can
# run the production geometry without re-uploading the image per click.
CURRENT: dict = {"img": None, "already_undistorted": True, "name": None}


def _encode_jpeg_b64(img: np.ndarray) -> str:
    ok, buf = cv.imencode(".jpg", img, [int(cv.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("cv.imencode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_data_url(data_url: str) -> np.ndarray:
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    arr = np.frombuffer(base64.b64decode(payload), dtype=np.uint8)
    img = cv.imdecode(arr, cv.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode uploaded image")
    return img


def api_set_image(img: np.ndarray, already_undistorted: bool, name: str) -> dict:
    """Store the working image; return the display frame (undistorted) for the canvas.

    Clicks always happen on the displayed frame. For raw camera images we
    display undistort(img) so clicked points are already in the undistorted
    coordinate frame overlay_ports_from_side works in (identical to
    run_full_audit predicting keypoints on the undistorted image).
    """
    CURRENT["img"] = img
    CURRENT["already_undistorted"] = bool(already_undistorted)
    CURRENT["name"] = name
    if already_undistorted:
        display = img
    else:
        display = undistort(img, INTRINSICS.K, INTRINSICS.dist)
    return {
        "image_b64": _encode_jpeg_b64(display),
        "width": int(display.shape[1]),
        "height": int(display.shape[0]),
        "undistortion_applied": not already_undistorted,
        "name": name,
    }


def _pin_geometry_to_clicked_edge(port_data_list, src_tr, src_br, dst_tr, dst_br) -> dict:
    """Rigidly snap the projected geometry so the model quad's TR/BR corners land
    exactly on the clicked TR/BR points.

    PnP is a least-squares fit over 4 points, so the projected side quad carries
    a few px of residual at every corner — visually the grid "detaches" from the
    clicked edge. A 2D similarity transform (rotation + uniform scale +
    translation) is exactly determined by the two point pairs, pins the shared
    TR-BR edge with zero error, and moves the rest of the grid rigidly.
    """
    sa, sb = complex(*src_tr), complex(*src_br)
    da, db = complex(*dst_tr), complex(*dst_br)
    if abs(sb - sa) < 1e-9:
        return {"applied": False}
    a = (db - da) / (sb - sa)
    b = da - a * sa

    def apply(pt):
        z = a * complex(float(pt[0]), float(pt[1])) + b
        return [z.real, z.imag]

    for p in port_data_list:
        if p.get("port_center_2d"):
            p["port_center_2d"] = [round(v) for v in apply(p["port_center_2d"])]
        if p.get("port_face_pts_2d"):
            p["port_face_pts_2d"] = [[round(v) for v in apply(pt)] for pt in p["port_face_pts_2d"]]
        if p.get("roi_poly_2d"):
            poly = [apply(pt) for pt in p["roi_poly_2d"]]
            p["roi_poly_2d"] = [[round(v, 2) for v in pt] for pt in poly]
            x, y, bw, bh = cv.boundingRect(np.round(np.asarray(poly)).astype(np.int32))
            p["bbox_2d"] = [int(x), int(y), int(bw), int(bh)]
    import math
    return {
        "applied": True,
        "scale": round(abs(a), 6),
        "rotation_deg": round(math.degrees(math.atan2(a.imag, a.real)), 4),
        "translation_px": [round(b.real, 2), round(b.imag, 2)],
        "pnp_residual_tr_px": round(abs(complex(*dst_tr) - sa), 2),
        "pnp_residual_br_px": round(abs(complex(*dst_br) - sb), 2),
    }


def api_project(
    points_tl_tr_br_bl: list,
    top_margin_mm: float = 0.0,
    bottom_margin_mm: float = 0.0,
    dims_mm: dict | None = None,
    pin_edge: bool = True,
) -> dict:
    """Run the production front-face projection from 4 clicked side-face points.

    Client click order is TL, TR, BR, BL; the geometry pipeline expects
    TR, BR, BL, TL (same reorder run_full_audit applies to pose output).

    Margins default to 0 here (unlike production's SIDE_BOTTOM_MARGIN_MM=1.0):
    the pose-model annotation convention has the quad extending ~1mm below the
    last port row, but in this calibrator the user clicks the quad exactly at
    the top of the first port and the bottom of the last, so the projected grid
    must span the clicked polygon edge-to-edge.
    """
    if CURRENT["img"] is None:
        raise ValueError("No image loaded — upload or load a sample first")
    pts = np.asarray(points_tl_tr_br_bl, dtype=np.float64).reshape(4, 2)
    side_points = pts[[1, 2, 3, 0]]  # TL,TR,BR,BL -> TR,BR,BL,TL

    dist = (
        np.zeros((5, 1), dtype=np.float64)
        if CURRENT["already_undistorted"]
        else INTRINSICS.dist
    )
    saved_margins = (nga.SIDE_TOP_MARGIN_MM, nga.SIDE_BOTTOM_MARGIN_MM)
    saved_dims = {k: getattr(nga, k) for k in DIM_KEYS}
    try:
        nga.SIDE_TOP_MARGIN_MM = float(top_margin_mm)
        nga.SIDE_BOTTOM_MARGIN_MM = float(bottom_margin_mm)
        for k in DIM_KEYS:
            if dims_mm and k in dims_mm:
                setattr(nga, k, float(dims_mm[k]))
        _, port_data_list, pose_data = overlay_ports_from_side(
            img_bgr=CURRENT["img"],
            K=INTRINSICS.K,
            dist=dist,
            cols=2,
            rows=12,
            draw_depth=False,
            side_points=side_points,
        )
        dims_used = {k: float(getattr(nga, k)) for k in DIM_KEYS}
        # Reproject the model side-quad corners with the solved pose so the
        # clicked TR-BR edge can be pinned exactly (must run while dims/margins
        # are still patched: side_plane_corners_mm reads the module globals).
        h_img, w_img = CURRENT["img"].shape[:2]
        newK, _ = cv.getOptimalNewCameraMatrix(INTRINSICS.K, dist, (w_img, h_img), 0)
        obj_side = nga.side_plane_corners_mm(12)  # order TR, BR, BL, TL
        rvec = np.asarray(pose_data["rvec"], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(pose_data["tvec"], dtype=np.float64).reshape(3, 1)
        proj_quad, _ = cv.projectPoints(obj_side, rvec, tvec, newK, np.zeros((5, 1)))
        proj_quad = proj_quad.reshape(4, 2)
    finally:
        nga.SIDE_TOP_MARGIN_MM, nga.SIDE_BOTTOM_MARGIN_MM = saved_margins
        for k, v in saved_dims.items():
            setattr(nga, k, v)
    pose_data.pop("_clean_und", None)

    pin_correction = {"applied": False}
    if pin_edge:
        pin_correction = _pin_geometry_to_clicked_edge(
            port_data_list,
            src_tr=proj_quad[0], src_br=proj_quad[1],
            dst_tr=side_points[0], dst_br=side_points[1],
        )

    sizes = [_port_pixel_size(p) for p in port_data_list]
    ports = []
    for p, (w_px, h_px) in zip(port_data_list, sizes):
        ports.append({
            "label": p["label"],
            "port_center_2d": p["port_center_2d"],
            "port_face_pts_2d": p["port_face_pts_2d"],  # TR, BR, BL, TL
            "roi_poly_2d": p["roi_poly_2d"],
            "bbox_2d": p["bbox_2d"],
            "port_width_px": round(float(w_px), 3),
            "port_height_px": round(float(h_px), 3),
        })
    return {
        "ports": ports,
        "avg_port_width_px": round(float(np.mean([s[0] for s in sizes])), 3),
        "avg_port_height_px": round(float(np.mean([s[1] for s in sizes])), 3),
        "geometry_source": "app.nap_grid_axes.overlay_ports_from_side (side-quad PnP -> 3D front-face projection)",
        "side_points_order_used": ["TR", "BR", "BL", "TL"],
        "dims_mm": dims_used,
        "margins_mm": {"top": float(top_margin_mm), "bottom": float(bottom_margin_mm)},
        "pin_correction": pin_correction,
        "pose": {"rvec": pose_data["rvec"], "tvec": pose_data["tvec"]},
    }


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Manual NAP Port Arrow Offset Calibrator</title>
  <style>
    :root { color-scheme: dark; --panel:#111827; --muted:#9ca3af; --accent:#facc15; --red:#ff5252; --green:#22c55e; --blue:#38bdf8; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background:#030712; color:#f9fafb; }
    header { padding:12px 16px; border-bottom:1px solid #1f2937; background:#020617; }
    h1 { margin:0; font-size:18px; } h2 { font-size:14px; margin:0 0 8px; }
    main { display:grid; grid-template-columns: 420px 1fr; min-height:calc(100vh - 52px); }
    aside { padding:14px; background:var(--panel); border-right:1px solid #1f2937; overflow:auto; max-height:calc(100vh - 52px); }
    section { margin-bottom:14px; padding-bottom:12px; border-bottom:1px solid #263244; }
    label { display:block; margin:8px 0 4px; color:#d1d5db; font-size:13px; }
    label.inline { display:flex; align-items:center; gap:6px; }
    input[type="file"], input[type="number"], button { width:100%; padding:8px; border-radius:8px; border:1px solid #374151; background:#020617; color:#f9fafb; }
    input[type="checkbox"] { width:auto; }
    button { cursor:pointer; background:#1f2937; } button:hover { background:#374151; }
    .row { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .dim-row { display:grid; grid-template-columns:150px 1fr 74px; gap:8px; align-items:center; margin:6px 0; }
    .dim-row .dim-name { font-size:12px; color:#d1d5db; }
    .dim-row input[type="range"] { width:100%; padding:0; accent-color:var(--accent); }
    .dim-row input[type="number"] { padding:4px 6px; font-size:12px; }
    .hint, .small { color:var(--muted); font-size:12px; line-height:1.4; }
    .value { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background:#020617; border:1px solid #374151; border-radius:8px; padding:8px; white-space:pre-wrap; max-height:280px; overflow:auto; font-size:12px; }
    .ok { color:var(--green); } .warn { color:#fbbf24; } .bad { color:#f87171; }
    .pill { display:inline-block; border:1px solid #374151; border-radius:999px; padding:4px 8px; margin:2px; font-size:12px; }
    .active { border-color:var(--accent); color:var(--accent); }
    #stageWrap { position:relative; overflow:auto; background:#0b1020; }
    canvas { display:block; margin:16px auto; background:#111827; cursor:crosshair; max-width:calc(100vw - 460px); height:auto; }
    #portRadios { display:grid; grid-template-columns: repeat(3, 1fr); gap:4px 8px; max-height:260px; overflow:auto; padding:4px; border:1px solid #374151; border-radius:8px; background:#020617; }
    #portRadios label { margin:0; font-size:12px; color:#e5e7eb; display:flex; gap:4px; align-items:center; }
    code { color:#fde68a; }
  </style>
</head>
<body>
<header><h1>Manual NAP Port Arrow Offset Calibrator — production PnP front-face geometry + mobile TargetPortArrowPainter parity</h1></header>
<main>
  <aside>
    <section>
      <h2>1) Load image</h2>
      <input id="file" type="file" accept="image/*" />
      <label class="inline"><input id="alreadyUnd" type="checkbox" /> Image is already undistorted (audit <code>_clean.jpg</code> output)</label>
      <div class="row" style="margin-top:8px;">
        <button id="loadSampleClean" type="button">Load sample clean</button>
        <button id="loadSampleAudit" type="button">Load sample audit.jpg</button>
      </div>
      <p class="hint" id="imageStatus">Raw camera photos are undistorted server-side before display, so your clicks land in the same frame the audit pipeline uses. Sample outputs are already undistorted.</p>
    </section>

    <section>
      <h2>2) Click NAP side-face polygon</h2>
      <div id="clickStatus"></div>
      <p class="hint">Click the 4 corners of the NAP <b>side face</b> (the narrow <code>nap_face</code> quad you annotate in CVAT) in order <b>TL → TR → BR → BL</b>. After the 4th point the backend solves PnP and projects the 24 <b>front-face</b> port polygons exactly like <code>run_full_audit.py</code>; <b>NP1_P1</b> is selected by default.</p>
      <div class="row">
        <button id="undoPoint" type="button">Undo point</button>
        <button id="resetPoints" type="button">Reset polygon</button>
      </div>
      <label class="inline" style="margin-top:8px;"><input id="showRois" type="checkbox" /> Show classifier ROI polygons</label>
      <label class="inline" style="margin-top:4px;"><input id="pinEdge" type="checkbox" checked /> Pin grid to clicked TR–BR edge (exact, removes PnP residual)</label>
      <div class="row" style="margin-top:8px;">
        <div><label>Top margin mm</label><input id="topMarginMm" type="number" step="0.5" value="0" /></div>
        <div><label>Bottom margin mm</label><input id="bottomMarginMm" type="number" step="0.5" value="0" /></div>
      </div>
      <p class="hint">0 = clicked quad spans the port rows edge-to-edge. Production pose annotation uses bottom margin 1.0mm; set it here only if you clicked below the last port.</p>
    </section>

    <section>
      <h2>Geometry dimensions (mm) — validate the NAP model</h2>
      <p class="hint">Drag to tune the physical model until the projected grid sits perfectly on the NAP face, then copy the values. <b>Constraint:</b> the quad height always equals <code>12&times;port_height + 11&times;row_gap</code> — PnP rescales, so rows redistribute <em>inside</em> the clicked polygon and never overflow it.</p>
      <div id="dimControls"></div>
      <div class="small" id="htotReadout" style="margin-top:6px;"></div>
      <button id="resetDims" type="button" style="margin-top:8px;">Reset to production values</button>
    </section>

    <section>
      <h2>Optional: Load audit JSON for comparison</h2>
      <input id="jsonFile" type="file" accept="application/json,.json" />
      <button id="loadSampleJson" type="button" style="margin-top:8px;">Load sample JSON</button>
      <p id="jsonStatus" class="small warn">Manual polygon geometry is active. JSON is only used as blue comparison centers.</p>
    </section>

    <section>
      <h2>3) Select target port</h2>
      <div id="portRadios"></div>
    </section>

    <section>
      <h2>4) Drag arrow head and tail</h2>
      <p class="hint"><b>Red circle = tail/start</b> controlled by Dart offset. <b>Red triangle = head/tip</b>. Drag both to find the desired setting. Radio selection changes the generated target port and resets the arrow to the typed offset.</p>
      <div class="row">
        <div><label>X multiplier of avg width</label><input id="offsetX" type="number" step="0.05" value="-0.10" /></div>
        <div><label>Y multiplier of avg height</label><input id="offsetY" type="number" step="0.05" value="-0.80" /></div>
      </div>
      <button id="applyOffset" type="button" style="margin-top:8px;">Apply typed offset to selected port</button>
      <p class="hint">Defaults match Flutter: <code>_provisioningGuideOffsetXPorts=-0.1</code>, <code>_provisioningGuideOffsetYPorts=-0.8</code>. avgPortWidth/Height come from the projected port faces (same as <code>draw_guidance_arrow</code>).</p>
    </section>

    <section>
      <h2>Calibration result</h2>
      <div class="value" id="offsetText">Load image and click polygon first.</div>
      <button id="copyJson" type="button" style="margin-top:8px;">Copy calibration JSON</button>
      <div class="small" id="copyStatus"></div>
    </section>
  </aside>
  <div id="stageWrap"><canvas id="canvas" width="1280" height="720"></canvas></div>
</main>

<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const pointNames = ['TL', 'TR', 'BR', 'BL'];
const MOBILE_DEFAULT_OFFSET_X_PORTS = -0.1;
const MOBILE_DEFAULT_OFFSET_Y_PORTS = -0.8;
const PORT_LABELS_BY_REL = Array.from({length: 24}, (_, i) => {
  const rel = i + 1;
  const splitter = Math.floor((rel - 1) / 8) + 1;
  const pnum = ((rel - 1) % 8) + 1;
  return `NP${splitter}_P${pnum}`;
});

const state = {
  img: null,
  clickedFace: [],          // clicked order: TL, TR, BR, BL (display/undistorted frame)
  generatedPorts: new Map(),// label -> {label, center, face[], roi[], w, h}
  auditPorts: new Map(),
  selected: 'NP1_P1',
  arrowTail: null,
  arrowHead: null,
  dragMode: null,
  dragGrabOffset: {x:0, y:0},
  avgW: 40.0,
  avgH: 30.0,
  geometrySource: null,
  projecting: false,
  dims: null,          // current dims_mm sent to /api/project
  dimDefaults: null,   // production values from /api/defaults
};

// key, display name, slider min, slider max
const DIM_DEFS = [
  ['PORT_HT_MM',    'Port height',            5.0, 15.0],
  ['V_GAP_MM',      'Row gap (spacing)',      0.0,  8.0],
  ['PORT_LEN_MM',   'Port width',             8.0, 20.0],
  ['H_GAP_MM',      'Stack gap (columns)',    0.0, 25.0],
  ['PORT_DEPTH_MM', 'Side-face depth',        5.0, 20.0],
];

let reprojectTimer = null;
function scheduleReproject(){
  if (state.clickedFace.length !== 4) return;
  clearTimeout(reprojectTimer);
  reprojectTimer = setTimeout(generatePortsFromPolygon, 180);
}

function updateHtotReadout(){
  if (!state.dims) return;
  const htot = 12 * state.dims.PORT_HT_MM + 11 * state.dims.V_GAP_MM;
  document.getElementById('htotReadout').textContent =
    `H_total = 12×${state.dims.PORT_HT_MM.toFixed(1)} + 11×${state.dims.V_GAP_MM.toFixed(1)} = ${htot.toFixed(1)} mm (mapped onto the clicked quad height)`;
}

function buildDimControls(){
  const wrap = document.getElementById('dimControls');
  wrap.innerHTML = DIM_DEFS.map(([key, name, min, max]) => `
    <div class="dim-row">
      <span class="dim-name">${name} <code>${key}</code></span>
      <input type="range" id="rng_${key}" min="${min}" max="${max}" step="0.1" value="${state.dims[key]}" />
      <input type="number" id="num_${key}" min="${min}" max="${max}" step="0.1" value="${state.dims[key]}" />
    </div>`).join('');
  for (const [key] of DIM_DEFS) {
    const rng = document.getElementById(`rng_${key}`);
    const num = document.getElementById(`num_${key}`);
    const onchange = (v) => {
      const val = Number(v);
      if (!isFinite(val)) return;
      state.dims[key] = val;
      rng.value = val; num.value = val;
      updateHtotReadout();
      scheduleReproject();
    };
    rng.addEventListener('input', () => onchange(rng.value));
    num.addEventListener('input', () => onchange(num.value));
  }
  updateHtotReadout();
}

async function initDims(){
  try {
    const d = await (await fetch('/api/defaults')).json();
    state.dimDefaults = d.dims_mm;
    state.dims = {...d.dims_mm};
  } catch (err) {
    state.dimDefaults = {PORT_HT_MM:9.5, V_GAP_MM:3.0, PORT_LEN_MM:13.0, H_GAP_MM:12.0, PORT_DEPTH_MM:9.5};
    state.dims = {...state.dimDefaults};
  }
  buildDimControls();
}

function dist(a,b){ return Math.hypot(a.x-b.x, a.y-b.y); }
function add(a,b){ return {x:a.x+b.x, y:a.y+b.y}; }
function sub(a,b){ return {x:a.x-b.x, y:a.y-b.y}; }
function mul(a,s){ return {x:a.x*s, y:a.y*s}; }
function clamp(v,lo,hi){ return Math.max(lo, Math.min(hi, v)); }
function toPt(v){ return {x:Number(v[0]), y:Number(v[1])}; }
function bboxCenter(b){ return {x:Number(b[0]) + Number(b[2]) / 2, y:Number(b[1]) + Number(b[3]) / 2}; }

async function postJson(url, payload){
  const res = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload || {})});
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(data.error || `${res.status} ${res.statusText}`);
  return data;
}

async function generatePortsFromPolygon(){
  state.generatedPorts.clear();
  if (state.clickedFace.length < 4) { updatePortRadios(); return; }
  state.projecting = true; draw();
  try {
    const data = await postJson('/api/project', {
      points_tl_tr_br_bl: state.clickedFace.map(p => [p.x, p.y]),
      top_margin_mm: Number(document.getElementById('topMarginMm').value || 0),
      bottom_margin_mm: Number(document.getElementById('bottomMarginMm').value || 0),
      dims_mm: state.dims,
      pin_edge: document.getElementById('pinEdge').checked,
    });
    for (const p of data.ports) {
      state.generatedPorts.set(p.label, {
        label: p.label,
        center: toPt(p.port_center_2d),
        face: p.port_face_pts_2d.map(toPt),   // TR, BR, BL, TL
        roi: (p.roi_poly_2d || []).map(toPt),
        w: Number(p.port_width_px),
        h: Number(p.port_height_px),
      });
    }
    state.avgW = Number(data.avg_port_width_px);
    state.avgH = Number(data.avg_port_height_px);
    state.geometrySource = data.geometry_source;
    if (data.dims_mm) state.dims = data.dims_mm;
    if (!state.generatedPorts.has(state.selected)) state.selected = 'NP1_P1';
    resetArrowForSelected();
  } catch (err) {
    document.getElementById('imageStatus').innerHTML = `<span class="bad">Projection failed: ${err.message}</span>`;
  } finally {
    state.projecting = false;
  }
  updatePortRadios();
  draw();
}

function normalizeLabel(port, idx) {
  if (port.label) return String(port.label);
  const n = port.nims && port.nims.port_label ? port.nims.port_label : null;
  if (n) return String(n);
  return `PORT_${idx+1}`;
}
function parseAuditJson(data){
  state.auditPorts.clear();
  const ports = Array.isArray(data.ports) ? data.ports : [];
  ports.forEach((port, idx) => {
    const label = normalizeLabel(port, idx);
    let center = null;
    if (Array.isArray(port.port_center_2d)) center = toPt(port.port_center_2d);
    else if (Array.isArray(port.bbox_2d)) center = bboxCenter(port.bbox_2d);
    if (center) state.auditPorts.set(label, center);
  });
  document.getElementById('jsonStatus').innerHTML = `<span class="ok">Loaded ${state.auditPorts.size} JSON comparison centers. Manual polygon geometry remains the editable source.</span>`;
  draw();
}

function selectedPort(){ return state.generatedPorts.get(state.selected); }

// Mirrors draw_guidance_arrow: gap = max(8, min(selected_w, selected_h) * 0.35).
function mobileTipFromTailAndTarget(tail, target, selectedW, selectedH){
  const vector = sub(target, tail);
  const d = Math.hypot(vector.x, vector.y);
  const gap = Math.max(8.0, Math.min(selectedW, selectedH) * 0.35);
  if (d <= 0) return target;
  return sub(target, mul(vector, gap / d));
}

function resetArrowForSelected(){
  const p = selectedPort();
  if (!p) { state.arrowTail = null; state.arrowHead = null; return; }
  const ox = Number(document.getElementById('offsetX').value || MOBILE_DEFAULT_OFFSET_X_PORTS);
  const oy = Number(document.getElementById('offsetY').value || MOBILE_DEFAULT_OFFSET_Y_PORTS);
  state.arrowTail = {
    x: clamp(p.center.x + ox * state.avgW, 12, canvas.width - 12),
    y: clamp(p.center.y + oy * state.avgH, 12, canvas.height - 12),
  };
  state.arrowHead = mobileTipFromTailAndTarget(state.arrowTail, p.center, p.w || state.avgW, p.h || state.avgH);
}

function syncOffsetInputsFromTail(){
  const p = selectedPort();
  if (!p || !state.arrowTail) return;
  document.getElementById('offsetX').value = ((state.arrowTail.x - p.center.x) / state.avgW).toFixed(3);
  document.getElementById('offsetY').value = ((state.arrowTail.y - p.center.y) / state.avgH).toFixed(3);
}

function updatePortRadios(){
  const wrap = document.getElementById('portRadios');
  const labels = state.generatedPorts.size ? Array.from(state.generatedPorts.keys()) : PORT_LABELS_BY_REL;
  wrap.innerHTML = labels.map(label => `<label><input type="radio" name="port" value="${label}" ${label===state.selected?'checked':''}>${label}</label>`).join('');
  wrap.querySelectorAll('input[name="port"]').forEach(el => el.addEventListener('change', evt => {
    state.selected = evt.target.value;
    resetArrowForSelected();
    draw();
  }));
}

function drawPoly(points, stroke, fill=null, width=1.5){
  if (!points || points.length < 2) return;
  ctx.save();
  if (fill) ctx.fillStyle = fill;
  ctx.strokeStyle = stroke; ctx.lineWidth = width;
  ctx.beginPath(); ctx.moveTo(points[0].x, points[0].y);
  points.slice(1).forEach(p => ctx.lineTo(p.x, p.y));
  if (points.length >= 3) ctx.closePath();
  if (fill) ctx.fill();
  ctx.stroke(); ctx.restore();
}
function drawPoint(p, color, label, r=6){
  ctx.save(); ctx.fillStyle = color; ctx.beginPath(); ctx.arc(p.x,p.y,r,0,Math.PI*2); ctx.fill();
  ctx.strokeStyle='#fff'; ctx.lineWidth=1; ctx.stroke();
  ctx.fillStyle='#fff'; ctx.font='bold 12px system-ui'; ctx.fillText(label, p.x+8, p.y-8); ctx.restore();
}
function drawArrow(tail, head){
  const direction = Math.atan2(head.y-tail.y, head.x-tail.x);
  ctx.save();
  ctx.strokeStyle = '#ff5252'; ctx.fillStyle = '#ff5252'; ctx.lineWidth = 2; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(tail.x, tail.y); ctx.lineTo(head.x, head.y); ctx.stroke();
  const headLength = 14.0;
  const a1 = direction + Math.PI - 0.55, a2 = direction + Math.PI + 0.55;
  ctx.beginPath();
  ctx.moveTo(head.x, head.y);
  ctx.lineTo(head.x + Math.cos(a1)*headLength, head.y + Math.sin(a1)*headLength);
  ctx.lineTo(head.x + Math.cos(a2)*headLength, head.y + Math.sin(a2)*headLength);
  ctx.closePath(); ctx.fill();
  // draggable handles
  ctx.beginPath(); ctx.arc(tail.x, tail.y, 8, 0, Math.PI*2); ctx.fill(); ctx.strokeStyle='#fff'; ctx.stroke();
  ctx.fillStyle='#fff'; ctx.font='bold 12px system-ui'; ctx.fillText('TAIL', tail.x+10, tail.y+4);
  ctx.fillStyle='#ff5252'; ctx.beginPath(); ctx.arc(head.x, head.y, 7, 0, Math.PI*2); ctx.fill(); ctx.strokeStyle='#fff'; ctx.stroke();
  ctx.fillStyle='#fff'; ctx.fillText('HEAD', head.x+10, head.y+4);
  ctx.restore();
}

function updateClickStatus(){
  const wrap = document.getElementById('clickStatus');
  wrap.innerHTML = pointNames.map((name, i) => {
    const cls = i === state.clickedFace.length ? 'pill active' : 'pill';
    const done = i < state.clickedFace.length ? ' ✓' : '';
    return `<span class="${cls}">${i+1} ${name}${done}</span>`;
  }).join('') + (state.projecting ? ' <span class="pill warn">projecting…</span>' : '');
}

function updateOffsetText(){
  const out = document.getElementById('offsetText');
  const p = selectedPort();
  if (!p || !state.arrowTail || !state.arrowHead) {
    out.textContent = 'Load image, click 4 side-face points, then drag arrow tail/head.';
    return;
  }
  const xByGenerated = (state.arrowTail.x - p.center.x) / state.avgW;
  const yByGenerated = (state.arrowTail.y - p.center.y) / state.avgH;
  const xByHead = (state.arrowTail.x - state.arrowHead.x) / state.avgW;
  const yByHead = (state.arrowTail.y - state.arrowHead.y) / state.avgH;
  const audit = state.auditPorts.get(state.selected);
  const auditLine = audit ? `JSON comparison center: (${audit.x.toFixed(1)}, ${audit.y.toFixed(1)}) delta from generated=(${(audit.x-p.center.x).toFixed(1)}, ${(audit.y-p.center.y).toFixed(1)})` : 'JSON comparison center: not loaded';
  out.textContent = [
    `Selected: ${state.selected}`,
    `Geometry: production PnP front-face projection (overlay_ports_from_side)`,
    `Mobile source logic: TargetPortArrowPainter guideOffset = Offset(X * avgPortWidthPx, Y * avgPortHeightPx)`,
    `DART CONSTANTS TO TEST USING GENERATED TARGET CENTER:`,
    `_provisioningGuideOffsetXPorts = ${xByGenerated.toFixed(3)};`,
    `_provisioningGuideOffsetYPorts = ${yByGenerated.toFixed(3)};`,
    ``,
    `If you treat dragged HEAD as the desired target/tip point:`,
    `head_relative_x_widths = ${xByHead.toFixed(3)}`,
    `head_relative_y_heights = ${yByHead.toFixed(3)}`,
    ``,
    `avgPortWidthPx=${state.avgW.toFixed(2)} avgPortHeightPx=${state.avgH.toFixed(2)}`,
    `selected port face w/h px=(${(p.w||0).toFixed(1)}, ${(p.h||0).toFixed(1)})`,
    `Generated target center=(${p.center.x.toFixed(1)}, ${p.center.y.toFixed(1)})`,
    `Arrow tail/start=(${state.arrowTail.x.toFixed(1)}, ${state.arrowTail.y.toFixed(1)})`,
    `Arrow head/tip=(${state.arrowHead.x.toFixed(1)}, ${state.arrowHead.y.toFixed(1)})`,
    auditLine,
  ].join('\n');
}

function draw(){
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if (state.img) ctx.drawImage(state.img,0,0,canvas.width,canvas.height);
  else { ctx.fillStyle='#111827'; ctx.fillRect(0,0,canvas.width,canvas.height); ctx.fillStyle='#9ca3af'; ctx.font='18px system-ui'; ctx.fillText('Load an image, then click TL → TR → BR → BL on the NAP side face.',40,50); }

  const sf = state.clickedFace;
  if (sf.length) {
    sf.forEach((p,i)=>drawPoint(p,'#facc15',`${i+1} ${pointNames[i]}`));
    drawPoly(sf, '#facc15', 'rgba(250,204,21,0.05)', 2);
  }

  const showRois = document.getElementById('showRois').checked;
  for (const port of state.generatedPorts.values()) {
    if (showRois && port.roi.length >= 4) drawPoly(port.roi, 'rgba(56,189,248,0.35)', null, 1);
    drawPoly(port.face, port.label===state.selected ? '#ff5252' : 'rgba(34,197,94,0.45)', port.label===state.selected ? 'rgba(250,204,21,0.35)' : null, port.label===state.selected ? 3 : 1);
    ctx.save(); ctx.fillStyle = port.label===state.selected ? '#fff' : 'rgba(229,231,235,0.75)'; ctx.font = port.label===state.selected ? 'bold 14px system-ui' : '11px system-ui'; ctx.fillText(port.label, port.center.x+6, port.center.y+4); ctx.restore();
  }

  // Blue dots show loaded JSON centers only as comparison; they do not drive the manual geometry.
  ctx.save(); ctx.fillStyle='#38bdf8'; ctx.strokeStyle='#0ea5e9';
  for (const [label, c] of state.auditPorts.entries()) { ctx.beginPath(); ctx.arc(c.x,c.y,4,0,Math.PI*2); ctx.fill(); }
  ctx.restore();

  const p = selectedPort();
  if (p) {
    ctx.save(); ctx.strokeStyle='#facc15'; ctx.lineWidth=2; ctx.beginPath(); ctx.arc(p.center.x, p.center.y, 6, 0, Math.PI*2); ctx.stroke(); ctx.restore();
    if (!state.arrowTail || !state.arrowHead) resetArrowForSelected();
    if (state.arrowTail && state.arrowHead) drawArrow(state.arrowTail, state.arrowHead);
  }
  updateClickStatus(); updateOffsetText();
}

function canvasPoint(evt){
  const rect = canvas.getBoundingClientRect();
  return {x:(evt.clientX-rect.left)*(canvas.width/rect.width), y:(evt.clientY-rect.top)*(canvas.height/rect.height)};
}
canvas.addEventListener('mousedown', evt => {
  const p = canvasPoint(evt);
  if (state.arrowTail && dist(p, state.arrowTail) < 22) { state.dragMode='tail'; state.dragGrabOffset = sub(state.arrowTail, p); return; }
  if (state.arrowHead && dist(p, state.arrowHead) < 22) { state.dragMode='head'; state.dragGrabOffset = sub(state.arrowHead, p); return; }
  if (state.clickedFace.length < 4) {
    state.clickedFace.push(p);
    if (state.clickedFace.length === 4) generatePortsFromPolygon();
    draw();
  }
});
canvas.addEventListener('mousemove', evt => {
  if (!state.dragMode) return;
  const p = add(canvasPoint(evt), state.dragGrabOffset || {x:0, y:0});
  const q = {x:clamp(p.x,12,canvas.width-12), y:clamp(p.y,12,canvas.height-12)};
  if (state.dragMode === 'tail') { state.arrowTail = q; syncOffsetInputsFromTail(); }
  if (state.dragMode === 'head') state.arrowHead = q;
  draw();
});
window.addEventListener('mouseup', () => { state.dragMode = null; state.dragGrabOffset = {x:0, y:0}; });
canvas.addEventListener('touchstart', evt => { evt.preventDefault(); canvas.dispatchEvent(new MouseEvent('mousedown', {clientX:evt.touches[0].clientX, clientY:evt.touches[0].clientY})); }, {passive:false});
canvas.addEventListener('touchmove', evt => { evt.preventDefault(); canvas.dispatchEvent(new MouseEvent('mousemove', {clientX:evt.touches[0].clientX, clientY:evt.touches[0].clientY})); }, {passive:false});
window.addEventListener('touchend', () => { state.dragMode = null; state.dragGrabOffset = {x:0, y:0}; });

function resetGeometry(){
  state.clickedFace = [];
  state.generatedPorts.clear();
  state.arrowTail = null; state.arrowHead = null;
  updatePortRadios();
}

function showDisplayImage(data, note){
  const img = new Image();
  img.onload = () => {
    state.img = img; canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
    resetGeometry(); draw();
  };
  img.src = data.image_b64;
  const st = document.getElementById('imageStatus');
  st.innerHTML = `<span class="ok">${note}${data.undistortion_applied ? ' — undistorted server-side; click on this corrected frame.' : ''}</span>`;
}

document.getElementById('file').addEventListener('change', evt => {
  const f = evt.target.files[0]; if (!f) return;
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const alreadyUnd = document.getElementById('alreadyUnd').checked;
      const data = await postJson('/api/image', {image_b64: reader.result, already_undistorted: alreadyUnd, name: f.name});
      showDisplayImage(data, `Loaded ${f.name}`);
    } catch (err) {
      document.getElementById('imageStatus').innerHTML = `<span class="bad">Upload failed: ${err.message}</span>`;
    }
  };
  reader.readAsDataURL(f);
});
document.getElementById('jsonFile').addEventListener('change', evt => { const f=evt.target.files[0]; if (!f) return; const r=new FileReader(); r.onload=()=>parseAuditJson(JSON.parse(r.result)); r.readAsText(f); });
document.getElementById('undoPoint').addEventListener('click', () => { state.clickedFace.pop(); state.generatedPorts.clear(); state.arrowTail=null; state.arrowHead=null; updatePortRadios(); draw(); });
document.getElementById('resetPoints').addEventListener('click', () => { resetGeometry(); draw(); });
document.getElementById('showRois').addEventListener('change', draw);
document.getElementById('pinEdge').addEventListener('change', () => {
  if (state.clickedFace.length === 4) generatePortsFromPolygon();
});
['topMarginMm','bottomMarginMm'].forEach(id => document.getElementById(id).addEventListener('change', () => {
  if (state.clickedFace.length === 4) generatePortsFromPolygon();
}));
document.getElementById('resetDims').addEventListener('click', () => {
  if (!state.dimDefaults) return;
  state.dims = {...state.dimDefaults};
  buildDimControls();
  scheduleReproject();
});
document.getElementById('applyOffset').addEventListener('click', () => { resetArrowForSelected(); draw(); });
document.getElementById('copyJson').addEventListener('click', async () => {
  const p = selectedPort();
  const x = p && state.arrowTail ? (state.arrowTail.x - p.center.x) / state.avgW : null;
  const y = p && state.arrowTail ? (state.arrowTail.y - p.center.y) / state.avgH : null;
  const payload = {
    target_port: state.selected,
    geometry_source: state.geometrySource || 'app.nap_grid_axes.overlay_ports_from_side (side-quad PnP -> 3D front-face projection)',
    clicked_point_order: 'TL, TR, BR, BL (side face, undistorted frame)',
    mobile_formula: 'tail/start = target_center + Offset(X * avgPortWidthPx, Y * avgPortHeightPx)',
    guide_offset_x_ports: x === null ? null : Number(x.toFixed(6)),
    guide_offset_y_ports: y === null ? null : Number(y.toFixed(6)),
    dart_constants: x === null ? null : {
      _provisioningGuideOffsetXPorts: Number(x.toFixed(6)),
      _provisioningGuideOffsetYPorts: Number(y.toFixed(6)),
    },
    avg_port_width_px: Number(state.avgW.toFixed(3)),
    avg_port_height_px: Number(state.avgH.toFixed(3)),
    geometry_dims_mm: state.dims,
    geometry_dims_defaults_mm: state.dimDefaults,
    margins_mm: {
      top: Number(document.getElementById('topMarginMm').value || 0),
      bottom: Number(document.getElementById('bottomMarginMm').value || 0),
    },
    side_face_points_px: state.clickedFace.map((p,i)=>({name:pointNames[i], x:Number(p.x.toFixed(3)), y:Number(p.y.toFixed(3))})),
    generated_target_center_px: p ? {x:Number(p.center.x.toFixed(3)), y:Number(p.center.y.toFixed(3))} : null,
    arrow_tail_px: state.arrowTail ? {x:Number(state.arrowTail.x.toFixed(3)), y:Number(state.arrowTail.y.toFixed(3))} : null,
    arrow_head_px: state.arrowHead ? {x:Number(state.arrowHead.x.toFixed(3)), y:Number(state.arrowHead.y.toFixed(3))} : null,
  };
  await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
  document.getElementById('copyStatus').textContent = 'Copied calibration JSON.';
});

async function loadSample(which){
  try {
    const data = await postJson('/api/load-sample', {which});
    document.getElementById('alreadyUnd').checked = true;
    showDisplayImage(data, `Loaded sample ${which} (already undistorted)`);
  } catch (err) {
    document.getElementById('imageStatus').innerHTML = `<span class="bad">Sample failed: ${err.message}</span>`;
  }
}
async function loadJsonUrl(url){ const r=await fetch(url); if(!r.ok) throw new Error(`${r.status} ${r.statusText}`); parseAuditJson(await r.json()); }
document.getElementById('loadSampleClean').addEventListener('click', () => loadSample('clean'));
document.getElementById('loadSampleAudit').addEventListener('click', () => loadSample('audit'));
document.getElementById('loadSampleJson').addEventListener('click', () => loadJsonUrl('/sample-audit.json').catch(err => document.getElementById('jsonStatus').textContent = `Sample JSON failed: ${err}`));

initDims(); updatePortRadios(); updateClickStatus(); draw();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/sample-audit.json":
            self._send_file(SAMPLE_JSON, "application/json; charset=utf-8")
            return
        if path == "/api/defaults":
            self._send_bytes(json.dumps(api_defaults()).encode("utf-8"), "application/json; charset=utf-8")
            return
        self.send_response(404)
        self.end_headers()
        self.wfile.write(b"Not found")

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/image":
                img = _decode_data_url(str(body["image_b64"]))
                result = api_set_image(
                    img,
                    already_undistorted=bool(body.get("already_undistorted", False)),
                    name=str(body.get("name", "upload")),
                )
            elif path == "/api/load-sample":
                which = str(body.get("which", "clean"))
                sample = SAMPLE_CLEAN_IMAGE if which == "clean" else SAMPLE_IMAGE
                img = cv.imread(str(sample), cv.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"Missing sample file: {sample}")
                # Audit outputs are rendered on the undistorted frame already.
                result = api_set_image(img, already_undistorted=True, name=sample.name)
            elif path == "/api/project":
                result = api_project(
                    body["points_tl_tr_br_bl"],
                    top_margin_mm=float(body.get("top_margin_mm", 0.0)),
                    bottom_margin_mm=float(body.get("bottom_margin_mm", 0.0)),
                    dims_mm=body.get("dims_mm"),
                    pin_edge=bool(body.get("pin_edge", True)),
                )
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"Not found")
                return
            self._send_bytes(json.dumps(result).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:  # surface geometry/decoding errors in the UI
            payload = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists() or not path.is_file():
            self.send_response(404)
            self.end_headers()
            self.wfile.write(f"Missing sample file: {path}".encode("utf-8"))
            return
        self._send_bytes(path.read_bytes(), content_type)

    def _send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
        print(f"{self.address_string()} - {format % args}")


def main() -> int:
    global INTRINSICS
    parser = argparse.ArgumentParser(description="Manual NAP port guidance-arrow offset calibrator")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--calib", default=str(DEFAULT_CALIB), help="Camera calibration .npz/.yaml")
    args = parser.parse_args()
    INTRINSICS = CameraIntrinsics.from_npz_or_yaml(args.calib)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving manual NAP target calibrator at http://{args.host}:{args.port}")
    print(f"Calibration: {args.calib}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
