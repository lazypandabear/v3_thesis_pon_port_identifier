# ============================
# PON NAP — Ports + FIC (mm)
# Blender 3.x/4.x
# ============================
import sys
try:
    import bpy
except ImportError:
    print("\n[ERROR] This script must be run INSIDE Blender.")
    print("  1. Open Blender.")
    print("  2. Go to the 'Scripting' tab.")
    print("  3. Open or paste this script.")
    print("  4. Click 'Run Script'.\n")
    sys.exit(1)
import bmesh
from math import pi

# ----------------------------
# Scene setup: metric in mm
# ----------------------------
def reset_scene_to_mm():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    s = bpy.context.scene
    s.unit_settings.system = 'METRIC'
    s.unit_settings.scale_length = 0.001   # 1 Blender unit = 1 mm
    s.unit_settings.length_unit = 'MILLIMETERS'

reset_scene_to_mm()

# ----------------------------
# PARAMETERS (edit freely)
# ----------------------------
# Port (adapter) outer cuboid (NAP port)
PORT_LEN = 13.0    # X (front-face width)
PORT_HT  = 9.5     # Z (front-face height)
PORT_DP  = 9.5     # Y (depth; +Y is the front direction)

# Margins between ports/columns
V_GAP = 3.0        # vertical gap between ports in a stack (along Z)
H_GAP = 12.0       # horizontal gap between the two stacks (along X, edge-to-edge)

# Array layout
NUM_STACKS = 2
NUM_ROWS_PER_STACK = 12   # total ports = 24 (3 splitters × 8)

# Small front chamfer on the +Y face (mm)
PORT_BEVEL = 0.1

# Labels
ADD_LABELS = True
LABEL_SIZE = 3.2
LABEL_EXTR = 0.5
LABEL_FACE_OFFSET = 0.6   # mm forward from the port mouth along +Y
LABEL_BELOW = -0.5        # mm below the port bottom along -Z

# FIC (field-installable connector) — aligned along +Y
FIC_TOTAL_Y   = 37.0
FIC_GREEN_Y   = 10.0
FIC_GRAY_Y    = 27.0
FIC_HEIGHT_Z  = 8.0
FIC_WIDTH_X   = 9.0
BOOT_LEN_Y    = 15.0
BOOT_DIAM     = 5.0

# --- NEW: choose your preferred way to place FICs ---
# By label (old way, still supported)
FIC_PLACEMENTS = []  # e.g., ["NP1_P1", "NP1_P2"]

# By (splitter, port) index (new way)
# Example: [(1,1)] → NP1_P1 , [(1,1),(1,2)] → NP1_P1 & NP1_P2
FIC_BY_INDEX = [(1,1),(1,2),(1,3),(1,4),(1,5),(1,6),(1,7),(1,8),(2,1),(2,2),(2,3),(2,4),(2,5),(2,6)]  # <--- edit this list

# ----------------------------
# Materials
# ----------------------------
def get_or_make_mat(name, rgba):
    mat = bpy.data.materials.get(name)
    if not mat:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.55
    return mat

MAT_PORT  = get_or_make_mat("PortGreen", (0.20, 0.65, 0.20, 1.0))
MAT_GRAY  = get_or_make_mat("FICGray",   (0.70, 0.70, 0.72, 1.0))
MAT_DKGRN = get_or_make_mat("FICGreen",  (0.10, 0.45, 0.12, 1.0))
MAT_TEXT  = get_or_make_mat("TextInk",   (0.95, 0.95, 0.95, 1.0))

# ----------------------------
# Geometry helpers
# ----------------------------
def add_cuboid(name, size_xyz, location=(0,0,0), mat=None,
               bevel_mm=0.0, bevel_only_front=False,
               front_axis='Y', front_sign=-1):
    x,y,z = size_xyz
    bpy.ops.mesh.primitive_cube_add(size=1, enter_editmode=False, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.scale = (x/2.0, y/2.0, z/2.0)
    bpy.context.view_layer.update()

    if bevel_mm > 0.0:
        if bevel_only_front:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='EDIT')
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.ensure_lookup_table()

            def face_metric(f):
                c = f.calc_center_median()
                if front_axis.upper() == 'X':
                    v = c.x
                elif front_axis.upper() == 'Y':
                    v = c.y
                else:
                    v = c.z
                return -v if front_sign < 0 else v  # pick min for -Y, max for +Y

            front_face = max(bm.faces, key=face_metric)
            for e in bm.edges:
                e.select_set(False)
            for e in front_face.edges:
                e.select_set(True)
            bmesh.update_edit_mesh(obj.data)
            bpy.ops.mesh.bevel(offset=bevel_mm, offset_type='OFFSET', segments=2, profile=0.7, affect='EDGES')
            bpy.ops.object.mode_set(mode='OBJECT')
        else:
            mod = obj.modifiers.new("Bevel", 'BEVEL')
            mod.width = bevel_mm
            mod.segments = 2
            mod.profile = 0.7

    if mat:
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
    return obj


def make_port(name="NAP_Port"):
    # X=width, Y=depth (front is +Y), Z=height
    port = add_cuboid(
        name=name,
        size_xyz=(PORT_LEN, PORT_DP, PORT_HT),
        location=(0,0,0),            # we will position per-instance
        mat=MAT_PORT,
        bevel_mm=PORT_BEVEL,
        bevel_only_front=True,
        front_axis='Y',
        front_sign=-1                # <- bevel the -Y-selected front face (front edge rounding)
    )
    return port


def add_text(label, loc, size_mm=2, extr=0.5):
    bpy.ops.object.text_add(location=loc, enter_editmode=False)
    txt = bpy.context.object
    txt.data.body = label
    txt.data.size = size_mm
    txt.data.extrude = extr
    txt.data.align_x = 'CENTER'
    txt.data.align_y = 'CENTER'
    # Face +Y and read upright in Front view
    txt.rotation_euler = (pi/2, 0.0, 0.0)   # pitch only; no Z spin (prevents mirrored text)
    if txt.data.materials:
        txt.data.materials[0] = MAT_TEXT
    else:
        txt.data.materials.append(MAT_TEXT)
    return txt


def make_fic(name="FIC", at=(0,0,0)):
    """
    'at' = mouth center at the panel plane (x, y=0, z).
    FIC inserts from negative Y up to Y=0 (green tip ends at 0).
    """
    fic_parent = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(fic_parent)
    fic_parent.empty_display_type = 'PLAIN_AXES'
    fic_parent.location = (0,0,0) # children placed with absolute coords

    # Green nose: spans [-FIC_GREEN_Y, 0] → center at -FIC_GREEN_Y/2
    green = add_cuboid(
        name=f"{name}_Green",
        size_xyz=(FIC_WIDTH_X, FIC_GREEN_Y, FIC_HEIGHT_Z),
        location=(at[0], -FIC_GREEN_Y/2.0, at[2]),
        mat=MAT_DKGRN,
        bevel_mm=0.4,
        bevel_only_front=True,
        front_axis='Y',
        front_sign=-1
    )
    green.parent = fic_parent

    # Gray body behind: spans [-(FIC_GREEN_Y+FIC_GRAY_Y), -FIC_GREEN_Y]
    gray_center_y = -(FIC_GREEN_Y + FIC_GREEN_Y/3.0)
    gray = add_cuboid(
        name=f"{name}_Gray",
        size_xyz=(FIC_WIDTH_X, FIC_GRAY_Y, FIC_HEIGHT_Z),
        location=(at[0], gray_center_y, at[2]),
        mat=MAT_GRAY,
        bevel_mm=0.3
    )
    gray.parent = fic_parent

    # -----------------------------
    # DROP CABLE (Bezier curve)
    # -----------------------------
    start_y = gray_center_y - (FIC_GRAY_Y / 4.0)
    start = (at[0], start_y, at[2])
    mid1 = (at[0], start_y - 25.0, at[2] + 0.0)
    mid2 = (at[0], start_y - 70.0, at[2] + 20.0)
    end = (at[0], start_y - 100.0, at[2] - 50.0)

    curve_data = bpy.data.curves.new(f"{name}_DropCurve", type='CURVE')
    curve_data.dimensions = '3D'
    spline = curve_data.splines.new('BEZIER')
    spline.bezier_points.add(3)  # total of 4 points

    pts = [start, mid1, mid2, end]
    for i, p in enumerate(spline.bezier_points):
        p.co = pts[i]
        p.handle_left_type = 'AUTO'
        p.handle_right_type = 'AUTO'

    curve_data.bevel_depth = 0.8   # radius ~0.8 mm (≈1.6 mm cable)
    curve_data.bevel_resolution = 8
    curve_data.fill_mode = 'FULL'

    curve_obj = bpy.data.objects.new(f"{name}_DropCable", curve_data)
    bpy.context.collection.objects.link(curve_obj)
    curve_obj.parent = fic_parent

    # Cable material
    cable_mat = get_or_make_mat("CableBlack", (0.02, 0.02, 0.02, 1.0))
    if len(curve_data.materials) == 0:
        curve_data.materials.append(cable_mat)

    return fic_parent




# ----------------------------
# Helpers for FIC placement
# ----------------------------
def _labels_from_indices(index_list):
    """
    Convert [(splitter, port), ...] to label strings like 'NP1_P1'.
    Performs basic validation (splitter>=1, port in 1..8).
    """
    labels = []
    for s, p in index_list:
        if s < 1:
            print(f"[WARN] Splitter index must be >=1. Skipping ({s},{p}).")
            continue
        if p < 1 or p > 8:
            print(f"[WARN] Port index must be in 1..8. Skipping ({s},{p}).")
            continue
        labels.append(f"NP{s}_P{p}")
    return labels


# ----------------------------
# Build array (2 stacks × 12)
# Axes:
#   X → left/right (columns)
#   Z → up/down (rows)
#   Y → front/back (front is +Y)
# Numbering:
#   Right stack top→bottom, then Left stack top→bottom.
#   Labels in blocks of 8: NP1_P1..P8, NP2_P1..P8, NP3_P1..P8.
# ----------------------------
def build_nap_array():
    pitch_z = PORT_HT/2 + V_GAP
    pitch_x = PORT_LEN/2 + H_GAP
    top_z = (NUM_ROWS_PER_STACK - 1) * 0.5 * pitch_z

    port_mouth_by_label = {}

    for stack_idx in range(NUM_STACKS):          # 0=right, 1=left
        x = (0.5 - stack_idx) * pitch_x         # right = +X, left = -X

        for row in range(NUM_ROWS_PER_STACK):    # top→bottom
            z = top_z - row * pitch_z

            # Create port centered at (x, 0, z); front mouth is at y = +PORT_DP/2
            global_idx = stack_idx * NUM_ROWS_PER_STACK + row  # 0..23

            splitter_idx = (global_idx // 8) + 1              # 1..3
            port_in_split = (global_idx % 8) + 1              # 1..8
            np_label = f"NP{splitter_idx}_P{port_in_split}"   # e.g., NP2_P3

            port = make_port(name=f"Port_{np_label}")
            port.location = (x, 0.0, z)

            # Text: under the port (−Z), slightly in front (+Y)
            if ADD_LABELS:
                label_y = PORT_DP/2 + LABEL_FACE_OFFSET
                label_z = z - (PORT_HT/2 + LABEL_BELOW)
                add_text(np_label, loc=(x, label_y, label_z), size_mm=LABEL_SIZE, extr=LABEL_EXTR)

            # Save mouth location for optional FIC placement
            mouth = (x, PORT_DP/2, z)
            port_mouth_by_label[np_label] = mouth

    # --- Build the combined set of requested FIC labels ---
    wanted_labels = set(FIC_PLACEMENTS or [])
    wanted_labels.update(_labels_from_indices(FIC_BY_INDEX or []))

    # Drop FIC(s) at requested labels
    for lab in sorted(wanted_labels):
        if lab in port_mouth_by_label:
            make_fic(name=f"FIC_{lab}", at=port_mouth_by_label[lab])
        else:
            print(f"[WARN] Requested FIC for '{lab}' but no matching port label was generated.")

    # Center the whole model nicely
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.context.scene.objects:
        obj.select_set(True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    bpy.ops.object.select_all(action='DESELECT')
    
#bpy.context.space_data.overlay.show_relationship_lines = False
build_nap_array()
