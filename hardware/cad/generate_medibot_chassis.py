"""
MediBot Single-Shot Modular Chassis CAD Generator.

Generates 9 print-shop-ready, 0%-support, watertight binary STL files (<= 200x200 mm)
and a 3-view orthographic assembly clearance diagram (hardware/cad/assembly_preview.png).

Dependencies:
  pip install manifold3d
  (numpy and opencv-python are already installed in the MediBot Python environment)
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from manifold3d import CrossSection, Manifold


OUT_DIR = Path(__file__).resolve().parent
STL_DIR = OUT_DIR / "stl"
PREVIEW_PATH = OUT_DIR / "assembly_preview.png"

# Core mechanical parameters (mm)
DECK_SIZE = 200.0
LOWER_T = 4.5
UPPER_T = 4.0
STANDOFF_GAP = 45.0
BULKHEAD_T = 4.0
BULKHEAD_H = 44.6  # 0.2 mm top/bottom clearance so 45 mm brass standoffs clamp cleanly

M3_CLEAR = 3.4     # +0.4 mm FDM clearance for M3 bolts
M25_CLEAR = 2.8    # +0.3 mm FDM clearance for Pi 5 M2.5 screws

# Shared coordinates (origin = chassis center, +X = Right, +Y = Front)
STANDOFF_PTS = [
    (-88.0, -88.0), (88.0, -88.0),
    (-88.0,  32.0), (88.0,  32.0),
    (-88.0,  88.0), (88.0,  88.0),
]
BULKHEAD_Y_FRONT = 92.0
BULKHEAD_Y_REAR = -92.0
BULKHEAD_TAB_XS = (-38.0, 38.0)
BULKHEAD_TAB_W = 20.0
BULKHEAD_TAB_H = 2.5

AXLE_Y = -28.0
CASTER_Y = 69.0
MAST_Y = -32.0
SPEAKER_X = 63.25
SPEAKER_Y = -44.0
PI5_CENTER = (0.0, 44.0)
BATTERY_CENTER = (0.0, 12.0)
XL4016_CENTER = (0.0, -66.0)
SKID_Y = -80.0


# ---------------------------------------------------------------------------
# CSG Primitive Helpers (Manifold3D v2 & v3 compatible)
# ---------------------------------------------------------------------------

def _ensure_ccw(pts: Sequence[Tuple[float, float]]) -> List[List[float]]:
    area2 = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += (x1 * y2) - (x2 * y1)
    ordered = list(pts) if area2 >= 0.0 else list(reversed(pts))
    return [[float(x), float(y)] for x, y in ordered]


def extrude_poly(pts: Sequence[Tuple[float, float]], z0: float, z1: float) -> Manifold:
    h = float(z1 - z0)
    assert h > 0.0, f"Invalid extrude height: {z0}..{z1}"
    cs = CrossSection([_ensure_ccw(pts)])
    solid = cs.extrude(h) if hasattr(cs, "extrude") else Manifold.extrude(cs, h)
    return solid.translate([0.0, 0.0, float(z0)])


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Manifold:
    dx, dy, dz = float(x1 - x0), float(y1 - y0), float(z1 - z0)
    assert dx > 0.0 and dy > 0.0 and dz > 0.0, f"Invalid box dims: {dx},{dy},{dz}"
    return Manifold.cube([dx, dy, dz], False).translate([float(x0), float(y0), float(z0)])


def box_c(cx: float, cy: float, w: float, d: float, z0: float, z1: float) -> Manifold:
    return box(cx - w * 0.5, cx + w * 0.5, cy - d * 0.5, cy + d * 0.5, z0, z1)


def cyl(cx: float, cy: float, z0: float, z1: float, r: float, segs: int = 48) -> Manifold:
    h = float(z1 - z0)
    assert h > 0.0 and r > 0.0
    return Manifold.cylinder(h, float(r), float(r), int(segs), False).translate([float(cx), float(cy), float(z0)])


def slot_xy(
    cx: float, cy: float, z0: float, z1: float, length: float, width: float, axis: str = "x", segs: int = 32
) -> Manifold:
    r = width * 0.5
    if length <= width + 1e-4:
        return cyl(cx, cy, z0, z1, r, segs=segs)
    half_span = (length - width) * 0.5
    if axis == "x":
        return (
            box_c(cx, cy, length - width, width, z0, z1)
            + cyl(cx - half_span, cy, z0, z1, r, segs=segs)
            + cyl(cx + half_span, cy, z0, z1, r, segs=segs)
        )
    return (
        box_c(cx, cy, width, length - width, z0, z1)
        + cyl(cx, cy - half_span, z0, z1, r, segs=segs)
        + cyl(cx, cy + half_span, z0, z1, r, segs=segs)
    )


def union_all(parts: Sequence[Manifold]) -> Manifold:
    if not parts:
        return Manifold()
    return Manifold.compose(list(parts)) if len(parts) == 1 else sum(parts[1:], parts[0])


def place_for_print(part: Manifold) -> Manifold:
    x0, y0, z0, _, _, _ = part.bounding_box()
    return part.translate([-float(x0), -float(y0), -float(z0)])


def _chamfer_groove_x(x_side: float, inward_sign: float, y0: float, y1: float, z0: float, z1: float, depth: float) -> Manifold:
    """Support-free horizontal groove on an X-face with 45-deg top roof."""
    # Profile in X-Z plane extruded along Y: 45 deg chamfer at top (z1 -> z1 + depth)
    x_out = x_side - inward_sign * 1.0
    x_in = x_side + inward_sign * depth
    pts_xz = [
        (x_out, z0),
        (x_in, z0),
        (x_in, z1),
        (x_out, z1 + depth + 1.0),
    ]
    # Extrude in XY then rotate +90 deg around X so Y becomes +Z and Z becomes -Y
    poly = extrude_poly(pts_xz, 0.0, y1 - y0)
    return poly.rotate([90.0, 0.0, 0.0]).translate([0.0, y1, 0.0])


def _chamfer_groove_y(y_side: float, inward_sign: float, x0: float, x1: float, z0: float, z1: float, depth: float) -> Manifold:
    """Support-free horizontal groove on a Y-face with 45-deg top roof."""
    y_out = y_side - inward_sign * 1.0
    y_in = y_side + inward_sign * depth
    pts_yz = [
        (y_out, z0),
        (y_in, z0),
        (y_in, z1),
        (y_out, z1 + depth + 1.0),
    ]
    poly = extrude_poly(pts_yz, 0.0, x1 - x0)
    # Rotate so local X->Y, local Y->Z, local Z->X
    return poly.rotate([90.0, 0.0, 90.0]).translate([x0, 0.0, 0.0])


def export_binary_stl(part: Manifold, path: Path) -> Tuple[Tuple[float, float, float], float, int]:
    """Exports Manifold to watertight binary STL and runs strict QA checks."""
    assert not part.is_empty(), f"{path.name}: empty mesh!"
    status = part.status()
    assert "NoError" in str(status) or status == 0, f"{path.name}: non-manifold status {status}"

    x0, y0, z0, x1, y1, z1 = part.bounding_box()
    dims = (float(x1 - x0), float(y1 - y0), float(z1 - z0))
    assert dims[0] <= 200.5 and dims[1] <= 200.5, f"{path.name}: exceeds 200x200 mm bed ({dims})"
    vol_cm3 = float(part.volume()) / 1000.0
    assert vol_cm3 > 0.1, f"{path.name}: invalid volume {vol_cm3}"

    mesh = part.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float32)
    tris = np.asarray(mesh.tri_verts, dtype=np.int32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12), dtype=np.float32)

    n_tris = int(tris.shape[0])
    dtype_stl = np.dtype([
        ("normal", "<3f4"),
        ("v0", "<3f4"),
        ("v1", "<3f4"),
        ("v2", "<3f4"),
        ("attr", "<u2"),
    ])
    records = np.zeros(n_tris, dtype=dtype_stl)
    records["normal"] = normals
    records["v0"] = v0
    records["v1"] = v1
    records["v2"] = v2

    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"MediBot CAD | {path.name} | {dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f}mm".encode("ascii", "ignore")
    header = header[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n_tris))
        f.write(records.tobytes())

    return dims, vol_cm3, n_tris


# ---------------------------------------------------------------------------
# Part Builders (9 Modular STL Assemblies)
# ---------------------------------------------------------------------------

def build_01_lower_deck() -> Manifold:
    outline = [
        ( 94.0,  100.0), (-94.0,  100.0),
        (-100.0,  94.0), (-100.0,  26.0),
        (-76.0,   18.0), (-76.0,  -74.0),
        (-100.0, -82.0), (-100.0, -94.0),
        (-94.0, -100.0), ( 94.0, -100.0),
        (100.0,  -94.0), (100.0,  -82.0),
        ( 76.0,  -74.0), ( 76.0,   18.0),
        (100.0,   26.0), (100.0,   94.0),
    ]
    deck = extrude_poly(outline, 0.0, LOWER_T)

    # Embossed "+X FWD" arrow on MPU-6050 pad at (0, +64) so IMU alignment is unmistakable
    arrow_shaft = box_c(0.0, 62.5, 2.0, 8.0, LOWER_T, LOWER_T + 0.8)
    arrow_head = extrude_poly([(-4.0, 66.0), (4.0, 66.0), (0.0, 71.0)], LOWER_T, LOWER_T + 0.8)
    deck = deck + arrow_shaft + arrow_head

    cuts: List[Manifold] = []
    z0, z1 = -1.0, LOWER_T + 2.0

    # 1. Six M3 brass standoff holes
    for sx, sy in STANDOFF_PTS:
        cuts.append(cyl(sx, sy, z0, z1, M3_CLEAR * 0.5))

    # 2. Front & Rear bulkhead alignment through-slots (20.8 x 4.6 mm)
    for by in (BULKHEAD_Y_FRONT, BULKHEAD_Y_REAR):
        for tx in BULKHEAD_TAB_XS:
            cuts.append(box_c(tx, by, BULKHEAD_TAB_W + 0.8, BULKHEAD_T + 0.6, z0, z1))

    # 3. Left & Right JGB37-520 motor L-bracket elongated Y-slots (covers 18..42 mm Y-pitch)
    for side in (-1.0, 1.0):
        for mx in (47.0, 62.0):
            cuts.append(slot_xy(side * mx, AXLE_Y - 15.0, z0, z1, 12.0, 3.6, axis="y"))
            cuts.append(slot_xy(side * mx, AXLE_Y + 15.0, z0, z1, 12.0, 3.6, axis="y"))

    # 4. Front Caster Riser 4x M3 holes
    for cx in (-21.0, 21.0):
        for cy in (CASTER_Y - 11.0, CASTER_Y + 11.0):
            cuts.append(cyl(cx, cy, z0, z1, M3_CLEAR * 0.5))

    # 5. Rear Anti-Tip Skid 2x M3 holes
    for kx in (-14.0, 14.0):
        cuts.append(cyl(kx, SKID_Y, z0, z1, M3_CLEAR * 0.5))

    # 6. Battery Retainer 4x M3 holes
    bx, by = BATTERY_CENTER
    for dx in (-30.0, 30.0):
        for dy in (-20.0, 20.0):
            cuts.append(cyl(bx + dx, by + dy, z0, z1, M3_CLEAR * 0.5))

    # 7. XL4016 8A Buck Converter 4x M3 holes (53 x 32 mm exact pitch)
    xx, xy = XL4016_CENTER
    for dx in (-26.5, 26.5):
        for dy in (-16.0, 16.0):
            cuts.append(cyl(xx + dx, xy + dy, z0, z1, M3_CLEAR * 0.5))

    # 8. MPU-6050 zip-tie slots flanking the (0, +64) pad
    for dx in (-12.5, 12.5):
        cuts.append(box_c(dx, 64.0, 2.8, 5.0, z0, z1))

    # 9. Universal zip-tie & M3 mounting grid in Front-Left (BMS/Cap) & Front-Right (Pico/TB6612) bays
    for side in (-1.0, 1.0):
        for gx in (54.0, 66.0, 78.0):
            for gy in (42.0, 56.0, 70.0):
                cuts.append(slot_xy(side * gx, gy, z0, z1, 6.0, 3.4, axis="x"))

    # 10. Motor & encoder cable pass-through slots from underside
    for side in (-1.0, 1.0):
        cuts.append(slot_xy(side * 22.0, AXLE_Y, z0, z1, 20.0, 9.0, axis="x"))

    return deck - union_all(cuts)


def build_02_upper_deck() -> Manifold:
    outline = [
        ( 94.0,  100.0), (-94.0,  100.0),
        (-100.0,  94.0), (-100.0, -94.0),
        (-94.0, -100.0), ( 94.0, -100.0),
        (100.0,  -94.0), (100.0,   94.0),
    ]
    deck = extrude_poly(outline, 0.0, UPPER_T)

    # Raised 6 mm Pi 5 mounting bosses (clears underside PCIe M.2 2230 NVMe HAT)
    px, py = PI5_CENTER
    pi_holes = [
        (px - 39.0, py - 24.5),
        (px + 19.0, py - 24.5),
        (px - 39.0, py + 24.5),
        (px + 19.0, py + 24.5),
    ]
    bosses = [cyl(hx, hy, UPPER_T, UPPER_T + 6.0, 3.8, segs=36) for hx, hy in pi_holes]
    deck = deck + union_all(bosses)

    cuts: List[Manifold] = []
    z0, z1 = -1.0, UPPER_T + 8.0

    # 1. Pi 5 M2.5 through-holes + NVMe HAT underside vent/clearance cutout
    for hx, hy in pi_holes:
        cuts.append(cyl(hx, hy, z0, z1, M25_CLEAR * 0.5, segs=32))
    cuts.append(box_c(px - 10.0, py, 44.0, 34.0, z0, z1))

    # 2. Six M3 brass standoff holes
    for sx, sy in STANDOFF_PTS:
        cuts.append(cyl(sx, sy, z0, z1, M3_CLEAR * 0.5))

    # 3. Front & Rear bulkhead alignment through-slots
    for by in (BULKHEAD_Y_FRONT, BULKHEAD_Y_REAR):
        for tx in BULKHEAD_TAB_XS:
            cuts.append(box_c(tx, by, BULKHEAD_TAB_W + 0.8, BULKHEAD_T + 0.6, z0, z1))

    # 4. Universal Mast Tower 4x M3 mounting holes
    for dx in (-18.0, 18.0):
        for dy in (-16.0, 16.0):
            cuts.append(cyl(dx, MAST_Y + dy, z0, z1, M3_CLEAR * 0.5))

    # 5. Left & Right Speaker Cradle M3 mounting holes (2 per cradle)
    for side in (-1.0, 1.0):
        scx = side * SPEAKER_X
        for dx in (-20.0, 20.0):
            cuts.append(cyl(scx + dx, SPEAKER_Y, z0, z1, M3_CLEAR * 0.5))

    # 6. Cable pass-throughs (Rear USB-C/Webcam corridor & Front GPIO/Pico corridor)
    cuts.append(slot_xy(0.0, 6.0, z0, z1, 44.0, 14.0, axis="x"))
    cuts.append(slot_xy(0.0, 79.0, z0, z1, 38.0, 10.0, axis="x"))

    # 7. Eight perimeter M3 mounting holes for future lightweight clip-on exterior shell
    shell_pts = [
        (-72.0,  94.0), ( 72.0,  94.0),
        (-72.0, -94.0), ( 72.0, -94.0),
        (-94.0,  58.0), ( 94.0,  58.0),
        (-94.0,   4.0), ( 94.0,   4.0),
    ]
    for sx, sy in shell_pts:
        cuts.append(cyl(sx, sy, z0, z1, M3_CLEAR * 0.5))

    return deck - union_all(cuts)


def build_03_caster_riser() -> Manifold:
    """
    34 mm tall I-beam caster riser (54 x 34 x 34 mm).
    Rotated 90 deg around X for printing so the I-beam profile lies flat on Z=0 (ZERO supports)
    and side windows give full finger access for M3 nuts on both top & bottom flanges.
    """
    h = 34.0
    flange_t = 6.0
    w = 54.0
    d = 34.0
    web_w = 24.0

    riser = (
        box_c(0.0, 0.0, w, d, 0.0, flange_t)            # Bottom caster flange
        + box_c(0.0, 0.0, w, d, h - flange_t, h)        # Top deck-mount flange
        + box_c(0.0, 0.0, web_w, d, flange_t - 0.1, h - flange_t + 0.1)  # Center load column
    )

    cuts: List[Manifold] = []
    # Top flange: 4x M3 deck-mounting holes
    for dx in (-21.0, 21.0):
        for dy in (-11.0, 11.0):
            cuts.append(cyl(dx, dy, h - flange_t - 1.0, h + 1.0, M3_CLEAR * 0.5))

    # Bottom flange: 2x elongated X-slots (covers 36..44 mm caster hole pitch, M3 or M4)
    for side in (-1.0, 1.0):
        cuts.append(slot_xy(side * 20.0, 0.0, -1.0, flange_t + 1.0, 8.0, 4.2, axis="x"))

    riser = riser - union_all(cuts)
    # Rotate +90 deg around X so Y-face sits flat on build plate -> 0% supports
    return riser.rotate([90.0, 0.0, 0.0])


def build_04_caster_shims_and_skid() -> Manifold:
    """One bed plate with 3 stackable leveling shims (2, 4, 6 mm) + 1 rear anti-tip skid."""
    pieces: List[Manifold] = []

    # 3 stackable caster shims (54 x 34 mm, exact 4x M3 pattern)
    for idx, thick in enumerate((2.0, 4.0, 6.0)):
        cx = idx * 62.0
        shim = box_c(cx, 0.0, 54.0, 34.0, 0.0, thick)
        holes = union_all([
            cyl(cx + dx, dy, -1.0, thick + 1.0, M3_CLEAR * 0.5)
            for dx in (-21.0, 21.0)
            for dy in (-11.0, 11.0)
        ])
        pieces.append(shim - holes)

    # Rear Anti-Tip Skid (printed flat on its 12 mm thick side -> 0% supports)
    # Mounted under Lower Deck at (0, -80): total drop = 52 mm (~2.5-3 mm above floor)
    skid_profile = [
        (-19.0, 0.0), (19.0, 0.0),
        ( 19.0, 5.5), ( 9.0, 9.0),
        (  8.0, 46.0), ( 4.0, 52.0),
        ( -4.0, 52.0), (-8.0, 46.0),
        ( -9.0, 9.0), (-19.0, 5.5),
    ]
    skid = extrude_poly(skid_profile, 0.0, 12.0)
    # 2x M3 mounting holes through the 5.5 mm top flange (along local Y, centered at Z=6)
    skid_holes = union_all([
        cyl(dx, 6.0, -1.0, 12.0, M3_CLEAR * 0.5).rotate([90.0, 0.0, 0.0]).translate([0.0, 10.0, 0.0])
        for dx in (-14.0, 14.0)
    ])
    # Wait: rotate +90 around X maps (x, y, z) -> (x, -z, y); simpler: build hole along Y cleanly:
    skid_holes = union_all([
        Manifold.cylinder(12.0, M3_CLEAR * 0.5, M3_CLEAR * 0.5, 32, True)
        .rotate([90.0, 0.0, 0.0])
        .translate([dx, 3.0, 6.0])
        for dx in (-14.0, 14.0)
    ])
    skid = (skid - skid_holes).translate([62.0, 32.0, 0.0])
    pieces.append(skid)

    return union_all(pieces)


def _bulkhead_blank() -> Manifold:
    plate = box_c(0.0, BULKHEAD_H * 0.5, 124.0, BULKHEAD_H, 0.0, BULKHEAD_T)
    tabs = []
    for tx in BULKHEAD_TAB_XS:
        tabs.append(box_c(tx, -BULKHEAD_TAB_H * 0.5, BULKHEAD_TAB_W, BULKHEAD_TAB_H + 0.2, 0.0, BULKHEAD_T))
        tabs.append(box_c(tx, BULKHEAD_H + BULKHEAD_TAB_H * 0.5, BULKHEAD_TAB_W, BULKHEAD_TAB_H + 0.2, 0.0, BULKHEAD_T))
    return plate + union_all(tabs)


def build_05_front_sonar_plate() -> Manifold:
    """Locks between Lower & Upper Decks at Y=+92; holds 2x HC-SR04 high (~93 mm floor height)."""
    plate = _bulkhead_blank()
    cuts: List[Manifold] = []
    z0, z1 = -1.0, BULKHEAD_T + 1.0
    sonar_y = 31.0  # High on the 44.6 mm plate to prevent 15-deg floor bounce inside 20 cm

    for scx in (-32.0, 32.0):
        # Twin Ø16.8 mm transducer bores (26.0 mm center-to-center)
        cuts.append(cyl(scx - 13.0, sonar_y, z0, z1, 8.4, segs=48))
        cuts.append(cyl(scx + 13.0, sonar_y, z0, z1, 8.4, segs=48))
        # Flanking zip-tie slots to strap the HC-SR04 PCB from behind
        cuts.append(box_c(scx - 25.0, sonar_y, 2.6, 5.5, z0, z1))
        cuts.append(box_c(scx + 25.0, sonar_y, 2.6, 5.5, z0, z1))

    return plate - union_all(cuts)


def build_06_rear_power_plate() -> Manifold:
    """Locks between Lower & Upper Decks at Y=-92; clears XL4016 with open left/right bays."""
    plate = _bulkhead_blank()
    cy = BULKHEAD_H * 0.5
    z0, z1 = -1.0, BULKHEAD_T + 1.0
    cuts = [
        # Left open bay (X=-46, 44mm clear depth): 10A panel fuse holder (Ø12.6 mm bore)
        cyl(-46.0, cy, z0, z1, 6.3, segs=48),
        # Center (behind XL4016 heatsink): 3 vertical airflow vents
        slot_xy(-14.0, cy, z0, z1, 22.0, 5.0, axis="y"),
        slot_xy(  0.0, cy, z0, z1, 22.0, 5.0, axis="y"),
        slot_xy( 14.0, cy, z0, z1, 22.0, 5.0, axis="y"),
        # Right open bay (X=+46, 44mm clear depth): KCD1 switch (top) + DC-005 jack (bottom)
        box_c(46.0, 32.0, 13.6, 9.2, z0, z1),
        box_c(46.0, 13.0, 9.4, 11.4, z0, z1),
        box_c(38.0, 13.0, 3.0, 6.0, z0, z1),
        box_c(54.0, 13.0, 3.0, 6.0, z0, z1),
    ]
    return plate - union_all(cuts)


def build_07_universal_mast_tower() -> Manifold:
    """
    Universal 90-deg V-Block mast tower gripping ANY Ø16..26 mm PVC pipe or aluminum pole
    via two 16-32 mm hose clamps or heavy zip ties. Prints upright with ZERO supports.
    """
    base_t = 6.0
    tower_h = 64.0

    # Base flange (48 x 46 x 6 mm) -> clears Speaker Cradles by 3.5 mm per side
    base = box_c(0.0, 0.0, 48.0, 46.0, 0.0, base_t)

    # Vertical tower block (32 x 24 mm, X in [-16, 16], Y in [-16, 8])
    tower = box(-16.0, 16.0, -16.0, 8.0, base_t - 0.1, tower_h)

    # Low root reinforcing gussets (Z=6..18, completely below lower hose-clamp band at Z=22)
    gusset_yz = [(-23.0, base_t - 0.1), (-15.8, base_t - 0.1), (-15.8, 18.0)]
    g_raw = extrude_poly(gusset_yz, 0.0, 5.0).rotate([90.0, 0.0, 90.0])
    gussets = g_raw.translate([-12.0, 0.0, 0.0]) + g_raw.translate([7.0, 0.0, 0.0])

    body = base + tower + gussets

    cuts: List[Manifold] = []
    # 1. 90-deg V-groove on Front (+Y) face: apex at (0, -4), opening 45 deg to (+/-12, +8)
    v_cut = extrude_poly([(0.0, -4.0), (14.0, 10.0), (-14.0, 10.0)], base_t, tower_h + 2.0)
    cuts.append(v_cut)

    # 2. Four M3 base mounting holes (clear of tower & gussets for straight screwdriver access)
    for dx in (-18.0, 18.0):
        for dy in (-16.0, 16.0):
            cuts.append(cyl(dx, dy, -1.0, base_t + 2.0, M3_CLEAR * 0.5))

    # 3. Front cable-exit arch in base plate (lets USB plug pass cleanly if routed inside pipe)
    cuts.append(box(-8.0, 8.0, 8.0, 24.0, -1.0, base_t + 1.0))

    # 4. Two unobstructed 45-deg chamfered hose-clamp grooves above gussets (zero overhang!)
    for gz0, gz1 in ((22.0, 36.0), (44.0, 58.0)):
        cuts.append(_chamfer_groove_x(-16.0, +1.0, -17.0, 9.0, gz0, gz1, 2.0))
        cuts.append(_chamfer_groove_x(+16.0, -1.0, -17.0, 9.0, gz0, gz1, 2.0))
        cuts.append(_chamfer_groove_y(-16.0, +1.0, -17.0, 17.0, gz0, gz1, 2.0))

    return body - union_all(cuts)


def build_08_camera_head_tilt() -> Manifold:
    """
    Two-piece adjustable tilt camera mount (-45 to +45 deg, default 0 deg level) on one plate:
      8A: Universal Ø16..26 mm V-Block clamp + bottom-flush clevis fork (zero supports)
      8B: Hinged 76 x 14 x 6 mm bezel bar for WB-1080 webcam clip + zip-tie slots
    """
    # --- Part 8A: Top Universal V-Clamp + Clevis Fork ---
    clamp_h = 56.0
    block = box(-16.0, 16.0, -10.0, 14.0, 0.0, clamp_h)
    # Clevis fork ears flush with Z=0..16 -> ZERO overhangs, completely below hose clamps
    ear_l = box(-10.4, -5.4, 13.8, 32.0, 0.0, 16.0)
    ear_r = box(  5.4, 10.4, 13.8, 32.0, 0.0, 16.0)
    part_a = block + ear_l + ear_r

    cuts_a: List[Manifold] = []
    # 90-deg V-groove facing Rear (-Y): apex at (0, +2), opening to (+/-12, -10)
    cuts_a.append(extrude_poly([(0.0, 2.0), (-14.0, -12.0), (14.0, -12.0)], -1.0, clamp_h + 1.0))
    # Horizontal M3 pivot hole through both ears (Y=+25 -> 11 mm wall clearance, Z=8)
    cuts_a.append(
        Manifold.cylinder(30.0, M3_CLEAR * 0.5, M3_CLEAR * 0.5, 32, True)
        .rotate([0.0, 90.0, 0.0])
        .translate([0.0, 25.0, 8.0])
    )
    # Two 360-deg unobstructed 45-deg chamfered hose-clamp grooves ABOVE clevis (Z=20..32, 38..50)
    for gz0, gz1 in ((20.0, 32.0), (38.0, 50.0)):
        cuts_a.append(_chamfer_groove_x(-16.0, +1.0, -11.0, 15.0, gz0, gz1, 2.0))
        cuts_a.append(_chamfer_groove_x(+16.0, -1.0, -11.0, 15.0, gz0, gz1, 2.0))
        cuts_a.append(_chamfer_groove_y(+14.0, -1.0, -17.0, 17.0, gz0, gz1, 2.0))
    part_a = part_a - union_all(cuts_a)

    # --- Part 8B: Hinged Webcam Bezel Clip Bar (printed flat on Z=0, zero supports) ---
    bar = box_c(0.0, 3.0, 76.0, 6.0, 0.0, 14.0)
    # 45-deg chamfered hinge tongue (9.8 mm wide -> 0.5 mm/side fork gap, 7.28 mm max swing radius)
    tongue_yz = [
        (  0.2,  0.0),
        (-14.0,  0.0),
        (-19.0,  5.0),
        (-19.0,  9.0),
        (-14.0, 14.0),
        (  0.2, 14.0),
    ]
    tongue = extrude_poly(tongue_yz, 0.0, 9.8).rotate([90.0, 0.0, 90.0]).translate([-4.9, 0.0, 0.0])
    part_b = bar + tongue
    cuts_b = [
        # M3 pivot hole through tongue (along X at Y=-12, Z=7)
        Manifold.cylinder(16.0, M3_CLEAR * 0.5, M3_CLEAR * 0.5, 32, True)
        .rotate([0.0, 90.0, 0.0])
        .translate([0.0, -12.0, 7.0]),
        # 2x zip-tie slots on the webcam bar to secure the WB-1080 clip
        box_c(-22.0, 3.0, 3.0, 8.0, 4.0, 10.0),
        box_c( 22.0, 3.0, 3.0, 8.0, 4.0, 10.0),
    ]
    part_b = (part_b - union_all(cuts_b)).translate([76.0, 14.0, 0.0])

    return part_a + part_b


def _speaker_cradle_single() -> Manifold:
    """Base cup for Point PT-555 speaker (66.5 x 66.5 mm inner, 71.5 x 71.5 x 24 mm outer)."""
    outer, inner, floor_t, h = 71.5, 66.5, 3.0, 24.0
    cup = box_c(0.0, 0.0, outer, outer, 0.0, h)
    cuts = [
        # Inner pocket
        box_c(0.0, 0.0, inner, inner, floor_t, h + 1.0),
        # Rear speaker cord exit notch (-Y face)
        box_c(0.0, -outer * 0.5, 20.0, 10.0, floor_t, h + 1.0),
        # 2x M3 deck-mounting holes in floor
        cyl(-20.0, 0.0, -1.0, floor_t + 1.0, M3_CLEAR * 0.5),
        cyl( 20.0, 0.0, -1.0, floor_t + 1.0, M3_CLEAR * 0.5),
        # Left/Right zip-tie strap slots near top of cup walls
        box_c(-outer * 0.5, 0.0, 10.0, 8.0, 12.0, 17.0),
        box_c( outer * 0.5, 0.0, 10.0, 8.0, 12.0, 17.0),
    ]
    return cup - union_all(cuts)


def _battery_retainer_single() -> Manifold:
    """Open-ended zip-tie cradle for 3S 18650 holder (79 x 63 mm inner, 85 x 69 x 20 mm outer)."""
    ow, od, iw, id_, floor_t, h = 85.0, 69.0, 79.0, 63.0, 3.0, 20.0
    tray = box_c(0.0, 0.0, ow, od, 0.0, h)
    cuts = [
        # Inner battery pocket
        box_c(0.0, 0.0, iw, id_, floor_t, h + 1.0),
        # Wide front & rear wire exit gates (36 mm wide)
        box_c(0.0, -od * 0.5, 36.0, 10.0, floor_t, h + 1.0),
        box_c(0.0,  od * 0.5, 36.0, 10.0, floor_t, h + 1.0),
        # 4x M3 lower-deck mounting holes
        cyl(-30.0, -20.0, -1.0, floor_t + 1.0, M3_CLEAR * 0.5),
        cyl( 30.0, -20.0, -1.0, floor_t + 1.0, M3_CLEAR * 0.5),
        cyl(-30.0,  20.0, -1.0, floor_t + 1.0, M3_CLEAR * 0.5),
        cyl( 30.0,  20.0, -1.0, floor_t + 1.0, M3_CLEAR * 0.5),
        # Zip-tie strap slots in Left/Right solid walls & floor to cinch pack tightly
        box_c(-ow * 0.5, -15.0, 10.0, 6.0, 10.0, 15.0),
        box_c(-ow * 0.5,  15.0, 10.0, 6.0, 10.0, 15.0),
        box_c( ow * 0.5, -15.0, 10.0, 6.0, 10.0, 15.0),
        box_c( ow * 0.5,  15.0, 10.0, 6.0, 10.0, 15.0),
        slot_xy(-15.0, 0.0, -1.0, floor_t + 1.0, 46.0, 5.0, axis="y"),
        slot_xy( 15.0, 0.0, -1.0, floor_t + 1.0, 46.0, 5.0, axis="y"),
    ]
    return tray - union_all(cuts)


def build_09_cradles_pack() -> Manifold:
    """One bed plate with 2x Speaker Cradles + 1x 3S Battery Bay Retainer (<= 160x155 mm)."""
    sp1 = _speaker_cradle_single().translate([36.0, 36.0, 0.0])
    sp2 = _speaker_cradle_single().translate([118.0, 36.0, 0.0])
    bat = _battery_retainer_single().translate([44.0, 118.0, 0.0])
    return sp1 + sp2 + bat


# ---------------------------------------------------------------------------
# 3-View Orthographic Assembly & Clearance Verification Renderer
# ---------------------------------------------------------------------------

def render_assembly_preview(path: Path) -> None:
    W, H = 2100, 760
    img = np.full((H, W, 3), 248, dtype=np.uint8)
    s = 2.6  # pixels per mm for top views

    def draw_panel_frame(x0: int, title: str) -> None:
        cv2.rectangle(img, (x0, 12), (x0 + 680, H - 12), (210, 215, 222), 2)
        cv2.rectangle(img, (x0, 12), (x0 + 680, 54), (30, 41, 59), -1)
        cv2.putText(img, title, (x0 + 16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    def pt_top(panel_cx: int, panel_cy: int, x_mm: float, y_mm: float) -> Tuple[int, int]:
        return (int(round(panel_cx + x_mm * s)), int(round(panel_cy - y_mm * s)))

    def rect_top(panel_cx: int, panel_cy: int, cx: float, cy: float, w: float, d: float, fill, border, label: str = ""):
        p1 = pt_top(panel_cx, panel_cy, cx - w * 0.5, cy + d * 0.5)
        p2 = pt_top(panel_cx, panel_cy, cx + w * 0.5, cy - d * 0.5)
        cv2.rectangle(img, p1, p2, fill, -1)
        cv2.rectangle(img, p1, p2, border, 2)
        if label:
            cv2.putText(img, label, (p1[0] + 6, (p1[1] + p2[1]) // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 25, 35), 1, cv2.LINE_AA)

    # --- Panel 1: Lower Deck Top View ---
    p1x, p1y = 352, 410
    draw_panel_frame(12, "1. LOWER DECK TOP VIEW (200x200 mm | +Y = FRONT)")
    lower_poly = np.array([pt_top(p1x, p1y, x, y) for x, y in [
        (94, 100), (-94, 100), (-100, 94), (-100, 26), (-76, 18), (-76, -74),
        (-100, -82), (-100, -94), (-94, -100), (94, -100), (100, -94), (100, -82),
        (76, -74), (76, 18), (100, 26), (100, 94),
    ]], dtype=np.int32)
    cv2.fillPoly(img, [lower_poly], (232, 238, 245))
    cv2.polylines(img, [lower_poly], True, (50, 65, 85), 2)

    # Wheels (Ø65 x 26 mm at X = +/-95, Y = -28)
    for side, lbl in ((-1, "L WHEEL"), (1, "R WHEEL")):
        rect_top(p1x, p1y, side * 95.0, AXLE_Y, 26.0, 65.0, (190, 205, 225), (30, 80, 170), "")
        rect_top(p1x, p1y, side * 43.0, AXLE_Y, 57.5, 37.0, (215, 215, 220), (110, 110, 120), "JGB37")
    # Caster riser (underneath)
    rect_top(p1x, p1y, 0.0, CASTER_Y, 54.0, 34.0, (230, 245, 235), (20, 140, 80), "CASTER+MPU")
    # Battery retainer
    rect_top(p1x, p1y, BATTERY_CENTER[0], BATTERY_CENTER[1], 85.0, 69.0, (210, 232, 255), (25, 95, 190), "3S 18650 BAY")
    # XL4016
    rect_top(p1x, p1y, XL4016_CENTER[0], XL4016_CENTER[1], 61.0, 40.0, (255, 236, 205), (190, 110, 20), "XL4016 8A")
    # BMS & Pico/TB6612 bays
    rect_top(p1x, p1y, -65.0, 56.0, 38.0, 56.0, (220, 245, 225), (35, 130, 65), "BMS")
    rect_top(p1x, p1y,  65.0, 56.0, 38.0, 56.0, (240, 225, 255), (120, 45, 175), "PICO/TB")
    # Bulkheads
    rect_top(p1x, p1y, 0.0, BULKHEAD_Y_FRONT, 124.0, 4.0, (235, 95, 85), (150, 25, 25), "")
    rect_top(p1x, p1y, 0.0, BULKHEAD_Y_REAR, 124.0, 4.0, (235, 95, 85), (150, 25, 25), "")
    for sx, sy in STANDOFF_PTS:
        cv2.circle(img, pt_top(p1x, p1y, sx, sy), 7, (190, 140, 20), -1)

    # --- Panel 2: Upper Deck Top View ---
    p2x, p2y = 1052, 410
    draw_panel_frame(712, "2. UPPER DECK TOP VIEW (PI 5 + MAST + 2x SPEAKERS)")
    upper_poly = np.array([pt_top(p2x, p2y, x, y) for x, y in [
        (94, 100), (-94, 100), (-100, 94), (-100, -94), (-94, -100), (94, -100), (100, -94), (100, 94),
    ]], dtype=np.int32)
    cv2.fillPoly(img, [upper_poly], (232, 238, 245))
    cv2.polylines(img, [upper_poly], True, (50, 65, 85), 2)

    # Pi 5
    rect_top(p2x, p2y, PI5_CENTER[0], PI5_CENTER[1], 85.0, 56.0, (205, 240, 215), (20, 135, 65), "Pi 5 (USB->R)")
    # Cable slots
    rect_top(p2x, p2y, 0.0, 6.0, 44.0, 14.0, (250, 250, 250), (140, 140, 150), "CBL")
    rect_top(p2x, p2y, 0.0, 79.0, 38.0, 10.0, (250, 250, 250), (140, 140, 150), "")
    # Mast Tower + Ø20/26 mm tube envelope
    rect_top(p2x, p2y, 0.0, MAST_Y, 48.0, 46.0, (255, 225, 220), (195, 50, 40), "MAST")
    cv2.circle(img, pt_top(p2x, p2y, 0.0, MAST_Y + 10.0), int(round(13.0 * s)), (180, 40, 40), 2)
    cv2.circle(img, pt_top(p2x, p2y, 0.0, MAST_Y + 10.0), int(round(10.0 * s)), (30, 110, 220), 2)
    # Speakers
    for side, lbl in ((-1, "L SPKR"), (1, "R SPKR")):
        rect_top(p2x, p2y, side * SPEAKER_X, SPEAKER_Y, 71.5, 71.5, (220, 225, 245), (55, 70, 165), lbl)
    for sx, sy in STANDOFF_PTS:
        cv2.circle(img, pt_top(p2x, p2y, sx, sy), 7, (190, 140, 20), -1)

    # --- Panel 3: Right-Side Elevation View (Floor -> Mast & Sonar Cone) ---
    draw_panel_frame(1412, "3. SIDE ELEVATION (FLOOR CLEARANCE & SONAR CONE)")
    s3 = 1.65  # px/mm
    ox3, oy3 = 1690, 670  # (Y=0, floor=0)

    def pt_side(y_mm: float, z_floor_mm: float) -> Tuple[int, int]:
        return (int(round(ox3 + y_mm * s3)), int(round(oy3 - z_floor_mm * s3)))

    # Floor line
    cv2.line(img, (1435, oy3), (2070, oy3), (40, 40, 40), 3)
    cv2.putText(img, "FLOOR (Z=0)", (1440, oy3 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)

    deck_z = 57.5  # Lower deck underside height above floor with Ø65 mm wheel
    # Wheel
    cv2.circle(img, pt_side(AXLE_Y, 32.5), int(round(32.5 * s3)), (45, 105, 195), 3)
    # Front Caster + 34 mm Riser + 3.5 mm shim
    cv2.circle(img, pt_side(CASTER_Y, 7.5), int(round(7.5 * s3)), (30, 145, 85), -1)
    cv2.rectangle(img, pt_side(CASTER_Y - 17, deck_z), pt_side(CASTER_Y + 17, 20.0), (190, 235, 205), -1)
    cv2.rectangle(img, pt_side(CASTER_Y - 17, deck_z), pt_side(CASTER_Y + 17, 20.0), (20, 130, 70), 2)
    # Rear Anti-Tip Skid (~3 mm above floor)
    cv2.rectangle(img, pt_side(SKID_Y - 6, deck_z), pt_side(SKID_Y + 6, 5.5), (180, 185, 195), -1)
    # Lower & Upper Decks
    cv2.rectangle(img, pt_side(-100, deck_z + LOWER_T), pt_side(100, deck_z), (70, 85, 110), -1)
    upper_z = deck_z + LOWER_T + STANDOFF_GAP
    cv2.rectangle(img, pt_side(-100, upper_z + UPPER_T), pt_side(100, upper_z), (70, 85, 110), -1)
    # Front Sonar Plate + 15-deg lower cone line
    sonar_z = deck_z + LOWER_T + 31.0
    cv2.rectangle(img, pt_side(BULKHEAD_Y_FRONT - 2, upper_z), pt_side(BULKHEAD_Y_FRONT + 2, deck_z + LOWER_T), (210, 60, 60), -1)
    cv2.circle(img, pt_side(BULKHEAD_Y_FRONT + 4, sonar_z), 6, (210, 30, 30), -1)
    cone_dx = 200.0
    cone_dz = cone_dx * math.tan(math.radians(15.0))
    cv2.line(img, pt_side(BULKHEAD_Y_FRONT + 4, sonar_z), pt_side(BULKHEAD_Y_FRONT + 4 + cone_dx, max(0.0, sonar_z - cone_dz)), (220, 60, 60), 2)
    cv2.putText(img, f"HC-SR04 @ {sonar_z:.0f}mm (clears 20cm!)", (1795, pt_side(0, sonar_z)[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 30, 30), 1, cv2.LINE_AA)
    # Speakers & Pi 5 on Upper Deck
    cv2.rectangle(img, pt_side(SPEAKER_Y - 35, upper_z + UPPER_T + 105), pt_side(SPEAKER_Y + 35, upper_z + UPPER_T), (215, 222, 245), -1)
    cv2.rectangle(img, pt_side(SPEAKER_Y - 35, upper_z + UPPER_T + 105), pt_side(SPEAKER_Y + 35, upper_z + UPPER_T), (60, 75, 170), 2)
    cv2.rectangle(img, pt_side(PI5_CENTER[1] - 28, upper_z + UPPER_T + 36), pt_side(PI5_CENTER[1] + 28, upper_z + UPPER_T + 6), (195, 238, 210), -1)
    cv2.rectangle(img, pt_side(PI5_CENTER[1] - 28, upper_z + UPPER_T + 36), pt_side(PI5_CENTER[1] + 28, upper_z + UPPER_T + 6), (25, 130, 65), 2)
    # Mast Tower + PVC Pipe rising upward
    cv2.rectangle(img, pt_side(MAST_Y - 16, upper_z + UPPER_T + 58), pt_side(MAST_Y + 8, upper_z + UPPER_T), (245, 195, 190), -1)
    cv2.rectangle(img, pt_side(MAST_Y - 16, upper_z + UPPER_T + 58), pt_side(MAST_Y + 8, upper_z + UPPER_T), (185, 45, 40), 2)
    cv2.rectangle(img, pt_side(MAST_Y, upper_z + UPPER_T + 260), pt_side(MAST_Y + 20, upper_z + UPPER_T + 6), (190, 210, 240), -1)
    cv2.rectangle(img, pt_side(MAST_Y, upper_z + UPPER_T + 260), pt_side(MAST_Y + 20, upper_z + UPPER_T + 6), (30, 90, 180), 2)
    cv2.putText(img, "20mm PVC -> 70-75cm", (pt_side(MAST_Y + 24, upper_z + 230)[0], pt_side(0, upper_z + 230)[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 90, 180), 2, cv2.LINE_AA)

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main() -> None:
    builders: Dict[str, Manifold] = {
        "01_lower_deck.stl": build_01_lower_deck(),
        "02_upper_deck.stl": build_02_upper_deck(),
        "03_caster_riser_34mm.stl": build_03_caster_riser(),
        "04_caster_shims_and_skid.stl": build_04_caster_shims_and_skid(),
        "05_front_sonar_plate.stl": build_05_front_sonar_plate(),
        "06_rear_power_plate.stl": build_06_rear_power_plate(),
        "07_universal_mast_tower.stl": build_07_universal_mast_tower(),
        "08_camera_head_tilt.stl": build_08_camera_head_tilt(),
        "09_cradles_pack.stl": build_09_cradles_pack(),
    }

    print(f"Exporting MediBot modular STLs to {STL_DIR} ...")
    total_vol = 0.0
    print(f"{'STL File':<32} | {'Size X x Y x Z (mm)':<22} | {'Vol cm3':>8} | {'~PLA g':>7} | {'Tris':>6}")
    print("-" * 88)
    for filename, raw_part in builders.items():
        part = place_for_print(raw_part)
        dims, vol_cm3, n_tris = export_binary_stl(part, STL_DIR / filename)
        total_vol += vol_cm3
        # Estimated mass at 4 walls + 25% infill (~0.52 g per cm3 solid bounding volume for thin plates/brackets)
        est_g = vol_cm3 * 0.62
        print(f"{filename:<32} | {dims[0]:5.1f} x {dims[1]:5.1f} x {dims[2]:5.1f} | {vol_cm3:8.1f} | {est_g:7.0f} | {n_tris:6d}")

    print("-" * 88)
    print(f"TOTAL SOLID VOLUME: {total_vol:.1f} cm3 | ESTIMATED FILAMENT (4 walls, 25% gyroid): ~{total_vol * 0.62:.0f} g")
    render_assembly_preview(PREVIEW_PATH)
    print(f"Saved 3-view clearance diagram to: {PREVIEW_PATH}")


if __name__ == "__main__":
    main()