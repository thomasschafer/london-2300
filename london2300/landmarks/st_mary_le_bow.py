"""St Mary-le-Bow landmark (Sir Christopher Wren, 1670-83): Grade I listed Cheapside church
and one of London's most celebrated Baroque steeples (68 m to the gilded dragon vane).

Grounded directly on the real OSM footprint (way/90244113) on the south side of Cheapside:
  - Main Portland-stone church body & vestibule behind the tower with arched windows & slate roof
  - Projecting square Portland tower (10.4 m x 10.4 m, z = 0..34.8 m) with Wren's Renaissance
    Cheapside doorway, oval oculus window, cantilevered projecting Bow Clock, paired belfry
    pilasters & dark acoustic louvres, dentilled cornice, pierced balustrade, and 4 corner urns
  - Iconic Baroque steeple (z = 34.8..68.4 m): 12-column circular Corinthian peristyle with
    scroll consoles, 12 curved S-scroll flying buttresses, upper 12-column tempietto, tapered
    octagonal stone obelisk spire, gilded orb, and sculpted gilded bronze Bow Dragon weathervane.
"""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Vector
from shapely.geometry import Polygon

from ..geo import OsmData, find_buildings_by_name
from ..materials import MaterialPalette
from ..scene_utils import (
    add_box,
    add_classical_column,
    add_uv_quad,
    extrude_polygon,
    get_collection,
    link_obj,
)


def _bm_box(bm, sx, sy, sz, lx, ly, lz, rot_z=0.0, rot_x=0.0, rot_y=0.0, mat_idx=0):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    cry, sry = math.cos(rot_y), math.sin(rot_y)
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    faces = set()
    for v in ret["verts"]:
        x, y, z = v.co.x * sx, v.co.y * sy, v.co.z * sz
        if rot_x != 0.0:
            y, z = y * crx - z * srx, y * srx + z * crx
        if rot_y != 0.0:
            x, z = x * cry + z * sry, -x * sry + z * cry
        nx = x * crz - y * srz
        ny = x * srz + y * crz
        v.co.x = lx + nx
        v.co.y = ly + ny
        v.co.z = lz + z
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx


def _bm_lathe(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    profile: list[tuple[float, float]],
    segs: int = 24,
    mat_idx: int = 0,
    smooth: bool = True,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> None:
    rings = []
    for z_val, r_val in profile:
        ring = [
            bm.verts.new((cx + r_val * math.cos(2.0 * math.pi * i / segs), cy + r_val * math.sin(2.0 * math.pi * i / segs), z_val))
            for i in range(segs)
        ]
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = smooth
    if cap_bottom and profile[0][1] > 1e-4:
        f = bm.faces.new(list(reversed(rings[0])))
        f.material_index = mat_idx
    if cap_top and profile[-1][1] > 1e-4:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx


def _bm_add_scroll_buttress(
    bm: bmesh.types.BMesh,
    ang: float,
    r_bot: float,
    z_bot: float,
    r_top: float,
    z_top: float,
    thickness: float,
    depth: float,
    mat_idx: int = 0,
    n_steps: int = 10,
) -> None:
    """Build a Baroque S-curved flying-buttress scroll radiating at azimuth `ang`."""
    ca, sa = math.cos(ang), math.sin(ang)
    tx, ty = -sa, ca  # tangential direction
    ht = thickness * 0.5
    hd = depth * 0.5
    rings = []
    for k in range(n_steps + 1):
        u = k / float(n_steps)
        # Graceful Baroque S-curve profile stepping inward from r_bot to r_top
        s_curve = 3.0 * u * u - 2.0 * u * u * u
        r_mid = r_bot + (r_top - r_bot) * s_curve + 0.24 * math.sin(2.0 * math.pi * u)
        z_mid = z_bot + (z_top - z_bot) * u
        # Radial thickness tapers gently toward top
        hd_k = hd * (1.15 - 0.30 * u)
        pts = [
            ((r_mid - hd_k) * ca - ht * tx, (r_mid - hd_k) * sa - ht * ty, z_mid),
            ((r_mid + hd_k) * ca - ht * tx, (r_mid + hd_k) * sa - ht * ty, z_mid),
            ((r_mid + hd_k) * ca + ht * tx, (r_mid + hd_k) * sa + ht * ty, z_mid),
            ((r_mid - hd_k) * ca + ht * tx, (r_mid - hd_k) * sa + ht * ty, z_mid),
        ]
        rings.append([bm.verts.new(p) for p in pts])
    for k in range(n_steps):
        r0, r1 = rings[k], rings[k + 1]
        for s in range(4):
            sn = (s + 1) % 4
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
    f0 = bm.faces.new(list(reversed(rings[0])))
    f0.material_index = mat_idx
    f1 = bm.faces.new(rings[-1])
    f1.material_index = mat_idx


def _bm_add_urn(bm: bmesh.types.BMesh, lx: float, ly: float, z_base: float, scale: float, mat_idx: int) -> None:
    """Classical carved Portland stone roof urn / finial on a stepped pedestal."""
    prof = [
        (z_base, 0.38 * scale),
        (z_base + 0.35 * scale, 0.34 * scale),
        (z_base + 0.50 * scale, 0.18 * scale),
        (z_base + 0.95 * scale, 0.44 * scale),
        (z_base + 1.35 * scale, 0.42 * scale),
        (z_base + 1.62 * scale, 0.22 * scale),
        (z_base + 1.88 * scale, 0.30 * scale),
        (z_base + 2.25 * scale, 0.05 * scale),
    ]
    _bm_lathe(bm, lx, ly, prof, segs=12, mat_idx=mat_idx, smooth=True)


def _bm_add_simple_column(
    bm: bmesh.types.BMesh,
    lx: float,
    ly: float,
    z_base: float,
    height: float,
    radius: float,
    mat_idx: int,
    segs: int = 14,
) -> None:
    """Compact classical column with plinth, Attic base, entasis shaft, and flared capital inside BMesh."""
    pl_h = min(radius * 0.9, height * 0.07)
    base_h = min(radius * 0.7, height * 0.06)
    cap_h = min(radius * 2.0, height * 0.14)
    _bm_box(bm, radius * 2.5, radius * 2.5, pl_h, lx, ly, z_base + pl_h * 0.5, mat_idx=mat_idx)
    z0 = z_base + pl_h
    sh_z0 = z0 + base_h
    sh_z1 = z_base + height - cap_h
    prof = [
        (z0, radius * 1.28),
        (z0 + base_h * 0.5, radius * 1.12),
        (sh_z0, radius * 1.00),
        (sh_z0 + (sh_z1 - sh_z0) * 0.35, radius * 0.99),
        (sh_z1, radius * 0.86),
        (sh_z1 + cap_h * 0.12, radius * 0.94),
        (sh_z1 + cap_h * 0.72, radius * 1.28),
        (z_base + height - cap_h * 0.18, radius * 1.32),
    ]
    _bm_lathe(bm, lx, ly, prof, segs=segs, mat_idx=mat_idx, smooth=True)
    _bm_box(bm, radius * 2.75, radius * 2.75, cap_h * 0.22, lx, ly, z_base + height - cap_h * 0.11, mat_idx=mat_idx)


# The belfry stage of the tower (bells hang inside it, behind the louvres)
BELFRY_Z_RANGE = (22.4, 32.6)


def tower_frame() -> tuple[float, float, float]:
    """Tower centre (x, y) and its rotation (rad): local +X runs east along Cheapside, local +Y north to it."""
    # Exact Cheapside north tower facade orientation from way/90244113:
    # NW (-324.55, 67.25) -> NE (-314.29, 64.83): width = 10.54 m, angle = -13.27 deg
    nx0, ny0 = -324.55, 67.25
    nx1, ny1 = -314.29, 64.83
    rot_z = math.atan2(ny1 - ny0, nx1 - nx0)
    mid_x, mid_y = 0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1)
    # Tower center sits 5.20 m inward (-Y) from the Cheapside frontage
    return mid_x + 5.20 * math.sin(rot_z), mid_y - 5.20 * math.cos(rot_z), rot_z


def build_st_mary_le_bow(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build detailed St Mary-le-Bow church and Wren Baroque steeple on its real Cheapside OSM footprint."""
    coll = get_collection("Landmark_StMaryLeBow")
    matches = find_buildings_by_name(osm, "mary-le-bow")
    if not matches:
        matches = find_buildings_by_name(osm, "mary le bow")
    if not matches:
        raise RuntimeError("Could not find St. Mary-Le-Bow in OSM data")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    tcx, tcy, rot_z = tower_frame()
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    tw = 10.45

    def _local_to_world(lx: float, ly: float, lz: float = 0.0) -> tuple[float, float, float]:
        return (tcx + lx * cr - ly * sr, tcy + lx * sr + ly * cr, lz)

    # 1. Main Wren church body BEHIND the tower (clip away tower footprint so NaveMass never
    # z-fights with or fills the tower's Cheapside doorway & oculus!)
    tower_corners = [
        _local_to_world(-tw * 0.52, -tw * 0.52)[:2],
        _local_to_world(tw * 0.52, -tw * 0.52)[:2],
        _local_to_world(tw * 0.52, tw * 0.55)[:2],
        _local_to_world(-tw * 0.52, tw * 0.55)[:2],
    ]
    tower_cut = Polygon(tower_corners)
    nave_poly = poly.difference(tower_cut)
    if nave_poly.geom_type == "MultiPolygon":
        nave_poly = max(nave_poly.geoms, key=lambda g: g.area)
    if nave_poly.is_empty or nave_poly.geom_type != "Polygon":
        nave_poly = poly

    nave_h = 17.2
    extrude_polygon("StMaryLeBow_NaveMass", nave_poly, 0.0, nave_h, mats.portland_weathered, mats.roof_slate, coll)
    extrude_polygon("StMaryLeBow_NaveCornice", nave_poly.buffer(0.45, join_style=2), nave_h - 0.85, nave_h + 0.15, mats.portland_clean, mats.portland_clean, coll)
    nave_ring = nave_poly.buffer(0.22, join_style=2).difference(nave_poly.buffer(-0.65, join_style=2))
    if nave_ring.geom_type == "Polygon":
        extrude_polygon("StMaryLeBow_NaveParapet", nave_ring, nave_h + 0.15, nave_h + 1.35, mats.portland_clean, mats.portland_clean, coll)
    roof_poly = nave_poly.buffer(-1.6, join_style=2)
    if roof_poly.geom_type == "Polygon" and roof_poly.area > 40.0:
        extrude_polygon("StMaryLeBow_NaveRoof", roof_poly, nave_h + 0.2, nave_h + 3.4, mats.roof_slate, mats.roof_slate, coll)

    # 2. Hero Square Tower + Baroque Steeple (single clean multi-material BMesh placed at (tcx, tcy, 0) rotated by rot_z)
    # Material slots:
    #   0 = portland_weathered (tower ashlar, steeple stone drums & obelisk spire)
    #   1 = portland_clean     (cornices, columns, pilasters, balustrade, urns, window surrounds)
    #   2 = portland_dark      (recessed belfry louvres, dark entrance/arch backing, shadow recesses)
    #   3 = dark_glass         (tower & oval oculus glazing)
    #   4 = dark_iron          (projecting clock bracket & ironwork)
    #   5 = gilded_gold        (famous Bow Dragon weathervane, gilded orb & clock accents)
    bm = bmesh.new()

    # 2a. Square Tower Shaft (z = 0..34.8 m)
    # Rusticated basement plinth (z = 0..2.2 m)
    _bm_box(bm, tw + 0.55, tw + 0.55, 2.2, 0.0, 0.0, 1.1, mat_idx=2)
    # Main tower shaft (z = 2.2..33.0 m)
    _bm_box(bm, tw, tw, 30.8, 0.0, 0.0, 17.6, mat_idx=0)
    # Horizontal rustication courses on lower stage (z = 2.5..11.2 m)
    for rz in (3.4, 4.6, 5.8, 7.0, 8.2, 9.4, 10.6):
        _bm_box(bm, tw + 0.22, tw + 0.22, 0.65, 0.0, 0.0, rz, mat_idx=0)
    # Major classical string courses dividing the 3 tower stages
    for sz, sh, proj in ((11.5, 0.68, 0.55), (22.0, 0.85, 0.72), (33.0, 1.35, 1.05), (34.35, 0.55, 1.48)):
        _bm_box(bm, tw + proj, tw + proj, sh, 0.0, 0.0, sz, mat_idx=1)

    # Corner chamfered quoins on middle shaft (z = 11.8..21.6 m)
    half_t = tw * 0.5
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for qz in range(8):
                q_size = 1.25 if qz % 2 == 0 else 0.92
                _bm_box(bm, q_size, q_size, 0.95, sx * (half_t - 0.30), sy * (half_t - 0.30), 12.6 + qz * 1.15, mat_idx=1)

    # Wren's famous Cheapside arched Renaissance doorway on the North (+Y) face!
    # Grounded stepped entrance podium, projecting stone surround jambs, deeply recessed dark-oak/bronze doors,
    # paired Doric columns grounded solidly on the podium, carved cornice & oval oculus above
    _bm_box(bm, 5.4, 1.35, 0.52, 0.0, half_t + 0.35, 0.26, mat_idx=1)  # solid entrance podium
    _bm_box(bm, 3.4, 0.65, 0.24, 0.0, half_t + 0.90, 0.12, mat_idx=1)  # lower entrance step
    # Recessed dark portal jambs & panelled bronze/oak double doors (proud of shaft so never buried!)
    _bm_box(bm, 3.2, 0.42, 5.55, 0.0, half_t + 0.04, 3.30, mat_idx=2)
    _bm_box(bm, 2.35, 0.32, 4.55, 0.0, half_t + 0.14, 2.80, mat_idx=4)  # dark bronze-clad church doors
    _bm_box(bm, 0.12, 0.38, 4.55, 0.0, half_t + 0.18, 2.80, mat_idx=1)  # central door meeting stile
    _bm_box(bm, 2.45, 0.38, 0.22, 0.0, half_t + 0.18, 4.75, mat_idx=1)  # transom bar under fanlight
    _bm_box(bm, 2.35, 0.32, 0.95, 0.0, half_t + 0.16, 5.35, mat_idx=3)  # glazed fanlight transom
    # Doorway stone arch frame, keystone & projecting carved entablature/pediment
    _bm_box(bm, 5.3, 1.05, 0.68, 0.0, half_t + 0.42, 6.50, mat_idx=1)
    _bm_box(bm, 4.5, 0.92, 0.52, 0.0, half_t + 0.38, 7.08, mat_idx=1)
    # Flanking paired Renaissance Doric columns seated cleanly on the entrance podium (z = 0.52..6.20 m)
    for sx in (-2.12, -1.52, 1.52, 2.12):
        _bm_add_simple_column(bm, sx, half_t + 0.52, 0.50, 5.70, 0.24, mat_idx=1, segs=12)
    # Signature Wren oval/octagonal oculus window directly above doorway (z = 9.0 m)
    _bm_box(bm, 2.55, 0.56, 2.75, 0.0, half_t + 0.14, 9.05, mat_idx=1)
    _bm_box(bm, 1.65, 0.62, 1.85, 0.0, half_t + 0.20, 9.05, mat_idx=3)
    _bm_box(bm, 1.75, 0.66, 0.14, 0.0, half_t + 0.22, 9.05, mat_idx=1)  # horizontal stone mullion
    _bm_box(bm, 0.14, 0.66, 1.90, 0.0, half_t + 0.22, 9.05, mat_idx=1)  # vertical stone mullion

    # Middle-stage tall arched windows on all 4 faces (z = 13.5..20.5 m)
    for face_ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        fc, fs = math.cos(face_ang), math.sin(face_ang)
        # Outward face center at distance half_t along (fs, fc)
        fx, fy = half_t * fs, half_t * fc
        # Recessed tall window + projecting stone surround & pediment hood
        _bm_box(bm, 2.85, 0.48, 6.1, fx + 0.10 * fs, fy + 0.10 * fc, 16.9, rot_z=-face_ang, mat_idx=1)
        _bm_box(bm, 1.95, 0.54, 5.1, fx + 0.14 * fs, fy + 0.14 * fc, 16.8, rot_z=-face_ang, mat_idx=3)
        _bm_box(bm, 3.25, 0.72, 0.46, fx + 0.25 * fs, fy + 0.25 * fc, 20.15, rot_z=-face_ang, mat_idx=1)

    # Belfry Stage (z = 22.4..32.6 m): paired corner Ionic pilasters + tall recessed louvered belfry openings!
    for face_ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        fc, fs = math.cos(face_ang), math.sin(face_ang)
        # Tangent along face: (fc, -fs)
        fx, fy = half_t * fs, half_t * fc
        # Paired vertical pilasters flanking each corner
        for off in (-4.45, -3.35, 3.35, 4.45):
            px = fx + off * fc + 0.28 * fs
            py = fy - off * fs + 0.28 * fc
            _bm_box(bm, 0.76, 0.58, 9.8, px, py, 27.3, rot_z=-face_ang, mat_idx=1)
            # Capital block
            _bm_box(bm, 0.96, 0.74, 0.72, px, py, 32.1, rot_z=-face_ang, mat_idx=1)
        # Tall recessed belfry sound opening with deep dark backing & spaced dark acoustic louvres!
        _bm_box(bm, 3.7, 0.58, 7.7, fx + 0.12 * fs, fy + 0.12 * fc, 27.2, rot_z=-face_ang, mat_idx=1)
        _bm_box(bm, 2.75, 0.66, 6.65, fx + 0.16 * fs, fy + 0.16 * fc, 27.1, rot_z=-face_ang, mat_idx=4)
        # 7 crisp slanted dark-slate acoustic louvre slats catching raking morning light against deep cavity
        for li in range(7):
            lz = 24.4 + li * 0.86
            _bm_box(bm, 2.60, 0.42, 0.16, fx + 0.28 * fs, fy + 0.28 * fc, lz, rot_z=-face_ang, mat_idx=2)

    # 2b. Pierced Stone Balustrade & 4 Tall Corner Pedestals with Classical Urns (z = 34.6..39.0 m)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cx_c, cy_c = sx * (half_t - 0.55), sy * (half_t - 0.55)
            _bm_box(bm, 1.75, 1.75, 2.45, cx_c, cy_c, 35.85, mat_idx=1)
            _bm_add_urn(bm, cx_c, cy_c, 37.05, scale=0.95, mat_idx=1)
    # Balustrade top rail & balusters along all 4 sides
    for face_ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        fc, fs = math.cos(face_ang), math.sin(face_ang)
        fx, fy = (half_t - 0.35) * fs, (half_t - 0.35) * fc
        _bm_box(bm, tw - 2.6, 0.42, 0.28, fx, fy, 36.45, rot_z=-face_ang, mat_idx=1)
        _bm_box(bm, tw - 2.6, 0.44, 0.32, fx, fy, 34.80, rot_z=-face_ang, mat_idx=1)
        for bi in range(9):
            off = -3.2 + bi * 0.80
            _bm_box(bm, 0.22, 0.26, 1.38, fx + off * fc, fy - off * fs, 35.65, rot_z=-face_ang, mat_idx=1)

    # 2c. Projecting Wrought-Iron Bow Clock Bracket on the Cheapside (+Y) face (z = 16.5 m)
    _bm_box(bm, 0.28, 3.1, 0.24, 0.0, half_t + 1.55, 17.65, mat_idx=4)
    _bm_box(bm, 0.24, 2.8, 0.18, 0.0, half_t + 1.40, 15.10, mat_idx=4)
    # Diagonal iron brace struts supporting the projecting clock
    _bm_box(bm, 0.18, 2.4, 0.16, 0.0, half_t + 1.05, 14.3, rot_x=math.radians(34.0), mat_idx=4)
    _bm_box(bm, 0.18, 2.4, 0.16, 0.0, half_t + 1.05, 18.4, rot_x=math.radians(-30.0), mat_idx=4)
    # Clock drum casing facing East (+X) and West (-X) along Cheapside!
    _bm_box(bm, 0.52, 2.05, 2.05, 0.0, half_t + 2.15, 16.40, mat_idx=4)
    # Gilded bezel frame around the Bow Clock
    _bm_box(bm, 0.58, 2.15, 0.14, 0.0, half_t + 2.15, 17.44, mat_idx=5)
    _bm_box(bm, 0.58, 2.15, 0.14, 0.0, half_t + 2.15, 15.36, mat_idx=5)

    # 2d. ICONIC WREN BAROQUE STEEPLE (z = 34.8..68.4 m)!
    # Stage 1: Circular Plinth + 12-Column Free-Standing Corinthian Peristyle (z = 34.8..47.2 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (34.6, 4.45),
            (36.2, 4.45),
            (36.6, 4.20),
            (36.6, 2.95),
            (45.2, 2.85),
            (45.4, 4.25),
            (46.2, 4.55),
            (46.8, 4.65),
            (47.2, 4.20),
        ],
        segs=24,
        mat_idx=0,
    )
    # 12 dark recessed round-headed niches on the peristyle core so the columns pop against deep shadow!
    for ci in range(12):
        ang = 2.0 * math.pi * ci / 12.0 + math.pi / 12.0
        _bm_box(bm, 0.85, 0.42, 6.2, 2.86 * math.cos(ang), 2.86 * math.sin(ang), 40.9, rot_z=ang + 0.5 * math.pi, mat_idx=2)
    # 12 free-standing Corinthian columns ringing the drum at r = 3.92 m!
    for ci in range(12):
        ang = 2.0 * math.pi * ci / 12.0
        _bm_add_simple_column(bm, 3.92 * math.cos(ang), 3.92 * math.sin(ang), 36.4, 8.85, 0.34, mat_idx=1, segs=12)
    # 4 diagonal curved scroll consoles grounding the circular plinth into the square tower corners
    for di in range(4):
        ang = math.radians(45.0 + di * 90.0)
        _bm_add_scroll_buttress(bm, ang, r_bot=5.35, z_bot=35.2, r_top=4.25, z_top=39.2, thickness=0.72, depth=0.95, mat_idx=1, n_steps=6)
    # Circular balustrade ring above the Corinthian peristyle (z = 47.0..48.4 m)
    _bm_lathe(bm, 0.0, 0.0, [(47.0, 4.35), (47.3, 4.35), (47.3, 3.95), (48.1, 3.95), (48.4, 4.32), (48.5, 4.10)], segs=24, mat_idx=1)

    # Stage 2: Flying-Buttress S-Scroll Baroque Drum (z = 47.2..55.0 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (47.2, 2.35),
            (54.0, 2.15),
            (54.3, 2.65),
            (54.9, 2.75),
            (55.2, 2.40),
        ],
        segs=16,
        mat_idx=0,
    )
    # 12 iconic Wren Baroque S-scroll flying buttresses stepping gracefully inward!
    for si in range(12):
        ang = 2.0 * math.pi * si / 12.0
        _bm_add_scroll_buttress(bm, ang, r_bot=3.95, z_bot=47.4, r_top=2.28, z_top=54.3, thickness=0.34, depth=0.62, mat_idx=1, n_steps=9)

    # Stage 3: Upper 12-Column Composite Tempietto Lantern (z = 55.0..60.4 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (55.0, 1.40),
            (59.4, 1.32),
            (59.6, 2.25),
            (60.2, 2.38),
            (60.5, 1.90),
        ],
        segs=16,
        mat_idx=0,
    )
    for ci in range(12):
        ang = 2.0 * math.pi * ci / 12.0
        _bm_add_simple_column(bm, 2.02 * math.cos(ang), 2.02 * math.sin(ang), 55.1, 4.5, 0.17, mat_idx=1, segs=10)

    # Stage 4: Tapered Octagonal Portland-Stone Obelisk Spire (z = 60.4..66.4 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (60.4, 1.65),
            (60.9, 1.55),
            (62.2, 1.24),
            (62.35, 1.32),
            (62.5, 1.18),
            (64.2, 0.78),
            (64.35, 0.84),
            (64.5, 0.72),
            (66.2, 0.24),
            (66.45, 0.16),
        ],
        segs=8,
        mat_idx=0,
        smooth=False,
    )

    # Stage 5: Gilded Orb & Famous St Mary-le-Bow Gilded Bronze Dragon Weathervane (z = 66.4..68.5 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (66.45, 0.14),
            (66.65, 0.34),
            (66.85, 0.40),
            (67.05, 0.34),
            (67.25, 0.12),
            (68.25, 0.04),
        ],
        segs=12,
        mat_idx=5,
    )
    # Sculpted gilded dragon weathervane silhouette (~2.2 m long, facing east-west so visible from Cheapside!)
    _bm_box(bm, 1.45, 0.12, 0.34, 0.05, 0.0, 67.68, mat_idx=5)       # dragon body
    _bm_box(bm, 0.55, 0.10, 0.42, 0.85, 0.0, 67.85, rot_y=math.radians(-18.0), mat_idx=5)  # head & neck
    _bm_box(bm, 0.95, 0.10, 0.16, -0.85, 0.0, 67.74, rot_y=math.radians(24.0), mat_idx=5)  # curled barbed tail
    _bm_box(bm, 0.85, 0.08, 0.62, 0.05, 0.14, 68.12, rot_x=math.radians(18.0), mat_idx=5)  # raised wing L
    _bm_box(bm, 0.85, 0.08, 0.62, 0.05, -0.14, 68.12, rot_x=math.radians(-18.0), mat_idx=5) # raised wing R

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StMaryLeBow_TowerSteeple")
    bm.to_mesh(mesh)
    bm.free()
    for m in (
        mats.portland_weathered,
        mats.portland_clean,
        mats.portland_dark,
        mats.cathedral_glass,
        mats.dark_iron,
        mats.gilded_gold,
    ):
        mesh.materials.append(m)

    obj = bpy.data.objects.new("StMaryLeBow_TowerSteeple", mesh)
    obj.location = (tcx, tcy, 0.0)
    obj.rotation_euler = (0.0, 0.0, rot_z)
    link_obj(obj, coll)

    # 3. Double-sided UV-mapped Bow Clock dials on the projecting bracket (facing East & West along Cheapside!)
    for side in (-1.0, 1.0):
        wx, wy, wz = _local_to_world(side * 0.28, half_t + 2.15, 16.40)
        add_uv_quad(
            f"StMaryLeBow_BowClock_{'E' if side > 0 else 'W'}",
            width=1.82,
            height=1.82,
            loc=(wx, wy, wz),
            normal_xy=(side * cr, side * sr),
            material=mats.bow_clock,
            collection=coll,
        )

    return {bldg.osm_id}, [poly]
