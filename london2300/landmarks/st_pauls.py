"""St Paul's Cathedral landmark (Sir Christopher Wren, 1675-1710): the climax of London 2300.

Grounded precisely on the real OSM footprint (way/369161987) with dome centre at (-649.82, 49.71)
and E-W axis rotated +6.17 deg CCW:
  - Two-storey cruciform Portland-stone body (156 m long x 86 m across transepts, z = 0..34.2 m)
    with paired Corinthian/Composite pilasters, recessed round-headed windows & upper blind niches,
    string courses, heavy overhanging main cornice, continuous pierced balustrade & urns
  - Semi-circular projecting East Apse (closest to Cheapside/New Change) with radial pilasters,
    arched windows, and ribbed lead half-dome
  - North & South Transepts with classical triangular pediments & semi-circular domed 6-column
    Corinthian porticoes
  - Monumental Crossing Dome (z = 33.0..111.3 m): stepped drum plinth, Wren's iconic 32-column
    peristyle colonnade with 8 alternating solid masonry niche piers, Stone Gallery balustrade,
    pilastered Attic drum, tall elliptical-pointed ribbed lead dome (32 standing-seam lead ribs),
    gilded Golden Gallery, 16-column Baroque stone lantern, and gleaming gilded Ball & Cross
  - West Front two-storey paired Corinthian portico, grand triangular pediment, and twin Baroque
    West Towers (z = 0..66.8 m) with diagonal paired-column belfries, ogee lead cupolas, and
    gilded pineapple finials.
"""

from __future__ import annotations

import math

import bmesh
import bpy
from shapely.geometry import Polygon

from ..geo import OsmData, find_buildings_by_name
from ..materials import MaterialPalette
from ..scene_utils import add_uv_quad, get_collection, link_obj

# Exact OSM dome center & cathedral E-W axis (+u = East toward Cheapside, +v = North)
STPAULS_DOME_XY = (-649.82, 49.71)
STPAULS_AXIS_DEG = 6.17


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
    segs: int = 32,
    mat_idx: int = 0,
    smooth: bool = True,
    cap_bottom: bool = True,
    cap_top: bool = True,
    ang0: float = 0.0,
    ang1: float = 2.0 * math.pi,
) -> None:
    full = abs((ang1 - ang0) - 2.0 * math.pi) < 1e-4
    n_pts = segs if full else (segs + 1)
    rings = []
    for z_val, r_val in profile:
        ring = []
        for i in range(n_pts):
            ang = ang0 + (ang1 - ang0) * i / float(segs)
            ring.append(bm.verts.new((cx + r_val * math.cos(ang), cy + r_val * math.sin(ang), z_val)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        n_quad = segs
        for i in range(n_quad):
            j = (i + 1) % segs if full else (i + 1)
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat_idx
            f.smooth = smooth
    if full:
        if cap_bottom and profile[0][1] > 1e-4:
            f = bm.faces.new(list(reversed(rings[0])))
            f.material_index = mat_idx
        if cap_top and profile[-1][1] > 1e-4:
            f = bm.faces.new(rings[-1])
            f.material_index = mat_idx


def _bm_add_column(
    bm: bmesh.types.BMesh,
    lx: float,
    ly: float,
    z_base: float,
    height: float,
    radius: float,
    mat_idx: int,
    segs: int = 12,
) -> None:
    """Classical Corinthian column with square plinth, Attic base, entasis shaft, bell capital & abacus."""
    pl_h = min(radius * 0.95, height * 0.07)
    base_h = min(radius * 0.72, height * 0.055)
    cap_h = min(radius * 2.15, height * 0.14)
    _bm_box(bm, radius * 2.55, radius * 2.55, pl_h, lx, ly, z_base + pl_h * 0.5, mat_idx=mat_idx)
    z0 = z_base + pl_h
    sh0 = z0 + base_h
    sh1 = z_base + height - cap_h
    prof = [
        (z0, radius * 1.30),
        (z0 + base_h * 0.45, radius * 1.14),
        (sh0, radius * 1.00),
        (sh0 + (sh1 - sh0) * 0.35, radius * 0.98),
        (sh1, radius * 0.85),
        (sh1 + cap_h * 0.10, radius * 0.96),
        (sh1 + cap_h * 0.72, radius * 1.28),
        (z_base + height - cap_h * 0.18, radius * 1.34),
    ]
    _bm_lathe(bm, lx, ly, prof, segs=segs, mat_idx=mat_idx, smooth=True)
    _bm_box(bm, radius * 2.85, radius * 2.85, cap_h * 0.22, lx, ly, z_base + height - cap_h * 0.11, mat_idx=mat_idx)


def _bm_add_urn(bm: bmesh.types.BMesh, lx: float, ly: float, z_base: float, scale: float, mat_idx: int) -> None:
    prof = [
        (z_base, 0.42 * scale),
        (z_base + 0.38 * scale, 0.36 * scale),
        (z_base + 0.56 * scale, 0.20 * scale),
        (z_base + 1.05 * scale, 0.48 * scale),
        (z_base + 1.48 * scale, 0.44 * scale),
        (z_base + 1.78 * scale, 0.24 * scale),
        (z_base + 2.35 * scale, 0.06 * scale),
    ]
    _bm_lathe(bm, lx, ly, prof, segs=10, mat_idx=mat_idx, smooth=True)


def _bm_add_pediment(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z0: float,
    width: float,
    depth: float,
    peak_h: float,
    rot_z: float,
    wall_mat: int,
    trim_mat: int,
) -> None:
    """Triangular classical pediment centred at (cx, cy, z0) with local X = width, local Y = depth."""
    hw = width * 0.5
    hd = depth * 0.5
    cr, sr = math.cos(rot_z), math.sin(rot_z)

    def _p(lx, ly, lz):
        return (cx + lx * cr - ly * sr, cy + lx * sr + ly * cr, z0 + lz)

    f0 = bm.verts.new(_p(-hw, -hd + 0.45, 0.0))
    f1 = bm.verts.new(_p(hw, -hd + 0.45, 0.0))
    f2 = bm.verts.new(_p(0.0, -hd + 0.45, peak_h))
    b0 = bm.verts.new(_p(-hw, hd - 0.45, 0.0))
    b1 = bm.verts.new(_p(hw, hd - 0.45, 0.0))
    b2 = bm.verts.new(_p(0.0, hd - 0.45, peak_h))
    for verts in ((f0, f1, f2), (b1, b0, b2), (f0, b0, b1, f1), (f1, b1, b2, f2), (f2, b2, b0, f0)):
        f = bm.faces.new(verts)
        f.material_index = wall_mat

    # Overhanging raking cornices on both slopes + apex pedestal
    slope_len = math.hypot(hw + 0.85, peak_h)
    slope_ang = math.atan2(peak_h, hw)
    for side in (-1.0, 1.0):
        lx = side * hw * 0.5
        lz = peak_h * 0.5 + 0.35
        wx = cx + lx * cr
        wy = cy + lx * sr
        _bm_box(bm, slope_len, depth + 0.85, 0.65, wx, wy, z0 + lz, rot_z=rot_z, rot_y=side * slope_ang, mat_idx=trim_mat)
    _bm_box(bm, 1.75, 1.45, 1.15, cx, cy, z0 + peak_h + 0.95, rot_z=rot_z, mat_idx=trim_mat)
    # Sculpted figure silhouette crowning the pediment apex
    _bm_box(bm, 0.85, 0.72, 2.75, cx, cy, z0 + peak_h + 2.85, rot_z=rot_z, mat_idx=trim_mat)


def _bm_add_two_storey_bay_wall(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float],
    p1: tuple[float, float],
    outward_sign: float,
    n_bays: int,
    trim_mat: int,
    dark_mat: int,
    glass_mat: int,
    has_upper_windows: bool = False,
) -> None:
    """Apply Wren's signature two-storey St Paul's architectural articulation along wall edge p0 -> p1:
    paired lower Corinthian pilasters + arched windows, continuous string course, paired upper Composite
    pilasters + deeply recessed blind arched niches/aedicules, projecting main cornice, and pierced
    roof balustrade with urn pedestals."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    flen = math.hypot(dx, dy)
    if flen < 2.0 or n_bays < 1:
        return
    tx, ty = dx / flen, dy / flen
    nx, ny = (ty * outward_sign, -tx * outward_sign)
    rot_z = math.atan2(ty, tx)
    mid_x, mid_y = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    bay_w = flen / n_bays

    # Continuous horizontal mouldings: basement plinth, mid string-course entablature, main cornice, balustrade rail
    _bm_box(bm, flen + 0.5, 0.85, 3.0, mid_x + nx * 0.25, mid_y + ny * 0.25, 1.5, rot_z=rot_z, mat_idx=dark_mat)
    _bm_box(bm, flen + 0.6, 1.15, 1.35, mid_x + nx * 0.42, mid_y + ny * 0.42, 16.75, rot_z=rot_z, mat_idx=trim_mat)
    _bm_box(bm, flen + 0.9, 1.55, 1.65, mid_x + nx * 0.58, mid_y + ny * 0.58, 31.15, rot_z=rot_z, mat_idx=trim_mat)
    # Balustrade top rail & base plinth (z = 32.0..34.0 m)
    _bm_box(bm, flen + 0.3, 0.55, 0.36, mid_x + nx * 0.12, mid_y + ny * 0.12, 33.85, rot_z=rot_z, mat_idx=trim_mat)
    _bm_box(bm, flen + 0.3, 0.60, 0.38, mid_x + nx * 0.12, mid_y + ny * 0.12, 32.15, rot_z=rot_z, mat_idx=trim_mat)

    # Paired vertical pilasters at every bay division (both lower & upper orders!)
    for bi in range(n_bays + 1):
        s = bi * bay_w
        bx = p0[0] + tx * s
        by = p0[1] + ty * s
        # Pier pedestal & urn on roof balustrade
        _bm_box(bm, 1.55, 0.85, 2.25, bx + nx * 0.15, by + ny * 0.15, 33.15, rot_z=rot_z, mat_idx=trim_mat)
        if bi % 2 == 0:
            _bm_add_urn(bm, bx + nx * 0.15, by + ny * 0.15, 34.25, scale=0.68, mat_idx=trim_mat)

        # Paired pilasters (offset +/- 0.62 m along edge, except tightly clamped at ends)
        offsets = (-0.58, 0.58) if (0 < bi < n_bays) else ((0.45,) if bi == 0 else (-0.45,))
        for off in offsets:
            px = bx + tx * off + nx * 0.38
            py = by + ty * off + ny * 0.38
            # Lower Corinthian pilaster (z = 3.0..16.1 m)
            _bm_box(bm, 0.82, 0.72, 13.1, px, py, 9.55, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 1.04, 0.88, 0.95, px, py, 15.65, rot_z=rot_z, mat_idx=trim_mat)
            # Upper Composite pilaster (z = 17.4..30.3 m)
            _bm_box(bm, 0.78, 0.70, 12.9, px, py, 23.85, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 1.02, 0.86, 0.95, px, py, 29.85, rot_z=rot_z, mat_idx=trim_mat)

    # Per-bay arched windows (lower) and deeply recessed Baroque aedicule niches (upper) + balusters
    for bi in range(n_bays):
        s = (bi + 0.5) * bay_w
        bx = p0[0] + tx * s
        by = p0[1] + ty * s
        win_w = min(2.8, bay_w * 0.44)
        # Lower arched nave/choir window (deeply recessed with stone arch surround & sill)
        _bm_box(bm, win_w + 0.75, 0.55, 7.6, bx + nx * 0.18, by + ny * 0.18, 9.6, rot_z=rot_z, mat_idx=trim_mat)
        _bm_box(bm, win_w, 0.62, 6.4, bx + nx * 0.22, by + ny * 0.22, 9.5, rot_z=rot_z, mat_idx=glass_mat)
        # Window stone keystone & horizontal sill
        _bm_box(bm, win_w + 1.15, 0.80, 0.42, bx + nx * 0.34, by + ny * 0.34, 5.85, rot_z=rot_z, mat_idx=trim_mat)
        _bm_box(bm, win_w + 1.05, 0.78, 0.52, bx + nx * 0.34, by + ny * 0.34, 13.55, rot_z=rot_z, mat_idx=trim_mat)

        # Upper Wren Baroque niche / aedicule with crisp projecting triangular pediment & shadowed recess!
        _bm_box(bm, win_w + 0.85, 0.62, 7.2, bx + nx * 0.22, by + ny * 0.22, 23.4, rot_z=rot_z, mat_idx=trim_mat)
        _bm_box(bm, win_w * 0.82, 0.68, 5.6, bx + nx * 0.26, by + ny * 0.26, 23.2, rot_z=rot_z, mat_idx=glass_mat if has_upper_windows else dark_mat)
        _bm_box(bm, win_w + 1.25, 0.92, 0.45, bx + nx * 0.44, by + ny * 0.44, 27.15, rot_z=rot_z, mat_idx=trim_mat)
        # Triangular Baroque aedicule pediment crowning the niche
        _bm_box(bm, (win_w + 1.1) * 0.56, 0.86, 0.34, bx - tx * (win_w * 0.26) + nx * 0.44, by - ty * (win_w * 0.26) + ny * 0.44, 27.72, rot_z=rot_z, rot_y=math.radians(-24.0), mat_idx=trim_mat)
        _bm_box(bm, (win_w + 1.1) * 0.56, 0.86, 0.34, bx + tx * (win_w * 0.26) + nx * 0.44, by + ty * (win_w * 0.26) + ny * 0.44, 27.72, rot_z=rot_z, rot_y=math.radians(24.0), mat_idx=trim_mat)

        # Pierced balusters across this bay
        n_bal = max(3, int(bay_w / 1.15))
        for ki in range(n_bal):
            u = -0.34 + 0.68 * (ki / max(1, n_bal - 1))
            _bm_box(bm, 0.24, 0.28, 1.38, bx + tx * (u * bay_w) + nx * 0.12, by + ty * (u * bay_w) + ny * 0.12, 33.0, rot_z=rot_z, mat_idx=trim_mat)


def _build_cathedral_body_mesh(mats: MaterialPalette, coll: bpy.types.Collection) -> bpy.types.Object:
    """Build St Paul's cruciform two-storey Portland body, East Apse, North/South Transept porticoes,
    and West Front two-storey Corinthian portico & grand pediment (in cathedral local frame)."""
    bm = bmesh.new()
    # Material slots:
    #   0 = portland_weathered (main walls, plinths, transepts)
    #   1 = portland_clean     (pilasters, columns, cornices, balustrades, pediments, urns)
    #   2 = portland_dark      (basement rustication, deep recessed niches, shadows)
    #   3 = dark_glass         (tall arched cathedral windows)
    #   4 = lead_dome          (ribbed lead roofs, transept portico semi-domes & East Apse half-dome)
    #   5 = roof_slate         (secondary pitched roof deck)
    W, C, D, G, L, S = 0, 1, 2, 3, 4, 5

    # 1. Core cruciform masonry volumes (z = 0..32.0 m)
    # Nave (west: u = -70..-18, v = -17.5..+17.5) & Choir (east: u = +18..+63, v = -17.5..+17.5)
    _bm_box(bm, 133.0, 35.0, 32.0, -3.5, 0.0, 16.0, mat_idx=W)
    # Transepts (u = -17.5..+17.5, v = -36.0..+36.0)
    _bm_box(bm, 35.0, 72.0, 32.0, 0.0, 0.0, 16.0, mat_idx=W)
    # Four diagonal crossing bastions anchoring the huge crossing drum (z = 0..32.0 m)
    # Articulated on their outer diagonal faces with matching plinth, string course, pilasters, niches, cornice & balustrade!
    for su in (-1.0, 1.0):
        for sv in (-1.0, 1.0):
            _bm_box(bm, 11.4, 11.4, 32.0, su * 18.6, sv * 18.6, 16.0, rot_z=math.radians(45.0), mat_idx=W)
            # Outer diagonal face endpoints of this rotated 11.4 m square bastion (outward normal = (su, sv)/sqrt(2)):
            # Tangent along face so outward normal (-ty, tx) or (ty, -tx) points along (su, sv):
            # Face center at (su*(18.6 + 5.7/sqrt(2)), sv*(18.6 + 5.7/sqrt(2))) = (su*22.63, sv*22.63), width = 11.4 m
            fc_u, fc_v = su * 22.63, sv * 22.63
            # Tangent vector perpendicular to (su, sv): (-sv/sqrt(2), su/sqrt(2)) -> check outward_sign=-1 -> (-ty, tx) = (-su, -sv) -> flip!
            tu_b, tv_b = sv * 0.7071, -su * 0.7071
            bp0 = (fc_u - tu_b * 5.6, fc_v - tv_b * 5.6)
            bp1 = (fc_u + tu_b * 5.6, fc_v + tv_b * 5.6)
            _bm_add_two_storey_bay_wall(bm, bp0, bp1, outward_sign=-1.0, n_bays=1, trim_mat=C, dark_mat=D, glass_mat=G)
            # Small Baroque domed corner turret atop each crossing bastion (z = 32..37.8 m)
            _bm_lathe(bm, su * 19.2, sv * 19.2, [(32.0, 3.1), (35.0, 2.95), (35.3, 3.25), (35.6, 2.6)], segs=12, mat_idx=C)
            _bm_lathe(bm, su * 19.2, sv * 19.2, [(35.6, 2.55), (36.9, 1.85), (37.8, 0.2)], segs=12, mat_idx=L)

    # Widened West Front wings flanking the twin towers (u = -79.2..-66.0, v = -27.2..+27.2)
    _bm_box(bm, 13.6, 54.4, 32.2, -72.6, 0.0, 16.1, mat_idx=W)

    # Pitched lead cathedral roofs behind the upper screen balustrades (z = 31.8..36.2 m)
    for lx, ly, sx, sy in (
        (-44.0, 0.0, 52.0, 21.0),
        (40.0, 0.0, 46.0, 21.0),
        (0.0, 26.0, 21.0, 22.0),
        (0.0, -26.0, 21.0, 22.0),
    ):
        _bm_box(bm, sx, sy, 2.8, lx, ly, 33.0, mat_idx=L)
        _bm_box(bm, sx - 2.0, sy * 0.65, 2.4, lx, ly, 34.8, mat_idx=L)

    # 2. Wren's iconic two-storey pilaster, window & balustrade articulation on EVERY visible flank!
    # North & South Choir flanks (u = +23..+62, v = +/-17.5 -> 6 bays each!)
    _bm_add_two_storey_bay_wall(bm, (22.5, 17.5), (62.5, 17.5), outward_sign=-1.0, n_bays=6, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (62.5, -17.5), (22.5, -17.5), outward_sign=-1.0, n_bays=6, trim_mat=C, dark_mat=D, glass_mat=G)
    # North & South Nave flanks (u = -66..-22.5, v = +/-17.5 -> 6 bays each!)
    _bm_add_two_storey_bay_wall(bm, (-66.0, 17.5), (-22.5, 17.5), outward_sign=-1.0, n_bays=6, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-22.5, -17.5), (-66.0, -17.5), outward_sign=-1.0, n_bays=6, trim_mat=C, dark_mat=D, glass_mat=G)
    # East & West faces of North Transept (v = +17.5..+36.0 -> 3 bays each!)
    _bm_add_two_storey_bay_wall(bm, (17.5, 36.0), (17.5, 22.0), outward_sign=-1.0, n_bays=2, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-17.5, 22.0), (-17.5, 36.0), outward_sign=-1.0, n_bays=2, trim_mat=C, dark_mat=D, glass_mat=G)
    # East & West faces of South Transept
    _bm_add_two_storey_bay_wall(bm, (17.5, -22.0), (17.5, -36.0), outward_sign=-1.0, n_bays=2, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-17.5, -36.0), (-17.5, -22.0), outward_sign=-1.0, n_bays=2, trim_mat=C, dark_mat=D, glass_mat=G)
    # North & South ends of the Transepts (u = -17.5..+17.5, v = +/-36.0)
    _bm_add_two_storey_bay_wall(bm, (-17.5, 36.0), (17.5, 36.0), outward_sign=-1.0, n_bays=5, trim_mat=C, dark_mat=D, glass_mat=G, has_upper_windows=True)
    _bm_add_two_storey_bay_wall(bm, (17.5, -36.0), (-17.5, -36.0), outward_sign=-1.0, n_bays=5, trim_mat=C, dark_mat=D, glass_mat=G, has_upper_windows=True)
    # East Choir End flanking the Apse (v = -17.5..-9.2 and +9.2..+17.5)
    _bm_add_two_storey_bay_wall(bm, (62.8, 17.5), (62.8, 9.2), outward_sign=-1.0, n_bays=1, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (62.8, -9.2), (62.8, -17.5), outward_sign=-1.0, n_bays=1, trim_mat=C, dark_mat=D, glass_mat=G)

    # 3. Semi-Circular Projecting EAST APSE (u = +61.2..+70.4, r = 9.2 m — prominent in Clip C!)
    apse_u = 61.2
    _bm_lathe(
        bm, apse_u, 0.0,
        [(0.0, 9.75), (3.0, 9.75), (3.1, 9.2), (16.0, 9.2), (16.2, 9.95), (17.4, 9.95), (17.5, 9.2), (30.2, 9.2), (30.5, 10.25), (31.9, 10.45), (32.0, 9.5)],
        segs=24, mat_idx=W, ang0=-0.5 * math.pi, ang1=0.5 * math.pi,
    )
    # Curved pierced stone roof balustrade crowning the East Apse (z = 32.0..34.0 m)
    _bm_lathe(bm, apse_u, 0.0, [(32.0, 9.65), (32.35, 9.65), (32.35, 9.25), (32.0, 9.25)], segs=24, mat_idx=C, ang0=-0.5 * math.pi, ang1=0.5 * math.pi)
    _bm_lathe(bm, apse_u, 0.0, [(33.65, 9.65), (34.00, 9.65), (34.00, 9.25), (33.65, 9.25)], segs=24, mat_idx=C, ang0=-0.5 * math.pi, ang1=0.5 * math.pi)
    for bi in range(13):
        ang = -0.46 * math.pi + bi * (0.92 * math.pi / 12.0)
        ca, sa = math.cos(ang), math.sin(ang)
        _bm_box(bm, 0.34, 0.30, 1.40, apse_u + 9.45 * ca, 9.45 * sa, 33.0, rot_z=ang, mat_idx=C)
    # Ribbed lead half-dome crowning the East Apse (z = 32.2..37.2 m)
    _bm_lathe(
        bm, apse_u, 0.0,
        [(32.2, 9.1), (34.4, 7.6), (36.0, 4.8), (37.2, 0.3)],
        segs=18, mat_idx=L, ang0=-0.5 * math.pi, ang1=0.5 * math.pi,
    )
    # Bold paired radial Corinthian/Composite pilasters + moulded stone surrounds & hoods around all 6 apse windows!
    for ai in range(4):
        ang = -0.44 * math.pi + ai * (0.88 * math.pi / 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        # Paired radial pilasters + balustrade urn pedestal
        for da in (-0.045, 0.045):
            pa = ang + da
            pc, ps = math.cos(pa), math.sin(pa)
            _bm_box(bm, 0.95, 0.72, 13.0, apse_u + 9.42 * pc, 9.42 * ps, 9.5, rot_z=pa, mat_idx=C)
            _bm_box(bm, 0.92, 0.70, 12.8, apse_u + 9.42 * pc, 9.42 * ps, 23.8, rot_z=pa, mat_idx=C)
        _bm_box(bm, 0.95, 1.45, 2.25, apse_u + 9.45 * ca, 9.45 * sa, 33.15, rot_z=ang, mat_idx=C)
        _bm_add_urn(bm, apse_u + 9.45 * ca, 9.45 * sa, 34.25, scale=0.65, mat_idx=C)
        if ai < 3:
            ang_w = ang + (0.88 * math.pi / 6.0)
            cw, sw = math.cos(ang_w), math.sin(ang_w)
            # Lower & upper tall arched apse windows with crisp stone surrounds, projecting sills & hoods
            for wz in (9.6, 23.6):
                _bm_box(bm, 0.65, 3.05, 7.2, apse_u + 9.22 * cw, 9.22 * sw, wz, rot_z=ang_w, mat_idx=C)
                _bm_box(bm, 0.72, 2.25, 6.0, apse_u + 9.26 * cw, 9.26 * sw, wz, rot_z=ang_w, mat_idx=G)
                _bm_box(bm, 0.95, 3.45, 0.42, apse_u + 9.42 * cw, 9.42 * sw, wz - 3.65, rot_z=ang_w, mat_idx=C)
                _bm_box(bm, 1.02, 3.45, 0.52, apse_u + 9.45 * cw, 9.45 * sw, wz + 3.72, rot_z=ang_w, mat_idx=C)

    # 4. NORTH & SOUTH TRANSEPT PEDIMENTS + ICONIC SEMI-CIRCULAR CORINTHIAN PORTICOES!
    for side in (1.0, -1.0):
        # Grand classical triangular Transept Pediment (z = 31.6..39.2 m)
        _bm_add_pediment(
            bm, 0.0, side * 35.4, 31.6, width=29.0, depth=2.6, peak_h=7.4,
            rot_z=(math.pi if side > 0 else 0.0), wall_mat=W, trim_mat=C,
        )
        # Semi-circular Corinthian Portico projecting from v = +/-36.0 out to +/-43.4 m!
        ang0 = 0.0 if side > 0 else math.pi
        ang1 = math.pi if side > 0 else 2.0 * math.pi
        # Sweeping semicircular Portland steps (z = 0..2.8 m)
        for st in range(5):
            r_st = 9.4 - st * 0.42
            _bm_lathe(bm, 0.0, side * 35.8, [(st * 0.56, r_st), ((st + 1) * 0.56, r_st)], segs=18, mat_idx=C, ang0=ang0, ang1=ang1)
        # 6 free-standing tall Corinthian columns arranged on a semicircle (r = 7.2 m, h = 13.0 m)
        for ci in range(6):
            ang = ang0 + (ang1 - ang0) * (ci + 0.5) / 6.0
            _bm_add_column(bm, 7.2 * math.cos(ang), side * 35.8 + 7.2 * math.sin(ang), 2.8, 13.0, 0.52, mat_idx=C, segs=12)
        # Curved portico entablature, balustrade & ribbed lead semi-dome (z = 15.8..22.8 m)
        _bm_lathe(
            bm, 0.0, side * 35.8,
            [(15.8, 7.8), (17.2, 8.1), (17.6, 8.35), (17.8, 7.8), (19.1, 7.8)],
            segs=18, mat_idx=C, ang0=ang0, ang1=ang1,
        )
        _bm_lathe(
            bm, 0.0, side * 35.8,
            [(18.6, 7.4), (20.4, 6.2), (21.9, 3.8), (22.8, 0.2)],
            segs=16, mat_idx=L, ang0=ang0, ang1=ang1,
        )

    # 5. WEST FRONT TWO-STOREY PAIRED CORINTHIAN PORTICO, FLANKING TOWER BASES & GRAND PEDIMENT (u = -79..-86.5)
    # Articulate the West Front flanking walls (under NW & SW towers) so they have string courses, pilasters & windows!
    _bm_add_two_storey_bay_wall(bm, (-79.4, -27.2), (-79.4, -15.5), outward_sign=-1.0, n_bays=1, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-79.4, 15.5), (-79.4, 27.2), outward_sign=-1.0, n_bays=1, trim_mat=C, dark_mat=D, glass_mat=G)
    # Recessed monumental West Portal doors & arched upper clerestory window behind the paired columns
    _bm_box(bm, 0.85, 7.2, 10.5, -79.2, 0.0, 8.2, mat_idx=D)
    for dv in (-8.0, 8.0):
        _bm_box(bm, 0.75, 3.6, 7.6, -79.2, dv, 7.2, mat_idx=D)
    _bm_box(bm, 0.85, 6.4, 8.8, -79.2, 0.0, 23.8, mat_idx=G)

    # Broad West Front stone steps (z = 0..3.0 m)
    for st in range(6):
        _bm_box(bm, 7.5 - st * 0.85, 34.0, 0.50, -83.5 + st * 0.42, 0.0, 0.25 + st * 0.50, mat_idx=C)
    # Lower order: 6 paired Corinthian columns (12 columns total, z = 3.0..16.2 m)
    for v_pair in (-13.5, -8.1, -2.7, 2.7, 8.1, 13.5):
        _bm_add_column(bm, -82.4, v_pair - 0.82, 3.0, 13.2, 0.52, mat_idx=C, segs=12)
        _bm_add_column(bm, -82.4, v_pair + 0.82, 3.0, 13.2, 0.52, mat_idx=C, segs=12)
    # Mid entablature over lower West Portico
    _bm_box(bm, 6.8, 32.5, 1.65, -80.8, 0.0, 16.95, mat_idx=C)
    # Upper order: 4 paired Corinthian columns (8 columns total, z = 17.8..30.2 m)
    for v_pair in (-10.8, -3.6, 3.6, 10.8):
        _bm_add_column(bm, -82.0, v_pair - 0.80, 17.8, 12.4, 0.48, mat_idx=C, segs=12)
        _bm_add_column(bm, -82.0, v_pair + 0.80, 17.8, 12.4, 0.48, mat_idx=C, segs=12)
    # Heavy West Portico entablature & monumental West Pediment (z = 30.2..39.5 m)
    _bm_box(bm, 7.2, 33.5, 1.95, -80.8, 0.0, 31.1, mat_idx=C)
    _bm_add_pediment(
        bm, -81.8, 0.0, 32.0, width=32.0, depth=3.2, peak_h=7.8,
        rot_z=-0.5 * math.pi, wall_mat=W, trim_mat=C,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_CathedralBody")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_weathered, mats.portland_clean, mats.portland_dark, mats.dark_glass, mats.lead_dome, mats.roof_slate):
        mesh.materials.append(m)
    obj = bpy.data.objects.new("StPauls_CathedralBody", mesh)
    obj.location = (STPAULS_DOME_XY[0], STPAULS_DOME_XY[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(STPAULS_AXIS_DEG))
    link_obj(obj, coll)
    return obj


def _build_dome_and_lantern_mesh(mats: MaterialPalette, coll: bpy.types.Collection) -> bpy.types.Object:
    """Build St Paul's iconic 111.3 m Dome: stepped plinth, 32-column peristyle drum colonnade with
    8 alternating masonry niche piers, Stone Gallery balustrade, pilastered Attic drum, tall ribbed
    lead dome (32 standing-seam ribs), Golden Gallery, 16-column stone lantern, and gilded Ball & Cross."""
    bm = bmesh.new()
    # Slots: 0=portland_weathered, 1=portland_clean, 2=portland_dark, 3=dark_glass, 4=lead_dome, 5=gilded_gold
    W, C, D, G, L, AU = 0, 1, 2, 3, 4, 5

    # 1. Lower Drum Plinth rising above the crossing (z = 32.5..41.5 m, r = 21.8 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (32.5, 22.2),
            (34.5, 21.8),
            (40.4, 21.8),
            (40.8, 22.35),
            (41.5, 22.35),
            (41.5, 21.5),
        ],
        segs=48, mat_idx=W,
    )

    # 2. Wren's Iconic Peristyle Drum Colonnade (z = 41.5..55.8 m)
    # Inner cylindrical masonry drum (r = 17.5 m)
    _bm_lathe(bm, 0.0, 0.0, [(41.5, 17.5), (53.8, 17.5)], segs=48, mat_idx=W, cap_bottom=False, cap_top=False)
    # 24 deeply recessed tall arched drum windows on the inner drum wall (r = 17.55 m)
    for i in range(32):
        # Every 4th slot (i % 4 == 0) is behind one of the 8 solid structural niche piers
        if i % 4 == 0:
            continue
        ang = (i + 0.5) * (2.0 * math.pi / 32.0)
        ca, sa = math.cos(ang), math.sin(ang)
        _bm_box(bm, 0.55, 2.25, 7.6, 17.55 * ca, 17.55 * sa, 47.4, rot_z=ang, mat_idx=C)
        _bm_box(bm, 0.65, 1.65, 6.5, 17.60 * ca, 17.60 * sa, 47.3, rot_z=ang, mat_idx=G)

    # 32 Corinthian Columns on r = 20.6 m, with Wren's 8 solid rusticated niche piers filling every 4th bay!
    for i in range(32):
        ang = i * (2.0 * math.pi / 32.0)
        _bm_add_column(bm, 20.6 * math.cos(ang), 20.6 * math.sin(ang), 41.5, 12.0, 0.58, mat_idx=C, segs=12)
        if i % 4 == 0:
            # Solid structural pier bridging between column i and column i+1 (authentic St Paul's rhythm!)
            ang_mid = (i + 0.5) * (2.0 * math.pi / 32.0)
            cm, sm = math.cos(ang_mid), math.sin(ang_mid)
            _bm_box(bm, 3.6, 3.35, 12.0, 19.2 * cm, 19.2 * sm, 47.5, rot_z=ang_mid, mat_idx=W)
            # Deep shadowed arched niche carved into the outer face of each solid pier!
            _bm_box(bm, 0.55, 1.55, 6.2, 20.92 * cm, 20.92 * sm, 47.4, rot_z=ang_mid, mat_idx=D)
            _bm_box(bm, 0.72, 2.15, 0.55, 20.98 * cm, 20.98 * sm, 50.85, rot_z=ang_mid, mat_idx=C)

    # Circular Overhanging Peristyle Entablature & Cornice (z = 53.5..55.8 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (53.5, 17.5),
            (53.5, 21.35),
            (54.2, 21.25),
            (54.9, 21.65),
            (55.4, 22.25),
            (55.8, 22.30),
            (55.9, 21.55),
            (55.9, 17.4),
        ],
        segs=48, mat_idx=C,
    )

    # Stone Gallery Pierced Balustrade (r = 21.45 m, z = 55.9..57.9 m)
    _bm_lathe(bm, 0.0, 0.0, [(55.9, 21.55), (56.25, 21.55), (56.25, 21.15), (55.9, 21.15)], segs=48, mat_idx=C)
    _bm_lathe(bm, 0.0, 0.0, [(57.55, 21.55), (57.90, 21.55), (57.90, 21.15), (57.55, 21.15)], segs=48, mat_idx=C)
    for bi in range(64):
        ang = 2.0 * math.pi * bi / 64.0
        ca, sa = math.cos(ang), math.sin(ang)
        is_ped = (bi % 8 == 0)
        bw = 1.15 if is_ped else 0.28
        bd = 0.72 if is_ped else 0.34
        bh = 2.15 if is_ped else 1.35
        _bm_box(bm, bd, bw, bh, 21.38 * ca, 21.38 * sa, 56.90, rot_z=ang, mat_idx=C)

    # 3. Recessed Attic Drum Storey (z = 55.9..67.2 m, r = 17.45 m) with 32 pilasters & slim stone-framed clerestory windows
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (55.9, 17.65),
            (65.8, 17.45),
            (66.2, 18.05),
            (66.8, 18.45),
            (67.2, 18.45),
            (67.3, 17.50),
        ],
        segs=48, mat_idx=C,
    )
    for i in range(32):
        ang = i * (2.0 * math.pi / 32.0)
        ca, sa = math.cos(ang), math.sin(ang)
        _bm_box(bm, 0.65, 1.05, 9.6, 17.68 * ca, 17.68 * sa, 61.0, rot_z=ang, mat_idx=C)
        ang_w = (i + 0.5) * (2.0 * math.pi / 32.0)
        cw, sw = math.cos(ang_w), math.sin(ang_w)
        # Subtle stone frame + slimmer recessed window (avoids harsh black zipper band!)
        _bm_box(bm, 0.45, 1.55, 3.8, 17.56 * cw, 17.56 * sw, 61.4, rot_z=ang_w, mat_idx=C)
        _bm_box(bm, 0.52, 0.96, 2.8, 17.60 * cw, 17.60 * sw, 61.4, rot_z=ang_w, mat_idx=D)

    # 4. THE GREAT RIBBED LEAD DOME (z = 67.2..90.0 m)!
    # Exact Wren tall elliptical-pointed dome profile: r(u) smoothly curving from 17.45 m -> 4.60 m
    z_dome0 = 67.2
    z_dome1 = 89.9
    n_lat = 18
    dome_profile: list[tuple[float, float]] = []
    for k in range(n_lat + 1):
        u = k / float(n_lat)
        # Authentic Wren pointed-elliptical dome silhouette (fuller shoulder, graceful taper into Golden Gallery)
        theta = u * (0.44 * math.pi)
        r_val = 4.55 + (17.45 - 4.55) * (math.cos(theta) ** 0.86)
        z_val = z_dome0 + (z_dome1 - z_dome0) * (math.sin(theta) / math.sin(0.44 * math.pi)) ** 0.96
        dome_profile.append((z_val, r_val))
    _bm_lathe(bm, 0.0, 0.0, dome_profile, segs=64, mat_idx=L, smooth=True)

    # 32 crisp projecting vertical standing-seam lead ribs hugging the dome profile!
    n_ribs = 32
    rib_half_w = 0.16
    rib_proj = 0.24
    for ri in range(n_ribs):
        ang = 2.0 * math.pi * ri / n_ribs
        ca, sa = math.cos(ang), math.sin(ang)
        tx, ty = -sa, ca
        rib_rings = []
        for z_val, r_val in dome_profile:
            # Taper rib width gracefully toward the crown
            t_sc = 0.55 + 0.45 * ((r_val - 4.5) / 13.0)
            hw = rib_half_w * t_sc
            rp = rib_proj * t_sc
            r_in = r_val - 0.05
            r_out = r_val + rp
            pts = [
                (r_in * ca - hw * tx, r_in * sa - hw * ty, z_val),
                (r_out * ca - hw * 0.65 * tx, r_out * sa - hw * 0.65 * ty, z_val),
                (r_out * ca + hw * 0.65 * tx, r_out * sa + hw * 0.65 * ty, z_val),
                (r_in * ca + hw * tx, r_in * sa + hw * ty, z_val),
            ]
            rib_rings.append([bm.verts.new(p) for p in pts])
        for k in range(len(rib_rings) - 1):
            r0, r1 = rib_rings[k], rib_rings[k + 1]
            for s in range(3):
                f = bm.faces.new((r0[s], r0[s + 1], r1[s + 1], r1[s]))
                f.material_index = L

    # Subtle horizontal lead sheet bandings around the dome
    for k_band in (4, 9, 14):
        zb, rb = dome_profile[k_band]
        _bm_lathe(bm, 0.0, 0.0, [(zb - 0.12, rb + 0.14), (zb + 0.12, rb + 0.14)], segs=48, mat_idx=L, cap_bottom=False, cap_top=False)

    # 5. GOLDEN GALLERY (z = 89.8..93.0 m, r = 5.45 m) with gleaming gilded balustrade!
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (89.5, 4.55),
            (90.1, 4.95),
            (90.6, 5.55),
            (91.3, 5.60),
            (91.3, 4.30),
        ],
        segs=32, mat_idx=C,
    )
    # Gilded iron Golden Gallery railing ring & vertical gilded balusters
    _bm_lathe(bm, 0.0, 0.0, [(92.55, 5.42), (92.85, 5.42), (92.85, 5.18), (92.55, 5.18)], segs=32, mat_idx=AU)
    for gi in range(24):
        ang = 2.0 * math.pi * gi / 24.0
        _bm_box(bm, 0.16, 0.16, 1.35, 5.30 * math.cos(ang), 5.30 * math.sin(ang), 91.95, rot_z=ang, mat_idx=AU)

    # 6. BAROQUE STONE LANTERN (z = 91.3..105.6 m)
    # Drum pedestal base
    _bm_lathe(bm, 0.0, 0.0, [(91.3, 4.35), (94.8, 4.15), (95.1, 4.45), (95.2, 3.95)], segs=24, mat_idx=C)
    # Inner shadowed lantern core (r = 1.85 m) with deep arched openings
    _bm_lathe(bm, 0.0, 0.0, [(95.1, 1.85), (101.8, 1.75)], segs=16, mat_idx=D)
    # 8 coupled pairs of slim Corinthian lantern columns (16 columns total at r = 3.55 m!)
    for li in range(8):
        base_ang = 2.0 * math.pi * li / 8.0
        for d_ang in (-0.11, 0.11):
            ang = base_ang + d_ang
            _bm_add_column(bm, 3.55 * math.cos(ang), 3.55 * math.sin(ang), 95.1, 6.7, 0.25, mat_idx=C, segs=10)
    # Lantern overhanging cornice, urn pedestals & ribbed stone cupola cap (z = 101.8..105.7 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (101.8, 3.85),
            (102.4, 4.45),
            (102.9, 4.55),
            (103.1, 3.65),
            (103.8, 3.15),
            (104.7, 2.25),
            (105.4, 1.15),
            (105.8, 0.65),
        ],
        segs=24, mat_idx=C,
    )
    for ui in range(8):
        ang = 2.0 * math.pi * ui / 8.0
        _bm_add_urn(bm, 3.95 * math.cos(ang), 3.95 * math.sin(ang), 102.95, scale=0.45, mat_idx=C)

    # 7. GLEAMING GILDED BALL & CROSS (z = 105.7..111.3 m — exact 111.3 m / 365 ft summit!)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (105.7, 0.58),
            (106.0, 0.36),
            (106.25, 0.72),
            (106.65, 0.96),
            (107.05, 0.96),
            (107.45, 0.72),
            (107.75, 0.28),
            (108.10, 0.22),
        ],
        segs=18, mat_idx=AU,
    )
    # Gilded Latin Cross (vertical shaft z = 108.0..111.3 m, crossbar at z = 110.1 m)
    _bm_box(bm, 0.34, 0.34, 3.35, 0.0, 0.0, 109.65, mat_idx=AU)
    _bm_box(bm, 0.34, 2.45, 0.36, 0.0, 0.0, 110.05, mat_idx=AU)
    # Cross arms also orthogonal so cross reads cleanly from any approach angle
    _bm_box(bm, 0.42, 0.42, 0.42, 0.0, 0.0, 110.05, mat_idx=AU)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_DomeLantern")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_weathered, mats.portland_clean, mats.portland_dark, mats.dark_glass, mats.lead_dome, mats.gilded_gold):
        mesh.materials.append(m)
    obj = bpy.data.objects.new("StPauls_DomeLantern", mesh)
    obj.location = (STPAULS_DOME_XY[0], STPAULS_DOME_XY[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(STPAULS_AXIS_DEG))
    link_obj(obj, coll)
    return obj


def _build_west_towers_mesh(mats: MaterialPalette, coll: bpy.types.Collection) -> bpy.types.Object:
    """Build St Paul's Twin Baroque West Towers (NW Bell Tower & SW Clock Tower, z = 0..66.8 m):
    square clock/belfry stage, Wren's iconic open diagonal paired-column Baroque belfry stage,
    circular lantern, ogee lead-and-stone cupola, and gleaming gilded pineapple finials."""
    bm = bmesh.new()
    # Slots: 0=portland_weathered, 1=portland_clean, 2=portland_dark, 3=lead_dome, 4=gilded_gold
    W, C, D, L, AU = 0, 1, 2, 3, 4

    for t_idx, (tu, tv) in enumerate(((-77.7, 20.4), (-77.5, -20.4))):
        # 1. Lower Square Tower Plinth rising above West Front balustrade (z = 31.8..43.2 m, 11.4 m x 11.4 m)
        _bm_box(bm, 11.8, 11.8, 2.2, tu, tv, 32.9, mat_idx=C)
        _bm_box(bm, 10.6, 10.6, 8.6, tu, tv, 38.0, mat_idx=W)
        # Rusticated corner piers & deep circular/arched openings on all 4 faces
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                _bm_box(bm, 2.35, 2.35, 8.8, tu + sx * 4.4, tv + sy * 4.4, 38.0, mat_idx=C)
        for face_ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            fc, fs = math.cos(face_ang), math.sin(face_ang)
            _bm_box(bm, 0.65, 3.4, 4.6, tu + 5.25 * fc, tv + 5.25 * fs, 38.0, rot_z=face_ang, mat_idx=D)
            # Clock face trim ring on SW tower (t_idx == 1)
            if t_idx == 1:
                _bm_box(bm, 0.78, 3.6, 3.6, tu + 5.32 * fc, tv + 5.32 * fs, 38.0, rot_z=face_ang, mat_idx=AU)
                _bm_box(bm, 0.84, 3.0, 3.0, tu + 5.36 * fc, tv + 5.36 * fs, 38.0, rot_z=face_ang, mat_idx=D)

        # Heavy overhanging cornice at z = 42.3..43.6 m + 4 corner pedestals & urns
        _bm_box(bm, 12.2, 12.2, 1.35, tu, tv, 42.95, mat_idx=C)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                _bm_add_urn(bm, tu + sx * 4.85, tv + sy * 4.85, 43.6, scale=0.85, mat_idx=C)

        # 2. Wren's Iconic Open Baroque Columnar Belfry Stage (z = 43.6..55.6 m)
        # Recessed circular/octagonal belfry core (r = 3.1 m) with deep shadowed bell-chamber arches
        _bm_lathe(bm, tu, tv, [(43.6, 3.35), (53.8, 3.20)], segs=16, mat_idx=W)
        for ai in range(4):
            ang = ai * 0.5 * math.pi
            _bm_box(bm, 0.85, 2.6, 6.8, tu + 3.15 * math.cos(ang), tv + 3.15 * math.sin(ang), 48.6, rot_z=ang, mat_idx=D)

        # 4 Projecting Diagonal Pairs of Corinthian Columns + Diagonal Entablature Wings!
        for di in range(4):
            ang = math.radians(45.0 + di * 90.0)
            ca, sa = math.cos(ang), math.sin(ang)
            tx, ty = -sa, ca
            # Projecting diagonal stone plinth & entablature wing
            _bm_box(bm, 3.6, 3.4, 1.35, tu + 4.35 * ca, tv + 4.35 * sa, 44.25, rot_z=ang, mat_idx=C)
            _bm_box(bm, 4.2, 4.0, 1.65, tu + 4.45 * ca, tv + 4.45 * sa, 54.45, rot_z=ang, mat_idx=C)
            # Paired diagonal Corinthian columns (h = 9.2 m)
            for off in (-0.95, 0.95):
                _bm_add_column(bm, tu + 4.65 * ca + off * tx, tv + 4.65 * sa + off * ty, 44.8, 9.0, 0.44, mat_idx=C, segs=10)
            # Sculpted corner urn above each diagonal cornice wing
            _bm_add_urn(bm, tu + 4.85 * ca, tv + 4.85 * sa, 55.3, scale=0.72, mat_idx=C)

        # Continuous circular entablature ring tying the 4 diagonal wings together (z = 53.8..55.6 m)
        _bm_lathe(bm, tu, tv, [(53.6, 4.55), (54.8, 4.95), (55.5, 5.05), (55.7, 4.15)], segs=24, mat_idx=C)

        # 3. Circular Attic Drum & Baroque Ogee Lead-and-Stone Cupola (z = 55.6..64.4 m)
        _bm_lathe(
            bm, tu, tv,
            [(55.6, 3.45), (58.2, 3.35), (58.6, 3.75), (58.9, 3.35)],
            segs=20, mat_idx=C,
        )
        # Signature Wren Baroque S-curved Ogee/Bell-shaped Lead Cupola (z = 58.9..64.4 m)
        _bm_lathe(
            bm, tu, tv,
            [
                (58.9, 3.25),
                (59.9, 3.05),
                (61.1, 2.25),
                (62.4, 1.28),
                (63.5, 0.72),
                (64.4, 0.42),
            ],
            segs=20, mat_idx=L,
        )
        # 8 crisp stone meridian ribs curving up the ogee cupola
        for ri in range(8):
            ang = 2.0 * math.pi * ri / 8.0
            ca, sa = math.cos(ang), math.sin(ang)
            _bm_box(bm, 0.25, 0.26, 3.8, tu + 2.35 * ca, tv + 2.35 * sa, 60.8, rot_z=ang, rot_y=math.radians(26.0), mat_idx=C)

        # 4. Gleaming Gilded Pineapple Finial (z = 64.4..67.0 m)
        _bm_lathe(
            bm, tu, tv,
            [
                (64.3, 0.44),
                (64.8, 0.34),
                (65.3, 0.66),
                (65.9, 0.62),
                (66.4, 0.32),
                (67.0, 0.06),
            ],
            segs=12, mat_idx=AU,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_WestTowers")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_weathered, mats.portland_clean, mats.portland_dark, mats.lead_dome, mats.gilded_gold):
        mesh.materials.append(m)
    obj = bpy.data.objects.new("StPauls_WestTowers", mesh)
    obj.location = (STPAULS_DOME_XY[0], STPAULS_DOME_XY[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(STPAULS_AXIS_DEG))
    link_obj(obj, coll)

    # Crisp UV-mapped gilded clock dials on the South-West Clock Tower (West, East & South faces!)
    rad = math.radians(STPAULS_AXIS_DEG)
    cr, sr = math.cos(rad), math.sin(rad)
    tu_sw, tv_sw = -77.5, -20.4
    for label, d_ang in (("W", math.pi), ("E", 0.0), ("S", -0.5 * math.pi)):
        la = d_ang
        lu = tu_sw + 5.82 * math.cos(la)
        lv = tv_sw + 5.82 * math.sin(la)
        wx = STPAULS_DOME_XY[0] + lu * cr - lv * sr
        wy = STPAULS_DOME_XY[1] + lu * sr + lv * cr
        nx = math.cos(la + rad)
        ny = math.sin(la + rad)
        add_uv_quad(
            f"StPauls_SWClock_{label}",
            width=3.2,
            height=3.2,
            loc=(wx, wy, 38.0),
            normal_xy=(nx, ny),
            material=mats.poultry_clock,
            collection=coll,
        )
    return obj


def _build_churchyard_gardens(mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """Build low Portland-stone kerbed cathedral lawn gardens flanking St Paul's East Apse & North flank
    (authentic St Paul's Churchyard gardens that ground the Cathedral naturally in Clip C)."""
    bm = bmesh.new()
    # Slots: 0=portland_clean (dressed low stone kerb wall), 1=churchyard_lawn (warm summer grass), 2=dark_iron (heritage rail)
    # Placed in cathedral local coordinates cleanly outside the East Apse & North Choir/Transept, clear of footpaths!
    gardens = [
        # NE Churchyard lawn (between East Apse, North Choir & St Paul's Churchyard north walk)
        (43.0, 34.0, 34.0, 17.0),
        # East Churchyard lawn directly east of the Apse (cleanly clear of St Paul's Cathedral School!)
        (77.5, 2.0, 10.0, 32.0),
        # NW Churchyard lawn north of the Nave
        (-42.0, 31.0, 34.0, 13.0),
    ]
    for gx, gy, sx, sy in gardens:
        # Dressed Portland stone low wall (h = 0.55 m) + lush grass lawn inside
        _bm_box(bm, sx, sy, 0.48, gx, gy, 0.24, mat_idx=0)
        _bm_box(bm, sx - 0.65, sy - 0.65, 0.52, gx, gy, 0.26, mat_idx=1)
        # Heritage wrought-iron perimeter fence rail along the garden rim
        for side_y in (-0.5, 0.5):
            _bm_box(bm, sx - 0.15, 0.06, 0.06, gx, gy + side_y * (sy - 0.25), 1.15, mat_idx=2)
        for side_x in (-0.5, 0.5):
            _bm_box(bm, 0.06, sy - 0.15, 0.06, gx + side_x * (sx - 0.25), gy, 1.15, mat_idx=2)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_ChurchyardGardens")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.portland_clean)
    mesh.materials.append(mats.churchyard_lawn)
    mesh.materials.append(mats.dark_iron)
    obj = bpy.data.objects.new("StPauls_ChurchyardGardens", mesh)
    obj.location = (STPAULS_DOME_XY[0], STPAULS_DOME_XY[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(STPAULS_AXIS_DEG))
    link_obj(obj, coll)


def build_st_pauls(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build St Paul's Cathedral + St Paul's Churchyard gardens on the real OSM footprint."""
    coll = get_collection("Landmark_StPauls")
    matches = [b for b in find_buildings_by_name(osm, "st paul") if b.tags.get("building") == "cathedral"]
    if not matches:
        matches = [b for b in osm.buildings if b.osm_id == 369161987]
    if not matches:
        raise RuntimeError("Could not find St Paul's Cathedral in OSM data (did you pass include_west=True?)")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    _build_cathedral_body_mesh(mats, coll)
    _build_dome_and_lantern_mesh(mats, coll)
    _build_west_towers_mesh(mats, coll)
    _build_churchyard_gardens(mats, coll)

    # Also exclude tiny shed (1182244858) inside the churchyard footprint
    excluded = {bldg.osm_id, 1182244858}
    return excluded, [poly]
