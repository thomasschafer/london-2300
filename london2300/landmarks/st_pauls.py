"""St Paul's Cathedral landmark (Sir Christopher Wren, 1675-1710) & real OSM St Paul's Churchyard.

Grounded precisely on OSM way/369161987 (dome centre (-649.82, 49.71), E-W axis +6.17 deg):
  - Close-range (20-60 m) articulated two-storey cruciform Portland-stone body: horizontal channelled
    rustication courses, stepped crypt-window basement plinth, paired fluted Corinthian/Composite
    pilasters with Attic bases & multi-tier capitals, deeply recessed round-headed arched lower
    windows with archivolts, keystones, mullions, console sills & carved Gibbons festoons, upper
    Baroque aedicule niches with miniature flanking pilasters & alternating triangular/segmental
    pediments + swags, modillion/dentil cornices, and pierced balustrade with urns
  - Articulated diagonal crossing bastions, semi-circular East Apse, North/South Transept pediments
    and semi-circular 6-column domed Corinthian porticoes
  - Monumental 111.3 m Crossing Dome: 32-column Corinthian peristyle colonnade with 8 alternating
    solid masonry niche piers, dentilled cornice, Stone Gallery balustrade, pilastered Attic drum,
    tall weathered lead dome with 32 standing-seam ribs, Golden Gallery, 16-column lantern, and
    gleaming gilded Ball & Cross
  - West Front two-storey paired Corinthian portico, grand pediment, and twin Baroque West Towers
  - Real OSM St Paul's Churchyard: exact OSM lawn polygons (1216264602..605 & One New Change garden
    327242732), dressed Portland kerbs & flower borders, real OSM wrought-iron perimeter railings
    (1373331437) on a stone dwarf wall with grand NE entrance stone gate piers, and St Paul's Cross
    monument at its exact OSM location (-607.3, 99.3).
"""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Vector
from shapely.geometry import LineString, Point, Polygon

from ..geo import OsmData, find_buildings_by_name
from ..materials import MaterialPalette
from ..scene_utils import add_polygon_surface, add_uv_quad, extrude_polygon, get_collection, link_obj

# Exact OSM dome center & cathedral E-W axis (+u = East toward Cheapside, +v = North)
STPAULS_DOME_XY = (-649.82, 49.71)
STPAULS_AXIS_DEG = 6.17

# Exact OSM IDs for St Paul's Churchyard lawns, One New Change corner garden, and perimeter railings
CHURCHYARD_LAWN_IDS = {327242732, 1216264602, 1216264603, 1216264604, 1216264605}
CHURCHYARD_RAILING_ID = 1373331437
STPAULS_CROSS_XY = (-607.3, 99.3)
NE_GATE_XY = (-566.4, 114.2)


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
        for i in range(segs):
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


def _bm_add_festoon_swag(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    cz: float,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    rot_z: float,
    span_w: float,
    sag: float,
    mat_idx: int,
) -> None:
    """Continuous carved Grinling Gibbons stone festoon/swag embedded directly into the masonry wall."""
    # Build a single continuous smooth half-round sculpted garland along a catenary curve
    n_u = 10
    prof_ang = (-0.5 * math.pi, -0.25 * math.pi, 0.0, 0.25 * math.pi, 0.5 * math.pi)
    rings: list[list[bmesh.types.BMVert]] = []
    for k in range(n_u + 1):
        u = -0.5 + k / n_u
        sx = u * span_w
        dz = -sag * (1.0 - 4.0 * u * u)
        # Smooth organic floral swell at center, tapering cleanly to carved rosettes at ends
        swell = 0.55 + 0.65 * math.cos(u * math.pi) ** 1.3
        rad_z = 0.16 * swell
        proj = 0.17 * swell
        ring: list[bmesh.types.BMVert] = []
        for pa in prof_ang:
            # Back edge embeds into the wall (nx * 0.02) so ornament is visibly attached, never floating
            off_n = 0.02 + proj * max(0.0, math.cos(pa))
            off_z = rad_z * math.sin(pa)
            v = bm.verts.new((cx + tx * sx + nx * off_n, cy + ty * sx + ny * off_n, cz + dz + off_z))
            ring.append(v)
        rings.append(ring)

    for k in range(n_u):
        r0, r1 = rings[k], rings[k + 1]
        for j in range(len(prof_ang) - 1):
            try:
                f = bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))
                f.material_index = mat_idx
                f.smooth = True
            except ValueError:
                pass
    # Close ends + attached sculpted rosettes and tapered ribbon drops embedded into wall
    for end_r in (rings[0], list(reversed(rings[-1]))):
        try:
            f = bm.faces.new(end_r)
            f.material_index = mat_idx
        except ValueError:
            pass
    for side in (-1.0, 1.0):
        px = cx + tx * (side * span_w * 0.50) + nx * 0.12
        py = cy + ty * (side * span_w * 0.50) + ny * 0.12
        _bm_box(bm, 0.22, 0.22, 0.22, px, py, cz + 0.02, rot_z=rot_z, mat_idx=mat_idx)
        _bm_box(bm, 0.12, 0.16, 0.50, px, py, cz - 0.30, rot_z=rot_z, mat_idx=mat_idx)


def _bm_add_arch_surround(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z_spring: float,
    radius: float,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    rot_z: float,
    depth: float,
    thickness: float,
    mat_idx: int,
    n_voussoirs: int = 14,
    ang_start: float = 0.0,
    ang_end: float = math.pi,
    with_keystone: bool = True,
) -> None:
    """Build a continuous curved stone archivolt moulding (or segmental pediment cornice) embedded into
    the wall face, with an optional softly stepped carved keystone integral to the crown."""
    arc_span = ang_end - ang_start
    segs = max(10, n_voussoirs)
    # 4-point stepped moulding cross-section in (radial_r, normal_n): embedded flush at n=0.02
    r_in = radius
    r_mid = radius + thickness * 0.65
    r_out = radius + thickness
    n_back = 0.02
    n_step = 0.12 + depth * 0.62
    n_front = 0.12 + depth
    section = (
        (r_in, n_back),
        (r_in, n_step),
        (r_mid, n_front),
        (r_out, n_front),
        (r_out, n_back),
    )

    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(segs + 1):
        ang = ang_start + arc_span * (i / segs)
        ca, sa = math.cos(ang), math.sin(ang)
        ring: list[bmesh.types.BMVert] = []
        for rr, nn in section:
            v = bm.verts.new((
                cx + tx * (rr * ca) + nx * nn,
                cy + ty * (rr * ca) + ny * nn,
                z_spring + rr * sa,
            ))
            ring.append(v)
        rings.append(ring)

    m_pts = len(section)
    for i in range(segs):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(m_pts):
            jn = (j + 1) % m_pts
            try:
                f = bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
                f.material_index = mat_idx
                f.smooth = (j in (1, 2))
            except ValueError:
                pass
    for end_r in (rings[0], list(reversed(rings[-1]))):
        try:
            f = bm.faces.new(end_r)
            f.material_index = mat_idx
        except ValueError:
            pass

    if with_keystone:
        # Integral tapered trapezoidal stone keystone embedded into the arch crown (never detached)
        ang_mid = 0.5 * (ang_start + ang_end)
        ca, sa = math.cos(ang_mid), math.sin(ang_mid)
        r_bot = radius - 0.04
        r_top = radius + thickness * 1.32
        w_bot = thickness * 0.44
        w_top = thickness * 0.72
        n_kfront = 0.12 + depth * 1.24
        # Build clean tapered keystone frustum flush with wall
        pts_back = [
            (cx + tx * (r_bot * ca - w_bot * sa) + nx * n_back, cy + ty * (r_bot * ca - w_bot * sa) + ny * n_back, z_spring + r_bot * sa + w_bot * ca),
            (cx + tx * (r_bot * ca + w_bot * sa) + nx * n_back, cy + ty * (r_bot * ca + w_bot * sa) + ny * n_back, z_spring + r_bot * sa - w_bot * ca),
            (cx + tx * (r_top * ca + w_top * sa) + nx * n_back, cy + ty * (r_top * ca + w_top * sa) + ny * n_back, z_spring + r_top * sa - w_top * ca),
            (cx + tx * (r_top * ca - w_top * sa) + nx * n_back, cy + ty * (r_top * ca - w_top * sa) + ny * n_back, z_spring + r_top * sa + w_top * ca),
        ]
        pts_front = [
            (p[0] + nx * (n_kfront - n_back), p[1] + ny * (n_kfront - n_back), p[2])
            for p in pts_back
        ]
        vb = [bm.verts.new(p) for p in pts_back]
        vf = [bm.verts.new(p) for p in pts_front]
        for face_v in (
            (vf[0], vf[1], vf[2], vf[3]),
            (vb[3], vb[2], vb[1], vb[0]),
            (vb[0], vb[1], vf[1], vf[0]),
            (vb[1], vb[2], vf[2], vf[1]),
            (vb[2], vb[3], vf[3], vf[2]),
            (vb[3], vb[0], vf[0], vf[3]),
        ):
            try:
                f = bm.faces.new(face_v)
                f.material_index = mat_idx
            except ValueError:
                pass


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

    slope_len = math.hypot(hw + 0.85, peak_h)
    slope_ang = math.atan2(peak_h, hw)
    for side in (-1.0, 1.0):
        lx = side * hw * 0.5
        lz = peak_h * 0.5 + 0.35
        wx = cx + lx * cr
        wy = cy + lx * sr
        _bm_box(bm, slope_len, depth + 0.85, 0.65, wx, wy, z0 + lz, rot_z=rot_z, rot_y=side * slope_ang, mat_idx=trim_mat)
    _bm_box(bm, 1.75, 1.45, 1.15, cx, cy, z0 + peak_h + 0.95, rot_z=rot_z, mat_idx=trim_mat)
    # Sculpted apostle statue silhouette crowning the pediment apex
    _bm_box(bm, 0.85, 0.72, 2.75, cx, cy, z0 + peak_h + 2.85, rot_z=rot_z, mat_idx=trim_mat)


def _bm_add_two_storey_bay_wall(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float],
    p1: tuple[float, float],
    outward_sign: float,
    n_bays: int,
    wall_mat: int,
    trim_mat: int,
    dark_mat: int,
    glass_mat: int,
    has_upper_windows: bool = False,
) -> None:
    """Apply rich close-range (20-60 m) Wren St Paul's exterior architectural articulation along p0 -> p1:
    - Stepped rusticated basement plinth with recessed crypt-level windows
    - Horizontal channelled ashlar rustication courses across both lower & upper wall bays
    - Paired classical pilasters with Attic bases, vertical flutes/panels, and multi-tier capitals
    - Deeply recessed round-headed lower windows with stone archivolts, keystones, mullion/transom
      grids, console-bracket sills, and carved Grinling Gibbons festoon swags & spandrel tablets
    - Deeply recessed upper Baroque aedicules with miniature flanking pilasters, arched niche heads,
      alternating triangular & curved segmental pediments, and carved apron festoons
    - Heavy modillion/dentil mid string-course & main cornices + pierced stone balustrade with urns."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    flen = math.hypot(dx, dy)
    if flen < 2.0 or n_bays < 1:
        return
    tx, ty = dx / flen, dy / flen
    nx, ny = (ty * outward_sign, -tx * outward_sign)
    rot_z = math.atan2(ty, tx)
    mid_x, mid_y = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    bay_w = flen / n_bays

    # 1. Stepped rusticated basement podium (z = 0..3.25 m) with moulded coping ledge
    _bm_box(bm, flen + 0.65, 1.05, 1.15, mid_x + nx * 0.34, mid_y + ny * 0.34, 0.575, rot_z=rot_z, mat_idx=dark_mat)
    _bm_box(bm, flen + 0.50, 0.85, 1.85, mid_x + nx * 0.25, mid_y + ny * 0.25, 2.05, rot_z=rot_z, mat_idx=wall_mat)
    _bm_box(bm, flen + 0.68, 1.12, 0.34, mid_x + nx * 0.36, mid_y + ny * 0.36, 3.12, rot_z=rot_z, mat_idx=trim_mat)

    # 2. Horizontal channelled ashlar rustication courses across lower & upper wall faces!
    # Gives close-range stonework unmistakable 3D raking-light coursing!
    for rz in (4.1, 5.2, 6.3, 7.4, 8.5, 9.6, 10.7, 11.8, 12.9, 14.0, 15.1):
        _bm_box(bm, flen + 0.08, 0.22, 0.84, mid_x + nx * 0.08, mid_y + ny * 0.08, rz, rot_z=rot_z, mat_idx=wall_mat)
    for rz in (18.4, 19.6, 20.8, 22.0, 23.2, 24.4, 25.6, 26.8, 28.0, 29.2):
        _bm_box(bm, flen + 0.08, 0.20, 0.92, mid_x + nx * 0.07, mid_y + ny * 0.07, rz, rot_z=rot_z, mat_idx=wall_mat)

    # 3. Continuous classical entablatures (architrave + frieze + overhanging cornice + modillion dentils!)
    # Mid string-course entablature (z = 16.0..17.65 m)
    _bm_box(bm, flen + 0.50, 0.96, 0.45, mid_x + nx * 0.34, mid_y + ny * 0.34, 16.22, rot_z=rot_z, mat_idx=trim_mat)
    _bm_box(bm, flen + 0.42, 0.82, 0.62, mid_x + nx * 0.28, mid_y + ny * 0.28, 16.75, rot_z=rot_z, mat_idx=wall_mat)
    _bm_box(bm, flen + 0.78, 1.38, 0.55, mid_x + nx * 0.54, mid_y + ny * 0.54, 17.34, rot_z=rot_z, mat_idx=trim_mat)

    # Heavy overhanging main entablature & cornice (z = 29.9..32.1 m)
    _bm_box(bm, flen + 0.60, 1.12, 0.56, mid_x + nx * 0.40, mid_y + ny * 0.40, 30.18, rot_z=rot_z, mat_idx=trim_mat)
    _bm_box(bm, flen + 0.52, 0.96, 0.76, mid_x + nx * 0.34, mid_y + ny * 0.34, 30.84, rot_z=rot_z, mat_idx=wall_mat)
    _bm_box(bm, flen + 1.05, 1.85, 0.78, mid_x + nx * 0.76, mid_y + ny * 0.76, 31.62, rot_z=rot_z, mat_idx=trim_mat)

    # Rhythmic carved modillion brackets tucked under BOTH cornices (catches crisp dark underside shadows!)
    n_mod = max(4, int(flen / 0.95))
    for mi in range(n_mod):
        s = 0.45 + (flen - 0.90) * (mi / max(1, n_mod - 1))
        mx = p0[0] + tx * s
        my = p0[1] + ty * s
        _bm_box(bm, 0.26, 0.54, 0.24, mx + nx * 0.62, my + ny * 0.62, 17.02, rot_z=rot_z, mat_idx=trim_mat)
        _bm_box(bm, 0.32, 0.76, 0.34, mx + nx * 0.78, my + ny * 0.78, 31.14, rot_z=rot_z, mat_idx=trim_mat)

    # Pierced roof balustrade top rail & base plinth (z = 32.0..34.0 m)
    _bm_box(bm, flen + 0.3, 0.58, 0.36, mid_x + nx * 0.14, mid_y + ny * 0.14, 33.86, rot_z=rot_z, mat_idx=trim_mat)
    _bm_box(bm, flen + 0.3, 0.64, 0.38, mid_x + nx * 0.14, mid_y + ny * 0.14, 32.16, rot_z=rot_z, mat_idx=trim_mat)

    # 4. Paired vertical pilasters with Attic bases, vertical shadow panels & flared multi-tier capitals!
    for bi in range(n_bays + 1):
        s = bi * bay_w
        bx = p0[0] + tx * s
        by = p0[1] + ty * s
        _bm_box(bm, 1.60, 0.88, 2.25, bx + nx * 0.16, by + ny * 0.16, 33.15, rot_z=rot_z, mat_idx=trim_mat)
        if bi % 2 == 0:
            _bm_add_urn(bm, bx + nx * 0.16, by + ny * 0.16, 34.25, scale=0.72, mat_idx=trim_mat)

        offsets = (-0.60, 0.60) if (0 < bi < n_bays) else ((0.48,) if bi == 0 else (-0.48,))
        for off in offsets:
            px = bx + tx * off + nx * 0.42
            py = by + ty * off + ny * 0.42
            # Lower Corinthian pilaster: stepped Attic base + shaft + recessed panel/flute + 2-tier capital
            _bm_box(bm, 1.10, 0.92, 0.68, px, py, 3.60, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 0.86, 0.76, 11.4, px, py, 9.55, rot_z=rot_z, mat_idx=trim_mat)
            # Recessed subtle vertical shadow groove down pilaster center
            _bm_box(bm, 0.24, 0.14, 10.6, px + nx * 0.34, py + ny * 0.34, 9.55, rot_z=rot_z, mat_idx=wall_mat)
            _bm_box(bm, 1.06, 0.94, 0.62, px, py, 15.32, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 1.20, 1.06, 0.42, px, py, 15.82, rot_z=rot_z, mat_idx=trim_mat)

            # Upper Composite pilaster: Attic base + shaft + 2-tier capital
            _bm_box(bm, 1.04, 0.88, 0.62, px, py, 17.92, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 0.82, 0.74, 10.8, px, py, 23.62, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 0.22, 0.14, 10.0, px + nx * 0.33, py + ny * 0.33, 23.62, rot_z=rot_z, mat_idx=wall_mat)
            _bm_box(bm, 1.02, 0.92, 0.62, px, py, 29.18, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 1.16, 1.04, 0.42, px, py, 29.68, rot_z=rot_z, mat_idx=trim_mat)

    # 5. Per-bay close-range architectural jewels (crypt window, deep arched window + festoon, upper Baroque aedicule!)
    for bi in range(n_bays):
        s = (bi + 0.5) * bay_w
        bx = p0[0] + tx * s
        by = p0[1] + ty * s
        win_w = min(2.75, bay_w * 0.43)

        # 5a. Recessed crypt-level arched basement window (z = 1.65 m)
        _bm_box(bm, win_w * 0.76, 0.42, 1.25, bx + nx * 0.44, by + ny * 0.44, 1.85, rot_z=rot_z, mat_idx=trim_mat)
        _bm_box(bm, win_w * 0.58, 0.48, 0.92, bx + nx * 0.48, by + ny * 0.48, 1.82, rot_z=rot_z, mat_idx=dark_mat)

        # 5b. Deeply recessed round-headed lower window (z = 5.9..13.2 m) with projecting jambs, archivolt & mullions!
        # Recessed dark glass plane sits well behind projecting stone jambs (0.50 m reveal!)
        _bm_box(bm, win_w + 0.18, 0.24, 6.4, bx + nx * 0.14, by + ny * 0.14, 9.35, rot_z=rot_z, mat_idx=glass_mat)
        # Projecting side stone jambs (left & right of window) creating deep real cast shadows!
        for jside in (-1.0, 1.0):
            jx = bx + tx * (jside * (win_w * 0.5 + 0.28)) + nx * 0.34
            jy = by + ty * (jside * (win_w * 0.5 + 0.28)) + ny * 0.34
            _bm_box(bm, 0.56, 0.58, 5.7, jx, jy, 8.85, rot_z=rot_z, mat_idx=trim_mat)
        # Moulded semi-circular stone archivolt & carved keystone crowning the window (z_spring = 11.65 m)
        _bm_add_arch_surround(
            bm, bx, by, z_spring=11.65, radius=win_w * 0.5 + 0.04,
            tx=tx, ty=ty, nx=nx, ny=ny, rot_z=rot_z, depth=0.46, thickness=0.44, mat_idx=trim_mat,
        )
        # Fine architectural stone/iron window mullions & transoms (2 vertical, 3 horizontal)
        for mu in (-0.28, 0.28):
            _bm_box(bm, 0.09, 0.18, 6.0, bx + tx * (mu * win_w) + nx * 0.24, by + ty * (mu * win_w) + ny * 0.24, 9.25, rot_z=rot_z, mat_idx=trim_mat)
        for mz in (7.4, 9.4, 11.4):
            _bm_box(bm, win_w, 0.18, 0.09, bx + nx * 0.24, by + ny * 0.24, mz, rot_z=rot_z, mat_idx=trim_mat)
        # Projecting window sill supported on paired carved console brackets + Gibbons floral festoon underneath!
        _bm_box(bm, win_w + 1.25, 0.86, 0.38, bx + nx * 0.46, by + ny * 0.46, 5.88, rot_z=rot_z, mat_idx=trim_mat)
        for jside in (-1.0, 1.0):
            _bm_box(bm, 0.34, 0.68, 0.72, bx + tx * (jside * (win_w * 0.44)) + nx * 0.42, by + ty * (jside * (win_w * 0.44)) + ny * 0.42, 5.36, rot_z=rot_z, mat_idx=trim_mat)
        _bm_add_festoon_swag(bm, bx, by, 5.05, tx, ty, nx, ny, rot_z, span_w=win_w * 0.82, sag=0.42, mat_idx=trim_mat)
        # Carved relief tablet / spandrel swag nestled above the window arch under the string course!
        _bm_box(bm, win_w + 0.55, 0.32, 1.05, bx + nx * 0.28, by + ny * 0.28, 14.75, rot_z=rot_z, mat_idx=trim_mat)
        _bm_add_festoon_swag(bm, bx, by, 14.95, tx, ty, nx, ny, rot_z, span_w=win_w * 0.78, sag=0.34, mat_idx=trim_mat)

        # 5c. Upper Wren Baroque Aedicule Niche (z = 19.6..28.8 m) with flanking mini-pilasters & alternating pediments!
        niche_w = win_w * 0.92
        # Deeply recessed shadow cavity (dark stone or upper transept glass)
        _bm_box(bm, niche_w, 0.24, 5.8, bx + nx * 0.14, by + ny * 0.14, 23.6, rot_z=rot_z, mat_idx=glass_mat if has_upper_windows else dark_mat)
        # Miniature flanking Ionic aedicule pilasters framing the niche (projecting 0.56 m!)
        for jside in (-1.0, 1.0):
            jx = bx + tx * (jside * (niche_w * 0.5 + 0.30)) + nx * 0.38
            jy = by + ty * (jside * (niche_w * 0.5 + 0.30)) + ny * 0.38
            _bm_box(bm, 0.54, 0.62, 6.2, jx, jy, 23.6, rot_z=rot_z, mat_idx=trim_mat)
            _bm_box(bm, 0.68, 0.74, 0.46, jx, jy, 26.65, rot_z=rot_z, mat_idx=trim_mat)
        # Semi-circular arched niche head inside the aedicule
        _bm_add_arch_surround(
            bm, bx, by, z_spring=25.35, radius=niche_w * 0.46,
            tx=tx, ty=ty, nx=nx, ny=ny, rot_z=rot_z, depth=0.38, thickness=0.32, mat_idx=trim_mat, n_voussoirs=7,
        )
        # Projecting aedicule sill + carved Gibbons festoon swag below the niche!
        _bm_box(bm, niche_w + 1.30, 0.84, 0.38, bx + nx * 0.46, by + ny * 0.46, 20.38, rot_z=rot_z, mat_idx=trim_mat)
        _bm_add_festoon_swag(bm, bx, by, 19.55, tx, ty, nx, ny, rot_z, span_w=niche_w * 0.86, sag=0.40, mat_idx=trim_mat)
        # Heavy projecting aedicule cornice + alternating Triangular (even bay) / Curved Segmental (odd bay) Pediment!
        _bm_box(bm, niche_w + 1.55, 1.02, 0.48, bx + nx * 0.56, by + ny * 0.56, 27.08, rot_z=rot_z, mat_idx=trim_mat)
        if bi % 2 == 0:
            # Bold triangular pediment
            _bm_box(bm, (niche_w + 1.3) * 0.56, 0.94, 0.38, bx - tx * (niche_w * 0.28) + nx * 0.54, by - ty * (niche_w * 0.28) + ny * 0.54, 27.78, rot_z=rot_z, rot_y=math.radians(-26.0), mat_idx=trim_mat)
            _bm_box(bm, (niche_w + 1.3) * 0.56, 0.94, 0.38, bx + tx * (niche_w * 0.28) + nx * 0.54, by + ty * (niche_w * 0.28) + ny * 0.54, 27.78, rot_z=rot_z, rot_y=math.radians(26.0), mat_idx=trim_mat)
        else:
            # Graceful shallow segmental Baroque pediment springing cleanly from the horizontal cornice ends
            _bm_add_arch_surround(
                bm, bx, by, z_spring=26.00, radius=niche_w * 0.89,
                tx=tx, ty=ty, nx=nx, ny=ny, rot_z=rot_z, depth=0.78, thickness=0.38, mat_idx=trim_mat,
                n_voussoirs=7, ang_start=0.20 * math.pi, ang_end=0.80 * math.pi, with_keystone=False,
            )

        # 5d. Pierced balusters across this bay
        n_bal = max(3, int(bay_w / 1.10))
        for ki in range(n_bal):
            u = -0.34 + 0.68 * (ki / max(1, n_bal - 1))
            _bm_box(bm, 0.24, 0.30, 1.38, bx + tx * (u * bay_w) + nx * 0.14, by + ty * (u * bay_w) + ny * 0.14, 33.0, rot_z=rot_z, mat_idx=trim_mat)


def _build_cathedral_body_mesh(mats: MaterialPalette, coll: bpy.types.Collection) -> bpy.types.Object:
    """Build St Paul's cruciform two-storey Portland body, East Apse, North/South Transept porticoes,
    and West Front two-storey Corinthian portico & grand pediment (in cathedral local frame)."""
    bm = bmesh.new()
    # Slots: 0=stpauls_portland_wall, 1=stpauls_portland_trim, 2=portland_dark, 3=dark_glass, 4=lead_dome, 5=roof_slate
    W, C, D, G, L, S = 0, 1, 2, 3, 4, 5

    # 1. Core cruciform masonry volumes (z = 0..32.0 m)
    _bm_box(bm, 133.0, 35.0, 32.0, -3.5, 0.0, 16.0, mat_idx=W)
    _bm_box(bm, 35.0, 72.0, 32.0, 0.0, 0.0, 16.0, mat_idx=W)

    # Four diagonal crossing bastions articulated on their outer diagonal faces!
    for su in (-1.0, 1.0):
        for sv in (-1.0, 1.0):
            _bm_box(bm, 11.4, 11.4, 32.0, su * 18.6, sv * 18.6, 16.0, rot_z=math.radians(45.0), mat_idx=W)
            fc_u, fc_v = su * 22.63, sv * 22.63
            tu_b, tv_b = sv * 0.7071, -su * 0.7071
            bp0 = (fc_u - tu_b * 5.6, fc_v - tv_b * 5.6)
            bp1 = (fc_u + tu_b * 5.6, fc_v + tv_b * 5.6)
            _bm_add_two_storey_bay_wall(bm, bp0, bp1, outward_sign=-1.0, n_bays=1, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
            _bm_lathe(bm, su * 19.2, sv * 19.2, [(32.0, 3.1), (35.0, 2.95), (35.3, 3.25), (35.6, 2.6)], segs=12, mat_idx=C)
            _bm_lathe(bm, su * 19.2, sv * 19.2, [(35.6, 2.55), (36.9, 1.85), (37.8, 0.2)], segs=12, mat_idx=L)

    # Widened West Front wings flanking the twin towers
    _bm_box(bm, 13.6, 54.4, 32.2, -72.6, 0.0, 16.1, mat_idx=W)

    # Pitched lead cathedral roofs behind the upper screen balustrades
    for lx, ly, sx, sy in (
        (-44.0, 0.0, 52.0, 21.0),
        (40.0, 0.0, 46.0, 21.0),
        (0.0, 26.0, 21.0, 22.0),
        (0.0, -26.0, 21.0, 22.0),
    ):
        _bm_box(bm, sx, sy, 2.8, lx, ly, 33.0, mat_idx=L)
        _bm_box(bm, sx - 2.0, sy * 0.65, 2.4, lx, ly, 34.8, mat_idx=L)

    # 2. Close-range two-storey Wren articulation on every flank
    _bm_add_two_storey_bay_wall(bm, (22.5, 17.5), (62.5, 17.5), outward_sign=-1.0, n_bays=6, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (62.5, -17.5), (22.5, -17.5), outward_sign=-1.0, n_bays=6, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-66.0, 17.5), (-22.5, 17.5), outward_sign=-1.0, n_bays=6, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-22.5, -17.5), (-66.0, -17.5), outward_sign=-1.0, n_bays=6, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (17.5, 36.0), (17.5, 22.0), outward_sign=-1.0, n_bays=2, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-17.5, 22.0), (-17.5, 36.0), outward_sign=-1.0, n_bays=2, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (17.5, -22.0), (17.5, -36.0), outward_sign=-1.0, n_bays=2, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-17.5, -36.0), (-17.5, -22.0), outward_sign=-1.0, n_bays=2, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-17.5, 36.0), (17.5, 36.0), outward_sign=-1.0, n_bays=5, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G, has_upper_windows=True)
    _bm_add_two_storey_bay_wall(bm, (17.5, -36.0), (-17.5, -36.0), outward_sign=-1.0, n_bays=5, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G, has_upper_windows=True)
    _bm_add_two_storey_bay_wall(bm, (62.8, 17.5), (62.8, 9.2), outward_sign=-1.0, n_bays=1, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (62.8, -9.2), (62.8, -17.5), outward_sign=-1.0, n_bays=1, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)

    # 3. Semi-Circular Projecting EAST APSE (u = +61.2..+70.4, r = 9.2 m) with rustication, deep arched windows & balustrade!
    apse_u = 61.2
    _bm_lathe(
        bm, apse_u, 0.0,
        [(0.0, 9.75), (3.0, 9.75), (3.1, 9.2), (16.0, 9.2), (16.2, 10.05), (17.4, 10.05), (17.5, 9.2), (30.1, 9.2), (30.5, 10.35), (31.9, 10.60), (32.0, 9.5)],
        segs=24, mat_idx=W, ang0=-0.5 * math.pi, ang1=0.5 * math.pi,
    )
    # Horizontal rustication bands around the curved East Apse
    for rz in (4.2, 5.4, 6.6, 7.8, 9.0, 10.2, 11.4, 12.6, 13.8, 15.0, 18.6, 20.0, 21.4, 22.8, 24.2, 25.6, 27.0, 28.4):
        _bm_lathe(bm, apse_u, 0.0, [(rz - 0.42, 9.32), (rz + 0.42, 9.32)], segs=24, mat_idx=W, ang0=-0.5 * math.pi, ang1=0.5 * math.pi, cap_bottom=False, cap_top=False)
    # Curved pierced stone roof balustrade crowning the East Apse
    _bm_lathe(bm, apse_u, 0.0, [(32.0, 9.65), (32.35, 9.65), (32.35, 9.25), (32.0, 9.25)], segs=24, mat_idx=C, ang0=-0.5 * math.pi, ang1=0.5 * math.pi)
    _bm_lathe(bm, apse_u, 0.0, [(33.65, 9.65), (34.00, 9.65), (34.00, 9.25), (33.65, 9.25)], segs=24, mat_idx=C, ang0=-0.5 * math.pi, ang1=0.5 * math.pi)
    for bi in range(13):
        ang = -0.46 * math.pi + bi * (0.92 * math.pi / 12.0)
        ca, sa = math.cos(ang), math.sin(ang)
        _bm_box(bm, 0.34, 0.30, 1.40, apse_u + 9.45 * ca, 9.45 * sa, 33.0, rot_z=ang, mat_idx=C)
    # Ribbed lead half-dome crowning the East Apse
    _bm_lathe(
        bm, apse_u, 0.0,
        [(32.2, 9.1), (34.4, 7.6), (36.0, 4.8), (37.2, 0.3)],
        segs=18, mat_idx=L, ang0=-0.5 * math.pi, ang1=0.5 * math.pi,
    )
    for ai in range(4):
        ang = -0.44 * math.pi + ai * (0.88 * math.pi / 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        for da in (-0.045, 0.045):
            pa = ang + da
            pc, ps = math.cos(pa), math.sin(pa)
            _bm_box(bm, 0.95, 0.72, 13.0, apse_u + 9.48 * pc, 9.48 * ps, 9.5, rot_z=pa, mat_idx=C)
            _bm_box(bm, 0.92, 0.70, 12.8, apse_u + 9.48 * pc, 9.48 * ps, 23.8, rot_z=pa, mat_idx=C)
        _bm_box(bm, 0.95, 1.45, 2.25, apse_u + 9.45 * ca, 9.45 * sa, 33.15, rot_z=ang, mat_idx=C)
        _bm_add_urn(bm, apse_u + 9.45 * ca, 9.45 * sa, 34.25, scale=0.68, mat_idx=C)
        if ai < 3:
            ang_w = ang + (0.88 * math.pi / 6.0)
            cw, sw = math.cos(ang_w), math.sin(ang_w)
            for wz in (9.6, 23.6):
                _bm_box(bm, 0.65, 3.15, 7.3, apse_u + 9.26 * cw, 9.26 * sw, wz, rot_z=ang_w, mat_idx=C)
                _bm_box(bm, 0.72, 2.25, 6.0, apse_u + 9.30 * cw, 9.30 * sw, wz, rot_z=ang_w, mat_idx=G)
                # Window mullion cross
                _bm_box(bm, 0.78, 0.12, 6.0, apse_u + 9.34 * cw, 9.34 * sw, wz, rot_z=ang_w, mat_idx=C)
                _bm_box(bm, 0.78, 2.25, 0.12, apse_u + 9.34 * cw, 9.34 * sw, wz, rot_z=ang_w, mat_idx=C)
                _bm_box(bm, 0.98, 3.55, 0.42, apse_u + 9.46 * cw, 9.46 * sw, wz - 3.68, rot_z=ang_w, mat_idx=C)
                _bm_box(bm, 1.06, 3.55, 0.56, apse_u + 9.48 * cw, 9.48 * sw, wz + 3.74, rot_z=ang_w, mat_idx=C)

    # 4. NORTH & SOUTH TRANSEPT PEDIMENTS + ICONIC SEMI-CIRCULAR CORINTHIAN PORTICOES!
    for side in (1.0, -1.0):
        _bm_add_pediment(
            bm, 0.0, side * 35.4, 31.6, width=29.0, depth=2.6, peak_h=7.4,
            rot_z=(math.pi if side > 0 else 0.0), wall_mat=W, trim_mat=C,
        )
        ang0 = 0.0 if side > 0 else math.pi
        ang1 = math.pi if side > 0 else 2.0 * math.pi
        for st in range(5):
            r_st = 9.4 - st * 0.42
            _bm_lathe(bm, 0.0, side * 35.8, [(st * 0.56, r_st), ((st + 1) * 0.56, r_st)], segs=18, mat_idx=C, ang0=ang0, ang1=ang1)
        for ci in range(6):
            ang = ang0 + (ang1 - ang0) * (ci + 0.5) / 6.0
            _bm_add_column(bm, 7.2 * math.cos(ang), side * 35.8 + 7.2 * math.sin(ang), 2.8, 13.0, 0.52, mat_idx=C, segs=12)
        _bm_lathe(
            bm, 0.0, side * 35.8,
            [(15.8, 7.8), (17.2, 8.15), (17.6, 8.45), (17.8, 7.8), (19.1, 7.8)],
            segs=18, mat_idx=C, ang0=ang0, ang1=ang1,
        )
        _bm_lathe(
            bm, 0.0, side * 35.8,
            [(18.6, 7.4), (20.4, 6.2), (21.9, 3.8), (22.8, 0.2)],
            segs=16, mat_idx=L, ang0=ang0, ang1=ang1,
        )

    # 5. WEST FRONT TWO-STOREY PAIRED CORINTHIAN PORTICO, FLANKING TOWER BASES & GRAND PEDIMENT
    _bm_add_two_storey_bay_wall(bm, (-79.4, -27.2), (-79.4, -15.5), outward_sign=-1.0, n_bays=1, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_add_two_storey_bay_wall(bm, (-79.4, 15.5), (-79.4, 27.2), outward_sign=-1.0, n_bays=1, wall_mat=W, trim_mat=C, dark_mat=D, glass_mat=G)
    _bm_box(bm, 0.85, 7.2, 10.5, -79.2, 0.0, 8.2, mat_idx=D)
    for dv in (-8.0, 8.0):
        _bm_box(bm, 0.75, 3.6, 7.6, -79.2, dv, 7.2, mat_idx=D)
    _bm_box(bm, 0.85, 6.4, 8.8, -79.2, 0.0, 23.8, mat_idx=G)

    for st in range(6):
        _bm_box(bm, 7.5 - st * 0.85, 34.0, 0.50, -83.5 + st * 0.42, 0.0, 0.25 + st * 0.50, mat_idx=C)
    for v_pair in (-13.5, -8.1, -2.7, 2.7, 8.1, 13.5):
        _bm_add_column(bm, -82.4, v_pair - 0.82, 3.0, 13.2, 0.52, mat_idx=C, segs=12)
        _bm_add_column(bm, -82.4, v_pair + 0.82, 3.0, 13.2, 0.52, mat_idx=C, segs=12)
    _bm_box(bm, 6.8, 32.5, 1.65, -80.8, 0.0, 16.95, mat_idx=C)
    for v_pair in (-10.8, -3.6, 3.6, 10.8):
        _bm_add_column(bm, -82.0, v_pair - 0.80, 17.8, 12.4, 0.48, mat_idx=C, segs=12)
        _bm_add_column(bm, -82.0, v_pair + 0.80, 17.8, 12.4, 0.48, mat_idx=C, segs=12)
    _bm_box(bm, 7.2, 33.5, 1.95, -80.8, 0.0, 31.1, mat_idx=C)
    _bm_add_pediment(
        bm, -81.8, 0.0, 32.0, width=32.0, depth=3.2, peak_h=7.8,
        rot_z=-0.5 * math.pi, wall_mat=W, trim_mat=C,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_CathedralBody")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.stpauls_portland_wall, mats.stpauls_portland_trim, mats.portland_dark, mats.cathedral_glass, mats.lead_dome, mats.roof_slate):
        mesh.materials.append(m)
    obj = bpy.data.objects.new("StPauls_CathedralBody", mesh)
    obj.location = (STPAULS_DOME_XY[0], STPAULS_DOME_XY[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(STPAULS_AXIS_DEG))
    link_obj(obj, coll)
    return obj


def _build_dome_and_lantern_mesh(mats: MaterialPalette, coll: bpy.types.Collection) -> bpy.types.Object:
    """Build St Paul's iconic 111.3 m Dome: stepped plinth, 32-column peristyle drum colonnade with
    8 alternating masonry niche piers, dentilled cornice, Stone Gallery balustrade, pilastered Attic
    drum, tall ribbed lead dome (32 standing-seam ribs), Golden Gallery, 16-column lantern & Ball+Cross."""
    bm = bmesh.new()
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
    _bm_lathe(bm, 0.0, 0.0, [(41.5, 17.5), (53.8, 17.5)], segs=48, mat_idx=W, cap_bottom=False, cap_top=False)
    for i in range(32):
        if i % 4 == 0:
            continue
        ang = (i + 0.5) * (2.0 * math.pi / 32.0)
        ca, sa = math.cos(ang), math.sin(ang)
        _bm_box(bm, 0.55, 2.25, 7.6, 17.55 * ca, 17.55 * sa, 47.4, rot_z=ang, mat_idx=C)
        _bm_box(bm, 0.65, 1.65, 6.5, 17.60 * ca, 17.60 * sa, 47.3, rot_z=ang, mat_idx=G)

    for i in range(32):
        ang = i * (2.0 * math.pi / 32.0)
        _bm_add_column(bm, 20.6 * math.cos(ang), 20.6 * math.sin(ang), 41.5, 12.0, 0.58, mat_idx=C, segs=12)
        if i % 4 == 0:
            ang_mid = (i + 0.5) * (2.0 * math.pi / 32.0)
            cm, sm = math.cos(ang_mid), math.sin(ang_mid)
            _bm_box(bm, 3.6, 3.35, 12.0, 19.2 * cm, 19.2 * sm, 47.5, rot_z=ang_mid, mat_idx=W)
            _bm_box(bm, 0.55, 1.55, 6.2, 20.92 * cm, 20.92 * sm, 47.4, rot_z=ang_mid, mat_idx=D)
            _bm_box(bm, 0.72, 2.15, 0.55, 20.98 * cm, 20.98 * sm, 50.85, rot_z=ang_mid, mat_idx=C)

    # Circular Overhanging Peristyle Entablature & Cornice + radial modillion dentils!
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (53.5, 17.5),
            (53.5, 21.35),
            (54.2, 21.25),
            (54.9, 21.65),
            (55.4, 22.35),
            (55.8, 22.40),
            (55.9, 21.55),
            (55.9, 17.4),
        ],
        segs=48, mat_idx=C,
    )
    for di in range(64):
        ang = 2.0 * math.pi * di / 64.0
        _bm_box(bm, 0.72, 0.34, 0.36, 21.85 * math.cos(ang), 21.85 * math.sin(ang), 55.12, rot_z=ang, mat_idx=C)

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

    # 3. Recessed Attic Drum Storey (z = 55.9..67.2 m, r = 17.45 m) with 32 pilasters & stone-framed clerestory windows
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
        _bm_box(bm, 0.45, 1.55, 3.8, 17.56 * cw, 17.56 * sw, 61.4, rot_z=ang_w, mat_idx=C)
        _bm_box(bm, 0.52, 0.96, 2.8, 17.60 * cw, 17.60 * sw, 61.4, rot_z=ang_w, mat_idx=D)

    # 4. THE GREAT RIBBED LEAD DOME (z = 67.2..90.0 m)
    z_dome0 = 67.2
    z_dome1 = 89.9
    n_lat = 18
    dome_profile: list[tuple[float, float]] = []
    for k in range(n_lat + 1):
        u = k / float(n_lat)
        theta = u * (0.44 * math.pi)
        r_val = 4.55 + (17.45 - 4.55) * (math.cos(theta) ** 0.86)
        z_val = z_dome0 + (z_dome1 - z_dome0) * (math.sin(theta) / math.sin(0.44 * math.pi)) ** 0.96
        dome_profile.append((z_val, r_val))
    _bm_lathe(bm, 0.0, 0.0, dome_profile, segs=64, mat_idx=L, smooth=True)

    # 32 crisp projecting vertical standing-seam lead ribs
    n_ribs = 32
    rib_half_w = 0.16
    rib_proj = 0.24
    for ri in range(n_ribs):
        ang = 2.0 * math.pi * ri / n_ribs
        ca, sa = math.cos(ang), math.sin(ang)
        tx, ty = -sa, ca
        rib_rings = []
        for z_val, r_val in dome_profile:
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

    for k_band in (4, 9, 14):
        zb, rb = dome_profile[k_band]
        _bm_lathe(bm, 0.0, 0.0, [(zb - 0.12, rb + 0.14), (zb + 0.12, rb + 0.14)], segs=48, mat_idx=L, cap_bottom=False, cap_top=False)

    # 5. GOLDEN GALLERY (z = 89.8..93.0 m, r = 5.45 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [(89.5, 4.55), (90.1, 4.95), (90.6, 5.55), (91.3, 5.60), (91.3, 4.30)],
        segs=32, mat_idx=C,
    )
    _bm_lathe(bm, 0.0, 0.0, [(92.55, 5.42), (92.85, 5.42), (92.85, 5.18), (92.55, 5.18)], segs=32, mat_idx=AU)
    for gi in range(24):
        ang = 2.0 * math.pi * gi / 24.0
        _bm_box(bm, 0.16, 0.16, 1.35, 5.30 * math.cos(ang), 5.30 * math.sin(ang), 91.95, rot_z=ang, mat_idx=AU)

    # 6. BAROQUE STONE LANTERN (z = 91.3..105.6 m)
    _bm_lathe(bm, 0.0, 0.0, [(91.3, 4.35), (94.8, 4.15), (95.1, 4.45), (95.2, 3.95)], segs=24, mat_idx=C)
    _bm_lathe(bm, 0.0, 0.0, [(95.1, 1.85), (101.8, 1.75)], segs=16, mat_idx=D)
    for li in range(8):
        base_ang = 2.0 * math.pi * li / 8.0
        for d_ang in (-0.11, 0.11):
            ang = base_ang + d_ang
            _bm_add_column(bm, 3.55 * math.cos(ang), 3.55 * math.sin(ang), 95.1, 6.7, 0.25, mat_idx=C, segs=10)
    _bm_lathe(
        bm, 0.0, 0.0,
        [(101.8, 3.85), (102.4, 4.45), (102.9, 4.55), (103.1, 3.65), (103.8, 3.15), (104.7, 2.25), (105.4, 1.15), (105.8, 0.65)],
        segs=24, mat_idx=C,
    )
    for ui in range(8):
        ang = 2.0 * math.pi * ui / 8.0
        _bm_add_urn(bm, 3.95 * math.cos(ang), 3.95 * math.sin(ang), 102.95, scale=0.45, mat_idx=C)

    # 7. GLEAMING GILDED BALL & CROSS (z = 105.7..111.3 m)
    _bm_lathe(
        bm, 0.0, 0.0,
        [(105.7, 0.58), (106.0, 0.36), (106.25, 0.72), (106.65, 0.96), (107.05, 0.96), (107.45, 0.72), (107.75, 0.28), (108.10, 0.22)],
        segs=18, mat_idx=AU,
    )
    _bm_box(bm, 0.34, 0.34, 3.35, 0.0, 0.0, 109.65, mat_idx=AU)
    _bm_box(bm, 0.34, 2.45, 0.36, 0.0, 0.0, 110.05, mat_idx=AU)
    _bm_box(bm, 0.42, 0.42, 0.42, 0.0, 0.0, 110.05, mat_idx=AU)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_DomeLantern")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.stpauls_portland_wall, mats.stpauls_portland_trim, mats.portland_dark, mats.cathedral_glass, mats.lead_dome, mats.gilded_gold):
        mesh.materials.append(m)
    obj = bpy.data.objects.new("StPauls_DomeLantern", mesh)
    obj.location = (STPAULS_DOME_XY[0], STPAULS_DOME_XY[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(STPAULS_AXIS_DEG))
    link_obj(obj, coll)
    return obj


def _build_west_towers_mesh(mats: MaterialPalette, coll: bpy.types.Collection) -> bpy.types.Object:
    """Build St Paul's Twin Baroque West Towers (NW Bell Tower & SW Clock Tower, z = 0..67.0 m)."""
    bm = bmesh.new()
    W, C, D, L, AU = 0, 1, 2, 3, 4

    for t_idx, (tu, tv) in enumerate(((-77.7, 20.4), (-77.5, -20.4))):
        _bm_box(bm, 11.8, 11.8, 2.2, tu, tv, 32.9, mat_idx=C)
        _bm_box(bm, 10.6, 10.6, 8.6, tu, tv, 38.0, mat_idx=W)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                _bm_box(bm, 2.35, 2.35, 8.8, tu + sx * 4.4, tv + sy * 4.4, 38.0, mat_idx=C)
        for face_ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            fc, fs = math.cos(face_ang), math.sin(face_ang)
            _bm_box(bm, 0.65, 3.4, 4.6, tu + 5.25 * fc, tv + 5.25 * fs, 38.0, rot_z=face_ang, mat_idx=D)
            if t_idx == 1:
                _bm_box(bm, 0.78, 3.6, 3.6, tu + 5.32 * fc, tv + 5.32 * fs, 38.0, rot_z=face_ang, mat_idx=AU)
                _bm_box(bm, 0.84, 3.0, 3.0, tu + 5.36 * fc, tv + 5.36 * fs, 38.0, rot_z=face_ang, mat_idx=D)

        _bm_box(bm, 12.2, 12.2, 1.35, tu, tv, 42.95, mat_idx=C)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                _bm_add_urn(bm, tu + sx * 4.85, tv + sy * 4.85, 43.6, scale=0.85, mat_idx=C)

        _bm_lathe(bm, tu, tv, [(43.6, 3.35), (53.8, 3.20)], segs=16, mat_idx=W)
        for ai in range(4):
            ang = ai * 0.5 * math.pi
            _bm_box(bm, 0.85, 2.6, 6.8, tu + 3.15 * math.cos(ang), tv + 3.15 * math.sin(ang), 48.6, rot_z=ang, mat_idx=D)

        for di in range(4):
            ang = math.radians(45.0 + di * 90.0)
            ca, sa = math.cos(ang), math.sin(ang)
            tx, ty = -sa, ca
            _bm_box(bm, 3.6, 3.4, 1.35, tu + 4.35 * ca, tv + 4.35 * sa, 44.25, rot_z=ang, mat_idx=C)
            _bm_box(bm, 4.2, 4.0, 1.65, tu + 4.45 * ca, tv + 4.45 * sa, 54.45, rot_z=ang, mat_idx=C)
            for off in (-0.95, 0.95):
                _bm_add_column(bm, tu + 4.65 * ca + off * tx, tv + 4.65 * sa + off * ty, 44.8, 9.0, 0.44, mat_idx=C, segs=10)
            _bm_add_urn(bm, tu + 4.85 * ca, tv + 4.85 * sa, 55.3, scale=0.72, mat_idx=C)

        _bm_lathe(bm, tu, tv, [(53.6, 4.55), (54.8, 4.95), (55.5, 5.05), (55.7, 4.15)], segs=24, mat_idx=C)
        _bm_lathe(bm, tu, tv, [(55.6, 3.45), (58.2, 3.35), (58.6, 3.75), (58.9, 3.35)], segs=20, mat_idx=C)
        _bm_lathe(bm, tu, tv, [(58.9, 3.25), (59.9, 3.05), (61.1, 2.25), (62.4, 1.28), (63.5, 0.72), (64.4, 0.42)], segs=20, mat_idx=L)
        for ri in range(8):
            ang = 2.0 * math.pi * ri / 8.0
            ca, sa = math.cos(ang), math.sin(ang)
            _bm_box(bm, 0.25, 0.26, 3.8, tu + 2.35 * ca, tv + 2.35 * sa, 60.8, rot_z=ang, rot_y=math.radians(26.0), mat_idx=C)
        _bm_lathe(bm, tu, tv, [(64.3, 0.44), (64.8, 0.34), (65.3, 0.66), (65.9, 0.62), (66.4, 0.32), (67.0, 0.06)], segs=12, mat_idx=AU)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_WestTowers")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.stpauls_portland_wall, mats.stpauls_portland_trim, mats.portland_dark, mats.lead_dome, mats.gilded_gold):
        mesh.materials.append(m)
    obj = bpy.data.objects.new("StPauls_WestTowers", mesh)
    obj.location = (STPAULS_DOME_XY[0], STPAULS_DOME_XY[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(STPAULS_AXIS_DEG))
    link_obj(obj, coll)

    rad = math.radians(STPAULS_AXIS_DEG)
    cr, sr = math.cos(rad), math.sin(rad)
    tu_sw, tv_sw = -77.5, -20.4
    for label, d_ang in (("W", math.pi), ("E", 0.0), ("S", -0.5 * math.pi)):
        lu = tu_sw + 5.82 * math.cos(d_ang)
        lv = tv_sw + 5.82 * math.sin(d_ang)
        wx = STPAULS_DOME_XY[0] + lu * cr - lv * sr
        wy = STPAULS_DOME_XY[1] + lu * sr + lv * cr
        add_uv_quad(
            f"StPauls_SWClock_{label}",
            width=3.2,
            height=3.2,
            loc=(wx, wy, 38.0),
            normal_xy=(math.cos(d_ang + rad), math.sin(d_ang + rad)),
            material=mats.stpauls_clock,
            collection=coll,
        )
    return obj


def _build_st_pauls_cross_monument(mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """Build the historic St Paul's Cross monument (1910, Reginald Blomfield & Bertram Mackennal)
    on its exact OSM site (-607.3, 99.3) in the NE churchyard lawn: octagonal stepped podium &
    balustrade, carved stone pedestal with bronze plaques, tall fluted Doric column & gilded St Paul statue."""
    bm = bmesh.new()
    # Slots: 0=stpauls_portland_trim, 1=stpauls_portland_wall, 2=bronze_patina, 3=gilded_gold, 4=portland_verdigris_plinth
    C, W, B, AU, VP = 0, 1, 2, 3, 4

    # 3-step octagonal stone podium (z = 0..0.95 m) + low stone octagonal balustrade (z = 0.95..1.85 m)
    _bm_lathe(bm, 0.0, 0.0, [(0.0, 3.45), (0.32, 3.45), (0.32, 3.05), (0.64, 3.05), (0.64, 2.65), (0.96, 2.65)], segs=8, mat_idx=W, smooth=False)
    for k in range(8):
        ang = 2.0 * math.pi * k / 8.0 + math.pi / 8.0
        ca, sa = math.cos(ang), math.sin(ang)
        _bm_box(bm, 0.42, 0.42, 0.95, 2.45 * ca, 2.45 * sa, 1.42, rot_z=ang, mat_idx=C)
        _bm_box(bm, 0.24, 1.65, 0.20, 2.38 * math.cos(ang + math.pi / 8.0), 2.38 * math.sin(ang + math.pi / 8.0), 1.80, rot_z=ang + math.pi / 8.0, mat_idx=C)

    # Carved octagonal main pedestal (z = 0.96..4.4 m) with bronze relief plaques & verdigris copper-runoff staining
    _bm_lathe(bm, 0.0, 0.0, [(0.96, 1.62), (1.45, 1.48), (3.85, 1.38), (4.15, 1.65), (4.45, 1.45)], segs=8, mat_idx=VP, smooth=False)
    for k in range(4):
        ang = 0.5 * math.pi * k
        _bm_box(bm, 0.14, 0.85, 1.45, 1.42 * math.cos(ang), 1.42 * math.sin(ang), 2.65, rot_z=ang, mat_idx=B)

    # Tall fluted classical Doric/Corinthian column shaft (z = 4.45..12.6 m)
    _bm_add_column(bm, 0.0, 0.0, 4.45, 8.15, 0.48, mat_idx=C, segs=20)
    for fi in range(12):
        fang = 2.0 * math.pi * fi / 12.0
        _bm_box(bm, 0.055, 0.065, 6.75, 0.45 * math.cos(fang), 0.45 * math.sin(fang), 8.55, rot_z=fang, mat_idx=W)

    # Flared carved Corinthian capital + bronze statue of St Paul preaching (z = 12.6..15.3 m)
    _bm_lathe(bm, 0.0, 0.0, [(12.45, 0.52), (12.75, 0.64), (12.95, 0.72), (13.12, 0.52), (13.28, 0.42)], segs=16, mat_idx=C)
    # Refined patinated bronze standing figure silhouette (historically Mackennal's weathered bronze St Paul)
    _bm_lathe(
        bm, 0.0, 0.0,
        [
            (13.28, 0.34), (13.48, 0.30), (13.85, 0.27), (14.20, 0.24),
            (14.52, 0.29), (14.72, 0.27), (14.82, 0.14), (14.92, 0.10),
            (15.06, 0.14), (15.20, 0.12), (15.28, 0.04),
        ],
        segs=14, mat_idx=B, smooth=True,
    )
    # Slender vertical pastoral cross held gracefully at St Paul's right side (muted gilded finial)
    _bm_lathe(bm, 0.24, 0.12, [(13.30, 0.025), (15.55, 0.020)], segs=8, mat_idx=B)
    _bm_box(bm, 0.045, 0.36, 0.045, 0.24, 0.12, 15.36, rot_z=0.35, mat_idx=AU)
    _bm_box(bm, 0.045, 0.045, 0.42, 0.24, 0.12, 15.46, rot_z=0.35, mat_idx=AU)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("StPauls_CrossMonument")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.stpauls_portland_trim, mats.stpauls_portland_wall, mats.bronze_patina, mats.gilded_gold, mats.portland_verdigris_plinth):
        mesh.materials.append(m)
    obj = bpy.data.objects.new("StPauls_CrossMonument", mesh)
    obj.location = (STPAULS_CROSS_XY[0], STPAULS_CROSS_XY[1], 0.0)
    link_obj(obj, coll)


# Outline of the bound-stone garden walkways inside St Paul's Churchyard (the lawns are cut out of it); the
# soundtrack also uses it to choose the footstep surface.
GARDEN_WALK_OUTLINE: tuple[tuple[float, float], ...] = (
    (-564.0, 114.0),
    (-550.0, 90.0),
    (-570.0, 62.0),
    (-618.0, 68.0),
    (-662.0, 92.0),
    (-666.0, 110.0),
    (-610.0, 115.0),
    (-568.0, 116.5),
)


def _build_real_churchyard_gardens_and_railings(osm: OsmData, mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """Build the authentic real-OSM St Paul's Churchyard gardens, curved stone kerbs, flower borders,
    warm bound-stone garden walkways, heritage black wrought-iron perimeter railings (way/1373331437)
    on a dressed Portland dwarf wall, and grand NE entrance stone gate piers at (-566.4, 114.2)."""
    # 1. Real OSM churchyard lawns & One New Change corner garden
    found_lawns = [g for g in osm.grass_polys if g["id"] in CHURCHYARD_LAWN_IDS]
    for g in found_lawns:
        wid = g["id"]
        poly: Polygon = g["polygon"]
        if poly.is_empty or poly.area < 10.0:
            continue
        # Low dressed Portland stone lawn kerb rim (z = 0..0.18 m)
        kerb_ring = poly.buffer(0.18, join_style=2).difference(poly.buffer(-0.18, join_style=2))
        if kerb_ring.geom_type == "Polygon" and kerb_ring.area > 1.0:
            extrude_polygon(f"Churchyard_Kerb_{wid}", kerb_ring, 0.0, 0.18, mats.stpauls_portland_trim, mats.stpauls_portland_trim, coll)
        # Lush summer green lawn slightly raised inside kerb (z = 0..0.12 m)
        extrude_polygon(f"Churchyard_Lawn_{wid}", poly, 0.0, 0.12, mats.churchyard_lawn, mats.churchyard_lawn, coll)
        # Warm pale dry-climate limestone gravel margin tucked around the inner rim of the NE meadow beds
        # (populated with dry summer-gold meadow grasses, creeping thyme & lavender in foliage.py!)
        if wid in (327242732, 1216264602, 1216264603, 1216264605):
            border_ring = poly.buffer(-0.20, join_style=2).difference(poly.buffer(-1.30, join_style=2))
            if border_ring.geom_type == "Polygon" and border_ring.area > 4.0:
                extrude_polygon(f"Churchyard_FlowerBorder_{wid}", border_ring, 0.10, 0.14, mats.churchyard_path, mats.churchyard_path, coll)

    # 2. Warm buff bound-stone garden walkway surface inside St Paul's Churchyard (distinguishes the
    # intimate churchyard paths from the outer York-stone City pavements!)
    garden_walk_poly = Polygon(GARDEN_WALK_OUTLINE)
    for g in found_lawns:
        garden_walk_poly = garden_walk_poly.difference(g["polygon"].buffer(0.16, join_style=2))
    if garden_walk_poly.geom_type == "Polygon" and not garden_walk_poly.is_empty:
        add_polygon_surface("Churchyard_GardenPaths", garden_walk_poly, z=0.008, material=mats.churchyard_path, collection=coll)
    elif garden_walk_poly.geom_type == "MultiPolygon":
        for idx, gp in enumerate(garden_walk_poly.geoms):
            if gp.area > 4.0:
                add_polygon_surface(f"Churchyard_GardenPaths_{idx}", gp, z=0.008, material=mats.churchyard_path, collection=coll)

    # 3. Real OSM heritage black wrought-iron St Paul's Churchyard perimeter railings (way/1373331437)
    # on a dressed Portland dwarf wall with grand carved stone gate piers flanking the NE Gate (-566.4, 114.2)!
    railing_item = next((b for b in osm.barrier_lines if b["id"] == CHURCHYARD_RAILING_ID), None)
    if railing_item is not None:
        line: LineString = railing_item["line"]
        coords = list(line.coords)
        bm = bmesh.new()
        # Slots: 0=stpauls_portland_trim (dwarf wall & gate piers), 1=dark_iron (ornate railings & open gates), 2=gilded_gold (spear tips)
        C, I, AU = 0, 1, 2
        gx, gy = NE_GATE_XY
        gate_half_gap = 5.40  # B2 FIX: generous 10.8 m open NE churchyard gate — keeps natural distance from camera!
        gate_piers_placed = False
        # Clip C camera walking polyline through NE gate into churchyard (skip any railing within 3.2 m!)
        cam_walk_c = LineString([
            (-557.5, 118.2), (-562.2, 116.0), (-566.4, 114.2),
            (-569.6, 109.6), (-573.2, 105.4), (-583.8, 105.2), (-594.8, 104.7),
        ])

        for si in range(len(coords) - 1):
            x0, y0 = coords[si]
            x1, y1 = coords[si + 1]
            dx, dy = x1 - x0, y1 - y0
            seg_len = math.hypot(dx, dy)
            if seg_len < 0.25:
                continue
            tx, ty = dx / seg_len, dy / seg_len
            rot_z = math.atan2(ty, tx)

            # Subdivide segment into 1.2 m bays so we can cleanly open the NE Gate around (-566.4, 114.2)
            n_sub = max(1, int(math.ceil(seg_len / 1.25)))
            sub_len = seg_len / n_sub
            for k in range(n_sub):
                mx = x0 + tx * ((k + 0.5) * sub_len)
                my = y0 + ty * ((k + 0.5) * sub_len)
                d_gate = math.hypot(mx - gx, my - gy)
                if d_gate < gate_half_gap or cam_walk_c.distance(Point(mx, my)) < 3.2:
                    if d_gate < gate_half_gap and not gate_piers_placed:
                        # Place two grand rusticated Portland stone gate piers well clear of the walking path!
                        gate_piers_placed = True
                        gtx, gty = -0.852, 0.524
                        g_rot = math.atan2(gty, gtx)
                        for side in (-1.0, 1.0):
                            px = gx + gtx * (side * (gate_half_gap + 0.45))
                            py = gy + gty * (side * (gate_half_gap + 0.45))
                            _bm_box(bm, 1.08, 1.08, 0.55, px, py, 0.275, rot_z=g_rot, mat_idx=C)
                            _bm_box(bm, 0.92, 0.92, 2.25, px, py, 1.65, rot_z=g_rot, mat_idx=C)
                            _bm_box(bm, 1.14, 1.14, 0.28, px, py, 2.88, rot_z=g_rot, mat_idx=C)
                            _bm_lathe(bm, px, py, [(3.02, 0.32), (3.18, 0.22), (3.42, 0.38), (3.64, 0.32), (3.82, 0.05)], segs=12, mat_idx=C)
                            # Open wrought-iron gate leaf swung flat outward along the railing line (never encroaching on path!)
                            gl_dir_x, gl_dir_y = side * gtx, side * gty
                            gate_ang = math.atan2(gl_dir_y, gl_dir_x)
                            gl_x = px + gl_dir_x * 1.15 - gty * 0.22
                            gl_y = py + gl_dir_y * 1.15 + gtx * 0.22
                            _bm_box(bm, 2.05, 0.06, 0.07, gl_x, gl_y, 2.05, rot_z=gate_ang, mat_idx=I)
                            _bm_box(bm, 2.05, 0.06, 0.07, gl_x, gl_y, 0.55, rot_z=gate_ang, mat_idx=I)
                            for gi in range(8):
                                s_g = 0.25 + gi * 0.24
                                _bm_box(bm, 0.032, 0.032, 1.75, px + gl_dir_x * s_g - gty * 0.22, py + gl_dir_y * s_g + gtx * 0.22, 1.38, rot_z=gate_ang, mat_idx=I)
                                _bm_box(bm, 0.055, 0.055, 0.14, px + gl_dir_x * s_g - gty * 0.22, py + gl_dir_y * s_g + gtx * 0.22, 2.30, rot_z=gate_ang, mat_idx=AU)
                    continue

                # Dressed Portland stone dwarf plinth wall (z = 0..0.56 m) + coping cap
                _bm_box(bm, sub_len + 0.05, 0.38, 0.48, mx, my, 0.24, rot_z=rot_z, mat_idx=C)
                _bm_box(bm, sub_len + 0.08, 0.46, 0.12, mx, my, 0.54, rot_z=rot_z, mat_idx=C)
                # Horizontal top, mid & bottom black cast-iron rails (z = 0.72..2.18 m)
                _bm_box(bm, sub_len + 0.04, 0.055, 0.055, mx, my, 0.74, rot_z=rot_z, mat_idx=I)
                _bm_box(bm, sub_len + 0.04, 0.055, 0.055, mx, my, 1.98, rot_z=rot_z, mat_idx=I)
                _bm_box(bm, sub_len + 0.04, 0.060, 0.060, mx, my, 2.16, rot_z=rot_z, mat_idx=I)
                # Sturdy iron standard post at start of every second bay
                if k % 2 == 0:
                    px = x0 + tx * (k * sub_len)
                    py = y0 + ty * (k * sub_len)
                    _bm_box(bm, 0.11, 0.11, 1.82, px, py, 1.48, rot_z=rot_z, mat_idx=I)
                    _bm_box(bm, 0.15, 0.15, 0.18, px, py, 2.44, rot_z=rot_z, mat_idx=AU)
                # Vertical spearhead railings spaced every ~0.24 m
                n_bars = max(3, int(round(sub_len / 0.24)))
                for bi in range(n_bars):
                    s_b = (k + (bi + 0.5) / n_bars) * sub_len
                    bx = x0 + tx * s_b
                    by = y0 + ty * s_b
                    _bm_box(bm, 0.028, 0.028, 1.66, bx, by, 1.42, rot_z=rot_z, mat_idx=I)
                    _bm_box(bm, 0.048, 0.048, 0.12, bx, by, 2.30, rot_z=rot_z, mat_idx=AU)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new("StPauls_ChurchyardRailings")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats.stpauls_portland_trim)
        mesh.materials.append(mats.dark_iron)
        mesh.materials.append(mats.gilded_gold)
        obj = bpy.data.objects.new("StPauls_ChurchyardRailings", mesh)
        link_obj(obj, coll)

    # 4. Historic St Paul's Cross monument at (-607.3, 99.3)
    _build_st_pauls_cross_monument(mats, coll)


def build_st_pauls(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build St Paul's Cathedral + real OSM St Paul's Churchyard gardens, railings & St Paul's Cross."""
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
    _build_real_churchyard_gardens_and_railings(osm, mats, coll)

    excluded = {bldg.osm_id, 1182244858}
    return excluded, [poly]
