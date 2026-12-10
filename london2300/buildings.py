"""Detailed 3D 2300 context buildings (deep window reveals, shading fins, shutters, cornices,
active shopfronts with awnings, balcony planters, roofline variety, and surviving heritage blocks)
plus slender 2300 eastern super-tall towers with exposed structural lattices and sky gardens.
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .geo import OsmBuilding, OsmData, is_above_ground
from .materials import MaterialPalette
from .scene_utils import extrude_polygon, get_collection, link_obj

HERITAGE_PORTLAND_NAMES = (
    "st. mary-le-bow",
    "st mary-le-bow",
    "st stephen walbrook",
    "st mary woolnoth",
    "st michael",
    "st peter",
    "st vedast",
    "st paul's chapterhouse",
    "st paul's cathedral school",
    "temple bar",
    "the banking hall",
)

# Interior retail sub-units inside One New Change (way/33083748) that would z-fight with the main mass
ONE_NEW_CHANGE_SUB_IDS = {320410522, 320406742, 320406741, 320410517}


def _is_heritage_portland(b: OsmBuilding) -> bool:
    low = b.name.lower()
    if any(k in low for k in HERITAGE_PORTLAND_NAMES):
        return True
    if b.tags.get("building") == "church":
        return True
    return False


def _bm_add_box(
    bm: bmesh.types.BMesh,
    sx: float,
    sy: float,
    sz: float,
    cx: float,
    cy: float,
    cz: float,
    rot_z: float = 0.0,
    rot_x: float = 0.0,
    mat_idx: int = 0,
) -> None:
    """Append an oriented box directly into an existing BMesh with material index `mat_idx` (O(1) time)."""
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    new_faces = set()
    for v in verts:
        lx, ly, lz = v.co.x * sx, v.co.y * sy, v.co.z * sz
        if rot_x != 0.0:
            ry = ly * crx - lz * srx
            rz = ly * srx + lz * crx
            ly, lz = ry, rz
        v.co.x = cx + lx * crz - ly * srz
        v.co.y = cy + lx * srz + ly * crz
        v.co.z = cz + lz
        for f in v.link_faces:
            new_faces.add(f)
    for f in new_faces:
        f.material_index = mat_idx


def _bm_add_strut(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    thickness: float,
    mat_idx: int = 0,
) -> None:
    """Append a 3D square-section structural beam from p0 to p1 into `bm`."""
    v0 = Vector(p0)
    v1 = Vector(p1)
    d = v1 - v0
    length = d.length
    if length < 1e-4:
        return
    z_axis = d / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(z_axis.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    x_axis = ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()

    ht = thickness * 0.5
    corners = ((-ht, -ht), (ht, -ht), (ht, ht), (-ht, ht))
    r0 = [bm.verts.new(v0 + x_axis * cx + y_axis * cy) for cx, cy in corners]
    r1 = [bm.verts.new(v1 + x_axis * cx + y_axis * cy) for cx, cy in corners]
    faces = [
        (r0[0], r0[1], r1[1], r1[0]),
        (r0[1], r0[2], r1[2], r1[1]),
        (r0[2], r0[3], r1[3], r1[2]),
        (r0[3], r0[0], r1[0], r1[3]),
        (r0[3], r0[2], r0[1], r0[0]),
        (r1[0], r1[1], r1[2], r1[3]),
    ]
    for fverts in faces:
        try:
            f = bm.faces.new(fverts)
            f.material_index = mat_idx
        except ValueError:
            pass


def _bm_extrude_poly(
    bm: bmesh.types.BMesh,
    poly: Polygon,
    z0: float,
    z1: float,
    wall_mat_idx: int,
    roof_mat_idx: int,
) -> None:
    """Extrude a Shapely polygon directly into `bm` with separate wall/roof material indices."""
    if poly.is_empty or z1 <= z0:
        return
    coords = [(float(x), float(y)) for x, y in poly.exterior.coords]
    if len(coords) >= 2 and math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) < 1e-5:
        coords.pop()
    if len(coords) < 3:
        return
    # Ensure CCW winding
    area2 = sum(coords[i][0] * coords[(i + 1) % len(coords)][1] - coords[(i + 1) % len(coords)][0] * coords[i][1] for i in range(len(coords)))
    if area2 < 0:
        coords.reverse()

    bot = [bm.verts.new((x, y, z0)) for x, y in coords]
    top = [bm.verts.new((x, y, z1)) for x, y in coords]
    n = len(coords)
    for i in range(n):
        j = (i + 1) % n
        try:
            f = bm.faces.new((bot[i], bot[j], top[j], top[i]))
            f.material_index = wall_mat_idx
        except ValueError:
            pass
    tris = tessellate_polygon([[Vector((x, y, 0.0)) for x, y in coords]])
    for i0, i1, i2 in tris:
        try:
            f = bm.faces.new((top[i0], top[i1], top[i2]))
            f.material_index = roof_mat_idx
        except ValueError:
            pass


def _build_detailed_2300_building(
    b: OsmBuilding,
    height: float,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> bpy.types.Object | None:
    """Build a single multi-material 3D-detailed London 2300 (or surviving heritage) building mesh.

    Features real 3D architectural relief:
      - Deeply recessed windows framed by projecting structural piers, horizontal spandrel cornices,
        and external vertical timber/stone shading fins or shutters (DESIGN.md)
      - Active ground-floor shopfronts with pilasters, glazed fronts & muted fabric awnings
      - Projecting upper balconies with iron rails and foliage planters on selected archetypes
      - Varied rooflines: stepped setback attics, green roofs, mansard slate, or dark solar-tile roofs
    """
    poly = b.polygon.simplify(0.20, preserve_topology=True)
    if poly.is_empty or poly.geom_type != "Polygon" or poly.area < 25.0:
        poly = b.polygon

    rng = random.Random(b.osm_id * 31 + 7)
    is_heritage = _is_heritage_portland(b) or (b.osm_id % 7 == 0)

    # Archetype selection:
    #   0: 2300 terracotta + timber shading fins + awnings + roof garden
    #   1: 2300 reclaimed brick + stone lintels/shutters + solar-tile attic
    #   2: 2300 warm limestone + projecting planted balconies + deep reveals
    #   3: 2300 pale concrete frame + engineered timber spandrels & louvres + green roof
    #   4: surviving Victorian/Edwardian heritage Portland/sandstone + classical cornice & mansard slate
    archetype = 4 if is_heritage else (b.osm_id % 4)

    wall_mat = {
        0: mats.terracotta_wall,
        1: mats.reclaimed_brick,
        2: mats.warm_limestone,
        3: mats.pale_concrete,
        4: mats.portland_weathered if (b.osm_id % 2 == 0) else mats.warm_sandstone,
    }[archetype]
    trim_mat = {
        0: mats.warm_limestone,
        1: mats.portland_clean,
        2: mats.portland_clean,
        3: mats.timber_fins,
        4: mats.portland_clean,
    }[archetype]
    fin_mat = mats.timber_fins if archetype in (0, 1, 3) else mats.portland_clean
    base_mat = mats.portland_dark if archetype in (1, 2, 4) else mats.pale_concrete
    awning_mat = mats.awnings[b.osm_id % len(mats.awnings)]
    roof_mat = mats.roof_slate if archetype in (1, 4) else mats.solar_tile

    # Material slot list for this single combined building mesh:
    # 0=wall, 1=trim, 2=fin/shutter, 3=base, 4=glass, 5=shop_glass, 6=iron, 7=awning, 8=foliage, 9=roof
    mat_slots = [
        wall_mat,
        trim_mat,
        fin_mat,
        base_mat,
        mats.dark_glass,
        mats.shopfront_glass,
        mats.dark_iron,
        awning_mat,
        mats.foliage_planter,
        roof_mat,
    ]

    bm = bmesh.new()

    # 1. Recessed glazed inner core (inset by 0.50m) so every window bay has REAL 0.50m physical shadow depth!
    # The solid masonry piers, spandrel bands & sills sit proud around the exterior perimeter.
    core_poly = poly.buffer(-0.48, join_style=2)
    if core_poly.is_empty or core_poly.geom_type != "Polygon" or core_poly.area < 12.0:
        core_poly = poly
        inset_mode = False
    else:
        inset_mode = True

    if inset_mode:
        # Solid inner glazed/backed shell (dark glass sides + roof)
        _bm_extrude_poly(bm, core_poly, 0.0, height, wall_mat_idx=4, roof_mat_idx=9)
        # Solid ground-floor recessed shopfront glaze band slightly behind outer wall
        _bm_extrude_poly(bm, poly.buffer(-0.35, join_style=2), 0.0, 4.4, wall_mat_idx=5, roof_mat_idx=3)
    else:
        _bm_extrude_poly(bm, poly, 0.0, height, wall_mat_idx=0, roof_mat_idx=9)

    # 2. Walk every exterior edge of the footprint and build real 3D architectural facade relief
    coords = [(float(x), float(y)) for x, y in poly.exterior.coords]
    if len(coords) >= 2 and math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) < 1e-5:
        coords.pop()
    area2 = sum(coords[i][0] * coords[(i + 1) % len(coords)][1] - coords[(i + 1) % len(coords)][0] * coords[i][1] for i in range(len(coords)))
    if area2 < 0:
        coords.reverse()  # CCW -> right-hand normal (ty, -tx) points OUTWARD!

    gnd_h = 4.5
    floor_h = rng.choice([3.5, 3.7, 3.9, 4.1]) if not is_heritage else rng.choice([3.8, 4.1])
    n_upper = max(1, int((height - gnd_h - 0.8) / floor_h))
    bay_target = rng.choice([3.0, 3.4, 3.8, 4.2]) if not is_heritage else rng.choice([3.2, 3.6])
    has_balconies = archetype in (2, 3) or (archetype == 0 and b.osm_id % 2 == 0)
    has_fins = archetype in (0, 1, 3)
    has_awnings = (archetype != 4) or (b.osm_id % 3 == 0)

    n_verts = len(coords)
    for ei in range(n_verts):
        p0 = coords[ei]
        p1 = coords[(ei + 1) % n_verts]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        elen = math.hypot(dx, dy)
        if elen < 1.2:
            continue
        tx, ty = dx / elen, dy / elen
        nx, ny = ty, -tx  # outward normal for CCW ring
        rot_z = math.atan2(ty, tx)
        mid_x = 0.5 * (p0[0] + p1[0])
        mid_y = 0.5 * (p0[1] + p1[1])

        # Short wall segment (< 3.8m): solid masonry infill panel so there are never open glass gaps at corners
        if elen < 3.8 or not inset_mode:
            _bm_add_box(bm, elen + 0.35, 0.58, height, mid_x - nx * 0.24, mid_y - ny * 0.24, height * 0.5, rot_z=rot_z, mat_idx=0)
            continue

        n_bays = max(1, int(round(elen / bay_target)))
        bay_w = elen / n_bays
        pier_w = max(0.55, bay_w * (0.34 if archetype in (1, 4) else 0.28))

        # Horizontal spandrel & slab bands at every floor (frames the top & bottom of every deep window reveal!)
        # Ground-to-first-floor heavy lintel / cornice band
        _bm_add_box(bm, elen + 0.30, 0.72, 0.75, mid_x - nx * 0.16, mid_y - ny * 0.16, gnd_h, rot_z=rot_z, mat_idx=1)

        for fi in range(n_upper):
            fz_bot = gnd_h + fi * floor_h
            fz_top = min(height, fz_bot + floor_h)
            spandrel_h = min(1.25, (fz_top - fz_bot) * 0.36)
            # Masonry spandrel apron under window
            _bm_add_box(bm, elen + 0.22, 0.58, spandrel_h, mid_x - nx * 0.22, mid_y - ny * 0.22, fz_bot + spandrel_h * 0.5, rot_z=rot_z, mat_idx=0)
            # Projecting stone sill / sun-hood ledge
            _bm_add_box(bm, elen + 0.32, 0.72, 0.18, mid_x - nx * 0.12, mid_y - ny * 0.12, fz_bot + spandrel_h + 0.05, rot_z=rot_z, mat_idx=1)

            # Projecting balcony slab + iron rail + lush planter boxes on alternating upper floors
            if has_balconies and elen >= 8.0 and fi >= 1 and (fi == n_upper - 1 or (fi % 2 == 1 and archetype == 2)):
                bal_d = 1.05
                bx = mid_x + nx * (bal_d * 0.45)
                by = mid_y + ny * (bal_d * 0.45)
                _bm_add_box(bm, elen - 1.2, bal_d, 0.22, bx, by, fz_bot + 0.12, rot_z=rot_z, mat_idx=1)
                _bm_add_box(bm, elen - 1.2, 0.08, 0.95, mid_x + nx * (bal_d - 0.06), mid_y + ny * (bal_d - 0.06), fz_bot + 0.70, rot_z=rot_z, mat_idx=6)
                # Planter trough & irregular shrub foliage clusters spilling over the balcony edge
                for bi in range(n_bays):
                    if (bi + fi + b.osm_id) % 2 == 0:
                        s = (bi + 0.5) * bay_w
                        px = p0[0] + tx * s + nx * (bal_d * 0.55)
                        py = p0[1] + ty * s + ny * (bal_d * 0.55)
                        _bm_add_box(bm, bay_w * 0.58, 0.48, 0.42, px, py, fz_bot + 0.44, rot_z=rot_z, mat_idx=3)
                        # Two overlapping organic-scale shrub masses
                        _bm_add_box(bm, bay_w * 0.52, 0.58, 0.55, px + nx * 0.08, py + ny * 0.08, fz_bot + 0.92, rot_z=rot_z + 0.15, mat_idx=8)
                        _bm_add_box(bm, bay_w * 0.34, 0.44, 0.42, px + tx * 0.35 + nx * 0.14, py + ty * 0.35 + ny * 0.14, fz_bot + 1.15, rot_z=rot_z - 0.2, mat_idx=8)

        # Bold top cornice & parapet wall crowning this edge
        _bm_add_box(bm, elen + 0.45, 0.92, 0.46, mid_x - nx * 0.06, mid_y - ny * 0.06, height - 0.12, rot_z=rot_z, mat_idx=1)
        _bm_add_box(bm, elen + 0.25, 0.48, 1.05, mid_x - nx * 0.22, mid_y - ny * 0.22, height + 0.52, rot_z=rot_z, mat_idx=0)

        # Vertical structural piers between bays (running full height from ground to parapet!)
        for bi in range(n_bays + 1):
            s = bi * bay_w
            px = p0[0] + tx * s - nx * 0.20
            py = p0[1] + ty * s - ny * 0.20
            # Ground-floor heavy rusticated base pier
            _bm_add_box(bm, pier_w * 1.08, 0.68, gnd_h, px, py, gnd_h * 0.5, rot_z=rot_z, mat_idx=3)
            # Upper masonry pier
            _bm_add_box(bm, pier_w, 0.62, height - gnd_h, px, py, gnd_h + (height - gnd_h) * 0.5, rot_z=rot_z, mat_idx=0)

        # Per-bay window mullions, external vertical shading fins / shutters, and active ground-floor shop awnings
        for bi in range(n_bays):
            s = (bi + 0.5) * bay_w
            bx = p0[0] + tx * s
            by = p0[1] + ty * s

            # Shopfront frame mullion + sloped fabric café/shop awning on street-level bays
            _bm_add_box(bm, 0.10, 0.14, gnd_h - 0.6, bx - nx * 0.30, by - ny * 0.30, (gnd_h - 0.6) * 0.5, rot_z=rot_z, mat_idx=6)
            if has_awnings and elen >= 6.5 and (bi + b.osm_id) % 2 == 0:
                aw_w = max(1.4, bay_w - pier_w - 0.18)
                # Outward normal for CCW ring is -local_Y -> positive rot_x tilts -Y downward!
                # Verify: ly = -0.7 -> rz = ly * sin(rot_x). With rot_x = +22 deg, rz = -0.26 (slopes DOWN outward!)
                _bm_add_box(
                    bm,
                    aw_w,
                    1.35,
                    0.07,
                    bx + nx * 0.62,
                    by + ny * 0.62,
                    3.55,
                    rot_z=rot_z,
                    rot_x=math.radians(22.0),
                    mat_idx=7,
                )
                # Front hanging fabric valance flap
                _bm_add_box(
                    bm,
                    aw_w,
                    0.06,
                    0.26,
                    bx + nx * 1.24,
                    by + ny * 1.24,
                    3.18,
                    rot_z=rot_z,
                    mat_idx=7,
                )

            # Upper-floor window mullions & external 2300 shading fins / open shutters
            for fi in range(n_upper):
                fz_bot = gnd_h + fi * floor_h
                fz_top = min(height - 0.3, fz_bot + floor_h)
                win_h = max(0.8, (fz_top - fz_bot) * 0.62)
                win_z = fz_bot + (fz_top - fz_bot) * 0.65
                # Slim dark window frame mullion inside the deep reveal
                _bm_add_box(bm, 0.09, 0.14, win_h, bx - nx * 0.42, by - ny * 0.42, win_z, rot_z=rot_z, mat_idx=6)

                if has_fins:
                    # External vertical timber/stone sun-shading fins (two per bay) casting crisp oblique shadows!
                    fin_spread = (bay_w - pier_w) * 0.28
                    for f_side in (-1.0, 1.0):
                        fx = bx + tx * (f_side * fin_spread) + nx * 0.08
                        fy = by + ty * (f_side * fin_spread) + ny * 0.08
                        _bm_add_box(bm, 0.12, 0.46, win_h + 0.10, fx, fy, win_z, rot_z=rot_z, mat_idx=2)
                elif archetype == 4:
                    # Heritage window stone hood / lintel block
                    _bm_add_box(bm, bay_w - pier_w + 0.24, 0.36, 0.26, bx + nx * 0.08, by + ny * 0.08, win_z + win_h * 0.5 + 0.16, rot_z=rot_z, mat_idx=1)

                # Working-building variation per window: drawn blinds at random heights & occasional ajar casement!
                bay_seed = (b.osm_id * 17 + ei * 31 + bi * 13 + fi * 7) % 19
                win_w_clear = max(0.7, bay_w - pier_w - 0.12)
                if bay_seed in (1, 4, 8, 12, 16):
                    # Partially drawn interior roller blind right behind glass
                    drop_f = 0.28 + 0.11 * (bay_seed % 5)
                    bh = win_h * drop_f
                    bz = win_z + win_h * 0.5 - bh * 0.5
                    _bm_add_box(bm, win_w_clear * 0.92, 0.04, bh, bx - nx * 0.44, by - ny * 0.44, bz, rot_z=rot_z, mat_idx=1)
                elif bay_seed in (3, 14):
                    # Slightly open/tilted casement pane catching a distinct reflection angle!
                    _bm_add_box(
                        bm, win_w_clear * 0.44, 0.05, win_h * 0.84,
                        bx + tx * (win_w_clear * 0.22) - nx * 0.34,
                        by + ty * (win_w_clear * 0.22) - ny * 0.34,
                        win_z, rot_z=rot_z + math.radians(14.0), mat_idx=4,
                    )

        # Working-building facade clutter (breaks CG bay repetition!):
        # rainwater downpipes with hopper heads & wall clips, ventilation grilles, plaques, conduit & sensor domes.
        if elen >= 7.5:
            # Cast-iron rainwater downpipe tucked beside the last pier
            dp_s = max(0.6, elen - 0.55)
            dpx = p0[0] + tx * dp_s + nx * 0.16
            dpy = p0[1] + ty * dp_s + ny * 0.16
            _bm_add_box(bm, 0.13, 0.13, height - 0.4, dpx, dpy, (height - 0.4) * 0.5, rot_z=rot_z, mat_idx=6)
            # Moulded rainwater hopper head right below top cornice
            _bm_add_box(bm, 0.36, 0.24, 0.34, dpx, dpy, height - 0.65, rot_z=rot_z, mat_idx=6)
            # Pipe mounting brackets every ~3.6 m
            for hz in range(3, int(height - 1), 4):
                _bm_add_box(bm, 0.24, 0.18, 0.07, dpx - nx * 0.06, dpy - ny * 0.06, float(hz), rot_z=rot_z, mat_idx=6)

            # Wall-mounted civic/name plaque + small CCTV/environmental sensor dome + horizontal conduit run
            if (b.osm_id + ei) % 2 == 0:
                pl_s = min(elen * 0.18, 2.2)
                plx = p0[0] + tx * pl_s + nx * 0.14
                ply = p0[1] + ty * pl_s + ny * 0.14
                _bm_add_box(bm, 0.68, 0.06, 0.44, plx, ply, 2.55, rot_z=rot_z, mat_idx=6)
                # Recessed ventilation grille low down near ground plinth
                _bm_add_box(bm, 0.85, 0.10, 0.42, p0[0] + tx * (elen * 0.52) + nx * 0.12, p0[1] + ty * (elen * 0.52) + ny * 0.12, 0.55, rot_z=rot_z, mat_idx=6)
            if (b.osm_id + ei) % 3 == 0:
                # Slim horizontal dark conduit + small corner sensor/camera bracket at first-floor cornice
                _bm_add_box(bm, min(elen * 0.45, 5.5), 0.06, 0.06, p0[0] + tx * (elen * 0.35) + nx * 0.16, p0[1] + ty * (elen * 0.35) + ny * 0.16, gnd_h - 0.48, rot_z=rot_z, mat_idx=6)
                cx_s = p0[0] + tx * 0.85 + nx * 0.28
                cy_s = p0[1] + ty * 0.85 + ny * 0.28
                _bm_add_box(bm, 0.16, 0.26, 0.16, cx_s, cy_s, gnd_h - 0.55, rot_z=rot_z, mat_idx=6)

    # 3. Roofline variety: stepped setback penthouse / mansard attic / lush green roof terrace!
    setback = poly.buffer(-2.6, join_style=2)
    if setback.geom_type == "Polygon" and setback.area > 75.0:
        if archetype in (0, 2, 3):
            # Green roof perimeter planting + setback timber/limestone penthouse
            _bm_extrude_poly(bm, poly.buffer(-1.0, join_style=2), height, height + 0.55, wall_mat_idx=8, roof_mat_idx=8)
            attic_h = rng.uniform(2.8, 4.4)
            _bm_extrude_poly(bm, setback, height, height + attic_h, wall_mat_idx=1, roof_mat_idx=9)
        else:
            # Heritage / brick stepped slate mansard roof
            attic_h = rng.uniform(3.0, 4.6)
            _bm_extrude_poly(bm, setback, height, height + attic_h, wall_mat_idx=9, roof_mat_idx=9)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"Bldg2300_{b.osm_id}")
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)

    obj = bpy.data.objects.new(f"Bldg2300_{b.osm_id}", mesh)
    link_obj(obj, coll)
    return obj


def _build_single_lattice_supertall(
    name: str,
    cx: float,
    cy: float,
    base_w: float,
    base_d: float,
    total_h: float,
    rot_deg: float,
    sky_gardens: list[tuple[float, float]],
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    """Build a solid, calm, well-built 2300 super-tall tower: full architectural mass with visible
    floor plates and shaded window facades, with the structural lattice and carved multi-storey
    sky gardens expressed on top of the solid building volume."""
    bm = bmesh.new()
    # Material slots:
    #   0 = sky_tower_frame  (warm pale architectural stone/composite structure, floor slabs & piers)
    #   1 = sky_tower_facade (solid limestone spandrel + shaded matte window bays every 4.2 m)
    #   2 = sky_tower_core   (deep matte shadowed inner core inside open sky-garden voids)
    #   3 = foliage_skygarden (lush tree canopies inside recessed sky gardens)
    mat_slots = [
        mats.sky_tower_frame,
        mats.sky_tower_facade,
        mats.sky_tower_core,
        mats.foliage_skygarden,
    ]

    rot_z = math.radians(rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)

    def _to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (cx + lx * cr - ly * sr, cy + lx * sr + ly * cr, lz)

    def _taper(z: float) -> float:
        # Dignified subtle architectural taper (1.0 at base -> ~0.74 at crown) with gentle stepped feel
        f = max(0.0, min(1.0, z / total_h))
        return 1.0 - 0.26 * (f ** 1.25)

    def _in_garden(z_mid: float) -> bool:
        return any(g0 * total_h <= z_mid <= g1 * total_h for g0, g1 in sky_gardens)

    # 1. Solid architectural building mass with crisp 3D floor-plate ledges every ~12.6 m (3 floors)
    # and deeply carved multi-storey sky-garden terraces!
    mod_h = 12.6
    n_modules = max(14, int(round(total_h / mod_h)))
    mod_h = total_h / n_modules
    for mi in range(n_modules):
        z0 = mi * mod_h
        z1 = (mi + 1) * mod_h
        zm = 0.5 * (z0 + z1)
        s = _taper(zm)
        w = base_w * s
        d = base_d * s

        if _in_garden(zm):
            # Recessed open sky-garden: solid shadowed inner lift core + wide garden terrace slab + trees
            _bm_add_box(bm, w * 0.58, d * 0.58, mod_h, cx, cy, zm, rot_z=rot_z, mat_idx=2)
            _bm_add_box(bm, w * 1.02, d * 1.02, 2.2, cx, cy, z0 + 1.1, rot_z=rot_z, mat_idx=0)
            # Lush multi-layered tree canopy masses spilling across the recessed terrace
            for gx, gy, gs, gh in (
                (-0.32, -0.28, 0.34, 0.72),
                (0.30, -0.30, 0.36, 0.78),
                (-0.28, 0.30, 0.34, 0.68),
                (0.32, 0.28, 0.32, 0.74),
                (0.0, -0.34, 0.30, 0.62),
                (-0.34, 0.0, 0.28, 0.66),
            ):
                px, py, pz = _to_world(gx * w, gy * d, z0 + 2.0 + mod_h * gh * 0.42)
                _bm_add_box(bm, w * gs, d * gs, mod_h * gh, px, py, pz, rot_z=rot_z + 0.28, mat_idx=3)
        else:
            # Solid full-width architectural tower body with visible floor plates & recessed window bays!
            _bm_add_box(bm, w * 0.96, d * 0.96, mod_h - 0.10, cx, cy, zm, rot_z=rot_z, mat_idx=1)
            # Projecting 3D structural floor-plate belt & cornice slab every 3 storeys
            _bm_add_box(bm, w * 1.015, d * 1.015, 1.35, cx, cy, z0 + 0.68, rot_z=rot_z, mat_idx=0)
            # Intermediate slim vertical stone ribs along each face for architectural texture
            for side_y in (-0.495, 0.495):
                for u in (-0.25, 0.0, 0.25):
                    rx, ry, rz = _to_world(u * w, side_y * d, zm)
                    _bm_add_box(bm, 1.25, 0.85, mod_h, rx, ry, rz, rot_z=rot_z, mat_idx=0)
            for side_x in (-0.495, 0.495):
                for u in (-0.25, 0.0, 0.25):
                    rx, ry, rz = _to_world(side_x * w, u * d, zm)
                    _bm_add_box(bm, 0.85, 1.25, mod_h, rx, ry, rz, rot_z=rot_z, mat_idx=0)

    # 2. Disciplined structural exoskeleton expressed ON TOP of the solid mass:
    # sturdy tapered corner mega-columns + refined slim mega-diagrid braces (never hollow scaffolding!)
    n_diag = 7
    diag_h = total_h / n_diag
    strut_t = max(0.55, base_w * 0.013)

    for sx in (-0.495, 0.495):
        for sy in (-0.495, 0.495):
            for di in range(n_diag):
                z0, z1 = di * diag_h, (di + 1) * diag_h
                s0, s1 = _taper(z0), _taper(z1)
                p0 = _to_world(sx * base_w * s0, sy * base_d * s0, z0)
                p1 = _to_world(sx * base_w * s1, sy * base_d * s1, z1)
                _bm_add_strut(bm, p0, p1, strut_t * 2.1, mat_idx=0)

    for di in range(n_diag):
        z0, z1 = di * diag_h, (di + 1) * diag_h
        s0, s1 = _taper(z0), _taper(z1)
        w0, d0 = base_w * s0 * 0.505, base_d * s0 * 0.505
        w1, d1 = base_w * s1 * 0.505, base_d * s1 * 0.505
        faces_pts = [
            ((-w0, -d0), (w0, -d0), (-w1, -d1), (w1, -d1)),
            ((w0, -d0), (w0, d0), (w1, -d1), (w1, d1)),
            ((w0, d0), (-w0, d0), (w1, d1), (-w1, d1)),
            ((-w0, d0), (-w0, -d0), (-w1, d1), (-w1, -d1)),
        ]
        for bl, br, tl, tr in faces_pts:
            _bm_add_strut(bm, _to_world(bl[0], bl[1], z0), _to_world(tr[0], tr[1], z1), strut_t, mat_idx=0)
            _bm_add_strut(bm, _to_world(br[0], br[1], z0), _to_world(tl[0], tl[1], z1), strut_t, mat_idx=0)

    # 3. Solid stepped architectural crown + penthouse parapet (no hollow wireframe tip!)
    s_top = _taper(total_h)
    tw, td = base_w * s_top, base_d * s_top
    crown_h = 16.0
    _bm_add_box(bm, tw * 1.02, td * 1.02, 3.2, cx, cy, total_h + 1.6, rot_z=rot_z, mat_idx=0)
    _bm_add_box(bm, tw * 0.84, td * 0.84, crown_h * 0.72, cx, cy, total_h + 3.0 + crown_h * 0.36, rot_z=rot_z, mat_idx=1)
    _bm_add_box(bm, tw * 0.88, td * 0.88, 2.4, cx, cy, total_h + 3.0 + crown_h * 0.72, rot_z=rot_z, mat_idx=0)
    # Subtle rooftop garden edge on crown setback
    for gx, gy in ((-0.34, -0.34), (0.34, -0.34), (-0.34, 0.34), (0.34, 0.34)):
        px, py, pz = _to_world(gx * tw, gy * td, total_h + 4.4)
        _bm_add_box(bm, tw * 0.24, td * 0.24, 3.4, px, py, pz, rot_z=rot_z + 0.2, mat_idx=3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, coll)
    return obj


def _build_eastern_skyline_2300(mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """Build four varied, substantial, calm 2300 super-tall towers (275-405m) in the eastern cluster.
    Angles are oriented so each tower presents both a sunlit SE face and a deeper shaded W/NW face
    from Bank junction, giving clear 3D architectural volume through the summer haze."""
    towers = [
        # (name, x, y, base_w, base_d, height, rot_deg, sky_gardens)
        ("Tower2300_BishopsgateCrown", 535.0, 128.0, 58.0, 48.0, 405.0, 32.0, [(0.34, 0.42), (0.68, 0.76)]),
        ("Tower2300_LeadenhallLattice", 595.0, 56.0, 52.0, 44.0, 340.0, -34.0, [(0.42, 0.51), (0.74, 0.82)]),
        ("Tower2300_StMaryAxeTower", 660.0, 152.0, 48.0, 42.0, 295.0, 38.0, [(0.48, 0.58)]),
        ("Tower2300_CornhillSpire", 520.0, -28.0, 46.0, 40.0, 275.0, 26.0, [(0.44, 0.53)]),
    ]
    for name, cx, cy, bw, bd, total_h, rot_deg, gardens in towers:
        _build_single_lattice_supertall(name, cx, cy, bw, bd, total_h, rot_deg, gardens, mats, coll)


def build_context_buildings(
    osm: OsmData,
    mats: MaterialPalette,
    exclude_ids: set[int],
    exclude_footprints: list[Polygon] | None = None,
    clip: str = "A",
) -> bpy.types.Collection:
    """Build 3D-detailed nearby 2300 context buildings, lightweight distant blocks, and (Clip A) eastern lattice towers."""
    coll = get_collection("ContextBuildings")
    clip_u = clip.upper()
    if clip_u == "A":
        focus = Point(0.0, 0.0)
        detail_radius = 215.0
        max_radius = 560.0
        include_eastern = True
    elif clip_u == "B":
        focus = Point(-315.0, 76.0)
        detail_radius = 265.0
        max_radius = 580.0
        include_eastern = False
    elif clip_u == "C":
        focus = Point(-560.0, 115.0)
        detail_radius = 230.0
        max_radius = 580.0
        include_eastern = False
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    excl_union = unary_union(exclude_footprints) if exclude_footprints else None

    detailed_count = 0
    distant_count = 0
    for b in osm.buildings:
        if not is_above_ground(b):
            continue
        if b.osm_id in exclude_ids:
            continue
        if clip_u != "A" and b.osm_id in ONE_NEW_CHANGE_SUB_IDS:
            continue
        if b.tags.get("historic") in ("memorial", "monument") or b.tags.get("memorial"):
            continue
        if b.tags.get("man_made") == "ventilation_shaft":
            continue

        poly = b.polygon
        if poly.area < 14.0:
            continue
        if excl_union is not None and poly.intersects(excl_union):
            overlap = poly.intersection(excl_union).area / max(poly.area, 1.0)
            if overlap > 0.35:
                continue

        cx, cy = poly.centroid.x, poly.centroid.y
        dist = poly.centroid.distance(focus)
        if dist > max_radius:
            continue

        height = b.height
        if clip_u == "A":
            # In 2300, bulky 20th/21st-century eastern glass boxes (x > 220, height > 65m) have been replaced
            # by mid-rise podium blocks + our slender 2300 eastern super-tall lattice towers!
            if cx > 220.0 and height > 65.0:
                height = 32.0 + (b.osm_id % 18)
            elif -380.0 < cx < 180.0 and height > 40.0 and "height" not in b.tags:
                height = 28.0
            height = max(10.0, min(height, 58.0))
        else:
            # St Paul's Heights protected view corridor along Cheapside & St Paul's Churchyard:
            # mid-rise 2300 infill (typically 16-28 m) preserves clear sky silhouettes around
            # St Mary-le-Bow's steeple and St Paul's dome & west towers.
            if b.osm_id == 33083748:  # One New Change (exact protected-view height)
                height = 23.5
            elif b.osm_id == 302634013:  # Cheapside House (2300 mid-rise replacement)
                height = 25.5
            elif b.osm_id == 172649356:  # West Cheapside corner pavilion block
                height = 24.5
            elif cx < -480.0 and -20.0 < cy < 185.0:
                height = max(11.0, min(height, 26.5))
            else:
                height = max(12.0, min(height, 29.5))

        # Full 3D architectural detail for all nearby visible streets
        if dist < detail_radius:
            obj = _build_detailed_2300_building(b, height, mats, coll)
            if obj is not None:
                detailed_count += 1
        else:
            use_poly = poly.simplify(0.45, preserve_topology=True)
            if use_poly.is_empty or use_poly.geom_type != "Polygon":
                use_poly = poly
            wall_mat = mats.portland_weathered if _is_heritage_portland(b) else mats.infill_facades[b.osm_id % len(mats.infill_facades)]
            obj = extrude_polygon(f"BldgFar_{b.osm_id}", use_poly, b.min_height, height, wall_mat, mats.roof_slate, coll)
            if obj is not None:
                distant_count += 1

    print(
        f"Built {detailed_count} detailed 3D 2300 buildings and {distant_count} distant blocks (clip {clip_u})",
        flush=True,
    )
    return coll
