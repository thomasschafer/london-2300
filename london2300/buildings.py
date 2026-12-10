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
    "the banking hall",
)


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
    """Build a slender, calm 2300 super-tall tower with an exposed 3D structural diagrid lattice
    and deeply recessed multi-storey open sky gardens (no 2020 boxy glass curtain walls!)."""
    bm = bmesh.new()
    # Material slots: 0=sky_tower_frame (pale stone/composite lattice), 1=sky_tower_core (dark shaded core),
    #                 2=foliage_skygarden (canopy greenery inside open sky gardens)
    mat_slots = [mats.sky_tower_frame, mats.sky_tower_core, mats.foliage_skygarden]

    rot_z = math.radians(rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)

    def _to_world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (cx + lx * cr - ly * sr, cy + lx * sr + ly * cr, lz)

    def _taper(z: float) -> float:
        # Graceful architectural taper: 1.0 at base -> ~0.62 at crown
        f = max(0.0, min(1.0, z / total_h))
        return 1.0 - 0.36 * (f ** 1.35)

    def _in_garden(z_mid: float) -> bool:
        return any(g0 * total_h <= z_mid <= g1 * total_h for g0, g1 in sky_gardens)

    # 1. Stepped/tapered architectural core modules (solid calm massing with dramatic open sky-garden cut-outs!)
    n_modules = 24
    mod_h = total_h / n_modules
    for mi in range(n_modules):
        z0 = mi * mod_h
        z1 = (mi + 1) * mod_h
        zm = 0.5 * (z0 + z1)
        s = _taper(zm)
        w = base_w * s
        d = base_d * s

        if _in_garden(zm):
            # Deeply carved open multi-storey sky-garden terrace exposing structural frame & lush canopy!
            _bm_add_box(bm, w * 0.52, d * 0.52, mod_h, cx, cy, zm, rot_z=rot_z, mat_idx=1)
            _bm_add_box(bm, w * 0.98, d * 0.98, 2.0, cx, cy, z0 + 1.0, rot_z=rot_z, mat_idx=0)
            for gx, gy, gs in ((-0.26, -0.26, 0.36), (0.26, -0.24, 0.38), (-0.24, 0.26, 0.36), (0.25, 0.25, 0.34)):
                px, py, pz = _to_world(gx * w, gy * d, z0 + mod_h * 0.44)
                _bm_add_box(bm, w * gs, d * gs, mod_h * 0.65, px, py, pz, rot_z=rot_z + 0.35, mat_idx=2)
        else:
            # Solid architectural shaded core sitting just behind the exposed structural lattice
            _bm_add_box(bm, w * 0.93, d * 0.93, mod_h - 0.15, cx, cy, zm, rot_z=rot_z, mat_idx=1)
            # Crisp structural spandrel floor bands giving calm horizontal architectural scale
            _bm_add_box(bm, w * 1.01, d * 1.01, 1.85, cx, cy, z0 + 0.92, rot_z=rot_z, mat_idx=0)

    # 2. Exposed 3D structural diagrid exoskeleton & tapered corner mega-columns (finer calm architectural scale)
    n_diag = 14
    diag_h = total_h / n_diag
    strut_t = max(0.95, base_w * 0.028)

    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for di in range(n_diag):
                z0, z1 = di * diag_h, (di + 1) * diag_h
                s0, s1 = _taper(z0), _taper(z1)
                p0 = _to_world(sx * base_w * s0, sy * base_d * s0, z0)
                p1 = _to_world(sx * base_w * s1, sy * base_d * s1, z1)
                _bm_add_strut(bm, p0, p1, strut_t * 1.45, mat_idx=0)

    for di in range(n_diag):
        z0, z1 = di * diag_h, (di + 1) * diag_h
        s0, s1 = _taper(z0), _taper(z1)
        w0, d0 = base_w * s0 * 0.5, base_d * s0 * 0.5
        w1, d1 = base_w * s1 * 0.5, base_d * s1 * 0.5
        faces_pts = [
            ((-w0, -d0), (w0, -d0), (-w1, -d1), (w1, -d1)),
            ((w0, -d0), (w0, d0), (w1, -d1), (w1, d1)),
            ((w0, d0), (-w0, d0), (w1, d1), (-w1, d1)),
            ((-w0, d0), (-w0, -d0), (-w1, d1), (-w1, -d1)),
        ]
        for bl, br, tl, tr in faces_pts:
            _bm_add_strut(bm, _to_world(bl[0], bl[1], z0), _to_world(tr[0], tr[1], z1), strut_t, mat_idx=0)
            _bm_add_strut(bm, _to_world(br[0], br[1], z0), _to_world(tl[0], tl[1], z1), strut_t, mat_idx=0)

    # 3. Calm stepped/tapered architectural crown (no glowing spire)
    s_top = _taper(total_h)
    tw, td = base_w * s_top, base_d * s_top
    crown_h = 18.0
    _bm_add_box(bm, tw * 0.72, td * 0.72, crown_h * 0.75, cx, cy, total_h + crown_h * 0.38, rot_z=rot_z, mat_idx=1)
    for sx in (-0.48, 0.48):
        for sy in (-0.48, 0.48):
            _bm_add_strut(
                bm,
                _to_world(sx * tw, sy * td, total_h),
                _to_world(sx * tw * 0.76, sy * td * 0.76, total_h + crown_h),
                strut_t * 1.15,
                mat_idx=0,
            )
    ct_pts = [
        _to_world(-0.36 * tw, -0.36 * td, total_h + crown_h),
        _to_world(0.36 * tw, -0.36 * td, total_h + crown_h),
        _to_world(0.36 * tw, 0.36 * td, total_h + crown_h),
        _to_world(-0.36 * tw, 0.36 * td, total_h + crown_h),
    ]
    for i in range(4):
        _bm_add_strut(bm, ct_pts[i], ct_pts[(i + 1) % 4], strut_t * 1.0, mat_idx=0)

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
    """Build four varied, asymmetrical, calm 2300 super-tall lattice towers (275-415m) in the eastern cluster."""
    # Composed as a natural asymmetrical London cluster rising softly behind the Royal Exchange
    # so varied tapered crowns, structural lattices & recessed sky gardens read inside the frame!
    towers = [
        # (name, x, y, base_w, base_d, height, rot_deg, sky_gardens)
        ("Tower2300_BishopsgateCrown", 525.0, 122.0, 44.0, 38.0, 415.0, 18.0, [(0.32, 0.40), (0.64, 0.72)]),
        ("Tower2300_LeadenhallLattice", 585.0, 56.0, 38.0, 34.0, 345.0, -14.0, [(0.40, 0.49), (0.72, 0.80)]),
        ("Tower2300_StMaryAxeTower", 650.0, 145.0, 34.0, 32.0, 295.0, 26.0, [(0.46, 0.56)]),
        ("Tower2300_CornhillSpire", 510.0, -24.0, 32.0, 28.0, 275.0, 8.0, [(0.44, 0.53)]),
    ]
    for name, cx, cy, bw, bd, total_h, rot_deg, gardens in towers:
        _build_single_lattice_supertall(name, cx, cy, bw, bd, total_h, rot_deg, gardens, mats, coll)


def build_context_buildings(
    osm: OsmData,
    mats: MaterialPalette,
    exclude_ids: set[int],
    exclude_footprints: list[Polygon] | None = None,
) -> bpy.types.Collection:
    """Build 3D-detailed nearby 2300 context buildings, lightweight distant blocks, and eastern lattice towers."""
    coll = get_collection("ContextBuildings")
    origin = Point(0.0, 0.0)
    excl_union = unary_union(exclude_footprints) if exclude_footprints else None

    detailed_count = 0
    distant_count = 0
    for b in osm.buildings:
        if not is_above_ground(b):
            continue
        if b.osm_id in exclude_ids:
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
        dist = poly.centroid.distance(origin)
        if dist > 560.0:
            continue

        height = b.height
        # In 2300, bulky 20th/21st-century eastern glass boxes (x > 220, height > 65m) have been replaced
        # by mid-rise podium blocks + our slender 2300 eastern super-tall lattice towers!
        if cx > 220.0 and height > 65.0:
            height = 32.0 + (b.osm_id % 18)
        elif -380.0 < cx < 180.0 and height > 40.0 and "height" not in b.tags:
            height = 28.0
        height = max(10.0, min(height, 58.0))

        # Full 3D architectural detail for all nearby visible streets (within 215 m of Bank junction / Poultry!)
        if dist < 215.0:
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

    _build_eastern_skyline_2300(mats, coll)
    print(f"Built {detailed_count} detailed 3D 2300 buildings, {distant_count} distant blocks, and 4 eastern lattice towers", flush=True)
    return coll
