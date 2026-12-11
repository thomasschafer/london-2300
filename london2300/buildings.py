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
from .scene_utils import add_box, add_uv_quad, extrude_polygon, get_collection, link_obj

# SE 136-deg June morning sun horizontal unit vector (used to close external shutters on sunny facades)
_SUN_XY = (0.6947, -0.7193)

# Curated A6 ground-floor signage pool for 2300 City streets
_SIGN_KEYS = ("grocer", "repair_workshop", "tea_room", "cool_refuge", "clinic")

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


def _bm_add_organic_foliage(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    cz: float,
    rx: float,
    ry: float,
    rz: float,
    seed: int,
    mat_idx: int = 8,
    n_lobes: int = 3,
) -> None:
    """Append a lightweight irregular multi-lobed organic foliage clump (smooth-shaded perturbed
    subdivisions=1 icospheres — fast bmesh build, varied sizes & offsets, zero boxy cubes)."""
    rng_f = random.Random(seed)
    actual_lobes = max(2, min(4, n_lobes))
    for li in range(actual_lobes):
        ox = rng_f.uniform(-rx * 0.65, rx * 0.65) if li > 0 else rng_f.uniform(-rx * 0.15, rx * 0.15)
        oy = rng_f.uniform(-ry * 0.45, ry * 0.45) if li > 0 else 0.0
        oz = rng_f.uniform(-rz * 0.30, rz * 0.38) if li > 0 else 0.0
        sx = rng_f.uniform(0.45, 0.90)
        sy = rng_f.uniform(0.48, 0.92)
        sz = rng_f.uniform(0.48, 0.95)
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
        ph1, ph2 = rng_f.uniform(0.0, 6.28), rng_f.uniform(0.0, 6.28)
        faces = set()
        for v in ret["verts"]:
            vx, vy, vz = v.co.x, v.co.y, v.co.z
            lobe = 0.78 + 0.26 * math.sin(vx * 4.5 + ph1) * math.cos(vy * 4.1 + ph2) + rng_f.uniform(-0.14, 0.14)
            v.co.x = cx + ox + vx * rx * sx * lobe
            v.co.y = cy + oy + vy * ry * sy * lobe
            v.co.z = cz + oz + vz * rz * sz * lobe
            for f in v.link_faces:
                faces.add(f)
        for f in faces:
            f.material_index = mat_idx
            f.smooth = True


def _add_grocer_produce_crates(
    bm: bmesh.types.BMesh,
    bx: float,
    by: float,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    rot_z: float,
    mat_timber: int,
    mat_foliage: int,
    mat_terracotta: int,
    mat_sandstone: int,
) -> None:
    """Place a shaded arcade vertical-farm produce stand: low timber trestle + stacked slatted
    timber crates overflowing with leafy greens, red tomatoes, and golden citrus/herbs."""
    # Place inside the deep shaded ground-floor arcade (recessed ~0.55 m behind outer pier line)
    cx = bx - nx * 0.55
    cy = by - ny * 0.55
    # Low timber trestle table
    _bm_add_box(bm, 2.25, 0.72, 0.08, cx, cy, 0.62, rot_z=rot_z, mat_idx=mat_timber)
    for lx in (-0.98, 0.98):
        for ly in (-0.28, 0.28):
            _bm_add_box(bm, 0.08, 0.08, 0.60, cx + tx * lx + nx * ly, cy + ty * lx + ny * ly, 0.30, rot_z=rot_z, mat_idx=mat_timber)
    # Three tilted timber produce crates along the trestle + two lower floor crates
    for ci, (off_t, produce_mat) in enumerate(((-0.72, mat_foliage), (0.0, mat_terracotta), (0.72, mat_sandstone))):
        px = cx + tx * off_t
        py = cy + ty * off_t
        _bm_add_box(bm, 0.60, 0.48, 0.22, px, py, 0.78, rot_z=rot_z, rot_x=math.radians(12.0), mat_idx=mat_timber)
        # Overflowing produce mounds inside crate
        _bm_add_box(bm, 0.50, 0.38, 0.16, px + nx * 0.03, py + ny * 0.03, 0.90, rot_z=rot_z + 0.18, mat_idx=produce_mat)
        _bm_add_box(bm, 0.34, 0.28, 0.14, px - tx * 0.08 + nx * 0.06, py - ty * 0.08 + ny * 0.06, 0.96, rot_z=rot_z - 0.22, mat_idx=produce_mat)
    for off_t, produce_mat in ((-0.45, mat_foliage), (0.45, mat_terracotta)):
        px = cx + tx * off_t + nx * 0.22
        py = cy + ty * off_t + ny * 0.22
        _bm_add_box(bm, 0.56, 0.44, 0.28, px, py, 0.15, rot_z=rot_z + 0.06, mat_idx=mat_timber)
        _bm_add_box(bm, 0.46, 0.36, 0.14, px, py, 0.30, rot_z=rot_z - 0.10, mat_idx=produce_mat)


def _build_detailed_2300_building(
    b: OsmBuilding,
    height: float,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    corridor_pts: list[tuple[float, float]] | None = None,
    sign_counter: list[int] | None = None,
) -> bpy.types.Object | None:
    """Build a single multi-material 3D-detailed London 2300 mid-rise infill (or surviving listed
    Victorian/Edwardian heritage) building mesh.

    2300 Mid-Rise Infill (archetypes 0-3, ~85% of infill):
      - Pale warm limestone or compacted rammed-earth ground-floor base with deep shaded arcades
      - Engineered-timber (CLT) upper storeys with pale stone/earth slab bands & deep recessed loggias
      - Sun-responsive external louvered timber shutters: 75-85% CLOSED on SE sunny facades, mostly open in shade
      - Upper residential balconies with window-box planting and subtle drying linen laundry
      - Roofline timber pergolas draped in climbing vines + quiet carved/brass/painted ground signage
        and vertical-farm produce crates under grocer arcades.

    Surviving Heritage (archetype 4, ~15%):
      - Heavily weathered listed Victorian/Edwardian Portland stone or sandstone with classical
        cornices, arched/hooded windows, and slate mansard roof.
    """
    poly = b.polygon.simplify(0.20, preserve_topology=True)
    if poly.is_empty or poly.geom_type != "Polygon" or poly.area < 25.0:
        poly = b.polygon

    rng = random.Random(b.osm_id * 31 + 7)
    is_heritage = _is_heritage_portland(b) or (b.osm_id % 9 == 0)

    # Archetype selection:
    #   0: 2300 rammed-earth shaded arcade base + engineered-timber CLT uppers + closed sun shutters + vine pergola
    #   1: 2300 pale limestone arcade base + engineered-timber upper frame + loggias + laundry + vine pergola
    #   2: 2300 pale limestone & rammed-earth hybrid + deep planted loggias + shutters + vine pergola
    #   3: 2300 rammed-earth base + pale-stone/timber upper weave + balconies + shutters + vine pergola
    #   4: surviving heavily weathered listed Victorian/Edwardian heritage Portland/sandstone block
    archetype = 4 if is_heritage else (b.osm_id % 4)

    upper_wall_mat = {
        0: mats.engineered_timber,
        1: mats.engineered_timber,
        2: mats.warm_limestone,
        3: mats.engineered_timber,
        4: mats.portland_weathered if (b.osm_id % 2 == 0) else mats.warm_sandstone,
    }[archetype]
    trim_mat = {
        0: mats.warm_limestone,
        1: mats.warm_limestone,
        2: mats.engineered_timber,
        3: mats.rammed_earth,
        4: mats.portland_clean,
    }[archetype]
    base_mat = {
        0: mats.rammed_earth,
        1: mats.warm_limestone,
        2: mats.warm_limestone,
        3: mats.rammed_earth,
        4: mats.portland_dark,
    }[archetype]
    shutter_mat = mats.timber_shutter if archetype != 4 else mats.portland_clean
    awning_mat = mats.awnings[b.osm_id % len(mats.awnings)]
    roof_mat = mats.roof_slate if archetype == 4 else mats.solar_tile

    # Material slots:
    # 0=upper_wall, 1=trim, 2=shutter, 3=base, 4=dark_glass, 5=shop_glass, 6=dark_iron/bronze,
    # 7=awning, 8=foliage, 9=roof, 10=engineered_timber, 11=laundry_0, 12=laundry_1, 13=laundry_2,
    # 14=terracotta(produce), 15=warm_sandstone(produce)
    mat_slots = [
        upper_wall_mat,
        trim_mat,
        shutter_mat,
        base_mat,
        mats.dark_glass,
        mats.shopfront_glass,
        mats.bronze_patina if archetype != 4 else mats.dark_iron,
        awning_mat,
        mats.foliage_planter,
        roof_mat,
        mats.engineered_timber,
        mats.laundry_linens[0],
        mats.laundry_linens[1],
        mats.laundry_linens[2],
        mats.terracotta_wall,
        mats.warm_sandstone,
    ]

    bm = bmesh.new()
    gnd_h = 4.9 if not is_heritage else 4.5

    # 1. Deep recessed glazed inner core + deeper shaded ground-floor arcade recess!
    #    - Ground floor recessed 2.2 m on 2300 buildings (real walk-under cool shaded colonnade/arcade!)
    #    - Upper floors recessed 0.85 m on 2300 buildings (deep loggia shadow depth!) vs 0.48 m on heritage
    upper_inset = 0.85 if not is_heritage else 0.48
    core_poly = poly.buffer(-upper_inset, join_style=2)
    arcade_poly = poly.buffer(-2.25, join_style=2) if not is_heritage else poly.buffer(-0.38, join_style=2)
    if core_poly.is_empty or core_poly.geom_type != "Polygon" or core_poly.area < 14.0:
        core_poly = poly
        inset_mode = False
    else:
        inset_mode = True
    if arcade_poly.is_empty or arcade_poly.geom_type != "Polygon" or arcade_poly.area < 12.0:
        arcade_poly = poly.buffer(-0.45, join_style=2) if inset_mode else poly

    if inset_mode:
        # Upper recessed glazed shell (starts above arcade soffit!)
        _bm_extrude_poly(bm, core_poly, gnd_h - 0.15, height, wall_mat_idx=4, roof_mat_idx=9)
        # Deeply recessed shaded ground-floor shopfront core behind the monumental arcade piers
        _bm_extrude_poly(bm, arcade_poly, 0.0, gnd_h, wall_mat_idx=5, roof_mat_idx=10)
        # Warm timber / limestone arcade ceiling soffit slab spanning from outer piers back to shopfront
        _bm_extrude_poly(bm, poly.buffer(-0.08, join_style=2), gnd_h - 0.45, gnd_h + 0.15, wall_mat_idx=3, roof_mat_idx=10)
    else:
        _bm_extrude_poly(bm, poly, 0.0, height, wall_mat_idx=0, roof_mat_idx=9)

    coords = [(float(x), float(y)) for x, y in poly.exterior.coords]
    if len(coords) >= 2 and math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) < 1e-5:
        coords.pop()
    area2 = sum(coords[i][0] * coords[(i + 1) % len(coords)][1] - coords[(i + 1) % len(coords)][0] * coords[i][1] for i in range(len(coords)))
    if area2 < 0:
        coords.reverse()  # CCW -> right-hand normal (ty, -tx) points OUTWARD!

    floor_h = rng.choice([3.4, 3.6, 3.8]) if not is_heritage else rng.choice([3.8, 4.1])
    n_upper = max(1, int((height - gnd_h - 0.8) / floor_h))
    bay_target = rng.choice([3.4, 3.8, 4.2]) if not is_heritage else rng.choice([3.2, 3.6])
    has_loggias = not is_heritage
    has_laundry = (not is_heritage) and (b.osm_id % 2 == 0)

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

        # Is this facade on the sunny SE-facing side of the street?
        sun_dot = nx * _SUN_XY[0] + ny * _SUN_XY[1]
        is_sunny_side = sun_dot > 0.15

        if elen < 3.8 or not inset_mode:
            _bm_add_box(bm, elen + 0.35, 0.65, height, mid_x - nx * 0.26, mid_y - ny * 0.26, height * 0.5, rot_z=rot_z, mat_idx=3 if not is_heritage else 0)
            continue

        n_bays = max(1, int(round(elen / bay_target)))
        bay_w = elen / n_bays
        pier_w = max(0.58, bay_w * (0.34 if is_heritage else 0.24))

        # Monumental pale-stone / rammed-earth ground-floor arcade lintel beam
        _bm_add_box(bm, elen + 0.32, 0.88, 0.82, mid_x - nx * 0.16, mid_y - ny * 0.16, gnd_h, rot_z=rot_z, mat_idx=3)

        # Check if this facade faces the main walking corridor for A6 quiet signage & grocer crates
        is_corridor_edge = False
        if corridor_pts and elen >= 7.5:
            min_cd = min(math.hypot(mid_x - cx_p, mid_y - cy_p) for cx_p, cy_p in corridor_pts)
            if min_cd < 26.0:
                is_corridor_edge = True

        # Select ground-floor use & quiet signage for corridor-facing edges
        edge_sign_key: str | None = None
        if is_corridor_edge and sign_counter is not None:
            edge_sign_key = _SIGN_KEYS[sign_counter[0] % len(_SIGN_KEYS)]
            sign_counter[0] += 1
            sign_w = min(4.2, max(2.6, bay_w * 0.92))
            sign_h = sign_w * 0.25
            s_bay = n_bays // 2
            sx = p0[0] + tx * ((s_bay + 0.5) * bay_w) + nx * 0.32
            sy = p0[1] + ty * ((s_bay + 0.5) * bay_w) + ny * 0.32
            # Subtle backing tablet + crisp UV-mapped quiet carved/brass/painted fascia sign
            add_box(f"ShopSignBack_{b.osm_id}_{ei}", (sign_w + 0.14, 0.10, sign_h + 0.12), (sx - nx * 0.04, sy - ny * 0.04, gnd_h - 0.04), mats.bronze_patina, rot_z=rot_z, collection=coll)
            add_uv_quad(
                f"ShopSign_{edge_sign_key}_{b.osm_id}_{ei}",
                width=sign_w,
                height=sign_h,
                loc=(sx + nx * 0.03, sy + ny * 0.03, gnd_h - 0.04),
                normal_xy=(nx, ny),
                material=mats.shop_signs[edge_sign_key],
                collection=coll,
            )

        # Upper-floor horizontal engineered-timber / limestone loggia deck slabs & railings
        for fi in range(n_upper):
            fz_bot = gnd_h + fi * floor_h
            fz_top = min(height, fz_bot + floor_h)
            spandrel_h = min(0.95, (fz_top - fz_bot) * 0.28) if not is_heritage else min(1.25, (fz_top - fz_bot) * 0.36)

            if is_heritage:
                _bm_add_box(bm, elen + 0.22, 0.58, spandrel_h, mid_x - nx * 0.22, mid_y - ny * 0.22, fz_bot + spandrel_h * 0.5, rot_z=rot_z, mat_idx=0)
                _bm_add_box(bm, elen + 0.32, 0.72, 0.18, mid_x - nx * 0.12, mid_y - ny * 0.12, fz_bot + spandrel_h + 0.05, rot_z=rot_z, mat_idx=1)
            else:
                # 2300 deep horizontal loggia slab & timber ceiling soffit
                _bm_add_box(bm, elen + 0.26, 0.96, 0.34, mid_x - nx * 0.28, mid_y - ny * 0.28, fz_bot + 0.14, rot_z=rot_z, mat_idx=1)
                _bm_add_box(bm, elen + 0.18, 0.42, spandrel_h * 0.75, mid_x - nx * 0.58, mid_y - ny * 0.58, fz_bot + 0.35 + spandrel_h * 0.35, rot_z=rot_z, mat_idx=0)

                # Recessed/projecting loggia balustrades, window-box planting & subtle drying linen laundry!
                if has_loggias and elen >= 7.0 and (fi >= 1 or archetype in (0, 2)):
                    bal_out = 0.52 if (fi % 2 == 1) else 0.12
                    if bal_out > 0.25:
                        _bm_add_box(bm, elen - 0.8, 0.78, 0.20, mid_x + nx * 0.24, mid_y + ny * 0.24, fz_bot + 0.12, rot_z=rot_z, mat_idx=1)
                    # Slim horizontal bronze/timber loggia guardrail
                    _bm_add_box(bm, elen - 0.8, 0.06, 0.06, mid_x + nx * (bal_out + 0.05), mid_y + ny * (bal_out + 0.05), fz_bot + 1.08, rot_z=rot_z, mat_idx=6)
                    _bm_add_box(bm, elen - 0.8, 0.05, 0.76, mid_x + nx * (bal_out + 0.04), mid_y + ny * (bal_out + 0.04), fz_bot + 0.64, rot_z=rot_z, mat_idx=10)
                    for bi in range(n_bays):
                        s = (bi + 0.5) * bay_w
                        px = p0[0] + tx * s + nx * (bal_out - 0.12)
                        py = p0[1] + ty * s + ny * (bal_out - 0.12)
                        bay_hash = (b.osm_id * 37 + ei * 17 + bi * 23 + fi * 11) % 100
                        # Irregular varied balcony planting (~34% of bays, asymmetric sizes & offsets — never checkerboard!)
                        if bay_hash < 34:
                            brng = random.Random(b.osm_id * 101 + ei * 31 + fi * 19 + bi * 7)
                            off_s = brng.uniform(-bay_w * 0.14, bay_w * 0.14)
                            box_w = bay_w * brng.uniform(0.32, 0.64)
                            bx_p = px + tx * off_s
                            by_p = py + ty * off_s
                            box_mat = 14 if (bay_hash % 3 == 0) else 3  # terracotta or limestone planter
                            _bm_add_box(bm, box_w, 0.34, brng.uniform(0.24, 0.34), bx_p, by_p, fz_bot + 0.40, rot_z=rot_z, mat_idx=box_mat)
                            _bm_add_organic_foliage(
                                bm, bx_p + nx * 0.14, by_p + ny * 0.14, fz_bot + brng.uniform(0.68, 0.84),
                                rx=min(0.74, box_w * 0.52), ry=brng.uniform(0.28, 0.44), rz=brng.uniform(0.24, 0.42),
                                seed=b.osm_id * 13 + ei * 7 + fi * 19 + bi, mat_idx=8, n_lobes=2,
                            )
                        # Subtle drying linen laundry hanging on recessed balcony lines on upper residential storeys!
                        elif has_laundry and fi >= 2 and 62 <= bay_hash < 78 and bay_w >= 3.0:
                            lx = p0[0] + tx * s + nx * (bal_out - 0.22)
                            ly = p0[1] + ty * s + ny * (bal_out - 0.22)
                            # Thin taut drying line
                            _bm_add_box(bm, bay_w * 0.68, 0.02, 0.02, lx, ly, fz_bot + 1.95, rot_z=rot_z, mat_idx=6)
                            # 2-3 softly draped muted linen garments/sheets (oat, pale sage, clay)
                            for li, (l_off, lw, lh) in enumerate(((-0.58, 0.52, 0.86), (0.04, 0.44, 0.72), (0.58, 0.48, 0.80))):
                                lmat = 11 + ((b.osm_id + fi + bi + li) % 3)
                                _bm_add_box(
                                    bm, lw, 0.05, lh,
                                    lx + tx * l_off, ly + ty * l_off, fz_bot + 1.93 - lh * 0.5,
                                    rot_z=rot_z + 0.04 * (li - 1),
                                    rot_x=math.radians(4.0 if li % 2 == 0 else -3.0),
                                    mat_idx=lmat,
                                )

        # Top cornice & parapet wall
        _bm_add_box(bm, elen + 0.45, 0.92, 0.44, mid_x - nx * 0.06, mid_y - ny * 0.06, height - 0.12, rot_z=rot_z, mat_idx=1)
        _bm_add_box(bm, elen + 0.25, 0.46, 1.02, mid_x - nx * 0.22, mid_y - ny * 0.22, height + 0.50, rot_z=rot_z, mat_idx=3 if not is_heritage else 0)

        # A3: Roofline engineered-timber pergola draped in lush green vines on 2300 mid-rise buildings!
        if not is_heritage and elen >= 6.0:
            perg_z = height + 2.75
            # Perimeter longitudinal timber pergola beam
            _bm_add_box(bm, elen - 0.4, 0.22, 0.26, mid_x - nx * 0.28, mid_y - ny * 0.28, perg_z, rot_z=rot_z, mat_idx=10)
            _bm_add_box(bm, elen - 0.4, 0.22, 0.26, mid_x - nx * 2.15, mid_y - ny * 2.15, perg_z, rot_z=rot_z, mat_idx=10)
            # Vertical timber posts supporting the pergola
            for bi in range(n_bays + 1):
                s = bi * bay_w
                px = p0[0] + tx * s - nx * 0.28
                py = p0[1] + ty * s - ny * 0.28
                _bm_add_box(bm, 0.22, 0.22, 2.35, px, py, height + 1.55, rot_z=rot_z, mat_idx=10)
            # Transverse cantilevered shading rafters + cascading roof pergola vines
            n_rafters = max(3, int(elen / 1.45))
            for ri in range(n_rafters):
                rs = (ri + 0.5) * (elen / n_rafters)
                rx = p0[0] + tx * rs - nx * 1.10
                ry = p0[1] + ty * rs - ny * 1.10
                _bm_add_box(bm, 0.12, 2.55, 0.20, rx, ry, perg_z + 0.14, rot_z=rot_z, mat_idx=10)
                v_hash = (ri * 29 + b.osm_id * 13 + ei * 7) % 100
                if v_hash < 48:
                    # Irregular organic trailing vine clusters (non-periodic spacing & varied cascade length!)
                    vrng = random.Random(b.osm_id * 29 + ei * 11 + ri * 7)
                    vx = p0[0] + tx * (rs + vrng.uniform(-0.35, 0.35)) - nx * vrng.uniform(0.32, 0.78)
                    vy = p0[1] + ty * (rs + vrng.uniform(-0.35, 0.35)) - ny * vrng.uniform(0.32, 0.78)
                    _bm_add_organic_foliage(
                        bm, vx, vy, perg_z + vrng.uniform(0.14, 0.34),
                        rx=vrng.uniform(0.55, 1.15), ry=vrng.uniform(0.45, 0.85), rz=vrng.uniform(0.24, 0.44),
                        seed=b.osm_id * 29 + ei * 11 + ri * 7, mat_idx=8, n_lobes=2,
                    )
                    if v_hash < 20:
                        _bm_add_organic_foliage(
                            bm, vx + nx * 0.44, vy + ny * 0.44, perg_z - vrng.uniform(0.30, 0.65),
                            rx=vrng.uniform(0.30, 0.54), ry=vrng.uniform(0.22, 0.38), rz=vrng.uniform(0.42, 0.78),
                            seed=b.osm_id * 41 + ei * 17 + ri * 5, mat_idx=8, n_lobes=2,
                        )

        # Vertical structural piers between bays:
        # Ground floor: bold pale-stone or rammed-earth arcade columns framing the deep cool arcade!
        # Upper floors: warm engineered-timber glulam columns (or weathered masonry on listed heritage)!
        for bi in range(n_bays + 1):
            s = bi * bay_w
            px = p0[0] + tx * s - nx * 0.22
            py = p0[1] + ty * s - ny * 0.22
            _bm_add_box(bm, pier_w * 1.16, 0.84, gnd_h, px, py, gnd_h * 0.5, rot_z=rot_z, mat_idx=3)
            # Small carved capital/abacus block atop each arcade pier
            if not is_heritage:
                _bm_add_box(bm, pier_w * 1.34, 0.96, 0.24, px, py, gnd_h - 0.52, rot_z=rot_z, mat_idx=1)
            _bm_add_box(bm, pier_w * 0.92, 0.72, height - gnd_h, px, py, gnd_h + (height - gnd_h) * 0.5, rot_z=rot_z, mat_idx=10 if not is_heritage else 0)

        # Per-bay ground-floor grocer produce crates, window mullions & sun-adapted external shutters!
        for bi in range(n_bays):
            s = (bi + 0.5) * bay_w
            bx = p0[0] + tx * s
            by = p0[1] + ty * s

            # Recessed ground-floor arcade shopfront mullion
            _bm_add_box(bm, 0.09, 0.12, gnd_h - 0.65, bx - nx * 2.10 if not is_heritage else bx - nx * 0.30, by - ny * 2.10 if not is_heritage else by - ny * 0.30, (gnd_h - 0.65) * 0.5, rot_z=rot_z, mat_idx=6)

            # A6: Populate grocer bays with vertical-farm produce crates under the shaded arcade!
            if edge_sign_key == "grocer" and (bi == n_bays // 2 or (n_bays >= 3 and bi == n_bays // 2 - 1)):
                _add_grocer_produce_crates(bm, bx, by, tx, ty, nx, ny, rot_z, mat_timber=10, mat_foliage=8, mat_terracotta=14, mat_sandstone=15)

            # Upper-floor window mullions + A3 sun-adapted external louvered timber shutters!
            win_w_clear = max(0.75, bay_w - pier_w - 0.16)
            for fi in range(n_upper):
                fz_bot = gnd_h + fi * floor_h
                fz_top = min(height - 0.3, fz_bot + floor_h)
                win_h = max(0.85, (fz_top - fz_bot) * 0.64)
                win_z = fz_bot + (fz_top - fz_bot) * 0.62
                win_recess = 0.78 if not is_heritage else 0.42
                _bm_add_box(bm, 0.09, 0.12, win_h, bx - nx * win_recess, by - ny * win_recess, win_z, rot_z=rot_z, mat_idx=6)

                bay_seed = (b.osm_id * 17 + ei * 31 + bi * 13 + fi * 7) % 20
                if not is_heritage:
                    # External louvered timber/ceramic shutters with organic per-bay state variety:
                    # Sunny SE-facing facades -> ~75% closed/half-closed; shaded facades -> ~20% closed;
                    # rest folded open at varied angles, with ~20% showing an ajar casement window leaf!
                    sh_recess = 0.24
                    if (is_sunny_side and bay_seed < 15) or ((not is_sunny_side) and bay_seed < 4):
                        leaf_w = win_w_clear * 0.485
                        # Varied shutter configurations: both flush, one cracked, half-open, both louvered ajar
                        for l_side in (-1.0, 1.0):
                            if bay_seed in (2, 7, 12) and l_side > 0:
                                ang_off = math.radians(36.0)
                                pull_out = 0.22
                            elif bay_seed in (5, 11) and l_side < 0:
                                ang_off = math.radians(-24.0)
                                pull_out = 0.16
                            elif bay_seed == 9:
                                ang_off = l_side * math.radians(16.0)
                                pull_out = 0.10
                            else:
                                ang_off = 0.0
                                pull_out = 0.0
                            lx = bx + tx * (l_side * leaf_w * 0.51) - nx * (sh_recess - pull_out)
                            ly = by + ty * (l_side * leaf_w * 0.51) - ny * (sh_recess - pull_out)
                            _bm_add_box(bm, leaf_w, 0.07, win_h + 0.04, lx, ly, win_z, rot_z=rot_z + ang_off, mat_idx=2)
                    else:
                        # Folded open shutters stacked cleanly at varied natural angles against the jamb piers
                        leaf_w = win_w_clear * 0.26
                        open_deg = 8.0 + (bay_seed % 5) * 7.0
                        for l_side in (-1.0, 1.0):
                            lx = bx + tx * (l_side * (win_w_clear * 0.42)) - nx * (sh_recess - 0.08)
                            ly = by + ty * (l_side * (win_w_clear * 0.42)) - ny * (sh_recess - 0.08)
                            _bm_add_box(bm, leaf_w, 0.11, win_h + 0.04, lx, ly, win_z, rot_z=rot_z + l_side * math.radians(open_deg), mat_idx=2)
                        # Ajar casement window catching a distinct tilted sky reflection on ~25% of open bays!
                        if bay_seed in (6, 10, 15, 18):
                            cas_w = win_w_clear * 0.44
                            cx_w = bx + tx * (cas_w * 0.46) - nx * (win_recess - 0.14)
                            cy_w = by + ty * (cas_w * 0.46) - ny * (win_recess - 0.14)
                            _bm_add_box(bm, cas_w, 0.05, win_h * 0.92, cx_w, cy_w, win_z, rot_z=rot_z + math.radians(26.0), mat_idx=4)
                            _bm_add_box(bm, cas_w + 0.04, 0.07, 0.06, cx_w, cy_w, win_z + win_h * 0.46, rot_z=rot_z + math.radians(26.0), mat_idx=6)
                else:
                    # Surviving listed heritage block: classical projecting stone hood cornice + varied roller blinds & ajar sashes
                    _bm_add_box(bm, bay_w - pier_w + 0.24, 0.36, 0.26, bx + nx * 0.08, by + ny * 0.08, win_z + win_h * 0.5 + 0.16, rot_z=rot_z, mat_idx=1)
                    if bay_seed in (1, 4, 7, 10, 13, 16, 18):
                        bh = win_h * (0.22 + 0.12 * (bay_seed % 5))
                        bz = win_z + win_h * 0.5 - bh * 0.5
                        _bm_add_box(bm, win_w_clear * 0.92, 0.04, bh, bx - nx * 0.44, by - ny * 0.44, bz, rot_z=rot_z, mat_idx=1)

        # Rainwater downpipe with hopper head on long facades
        if elen >= 7.5:
            dp_s = max(0.6, elen - 0.55)
            dpx = p0[0] + tx * dp_s + nx * 0.16
            dpy = p0[1] + ty * dp_s + ny * 0.16
            _bm_add_box(bm, 0.12, 0.12, height - 0.4, dpx, dpy, (height - 0.4) * 0.5, rot_z=rot_z, mat_idx=6)
            _bm_add_box(bm, 0.34, 0.22, 0.32, dpx, dpy, height - 0.65, rot_z=rot_z, mat_idx=6)

    # 3. Roofline variety: lush rooftop garden + timber penthouse (2300) or slate mansard (heritage)
    setback = poly.buffer(-2.6, join_style=2)
    if setback.geom_type == "Polygon" and setback.area > 75.0:
        if not is_heritage:
            _bm_extrude_poly(bm, poly.buffer(-1.0, join_style=2), height, height + 0.55, wall_mat_idx=8, roof_mat_idx=8)
            attic_h = rng.uniform(2.6, 3.8)
            _bm_extrude_poly(bm, setback, height, height + attic_h, wall_mat_idx=10, roof_mat_idx=9)
        else:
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


def _build_programmable_glass_panel(
    name: str,
    loc: tuple[float, float, float],
    normal_xy: tuple[float, float],
    sign_mat: bpy.types.Material,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    """Build ONE slow, calm, low-contrast programmable-glass civic info panel per street:
    slim patinated-bronze architectural monolith with flush smoked-glass display face (zero neon)."""
    nx, ny = normal_xy
    nlen = max(math.hypot(nx, ny), 1e-6)
    nx, ny = nx / nlen, ny / nlen
    rot_z = math.atan2(nx, -ny)  # local +X along panel face tangent, local -Y = normal_xy
    x, y, z = loc
    # Honed Portland stone footing plinth + slim dark bronze monolith frame
    add_box(f"{name}_Plinth", (1.38, 0.34, 0.24), (x, y, z + 0.12), mats.granite_kerb, rot_z=rot_z, collection=coll)
    add_box(f"{name}_Frame", (1.28, 0.12, 2.15), (x, y, z + 1.30), mats.bronze_patina, rot_z=rot_z, collection=coll)
    # Double-sided low-contrast programmable-glass civic face
    for side in (1.0, -1.0):
        add_uv_quad(
            f"{name}_Glass_{'F' if side > 0 else 'B'}",
            width=1.14,
            height=0.76,
            loc=(x + nx * (0.068 * side), y + ny * (0.068 * side), z + 1.62),
            normal_xy=(nx * side, ny * side),
            material=sign_mat,
            collection=coll,
        )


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
        corridor_pts = [(10.0, 4.0), (-35.0, 8.0), (-80.0, 14.0), (-118.0, 24.0), (-155.0, 34.0)]
    elif clip_u == "B":
        focus = Point(-315.0, 76.0)
        detail_radius = 265.0
        max_radius = 580.0
        corridor_pts = [(-175.0, 40.0), (-225.0, 54.0), (-275.0, 67.0), (-325.0, 79.0), (-380.0, 92.0), (-435.0, 102.0)]
    elif clip_u == "C":
        focus = Point(-560.0, 115.0)
        detail_radius = 230.0
        max_radius = 580.0
        corridor_pts = [(-475.0, 108.0), (-515.0, 115.0), (-555.0, 118.0), (-590.0, 112.0)]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    excl_union = unary_union(exclude_footprints) if exclude_footprints else None

    detailed_count = 0
    distant_count = 0
    sign_counter = [0]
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
            obj = _build_detailed_2300_building(b, height, mats, coll, corridor_pts=corridor_pts, sign_counter=sign_counter)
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

    # A6: Place ONE calm, slow, low-contrast programmable-glass civic info panel per street
    if clip_u == "A":
        _build_programmable_glass_panel(
            "CivicPanel_BankPoultry", (-62.5, 16.8, 0.0), (0.85, -0.52),
            mats.shop_signs["prog_glass_bank"], mats, coll,
        )
    elif clip_u == "B":
        _build_programmable_glass_panel(
            "CivicPanel_CheapsideBow", (-296.5, 82.6, 0.0), (0.55, -0.84),
            mats.shop_signs["prog_glass_cheapside"], mats, coll,
        )
    else:
        _build_programmable_glass_panel(
            "CivicPanel_StPaulsGate", (-559.5, 118.4, 0.0), (0.65, -0.76),
            mats.shop_signs["prog_glass_stpauls"], mats, coll,
        )

    print(
        f"Built {detailed_count} detailed 3D 2300 buildings and {distant_count} distant blocks (clip {clip_u})",
        flush=True,
    )
    return coll
