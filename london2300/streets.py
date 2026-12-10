"""Level shared-space streets, York-stone pedestrian paving, granite setts, drainage channels,
and the daylit Walbrook stone rill with running water and flush footbridges.
"""

from __future__ import annotations

import math

import bmesh
import bpy
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union

from .geo import OsmData, is_above_ground
from .materials import MaterialPalette
from .scene_utils import add_box, add_polygon_surface, get_collection, link_obj

SHARED_SPACE_HIGHWAYS = {"primary", "secondary", "tertiary", "unclassified", "residential"}

# Daylit Walbrook centreline curving across Bank junction's south side ~3m north of Mansion House podium
WALBROOK_POINTS = [
    (-56.0, -3.5),
    (-41.0, -0.5),
    (-26.0, -1.2),
    (-11.0, -4.8),
    (5.0, -11.5),
    (20.0, -21.0),
]


def _iter_polys(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if not g.is_empty and g.area > 0.5]
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(_iter_polys(g))
        return out
    return []


def _sample_polyline(line: LineString, step: float = 0.65) -> list[tuple[float, float, float, float, float]]:
    """Sample a LineString evenly, returning (x, y, tx, ty, s) at each station."""
    total = line.length
    n = max(4, int(math.ceil(total / step)))
    pts = []
    for i in range(n + 1):
        s = total * i / n
        p = line.interpolate(s)
        pts.append((float(p.x), float(p.y), s))
    out = []
    for i, (x, y, s) in enumerate(pts):
        p_prev = pts[max(0, i - 1)]
        p_next = pts[min(n, i + 1)]
        dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        L = max(math.hypot(dx, dy), 1e-6)
        out.append((x, y, dx / L, dy / L, s))
    return out


def _build_walbrook_channel(
    walbrook_line: LineString,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    """Build a recessed 3D stone rill (~1.05 m wide, 0.32 m deep) with dressed stone coping,
    wet river-cobble bed, flowing rippled water surface, bronze weir baffles, and flush footbridges."""
    stations = _sample_polyline(walbrook_line, step=0.60)
    half_w = 0.55     # 1.10 m clear water channel width
    coping_w = 0.26   # dressed Portland/granite coping on each side
    bed_z = -0.38
    water_z = -0.09
    coping_z = 0.045

    # 1. Stone channel coping walls & recessed vertical linings (single combined BMesh)
    bm_stone = bmesh.new()
    # Cross-section profile (offset from centreline, z) from left outer kerb -> channel -> right outer kerb
    profile = [
        (-half_w - coping_w, 0.0),
        (-half_w - coping_w, coping_z),
        (-half_w, coping_z),
        (-half_w, water_z + 0.03),
        (-half_w, bed_z),
        (half_w, bed_z),
        (half_w, water_z + 0.03),
        (half_w, coping_z),
        (half_w + coping_w, coping_z),
        (half_w + coping_w, 0.0),
    ]
    rings = []
    for x, y, tx, ty, _ in stations:
        nx, ny = -ty, tx
        ring = [bm_stone.verts.new((x + nx * off, y + ny * off, z)) for off, z in profile]
        rings.append(ring)

    n_prof = len(profile)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(n_prof - 1):
            f = bm_stone.faces.new((r0[k], r1[k], r1[k + 1], r0[k + 1]))
            # Index 0 = coping & dry upper wall, Index 1 = wet darkened waterline walls & river-cobble bed
            f.material_index = 1 if k in (3, 4, 5) else 0
    # End caps (dark weir openings at both ends)
    for end_ring, rev in ((rings[0], False), (rings[-1], True)):
        quad = (end_ring[2], end_ring[4], end_ring[5], end_ring[7])
        f = bm_stone.faces.new(tuple(reversed(quad)) if rev else quad)
        f.material_index = 1

    bmesh.ops.recalc_face_normals(bm_stone, faces=bm_stone.faces)
    mesh_stone = bpy.data.meshes.new("Walbrook_StoneRill")
    bm_stone.to_mesh(mesh_stone)
    bm_stone.free()
    mesh_stone.materials.append(mats.portland_dark)
    mesh_stone.materials.append(mats.walbrook_bed)
    obj_stone = bpy.data.objects.new("Walbrook_StoneRill", mesh_stone)
    link_obj(obj_stone, coll)

    # 2. Rippled clear running water surface (finely subdivided ribbon at z = -0.09 m)
    bm_w = bmesh.new()
    n_across = 5
    w_rows = []
    for x, y, tx, ty, s in stations:
        nx, ny = -ty, tx
        row = []
        for j in range(n_across + 1):
            u = -1.0 + 2.0 * j / n_across
            off = u * (half_w - 0.01)
            # Subtle organic physical ripple profile across the stream
            dz = 0.008 * math.sin(s * 3.1 + u * 2.2) + 0.004 * math.cos(s * 6.7 - u * 3.5)
            row.append(bm_w.verts.new((x + nx * off, y + ny * off, water_z + dz)))
        w_rows.append(row)
    for i in range(len(w_rows) - 1):
        for j in range(n_across):
            bm_w.faces.new((w_rows[i][j], w_rows[i + 1][j], w_rows[i + 1][j + 1], w_rows[i][j + 1]))
    bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
    mesh_w = bpy.data.meshes.new("Walbrook_RunningWater")
    bm_w.to_mesh(mesh_w)
    bm_w.free()
    mesh_w.shade_smooth()
    mesh_w.materials.append(mats.walbrook_water)
    obj_w = bpy.data.objects.new("Walbrook_RunningWater", mesh_w)
    link_obj(obj_w, coll)

    # 3. Flush stone-and-bronze pedestrian footbridges + submerged bronze weir grates
    total_len = walbrook_line.length
    bridge_fracs = (0.22, 0.44, 0.64, 0.84)
    for bi, frac in enumerate(bridge_fracs):
        s = total_len * frac
        p = walbrook_line.interpolate(s)
        p2 = walbrook_line.interpolate(min(total_len, s + 0.5))
        tx, ty = float(p2.x - p.x), float(p2.y - p.y)
        L = max(math.hypot(tx, ty), 1e-6)
        tx, ty = tx / L, ty / L
        rot_z = math.atan2(ty, tx)
        bx, by = float(p.x), float(p.y)
        bridge_w = 2.8 if bi == 1 else 2.2
        span = (half_w + coping_w) * 2.0 + 0.14
        # Slightly arched York-stone / Portland deck slab spanning cleanly across coping
        add_box(
            f"Walbrook_BridgeDeck_{bi}",
            (bridge_w, span, 0.09),
            (bx, by, 0.035),
            mats.portland_clean,
            rot_z=rot_z,
            bevel=0.015,
            collection=coll,
        )
        # Low bronze side edge trims (12 cm kerb guards)
        for side in (-1.0, 1.0):
            ex = bx + tx * (side * (bridge_w * 0.5 - 0.05))
            ey = by + ty * (side * (bridge_w * 0.5 - 0.05))
            add_box(
                f"Walbrook_BridgeTrim_{bi}_{'L' if side < 0 else 'R'}",
                (0.08, span + 0.06, 0.13),
                (ex, ey, 0.075),
                mats.bronze_satin,
                rot_z=rot_z,
                collection=coll,
            )

    # Subtle bronze weir baffles / leaf-catch grates inside the channel
    for wi, frac in enumerate((0.12, 0.39, 0.69, 0.91)):
        s = total_len * frac
        p = walbrook_line.interpolate(s)
        p2 = walbrook_line.interpolate(min(total_len, s + 0.5))
        rot_z = math.atan2(float(p2.y - p.y), float(p2.x - p.x))
        add_box(
            f"Walbrook_Weir_{wi}",
            (0.14, half_w * 1.96, 0.19),
            (float(p.x), float(p.y), bed_z + 0.095),
            mats.cast_iron_grate,
            rot_z=rot_z,
            collection=coll,
        )


def animate_walbrook(mats: MaterialPalette, t_sec: float) -> None:
    """Scroll the Walbrook running-water ripple shader smoothly along the stream at time t_sec."""
    nt = mats.walbrook_water.node_tree
    mp = nt.nodes.get("FlowMapping")
    if mp is not None:
        # Gentle 0.55 m/s water flow
        mp.inputs["Location"].default_value = (t_sec * 0.55, t_sec * 0.22, 0.0)


def build_streets(
    osm: OsmData,
    mats: MaterialPalette,
    landmark_footprints: list[Polygon] | None = None,
    clip: str = "A",
) -> tuple[bpy.types.Collection, LineString | None]:
    """Build the kerbless 2300 ground plane, granite-sett ribbons, drainage borders,
    and (for Clip A) the recessed 3D daylit Walbrook stone channel."""
    coll = get_collection("Streets")
    clip_u = clip.upper()

    if clip_u == "A":
        walbrook_line: LineString | None = LineString(WALBROOK_POINTS)
        # Cut the recessed channel cleanly out of the flat ground & granite setts (no z-fighting!)
        walbrook_cutout = walbrook_line.buffer(0.55, cap_style=2, join_style=2)
        ground_poly = box(-700.0, -420.0, 820.0, 480.0).difference(walbrook_cutout)
        clip_zone = box(-420.0, -260.0, 380.0, 260.0)
    else:
        walbrook_line = None
        walbrook_cutout = None
        ground_poly = box(-1180.0, -380.0, 120.0, 460.0)
        clip_zone = box(-960.0, -200.0, -100.0, 340.0)

    # 1. Broad pale York-stone pedestrian ground covering the scene bbox
    for idx, poly in enumerate(_iter_polys(ground_poly)):
        add_polygon_surface(f"Ground_YorkStone_{idx}", poly, z=0.0, material=mats.york_stone, collection=coll)

    # 2. Shared-space granite-sett carriageway ribbons from real OSM streets
    road_buffers = []
    for st in osm.streets:
        if st.highway not in SHARED_SPACE_HIGHWAYS:
            continue
        if not st.line.intersects(clip_zone):
            continue
        half_w = max(2.2, min(4.8, st.width * 0.36))
        road_buffers.append(st.line.buffer(half_w, cap_style=1, join_style=1))

    if road_buffers:
        roads_union = unary_union(road_buffers).intersection(clip_zone)

        # Keep at least 2.0m of clear York-stone footway around all above-ground buildings
        bldg_polys = [
            b.polygon.buffer(2.0, join_style=2)
            for b in osm.buildings
            if is_above_ground(b) and b.polygon.intersects(clip_zone)
        ]
        if landmark_footprints:
            bldg_polys.extend(p.buffer(2.2, join_style=2) for p in landmark_footprints)

        # Also keep granite setts comfortably clear of the Walbrook coping in Clip A
        if walbrook_line is not None:
            bldg_polys.append(walbrook_line.buffer(1.45, cap_style=2, join_style=2))

        bldg_union = unary_union(bldg_polys)
        roads_clean = roads_union.difference(bldg_union).simplify(0.25, preserve_topology=True)

        # Subtle dark-stone drainage channel border around the level granite setts
        drain_border = roads_clean.buffer(0.28, join_style=2).difference(roads_clean)
        if walbrook_cutout is not None:
            drain_border = drain_border.difference(walbrook_cutout)
        for idx, poly in enumerate(_iter_polys(drain_border)):
            add_polygon_surface(f"Street_DrainChannel_{idx}", poly, z=0.005, material=mats.drainage_stone, collection=coll)

        for idx, poly in enumerate(_iter_polys(roads_clean)):
            add_polygon_surface(f"Street_GraniteSetts_{idx}", poly, z=0.010, material=mats.granite_setts, collection=coll)

    # 3. Recessed 3D daylit Walbrook rill with running water & pedestrian footbridges (Clip A only)
    if walbrook_line is not None:
        _build_walbrook_channel(walbrook_line, mats, coll)

    return coll, walbrook_line
