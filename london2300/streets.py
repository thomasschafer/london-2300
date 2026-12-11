"""2300 single-level wall-to-wall shared stone streets:
- No raised kerbs or carriageway: flush pale worn York-stone slabs and pale granite setts
- 26 cm granite-lined drainage rill with periodic flush slotted grates
- Daylit Walbrook stone channel (~1.8 m wide water) near Mansion House with carved stone
  seating steps descending to the stream and flush stone-and-bronze footbridges.
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import split, unary_union

from .geo import OsmData, is_above_ground
from .materials import MaterialPalette
from .scene_utils import add_box, add_polygon_surface, get_collection, link_obj

SHARED_SPACE_HIGHWAYS = {"primary", "secondary", "tertiary", "unclassified", "residential"}

# Daylit Walbrook centreline emerging cleanly east of Mansion House's west stair across the
# sunlit Mansion House / Bank plaza (zero clipping against Mansion House's projecting stairs!)
WALBROOK_POINTS = [
    (-29.5, -1.6),
    (-16.0, -2.5),
    (-2.0, -5.5),
    (12.0, -10.4),
    (26.0, -18.2),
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
) -> tuple[Polygon, list[tuple[float, float, float, float]]]:
    """Build the daylit Walbrook as a 1.80 m wide sunlit running-water stone channel with a crisp
    18 cm north drop (keeping the entire sparkling water surface visible from eye level across Bank
    junction!) and broad carved pale Portland-stone waterside seating steps rising on the south
    (Mansion House) bank facing the water and sunlit plaza, plus flush footbridges and bronze weirs."""
    stations = _sample_polyline(walbrook_line, step=0.60)
    half_w = 0.90      # 1.80 m clear water channel width (A7: 1.5-2 m channel)
    coping_w = 0.28
    s_ledge_w = 0.54   # South-bank waterside footrest step (z = -0.08 m, just 10 cm above sparkling stream!)
    s_seat_w = 0.62    # South-bank carved pale-stone seating terrace (z = +0.34 m -> 42 cm comfortable seat height!)

    water_z = -0.18    # Brightly visible from eye level across Bank junction!
    bed_z = -0.48
    z_ledge = -0.08
    z_seat = 0.34

    # Offset along north normal (-ty, tx): negative = south (Mansion House side), positive = north (Bank plaza side)
    south_outer = -(half_w + s_ledge_w + s_seat_w + 0.08)
    north_outer = +(half_w + coping_w)

    profile = [
        (south_outer, 0.0),
        (south_outer, z_seat),
        (-(half_w + s_ledge_w), z_seat),
        (-(half_w + s_ledge_w), z_ledge),
        (-half_w, z_ledge),
        (-half_w, water_z + 0.03),
        (-half_w, bed_z),
        (half_w, bed_z),
        (half_w, water_z + 0.03),
        (half_w, 0.015),
        (north_outer, 0.015),
        (north_outer, 0.0),
    ]

    bm_stone = bmesh.new()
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
            # 0 = pale carved Portland seating steps & coping, 1 = wet darkened waterline & cobble riverbed
            f.material_index = 1 if k in (5, 6, 7) else 0

    for end_ring, rev in ((rings[0], False), (rings[-1], True)):
        for quad in (
            (end_ring[0], end_ring[1], end_ring[2], end_ring[3]),
            (end_ring[4], end_ring[6], end_ring[7], end_ring[9]),
        ):
            try:
                f = bm_stone.faces.new(tuple(reversed(quad)) if rev else quad)
                f.material_index = 0 if quad[0] is end_ring[0] else 1
            except ValueError:
                pass

    bmesh.ops.recalc_face_normals(bm_stone, faces=bm_stone.faces)
    mesh_stone = bpy.data.meshes.new("Walbrook_SteppedChannel")
    bm_stone.to_mesh(mesh_stone)
    bm_stone.free()
    mesh_stone.materials.append(mats.portland_clean)
    mesh_stone.materials.append(mats.walbrook_bed)
    obj_stone = bpy.data.objects.new("Walbrook_SteppedChannel", mesh_stone)
    link_obj(obj_stone, coll)

    # 2. Rippled clear running water ribbon at z = water_z (-0.18 m — catches sky & sun reflections clearly!)
    bm_w = bmesh.new()
    n_across = 7
    w_rows = []
    for x, y, tx, ty, s in stations:
        nx, ny = -ty, tx
        row = []
        for j in range(n_across + 1):
            u = -1.0 + 2.0 * j / n_across
            off = u * (half_w - 0.015)
            dz = 0.012 * math.sin(s * 2.9 + u * 2.4) + 0.006 * math.cos(s * 6.2 - u * 3.8)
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

    # 3. Flush carved pale-stone & satin-bronze footbridges spanning cleanly across the water channel
    total_len = walbrook_line.length
    span_center_off = 0.5 * (-(half_w + s_ledge_w) + north_outer)
    full_span = (north_outer + half_w + s_ledge_w) + 0.24
    for bi, frac in enumerate((0.22, 0.62, 0.90)):
        s = total_len * frac
        p = walbrook_line.interpolate(s)
        p2 = walbrook_line.interpolate(min(total_len, s + 0.5))
        tx, ty = float(p2.x - p.x), float(p2.y - p.y)
        L = max(math.hypot(tx, ty), 1e-6)
        tx, ty = tx / L, ty / L
        nx, ny = -ty, tx
        rot_z = math.atan2(ty, tx)
        bx = float(p.x) + nx * span_center_off
        by = float(p.y) + ny * span_center_off
        bridge_w = 2.6 if bi == 1 else 2.2
        add_box(
            f"Walbrook_BridgeDeck_{bi}",
            (bridge_w, full_span, 0.11),
            (bx, by, -0.025),
            mats.portland_clean,
            rot_z=rot_z,
            bevel=0.015,
            collection=coll,
        )
        for side in (-1.0, 1.0):
            ex = bx + tx * (side * (bridge_w * 0.5 - 0.05))
            ey = by + ty * (side * (bridge_w * 0.5 - 0.05))
            add_box(
                f"Walbrook_BridgeTrim_{bi}_{'L' if side < 0 else 'R'}",
                (0.08, full_span + 0.04, 0.10),
                (ex, ey, 0.065),
                mats.bronze_satin,
                rot_z=rot_z,
                collection=coll,
            )

    for wi, frac in enumerate((0.12, 0.38, 0.72, 0.94)):
        s = total_len * frac
        p = walbrook_line.interpolate(s)
        p2 = walbrook_line.interpolate(min(total_len, s + 0.5))
        rot_z = math.atan2(float(p2.y - p.y), float(p2.x - p.x))
        add_box(
            f"Walbrook_Weir_{wi}",
            (0.16, half_w * 1.96, 0.22),
            (float(p.x), float(p.y), bed_z + 0.11),
            mats.cast_iron_grate,
            rot_z=rot_z,
            collection=coll,
        )

    # 5. Clean ground cutout strictly around the sunken water + waterside footrest ledge (simplified for robust meshing!)
    left_pts = []
    right_pts = []
    for x, y, tx, ty, _ in stations:
        nx, ny = -ty, tx
        left_pts.append((x + nx * (half_w + 0.02), y + ny * (half_w + 0.02)))
        right_pts.append((x + nx * (-(half_w + s_ledge_w + 0.02)), y + ny * (-(half_w + s_ledge_w + 0.02))))
    cutout_poly = Polygon(left_pts + list(reversed(right_pts))).buffer(0.0).simplify(0.04, preserve_topology=True)

    # 6. Seated visitors on the raised carved SOUTH-bank stone terrace (seat z=+0.34 m, feet on z=-0.08 m ledge)
    # facing NORTH right across the 1.8 m sparkling Walbrook stream toward Bank junction!
    seating_spots: list[tuple[float, float, float, float]] = []
    for frac in (0.34, 0.43, 0.52, 0.76):
        s = total_len * frac
        p = walbrook_line.interpolate(s)
        p2 = walbrook_line.interpolate(min(total_len, s + 0.5))
        tx, ty = float(p2.x - p.x), float(p2.y - p.y)
        L = max(math.hypot(tx, ty), 1e-6)
        tx, ty = tx / L, ty / L
        nx, ny = -ty, tx  # north
        # Pelvis sits on raised carved bench terrace (-(half_w + s_ledge_w + 0.20)), feet plant on waterside ledge (z_ledge = -0.08 m)
        off = -(half_w + s_ledge_w + 0.16)
        sx = float(p.x) + nx * off
        sy = float(p.y) + ny * off
        heading = math.atan2(nx, -ny)
        seating_spots.append((sx, sy, z_ledge, heading))

    return cutout_poly, seating_spots


def animate_walbrook(mats: MaterialPalette, t_sec: float) -> None:
    """Scroll the Walbrook running-water ripple shader smoothly along the stream at time t_sec."""
    nt = mats.walbrook_water.node_tree
    mp = nt.nodes.get("FlowMapping")
    if mp is not None:
        mp.inputs["Location"].default_value = (t_sec * 0.55, t_sec * 0.22, 0.0)


def _build_flush_drainage_rills(
    roads_geom,
    focus_pt: Point,
    walbrook_cutout,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    detail_radius: float = 135.0,
) -> None:
    """Build a level 2300 single-surface street edge: NO raised kerbs!
    Places a 26 cm wide flush granite-lined drainage rill framed by level bevelled granite margin
    stones and periodic flush slotted bronze/cast-iron drainage grates along the transition between
    worn pale slabs and pale granite setts."""
    bm_rill = bmesh.new()
    # Slots: 0=granite_kerb (flush bevelled granite rill cheek stones), 1=drainage_stone (dished dark granite rill), 2=cast_iron_grate
    rng = random.Random(230088)

    def _add_oriented_block(cx, cy, cz, sx, sy, sz, rot_z, mat_idx):
        ret = bmesh.ops.create_cube(bm_rill, size=1.0)
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        faces = set()
        for v in ret["verts"]:
            lx, ly, lz = v.co.x * sx, v.co.y * sy, v.co.z * sz
            v.co.x = cx + lx * cr - ly * sr
            v.co.y = cy + lx * sr + ly * cr
            v.co.z = cz + lz
            for f in v.link_faces:
                faces.add(f)
        for f in faces:
            f.material_index = mat_idx

    rill_w = 0.26   # 26 cm granite-lined drainage rill (A4: 20-30 cm)
    cheek_w = 0.075 # narrow flush granite border strips framing the rill (zero height step!)
    seg_count = 0

    for poly in _iter_polys(roads_geom):
        rings = [poly.exterior] + list(poly.interiors)
        for ring in rings:
            line = LineString(ring.coords)
            if line.distance(focus_pt) > detail_radius:
                continue
            L = line.length
            if L < 2.0:
                continue
            coords = list(ring.coords)
            area2 = sum(
                coords[i][0] * coords[(i + 1) % len(coords)][1]
                - coords[(i + 1) % len(coords)][0] * coords[i][1]
                for i in range(len(coords) - 1)
            )
            out_sign = 1.0 if area2 > 0 else -1.0
            if ring is not poly.exterior:
                out_sign = -out_sign

            step = 1.05
            n_seg = max(3, int(round(L / step)))
            seg_len = L / n_seg
            for i in range(n_seg):
                s0 = i * seg_len
                s1 = (i + 1) * seg_len
                sm = 0.5 * (s0 + s1)
                pm = line.interpolate(sm)
                if pm.distance(focus_pt) > detail_radius:
                    continue
                if walbrook_cutout is not None and walbrook_cutout.buffer(0.85).contains(pm):
                    continue
                p0 = line.interpolate(s0)
                p1 = line.interpolate(s1)
                dx, dy = float(p1.x - p0.x), float(p1.y - p0.y)
                elen = math.hypot(dx, dy)
                if elen < 0.25:
                    continue
                tx, ty = dx / elen, dy / elen
                nx, ny = out_sign * ty, -out_sign * tx
                rot_z = math.atan2(ty, tx)
                mx, my = float(pm.x), float(pm.y)
                dz_j = rng.uniform(-0.0012, 0.0012)

                # Flush granite cheek strips framing the 26 cm drainage rill (only 6 mm proud of z=0, zero kerb!)
                for side in (-1.0, 1.0):
                    off = side * (rill_w * 0.5 + cheek_w * 0.48)
                    _add_oriented_block(mx + nx * off, my + ny * off, 0.003 + dz_j, elen - 0.008, cheek_w, 0.009, rot_z, mat_idx=0)

                # Recessed 26 cm granite-lined drainage rill centre + periodic flush slotted grates every ~13 m
                if i % 13 == 4:
                    _add_oriented_block(mx, my, 0.004, min(0.54, elen - 0.02), rill_w * 0.92, 0.008, rot_z, mat_idx=2)
                else:
                    _add_oriented_block(mx, my, 0.002 + dz_j * 0.5, elen - 0.008, rill_w, 0.006, rot_z, mat_idx=1)
                seg_count += 1

    if seg_count > 0:
        bmesh.ops.recalc_face_normals(bm_rill, faces=bm_rill.faces)
        mesh = bpy.data.meshes.new("Street_FlushDrainageRills")
        bm_rill.to_mesh(mesh)
        bm_rill.free()
        mesh.materials.append(mats.granite_kerb)
        mesh.materials.append(mats.drainage_stone)
        mesh.materials.append(mats.cast_iron_grate)
        obj = bpy.data.objects.new("Street_FlushDrainageRills", mesh)
        link_obj(obj, coll)
    else:
        bm_rill.free()


def build_streets(
    osm: OsmData,
    mats: MaterialPalette,
    landmark_footprints: list[Polygon] | None = None,
    clip: str = "A",
) -> tuple[bpy.types.Collection, LineString | None, list[tuple[float, float, float, float]]]:
    """Build the single-level wall-to-wall 2300 shared stone street (worn pale York-stone slabs +
    flush pale granite setts + 26 cm granite-lined drainage rill, zero kerbs) and, for Clip A,
    the 1.8 m daylit stepped Walbrook stone channel near Mansion House.

    Returns `(collection, walbrook_line, walbrook_seating_spots)`."""
    coll = get_collection("Streets")
    clip_u = clip.upper()
    walbrook_seating: list[tuple[float, float, float, float]] = []

    if clip_u == "A":
        walbrook_line: LineString | None = LineString(WALBROOK_POINTS)
        walbrook_cutout, walbrook_seating = _build_walbrook_channel(walbrook_line, mats, coll)
        # Split the broad ground plane along the extended Walbrook line BEFORE subtracting the cutout
        # so neither ground half has an interior hole (100% immune to ear-clipping tessellation drops!)
        gb = box(-700.0, -420.0, 820.0, 480.0)
        div_line = LineString([(-710.0, WALBROOK_POINTS[0][1])] + WALBROOK_POINTS + [(830.0, WALBROOK_POINTS[-1][1])])
        ground_polys = []
        for half in split(gb, div_line).geoms:
            ground_polys.extend(_iter_polys(half.difference(walbrook_cutout)))
        clip_zone = box(-420.0, -260.0, 380.0, 260.0)
        focus_pt = Point(-8.0, 8.0)
    elif clip_u == "B":
        walbrook_line = None
        walbrook_cutout = None
        ground_polys = [box(-1180.0, -380.0, 120.0, 460.0)]
        clip_zone = box(-960.0, -200.0, -100.0, 340.0)
        focus_pt = Point(-310.0, 76.0)
    else:
        walbrook_line = None
        walbrook_cutout = None
        ground_polys = [box(-1180.0, -380.0, 120.0, 460.0)]
        clip_zone = box(-960.0, -200.0, -100.0, 340.0)
        focus_pt = Point(-575.0, 108.0)

    # 1. Broad pale worn York-stone slabs covering the entire level ground plane (Z = 0.0)
    for idx, poly in enumerate(ground_polys):
        add_polygon_surface(f"Ground_YorkStone_{idx}", poly, z=0.0, material=mats.york_stone, collection=coll)

    # 2. Flush pale granite-sett central shared surface (completely level, zero raised kerb!)
    road_buffers = []
    for st in osm.streets:
        if st.highway not in SHARED_SPACE_HIGHWAYS:
            continue
        if not st.line.intersects(clip_zone):
            continue
        half_w = max(2.2, min(4.8, st.width * 0.36))
        road_buffers.append(st.line.buffer(half_w, cap_style=1, join_style=1, quad_segs=10))

    if road_buffers:
        roads_union = unary_union(road_buffers).intersection(clip_zone)

        bldg_polys = [
            b.polygon.buffer(2.0, join_style=1, quad_segs=8)
            for b in osm.buildings
            if is_above_ground(b) and b.polygon.intersects(clip_zone)
        ]
        if landmark_footprints:
            bldg_polys.extend(p.buffer(2.2, join_style=1, quad_segs=8) for p in landmark_footprints)

        if walbrook_cutout is not None:
            bldg_polys.append(walbrook_cutout.buffer(1.2, join_style=1))

        bldg_union = unary_union(bldg_polys)
        roads_clean = (
            roads_union.difference(bldg_union)
            .buffer(-0.42, join_style=1, quad_segs=8)
            .buffer(0.42, join_style=1, quad_segs=8)
            .simplify(0.06, preserve_topology=True)
        )

        # Flush 26 cm granite-lined drainage rills (NO raised kerbs!)
        _build_flush_drainage_rills(roads_clean, focus_pt, walbrook_cutout, mats, coll, detail_radius=135.0)

        # Flush pale granite setts sitting level inside the drainage rill (z = 0.002 m — completely level!)
        roads_inset = roads_clean.buffer(-0.16, join_style=1, quad_segs=8)
        for idx, poly in enumerate(_iter_polys(roads_inset)):
            add_polygon_surface(f"Street_GraniteSetts_{idx}", poly, z=0.002, material=mats.granite_setts, collection=coll)

    # 3. A6: Faint flush wayfinding light lines inlaid in the stone paving at junctions & Bank station entrances
    _build_wayfinding_inlays(mats, coll, clip_u)

    return coll, walbrook_line, walbrook_seating


def _bm_box_rot(bm: bmesh.types.BMesh, sx: float, sy: float, sz: float, cx: float, cy: float, cz: float, rot_z: float, mat_idx: int = 0) -> None:
    ret = bmesh.ops.create_cube(bm, size=1.0)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    faces = set()
    for v in ret["verts"]:
        lx, ly, lz = v.co.x * sx, v.co.y * sy, v.co.z * sz
        v.co.x = cx + lx * cr - ly * sr
        v.co.y = cy + lx * sr + ly * cr
        v.co.z = cz + lz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx


def _build_wayfinding_inlays(mats: MaterialPalette, coll: bpy.types.Collection, clip: str) -> None:
    """Thin (4 cm) recessed brass-edged warm-white wayfinding strips inlaid flush into the York stone
    at Bank junction, Bank station entrances, Cheapside crossings, and St Paul's approach."""
    if clip == "A":
        paths = [
            # Bank junction pedestrian flow lines guiding between Bank station, Mansion House & Poultry
            [(46.0, 2.0), (14.0, 4.0), (-24.0, 7.5), (-76.0, 12.0), (-155.0, 34.0)],
            # Branch to Bank station NW & NE entrances
            [(14.0, 4.0), (18.0, 16.5), (28.0, 21.0)],
            [(-24.0, 7.5), (-18.0, 19.0), (-6.0, 24.5)],
            # Branch toward Walbrook channel / Mansion House forecourt
            [(14.0, 4.0), (8.0, -10.5), (-8.0, -18.5)],
        ]
    elif clip == "B":
        paths = [
            # Cheapside pedestrian wayfinding spine + branch into Bow Lane / St Mary-le-Bow forecourt
            [(-155.0, 34.0), (-260.0, 62.0), (-340.0, 81.5), (-470.0, 108.0)],
            [(-328.0, 79.0), (-325.0, 68.0)],
            [(-275.0, 66.0), (-278.0, 78.0)],
        ]
    else:
        paths = [
            # West Cheapside into St Paul's Churchyard NE gate & Paternoster Walk
            [(-470.0, 108.0), (-535.0, 118.0), (-566.0, 114.0), (-584.0, 105.0)],
            [(-535.0, 118.0), (-548.0, 134.0)],
        ]

    bm = bmesh.new()
    # Slot 0 = bronze_patina (flush 7 cm casing), Slot 1 = wayfinding_inlay (3.2 cm warm-amber hairline)
    for pts in paths:
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 0.2:
                continue
            ang = math.atan2(y1 - y0, x1 - x0)
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            # Dashed/segmented flush paving inlays (2.6 m bars with 0.45 m stone gaps — looks architecturally inlaid!)
            n_dash = max(1, int(seg_len / 3.1))
            ux, uy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
            for di in range(n_dash):
                u0 = (di + 0.08) / float(n_dash)
                u1 = (di + 0.88) / float(n_dash)
                dlen = (u1 - u0) * seg_len
                if dlen < 0.25:
                    continue
                um = 0.5 * (u0 + u1)
                cx = x0 + ux * (seg_len * um)
                cy = y0 + uy * (seg_len * um)
                _bm_box_rot(bm, dlen + 0.03, 0.055, 0.004, cx, cy, 0.002, ang, mat_idx=0)
                _bm_box_rot(bm, dlen, 0.022, 0.005, cx, cy, 0.0025, ang, mat_idx=1)

    if len(bm.verts) > 0:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Street_WayfindingInlays_{clip}")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mats.bronze_patina)
        mesh.materials.append(mats.wayfinding_inlay)
        obj = bpy.data.objects.new(f"Street_WayfindingInlays_{clip}", mesh)
        link_obj(obj, coll)
    else:
        bm.free()
