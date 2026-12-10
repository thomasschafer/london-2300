"""Level shared-space streets, York-stone pedestrian paving, granite setts, and drainage channels."""

from __future__ import annotations

import bpy
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import unary_union

from .geo import OsmData, is_above_ground
from .materials import MaterialPalette
from .scene_utils import add_box, add_polygon_surface, get_collection

SHARED_SPACE_HIGHWAYS = {"primary", "secondary", "tertiary", "unclassified", "residential"}


def _iter_polys(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if not g.is_empty and g.area > 1.0]
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(_iter_polys(g))
        return out
    return []


def build_streets(
    osm: OsmData,
    mats: MaterialPalette,
    landmark_footprints: list[Polygon] | None = None,
) -> bpy.types.Collection:
    """Build the kerbless 2300 Bank junction ground plane, granite-sett ribbons, and drainage borders."""
    coll = get_collection("Streets")

    # 1. Broad pale York-stone pedestrian ground covering the entire scene bbox
    ground_poly = box(-700.0, -420.0, 820.0, 480.0)
    add_polygon_surface("Ground_YorkStone", ground_poly, z=0.0, material=mats.york_stone, collection=coll)

    # 2. Build shared-space granite-sett carriageway ribbons from real OSM streets
    # Narrowed slightly relative to 20th-century car widths to reflect pedestrian-priority 2300 streets.
    clip_zone = box(-420.0, -260.0, 380.0, 260.0)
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

        if bldg_polys:
            bldg_union = unary_union(bldg_polys)
            roads_clean = roads_union.difference(bldg_union)
        else:
            roads_clean = roads_union

        # Simplify slightly so the flat paving mesh stays lean
        roads_clean = roads_clean.simplify(0.25, preserve_topology=True)

        # Subtle dark-stone drainage channel border around the level granite setts
        drain_border = roads_clean.buffer(0.28, join_style=2).difference(roads_clean)
        for idx, poly in enumerate(_iter_polys(drain_border)):
            add_polygon_surface(f"Street_DrainChannel_{idx}", poly, z=0.005, material=mats.drainage_stone, collection=coll)

        for idx, poly in enumerate(_iter_polys(roads_clean)):
            add_polygon_surface(f"Street_GraniteSetts_{idx}", poly, z=0.010, material=mats.granite_setts, collection=coll)

    # 3. Modest placeholder channel for the daylit Walbrook crossing Bank junction's south side near Mansion House
    # (Chunk 1 architectural placeholder; running water, grates, and planted edges come in a later chunk.)
    walbrook_pts = [
        (-55.0, -3.5),
        (-36.0, -1.8),
        (-16.0, -4.5),
        (4.0, -10.5),
        (24.0, -22.0),
    ]
    walbrook_line = LineString(walbrook_pts)
    walbrook_kerb = walbrook_line.buffer(0.85, cap_style=2, join_style=2)
    walbrook_channel = walbrook_line.buffer(0.50, cap_style=2, join_style=2)
    add_polygon_surface("Walbrook_StoneEdge", walbrook_kerb, z=0.016, material=mats.portland_dark, collection=coll)
    add_polygon_surface("Walbrook_ChannelBed", walbrook_channel, z=0.020, material=mats.dark_glass, collection=coll)

    return coll
