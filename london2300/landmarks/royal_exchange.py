"""Royal Exchange landmark blockout (8-column Corinthian portico, pediment, east tower,
Duke of Wellington equestrian statue, and London Troops War Memorial).

Grounded on real OSM footprints (way/367646970, way/256568922, way/256570706).
"""

from __future__ import annotations

import math

import bpy
from shapely.geometry import Polygon

from ..geo import OsmData, find_buildings_by_name
from ..materials import MaterialPalette
from ..scene_utils import (
    add_box,
    add_classical_column,
    add_cylinder,
    add_pediment,
    extrude_polygon,
    get_collection,
)


def _build_wellington_statue(
    xy: tuple[float, float],
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    """Block out the Duke of Wellington equestrian statue on its stepped granite plinth."""
    cx, cy = xy
    # Faces west-southwest toward Bank junction (~200 deg)
    rot_z = math.radians(-168.0)
    cos_r, sin_r = math.cos(rot_z), math.sin(rot_z)

    # Stepped granite plinth (~3.8m tall)
    add_box("Wellington_BaseStep1", (4.6, 2.8, 0.45), (cx, cy, 0.225), mats.portland_dark, rot_z=rot_z, collection=coll)
    add_box("Wellington_BaseStep2", (3.8, 2.2, 0.45), (cx, cy, 0.675), mats.portland_dark, rot_z=rot_z, collection=coll)
    add_box("Wellington_Pedestal", (3.0, 1.55, 2.55), (cx, cy, 2.175), mats.portland_weathered, rot_z=rot_z, collection=coll)
    add_box("Wellington_Cap", (3.3, 1.80, 0.35), (cx, cy, 3.62), mats.portland_clean, rot_z=rot_z, collection=coll)

    # Bronze equestrian silhouette (recognisable horse + rider massing for Chunk 1)
    z0 = 3.80
    # Horse torso
    add_box("Wellington_HorseBody", (2.15, 0.72, 0.92), (cx, cy, z0 + 1.48), mats.bronze_patina, rot_z=rot_z, bevel=0.14, collection=coll)
    # Four legs
    for lx, ly in ((-0.75, -0.24), (-0.75, 0.24), (0.72, -0.24), (0.72, 0.24)):
        wx = cx + lx * cos_r - ly * sin_r
        wy = cy + lx * sin_r + ly * cos_r
        add_cylinder(
            f"Wellington_Leg_{lx:.1f}_{ly:.1f}",
            0.09, 0.11, 1.15, (wx, wy, z0), mats.bronze_patina, segments=10, collection=coll
        )
    # Horse neck & head (extending forward along +local X)
    nx = cx + 1.05 * cos_r
    ny = cy + 1.05 * sin_r
    add_box("Wellington_HorseNeck", (0.55, 0.44, 0.95), (nx, ny, z0 + 2.05), mats.bronze_patina, rot=(0.0, 0.38, rot_z), bevel=0.08, collection=coll)
    hx = cx + 1.38 * cos_r
    hy = cy + 1.38 * sin_r
    add_box("Wellington_HorseHead", (0.68, 0.32, 0.36), (hx, hy, z0 + 2.48), mats.bronze_patina, rot=(0.0, 0.45, rot_z), bevel=0.06, collection=coll)
    # Rider (Duke of Wellington upright torso + cloak + bicorne silhouette)
    rx = cx - 0.05 * cos_r
    ry = cy - 0.05 * sin_r
    add_cylinder("Wellington_RiderTorso", 0.32, 0.26, 1.05, (rx, ry, z0 + 1.85), mats.bronze_patina, segments=12, collection=coll)
    add_cylinder("Wellington_RiderHead", 0.17, 0.16, 0.36, (rx, ry, z0 + 2.90), mats.bronze_patina, segments=12, collection=coll)


def _build_war_memorial(
    xy: tuple[float, float],
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    """Block out the London Troops War Memorial directly west of the Royal Exchange steps."""
    cx, cy = xy
    rot_z = math.radians(10.0)
    # Stepped circular/octagonal Portland base
    add_cylinder("WarMemorial_Step1", 3.6, 3.5, 0.4, (cx, cy, 0.0), mats.portland_dark, segments=8, collection=coll, smooth=False)
    add_cylinder("WarMemorial_Step2", 2.9, 2.8, 0.45, (cx, cy, 0.4), mats.portland_weathered, segments=8, collection=coll, smooth=False)
    # Tall carved Portland stone pillar / pylon (~11.5m tall)
    add_box("WarMemorial_Base", (2.6, 2.2, 2.6), (cx, cy, 2.15), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("WarMemorial_Shaft", (1.65, 1.35, 6.8), (cx, cy, 6.85), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("WarMemorial_Crown", (2.05, 1.70, 1.15), (cx, cy, 10.8), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_cylinder("WarMemorial_Urn", 0.65, 0.35, 1.35, (cx, cy, 11.35), mats.bronze_patina, segments=14, collection=coll)
    # Flanking bronze soldier figures on side plinths
    cos_r, sin_r = math.cos(rot_z), math.sin(rot_z)
    for side in (-1, 1):
        sx = cx - side * 1.9 * sin_r
        sy = cy + side * 1.9 * cos_r
        add_box(f"WarMemorial_SidePlinth_{side}", (0.85, 0.85, 1.4), (sx, sy, 1.55), mats.portland_weathered, rot_z=rot_z, collection=coll)
        add_cylinder(f"WarMemorial_Soldier_{side}", 0.24, 0.20, 1.85, (sx, sy, 2.25), mats.bronze_patina, segments=10, collection=coll)


def build_royal_exchange(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build a recognisable blockout of the Royal Exchange + Wellington statue + War Memorial."""
    coll = get_collection("Landmark_RoyalExchange")
    matches = find_buildings_by_name(osm, "royal exchange")
    if not matches:
        raise RuntimeError("Could not find Royal Exchange in OSM data")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    # West portico edge runs from S corner (84.39, 5.85) to N corner (77.83, 41.88)
    p_s = (84.39, 5.85)
    p_n = (77.83, 41.88)
    dx, dy = p_n[0] - p_s[0], p_n[1] - p_s[1]
    front_len = math.hypot(dx, dy)
    tx, ty = dx / front_len, dy / front_len  # along west front (S -> N)
    # Outward normal pointing WNW toward Bank junction
    nx, ny = -ty, tx
    # Local frame for pediment/boxes: local X runs along front (tx, ty)
    rot_z = math.atan2(ty, tx)

    portico_cx = 0.5 * (p_s[0] + p_n[0])
    portico_cy = 0.5 * (p_s[1] + p_n[1])

    # 1. Main classical body (set back slightly from west portico edge so the 8 columns stand proud)
    # Build main body by intersecting/clipping or extruding the real footprint and hollowing the pronaos visually.
    body_h = 20.2
    extrude_polygon(
        "RoyalExchange_MainBody",
        poly,
        z0=0.0,
        z1=body_h,
        wall_mat=mats.portland_weathered,
        roof_mat=mats.roof_slate,
        collection=coll,
    )
    # Classical projecting cornice & roof balustrade around the main block
    cornice_poly = poly.buffer(0.65, join_style=2)
    extrude_polygon(
        "RoyalExchange_Cornice",
        cornice_poly,
        z0=body_h - 1.4,
        z1=body_h + 0.25,
        wall_mat=mats.portland_clean,
        roof_mat=mats.portland_clean,
        collection=coll,
    )
    balustrade = poly.buffer(0.15, join_style=2).difference(poly.buffer(-0.85, join_style=2))
    if balustrade.geom_type == "Polygon":
        extrude_polygon(
            "RoyalExchange_Balustrade",
            balustrade,
            z0=body_h + 0.25,
            z1=body_h + 1.85,
            wall_mat=mats.portland_clean,
            roof_mat=mats.portland_clean,
            collection=coll,
        )

    # 2. Iconic West Portico: broad stepped podium, 8 monumental Corinthian columns, frieze & triangular pediment
    portico_w = 27.6
    portico_depth = 7.4
    # Portico stands proud in front of the OSM west facade by ~6.8m (covering the real steps & colonnade)
    pcx = portico_cx + nx * 3.8
    pcy = portico_cy + ny * 3.8

    # Stepped Portland/granite grand staircase (8 risers up to z = 2.4m)
    podium_h = 2.4
    n_steps = 8
    for i in range(n_steps):
        frac = i / n_steps
        sh = podium_h / n_steps
        step_d = portico_depth + 4.4 * (1.0 - frac)
        step_w = portico_w + 3.2 * (1.0 - frac)
        # Shift forward as steps widen toward the piazza
        fwd = 2.2 * (1.0 - frac)
        add_box(
            f"RoyalExchange_Step_{i}",
            (step_w, step_d, sh + 0.02),
            (pcx + nx * fwd, pcy + ny * fwd, (i + 0.5) * sh),
            mats.portland_dark if i < 2 else mats.portland_weathered,
            rot_z=rot_z,
            collection=coll,
        )

    # Dark recessed porch backdrop behind the colonnade so the 8 bright columns pop dramatically!
    add_box(
        "RoyalExchange_PorchRecess",
        (portico_w - 2.4, 2.0, 14.5),
        (portico_cx - nx * 0.2, portico_cy - ny * 0.2, podium_h + 7.25),
        mats.portland_dark,
        rot_z=rot_z,
        collection=coll,
    )
    # Central arched grand doorway inside the portico
    add_box(
        "RoyalExchange_GrandDoor",
        (5.4, 1.2, 8.8),
        (portico_cx + nx * 0.6, portico_cy + ny * 0.6, podium_h + 4.4),
        mats.bronze_patina,
        rot_z=rot_z,
        collection=coll,
    )

    # 8 front Corinthian columns across the portico width
    col_h = 14.0
    col_r = 0.62
    col_front_cx = pcx + nx * (portico_depth * 0.44)
    col_front_cy = pcy + ny * (portico_depth * 0.44)
    for k in range(8):
        u = -0.5 + k / 7.0
        off = u * (portico_w - 2.6)
        cx = col_front_cx + tx * off
        cy = col_front_cy + ty * off
        add_classical_column(
            f"RoyalExchange_PorticoCol_{k}",
            (cx, cy),
            z_base=podium_h,
            height=col_h,
            radius=col_r,
            material=mats.portland_column,
            collection=coll,
            segments=20,
        )
    # 4 inner return columns inside the deep pronaos porch
    for side_k, off in ((0, -0.5 * (portico_w - 2.6)), (1, 0.5 * (portico_w - 2.6)), (2, -5.0), (3, 5.0)):
        cx = pcx + tx * off - nx * 0.2
        cy = pcy + ty * off - ny * 0.2
        add_classical_column(
            f"RoyalExchange_InnerCol_{side_k}",
            (cx, cy),
            z_base=podium_h,
            height=col_h,
            radius=col_r * 0.96,
            material=mats.portland_column,
            collection=coll,
            segments=16,
        )

    # Bold entablature & inscribed frieze ("THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF")
    ent_z0 = podium_h + col_h  # 16.4m
    ent_h = 3.0
    add_box(
        "RoyalExchange_Entablature",
        (portico_w + 1.4, portico_depth + 1.0, ent_h),
        (pcx, pcy, ent_z0 + ent_h * 0.5),
        mats.portland_clean,
        rot_z=rot_z,
        collection=coll,
    )
    # Subtle framed frieze panel on the west face (ready for engraved inscription in Chunk 2)
    add_box(
        "RoyalExchange_FriezeBand",
        (portico_w - 1.0, 0.25, 1.05),
        (pcx + nx * (portico_depth * 0.5 + 0.55), pcy + ny * (portico_depth * 0.5 + 0.55), ent_z0 + 1.45),
        mats.portland_weathered,
        rot_z=rot_z,
        collection=coll,
    )

    # Sculpted triangular pediment (z = 19.4..25.6m)
    add_pediment(
        "RoyalExchange_Pediment",
        width=portico_w + 1.8,
        depth=portico_depth + 0.8,
        peak_height=6.2,
        loc=(pcx, pcy, ent_z0 + ent_h),
        rot_z=rot_z,
        material=mats.portland_clean,
        trim_material=mats.portland_weathered,
        collection=coll,
    )
    # Recessed tympanum shadow & central allegorical sculpture massing silhouette
    tymp_x = pcx + nx * (portico_depth * 0.5 + 0.42)
    tymp_y = pcy + ny * (portico_depth * 0.5 + 0.42)
    add_box(
        "RoyalExchange_TympanumSculpture",
        (11.5, 0.55, 3.0),
        (tymp_x, tymp_y, ent_z0 + ent_h + 1.8),
        mats.portland_weathered,
        rot_z=rot_z,
        bevel=0.18,
        collection=coll,
    )

    # 3. East Clock Tower / Campanile (iconic stepped tower rising ~53m on the east end)
    # Positioned near east end of Royal Exchange footprint ~(153, 36)
    tw_x, tw_y = 152.0, 36.5
    add_box("RoyalExchange_TowerBase", (10.5, 10.5, 10.0), (tw_x, tw_y, body_h + 5.0), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("RoyalExchange_TowerClockStage", (8.2, 8.2, 9.0), (tw_x, tw_y, body_h + 14.5), mats.portland_clean, rot_z=rot_z, collection=coll)
    # Recessed clock dial on the west face of the clock stage
    dial = add_cylinder(
        "RoyalExchange_ClockDialW",
        1.7,
        1.7,
        0.35,
        (tw_x + nx * 4.15, tw_y + ny * 4.15, body_h + 14.8),
        mats.portland_dark,
        segments=16,
        collection=coll,
    )
    dial.rotation_euler = (0.0, math.radians(90.0), math.atan2(ny, nx))
    add_cylinder("RoyalExchange_TowerBelfry", 3.4, 3.2, 6.8, (tw_x, tw_y, body_h + 19.0), mats.portland_clean, segments=16, collection=coll)
    add_cylinder("RoyalExchange_TowerCupola", 3.3, 0.5, 5.2, (tw_x, tw_y, body_h + 25.8), mats.roof_copper, segments=20, collection=coll)
    add_cylinder("RoyalExchange_TowerFinial", 0.16, 0.06, 4.2, (tw_x, tw_y, body_h + 30.8), mats.bronze_patina, segments=8, collection=coll)

    # 4. Forecourt monuments (exact OSM positions!) and adjacent portico roof way exclusion
    excluded_ids = {bldg.osm_id}
    excluded_polys = [poly]
    # OSM maps the Royal Exchange portico roof as a separate adjacent building=roof way (way/367646971)
    for other in osm.buildings:
        if other.osm_id != bldg.osm_id and other.tags.get("building") in ("roof", "portico", "canopy"):
            if other.polygon.distance(poly) < 6.0:
                excluded_ids.add(other.osm_id)
                excluded_polys.append(other.polygon)

    wellington_xy = (37.0, 14.1)
    memorial_xy = (61.2, 20.1)
    for m in osm.monuments:
        low = m.get("name", "").lower()
        if "wellington" in low:
            wellington_xy = m["xy"]
            excluded_ids.add(m["id"])
        elif "london troops" in low or "war memorial" in low and m["xy"][0] > 40:
            memorial_xy = m["xy"]
            excluded_ids.add(m["id"])

    _build_wellington_statue(wellington_xy, mats, coll)
    _build_war_memorial(memorial_xy, mats, coll)

    return excluded_ids, excluded_polys
