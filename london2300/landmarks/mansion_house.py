"""Mansion House landmark blockout (Palladian 6-column portico on a high podium of steps).

Grounded on the real OSM footprint (way/33695114).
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
    add_pediment,
    extrude_polygon,
    get_collection,
)


def build_mansion_house(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build a recognisable blockout of Mansion House on the south side of Bank junction."""
    coll = get_collection("Landmark_MansionHouse")
    matches = find_buildings_by_name(osm, "mansion house")
    bldg = next((b for b in matches if b.name.lower() == "mansion house"), None)
    if bldg is None:
        raise RuntimeError("Could not find Mansion House in OSM data")
    poly = bldg.polygon

    # North portico edge in OSM runs from W corner (-35.84, -5.77) to E corner (-20.51, -11.21)
    # Facing NNE toward Bank junction!
    p_w = (-35.84, -5.77)
    p_e = (-20.51, -11.21)
    dx, dy = p_e[0] - p_w[0], p_e[1] - p_w[1]
    portico_w = math.hypot(dx, dy)  # ~16.27m
    tx, ty = dx / portico_w, dy / portico_w  # W -> E along north front
    # Outward normal pointing NNE toward Bank junction
    nx, ny = -ty, tx
    rot_z = math.atan2(ty, tx)

    portico_cx = 0.5 * (p_w[0] + p_e[0])
    portico_cy = 0.5 * (p_w[1] + p_e[1])

    # 1. Main Palladian building mass (z = 0..19.5m)
    body_h = 19.5
    extrude_polygon(
        "MansionHouse_MainBody",
        poly,
        z0=0.0,
        z1=body_h,
        wall_mat=mats.portland_weathered,
        roof_mat=mats.roof_slate,
        collection=coll,
    )
    # Rusticated basement storey (z = 0..4.8m)
    base_poly = poly.buffer(0.28, join_style=2)
    extrude_polygon(
        "MansionHouse_RusticatedBase",
        base_poly,
        z0=0.0,
        z1=4.8,
        wall_mat=mats.portland_dark,
        roof_mat=mats.portland_clean,
        collection=coll,
    )
    # Projecting classical cornice & roof balustrade
    cornice_poly = poly.buffer(0.65, join_style=2)
    extrude_polygon(
        "MansionHouse_Cornice",
        cornice_poly,
        z0=body_h - 1.2,
        z1=body_h + 0.2,
        wall_mat=mats.portland_clean,
        roof_mat=mats.portland_clean,
        collection=coll,
    )
    balustrade = poly.buffer(0.15, join_style=2).difference(poly.buffer(-0.8, join_style=2))
    if balustrade.geom_type == "Polygon":
        extrude_polygon(
            "MansionHouse_Balustrade",
            balustrade,
            z0=body_h + 0.2,
            z1=body_h + 1.65,
            wall_mat=mats.portland_clean,
            roof_mat=mats.portland_clean,
            collection=coll,
        )

    # Raised attic / Egyptian Hall clerestory block in the rear half
    attic_poly = poly.buffer(-7.5, join_style=2)
    if attic_poly.geom_type == "Polygon" and attic_poly.area > 80:
        extrude_polygon(
            "MansionHouse_EgyptianHallAttic",
            attic_poly,
            z0=body_h,
            z1=body_h + 4.4,
            wall_mat=mats.portland_weathered,
            roof_mat=mats.roof_slate,
            collection=coll,
        )

    # 2. High rusticated podium & twin grand side staircases (z = 0..4.8m)
    podium_h = 4.8
    podium_depth = 4.6
    pcx = portico_cx + nx * (podium_depth * 0.42)
    pcy = portico_cy + ny * (podium_depth * 0.42)
    add_box(
        "MansionHouse_Podium",
        (portico_w + 1.2, podium_depth, podium_h),
        (pcx, pcy, podium_h * 0.5),
        mats.portland_dark,
        rot_z=rot_z,
        collection=coll,
    )
    # Grand stone steps descending both west and east flanks of the podium with grounded stone cheek walls
    n_steps = 12
    stair_run = 4.6
    stair_w = 2.6
    for side in (-1, 1):
        step_depth = stair_run / n_steps
        for i in range(n_steps):
            # Step i rises from bottom (outermost) toward podium (innermost)
            sh = podium_h * (i + 1) / n_steps
            dist_from_podium = stair_run - (i + 0.5) * step_depth
            step_x_off = side * (portico_w * 0.5 + 0.55 + dist_from_podium)
            sx = pcx + tx * step_x_off
            sy = pcy + ty * step_x_off
            add_box(
                f"MansionHouse_Step_{'W' if side < 0 else 'E'}_{i}",
                (step_depth + 0.06, stair_w, sh),
                (sx, sy, sh * 0.5),
                mats.portland_weathered,
                rot_z=rot_z,
                collection=coll,
            )
            # Stepped solid stone cheek wall rising cleanly beside each riser (always grounded at z=0)
            cheek_h = sh + 0.95
            cx = sx + nx * (stair_w * 0.5 + 0.16)
            cy = sy + ny * (stair_w * 0.5 + 0.16)
            add_box(
                f"MansionHouse_Cheek_{'W' if side < 0 else 'E'}_{i}",
                (step_depth + 0.06, 0.36, cheek_h),
                (cx, cy, cheek_h * 0.5),
                mats.portland_clean,
                rot_z=rot_z,
                collection=coll,
            )
        # Grounded end newel post at foot of each staircase
        foot_off = side * (portico_w * 0.5 + 0.55 + stair_run + 0.25)
        fx = pcx + tx * foot_off + nx * (stair_w * 0.5 + 0.16)
        fy = pcy + ty * foot_off + ny * (stair_w * 0.5 + 0.16)
        add_box(
            f"MansionHouse_Newel_{'W' if side < 0 else 'E'}",
            (0.55, 0.55, 1.45),
            (fx, fy, 0.725),
            mats.portland_clean,
            rot_z=rot_z,
            collection=coll,
        )
    # Podium front stone balustrade / parapet rail
    add_box(
        "MansionHouse_PodiumBalustrade",
        (portico_w + 1.0, 0.42, 1.05),
        (pcx + nx * (podium_depth * 0.46), pcy + ny * (podium_depth * 0.46), podium_h + 0.52),
        mats.portland_clean,
        rot_z=rot_z,
        collection=coll,
    )

    # 3. 6-column Palladian Corinthian portico standing on the high podium (z = 4.8..15.8m)
    col_h = 11.0
    col_r = 0.48
    # Dark recessed porch shadow wall behind the columns
    add_box(
        "MansionHouse_PorchBackdrop",
        (portico_w - 1.2, 1.4, col_h + 0.6),
        (portico_cx - nx * 0.5, portico_cy - ny * 0.5, podium_h + col_h * 0.5),
        mats.portland_dark,
        rot_z=rot_z,
        collection=coll,
    )
    # Central state entrance doors inside the portico
    add_box(
        "MansionHouse_MainDoors",
        (3.4, 0.8, 5.4),
        (portico_cx + nx * 0.1, portico_cy + ny * 0.1, podium_h + 2.7),
        mats.bronze_patina,
        rot_z=rot_z,
        collection=coll,
    )

    col_front_cx = pcx + nx * (podium_depth * 0.34)
    col_front_cy = pcy + ny * (podium_depth * 0.34)
    for k in range(6):
        u = -0.5 + k / 5.0
        off = u * (portico_w - 1.8)
        add_classical_column(
            f"MansionHouse_PorticoCol_{k}",
            (col_front_cx + tx * off, col_front_cy + ty * off),
            z_base=podium_h,
            height=col_h,
            radius=col_r,
            material=mats.portland_column,
            collection=coll,
            segments=18,
        )

    # Entablature & sculpted triangular pediment (z = 15.8..21.5m)
    ent_z0 = podium_h + col_h  # 15.8m
    ent_h = 2.0
    add_box(
        "MansionHouse_Entablature",
        (portico_w + 1.4, podium_depth + 0.6, ent_h),
        (pcx, pcy, ent_z0 + ent_h * 0.5),
        mats.portland_clean,
        rot_z=rot_z,
        collection=coll,
    )
    add_pediment(
        "MansionHouse_Pediment",
        width=portico_w + 1.6,
        depth=podium_depth + 0.5,
        peak_height=3.8,
        loc=(pcx, pcy, ent_z0 + ent_h),
        rot_z=rot_z,
        material=mats.portland_clean,
        trim_material=mats.portland_weathered,
        collection=coll,
    )

    # Flanking tall Palladian windows seated cleanly on both north wing wall planes
    # West wing (side=-1): wall sits 1.92m behind portico edge; East wing (side=+1): wall sits 1.85m behind portico edge
    for side, extra, setback in ((-1, 2.5, 1.88), (1, 2.5, 1.80)):
        off = side * (portico_w * 0.5 + extra)
        wx = portico_cx + tx * off - nx * setback
        wy = portico_cy + ty * off - ny * setback
        for wz, wh in ((8.4, 3.4), (13.6, 2.7)):
            add_box(
                f"MansionHouse_WinFrame_{side}_{int(wz)}",
                (1.95, 0.24, wh + 0.5),
                (wx, wy, wz),
                mats.portland_clean,
                rot_z=rot_z,
                collection=coll,
            )
            add_box(
                f"MansionHouse_Win_{side}_{int(wz)}",
                (1.45, 0.28, wh),
                (wx + nx * 0.04, wy + ny * 0.04, wz),
                mats.dark_glass,
                rot_z=rot_z,
                collection=coll,
            )

    return {bldg.osm_id}, [poly]
