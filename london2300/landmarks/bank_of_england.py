"""Bank of England landmark blockout (Soane curtain wall, Tivoli corner, Baker 1920s-30s upper block).

Grounded on the real OSM footprint (relation/553472).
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


def _unit_2d(ax: float, ay: float, bx: float, by: float) -> tuple[float, float, float]:
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 1.0, 0.0, 0.0
    return dx / length, dy / length, length


def build_bank_of_england(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build a recognisable blockout of the Bank of England.

    Returns (excluded_osm_ids, exclusion_footprints).
    """
    coll = get_collection("Landmark_BankOfEngland")
    matches = find_buildings_by_name(osm, "bank of england")
    if not matches:
        raise RuntimeError("Could not find Bank of England in OSM data")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    # 1. Soane's famous windowless single-storey curtain wall (~12.2m tall)
    soane_h = 12.2
    extrude_polygon(
        "BoE_Soane_CurtainWall",
        poly,
        z0=0.0,
        z1=soane_h,
        wall_mat=mats.portland_weathered,
        roof_mat=mats.roof_slate,
        collection=coll,
    )

    # Rusticated base plinth slightly proud of the curtain wall
    plinth_poly = poly.buffer(0.35, join_style=2)
    extrude_polygon(
        "BoE_Soane_Plinth",
        plinth_poly,
        z0=0.0,
        z1=2.1,
        wall_mat=mats.portland_dark,
        roof_mat=mats.portland_dark,
        collection=coll,
    )

    # Projecting classical entablature & attic parapet crowning Soane's wall
    cornice_poly = poly.buffer(0.55, join_style=2)
    extrude_polygon(
        "BoE_Soane_Cornice",
        cornice_poly,
        z0=soane_h - 1.1,
        z1=soane_h + 0.15,
        wall_mat=mats.portland_clean,
        roof_mat=mats.portland_clean,
        collection=coll,
    )
    attic_ring = poly.buffer(0.15, join_style=2).difference(poly.buffer(-0.9, join_style=2))
    if attic_ring.geom_type == "Polygon":
        extrude_polygon(
            "BoE_Soane_AtticParapet",
            attic_ring,
            z0=soane_h + 0.15,
            z1=soane_h + 1.55,
            wall_mat=mats.portland_weathered,
            roof_mat=mats.portland_clean,
            collection=coll,
        )

    # 2. Threadneedle Street south front architectural rhythm:
    # Runs from SW corner (8.79, 24.73) to SE corner (103.54, 68.27), facing SSE.
    p_sw = (8.79, 24.73)
    p_se = (103.54, 68.27)
    tx, ty, wall_len = _unit_2d(p_sw[0], p_sw[1], p_se[0], p_se[1])
    # Outward normal pointing south-southeast (right-hand normal of SW->SE)
    nx, ny = ty, -tx
    rot_z = math.atan2(ty, tx)

    # Attached Corinthian columns & blind recessed niches along the windowless Soane curtain wall
    # (skipping central portico bay 36..62m which gets its own coupled colonnade)
    bay_positions = [5.0, 10.5, 16.0, 21.5, 27.0, 32.5, 67.5, 73.0, 78.5, 84.0, 89.5, 95.0]
    for i, s in enumerate(bay_positions):
        cx = p_sw[0] + tx * s + nx * 0.55
        cy = p_sw[1] + ty * s + ny * 0.55
        # Grounded stone pedestal extending solidly from ground level up to the column plinth
        add_box(
            f"BoE_Soane_ColPedestal_{i}",
            (1.18, 1.18, 2.15),
            (cx, cy, 1.075),
            mats.portland_dark,
            rot_z=rot_z,
            collection=coll,
        )
        add_classical_column(
            f"BoE_Soane_Col_{i}",
            (cx, cy),
            z_base=2.1,
            height=9.0,
            radius=0.42,
            material=mats.portland_column,
            collection=coll,
            segments=16,
        )
        # Blind niche panel between pairs of columns (recessed shadow read, NO windows!)
        if i % 2 == 0 and i + 1 < len(bay_positions) and abs(bay_positions[i + 1] - s) < 7.0:
            mid_s = 0.5 * (s + bay_positions[i + 1])
            mx = p_sw[0] + tx * mid_s + nx * 0.18
            my = p_sw[1] + ty * mid_s + ny * 0.18
            # Framed blind niche surround + darker recessed tablet
            add_box(
                f"BoE_BlindNicheFrame_{i}",
                (2.8, 0.38, 6.2),
                (mx, my, 6.2),
                mats.portland_clean,
                rot_z=rot_z,
                collection=coll,
            )
            add_box(
                f"BoE_BlindNicheRecess_{i}",
                (2.1, 0.44, 5.2),
                (mx + nx * 0.05, my + ny * 0.05, 6.1),
                mats.portland_dark,
                rot_z=rot_z,
                collection=coll,
            )

    # Central Threadneedle Street projecting Corinthian colonnade (6 coupled/evenly spaced columns)
    portico_mid_s = 50.5
    portico_cx = p_sw[0] + tx * portico_mid_s + nx * 1.45
    portico_cy = p_sw[1] + ty * portico_mid_s + ny * 1.45
    for k, off in enumerate((-9.2, -5.6, -2.0, 2.0, 5.6, 9.2)):
        px = portico_cx + tx * off + nx * 0.65
        py = portico_cy + ty * off + ny * 0.65
        add_box(
            f"BoE_CentralColPedestal_{k}",
            (1.38, 1.38, 1.85),
            (px, py, 0.925),
            mats.portland_dark,
            rot_z=rot_z,
            collection=coll,
        )
        add_classical_column(
            f"BoE_CentralCol_{k}",
            (px, py),
            z_base=1.8,
            height=9.6,
            radius=0.50,
            material=mats.portland_column,
            collection=coll,
            segments=18,
        )
    # Central bronze main entrance doors (recessed in the central bay)
    add_box(
        "BoE_MainDoorway",
        (3.4, 0.6, 6.2),
        (portico_cx - nx * 0.2, portico_cy - ny * 0.2, 3.2),
        mats.bronze_patina,
        rot_z=rot_z,
        collection=coll,
    )
    # Central projecting attic block over the Threadneedle St entrance
    add_box(
        "BoE_CentralEntablature",
        (23.5, 3.4, 2.8),
        (portico_cx, portico_cy, soane_h + 0.6),
        mats.portland_clean,
        rot_z=rot_z,
        collection=coll,
    )

    # 3. Curved SW corner (Princes St / Threadneedle St) & Tivoli Corner (NW, Princes St / Lothbury)
    # SW rounded corner rotunda drum & columns at ~(5.8, 28.0)
    sw_cx, sw_cy = 5.9, 27.6
    for i in range(6):
        ang = math.radians(-145 + i * 24)
        col_x = sw_cx + 4.0 * math.cos(ang)
        col_y = sw_cy + 4.0 * math.sin(ang)
        add_box(
            f"BoE_SWCornerPedestal_{i}",
            (1.1, 1.1, 2.15),
            (col_x, col_y, 1.075),
            mats.portland_dark,
            rot_z=ang,
            collection=coll,
        )
        add_classical_column(
            f"BoE_SWCornerCol_{i}",
            (col_x, col_y),
            z_base=2.1,
            height=9.0,
            radius=0.40,
            material=mats.portland_column,
            collection=coll,
            segments=14,
        )
    # Tivoli Corner (NW corner at Princes St / Lothbury, ~(-46.5, 143.5)): iconic curved Corinthian temple drum
    tiv_cx, tiv_cy = -46.2, 143.2
    add_cylinder(
        "BoE_Tivoli_Drum",
        radius_bottom=4.2,
        radius_top=4.2,
        height=15.0,
        loc=(tiv_cx, tiv_cy, 0.0),
        material=mats.portland_weathered,
        segments=24,
        collection=coll,
    )
    for i in range(8):
        ang = math.radians(95 + i * 22)
        add_classical_column(
            f"BoE_Tivoli_Col_{i}",
            (tiv_cx + 4.7 * math.cos(ang), tiv_cy + 4.7 * math.sin(ang)),
            z_base=2.0,
            height=9.6,
            radius=0.40,
            material=mats.portland_clean,
            collection=coll,
            segments=14,
        )
    add_cylinder(
        "BoE_Tivoli_Attic",
        radius_bottom=4.9,
        radius_top=4.5,
        height=2.8,
        loc=(tiv_cx, tiv_cy, 12.2),
        material=mats.portland_clean,
        segments=24,
        collection=coll,
    )

    # Also add Princes Street (west flank) attached columns so the west side looks detailed when crossing the junction
    p_princes_s = (1.40, 27.41)
    p_princes_n = (-47.72, 135.76)
    ptx, pty, plen = _unit_2d(*p_princes_s, *p_princes_n)
    pnx, pny = -pty, ptx  # outward normal pointing WSW toward Princes St
    for i in range(1, 16):
        s = i * 6.8
        if s > plen - 6.0:
            break
        add_classical_column(
            f"BoE_PrincesCol_{i}",
            (p_princes_s[0] + ptx * s + pnx * 0.55, p_princes_s[1] + pty * s + pny * 0.55),
            z_base=2.1,
            height=9.0,
            radius=0.40,
            material=mats.portland_clean,
            collection=coll,
            segments=14,
        )

    # 4. Sir Herbert Baker's 1920s-30s taller neoclassical block rising behind Soane's curtain wall
    # Set back ~11m from the perimeter wall, rising from z=11.5m to z=29.5m
    outer_only = Polygon(poly.exterior)
    baker_poly = outer_only.buffer(-11.0, join_style=2)
    if baker_poly.geom_type == "MultiPolygon":
        baker_poly = max(baker_poly.geoms, key=lambda g: g.area)
    baker_h = 29.8
    extrude_polygon(
        "BoE_Baker_UpperBlock",
        baker_poly,
        z0=11.5,
        z1=baker_h,
        wall_mat=mats.portland_clean,
        roof_mat=mats.roof_slate,
        collection=coll,
    )
    # Baker's cornice & stepped attic storey
    baker_cornice = baker_poly.buffer(0.6, join_style=2)
    extrude_polygon(
        "BoE_Baker_Cornice",
        baker_cornice,
        z0=baker_h - 1.2,
        z1=baker_h + 0.2,
        wall_mat=mats.portland_clean,
        roof_mat=mats.roof_slate,
        collection=coll,
    )
    baker_attic = baker_poly.buffer(-4.5, join_style=2)
    if baker_attic.geom_type == "Polygon" and baker_attic.area > 100:
        extrude_polygon(
            "BoE_Baker_Attic",
            baker_attic,
            z0=baker_h,
            z1=baker_h + 4.2,
            wall_mat=mats.portland_weathered,
            roof_mat=mats.roof_copper,
            collection=coll,
        )

    # Baker's iconic elevated 6-column portico + triangular pediment facing Threadneedle Street!
    # Positioned ~11m behind the central Soane entrance, rising cleanly above the curtain wall.
    b_port_cx = p_sw[0] + tx * portico_mid_s - nx * 10.6
    b_port_cy = p_sw[1] + ty * portico_mid_s - ny * 10.6
    # Dark recessed porch backdrop behind Baker's upper columns (gives crisp column silhouettes)
    add_box(
        "BoE_Baker_PorticoBackdrop",
        (21.0, 2.2, 13.5),
        (b_port_cx - nx * 1.4, b_port_cy - ny * 1.4, 20.5),
        mats.portland_dark,
        rot_z=rot_z,
        collection=coll,
    )
    # Elevated 6 Corinthian columns (z = 13.5..26.5m)
    for k, off in enumerate((-8.8, -5.3, -1.8, 1.8, 5.3, 8.8)):
        add_classical_column(
            f"BoE_Baker_PorticoCol_{k}",
            (b_port_cx + tx * off + nx * 0.4, b_port_cy + ty * off + ny * 0.4),
            z_base=13.5,
            height=13.0,
            radius=0.55,
            material=mats.portland_column,
            collection=coll,
            segments=18,
        )
    # Baker entablature + triangular pediment (rising to ~33.2m!)
    add_box(
        "BoE_Baker_PorticoEntablature",
        (22.4, 3.2, 2.2),
        (b_port_cx, b_port_cy, 27.6),
        mats.portland_clean,
        rot_z=rot_z,
        collection=coll,
    )
    add_pediment(
        "BoE_Baker_PorticoPediment",
        width=22.4,
        depth=3.0,
        peak_height=4.4,
        loc=(b_port_cx, b_port_cy, 28.7),
        rot_z=rot_z,
        material=mats.portland_clean,
        trim_material=mats.portland_weathered,
        collection=coll,
    )

    # Baker's flanking recessed windows on the upper south facade (flush stone frame + dark glass)
    for side in (-1, 1):
        for col_i in range(4):
            s_win = portico_mid_s + side * (14.5 + col_i * 5.2)
            wx = p_sw[0] + tx * s_win - nx * 11.05
            wy = p_sw[1] + ty * s_win - ny * 11.05
            for floor_z in (16.5, 21.0, 25.5):
                add_box(
                    f"BoE_Baker_WinFrame_{side}_{col_i}_{int(floor_z)}",
                    (2.25, 0.16, 3.15),
                    (wx, wy, floor_z),
                    mats.portland_weathered,
                    rot_z=rot_z,
                    collection=coll,
                )
                add_box(
                    f"BoE_Baker_Win_{side}_{col_i}_{int(floor_z)}",
                    (1.75, 0.20, 2.65),
                    (wx + nx * 0.02, wy + ny * 0.02, floor_z),
                    mats.dark_glass,
                    rot_z=rot_z,
                    collection=coll,
                )

    # Baker's iconic pair of domed roof pavilions / cupolas flanking the Threadneedle St upper front
    for side_label, s_off in (("W", portico_mid_s - 28.0), ("E", portico_mid_s + 28.0)):
        px = p_sw[0] + tx * s_off - nx * 13.5
        py = p_sw[1] + ty * s_off - ny * 13.5
        add_box(
            f"BoE_Baker_PavilionBase_{side_label}",
            (9.0, 9.0, 5.2),
            (px, py, baker_h + 2.6),
            mats.portland_clean,
            rot_z=rot_z,
            collection=coll,
        )
        add_cylinder(
            f"BoE_Baker_PavilionDrum_{side_label}",
            radius_bottom=3.6,
            radius_top=3.4,
            height=3.6,
            loc=(px, py, baker_h + 5.2),
            material=mats.portland_clean,
            segments=20,
            collection=coll,
        )
        add_cylinder(
            f"BoE_Baker_PavilionDome_{side_label}",
            radius_bottom=3.4,
            radius_top=0.4,
            height=3.2,
            loc=(px, py, baker_h + 8.8),
            material=mats.roof_copper,
            segments=20,
            collection=coll,
        )

    return {bldg.osm_id}, [poly]
