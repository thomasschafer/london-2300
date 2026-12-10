"""No 1 Poultry landmark blockout (James Stirling's striped pink & yellow postmodern corner).

Grounded on the real OSM wedge footprint (way/143412191) between Poultry and Queen Victoria Street.
"""

from __future__ import annotations

import math

import bpy
from shapely.geometry import Polygon

from ..geo import OsmData, find_buildings_by_name
from ..materials import MaterialPalette
from ..scene_utils import (
    add_box,
    add_cylinder,
    extrude_polygon,
    get_collection,
)


def build_no1_poultry(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build a recognisable blockout of No 1 Poultry with its banded sandstone and prow clock tower."""
    coll = get_collection("Landmark_No1Poultry")
    matches = find_buildings_by_name(osm, "no 1 poultry")
    if not matches:
        raise RuntimeError("Could not find No 1 Poultry in OSM data")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    # 1. Main striped pink-and-yellow postmodern wedge mass (z = 0..24.2m)
    main_h = 24.2
    extrude_polygon(
        "No1Poultry_MainWedge",
        poly,
        z0=0.0,
        z1=main_h,
        wall_mat=mats.poultry_striped,
        roof_mat=mats.roof_slate,
        collection=coll,
    )

    # Rooftop terrace parapet & colonnade pergola (famous Coq d'Argent rooftop garden silhouette!)
    roof_ring = poly.buffer(0.25, join_style=2).difference(poly.buffer(-1.1, join_style=2))
    if roof_ring.geom_type == "Polygon":
        extrude_polygon(
            "No1Poultry_RoofParapet",
            roof_ring,
            z0=main_h,
            z1=main_h + 1.4,
            wall_mat=mats.poultry_trim,
            roof_mat=mats.poultry_trim,
            collection=coll,
        )

    # 2. Iconic eastern prow & cylindrical clock tower!
    # Real OSM prow face runs between v0 (-78.38, 0.70) and v36 (-78.51, 6.52) -> centre (-78.45, 3.61)
    prow_x, prow_y = -78.45, 3.61
    # Protruding chunky triangular/blunt prow balcony & recessed dark glazing at ground/mezzanine
    add_box(
        "No1Poultry_ProwGroundRecess",
        (1.6, 5.2, 6.4),
        (prow_x + 0.15, prow_y, 3.2),
        mats.dark_glass,
        collection=coll,
    )
    # Chunky postmodern flanking piers on the blunt prow
    for dy in (-2.45, 2.45):
        add_box(
            f"No1Poultry_ProwPier_{'S' if dy < 0 else 'N'}",
            (2.2, 1.15, main_h + 0.6),
            (prow_x - 0.1, prow_y + dy, (main_h + 0.6) * 0.5),
            mats.poultry_striped,
            collection=coll,
        )
    # Recessed mid-level prow loggia (dark shadow recess with postmodern cylindrical column)
    add_box(
        "No1Poultry_ProwLoggiaRecess",
        (1.6, 4.4, 7.6),
        (prow_x + 0.1, prow_y, 12.2),
        mats.dark_glass,
        collection=coll,
    )
    add_cylinder(
        "No1Poultry_ProwColumn",
        radius_bottom=0.58,
        radius_top=0.58,
        height=7.6,
        loc=(prow_x + 0.55, prow_y, 8.4),
        material=mats.poultry_trim,
        segments=18,
        collection=coll,
    )
    # Projecting triangular prow balcony slab ("ship's bow" lookout at z=16.2m)
    add_box(
        "No1Poultry_ProwBalcony",
        (3.0, 5.4, 1.05),
        (prow_x + 0.85, prow_y, 16.4),
        mats.poultry_trim,
        collection=coll,
    )

    # 3. Iconic cylindrical striped clock tower rising above the prow (z = 16.5..36.5m)
    tower_x, tower_y = -82.2, 3.55
    add_cylinder(
        "No1Poultry_ClockTower_Shaft",
        radius_bottom=4.2,
        radius_top=4.2,
        height=16.5,
        loc=(tower_x, tower_y, 16.0),
        material=mats.poultry_striped,
        segments=28,
        collection=coll,
    )
    # Recessed dark glazed clock-stage drum / belvedere ring
    add_cylinder(
        "No1Poultry_ClockTower_Glazing",
        radius_bottom=3.75,
        radius_top=3.75,
        height=3.6,
        loc=(tower_x, tower_y, 28.0),
        material=mats.dark_glass,
        segments=24,
        collection=coll,
    )
    # Four chunky stone clock-tower piers framing the clock ring
    for i in range(4):
        ang = math.radians(45 + i * 90)
        add_box(
            f"No1Poultry_ClockPier_{i}",
            (1.15, 1.15, 4.4),
            (tower_x + 3.85 * math.cos(ang), tower_y + 3.85 * math.sin(ang), 29.8),
            mats.poultry_trim,
            rot_z=ang,
            collection=coll,
        )
    # Prominent circular clock face on the east face pointing right toward Bank junction!
    add_cylinder(
        "No1Poultry_ClockFace",
        radius_bottom=1.45,
        radius_top=1.45,
        height=0.35,
        loc=(tower_x + 4.18, tower_y, 24.8),
        material=mats.portland_dark,
        segments=24,
        collection=coll,
    )
    # Note: rotate clock face to face +X (East)
    cf = bpy.data.objects.get("No1Poultry_ClockFace")
    if cf is not None:
        cf.rotation_euler = (0.0, math.radians(90.0), 0.0)
    # Crown ring & stepped postmodern cap
    add_cylinder(
        "No1Poultry_ClockTower_Cap",
        radius_bottom=4.55,
        radius_top=4.35,
        height=1.8,
        loc=(tower_x, tower_y, 32.0),
        material=mats.poultry_trim,
        segments=28,
        collection=coll,
    )
    add_cylinder(
        "No1Poultry_ClockTower_Lantern",
        radius_bottom=2.5,
        radius_top=2.2,
        height=2.8,
        loc=(tower_x, tower_y, 33.8),
        material=mats.roof_copper,
        segments=20,
        collection=coll,
    )

    # 4. Deeply recessed postmodern window bands along the Poultry (north) & QVS (south) facades
    # North facade along Poultry: (-78.51, 6.52) -> (-157.27, 28.91)
    # South facade along QVS: (-78.38, 0.70) -> (-168.63, -34.42)
    facades = [
        ("N", (-78.51, 6.52), (-157.27, 28.91), 1.0),
        ("S", (-78.38, 0.70), (-168.63, -34.42), -1.0),
    ]
    for label, p0, p1, side_sign in facades:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        flen = math.hypot(dx, dy)
        tx, ty = dx / flen, dy / flen
        # Outward normal: for N edge heading WNW, right-hand normal (-ty, tx) points SSW (inward), so flip!
        nx, ny = (ty, -tx) if side_sign > 0 else (-ty, tx)
        rot_z = math.atan2(ty, tx)
        for bay in range(1, 14):
            s = 5.2 + bay * 5.4
            if s > flen - 6.0:
                break
            bx = p0[0] + tx * s + nx * 0.06
            by = p0[1] + ty * s + ny * 0.06
            for fz in (3.2, 8.2, 13.0, 17.8, 21.8):
                add_box(
                    f"No1Poultry_Win_{label}_{bay}_{int(fz)}",
                    (3.1, 0.18, 2.5 if fz > 4.0 else 4.2),
                    (bx, by, fz),
                    mats.dark_glass,
                    rot_z=rot_z,
                    collection=coll,
                )

    return {bldg.osm_id}, [poly]
