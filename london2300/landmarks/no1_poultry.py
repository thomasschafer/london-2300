"""No 1 Poultry landmark (James Stirling's Grade II* striped pink & yellow postmodern corner,
detailed with recessed ground arcade, deep mullioned windows, UV clock dial, and rooftop pergola).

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
    add_uv_quad,
    extrude_polygon,
    get_collection,
)


def build_no1_poultry(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build detailed Chunk 2 No 1 Poultry with banded stonework, prow clock tower, arcade, and rooftop greenery."""
    coll = get_collection("Landmark_No1Poultry")
    matches = find_buildings_by_name(osm, "no 1 poultry")
    if not matches:
        raise RuntimeError("Could not find No 1 Poultry in OSM data")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    # 1. Main striped pink-and-yellow postmodern wedge mass (z = 0..24.2m)
    main_h = 24.2
    extrude_polygon("No1Poultry_MainWedge", poly, 0.0, main_h, mats.poultry_striped, mats.roof_slate, coll)

    # Projecting moulded cornice belt & rooftop terrace parapet (Coq d'Argent roof garden silhouette!)
    extrude_polygon("No1Poultry_Cornice", poly.buffer(0.45, join_style=2), main_h - 0.75, main_h + 0.12, mats.poultry_trim, mats.poultry_trim, coll)
    roof_ring = poly.buffer(0.22, join_style=2).difference(poly.buffer(-1.05, join_style=2))
    if roof_ring.geom_type == "Polygon":
        extrude_polygon("No1Poultry_RoofParapet", roof_ring, main_h + 0.12, main_h + 1.55, mats.poultry_trim, mats.poultry_trim, coll)
    # Rooftop garden planting bed inset slightly behind parapet
    garden_poly = poly.buffer(-1.8, join_style=2)
    if garden_poly.geom_type == "Polygon" and garden_poly.area > 50:
        extrude_polygon("No1Poultry_RoofGarden", garden_poly, main_h + 0.1, main_h + 0.85, mats.foliage_planter, mats.foliage_planter, coll)

    # 2. Iconic eastern prow (v0 (-78.38, 0.70) to v36 (-78.51, 6.52) -> centre (-78.45, 3.61))
    prow_x, prow_y = -78.45, 3.61
    # Deeply recessed ground entrance loggia & glazing
    add_box("No1Poultry_ProwGroundRecess", (1.6, 5.1, 6.4), (prow_x + 0.12, prow_y, 3.2), mats.shopfront_glass, collection=coll)
    add_box("No1Poultry_ProwDoorLintel", (1.8, 5.6, 0.55), (prow_x + 0.25, prow_y, 6.55), mats.poultry_trim, collection=coll)
    # Chunky flanking sandstone prow piers with chamfered corners
    for dy in (-2.48, 2.48):
        add_box(f"No1Poultry_ProwPier_{'S' if dy < 0 else 'N'}", (2.25, 1.18, main_h + 0.65), (prow_x - 0.08, prow_y + dy, (main_h + 0.65) * 0.5), mats.poultry_striped, bevel=0.08, collection=coll)

    # Recessed mid-level prow loggia with chunky central Stirling cylindrical pier & iron balustrade
    add_box("No1Poultry_ProwLoggiaRecess", (1.5, 4.4, 7.6), (prow_x + 0.10, prow_y, 12.2), mats.dark_glass, collection=coll)
    add_cylinder("No1Poultry_ProwColumn", 0.58, 0.58, 7.6, (prow_x + 0.55, prow_y, 8.4), mats.poultry_trim, segments=20, collection=coll)
    add_box("No1Poultry_ProwLoggiaRail", (0.14, 4.5, 1.05), (prow_x + 0.85, prow_y, 8.95), mats.dark_iron, collection=coll)

    # Projecting "ship's bow" cantilevered lookout balcony at z=16.4m with dark iron railings
    add_box("No1Poultry_ProwBalcony", (3.2, 5.6, 0.95), (prow_x + 0.95, prow_y, 16.45), mats.poultry_trim, bevel=0.06, collection=coll)
    add_box("No1Poultry_ProwBalconyRailFront", (0.12, 5.4, 1.05), (prow_x + 2.45, prow_y, 17.45), mats.dark_iron, collection=coll)
    for dy in (-2.68, 2.68):
        add_box(f"No1Poultry_ProwBalconyRailSide_{dy:.1f}", (2.9, 0.12, 1.05), (prow_x + 1.0, prow_y + dy, 17.45), mats.dark_iron, collection=coll)

    # 3. Iconic cylindrical striped clock tower rising above the prow (z = 16.0..36.8m)
    tower_x, tower_y = -82.2, 3.55
    add_cylinder("No1Poultry_ClockTower_Shaft", 4.2, 4.2, 16.5, (tower_x, tower_y, 16.0), mats.poultry_striped, segments=32, collection=coll)
    add_cylinder("No1Poultry_ClockTower_Glazing", 3.72, 3.72, 3.6, (tower_x, tower_y, 28.0), mats.dark_glass, segments=24, collection=coll)
    for i in range(4):
        ang = math.radians(45 + i * 90)
        add_box(
            f"No1Poultry_ClockPier_{i}",
            (1.18, 1.18, 4.5),
            (tower_x + 3.85 * math.cos(ang), tower_y + 3.85 * math.sin(ang), 29.8),
            mats.poultry_trim,
            rot_z=ang,
            collection=coll,
        )

    # Moulded stone bezel + crisp UV-mapped postmodern clock face pointing straight EAST toward Bank junction!
    bezel = add_cylinder("No1Poultry_ClockBezel", 1.62, 1.62, 0.34, (tower_x + 4.10, tower_y, 24.8), mats.poultry_trim, segments=28, collection=coll)
    bezel.rotation_euler = (0.0, math.radians(90.0), 0.0)
    add_uv_quad(
        "No1Poultry_ClockDial",
        width=2.85,
        height=2.85,
        loc=(tower_x + 4.46, tower_y, 24.8),
        normal_xy=(1.0, 0.0),
        material=mats.poultry_clock,
        collection=coll,
    )

    # Crown cornice ring, gallery railing & copper-patinated postmodern cupola lantern
    add_cylinder("No1Poultry_ClockTower_CapLow", 4.45, 4.65, 0.9, (tower_x, tower_y, 31.8), mats.poultry_trim, segments=32, collection=coll)
    add_cylinder("No1Poultry_ClockTower_CapTop", 4.65, 4.35, 1.0, (tower_x, tower_y, 32.7), mats.poultry_trim, segments=32, collection=coll)
    add_cylinder("No1Poultry_ClockTower_Lantern", 2.55, 2.25, 2.9, (tower_x, tower_y, 33.7), mats.roof_copper, segments=24, collection=coll)
    add_cylinder("No1Poultry_ClockTower_Finial", 0.22, 0.08, 2.2, (tower_x, tower_y, 36.5), mats.bronze_patina, segments=10, collection=coll)

    # 4. Crisp architectural fenestration along Poultry (N) & Queen Victoria Street (S) facades:
    # Recessed stone-framed bays with dark glazing, horizontal mullions, projecting sills & ground-floor shopfronts
    facades = [
        ("N", (-78.51, 6.52), (-157.27, 28.91), 1.0),
        ("S", (-78.38, 0.70), (-168.63, -34.42), -1.0),
    ]
    for label, p0, p1, side_sign in facades:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        flen = math.hypot(dx, dy)
        tx, ty = dx / flen, dy / flen
        nx, ny = (ty, -tx) if side_sign > 0 else (-ty, tx)
        rot_z = math.atan2(ty, tx)

        # Horizontal string-course stone ledges wrapping the flank
        for lz in (6.4, 15.6, 20.2):
            add_box(
                f"No1Poultry_String_{label}_{int(lz)}",
                (flen - 4.0, 0.36, 0.28),
                (p0[0] + tx * (flen * 0.5) + nx * 0.12, p0[1] + ty * (flen * 0.5) + ny * 0.12, lz),
                mats.poultry_trim,
                rot_z=rot_z,
                collection=coll,
            )

        for bay in range(1, 15):
            s = 4.6 + bay * 5.2
            if s > flen - 5.5:
                break
            bx = p0[0] + tx * s + nx * 0.06
            by = p0[1] + ty * s + ny * 0.06

            # Ground-floor double-height recessed shopfront arcade + chunky stone flanking piers
            add_box(f"No1Poultry_ShopGlass_{label}_{bay}", (3.4, 0.22, 4.9), (bx, by, 2.55), mats.shopfront_glass, rot_z=rot_z, collection=coll)
            add_box(f"No1Poultry_ShopPier_{label}_{bay}", (0.85, 0.52, 6.2), (bx + tx * 2.55 + nx * 0.16, by + ty * 2.55 + ny * 0.16, 3.1), mats.poultry_trim, rot_z=rot_z, collection=coll)

            # Upper-floor deep-set mullioned windows with projecting stone sills & dark frames
            for fz in (8.6, 12.8, 17.6, 21.8):
                wh = 2.45 if fz < 20.0 else 2.15
                add_box(f"No1Poultry_WinFrame_{label}_{bay}_{int(fz)}", (3.45, 0.24, wh + 0.32), (bx, by, fz), mats.dark_iron, rot_z=rot_z, collection=coll)
                add_box(f"No1Poultry_WinGlass_{label}_{bay}_{int(fz)}", (3.15, 0.28, wh), (bx + nx * 0.02, by + ny * 0.02, fz), mats.dark_glass, rot_z=rot_z, collection=coll)
                add_box(f"No1Poultry_WinMullion_{label}_{bay}_{int(fz)}", (0.14, 0.32, wh), (bx + nx * 0.03, by + ny * 0.03, fz), mats.dark_iron, rot_z=rot_z, collection=coll)
                add_box(f"No1Poultry_WinSill_{label}_{bay}_{int(fz)}", (3.65, 0.42, 0.22), (bx + nx * 0.14, by + ny * 0.14, fz - wh * 0.5 - 0.18), mats.poultry_trim, rot_z=rot_z, collection=coll)

    return {bldg.osm_id}, [poly]
