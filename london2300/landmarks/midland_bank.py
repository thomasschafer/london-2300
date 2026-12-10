"""Sir Edwin Lutyens' Midland Bank (27 Poultry / 'The Ned', 1924-39) and adjacent 1 Princes Street
(Sir Edwin Cooper's 1931 Portland stone classical corner building) along the north side of
Mansion House Street and Poultry.

Grounded on real OSM footprints (way/159646583 and way/143412657).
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
    add_entablature,
    extrude_polygon,
    get_collection,
)


def _detail_classical_facade(
    prefix: str,
    p0: tuple[float, float],
    p1: tuple[float, float],
    outward_hint: tuple[float, float],
    main_h: float,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    *,
    bay_spacing: float = 4.4,
    with_giant_columns: bool = True,
    with_awnings: bool = False,
) -> None:
    """Apply rich 1920s-30s Lutyens/Cooper Portland-stone architectural rhythm along a straight facade edge."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    flen = math.hypot(dx, dy)
    if flen < 6.0:
        return
    tx, ty = dx / flen, dy / flen
    # Choose normal aligned with outward_hint
    nx, ny = -ty, tx
    if nx * outward_hint[0] + ny * outward_hint[1] < 0:
        nx, ny = -nx, -ny
    rot_z = math.atan2(ty, tx)

    # Strong rusticated channelled ground-storey string courses & entablature ledges
    for z_band, depth, thick in ((0.45, 0.45, 0.90), (6.4, 0.55, 0.42), (18.8, 0.48, 0.34)):
        if z_band < main_h - 1.5:
            add_box(
                f"{prefix}_Band_{z_band:.1f}",
                (flen + 0.2, depth, thick),
                (p0[0] + tx * (flen * 0.5) + nx * (depth * 0.35), p0[1] + ty * (flen * 0.5) + ny * (depth * 0.35), z_band),
                mats.portland_clean,
                rot_z=rot_z,
                collection=coll,
            )

    # Bold projecting classical cornice with dentils crowning the main facade
    add_entablature(
        f"{prefix}_MainEntab",
        flen + 0.6,
        1.1,
        1.95,
        (p0[0] + tx * (flen * 0.5) + nx * 0.25, p0[1] + ty * (flen * 0.5) + ny * 0.25, main_h - 1.75),
        rot_z,
        mats.portland_clean,
        collection=coll,
        dentils=True,
    )

    n_bays = max(2, int((flen - 3.0) / bay_spacing))
    actual_step = (flen - 3.6) / n_bays
    for bi in range(n_bays):
        s = 1.8 + (bi + 0.5) * actual_step
        bx = p0[0] + tx * s + nx * 0.08
        by = p0[1] + ty * s + ny * 0.08

        # 1. Heavy rusticated ground-floor banking arch opening + bronze grille / recessed shop glazing
        add_box(f"{prefix}_GndSurround_{bi}", (actual_step * 0.72, 0.36, 5.1), (bx, by, 2.75), mats.portland_dark, rot_z=rot_z, collection=coll)
        add_box(f"{prefix}_GndKeystone_{bi}", (0.52, 0.52, 0.72), (bx + nx * 0.12, by + ny * 0.12, 5.15), mats.portland_clean, rot_z=rot_z, collection=coll)
        add_box(f"{prefix}_GndGlass_{bi}", (actual_step * 0.54, 0.40, 4.4), (bx + nx * 0.05, by + ny * 0.05, 2.55), mats.shopfront_glass, rot_z=rot_z, collection=coll)
        # Bronze transom & vertical glazing bars
        add_box(f"{prefix}_GndBarH_{bi}", (actual_step * 0.56, 0.44, 0.16), (bx + nx * 0.07, by + ny * 0.07, 3.65), mats.bronze_patina, rot_z=rot_z, collection=coll)
        add_box(f"{prefix}_GndBarV_{bi}", (0.14, 0.44, 4.4), (bx + nx * 0.07, by + ny * 0.07, 2.55), mats.bronze_patina, rot_z=rot_z, collection=coll)

        # Subtle sloped fabric café/shop awning (rich muted heritage colours + downward slope & front valance)
        if with_awnings and bi % 2 == 0:
            local_y_dot_n = (-ty) * nx + tx * ny
            tilt_sign = -1.0 if local_y_dot_n > 0 else 1.0
            muted_pool = [mats.awnings[0], mats.awnings[1], mats.awnings[3]]
            aw_mat = muted_pool[(bi // 2) % len(muted_pool)]
            aw_x = bx + nx * 0.72
            aw_y = by + ny * 0.72
            add_box(
                f"{prefix}_Awning_{bi}",
                (actual_step * 0.62, 1.35, 0.07),
                (aw_x, aw_y, 3.82),
                aw_mat,
                rot=(tilt_sign * math.radians(22.0), 0.0, rot_z),
                collection=coll,
            )
            add_box(
                f"{prefix}_AwningValance_{bi}",
                (actual_step * 0.62, 0.06, 0.26),
                (bx + nx * 1.34, by + ny * 1.34, 3.45),
                aw_mat,
                rot_z=rot_z,
                collection=coll,
            )

        # 2. Upper-floor deeply framed classical Portland-stone windows with sills, hoods & mullions
        floor_zs = [9.2, 13.4, 17.4, 21.4]
        for fz in floor_zs:
            if fz + 2.2 > main_h - 1.4:
                break
            wh = 2.65 if fz < 16.0 else 2.25
            ww = actual_step * 0.46
            add_box(f"{prefix}_WinArch_{bi}_{int(fz)}", (ww + 0.52, 0.28, wh + 0.46), (bx, by, fz), mats.portland_clean, rot_z=rot_z, collection=coll)
            add_box(f"{prefix}_WinSill_{bi}_{int(fz)}", (ww + 0.72, 0.48, 0.24), (bx + nx * 0.12, by + ny * 0.12, fz - wh * 0.5 - 0.22), mats.portland_clean, rot_z=rot_z, collection=coll)
            if fz < 12.0:
                # Projecting pediment/hood over piano-nobile windows
                add_box(f"{prefix}_WinHood_{bi}_{int(fz)}", (ww + 0.82, 0.56, 0.30), (bx + nx * 0.16, by + ny * 0.16, fz + wh * 0.5 + 0.28), mats.portland_clean, rot_z=rot_z, collection=coll)
            add_box(f"{prefix}_WinGlass_{bi}_{int(fz)}", (ww, 0.34, wh), (bx + nx * 0.04, by + ny * 0.04, fz), mats.dark_glass, rot_z=rot_z, collection=coll)
            add_box(f"{prefix}_WinMulV_{bi}_{int(fz)}", (0.11, 0.37, wh), (bx + nx * 0.06, by + ny * 0.06, fz), mats.portland_clean, rot_z=rot_z, collection=coll)
            add_box(f"{prefix}_WinMulH_{bi}_{int(fz)}", (ww, 0.37, 0.11), (bx + nx * 0.06, by + ny * 0.06, fz + 0.22), mats.portland_clean, rot_z=rot_z, collection=coll)

        # 3. Engaged giant pilasters / fluted columns rising between bays across the piano nobile!
        if bi < n_bays:
            s_pier = 1.8 + bi * actual_step
            px = p0[0] + tx * s_pier + nx * 0.32
            py = p0[1] + ty * s_pier + ny * 0.32
            if with_giant_columns and (bi % 2 == 1):
                add_classical_column(
                    f"{prefix}_GiantCol_{bi}",
                    (px + nx * 0.18, py + ny * 0.18),
                    z_base=6.6,
                    height=min(12.2, main_h - 8.4),
                    radius=0.38,
                    material=mats.portland_column,
                    collection=coll,
                    segments=16,
                    fluted=True,
                )
            else:
                add_box(
                    f"{prefix}_Pilaster_{bi}",
                    (0.72, 0.56, main_h - 8.2),
                    (px, py, 6.6 + (main_h - 8.2) * 0.5),
                    mats.portland_clean,
                    rot_z=rot_z,
                    collection=coll,
                )


def build_midland_bank(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build Lutyens' Midland Bank (27 Poultry / 'The Ned') + adjacent 1 Princes St Portland-stone heritage block."""
    coll = get_collection("Landmark_MidlandBank")
    excluded_ids: set[int] = set()
    excluded_polys: list[Polygon] = []

    # --- 1. Lutyens' Midland Bank (The Ned, 27 Poultry, way/159646583) ---
    ned_matches = find_buildings_by_name(osm, "the ned")
    if not ned_matches:
        ned_matches = [b for b in osm.buildings if b.osm_id == 159646583]
    if ned_matches:
        ned = ned_matches[0]
        poly = ned.polygon
        excluded_ids.add(ned.osm_id)
        excluded_polys.append(poly)

        # Main monumental Portland stone palace block (0..22.8m)
        main_h = 22.8
        extrude_polygon("MidlandBank_MainBody", poly, 0.0, main_h, mats.portland_weathered, mats.roof_slate, coll)
        # Rusticated ground-floor plinth base (0..6.4m)
        extrude_polygon("MidlandBank_RusticatedBase", poly.buffer(0.24, join_style=2), 0.0, 6.4, mats.portland_dark, mats.portland_clean, coll)

        # Signature Lutyens stepped setback attic storeys (two crisp retreating Portland stone tiers!)
        tier1 = poly.buffer(-2.6, join_style=2)
        if tier1.geom_type == "Polygon" and tier1.area > 200:
            extrude_polygon("MidlandBank_AtticTier1", tier1, main_h, main_h + 4.4, mats.portland_clean, mats.roof_slate, coll)
        tier2 = poly.buffer(-6.2, join_style=2)
        if tier2.geom_type == "Polygon" and tier2.area > 120:
            extrude_polygon("MidlandBank_AtticTier2", tier2, main_h + 4.4, main_h + 8.0, mats.portland_weathered, mats.roof_copper, coll)

        # Detailed Poultry south front: (-58.81, 15.65) -> (-109.62, 29.10), facing SSW toward Poultry & No 1 Poultry!
        _detail_classical_facade(
            "MidlandBank_South",
            (-58.81, 15.65),
            (-109.62, 29.10),
            outward_hint=(0.26, -0.96),
            main_h=main_h,
            mats=mats,
            coll=coll,
            bay_spacing=4.2,
            with_giant_columns=True,
            with_awnings=False,
        )
        # Visible east return along St Mildred's Court: (-58.81, 15.65) -> (-55.08, 29.09)
        _detail_classical_facade(
            "MidlandBank_East",
            (-58.81, 15.65),
            (-55.08, 29.09),
            outward_hint=(0.96, -0.26),
            main_h=main_h,
            mats=mats,
            coll=coll,
            bay_spacing=4.4,
            with_giant_columns=False,
        )

        # Lutyens' iconic twin corner domed pavilions / stone cupolas crowning the SE & SW Poultry corners!
        for label, (kx, ky) in (("SE", (-61.5, 20.5)), ("SW", (-105.5, 32.5))):
            add_box(f"MidlandBank_CupolaBase_{label}", (7.6, 7.6, 5.2), (kx, ky, main_h + 2.6), mats.portland_clean, rot_z=math.radians(-15.0), collection=coll)
            add_box(f"MidlandBank_CupolaCornice_{label}", (8.3, 8.3, 0.55), (kx, ky, main_h + 5.3), mats.portland_clean, rot_z=math.radians(-15.0), collection=coll)
            add_cylinder(f"MidlandBank_CupolaDrum_{label}", 3.1, 3.0, 3.6, (kx, ky, main_h + 5.5), mats.portland_column, segments=20, collection=coll)
            add_cylinder(f"MidlandBank_CupolaDome_{label}", 3.15, 0.5, 3.2, (kx, ky, main_h + 9.1), mats.roof_copper, segments=24, collection=coll)
            add_cylinder(f"MidlandBank_CupolaFinial_{label}", 0.24, 0.08, 1.8, (kx, ky, main_h + 12.2), mats.bronze_patina, segments=10, collection=coll)

    # --- 2. 1 Princes Street (Sir Edwin Cooper's 1931 Portland stone National Provincial Bank, way/143412657) ---
    # Sits right on the immediate right-hand side as we walk west along Mansion House St toward Poultry!
    p1_matches = [b for b in osm.buildings if b.osm_id == 143412657]
    if p1_matches:
        p1 = p1_matches[0]
        poly1 = p1.polygon
        excluded_ids.add(p1.osm_id)
        excluded_polys.append(poly1)

        p1_h = 25.5
        extrude_polygon("OnePrinces_MainBody", poly1, 0.0, p1_h, mats.portland_weathered, mats.roof_slate, coll)
        extrude_polygon("OnePrinces_RusticatedBase", poly1.buffer(0.24, join_style=2), 0.0, 6.4, mats.portland_dark, mats.portland_clean, coll)

        # Stepped classical Portland stone attic + mansard crown
        p1_attic = poly1.buffer(-2.8, join_style=2)
        if p1_attic.geom_type == "Polygon" and p1_attic.area > 120:
            extrude_polygon("OnePrinces_Attic", p1_attic, p1_h, p1_h + 4.8, mats.portland_clean, mats.roof_slate, coll)

        # Mansion House Street south front (directly flanking our camera walk on the right!)
        _detail_classical_facade(
            "OnePrinces_South",
            (-21.26, 11.49),
            (-52.61, 14.84),
            outward_hint=(-0.10, -0.99),
            main_h=p1_h,
            mats=mats,
            coll=coll,
            bay_spacing=4.3,
            with_giant_columns=True,
            with_awnings=True,
        )
        # Bank junction curved SE frontage facing Bank of England & Mansion House
        _detail_classical_facade(
            "OnePrinces_SE",
            (-13.63, 22.51),
            (-21.26, 11.49),
            outward_hint=(0.82, -0.57),
            main_h=p1_h,
            mats=mats,
            coll=coll,
            bay_spacing=4.2,
            with_giant_columns=True,
            with_awnings=False,
        )

    return excluded_ids, excluded_polys
