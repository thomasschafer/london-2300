"""Bank of England landmark (Soane windowless curtain wall, coupled Corinthian bays, Tivoli corner,
and Sir Herbert Baker's 1920s-30s upper block with pedimented portico & paired copper cupolas).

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
    add_entablature,
    add_pediment,
    add_uv_quad,
    extrude_polygon,
    get_collection,
)


def _unit_2d(ax: float, ay: float, bx: float, by: float) -> tuple[float, float, float]:
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 1.0, 0.0, 0.0
    return dx / length, dy / length, length


def _add_pediment_relief(
    name: str,
    cx: float,
    cy: float,
    z0: float,
    width: float,
    peak_h: float,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    rot_z: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
) -> None:
    """Block out sculpted allegorical relief figures inside a classical pediment tympanum."""
    # 7 classical figures tapering in height to match the triangular tympanum slope
    specs = [
        (0.0, 0.72, 1.05),
        (-0.16, 0.56, 0.85),
        (0.16, 0.56, 0.85),
        (-0.32, 0.40, 0.78),
        (0.32, 0.40, 0.78),
        (-0.46, 0.24, 0.65),
        (0.46, 0.24, 0.65),
    ]
    for i, (u, h_frac, w_fig) in enumerate(specs):
        fh = max(0.6, peak_h * h_frac)
        fx = cx + tx * (u * width * 0.42) + nx * 0.22
        fy = cy + ty * (u * width * 0.42) + ny * 0.22
        add_box(
            f"{name}_fig_{i}",
            (w_fig, 0.48, fh),
            (fx, fy, z0 + fh * 0.5 + 0.12),
            mat,
            rot_z=rot_z,
            bevel=0.12,
            collection=coll,
        )


def build_bank_of_england(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build detailed Chunk 2 Bank of England: Soane's coupled-column windowless curtain wall + Baker's block."""
    coll = get_collection("Landmark_BankOfEngland")
    matches = find_buildings_by_name(osm, "bank of england")
    if not matches:
        raise RuntimeError("Could not find Bank of England in OSM data")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    # 1. Soane's windowless single-storey curtain wall (~12.4 m tall)
    soane_h = 12.4
    extrude_polygon(
        "BoE_Soane_CurtainWall",
        poly,
        z0=0.0,
        z1=soane_h,
        wall_mat=mats.portland_weathered,
        roof_mat=mats.roof_slate,
        collection=coll,
    )

    # Multi-stepped rusticated granite/Portland base plinth (0..2.2m)
    extrude_polygon("BoE_Soane_PlinthLow", poly.buffer(0.42, join_style=2), 0.0, 0.85, mats.portland_dark, mats.portland_dark, coll)
    extrude_polygon("BoE_Soane_PlinthMid", poly.buffer(0.28, join_style=2), 0.85, 2.05, mats.portland_dark, mats.portland_clean, coll)
    # Crisp projecting plinth coping ledge
    extrude_polygon("BoE_Soane_PlinthCap", poly.buffer(0.40, join_style=2), 2.05, 2.28, mats.portland_clean, mats.portland_clean, coll)

    # Projecting classical cornice & attic blocking course crowning Soane's curtain wall
    extrude_polygon("BoE_Soane_CorniceLow", poly.buffer(0.35, join_style=2), soane_h - 1.35, soane_h - 0.65, mats.portland_weathered, mats.portland_clean, coll)
    extrude_polygon("BoE_Soane_CorniceTop", poly.buffer(0.72, join_style=2), soane_h - 0.65, soane_h + 0.15, mats.portland_clean, mats.portland_clean, coll)
    attic_ring = poly.buffer(0.18, join_style=2).difference(poly.buffer(-0.95, join_style=2))
    if attic_ring.geom_type == "Polygon":
        extrude_polygon("BoE_Soane_AtticParapet", attic_ring, soane_h + 0.15, soane_h + 1.65, mats.portland_weathered, mats.portland_clean, coll)

    # 2. Threadneedle Street south front: authentic Soane rhythm!
    # Runs from SW corner (8.79, 24.73) to SE corner (103.54, 68.27), facing SSE.
    p_sw = (8.79, 24.73)
    p_se = (103.54, 68.27)
    tx, ty, wall_len = _unit_2d(p_sw[0], p_sw[1], p_se[0], p_se[1])
    nx, ny = ty, -tx
    rot_z = math.atan2(ty, tx)

    # Horizontal channelled rustication string bands across the curtain wall (subtle dressed courses)
    for z_band in (4.2, 6.4, 8.6):
        add_box(
            f"BoE_Soane_StringBand_{z_band:.1f}",
            (wall_len - 4.0, 0.14, 0.12),
            (p_sw[0] + tx * (wall_len * 0.5) + nx * 0.04, p_sw[1] + ty * (wall_len * 0.5) + ny * 0.04, z_band),
            mats.portland_clean,
            rot_z=rot_z,
            collection=coll,
        )

    # Continuous sleek dentilled entablature along the west & east wings of Soane's south front
    for wing_label, s0, s1 in (("W", 2.0, 39.5), ("E", 62.5, wall_len - 2.0)):
        wlen = s1 - s0
        sm = 0.5 * (s0 + s1)
        add_entablature(
            f"BoE_Soane_WingEntab_{wing_label}",
            wlen,
            1.45,
            1.65,
            (p_sw[0] + tx * sm + nx * 0.35, p_sw[1] + ty * sm + ny * 0.35, 11.15),
            rot_z,
            mats.portland_clean,
            collection=coll,
            dentils=True,
        )

    # Authentic Soane rhythm along the west & east wings of the Threadneedle St front:
    # Alternating blind recessed aedicule niches framed by COUPLED fluted Corinthian columns!
    wing_bays = [
        # West wing bay centres (between SW corner and central portico)
        8.5, 16.5, 24.5, 32.5,
        # East wing bay centres (between central portico and SE corner)
        69.5, 77.5, 85.5, 93.5,
    ]
    for idx, bay_s in enumerate(wing_bays):
        # Coupled fluted Corinthian columns flanking each blind niche (±2.45m from bay centre)
        for c_side, c_off in ((-1, -2.55), (1, 2.55)):
            s = bay_s + c_off
            cx = p_sw[0] + tx * s + nx * 0.62
            cy = p_sw[1] + ty * s + ny * 0.62
            # Grounded rusticated pedestal under each column
            add_box(
                f"BoE_ColPed_{idx}_{c_side}",
                (1.22, 1.32, 2.28),
                (cx, cy, 1.14),
                mats.portland_dark,
                rot_z=rot_z,
                collection=coll,
            )
            add_box(
                f"BoE_ColPedCap_{idx}_{c_side}",
                (1.36, 1.44, 0.22),
                (cx, cy, 2.28),
                mats.portland_clean,
                rot_z=rot_z,
                collection=coll,
            )
            add_classical_column(
                f"BoE_Soane_Col_{idx}_{c_side}",
                (cx, cy),
                z_base=2.36,
                height=8.85,
                radius=0.40,
                material=mats.portland_column,
                collection=coll,
                segments=18,
                fluted=True,
            )

        # Signature Soane blind recessed arched aedicule niche (strictly windowless!)
        mx = p_sw[0] + tx * bay_s + nx * 0.16
        my = p_sw[1] + ty * bay_s + ny * 0.16
        # Outer moulded stone surround
        add_box(f"BoE_NicheSurround_{idx}", (3.2, 0.34, 6.6), (mx, my, 6.2), mats.portland_clean, rot_z=rot_z, collection=coll)
        # Deeply shadowed blind stone recess
        add_box(f"BoE_NicheRecess_{idx}", (2.25, 0.42, 5.4), (mx + nx * 0.04, my + ny * 0.04, 6.0), mats.portland_dark, rot_z=rot_z, collection=coll)
        # Inner blind panel tablet + projecting sill & hood cornice + carved keystone
        add_box(f"BoE_NicheTablet_{idx}", (1.75, 0.46, 4.5), (mx + nx * 0.05, my + ny * 0.05, 5.9), mats.portland_weathered, rot_z=rot_z, collection=coll)
        add_box(f"BoE_NicheSill_{idx}", (3.45, 0.58, 0.32), (mx + nx * 0.12, my + ny * 0.12, 2.85), mats.portland_clean, rot_z=rot_z, collection=coll)
        add_box(f"BoE_NicheHood_{idx}", (3.55, 0.64, 0.38), (mx + nx * 0.16, my + ny * 0.16, 9.55), mats.portland_clean, rot_z=rot_z, collection=coll)
        add_box(f"BoE_NicheKeystone_{idx}", (0.52, 0.56, 0.72), (mx + nx * 0.14, my + ny * 0.14, 9.05), mats.portland_clean, rot_z=rot_z, collection=coll)

        # Rhythmic Soane attic stone pedestal + subtle carved urn above each bay
        ux = p_sw[0] + tx * bay_s + nx * 0.25
        uy = p_sw[1] + ty * bay_s + ny * 0.25
        add_box(f"BoE_AtticDie_{idx}", (2.2, 0.95, 1.65), (ux, uy, soane_h + 1.05), mats.portland_clean, rot_z=rot_z, collection=coll)

    # Central Threadneedle Street triumphal projecting Corinthian portico (coupled 3+3 colonnade)
    portico_mid_s = 51.0
    portico_cx = p_sw[0] + tx * portico_mid_s + nx * 1.45
    portico_cy = p_sw[1] + ty * portico_mid_s + ny * 1.45
    # Recessed dark triumphal entrance backdrop
    add_box("BoE_CentralBackdrop", (22.5, 1.8, 11.4), (portico_cx - nx * 0.55, portico_cy - ny * 0.55, 5.7), mats.portland_dark, rot_z=rot_z, collection=coll)
    # 6 grand coupled fluted Corinthian columns
    for k, off in enumerate((-9.6, -7.2, -3.2, 3.2, 7.2, 9.6)):
        px = portico_cx + tx * off + nx * 0.72
        py = portico_cy + ty * off + ny * 0.72
        add_box(f"BoE_CentralColPed_{k}", (1.42, 1.48, 2.05), (px, py, 1.025), mats.portland_dark, rot_z=rot_z, collection=coll)
        add_classical_column(
            f"BoE_CentralCol_{k}",
            (px, py),
            z_base=2.05,
            height=9.45,
            radius=0.49,
            material=mats.portland_column,
            collection=coll,
            segments=20,
            fluted=True,
        )
    # Monumental bronze-gated central entrance doorway with moulded architrave
    add_box("BoE_MainDoorFrame", (4.8, 0.65, 7.6), (portico_cx - nx * 0.15, portico_cy - ny * 0.15, 3.8), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("BoE_MainDoorway", (3.6, 0.75, 6.6), (portico_cx - nx * 0.12, portico_cy - ny * 0.12, 3.3), mats.bronze_patina, rot_z=rot_z, collection=coll)

    # A6: Quiet heritage signage showing the Bank of England is now a public museum (respecting Soane's facade):
    # (1) Understated inlaid-bronze fascia tablet over the central entrance doorway
    add_box("BoE_MuseumPlaqueBack", (4.2, 0.16, 1.12), (portico_cx + nx * 0.28, portico_cy + ny * 0.28, 7.95), mats.bronze_patina, rot_z=rot_z, collection=coll)
    add_uv_quad(
        "BoE_MuseumPlaque",
        width=4.0,
        height=1.0,
        loc=(portico_cx + nx * 0.38, portico_cy + ny * 0.38, 7.95),
        normal_xy=(nx, ny),
        material=mats.shop_signs["bank_museum"],
        collection=coll,
    )
    # (2) Low architectural stone-and-bronze museum entrance plinth beside the west wing facing Bank junction
    # (clearly legible as the walker crosses Bank toward Poultry!)
    plinth_s = 20.5
    plx = p_sw[0] + tx * plinth_s + nx * 2.15
    ply = p_sw[1] + ty * plinth_s + ny * 2.15
    add_box("BoE_MuseumSteleBase", (3.35, 0.42, 1.55), (plx, ply, 0.775), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("BoE_MuseumSteleFrame", (3.18, 0.46, 0.88), (plx, ply, 1.12), mats.bronze_patina, rot_z=rot_z, collection=coll)
    add_uv_quad(
        "BoE_MuseumSteleSign",
        width=3.04,
        height=0.76,
        loc=(plx + nx * 0.25, ply + ny * 0.25, 1.12),
        normal_xy=(nx, ny),
        material=mats.shop_signs["bank_museum"],
        collection=coll,
    )
    # Dentilled central entablature + stepped triumphal attic parapet
    add_entablature("BoE_CentralEntab", 23.6, 3.3, 2.3, (portico_cx, portico_cy, 11.5), rot_z, mats.portland_clean, collection=coll, dentils=True)
    add_box("BoE_CentralAttic", (22.4, 2.5, 2.2), (portico_cx, portico_cy, 14.9), mats.portland_weathered, rot_z=rot_z, collection=coll)

    # 3. Curved SW corner (Princes St / Threadneedle St) & Tivoli Corner (NW, Princes St / Lothbury)
    sw_cx, sw_cy = 5.9, 27.6
    for i in range(6):
        ang = math.radians(-145 + i * 24)
        col_x = sw_cx + 4.05 * math.cos(ang)
        col_y = sw_cy + 4.05 * math.sin(ang)
        add_box(f"BoE_SWCornerPed_{i}", (1.15, 1.15, 2.25), (col_x, col_y, 1.125), mats.portland_dark, rot_z=ang, collection=coll)
        add_classical_column(
            f"BoE_SWCornerCol_{i}",
            (col_x, col_y),
            z_base=2.25,
            height=9.0,
            radius=0.39,
            material=mats.portland_column,
            collection=coll,
            segments=16,
            fluted=True,
        )

    # Tivoli Corner (NW corner at Princes St / Lothbury)
    tiv_cx, tiv_cy = -46.2, 143.2
    add_cylinder("BoE_Tivoli_Drum", 4.2, 4.2, 15.0, (tiv_cx, tiv_cy, 0.0), mats.portland_weathered, segments=24, collection=coll)
    for i in range(8):
        ang = math.radians(95 + i * 22)
        add_classical_column(
            f"BoE_Tivoli_Col_{i}",
            (tiv_cx + 4.7 * math.cos(ang), tiv_cy + 4.7 * math.sin(ang)),
            z_base=2.0,
            height=9.6,
            radius=0.40,
            material=mats.portland_column,
            collection=coll,
            segments=16,
            fluted=True,
        )
    add_cylinder("BoE_Tivoli_Attic", 4.9, 4.5, 2.8, (tiv_cx, tiv_cy, 12.2), mats.portland_clean, segments=24, collection=coll)

    # Princes Street (west flank) attached fluted columns
    p_princes_s = (1.40, 27.41)
    p_princes_n = (-47.72, 135.76)
    ptx, pty, plen = _unit_2d(*p_princes_s, *p_princes_n)
    pnx, pny = -pty, ptx
    for i in range(1, 16):
        s = i * 6.8
        if s > plen - 6.0:
            break
        px = p_princes_s[0] + ptx * s + pnx * 0.55
        py = p_princes_s[1] + pty * s + pny * 0.55
        add_box(f"BoE_PrincesPed_{i}", (1.1, 1.1, 2.2), (px, py, 1.1), mats.portland_dark, collection=coll)
        add_classical_column(
            f"BoE_PrincesCol_{i}",
            (px, py),
            z_base=2.2,
            height=9.0,
            radius=0.39,
            material=mats.portland_column,
            collection=coll,
            segments=16,
            fluted=True,
        )

    # 4. Sir Herbert Baker's 1920s-30s upper neoclassical block rising behind Soane's curtain wall
    outer_only = Polygon(poly.exterior)
    baker_poly = outer_only.buffer(-11.0, join_style=2)
    if baker_poly.geom_type == "MultiPolygon":
        baker_poly = max(baker_poly.geoms, key=lambda g: g.area)
    baker_h = 30.2
    extrude_polygon("BoE_Baker_UpperBlock", baker_poly, 11.5, baker_h, mats.portland_clean, mats.roof_slate, coll)
    extrude_polygon("BoE_Baker_Cornice", baker_poly.buffer(0.75, join_style=2), baker_h - 1.3, baker_h + 0.25, mats.portland_clean, mats.roof_slate, coll)
    baker_attic = baker_poly.buffer(-4.5, join_style=2)
    if baker_attic.geom_type == "Polygon" and baker_attic.area > 100:
        extrude_polygon("BoE_Baker_Attic", baker_attic, baker_h, baker_h + 4.4, mats.portland_weathered, mats.roof_copper, coll)

    # Baker's elevated 6-column fluted Corinthian portico + dentilled entablature + sculpted pediment
    b_port_cx = p_sw[0] + tx * portico_mid_s - nx * 10.55
    b_port_cy = p_sw[1] + ty * portico_mid_s - ny * 10.55
    add_box("BoE_Baker_PorticoBackdrop", (21.5, 2.2, 13.8), (b_port_cx - nx * 1.4, b_port_cy - ny * 1.4, 20.6), mats.portland_dark, rot_z=rot_z, collection=coll)
    for k, off in enumerate((-8.8, -5.3, -1.8, 1.8, 5.3, 8.8)):
        add_classical_column(
            f"BoE_Baker_PorticoCol_{k}",
            (b_port_cx + tx * off + nx * 0.42, b_port_cy + ty * off + ny * 0.42),
            z_base=13.5,
            height=13.2,
            radius=0.54,
            material=mats.portland_column,
            collection=coll,
            segments=20,
            fluted=True,
        )
    add_entablature("BoE_Baker_PorticoEntab", 22.4, 3.2, 2.4, (b_port_cx, b_port_cy, 26.7), rot_z, mats.portland_clean, collection=coll, dentils=True)
    add_pediment(
        "BoE_Baker_PorticoPediment",
        width=22.6,
        depth=3.1,
        peak_height=4.6,
        loc=(b_port_cx, b_port_cy, 29.1),
        rot_z=rot_z,
        material=mats.portland_clean,
        trim_material=mats.portland_weathered,
        collection=coll,
        recess_tympanum=True,
    )
    # Sculpted relief figures inside Baker's pediment (Britannia & attendants)
    _add_pediment_relief(
        "BoE_Baker_Relief",
        b_port_cx + nx * 1.15,
        b_port_cy + ny * 1.15,
        29.1,
        20.0,
        3.8,
        tx,
        ty,
        nx,
        ny,
        rot_z,
        mats.portland_column,
        coll,
    )

    # Baker's flanking classical mullioned windows (clean stone architraves + sills + recessed dark glass)
    for side in (-1, 1):
        for col_i in range(4):
            s_win = portico_mid_s + side * (14.5 + col_i * 5.2)
            wx = p_sw[0] + tx * s_win - nx * 11.02
            wy = p_sw[1] + ty * s_win - ny * 11.02
            for floor_z in (16.5, 21.0, 25.5):
                add_box(f"BoE_Baker_WinArch_{side}_{col_i}_{int(floor_z)}", (2.35, 0.22, 3.25), (wx, wy, floor_z), mats.portland_clean, rot_z=rot_z, collection=coll)
                add_box(f"BoE_Baker_WinSill_{side}_{col_i}_{int(floor_z)}", (2.55, 0.42, 0.24), (wx + nx * 0.08, wy + ny * 0.08, floor_z - 1.68), mats.portland_clean, rot_z=rot_z, collection=coll)
                add_box(f"BoE_Baker_Win_{side}_{col_i}_{int(floor_z)}", (1.75, 0.26, 2.70), (wx + nx * 0.03, wy + ny * 0.03, floor_z), mats.dark_glass, rot_z=rot_z, collection=coll)
                # Vertical & horizontal stone mullion crossbars
                add_box(f"BoE_Baker_WinMulV_{side}_{col_i}_{int(floor_z)}", (0.12, 0.28, 2.70), (wx + nx * 0.04, wy + ny * 0.04, floor_z), mats.portland_clean, rot_z=rot_z, collection=coll)
                add_box(f"BoE_Baker_WinMulH_{side}_{col_i}_{int(floor_z)}", (1.75, 0.28, 0.12), (wx + nx * 0.04, wy + ny * 0.04, floor_z + 0.25), mats.portland_clean, rot_z=rot_z, collection=coll)

    # Baker's iconic paired domed roof pavilions / cupolas with columned drums & lantern finials
    for side_label, s_off in (("W", portico_mid_s - 28.0), ("E", portico_mid_s + 28.0)):
        px = p_sw[0] + tx * s_off - nx * 13.5
        py = p_sw[1] + ty * s_off - ny * 13.5
        add_box(f"BoE_Baker_PavBase_{side_label}", (9.2, 9.2, 5.4), (px, py, baker_h + 2.7), mats.portland_clean, rot_z=rot_z, collection=coll)
        add_box(f"BoE_Baker_PavCornice_{side_label}", (10.0, 10.0, 0.55), (px, py, baker_h + 5.5), mats.portland_clean, rot_z=rot_z, collection=coll)
        add_cylinder(f"BoE_Baker_PavDrum_{side_label}", 3.5, 3.4, 3.8, (px, py, baker_h + 5.7), mats.portland_column, segments=24, collection=coll)
        # Small engaged columns around cupola drum
        for ci in range(8):
            a = 2.0 * math.pi * ci / 8.0
            add_cylinder(f"BoE_Baker_PavCol_{side_label}_{ci}", 0.24, 0.22, 3.5, (px + 3.65 * math.cos(a), py + 3.65 * math.sin(a), baker_h + 5.8), mats.portland_column, segments=10, collection=coll)
        add_cylinder(f"BoE_Baker_PavDome_{side_label}", 3.55, 0.55, 3.4, (px, py, baker_h + 9.5), mats.roof_copper, segments=24, collection=coll)
        add_cylinder(f"BoE_Baker_PavFinial_{side_label}", 0.35, 0.12, 1.8, (px, py, baker_h + 12.8), mats.bronze_patina, segments=12, collection=coll)

    return {bldg.osm_id}, [poly]
