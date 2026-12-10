"""Mansion House landmark (George Dance the Elder, 1739-52: 6-column fluted Palladian portico on a
high rusticated arcaded podium with sweeping balustraded twin staircases and pediment relief).

Grounded on the real OSM footprint (way/33695114).
"""

from __future__ import annotations

import math

import bmesh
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
    extrude_polygon,
    get_collection,
    link_obj,
)


def _add_balustrade_run(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    height: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    baluster_spacing: float = 0.42,
) -> bpy.types.Object:
    """Create a classical stone balustrade (bottom plinth rail, turned baluster row, top coping rail)
    rising cleanly from p0 to p1 in 3D (handles both horizontal and sloped stair runs)."""
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    horiz = math.hypot(dx, dy)
    total = math.hypot(horiz, dz)
    rot_z = math.atan2(dy, dx)
    pitch = math.atan2(dz, max(horiz, 1e-6))

    bm = bmesh.new()

    def _add_bar(z_off: float, bar_h: float, bar_w: float):
        ret = bmesh.ops.create_cube(bm, size=1.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        for v in ret["verts"]:
            # Local bar along X (-total/2 .. +total/2), Y thickness, Z height
            lx = v.co.x * (total + 0.08)
            ly = v.co.y * bar_w
            lz = v.co.z * bar_h
            # Pitch up along X-Z plane
            rx = lx * cp - lz * sp
            rz = lx * sp + lz * cp + z_off
            # Rotate around Z into world
            v.co.x = (x0 + x1) * 0.5 + rx * cr - ly * sr
            v.co.y = (y0 + y1) * 0.5 + rx * sr + ly * cr
            v.co.z = (z0 + z1) * 0.5 + rz

    # Bottom curb rail & moulded top handrail
    _add_bar(0.11, 0.22, 0.34)
    _add_bar(height - 0.11, 0.22, 0.42)

    # Vertical stone balusters spaced evenly along the run
    n_bal = max(2, int(horiz / baluster_spacing))
    for i in range(n_bal):
        f = (i + 0.5) / n_bal
        bx = x0 + dx * f
        by = y0 + dy * f
        bz = z0 + dz * f
        bal_h = max(0.3, height - 0.36)
        ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=0.095, radius2=0.075, depth=bal_h)
        for v in ret["verts"]:
            v.co.x += bx
            v.co.y += by
            v.co.z += bz + 0.20 + bal_h * 0.5

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, coll)
    return obj


def build_mansion_house(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build detailed Chunk 2 Mansion House with authentic rusticated basement arches & balustraded twin stairs."""
    coll = get_collection("Landmark_MansionHouse")
    matches = find_buildings_by_name(osm, "mansion house")
    bldg = next((b for b in matches if b.name.lower() == "mansion house"), None)
    if bldg is None:
        raise RuntimeError("Could not find Mansion House in OSM data")
    poly = bldg.polygon

    # North portico edge in OSM runs from W corner (-35.84, -5.77) to E corner (-20.51, -11.21)
    p_w = (-35.84, -5.77)
    p_e = (-20.51, -11.21)
    dx, dy = p_e[0] - p_w[0], p_e[1] - p_w[1]
    portico_w = math.hypot(dx, dy)  # ~16.27m
    tx, ty = dx / portico_w, dy / portico_w  # W -> E along north front
    nx, ny = -ty, tx  # outward normal pointing NNE toward Bank junction
    rot_z = math.atan2(ty, tx)

    portico_cx = 0.5 * (p_w[0] + p_e[0])
    portico_cy = 0.5 * (p_w[1] + p_e[1])

    # 1. Main Palladian body (0..19.8m) with rusticated ground storey, string courses, cornice & roof balustrade
    body_h = 19.8
    extrude_polygon("MansionHouse_MainBody", poly, 0.0, body_h, mats.portland_weathered, mats.roof_slate, coll)
    extrude_polygon("MansionHouse_RusticatedBase", poly.buffer(0.28, join_style=2), 0.0, 4.7, mats.portland_dark, mats.portland_clean, coll)
    extrude_polygon("MansionHouse_BeltCourse", poly.buffer(0.42, join_style=2), 4.7, 5.15, mats.portland_clean, mats.portland_clean, coll)
    extrude_polygon("MansionHouse_CorniceLow", poly.buffer(0.45, join_style=2), body_h - 1.35, body_h - 0.65, mats.portland_weathered, mats.portland_clean, coll)
    extrude_polygon("MansionHouse_CorniceTop", poly.buffer(0.82, join_style=2), body_h - 0.65, body_h + 0.25, mats.portland_clean, mats.portland_clean, coll)

    balustrade = poly.buffer(0.18, join_style=2).difference(poly.buffer(-0.82, join_style=2))
    if balustrade.geom_type == "Polygon":
        extrude_polygon("MansionHouse_Balustrade", balustrade, body_h + 0.25, body_h + 1.80, mats.portland_clean, mats.portland_clean, coll)

    attic_poly = poly.buffer(-7.5, join_style=2)
    if attic_poly.geom_type == "Polygon" and attic_poly.area > 80:
        extrude_polygon("MansionHouse_EgyptianHallAttic", attic_poly, body_h, body_h + 4.6, mats.portland_weathered, mats.roof_slate, coll)

    # 2. High rusticated arcaded podium (z = 0..4.8m) with Mansion House's real front basement arches!
    podium_h = 4.8
    podium_depth = 4.8
    pcx = portico_cx + nx * (podium_depth * 0.42)
    pcy = portico_cy + ny * (podium_depth * 0.42)

    add_box("MansionHouse_Podium", (portico_w + 1.2, podium_depth, podium_h), (pcx, pcy, podium_h * 0.5), mats.portland_dark, rot_z=rot_z, collection=coll)
    # Crisp projecting podium cornice ledge at z = 4.8m
    add_box("MansionHouse_PodiumCornice", (portico_w + 1.8, podium_depth + 0.55, 0.36), (pcx, pcy, podium_h - 0.12), mats.portland_clean, rot_z=rot_z, collection=coll)

    # Three signature rusticated basement arches across the front of the podium (central archway + flanking arches)
    front_face_x = pcx + nx * (podium_depth * 0.5)
    front_face_y = pcy + ny * (podium_depth * 0.5)
    for k, (off, aw, ah) in enumerate(((-5.2, 2.3, 3.1), (0.0, 3.0, 3.6), (5.2, 2.3, 3.1))):
        ax = front_face_x + tx * off
        ay = front_face_y + ty * off
        # Heavy rusticated arch surround & keystone
        add_box(f"MansionHouse_BaseArchSurround_{k}", (aw + 0.85, 0.32, ah + 0.55), (ax, ay, ah * 0.5 + 0.15), mats.portland_weathered, rot_z=rot_z, collection=coll)
        add_box(f"MansionHouse_BaseArchKey_{k}", (0.58, 0.44, 0.78), (ax + nx * 0.08, ay + ny * 0.08, ah + 0.18), mats.portland_clean, rot_z=rot_z, collection=coll)
        # Deep shadowed recessed archway / iron grille doorway
        add_box(f"MansionHouse_BaseArchRecess_{k}", (aw, 0.40, ah), (ax + nx * 0.04, ay + ny * 0.04, ah * 0.5), mats.dark_iron, rot_z=rot_z, collection=coll)

    # 3. Real Mansion House twin sweeping balustraded staircases (descending E & W along the podium flanks!)
    # Each stair rises from ground level outside the podium flank up to a top landing flush with the portico floor,
    # fronted by a solid rusticated stepped spandrel wall topped by an authentic pierced stone balustrade!
    n_steps = 14
    stair_run = 5.4
    stair_w = 2.6
    for side in (-1, 1):
        step_d = stair_run / n_steps
        for i in range(n_steps):
            sh = podium_h * (i + 1) / n_steps
            dist_out = stair_run - (i + 0.5) * step_d
            step_x_off = side * (portico_w * 0.5 + 0.65 + dist_out)
            sx = pcx + tx * step_x_off + nx * 0.35
            sy = pcy + ty * step_x_off + ny * 0.35
            add_box(
                f"MansionHouse_Step_{'W' if side < 0 else 'E'}_{i}",
                (step_d + 0.05, stair_w, sh),
                (sx, sy, sh * 0.5),
                mats.portland_weathered,
                rot_z=rot_z,
                collection=coll,
            )
            # Rusticated solid spandrel base beneath the front balustrade
            add_box(
                f"MansionHouse_Spandrel_{'W' if side < 0 else 'E'}_{i}",
                (step_d + 0.06, 0.42, sh),
                (sx + nx * (stair_w * 0.5 + 0.15), sy + ny * (stair_w * 0.5 + 0.15), sh * 0.5),
                mats.portland_dark,
                rot_z=rot_z,
                collection=coll,
            )

        # Pierced classical stone balustrade sloping cleanly along the stair risers
        out_off = side * (portico_w * 0.5 + 0.65 + stair_run)
        in_off = side * (portico_w * 0.5 + 0.65)
        bal_fwd = 0.35 + stair_w * 0.5 + 0.15
        p_bot = (pcx + tx * out_off + nx * bal_fwd, pcy + ty * out_off + ny * bal_fwd, 0.25)
        p_top = (pcx + tx * in_off + nx * bal_fwd, pcy + ty * in_off + ny * bal_fwd, podium_h)
        _add_balustrade_run(f"MansionHouse_StairBal_{'W' if side < 0 else 'E'}", p_bot, p_top, height=1.12, mat=mats.portland_clean, coll=coll)

        # Heavy Palladian stone die-piers at foot & head of each staircase
        for label, px_off, pz_h in (("Foot", out_off + side * 0.35, 1.55), ("Head", in_off, podium_h + 1.25)):
            dx_p = pcx + tx * px_off + nx * bal_fwd
            dy_p = pcy + ty * px_off + ny * bal_fwd
            add_box(f"MansionHouse_Newel_{'W' if side < 0 else 'E'}_{label}", (0.72, 0.72, pz_h), (dx_p, dy_p, pz_h * 0.5), mats.portland_clean, rot_z=rot_z, collection=coll)
            add_box(f"MansionHouse_NewelCap_{'W' if side < 0 else 'E'}_{label}", (0.86, 0.86, 0.22), (dx_p, dy_p, pz_h + 0.11), mats.portland_clean, rot_z=rot_z, collection=coll)

    # Pierced front stone balustrade running between the 6 column pedestals across the podium front
    p_bal_w = (pcx - tx * (portico_w * 0.5 + 0.3) + nx * (podium_depth * 0.46), pcy - ty * (portico_w * 0.5 + 0.3) + ny * (podium_depth * 0.46), podium_h)
    p_bal_e = (pcx + tx * (portico_w * 0.5 + 0.3) + nx * (podium_depth * 0.46), pcy + ty * (portico_w * 0.5 + 0.3) + ny * (podium_depth * 0.46), podium_h)
    _add_balustrade_run("MansionHouse_PodiumFrontBal", p_bal_w, p_bal_e, height=1.12, mat=mats.portland_clean, coll=coll)

    # 4. 6-column fluted Palladian Corinthian portico standing on the high podium (z = 4.8..16.0m)
    col_h = 11.2
    col_r = 0.48
    add_box("MansionHouse_PorchBackdrop", (portico_w - 1.0, 1.4, col_h + 0.6), (portico_cx - nx * 0.5, portico_cy - ny * 0.5, podium_h + col_h * 0.5), mats.portland_dark, rot_z=rot_z, collection=coll)
    # Grand pedimented state entrance doorway inside the shadowed portico
    add_box("MansionHouse_DoorArchitrave", (4.3, 0.85, 6.2), (portico_cx + nx * 0.08, portico_cy + ny * 0.08, podium_h + 3.1), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("MansionHouse_MainDoors", (3.3, 0.95, 5.4), (portico_cx + nx * 0.12, portico_cy + ny * 0.12, podium_h + 2.7), mats.bronze_patina, rot_z=rot_z, collection=coll)
    add_box("MansionHouse_DoorHood", (4.8, 1.15, 0.45), (portico_cx + nx * 0.25, portico_cy + ny * 0.25, podium_h + 6.45), mats.portland_clean, rot_z=rot_z, collection=coll)

    col_front_cx = pcx + nx * (podium_depth * 0.33)
    col_front_cy = pcy + ny * (podium_depth * 0.33)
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
            segments=20,
            fluted=True,
        )

    # Dentilled entablature & deeply recessed triangular pediment with allegorical relief (London trampling Envy)
    ent_z0 = podium_h + col_h  # 16.0m
    ent_h = 2.2
    add_entablature("MansionHouse_Entab", portico_w + 1.2, podium_depth + 0.6, ent_h, (pcx, pcy, ent_z0), rot_z, mats.portland_clean, collection=coll, dentils=True)
    ped_z0 = ent_z0 + ent_h
    add_pediment(
        "MansionHouse_Pediment",
        width=portico_w + 1.6,
        depth=podium_depth + 0.5,
        peak_height=3.9,
        loc=(pcx, pcy, ped_z0),
        rot_z=rot_z,
        material=mats.portland_weathered,
        trim_material=mats.portland_clean,
        collection=coll,
        recess_tympanum=True,
    )
    # Sculpted relief figures inside Mansion House pediment
    tymp_x = pcx + nx * (podium_depth * 0.5 - 0.1)
    tymp_y = pcy + ny * (podium_depth * 0.5 - 0.1)
    for idx, (u, hf, fw) in enumerate(((0.0, 0.72, 1.0), (-0.22, 0.54, 0.85), (0.22, 0.54, 0.85), (-0.44, 0.34, 0.9), (0.44, 0.34, 0.9))):
        fh = 3.6 * hf
        add_box(
            f"MansionHouse_PedRelief_{idx}",
            (fw, 0.45, fh),
            (tymp_x + tx * (u * portico_w * 0.40) + nx * 0.22, tymp_y + ty * (u * portico_w * 0.40) + ny * 0.22, ped_z0 + fh * 0.5 + 0.12),
            mats.portland_column,
            rot_z=rot_z,
            bevel=0.12,
            collection=coll,
        )

    # 5. Flanking tall Palladian windows cleanly mounted on both north wings (and visible east flank along Walbrook/Lombard!)
    # Check exact OSM north wings: W wing (-41.24,-5.94)->(-36.50,-7.62), E wing (-17.68,-14.30)->(-10.62,-15.05)
    wing_win_centers = [
        ("W", -38.87, -6.78, rot_z, nx, ny),
        ("E", -14.15, -14.68, rot_z, nx, ny),
    ]
    for label, wx, wy, wrz, wnx, wny in wing_win_centers:
        for wz, wh in ((8.6, 3.6), (14.0, 2.8)):
            add_box(f"MansionHouse_WinArch_{label}_{int(wz)}", (2.25, 0.26, wh + 0.55), (wx + wnx * 0.12, wy + wny * 0.12, wz), mats.portland_clean, rot_z=wrz, collection=coll)
            add_box(f"MansionHouse_WinHood_{label}_{int(wz)}", (2.55, 0.52, 0.34), (wx + wnx * 0.22, wy + wny * 0.22, wz + wh * 0.5 + 0.38), mats.portland_clean, rot_z=wrz, collection=coll)
            add_box(f"MansionHouse_WinSill_{label}_{int(wz)}", (2.45, 0.45, 0.26), (wx + wnx * 0.18, wy + wny * 0.18, wz - wh * 0.5 - 0.28), mats.portland_clean, rot_z=wrz, collection=coll)
            add_box(f"MansionHouse_WinGlass_{label}_{int(wz)}", (1.65, 0.30, wh), (wx + wnx * 0.15, wy + wny * 0.15, wz), mats.dark_glass, rot_z=wrz, collection=coll)
            # Stone mullion crossbars
            add_box(f"MansionHouse_WinMulV_{label}_{int(wz)}", (0.11, 0.32, wh), (wx + wnx * 0.16, wy + wny * 0.16, wz), mats.portland_clean, rot_z=wrz, collection=coll)

    # East flank Palladian window rhythm (visible on the left side of still_mansion_house.png!)
    # OSM east edge runs from (-16.19, -25.09) to (-34.28, -75.81)
    ex0, ey0 = -16.19, -25.09
    ex1, ey1 = -34.28, -75.81
    edx, edy = ex1 - ex0, ey1 - ey0
    elen = math.hypot(edx, edy)
    etx, ety = edx / elen, edy / elen
    enx, eny = -ety, etx  # outward pointing ESE
    erot = math.atan2(ety, etx)
    for wi in range(1, 9):
        s = wi * 5.6
        if s > elen - 5.0:
            break
        wx = ex0 + etx * s + enx * 0.14
        wy = ey0 + ety * s + eny * 0.14
        for wz, wh in ((8.6, 3.5), (14.0, 2.7)):
            add_box(f"MansionHouse_EastArch_{wi}_{int(wz)}", (2.15, 0.24, wh + 0.5), (wx, wy, wz), mats.portland_clean, rot_z=erot, collection=coll)
            add_box(f"MansionHouse_EastWin_{wi}_{int(wz)}", (1.55, 0.28, wh), (wx + enx * 0.04, wy + eny * 0.04, wz), mats.dark_glass, rot_z=erot, collection=coll)

    return {bldg.osm_id}, [poly]
