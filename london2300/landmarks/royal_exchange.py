"""Royal Exchange landmark (8-column fluted Corinthian portico, engraved frieze inscription,
sculpted allegorical pediment, coffered porch, east clock tower, Duke of Wellington equestrian statue,
and London Troops War Memorial).

Grounded on real OSM footprints (way/367646970, way/367646971, way/256568922, way/256570706).
"""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Vector
from shapely.geometry import Polygon

from .. import humans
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
    link_obj,
)


def _build_wellington_statue(
    xy: tuple[float, float],
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    """Detailed blockout of the Duke of Wellington equestrian statue on its moulded granite plinth."""
    cx, cy = xy
    rot_z = math.radians(-168.0)
    cos_r, sin_r = math.cos(rot_z), math.sin(rot_z)

    def _w(lx, ly):
        return cx + lx * cos_r - ly * sin_r, cy + lx * sin_r + ly * cos_r

    # Moulded granite pedestal with bronze inscription tablets
    add_box("Wellington_Step1", (4.8, 3.0, 0.38), (cx, cy, 0.19), mats.portland_dark, rot_z=rot_z, collection=coll)
    add_box("Wellington_Step2", (4.1, 2.4, 0.40), (cx, cy, 0.58), mats.portland_dark, rot_z=rot_z, collection=coll)
    add_box("Wellington_PlinthFoot", (3.5, 1.9, 0.45), (cx, cy, 1.00), mats.portland_verdigris_plinth, rot_z=rot_z, collection=coll)
    add_box("Wellington_Pedestal", (3.0, 1.55, 2.35), (cx, cy, 2.35), mats.portland_verdigris_plinth, rot_z=rot_z, collection=coll)
    add_box("Wellington_CorniceLow", (3.35, 1.85, 0.22), (cx, cy, 3.60), mats.portland_verdigris_plinth, rot_z=rot_z, collection=coll)
    add_box("Wellington_CorniceTop", (3.55, 2.05, 0.24), (cx, cy, 3.82), mats.portland_verdigris_plinth, rot_z=rot_z, collection=coll)
    # Bronze inscription plaques on sides
    for sy in (-0.80, 0.80):
        px, py = _w(0.0, sy)
        add_box(f"Wellington_Plaque_{sy:.1f}", (1.8, 0.08, 0.72), (px, py, 2.45), mats.bronze_patina, rot_z=rot_z, collection=coll)

    # Sculpted bronze equestrian silhouette (Copenhagen & Duke of Wellington)
    z0 = 3.94
    # Horse chest, barrel, hindquarters
    add_box("Wellington_HorseBarrel", (1.95, 0.74, 0.88), _w(0.0, 0.0) + (z0 + 1.48,), mats.bronze_patina, rot_z=rot_z, bevel=0.22, collection=coll)
    add_box("Wellington_HorseChest", (0.78, 0.78, 0.92), _w(0.75, 0.0) + (z0 + 1.55,), mats.bronze_patina, rot_z=rot_z, bevel=0.24, collection=coll)
    add_box("Wellington_HorseRump", (0.76, 0.76, 0.86), _w(-0.78, 0.0) + (z0 + 1.50,), mats.bronze_patina, rot_z=rot_z, bevel=0.24, collection=coll)
    # Horse tail sweeping down
    add_box("Wellington_HorseTail", (0.28, 0.24, 1.15), _w(-1.22, 0.0) + (z0 + 1.05,), mats.bronze_patina, rot=(0.0, -0.25, rot_z), bevel=0.07, collection=coll)
    # Four tapered bronze legs with knee joints (one foreleg slightly poised)
    leg_specs = [
        (-0.78, -0.25, 0.0),
        (-0.78, 0.25, 0.0),
        (0.74, -0.25, 0.0),
        (0.84, 0.25, 0.14),
    ]
    for idx, (lx, ly, tilt) in enumerate(leg_specs):
        wx, wy = _w(lx, ly)
        add_cylinder(f"Wellington_Leg_{idx}", 0.08, 0.12, 1.28, (wx, wy, z0), mats.bronze_patina, segments=12, collection=coll)
    # Arched neck & sculpted head
    add_box("Wellington_HorseNeck", (0.58, 0.44, 1.02), _w(1.08, 0.0) + (z0 + 2.12,), mats.bronze_patina, rot=(0.0, 0.34, rot_z), bevel=0.12, collection=coll)
    add_box("Wellington_HorseHead", (0.74, 0.32, 0.36), _w(1.44, 0.0) + (z0 + 2.52,), mats.bronze_patina, rot=(0.0, 0.48, rot_z), bevel=0.08, collection=coll)
    # Duke of Wellington: upright cloaked torso, draped military cloak, boots, head & bicorne silhouette
    add_cylinder("Wellington_RiderTorso", 0.34, 0.27, 1.12, _w(-0.02, 0.0) + (z0 + 1.88,), mats.bronze_patina, segments=14, collection=coll)
    add_box("Wellington_RiderCloak", (0.58, 0.72, 0.82), _w(-0.14, 0.0) + (z0 + 2.24,), mats.bronze_patina, rot_z=rot_z, bevel=0.14, collection=coll)
    add_cylinder("Wellington_RiderHead", 0.16, 0.15, 0.34, _w(0.02, 0.0) + (z0 + 3.00,), mats.bronze_patina, segments=12, collection=coll)
    # Iconic cocked hat / bicorne crest
    add_box("Wellington_Hat", (0.48, 0.22, 0.18), _w(0.02, 0.0) + (z0 + 3.36,), mats.bronze_patina, rot_z=rot_z, bevel=0.04, collection=coll)


def _build_war_memorial(
    xy: tuple[float, float],
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    """Detailed blockout of the London Troops War Memorial (Aston Webb, 1920) west of the Royal Exchange."""
    cx, cy = xy
    rot_z = math.radians(10.0)
    cos_r, sin_r = math.cos(rot_z), math.sin(rot_z)

    # Stepped octagonal Portland base
    add_cylinder("WarMemorial_Step1", 3.8, 3.7, 0.32, (cx, cy, 0.0), mats.portland_dark, segments=8, collection=coll, smooth=False)
    add_cylinder("WarMemorial_Step2", 3.25, 3.15, 0.34, (cx, cy, 0.32), mats.portland_weathered, segments=8, collection=coll, smooth=False)
    add_cylinder("WarMemorial_Step3", 2.75, 2.65, 0.34, (cx, cy, 0.66), mats.portland_clean, segments=8, collection=coll, smooth=False)

    # Moulded podium & tall tapering cenotaph pylon (~12m)
    add_box("WarMemorial_Base", (2.8, 2.3, 2.4), (cx, cy, 2.2), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("WarMemorial_BaseCap", (3.05, 2.55, 0.32), (cx, cy, 3.55), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("WarMemorial_ShaftLow", (1.85, 1.50, 3.6), (cx, cy, 5.50), mats.portland_column, rot_z=rot_z, collection=coll)
    add_box("WarMemorial_ShaftTop", (1.60, 1.30, 3.4), (cx, cy, 9.00), mats.portland_column, rot_z=rot_z, collection=coll)
    # Bronze sculpted wreath medallions on west & east faces
    for sx in (-0.82, 0.82):
        add_cylinder(
            f"WarMemorial_Wreath_{sx:.1f}",
            0.48, 0.48, 0.14,
            (cx + sx * cos_r, cy + sx * sin_r, 7.6),
            mats.bronze_patina, segments=16, collection=coll,
        )
        wobj = bpy.data.objects.get(f"WarMemorial_Wreath_{sx:.1f}")
        if wobj:
            wobj.rotation_euler = (0.0, math.radians(90.0), rot_z)
    # Carved cornice crown + bronze sculptural finial (lion/urn silhouette)
    add_box("WarMemorial_Crown", (2.15, 1.80, 0.85), (cx, cy, 11.12), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("WarMemorial_AtticBlock", (1.55, 1.25, 0.65), (cx, cy, 11.88), mats.portland_weathered, rot_z=rot_z, collection=coll)
    add_cylinder("WarMemorial_Finial", 0.55, 0.28, 1.25, (cx, cy, 12.20), mats.bronze_patina, segments=16, collection=coll)

    # Flanking bronze WWI soldier statues on stepped side plinths
    for side in (-1, 1):
        sx = cx - side * 2.15 * sin_r
        sy = cy + side * 2.15 * cos_r
        add_box(f"WarMemorial_SidePlinth_{side}", (1.05, 1.05, 1.55), (sx, sy, 1.75), mats.portland_weathered, rot_z=rot_z, collection=coll)
        add_box(f"WarMemorial_SidePlinthCap_{side}", (1.20, 1.20, 0.22), (sx, sy, 2.62), mats.portland_clean, rot_z=rot_z, collection=coll)
        # Soldier legs/greatcoat/torso/helmet silhouette
        add_cylinder(f"WarMemorial_SoldierCoat_{side}", 0.30, 0.24, 1.35, (sx, sy, 2.72), mats.bronze_patina, segments=12, collection=coll)
        add_cylinder(f"WarMemorial_SoldierHead_{side}", 0.14, 0.14, 0.26, (sx, sy, 4.08), mats.bronze_patina, segments=12, collection=coll)
        add_cylinder(f"WarMemorial_SoldierHelm_{side}", 0.24, 0.16, 0.12, (sx, sy, 4.30), mats.bronze_patina, segments=12, collection=coll)


def _bake_pediment_figure(
    name: str,
    sex: str,
    loc: tuple[float, float, float],
    heading: float,
    scale_xyz: tuple[float, float, float],
    rotations: dict,
    hips: tuple[float, float, float],
    feet: dict,
    sculpt_mat: bpy.types.Material,
    coll: bpy.types.Collection,
    use_skirt: bool = True,
    recline_roll: float = 0.0,
) -> bpy.types.Object:
    """Create an anatomically posed, classically draped high-relief stone figure using the CC0
    anatomical rig, bake its posed body + carved classical toga/chiton drapery into a single static
    Portland-stone sculpture mesh, and clean up the temporary rig."""
    lib = humans._load_sex(sex)
    temp_coll = get_collection("_TempSculptBake")

    arm = lib["arm"].copy()
    arm.name = f"{name}_tmp_rig"
    arm.data = lib["arm"].data
    link_obj(arm, temp_coll)

    L = humans._landmarks(lib)
    parts: list[bpy.types.Object] = []

    # 1. Anatomical body + carved hair mass (all assigned weathered Portland sculpture stone)
    parts.append(humans._skinned(f"{name}_body", lib["body"], arm, temp_coll, material=sculpt_mat))
    hair_style = "Hair_Buns" if sex == "f" else "Hair_SimpleParted"
    parts.append(humans._skinned(f"{name}_hair", humans._load_hair(hair_style), arm, temp_coll, material=sculpt_mat))

    # 2. Carved classical drapery: draped chiton/tunic torso + flowing robe (skirt for standing, fitted
    #    draped mantle shell for seated/kneeling/reclining so drapery hugs bent knees cleanly!)
    parts.append(
        humans._shell(
            f"{name}_tunic",
            lib,
            arm,
            temp_coll,
            keep=lambda c: L["waist"] - 0.14 < c.z < L["neck"] - 0.01 and abs(c.x) < L["shoulder"] + 0.16,
            offset=0.028,
            material=sculpt_mat,
            smooth=0.60,
            iterations=4,
            hull=False,
        )
    )
    if use_skirt:
        parts.append(
            humans._skirt(
                f"{name}_drapery",
                lib,
                arm,
                temp_coll,
                top=L["waist"] + 0.04,
                hem=L["ankle"] + 0.04,
                flare=0.038,
                material=sculpt_mat,
            )
        )
    else:
        parts.append(
            humans._shell(
                f"{name}_robe_legs",
                lib,
                arm,
                temp_coll,
                keep=lambda c: L["ankle"] + 0.04 < c.z < L["waist"] + 0.08 and abs(c.x) < 0.34,
                offset=0.032,
                material=sculpt_mat,
                smooth=0.72,
                iterations=5,
                hull=False,
            )
        )

    # 3. Pose the figure in classical allegorical attitude
    h_proxy = {"arm": arm, "lib": lib}
    humans.pose(h_proxy, rotations, hips=hips, feet=feet)

    # Evaluate depsgraph and merge all posed parts into one clean static sculpture BMesh
    deps = bpy.context.evaluated_depsgraph_get()
    bm_merged = bmesh.new()
    for p_obj in parts:
        eval_o = p_obj.evaluated_get(deps)
        tmp_me = bpy.data.meshes.new_from_object(eval_o, depsgraph=deps)
        bm_merged.from_mesh(tmp_me)
        bpy.data.meshes.remove(tmp_me)

    # Clean up temporary rig & helper objects immediately
    for p_obj in parts:
        me = p_obj.data
        bpy.data.objects.remove(p_obj, do_unlink=True)
        if me.users == 0 and me not in (lib["body"].data, humans._load_hair(hair_style).data):
            bpy.data.meshes.remove(me)
    bpy.data.objects.remove(arm, do_unlink=True)

    # Bake local scale + optional reclining roll into final high-relief stone object
    bmesh.ops.recalc_face_normals(bm_merged, faces=bm_merged.faces)
    final_me = bpy.data.meshes.new(name)
    bm_merged.to_mesh(final_me)
    bm_merged.free()
    final_me.shade_smooth()
    final_me.materials.append(sculpt_mat)

    obj = bpy.data.objects.new(name, final_me)
    obj.location = loc
    obj.rotation_euler = (0.0, recline_roll, heading)
    obj.scale = scale_xyz
    link_obj(obj, coll)
    return obj


def _add_royal_exchange_pediment_sculpture(
    pcx: float,
    pcy: float,
    z0: float,
    portico_w: float,
    portico_depth: float,
    peak_h: float,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    rot_z: float,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    """Westmacott's Royal Exchange allegorical pediment relief ('Commerce' flanked by standing,
    seated, kneeling, and reclining draped figures with carved merchant bales, rudder, and anchors).

    Built as real anatomically posed, classically draped high-relief Portland stone figures
    (baked static meshes, zero live armatures) with deep soot darkening in the carved recesses.
    """
    # Recessed tympanum face sits at portico_depth*0.5 - 0.15 along outward normal (nx, ny)
    tymp_x = pcx + nx * (portico_depth * 0.5 - 0.10)
    tymp_y = pcy + ny * (portico_depth * 0.5 - 0.10)
    # Local human faces -Y -> outward normal (nx, ny) corresponds to heading = atan2(nx, -ny)
    base_hdg = math.atan2(nx, -ny)
    sculpt = mats.portland_sculpture

    # Helper to place a point (s along portico width, d protruding forward along nx/ny, z above z0)
    def _pt(s_m: float, d_m: float, z_off: float) -> tuple[float, float, float]:
        return (tymp_x + tx * s_m + nx * d_m, tymp_y + ty * s_m + ny * d_m, z0 + z_off)

    # Darkened soot-recessed tympanum shadow backing panel just behind the relief group
    # (amplifies light-and-shadow legibility of the carved allegorical group from 30-60 m!)
    add_box(
        "RoyalExchange_TympBasePlinth",
        (portico_w * 0.80, 0.65, 0.36),
        _pt(0.0, 0.34, 0.18),
        mats.portland_dark,
        rot_z=rot_z,
        collection=coll,
    )

    # 1. CENTRAL HERO FIGURE: Standing draped allegory of 'Commerce' on a stepped classical pedestal
    add_box("RoyalExchange_CommercePed", (2.15, 0.78, 0.92), _pt(0.0, 0.40, 0.64), mats.portland_weathered, rot_z=rot_z, bevel=0.06, collection=coll)
    add_box("RoyalExchange_CommercePedCap", (2.35, 0.88, 0.18), _pt(0.0, 0.42, 1.15), mats.portland_clean, rot_z=rot_z, collection=coll)

    r_comm = {
        "pelvis": humans.rot(Y=0.04),
        "spine_02": humans.rot(X=-0.03),
        "Head": humans.rot(X=-0.06, Z=0.06),
    }
    # Left arm raised holding civic banner/staff, right arm extended out holding classical wreath/rudder
    r_comm.update(humans.arm("l", lift=1.55, plane=0.55, elbow=0.52, curl=0.9, fist=True))
    r_comm.update(humans.arm("r", lift=0.88, plane=0.35, elbow=0.62, curl=0.6))
    _bake_pediment_figure(
        "RoyalExchange_Sculpt_Commerce",
        sex="f",
        loc=_pt(0.0, 0.56, 1.22),
        heading=base_hdg,
        scale_xyz=(1.95, 1.38, 1.98),
        rotations=r_comm,
        hips=(0.02, 0.0, -0.02),
        feet={"l": ((0.08, -0.04, 0.0), 0.18), "r": ((-0.08, 0.04, 0.0), -0.15)},
        sculpt_mat=sculpt,
        coll=coll,
    )
    # Carved stone staff/caduceus & civic shield beside Commerce
    add_cylinder("RoyalExchange_CommerceStaff", 0.055, 0.045, 3.65, _pt(0.95, 0.66, 1.18), sculpt, segments=10, collection=coll)
    add_cylinder("RoyalExchange_CommerceShield", 0.56, 0.54, 0.16, _pt(-0.88, 0.58, 1.78), sculpt, segments=16, collection=coll)
    sh_obj = bpy.data.objects.get("RoyalExchange_CommerceShield")
    if sh_obj:
        sh_obj.rotation_euler = (math.radians(90.0), 0.0, rot_z)

    # 2. INNER STANDING DRAPED ATTENDANTS (left & right, grouped tightly beside Commerce)
    for side, s_pos, sex, turn_deg in ((-1, -1.95, "m", -28.0), (1, 1.95, "f", 28.0)):
        rots = {
            "pelvis": humans.rot(Y=-0.04 * side, Z=0.08 * side),
            "spine_02": humans.rot(X=0.04, Z=-0.08 * side),
            "Head": humans.rot(X=-0.10, Z=-0.34 * side),
        }
        inner_side = "l" if side < 0 else "r"
        outer_side = "r" if side < 0 else "l"
        rots.update(humans.arm(inner_side, lift=1.05, plane=0.95, elbow=0.68, curl=0.5))
        rots.update(humans.arm(outer_side, lift=0.38, plane=1.10, elbow=1.05, curl=0.6))
        _bake_pediment_figure(
            f"RoyalExchange_Sculpt_InnerStand_{'L' if side < 0 else 'R'}",
            sex=sex,
            loc=_pt(s_pos, 0.54, 0.34),
            heading=base_hdg + math.radians(turn_deg),
            scale_xyz=(1.86, 1.30, 1.92),
            rotations=rots,
            hips=(-0.03 * side, 0.0, -0.03),
            feet={"l": ((0.06, -0.06, 0.0), 0.14), "r": ((-0.06, 0.06, 0.0), -0.14)},
            sculpt_mat=sculpt,
            coll=coll,
            use_skirt=True,
        )

    # 3. MID-INNER STANDING / LEANING MERCHANTS (s = +/- 3.65 m, cohesive overlapping sculptural rhythm)
    for side, s_pos, sex, turn_deg in ((-1, -3.65, "m", -36.0), (1, 3.65, "m", 36.0)):
        rots = {
            "pelvis": humans.rot(X=0.08, Z=0.10 * side),
            "spine_01": humans.rot(X=0.08),
            "spine_02": humans.rot(X=0.06, Z=-0.08 * side),
            "Head": humans.rot(X=-0.12, Z=-0.38 * side),
        }
        inner_side = "l" if side < 0 else "r"
        outer_side = "r" if side < 0 else "l"
        rots.update(humans.arm(inner_side, lift=0.72, plane=1.15, elbow=0.85, curl=0.5))
        rots.update(humans.arm(outer_side, lift=0.28, plane=0.80, elbow=0.75, curl=0.7))
        _bake_pediment_figure(
            f"RoyalExchange_Sculpt_MidMerchant_{'L' if side < 0 else 'R'}",
            sex=sex,
            loc=_pt(s_pos, 0.50, 0.32),
            heading=base_hdg + math.radians(turn_deg),
            scale_xyz=(1.68, 1.22, 1.68),
            rotations=rots,
            hips=(0.0, -0.03, -0.08),
            feet={"l": ((0.08, -0.10, 0.0), 0.18), "r": ((-0.08, 0.08, 0.0), -0.18)},
            sculpt_mat=sculpt,
            coll=coll,
            use_skirt=True,
        )
        # Carved merchant bale & drapery stone bridging standing & seated groups
        add_box(f"RoyalExchange_MidBale_{'L' if side < 0 else 'R'}", (0.92, 0.60, 0.72), _pt(s_pos + side * 0.92, 0.46, 0.62), sculpt, rot_z=rot_z, bevel=0.14, collection=coll)

    # 4. MID-OUTER SEATED FIGURES ON CARVED STONE BALES (s = +/- 5.55 m, draped robes hugging seated knees!)
    for side, s_pos, sex, turn_deg in ((-1, -5.55, "f", -44.0), (1, 5.55, "m", 44.0)):
        add_box(f"RoyalExchange_BaleSeat_{'L' if side < 0 else 'R'}", (1.35, 0.78, 0.84), _pt(s_pos - side * 0.16, 0.44, 0.68), sculpt, rot_z=rot_z, bevel=0.14, collection=coll)
        rots = {
            "pelvis": humans.rot(X=-0.08),
            "spine_01": humans.rot(X=0.10),
            "spine_02": humans.rot(X=0.08, Z=-0.10 * side),
            "Head": humans.rot(X=-0.06, Z=-0.35 * side),
        }
        inner_side = "l" if side < 0 else "r"
        outer_side = "r" if side < 0 else "l"
        rots.update(humans.arm(inner_side, lift=0.78, plane=1.18, elbow=0.88, curl=0.45))
        rots.update(humans.arm(outer_side, lift=0.42, plane=1.22, elbow=1.02, curl=0.55))
        _bake_pediment_figure(
            f"RoyalExchange_Sculpt_Seated_{'L' if side < 0 else 'R'}",
            sex=sex,
            loc=_pt(s_pos, 0.56, 0.34),
            heading=base_hdg + math.radians(turn_deg),
            scale_xyz=(1.78, 1.24, 1.76),
            rotations=rots,
            hips=(0.0, 0.10, -0.40),
            feet={"l": ((0.06, -0.34, 0.0), 0.14), "r": ((-0.06, -0.28, 0.0), -0.16)},
            sculpt_mat=sculpt,
            coll=coll,
            use_skirt=False,
        )

    # 5. OUTER LOW SEATED / KNEELING FIGURES + CARVED CARGO BALES (s = +/- 7.55 m)
    for side, s_pos, sex, turn_deg in ((-1, -7.55, "m", -56.0), (1, 7.55, "f", 56.0)):
        add_box(f"RoyalExchange_CargoCrate_{'L' if side < 0 else 'R'}", (1.25, 0.72, 0.66), _pt(s_pos - side * 0.22, 0.44, 0.58), sculpt, rot_z=rot_z, bevel=0.12, collection=coll)
        rots = {
            "pelvis": humans.rot(X=0.16),
            "spine_01": humans.rot(X=0.16),
            "spine_02": humans.rot(X=0.14),
            "Head": humans.rot(X=-0.18, Z=-0.28 * side),
        }
        inner_side = "l" if side < 0 else "r"
        outer_side = "r" if side < 0 else "l"
        rots.update(humans.arm(inner_side, lift=0.62, plane=1.25, elbow=0.92, curl=0.55))
        rots.update(humans.arm(outer_side, lift=0.35, plane=1.15, elbow=1.08, curl=0.6))
        _bake_pediment_figure(
            f"RoyalExchange_Sculpt_Kneel_{'L' if side < 0 else 'R'}",
            sex=sex,
            loc=_pt(s_pos, 0.54, 0.28),
            heading=base_hdg + math.radians(turn_deg),
            scale_xyz=(1.46, 1.16, 1.44),
            rotations=rots,
            hips=(0.0, 0.12, -0.44),
            feet={"l": ((0.05, -0.30, 0.0), 0.12), "r": ((-0.05, -0.22, 0.0), -0.14)},
            sculpt_mat=sculpt,
            coll=coll,
            use_skirt=False,
        )

    # 6. FAR PEDIMENT CORNER RECLINING MARITIME MOTIFS (tucked arms, draped legs & carved bales/amphorae)
    for side in (-1, 1):
        rots = {
            "pelvis": humans.rot(X=-0.05),
            "spine_02": humans.rot(X=0.12, Y=0.18 * side),
            "Head": humans.rot(X=-0.10, Y=-0.20 * side, Z=-0.30 * side),
        }
        rots.update(humans.arm("l", lift=0.28, plane=1.25, elbow=1.15, curl=0.5))
        rots.update(humans.arm("r", lift=0.28, plane=1.25, elbow=1.15, curl=0.5))
        _bake_pediment_figure(
            f"RoyalExchange_Sculpt_Recline_{'L' if side < 0 else 'R'}",
            sex="m" if side < 0 else "f",
            loc=_pt(side * 10.15, 0.52, 0.50),
            heading=base_hdg + math.radians(-side * 12.0),
            scale_xyz=(1.36, 1.05, 1.36),
            rotations=rots,
            hips=(0.0, 0.0, -0.12),
            feet={"l": ((0.06, -0.10, 0.0), 0.15), "r": ((-0.06, 0.08, 0.0), -0.15)},
            sculpt_mat=sculpt,
            coll=coll,
            use_skirt=False,
            recline_roll=side * math.radians(66.0),
        )
        add_box(f"RoyalExchange_CornerBale_{side}", (1.15, 0.64, 0.54), _pt(side * 10.9, 0.45, 0.54), sculpt, rot_z=rot_z, bevel=0.18, collection=coll)
        add_cylinder(f"RoyalExchange_CornerAmphora_{side}", 0.28, 0.22, 0.72, _pt(side * 8.95, 0.56, 0.34), sculpt, segments=12, collection=coll)

    # Remove empty temporary helper collection
    tmp = bpy.data.collections.get("_TempSculptBake")
    if tmp is not None:
        bpy.data.collections.remove(tmp)


def build_royal_exchange(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build detailed Chunk 2 Royal Exchange + engraved inscription + pediment sculpture + monuments."""
    coll = get_collection("Landmark_RoyalExchange")
    matches = find_buildings_by_name(osm, "royal exchange")
    if not matches:
        raise RuntimeError("Could not find Royal Exchange in OSM data")
    bldg = max(matches, key=lambda b: b.polygon.area)
    poly = bldg.polygon

    p_s = (84.39, 5.85)
    p_n = (77.83, 41.88)
    dx, dy = p_n[0] - p_s[0], p_n[1] - p_s[1]
    front_len = math.hypot(dx, dy)
    tx, ty = dx / front_len, dy / front_len  # S -> N along west portico
    nx, ny = -ty, tx  # outward normal pointing WNW toward Bank junction
    rot_z = math.atan2(ty, tx)

    portico_cx = 0.5 * (p_s[0] + p_n[0])
    portico_cy = 0.5 * (p_s[1] + p_n[1])

    # 1. Main classical body with rusticated base, string course, overhanging cornice & balustrade
    body_h = 20.4
    extrude_polygon("RoyalExchange_MainBody", poly, 0.0, body_h, mats.portland_weathered, mats.roof_slate, coll)
    extrude_polygon("RoyalExchange_RusticatedBase", poly.buffer(0.28, join_style=2), 0.0, 5.2, mats.portland_dark, mats.portland_clean, coll)
    extrude_polygon("RoyalExchange_StringCourse", poly.buffer(0.38, join_style=2), 11.4, 12.0, mats.portland_clean, mats.portland_clean, coll)
    extrude_polygon("RoyalExchange_CorniceLow", poly.buffer(0.45, join_style=2), body_h - 1.5, body_h - 0.7, mats.portland_weathered, mats.portland_clean, coll)
    extrude_polygon("RoyalExchange_CorniceTop", poly.buffer(0.85, join_style=2), body_h - 0.7, body_h + 0.25, mats.portland_clean, mats.portland_clean, coll)

    balustrade = poly.buffer(0.18, join_style=2).difference(poly.buffer(-0.85, join_style=2))
    if balustrade.geom_type == "Polygon":
        extrude_polygon("RoyalExchange_Balustrade", balustrade, body_h + 0.25, body_h + 1.9, mats.portland_clean, mats.portland_clean, coll)

    # Arched recessed bays & engaged pilasters along the visible west wing returns
    for side in (-1, 1):
        wx = portico_cx + tx * (side * 15.8) + nx * 0.22
        wy = portico_cy + ty * (side * 15.8) + ny * 0.22
        for fz, wh in ((3.0, 3.8), (8.6, 3.4), (14.8, 3.2)):
            add_box(f"RoyalExchange_WingArch_{side}_{int(fz)}", (2.4, 0.28, wh + 0.45), (wx, wy, fz), mats.portland_clean, rot_z=rot_z, collection=coll)
            add_box(f"RoyalExchange_WingWin_{side}_{int(fz)}", (1.7, 0.34, wh), (wx + nx * 0.04, wy + ny * 0.04, fz), mats.dark_glass, rot_z=rot_z, collection=coll)

    # 2. Iconic 8-column Corinthian West Portico (grounded over real way/367646971 footprint)
    portico_w = 27.6
    portico_depth = 8.2
    pcx = portico_cx + nx * 4.1
    pcy = portico_cy + ny * 4.1

    # Broad stepped granite/Portland grand staircase (10 crisp risers up to z = 2.4m)
    podium_h = 2.4
    n_steps = 10
    for i in range(n_steps):
        frac = i / n_steps
        sh = podium_h / n_steps
        step_d = portico_depth + 4.8 * (1.0 - frac)
        step_w = portico_w + 3.0 * (1.0 - frac)
        fwd = 2.4 * (1.0 - frac)
        add_box(
            f"RoyalExchange_Step_{i}",
            (step_w, step_d, sh + 0.02),
            (pcx + nx * fwd, pcy + ny * fwd, (i + 0.5) * sh),
            mats.portland_dark if i < 2 else mats.portland_weathered,
            rot_z=rot_z,
            collection=coll,
        )
    # Flanking granite cheek plinths beside the grand steps
    for side in (-1, 1):
        chx = pcx + tx * (side * (portico_w * 0.5 + 1.35)) + nx * 2.2
        chy = pcy + ty * (side * (portico_w * 0.5 + 1.35)) + ny * 2.2
        add_box(f"RoyalExchange_StepCheek_{side}", (1.45, 7.6, 2.55), (chx, chy, 1.275), mats.portland_dark, rot_z=rot_z, collection=coll)

    # Deeply shadowed pronaos porch wall + triple arched classical entrances inside the portico
    add_box("RoyalExchange_PorchRecess", (portico_w - 2.0, 2.2, 14.8), (portico_cx - nx * 0.3, portico_cy - ny * 0.3, podium_h + 7.4), mats.portland_dark, rot_z=rot_z, collection=coll)
    for k, off in enumerate((-7.2, 0.0, 7.2)):
        dw = 5.4 if k == 1 else 3.2
        dh = 9.4 if k == 1 else 6.8
        dx_p = portico_cx + tx * off + nx * 0.55
        dy_p = portico_cy + ty * off + ny * 0.55
        add_box(f"RoyalExchange_PorchArchFrame_{k}", (dw + 1.0, 0.9, dh + 0.9), (dx_p, dy_p, podium_h + dh * 0.5), mats.portland_clean, rot_z=rot_z, collection=coll)
        add_box(f"RoyalExchange_PorchDoor_{k}", (dw, 1.05, dh), (dx_p + nx * 0.06, dy_p + ny * 0.06, podium_h + dh * 0.5), mats.bronze_patina if k == 1 else mats.dark_glass, rot_z=rot_z, collection=coll)

    # Coffered stone portico ceiling beams (visible from below on the steps/piazza!)
    for bi in range(4):
        bx = pcx + tx * (-9.0 + bi * 6.0)
        by = pcy + ty * (-9.0 + bi * 6.0)
        add_box(f"RoyalExchange_CofferBeam_{bi}", (0.65, portico_depth - 0.6, 0.55), (bx, by, podium_h + 14.0), mats.portland_weathered, rot_z=rot_z, collection=coll)

    # 8 front monumental FLUTED Corinthian columns
    col_h = 14.2
    col_r = 0.63
    col_front_cx = pcx + nx * (portico_depth * 0.43)
    col_front_cy = pcy + ny * (portico_depth * 0.43)
    for k in range(8):
        u = -0.5 + k / 7.0
        off = u * (portico_w - 2.6)
        add_classical_column(
            f"RoyalExchange_PorticoCol_{k}",
            (col_front_cx + tx * off, col_front_cy + ty * off),
            z_base=podium_h,
            height=col_h,
            radius=col_r,
            material=mats.portland_column,
            collection=coll,
            segments=20,
            fluted=True,
        )
    # 4 inner fluted return columns inside the deep pronaos
    for side_k, off in ((0, -0.5 * (portico_w - 2.6)), (1, 0.5 * (portico_w - 2.6)), (2, -5.0), (3, 5.0)):
        add_classical_column(
            f"RoyalExchange_InnerCol_{side_k}",
            (pcx + tx * off - nx * 0.35, pcy + ty * off - ny * 0.35),
            z_base=podium_h,
            height=col_h,
            radius=col_r * 0.96,
            material=mats.portland_column,
            collection=coll,
            segments=18,
            fluted=True,
        )

    # Detailed dentilled entablature (architrave + frieze + dentils + overhanging cornice)
    ent_z0 = podium_h + col_h  # 16.6m
    ent_h = 3.2
    add_entablature("RoyalExchange_Entab", portico_w + 1.2, portico_depth + 0.9, ent_h, (pcx, pcy, ent_z0), rot_z, mats.portland_clean, collection=coll, dentils=True)

    # Actual engraved inscription on the west frieze: "THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"
    frieze_face_dist = (portico_depth + 0.9 - 0.18) * 0.5 + 0.04
    add_uv_quad(
        "RoyalExchange_InscriptionFrieze",
        width=portico_w - 1.2,
        height=ent_h * 0.38,
        loc=(pcx + nx * frieze_face_dist, pcy + ny * frieze_face_dist, ent_z0 + ent_h * 0.48),
        normal_xy=(nx, ny),
        material=mats.royal_exchange_inscription,
        collection=coll,
    )

    # Deeply recessed triangular pediment with darkened soot tympanum + Westmacott allegorical relief!
    ped_z0 = ent_z0 + ent_h  # 19.8m
    ped_peak = 6.3
    add_pediment(
        "RoyalExchange_Pediment",
        width=portico_w + 1.8,
        depth=portico_depth + 0.8,
        peak_height=ped_peak,
        loc=(pcx, pcy, ped_z0),
        rot_z=rot_z,
        material=mats.portland_dark,
        trim_material=mats.portland_clean,
        collection=coll,
        recess_tympanum=True,
    )
    _add_royal_exchange_pediment_sculpture(
        pcx, pcy, ped_z0, portico_w, portico_depth, ped_peak, tx, ty, nx, ny, rot_z, mats, coll
    )

    # 3. East Clock Tower / Campanile (~54 m) with arched belfry, UV clock dial, copper cupola & grasshopper finial
    tw_x, tw_y = 152.0, 36.5
    add_box("RoyalExchange_TowerBase", (10.6, 10.6, 10.0), (tw_x, tw_y, body_h + 5.0), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("RoyalExchange_TowerBaseCornice", (11.5, 11.5, 0.7), (tw_x, tw_y, body_h + 10.1), mats.portland_clean, rot_z=rot_z, collection=coll)
    add_box("RoyalExchange_TowerClockStage", (8.2, 8.2, 9.2), (tw_x, tw_y, body_h + 14.8), mats.portland_clean, rot_z=rot_z, collection=coll)
    # Crisp UV-mapped clock dial on the west face
    add_uv_quad(
        "RoyalExchange_ClockDialW",
        width=3.2,
        height=3.2,
        loc=(tw_x + nx * 4.16, tw_y + ny * 4.16, body_h + 15.0),
        normal_xy=(nx, ny),
        material=mats.royal_exchange_clock,
        collection=coll,
    )
    add_cylinder("RoyalExchange_TowerBelfry", 3.5, 3.3, 7.0, (tw_x, tw_y, body_h + 19.4), mats.portland_column, segments=16, collection=coll)
    for ci in range(8):
        a = 2.0 * math.pi * ci / 8.0
        add_cylinder(f"RoyalExchange_TowerCol_{ci}", 0.25, 0.23, 6.2, (tw_x + 3.6 * math.cos(a), tw_y + 3.6 * math.sin(a), body_h + 19.6), mats.portland_column, segments=10, collection=coll)
    add_cylinder("RoyalExchange_TowerCupola", 3.4, 0.55, 5.4, (tw_x, tw_y, body_h + 26.4), mats.roof_copper, segments=24, collection=coll)
    add_cylinder("RoyalExchange_TowerFinial", 0.16, 0.06, 4.4, (tw_x, tw_y, body_h + 31.6), mats.bronze_patina, segments=8, collection=coll)

    # 4. Forecourt monuments + exclude OSM's adjacent portico roof way (way/367646971)
    excluded_ids = {bldg.osm_id}
    excluded_polys = [poly]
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
        elif "london troops" in low or ("war memorial" in low and m["xy"][0] > 40):
            memorial_xy = m["xy"]
            excluded_ids.add(m["id"])

    _build_wellington_statue(wellington_xy, mats, coll)
    _build_war_memorial(memorial_xy, mats, coll)

    return excluded_ids, excluded_polys
