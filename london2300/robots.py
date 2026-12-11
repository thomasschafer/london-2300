"""2300 City of London street robotics and guided autonomous passenger pods (DESIGN.md).

Designed as refined, cohesive products of a mature 2300 robotics industry sharing a unified
design language — continuous lofted organic surfaces (zero boxy primitive tin-toy silhouettes),
tailored matte woven technical fabrics over sculpted warm-ceramic composite shells, flush curved
smoked-sapphire optical fascias, subtle joint gaiters, authentic street-level dust/scuff wear,
and tiny subdued operational indicators (zero chrome or neon):

  1. HumanoidServiceRobot — graceful ~1.65 m soft-covered civic humanoid (parcel courier,
     quiet pavement sweeper, planter tender) with tailored woven-fabric torso/sleeves/trousers,
     contoured ceramic shell accents, organic tapered limbs, and calm articulated motion.
  2. HeritageMaintenanceRig — compact stabilised wheeled scissor-lift conservation rig with
     outriggers, umbilical hose, pavement barriers, and refined dual-arm Portland stone
     restoration robot working calmly on listed heritage masonry.
  3. QuadrupedPorter — ~0.78 m streamlined composite quadruped with lofted pebble torso, flush
     optical brow, contoured soft-shell cargo saddle, and sculpted tapered legs.
  4. DeliveryBot — refined 6-wheel rocker-bogie kerbside courier with lofted composite clamshell
     hull, recessed optical fascia, perimeter elastomer rub-rail, and rotating hub-motor wheels.
  5. PassengerPod — ~2.75 m walking-pace London micro-transit capsule on inlaid brass guided
     lanes: double-curved aerodynamic lower hull, tapered wraparound panoramic glass cabin,
     sculpted roof dome, and real seated MakeHuman passengers inside.

Local axes for all mobile units: faces -Y forward, +X left, wheels/soles touch Z = 0.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Vector

from . import humans
from .scene_utils import get_collection, link_obj


# ---------- Unified 2300 industrial product material palette (worn ceramic, woven fabric, smoked glass) ----------

def _worn_ceramic_mat(
    name: str,
    base_rgb: tuple[float, float, float],
    rough_lo: float = 0.34,
    rough_hi: float = 0.56,
    metallic: float = 0.05,
    dust_height: float = 0.45,
) -> bpy.types.Material:
    """Satin-matte architectural ceramic-composite shell with micro-scuffs, AO, and lower street dust."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_wear = nt.nodes.new("ShaderNodeTexNoise")
    n_wear.inputs["Scale"].default_value = 11.0
    n_wear.inputs["Detail"].default_value = 6.0
    n_wear.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n_wear.inputs["Vector"])

    # Lower street-dust / splash grime gradient (grounded in world/object Z)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    dust_h = nt.nodes.new("ShaderNodeMapRange")
    dust_h.interpolation_type = "SMOOTHSTEP"
    dust_h.clamp = True
    dust_h.inputs["From Min"].default_value = 0.02
    dust_h.inputs["From Max"].default_value = dust_height
    dust_h.inputs["To Min"].default_value = 0.30
    dust_h.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Z"], dust_h.inputs["Value"])

    col_var = nt.nodes.new("ShaderNodeMix")
    col_var.data_type = "RGBA"
    col_var.inputs["A"].default_value = (*base_rgb, 1.0)
    col_var.inputs["B"].default_value = (base_rgb[0] * 0.86, base_rgb[1] * 0.85, base_rgb[2] * 0.83, 1.0)
    nt.links.new(n_wear.outputs["Fac"], col_var.inputs["Factor"])

    dust_mix = nt.nodes.new("ShaderNodeMix")
    dust_mix.data_type = "RGBA"
    dust_mix.inputs["B"].default_value = (0.24, 0.22, 0.19, 1.0)
    nt.links.new(dust_h.outputs["Result"], dust_mix.inputs["Factor"])
    nt.links.new(col_var.outputs["Result"], dust_mix.inputs["A"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.25
    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.38
    nt.links.new(dust_mix.outputs["Result"], ao_mix.inputs["A"])
    nt.links.new(ao.outputs["AO"], ao_mix.inputs["B"])
    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])

    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.clamp = True
    mr_r.inputs["To Min"].default_value = rough_lo
    mr_r.inputs["To Max"].default_value = rough_hi
    nt.links.new(n_wear.outputs["Fac"], mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.18
        bsdf.inputs["Coat Roughness"].default_value = 0.32

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(n_wear.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _tailored_fabric_mat(name: str, rgb: tuple[float, float, float], weave_scale: float = 220.0) -> bpy.types.Material:
    """Tailored matte woven technical textile covering (fine micro-weave, soft grazing Sheen, crease AO,
    and subtle ankle/hem street dust — reads like real engineered outerwear, zero plastic/tin gloss)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 7.0
    n_macro.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])

    n_weave = nt.nodes.new("ShaderNodeTexNoise")
    n_weave.inputs["Scale"].default_value = weave_scale
    n_weave.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], n_weave.inputs["Vector"])

    col_var = nt.nodes.new("ShaderNodeMix")
    col_var.data_type = "RGBA"
    col_var.inputs["A"].default_value = (*rgb, 1.0)
    col_var.inputs["B"].default_value = (rgb[0] * 0.84, rgb[1] * 0.84, rgb[2] * 0.82, 1.0)
    nt.links.new(n_macro.outputs["Fac"], col_var.inputs["Factor"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.20
    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.45
    nt.links.new(col_var.outputs["Result"], ao_mix.inputs["A"])
    nt.links.new(ao.outputs["AO"], ao_mix.inputs["B"])
    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.88
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.62
        bsdf.inputs["Sheen Roughness"].default_value = 0.46

    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.18
    b.inputs["Distance"].default_value = 0.0025
    nt.links.new(n_weave.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _metal_mat(name: str, rgb: tuple[float, float, float], rough: float = 0.36, metallic: float = 0.82) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 28.0
    n.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = max(0.14, rough - 0.10)
    mr.inputs["To Max"].default_value = min(0.85, rough + 0.14)
    nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    return m


def _visor_sapphire_mat(name: str) -> bpy.types.Material:
    """Deep curved smoked-sapphire optical sensor fascia (crisp sky reflections, zero glowing eyes!)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.015, 0.018, 0.024, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.05
    bsdf.inputs["IOR"].default_value = 1.62
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    return m


def _pod_glass_mat(name: str) -> bpy.types.Material:
    """Thin-sheet curved architectural transit glazing with crisp Fresnel sky reflection & interior visibility."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.03, 0.045, 0.055, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.035
    bsdf.inputs["IOR"].default_value = 1.54
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.02

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.74, 0.80, 0.78, 1.0)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.24
    mr.inputs["To Max"].default_value = 0.94
    nt.links.new(lw.outputs["Facing"], mr.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def _emissive_dot_mat(name: str, rgb: tuple[float, float, float], strength: float = 2.0) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.2
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    return m


@dataclass
class RobotMaterials:
    ceramic_warm: bpy.types.Material
    ceramic_sage: bpy.types.Material
    ceramic_burgundy: bpy.types.Material
    ceramic_ochre: bpy.types.Material
    ceramic_slate: bpy.types.Material
    fabric_charcoal: bpy.types.Material
    fabric_stone: bpy.types.Material
    fabric_olive: bpy.types.Material
    fabric_slate: bpy.types.Material
    anodized_dark: bpy.types.Material
    alloy_brushed: bpy.types.Material
    rubber_worn: bpy.types.Material
    visor_dark: bpy.types.Material
    pod_glass: bpy.types.Material
    status_amber: bpy.types.Material
    status_teal: bpy.types.Material
    light_warm: bpy.types.Material
    guide_brass: bpy.types.Material


def build_robot_materials() -> RobotMaterials:
    return RobotMaterials(
        ceramic_warm=_worn_ceramic_mat("Rob_CeramicWarm", (0.60, 0.57, 0.52), 0.34, 0.54),
        ceramic_sage=_worn_ceramic_mat("Rob_CeramicSage", (0.24, 0.33, 0.27), 0.38, 0.58),
        ceramic_burgundy=_worn_ceramic_mat("Rob_CeramicBurgundy", (0.20, 0.042, 0.052), 0.32, 0.50),
        ceramic_ochre=_worn_ceramic_mat("Rob_CeramicOchre", (0.50, 0.38, 0.18), 0.40, 0.60),
        ceramic_slate=_worn_ceramic_mat("Rob_CeramicSlate", (0.21, 0.24, 0.27), 0.36, 0.54),
        fabric_charcoal=_tailored_fabric_mat("Rob_FabricCharcoal", (0.10, 0.108, 0.118)),
        fabric_stone=_tailored_fabric_mat("Rob_FabricStone", (0.42, 0.40, 0.36)),
        fabric_olive=_tailored_fabric_mat("Rob_FabricOlive", (0.19, 0.24, 0.19)),
        fabric_slate=_tailored_fabric_mat("Rob_FabricSlate", (0.17, 0.20, 0.23)),
        anodized_dark=_metal_mat("Rob_AnodizedDark", (0.095, 0.102, 0.112), rough=0.34, metallic=0.82),
        alloy_brushed=_metal_mat("Rob_AlloyBrushed", (0.44, 0.45, 0.46), rough=0.36, metallic=0.86),
        rubber_worn=_worn_ceramic_mat("Rob_RubberWorn", (0.065, 0.067, 0.070), 0.72, 0.90, metallic=0.0),
        visor_dark=_visor_sapphire_mat("Rob_VisorDark"),
        pod_glass=_pod_glass_mat("Rob_PodGlass"),
        status_amber=_emissive_dot_mat("Rob_StatusAmber", (0.95, 0.56, 0.12), strength=2.2),
        status_teal=_emissive_dot_mat("Rob_StatusTeal", (0.16, 0.68, 0.48), strength=1.6),
        light_warm=_emissive_dot_mat("Rob_LightWarm", (1.0, 0.92, 0.76), strength=2.6),
        guide_brass=_metal_mat("Rob_GuideBrass", (0.40, 0.34, 0.22), rough=0.52, metallic=0.72),
    )


# ---------- Smooth organic lofting & industrial surfacing primitives ----------

def _superellipse_pt(ang: float, rx: float, ry: float, exp: float = 2.0) -> tuple[float, float]:
    c, s = math.cos(ang), math.sin(ang)
    p = 2.0 / max(exp, 0.5)
    x = math.copysign(abs(c) ** p, c) * rx
    y = math.copysign(abs(s) ** p, s) * ry
    return x, y


def _bm_loft_z(
    bm: bmesh.types.BMesh,
    stations: list[tuple[float, float, float, float, float, float, int]],
    segs: int = 24,
    cap_bottom: bool = True,
    cap_top: bool = True,
    band_mats: dict[tuple[int, int], int] | None = None,
) -> None:
    """Sweep a continuous smooth organic loft along Z.
    Each station is `(z, rx, ry, cx, cy, super_exp, mat_idx)` where `mat_idx` applies to the ring
    segment above that station. Optional `band_mats` maps `(station_idx, seg_idx)` -> mat override."""
    rings: list[list[bmesh.types.BMVert]] = []
    for z, rx, ry, cx, cy, exp, _ in stations:
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            x, y = _superellipse_pt(ang, rx, ry, exp)
            ring.append(bm.verts.new((cx + x, cy + y, z)))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        default_mi = stations[i][6]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = band_mats.get((i, s), default_mi) if band_mats else default_mi
            f.smooth = True

    if cap_bottom and len(rings[0]) >= 3:
        z0, _, _, cx0, cy0, _, mi0 = stations[0]
        vc = bm.verts.new((cx0, cy0, z0 - 0.004))
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((vc, rings[0][sn], rings[0][s]))
            f.material_index = mi0
            f.smooth = True
    if cap_top and len(rings[-1]) >= 3:
        zt, _, _, cxt, cyt, _, mit = stations[-1]
        vc = bm.verts.new((cxt, cyt, zt + 0.004))
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((vc, rings[-1][s], rings[-1][sn]))
            f.material_index = mit
            f.smooth = True


def _bm_loft_y(
    bm: bmesh.types.BMesh,
    stations: list[tuple[float, float, float, float, float, float, int]],
    segs: int = 28,
    cap_front: bool = True,
    cap_back: bool = True,
    z_split_mat: tuple[float, int, int] | None = None,
) -> None:
    """Sweep a continuous smooth organic aerodynamic loft along Y (-Y front to +Y rear).
    Each station is `(y, rx, rz, cx, cz, super_exp, mat_idx)`."""
    rings: list[list[bmesh.types.BMVert]] = []
    for y, rx, rz, cx, cz, exp, _ in stations:
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            x, z = _superellipse_pt(ang, rx, rz, exp)
            ring.append(bm.verts.new((cx + x, y, cz + z)))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        default_mi = stations[i][6]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((r0[s], r1[s], r1[sn], r0[sn]))
            if z_split_mat is not None:
                z_mid = 0.25 * (r0[s].co.z + r1[s].co.z + r1[sn].co.z + r0[sn].co.z)
                z_th, m_lo, m_hi = z_split_mat
                f.material_index = m_hi if z_mid >= z_th else m_lo
            else:
                f.material_index = default_mi
            f.smooth = True

    if cap_front:
        y0, _, _, cx0, cz0, _, mi0 = stations[0]
        vc = bm.verts.new((cx0, y0 - 0.008, cz0))
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((vc, rings[0][s], rings[0][sn]))
            f.material_index = mi0
            f.smooth = True
    if cap_back:
        yt, _, _, cxt, czt, _, mit = stations[-1]
        vc = bm.verts.new((cxt, yt + 0.008, czt))
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((vc, rings[-1][sn], rings[-1][s]))
            f.material_index = mit
            f.smooth = True


def _bm_box(bm, sx, sy, sz, cx, cy, cz, mat_idx=0, bevel=0.0, rot_x=0.0, rot_y=0.0, rot_z=0.0):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    cry, sry = math.cos(rot_y), math.sin(rot_y)
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    for v in verts:
        x, y, z = v.co.x * sx, v.co.y * sy, v.co.z * sz
        if rot_x:
            y, z = y * crx - z * srx, y * srx + z * crx
        if rot_y:
            x, z = x * cry + z * sry, -x * sry + z * cry
        if rot_z:
            x, y = x * crz - y * srz, x * srz + y * crz
        v.co.x, v.co.y, v.co.z = cx + x, cy + y, cz + z
    edges = list({e for v in verts for e in v.link_edges})
    if bevel > 0.0:
        res = bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
        for f in res.get("faces", []):
            if f.is_valid:
                f.material_index = mat_idx
                f.smooth = True
    for v in verts:
        if v.is_valid:
            for f in v.link_faces:
                if f.is_valid:
                    f.material_index = mat_idx
                    f.smooth = True


def _bm_cyl(bm, r1, r2, depth, cx, cy, cz, segs=16, mat_idx=0, rot_x=0.0, rot_y=0.0, rot_z=0.0):
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r1, radius2=r2, depth=depth)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    cry, sry = math.cos(rot_y), math.sin(rot_y)
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    for v in ret["verts"]:
        x, y, z = v.co.x, v.co.y, v.co.z
        if rot_x:
            y, z = y * crx - z * srx, y * srx + z * crx
        if rot_y:
            x, z = x * cry + z * sry, -x * sry + z * cry
        if rot_z:
            x, y = x * crz - y * srz, x * srz + y * crz
        v.co.x, v.co.y, v.co.z = cx + x, cy + y, cz + z
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True


def _bm_strut(bm, p0: tuple[float, float, float], p1: tuple[float, float, float], r1: float, r2: float, segs: int = 10, mat_idx: int = 0):
    v0, v1 = Vector(p0), Vector(p1)
    d = v1 - v0
    if d.length < 1e-5:
        return
    mid = 0.5 * (v0 + v1)
    q = Vector((0.0, 0.0, 1.0)).rotation_difference(d.normalized())
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r1, radius2=r2, depth=d.length)
    for v in ret["verts"]:
        v.co = mid + q @ v.co
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True


def _finish_mesh(name: str, bm: bmesh.types.BMesh, mats: list[bpy.types.Material]) -> bpy.types.Mesh:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    for m in mats:
        me.materials.append(m)
    return me


def _make_part(
    name: str,
    mesh: bpy.types.Mesh,
    parent: bpy.types.Object,
    loc: tuple[float, float, float],
    coll: bpy.types.Collection,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    o = bpy.data.objects.new(name, mesh)
    link_obj(o, coll)
    o.parent = parent
    o.location = loc
    o.rotation_euler = rot
    return o


# ---------- Waypoint path helper ----------

def _sample_polyline(
    waypoints: list[tuple[float, float]],
    seg_lens: list[float],
    total_len: float,
    dist: float,
    ping_pong: bool = True,
) -> tuple[float, float, float]:
    if ping_pong:
        cycle = dist % (2.0 * total_len)
        if cycle <= total_len:
            s, rev = cycle, False
        else:
            s, rev = 2.0 * total_len - cycle, True
    else:
        s, rev = dist % total_len, False
    acc = 0.0
    for i, sl in enumerate(seg_lens):
        if s <= acc + sl or i == len(seg_lens) - 1:
            u = max(0.0, min(1.0, (s - acc) / max(sl, 1e-6)))
            p0, p1 = waypoints[i], waypoints[i + 1]
            x = p0[0] + (p1[0] - p0[0]) * u
            y = p0[1] + (p1[1] - p0[1]) * u
            dx = (p0[0] - p1[0]) if rev else (p1[0] - p0[0])
            dy = (p0[1] - p1[1]) if rev else (p1[1] - p0[1])
            return x, y, math.atan2(dx, -dy)
        acc += sl
    return waypoints[0][0], waypoints[0][1], 0.0


# ---------- 1. Refined 2300 Humanoid Service Robot (~1.65 m tall, soft continuous surfaces) ----------

@dataclass
class HumanoidRobot:
    root: bpy.types.Object
    torso: bpy.types.Object
    head: bpy.types.Object
    arm_l: bpy.types.Object
    forearm_l: bpy.types.Object
    arm_r: bpy.types.Object
    forearm_r: bpy.types.Object
    thigh_l: bpy.types.Object
    shin_l: bpy.types.Object
    thigh_r: bpy.types.Object
    shin_r: bpy.types.Object
    role: str  # "walk_parcel", "sweep", "tend_planter"
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    speed: float = 0.0
    phase: float = 0.0
    seg_lens: list[float] = field(default_factory=list)
    total_len: float = 1.0

    def __post_init__(self):
        if len(self.waypoints) >= 2:
            self.seg_lens = [
                math.hypot(self.waypoints[i + 1][0] - self.waypoints[i][0], self.waypoints[i + 1][1] - self.waypoints[i][1])
                for i in range(len(self.waypoints) - 1)
            ]
            self.total_len = max(sum(self.seg_lens), 1e-4)


def _build_humanoid_meshes(rmats: RobotMaterials, accent_mat: bpy.types.Material, vest_mat: bpy.types.Material) -> dict[str, bpy.types.Mesh]:
    """Build a genuinely refined 2300 civic humanoid service robot using smooth high-res organic lofts:
    - Graceful, naturalistic human proportions (sloping trapezius shoulders, tailored waist, seamless
      pelvis-to-thigh trouser drape, sculpted calves & low-profile sneaker boots — ZERO boxy shapes
      or bolted-on plastic armor plates!)
    - Tailored matte woven technical textile tunic & trousers over sleek warm-ceramic forearm/ankle cuffs
      and an ultra-smooth pebble ceramic cranium with a curved flush-inset smoked-sapphire face shield."""
    # Slots: 0=ceramic_warm, 1=accent_mat, 2=vest_mat, 3=fabric_charcoal, 4=anodized_dark, 5=visor_dark, 6=rubber_worn, 7=status_teal
    mlist = [rmats.ceramic_warm, accent_mat, vest_mat, rmats.fabric_charcoal, rmats.anodized_dark, rmats.visor_dark, rmats.rubber_worn, rmats.status_teal]

    # 1. Multi-layered anatomical humanoid torso:
    #    (a) Inner dark ribbed charcoal technical-knit body suit (pelvis -> waist -> turtleneck collar)
    #    (b) Separate slightly-proud (+10 mm) tailored woven outerwear gilet/tunic casting real hem &
    #        armhole contact shadows, with subtle quilted waist taper, flush matte-ceramic sternum
    #        channel, and delicate recessed civic lapel badge (ZERO smooth plastic cylinder look!).
    bm_t = bmesh.new()
    inner_stations = [
        (-0.075, 0.118, 0.088, 0.0, 0.006, 2.0, 3),   # rounded pelvis knit base
        (-0.025, 0.156, 0.104, 0.0, 0.004, 2.1, 3),   # hip contour blending over thigh tops
        (0.050,  0.158, 0.105, 0.0, 0.003, 2.1, 3),   # upper hip trouser line
        (0.140,  0.132, 0.094, 0.0, 0.004, 2.1, 3),   # inner waist
        (0.320,  0.168, 0.114, 0.0, 0.000, 2.1, 3),   # inner ribcage
        (0.455,  0.172, 0.108, 0.0, 0.004, 2.05, 3),  # inner shoulder core
        (0.515,  0.102, 0.078, 0.0, 0.006, 2.0, 0),   # warm-ceramic collarbone trim ring
        (0.542,  0.068, 0.068, 0.0, 0.007, 2.0, 3),   # ribbed dark knit turtleneck collar
        (0.578,  0.056, 0.058, 0.0, 0.007, 2.0, 3),   # upper neck base
    ]
    _bm_loft_z(bm_t, inner_stations, segs=36, cap_bottom=True, cap_top=True)

    # Separate physically-layered tailored woven outer gilet/jacket (+11 mm proud, crisp hem & stand collar!)
    gilet_stations = [
        (0.092,  0.149, 0.106, 0.0, 0.004, 2.1, 4),   # crisp dark bound bottom hem edge
        (0.112,  0.154, 0.110, 0.0, 0.004, 2.15, 2),  # tailored tunic lower hem
        (0.180,  0.148, 0.108, 0.0, 0.003, 2.15, 2),  # subtle waist cinch
        (0.265,  0.169, 0.121, 0.0, 0.001, 2.15, 2),  # tailored ribcage drape
        (0.350,  0.186, 0.129, 0.0, 0.000, 2.15, 2),  # chest & sculpted dorsal contour
        (0.420,  0.194, 0.129, 0.0, 0.002, 2.1, 2),   # broad sculpted chest / shoulder base
        (0.462,  0.184, 0.118, 0.0, 0.004, 2.05, 1),  # civic shoulder yoke panel
        (0.498,  0.148, 0.098, 0.0, 0.005, 2.0, 1),   # sloping trapezius yoke
        (0.524,  0.104, 0.082, 0.0, 0.006, 2.0, 4),   # bound stand-collar edge
    ]
    _bm_loft_z(bm_t, gilet_stations, segs=36, cap_bottom=True, cap_top=True)

    # Slim flush matte-ceramic vertical sternum placket strip + recessed anodized zip seam & civic micro-badge
    _bm_box(bm_t, 0.026, 0.012, 0.36, 0.0, -0.126, 0.305, mat_idx=0, bevel=0.004)
    _bm_box(bm_t, 0.005, 0.014, 0.34, 0.0, -0.128, 0.305, mat_idx=4)
    # Subtle rear dorsal ceramic spine strip echoing the front placket (unified industrial design language!)
    _bm_box(bm_t, 0.044, 0.014, 0.30, 0.0, 0.126, 0.335, mat_idx=0, bevel=0.006)
    _bm_box(bm_t, 0.010, 0.016, 0.22, 0.0, 0.129, 0.335, mat_idx=4)
    # Delicate civic lapel clip + tiny subdued teal operational micro-bar
    _bm_box(bm_t, 0.036, 0.008, 0.014, 0.078, -0.124, 0.402, mat_idx=0, bevel=0.002)
    _bm_box(bm_t, 0.016, 0.005, 0.004, 0.078, -0.129, 0.402, mat_idx=7)
    m_torso = _finish_mesh("Proto_HumRob_Torso", bm_t, mlist)

    # 2. Ultra-smooth 32-seg pebble ceramic cranium + separate flush curved pill smoked-sapphire face shield!
    bm_h = bmesh.new()
    head_stations = [
        (-0.015, 0.052, 0.054, 0.0, 0.008, 2.0, 3),   # knit neck base
        (0.035,  0.048, 0.051, 0.0, 0.006, 2.0, 3),   # upper neck
        (0.062,  0.056, 0.068, 0.0, -0.002, 2.0, 0),  # refined chin/jaw curve
        (0.088,  0.068, 0.084, 0.0, -0.006, 2.05, 0), # lower cheek
        (0.122,  0.076, 0.095, 0.0, -0.007, 2.05, 0), # mid cheek
        (0.158,  0.079, 0.100, 0.0, -0.005, 2.05, 0), # temple / brow
        (0.194,  0.076, 0.097, 0.0, -0.001, 2.0, 0),  # forehead curve
        (0.224,  0.066, 0.084, 0.0, 0.004, 2.0, 0),   # upper cranium
        (0.246,  0.048, 0.062, 0.0, 0.007, 2.0, 0),   # crown
        (0.260,  0.024, 0.032, 0.0, 0.008, 2.0, 0),   # apex
    ]
    _bm_loft_z(bm_h, head_stations, segs=32, cap_bottom=True, cap_top=True)

    # Separate smooth full-face curved smoked-sapphire visor shield interpolated DIRECTLY from head_stations
    # so it sits cleanly proud across the entire sleek front face (chin z=0.088 -> brow z=0.206) without clipping!
    def _interp_head(vz_q: float) -> tuple[float, float, float, float]:
        for idx in range(len(head_stations) - 1):
            z0, rx0, ry0, _, cy0, exp0, _ = head_stations[idx]
            z1, rx1, ry1, _, cy1, exp1, _ = head_stations[idx + 1]
            if z0 <= vz_q <= z1:
                f = (vz_q - z0) / max(z1 - z0, 1e-5)
                return rx0 + (rx1 - rx0) * f, ry0 + (ry1 - ry0) * f, cy0 + (cy1 - cy0) * f, exp0 + (exp1 - exp0) * f
        _, rx, ry, _, cy, exp, _ = head_stations[-1]
        return rx, ry, cy, exp

    v_rings = 14
    v_segs = 28
    v_verts = []
    for ri in range(v_rings):
        u = ri / float(v_rings - 1)  # 0 (chin) -> 1 (high brow)
        vz = 0.088 + 0.120 * u
        rx_h, ry_h, cy_h, exp_h = _interp_head(vz)
        # Smooth organic pill/oval face shield width (widest across temples/eyes, gently tapered at chin & brow)
        w_env = math.sin(max(0.015, min(0.985, u)) * math.pi) ** 0.42
        half_ang = 0.94 * w_env
        ring_v = []
        for si in range(v_segs):
            v_frac = (si / float(v_segs - 1)) * 2.0 - 1.0  # -1..+1
            ang = -math.pi * 0.5 + v_frac * half_ang
            # Smoothly sit 4.5 mm proud in center, tapering gently into cranium at rim (never clipped!)
            rim = max(0.0, math.cos(v_frac * math.pi * 0.5) * math.sin(u * math.pi))
            proud = 0.0012 + 0.0042 * (rim ** 0.55)
            bx, by = _superellipse_pt(ang, rx_h + proud, ry_h + proud, exp_h)
            ring_v.append(bm_h.verts.new((bx, cy_h + by, vz)))
        v_verts.append(ring_v)
    for ri in range(v_rings - 1):
        for si in range(v_segs - 1):
            try:
                f = bm_h.faces.new((v_verts[ri][si], v_verts[ri][si + 1], v_verts[ri + 1][si + 1], v_verts[ri + 1][si]))
                f.material_index = 5
                f.smooth = True
            except ValueError:
                pass
    # Delicate matte anodized temple acoustic dimples
    for sx in (-0.076, 0.076):
        _bm_cyl(bm_h, 0.013, 0.013, 0.008, sx, 0.004, 0.145, segs=16, mat_idx=4, rot_y=math.pi * 0.5)
    m_head = _finish_mesh("Proto_HumRob_Head", bm_h, mlist)

    # 3. Sculpted tapered organic upper arm (smooth rounded deltoid tucking seamlessly into shoulder slope!)
    bm_ua = bmesh.new()
    ua_stations = [
        (0.042,  0.022, 0.024, 0.0, 0.0, 2.0, 1),     # smooth spherical shoulder cap
        (0.018,  0.044, 0.046, 0.0, 0.0, 2.0, 1),     # deltoid curve blending into yoke
        (-0.025, 0.051, 0.053, 0.0, 0.0, 2.0, 2),     # tailored woven upper sleeve
        (-0.110, 0.047, 0.049, 0.0, 0.0, 2.0, 2),     # bicep sleeve
        (-0.210, 0.041, 0.043, 0.0, 0.0, 2.0, 2),     # lower sleeve taper
        (-0.265, 0.037, 0.039, 0.0, 0.0, 2.0, 3),     # soft dark knit elbow gaiter
        (-0.295, 0.035, 0.037, 0.0, 0.0, 2.0, 3),     # elbow pivot blend
    ]
    _bm_loft_z(bm_ua, ua_stations, segs=22)
    m_uarm = _finish_mesh("Proto_HumRob_UpperArm", bm_ua, mlist)

    # 4. Contoured tapered forearm + ergonomic gloved hand (sleek woven cuff -> warm ceramic wrist -> elastomer glove)
    bm_fa = bmesh.new()
    fa_stations = [
        (0.022,  0.037, 0.039, 0.0, 0.0,   2.0, 3),   # elbow flex collar
        (-0.045, 0.041, 0.043, 0.0, -0.002, 2.05, 0), # sculpted warm-ceramic upper forearm
        (-0.155, 0.033, 0.035, 0.0, -0.004, 2.05, 0), # slim wrist taper
        (-0.230, 0.026, 0.029, 0.0, -0.004, 2.0, 3),  # dark knit wrist cuff
        (-0.280, 0.022, 0.035, 0.0, -0.008, 2.1, 6),  # ergonomic sculpted palm
        (-0.330, 0.016, 0.027, 0.0, -0.012, 2.1, 6),  # gently curved fingers
        (-0.352, 0.009, 0.013, 0.0, -0.014, 2.0, 6),  # fingertip curve
    ]
    _bm_loft_z(bm_fa, fa_stations, segs=22)
    m_farm = _finish_mesh("Proto_HumRob_Forearm", bm_fa, mlist)

    # 5. Continuous tailored woven-trouser thigh (zero bolted-on plastic armor slabs!)
    bm_th = bmesh.new()
    th_stations = [
        (0.045,  0.072, 0.078, 0.0, 0.002, 2.0, 3),   # rounded hip head tucked seamlessly into pelvis!
        (-0.030, 0.078, 0.084, 0.0, 0.000, 2.05, 3),  # upper tailored trouser leg
        (-0.150, 0.071, 0.075, 0.0, -0.003, 2.05, 3), # mid thigh athletic taper
        (-0.290, 0.059, 0.063, 0.0, -0.005, 2.05, 3), # lower thigh
        (-0.380, 0.053, 0.057, 0.0, -0.003, 2.0, 3),  # soft pleated knit knee
        (-0.425, 0.049, 0.052, 0.0, -0.002, 2.0, 3),  # knee joint overlap
    ]
    _bm_loft_z(bm_th, th_stations, segs=24)
    m_thigh = _finish_mesh("Proto_HumRob_Thigh", bm_th, mlist)

    # 6. Tailored tapered lower trouser leg + sleek ceramic ankle collar + split-sole elastomer sneaker (Z=0.0!)
    bm_sh = bmesh.new()
    sh_stations = [
        (0.022,  0.050, 0.054, 0.0, -0.002, 2.0, 3),  # knee gaiter overlap
        (-0.085, 0.056, 0.064, 0.0, 0.008,  2.05, 3), # natural anatomical calf curve
        (-0.215, 0.047, 0.053, 0.0, 0.004,  2.05, 3), # tapered lower trouser
        (-0.310, 0.040, 0.044, 0.0, 0.000,  2.0, 0),  # refined warm-ceramic ankle cuff
        (-0.365, 0.038, 0.042, 0.0, -0.003, 2.0, 3),  # slim sock-knit ankle collar
        (-0.402, 0.042, 0.056, 0.0, -0.015, 2.05, 4), # sneaker upper
    ]
    _bm_loft_z(bm_sh, sh_stations, segs=24)
    foot_stations = [
        (-0.165, 0.024, 0.012, 0.0, -0.436, 2.0, 6),
        (-0.120, 0.046, 0.022, 0.0, -0.428, 2.1, 4),
        (-0.045, 0.048, 0.032, 0.0, -0.418, 2.1, 0),
        (0.035,  0.044, 0.030, 0.0, -0.420, 2.1, 4),
        (0.075,  0.030, 0.020, 0.0, -0.430, 2.0, 6),
    ]
    _bm_loft_y(bm_sh, foot_stations, segs=20, z_split_mat=(-0.436, 6, 4))
    m_shin = _finish_mesh("Proto_HumRob_Shin", bm_sh, mlist)

    return {
        "torso": m_torso, "head": m_head, "uarm": m_uarm, "farm": m_farm,
        "thigh": m_thigh, "shin": m_shin,
    }


def build_humanoid_robot(
    name: str,
    rmats: RobotMaterials,
    role: str,
    loc: tuple[float, float, float],
    heading: float,
    waypoints: list[tuple[float, float]] | None = None,
    speed: float = 1.15,
    phase: float = 0.0,
    livery: str = "sage",
    collection: bpy.types.Collection | None = None,
) -> HumanoidRobot:
    coll = collection or get_collection("Robots")
    accent = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    vest = rmats.fabric_olive if livery == "sage" else (rmats.fabric_stone if livery == "ochre" else rmats.fabric_slate)
    meshes = _build_humanoid_meshes(rmats, accent, vest)

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, heading)

    torso = _make_part(f"{name}_torso", meshes["torso"], root, (0.0, 0.0, 0.86), coll)
    head = _make_part(f"{name}_head", meshes["head"], torso, (0.0, 0.0, 0.56), coll)
    arm_l = _make_part(f"{name}_armL", meshes["uarm"], torso, (0.174, 0.002, 0.432), coll)
    forearm_l = _make_part(f"{name}_farmL", meshes["farm"], arm_l, (0.0, 0.0, -0.275), coll)
    arm_r = _make_part(f"{name}_armR", meshes["uarm"], torso, (-0.174, 0.002, 0.432), coll)
    forearm_r = _make_part(f"{name}_farmR", meshes["farm"], arm_r, (0.0, 0.0, -0.275), coll)
    thigh_l = _make_part(f"{name}_thighL", meshes["thigh"], torso, (0.086, 0.0, 0.0), coll)
    shin_l = _make_part(f"{name}_shinL", meshes["shin"], thigh_l, (0.0, 0.0, -0.41), coll)
    thigh_r = _make_part(f"{name}_thighR", meshes["thigh"], torso, (-0.086, 0.0, 0.0), coll)
    shin_r = _make_part(f"{name}_shinR", meshes["shin"], thigh_r, (0.0, 0.0, -0.41), coll)

    if role == "walk_parcel":
        # Sculpted soft-edge modular courier parcel held cleanly between both hands (no fingertip clipping!)
        bm_p = bmesh.new()
        _bm_box(bm_p, 0.28, 0.24, 0.20, 0.0, -0.32, 0.22, mat_idx=0, bevel=0.025)
        _bm_box(bm_p, 0.29, 0.25, 0.026, 0.0, -0.32, 0.312, mat_idx=1, bevel=0.008)
        m_p = _finish_mesh(f"{name}_parcel", bm_p, [rmats.ceramic_ochre, rmats.anodized_dark])
        _make_part(f"{name}_parcel", m_p, torso, (0.0, 0.0, 0.0), coll)
    elif role == "sweep":
        # Sleek lightweight 2300 electric sweep-vac wand gripped naturally by BOTH hands down to Z=0.02 m!
        bm_s = bmesh.new()
        _bm_strut(bm_s, (-0.11, -0.36, 0.23), (0.34, -0.60, -0.78), 0.012, 0.011, segs=12, mat_idx=0)
        # Ergonomic soft-grip upper handle collar & mid guide grip
        _bm_strut(bm_s, (-0.11, -0.36, 0.23), (-0.06, -0.39, 0.11), 0.017, 0.016, segs=12, mat_idx=2)
        _bm_strut(bm_s, (0.00, -0.42, 0.00), (0.05, -0.45, -0.11), 0.016, 0.015, segs=12, mat_idx=2)
        # Sculpted aerodynamic sweep nozzle head resting flat on granite setts
        sw_st = [
            (-0.74, 0.18, 0.055, 0.34, -0.61, 2.6, 1),
            (-0.77, 0.20, 0.068, 0.34, -0.61, 2.8, 1),
            (-0.81, 0.19, 0.062, 0.34, -0.61, 2.8, 2),
        ]
        _bm_loft_z(bm_s, sw_st, segs=20)
        m_s = _finish_mesh(f"{name}_sweeper", bm_s, [rmats.anodized_dark, accent, rmats.rubber_worn])
        _make_part(f"{name}_sweeper", m_s, torso, (0.0, 0.0, 0.0), coll)

    return HumanoidRobot(
        root=root, torso=torso, head=head,
        arm_l=arm_l, forearm_l=forearm_l, arm_r=arm_r, forearm_r=forearm_r,
        thigh_l=thigh_l, shin_l=shin_l, thigh_r=thigh_r, shin_r=shin_r,
        role=role, waypoints=waypoints or [loc[:2]], speed=speed, phase=phase,
    )


# ---------- 2. Heritage Maintenance Robot on Stabilised Lift Rig (working on Portland stone!) ----------

@dataclass
class HeritageMaintenanceRig:
    root: bpy.types.Object
    turret: bpy.types.Object
    arm_l_upper: bpy.types.Object
    arm_l_lower: bpy.types.Object
    arm_r_upper: bpy.types.Object
    arm_r_lower: bpy.types.Object
    scanner_head: bpy.types.Object
    phase: float = 0.0


def build_heritage_maintenance_rig(
    name: str,
    rmats: RobotMaterials,
    loc: tuple[float, float, float],
    heading: float,
    deck_height: float = 2.65,
    phase: float = 0.0,
    collection: bpy.types.Collection | None = None,
) -> HeritageMaintenanceRig:
    """Compact wheeled conservation scissor-lift platform + refined dual-arm Portland stone restoration
    robot sharing the unified 2300 soft-curved ceramic & anodized design language."""
    coll = collection or get_collection("Robots")
    mlist = [rmats.ceramic_ochre, rmats.ceramic_warm, rmats.anodized_dark, rmats.alloy_brushed, rmats.rubber_worn, rmats.visor_dark, rmats.status_amber]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, heading)

    bm_rig = bmesh.new()
    # Sculpted rounded electric mobile base chassis
    base_st = [
        (-0.52, 0.64, 0.14, 0.0, 0.30, 2.8, 0),
        (-0.42, 0.72, 0.17, 0.0, 0.30, 3.0, 0),
        (0.42,  0.72, 0.17, 0.0, 0.30, 3.0, 0),
        (0.52,  0.64, 0.14, 0.0, 0.30, 2.8, 0),
    ]
    _bm_loft_y(bm_rig, base_st, segs=24)
    _bm_box(bm_rig, 1.32, 0.94, 0.055, 0.0, 0.0, 0.48, mat_idx=2, bevel=0.015)

    for wx in (-0.54, 0.54):
        for wy in (-0.52, 0.52):
            _bm_cyl(bm_rig, 0.17, 0.17, 0.11, wx, wy, 0.17, segs=18, mat_idx=4, rot_x=math.pi * 0.5)
            _bm_cyl(bm_rig, 0.085, 0.085, 0.12, wx, wy, 0.17, segs=14, mat_idx=3, rot_x=math.pi * 0.5)
    for ox in (-0.82, 0.82):
        for oy in (-0.62, 0.62):
            _bm_strut(bm_rig, (ox * 0.72, oy * 0.72, 0.26), (ox, oy, 0.14), 0.024, 0.022, segs=8, mat_idx=2)
            _bm_cyl(bm_rig, 0.022, 0.022, 0.14, ox, oy, 0.09, segs=10, mat_idx=3)
            _bm_cyl(bm_rig, 0.095, 0.085, 0.028, ox, oy, 0.014, segs=12, mat_idx=4)

    n_stages = 3
    z0 = 0.48
    dz = (deck_height - z0) / n_stages
    for st in range(n_stages):
        za = z0 + st * dz
        zb = za + dz
        for sy in (-0.36, 0.36):
            _bm_strut(bm_rig, (-0.56, sy, za), (0.56, sy, zb), 0.022, 0.022, segs=6, mat_idx=2)
            _bm_strut(bm_rig, (0.56, sy, za), (-0.56, sy, zb), 0.022, 0.022, segs=6, mat_idx=2)
        _bm_strut(bm_rig, (0.0, -0.38, 0.5 * (za + zb)), (0.0, 0.38, 0.5 * (za + zb)), 0.018, 0.018, segs=6, mat_idx=3)

    _bm_box(bm_rig, 1.56, 1.10, 0.09, 0.0, 0.0, deck_height + 0.045, mat_idx=2, bevel=0.02)
    _bm_box(bm_rig, 1.52, 1.06, 0.04, 0.0, 0.0, deck_height + 0.10, mat_idx=0, bevel=0.01)
    rail_z = deck_height + 0.88
    for rx in (-0.74, 0.74):
        for ry in (-0.50, 0.50):
            _bm_cyl(bm_rig, 0.016, 0.016, 0.82, rx, ry, deck_height + 0.48, segs=8, mat_idx=3)
    for rz in (deck_height + 0.48, rail_z):
        _bm_strut(bm_rig, (-0.74, 0.50, rz), (0.74, 0.50, rz), 0.014, 0.014, segs=6, mat_idx=3)
        _bm_strut(bm_rig, (-0.74, -0.50, rz), (-0.74, 0.50, rz), 0.014, 0.014, segs=6, mat_idx=3)
        _bm_strut(bm_rig, (0.74, -0.50, rz), (0.74, 0.50, rz), 0.014, 0.014, segs=6, mat_idx=3)
    _bm_box(bm_rig, 0.36, 0.42, 0.44, 0.46, 0.16, deck_height + 0.32, mat_idx=1, bevel=0.035)
    _bm_cyl(bm_rig, 0.026, 0.022, 0.050, 0.74, 0.50, rail_z + 0.04, segs=10, mat_idx=6)

    umb_pts = [
        (0.55, 0.40, 0.46),
        (0.66, 0.44, 0.46 + 0.32 * (deck_height - 0.46)),
        (0.58, 0.42, 0.46 + 0.66 * (deck_height - 0.46)),
        (0.52, 0.36, deck_height + 0.12),
    ]
    for ui in range(len(umb_pts) - 1):
        _bm_strut(bm_rig, umb_pts[ui], umb_pts[ui + 1], 0.018, 0.018, segs=8, mat_idx=4)

    for bx in (-0.95, 0.95):
        _bm_box(bm_rig, 0.04, 0.04, 0.72, bx, 0.95, 0.36, mat_idx=2)
        _bm_box(bm_rig, 0.18, 0.24, 0.03, bx, 0.95, 0.015, mat_idx=4)
    _bm_box(bm_rig, 1.92, 0.025, 0.12, 0.0, 0.95, 0.62, mat_idx=0, bevel=0.006)
    _bm_box(bm_rig, 1.92, 0.025, 0.06, 0.0, 0.95, 0.34, mat_idx=1, bevel=0.004)

    m_rig = _finish_mesh(f"{name}_rig", bm_rig, mlist)
    _make_part(f"{name}_rig", m_rig, root, (0.0, 0.0, 0.0), coll)

    # Refined lofted conservation robot turret sharing the 2300 soft pebble aesthetic
    bm_tur = bmesh.new()
    tur_st = [
        (0.0,  0.19, 0.19, 0.0, 0.0,  2.0, 2),
        (0.16, 0.15, 0.15, 0.0, 0.0,  2.0, 2),
        (0.24, 0.18, 0.15, 0.0, 0.02, 2.3, 1),
        (0.46, 0.19, 0.15, 0.0, 0.02, 2.3, 1),
        (0.54, 0.18, 0.14, 0.0, 0.02, 2.3, 0),
        (0.62, 0.12, 0.10, 0.0, 0.02, 2.1, 1),
    ]
    _bm_loft_z(bm_tur, tur_st, segs=22)
    m_tur = _finish_mesh(f"{name}_turret", bm_tur, mlist)
    turret = _make_part(f"{name}_turret", m_tur, root, (-0.12, -0.14, deck_height + 0.12), coll)

    bm_sc = bmesh.new()
    sc_st = [
        (0.0,  0.045, 0.045, 0.0, 0.0,   2.0, 2),
        (0.09, 0.075, 0.070, 0.0, -0.01, 2.2, 1),
        (0.16, 0.092, 0.085, 0.0, -0.01, 2.2, 1),
        (0.22, 0.055, 0.055, 0.0, 0.0,   2.0, 1),
    ]
    _bm_loft_z(bm_sc, sc_st, segs=20, band_mats={(1, s): 5 for s in range(12, 19)})
    m_sc = _finish_mesh(f"{name}_scanner", bm_sc, mlist)
    scanner_head = _make_part(f"{name}_scanner", m_sc, turret, (0.0, -0.02, 0.62), coll)

    bm_au = bmesh.new()
    _bm_cyl(bm_au, 0.044, 0.044, 0.08, 0.0, 0.0, 0.0, segs=16, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_loft_y(bm_au, [(-0.43, 0.032, 0.034, 0.0, 0.0, 2.2, 1), (-0.22, 0.038, 0.040, 0.0, 0.0, 2.2, 1), (0.0, 0.036, 0.038, 0.0, 0.0, 2.2, 1)], segs=16)
    m_au = _finish_mesh(f"{name}_armU", bm_au, mlist)

    bm_al = bmesh.new()
    _bm_cyl(bm_al, 0.036, 0.036, 0.07, 0.0, 0.0, 0.0, segs=14, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_loft_y(bm_al, [(-0.42, 0.026, 0.028, 0.0, 0.0, 2.2, 0), (-0.20, 0.032, 0.034, 0.0, 0.0, 2.2, 0), (0.0, 0.030, 0.032, 0.0, 0.0, 2.2, 0)], segs=16)
    _bm_cyl(bm_al, 0.056, 0.026, 0.12, 0.0, -0.46, 0.0, segs=16, mat_idx=4, rot_x=math.pi * 0.5)
    m_al = _finish_mesh(f"{name}_armL_vac", bm_al, mlist)

    bm_ar = bmesh.new()
    _bm_cyl(bm_ar, 0.036, 0.036, 0.07, 0.0, 0.0, 0.0, segs=14, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_loft_y(bm_ar, [(-0.42, 0.026, 0.028, 0.0, 0.0, 2.2, 0), (-0.20, 0.032, 0.034, 0.0, 0.0, 2.2, 0), (0.0, 0.030, 0.032, 0.0, 0.0, 2.2, 0)], segs=16)
    _bm_cyl(bm_ar, 0.024, 0.011, 0.14, 0.0, -0.47, 0.0, segs=14, mat_idx=3, rot_x=math.pi * 0.5)
    m_ar = _finish_mesh(f"{name}_armR_noz", bm_ar, mlist)

    arm_l_u = _make_part(f"{name}_armLU", m_au, turret, (0.20, -0.02, 0.48), coll)
    arm_l_l = _make_part(f"{name}_armLL", m_al, arm_l_u, (0.0, -0.43, 0.0), coll)
    arm_r_u = _make_part(f"{name}_armRU", m_au, turret, (-0.20, -0.02, 0.48), coll)
    arm_r_l = _make_part(f"{name}_armRL", m_ar, arm_r_u, (0.0, -0.43, 0.0), coll)

    return HeritageMaintenanceRig(
        root=root, turret=turret,
        arm_l_upper=arm_l_u, arm_l_lower=arm_l_l,
        arm_r_upper=arm_r_u, arm_r_lower=arm_r_l,
        scanner_head=scanner_head, phase=phase,
    )


# ---------- 3. Refined 2300 Quadruped Porter (streamlined pebble torso + sculpted legs) ----------

@dataclass
class QuadrupedPorter:
    root: bpy.types.Object
    body: bpy.types.Object
    legs: dict[str, tuple[bpy.types.Object, bpy.types.Object]]
    waypoints: list[tuple[float, float]]
    speed: float
    phase: float = 0.0
    seg_lens: list[float] = field(default_factory=list)
    total_len: float = 1.0

    def __post_init__(self):
        self.seg_lens = [
            math.hypot(self.waypoints[i + 1][0] - self.waypoints[i][0], self.waypoints[i + 1][1] - self.waypoints[i][1])
            for i in range(len(self.waypoints) - 1)
        ]
        self.total_len = max(sum(self.seg_lens), 1e-4)


def build_quadruped_porter(
    name: str,
    rmats: RobotMaterials,
    waypoints: list[tuple[float, float]],
    speed: float = 1.25,
    phase: float = 0.0,
    livery: str = "sage",
    collection: bpy.types.Collection | None = None,
) -> QuadrupedPorter:
    """Refined 2300 cargo quadruped sharing the unified lofted ceramic + woven-textile product language."""
    coll = collection or get_collection("Robots")
    shell = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    mlist = [shell, rmats.ceramic_warm, rmats.anodized_dark, rmats.rubber_worn, rmats.visor_dark, rmats.status_amber, rmats.fabric_charcoal]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = (waypoints[0][0], waypoints[0][1], 0.0)

    # Streamlined pebble-contoured composite torso (length 0.94 m, smooth tapered nose & tail!)
    bm_b = bmesh.new()
    body_st = [
        (-0.47, 0.088, 0.048, 0.0, 0.008, 2.2, 4),   # flush curved smoked-sapphire optical brow!
        (-0.40, 0.135, 0.072, 0.0, 0.004, 2.4, 0),   # nose fairing
        (-0.24, 0.156, 0.084, 0.0, 0.0,   2.5, 1),   # warm-ceramic shoulder fairing
        (0.0,   0.148, 0.080, 0.0, 0.0,   2.4, 0),   # sleek central waist
        (0.24,  0.154, 0.082, 0.0, 0.0,   2.5, 1),   # rear hip fairing
        (0.41,  0.125, 0.066, 0.0, 0.006, 2.4, 0),   # tail taper
        (0.47,  0.072, 0.040, 0.0, 0.012, 2.1, 2),   # rear battery cap
    ]
    _bm_loft_y(bm_b, body_st, segs=24)
    _bm_box(bm_b, 0.030, 0.008, 0.008, 0.0, -0.476, 0.038, mat_idx=5)

    # Integrated form-fitting soft-shell weatherproof cargo pack hugging the curved dorsal spine
    pack_st = [
        (-0.27, 0.115, 0.062, 0.0, 0.145, 2.3, 6),
        (-0.18, 0.146, 0.082, 0.0, 0.155, 2.5, 6),
        (0.18,  0.146, 0.082, 0.0, 0.155, 2.5, 6),
        (0.27,  0.115, 0.062, 0.0, 0.145, 2.3, 6),
    ]
    _bm_loft_y(bm_b, pack_st, segs=24)
    # Contoured flush retention straps wrapping smoothly around the soft-shell pack (no boxy walls!)
    for sy in (-0.11, 0.11):
        strap_st = [
            (sy - 0.015, 0.151, 0.086, 0.0, 0.155, 2.5, 2),
            (sy + 0.015, 0.151, 0.086, 0.0, 0.155, 2.5, 2),
        ]
        _bm_loft_y(bm_b, strap_st, segs=24, cap_front=False, cap_back=False)
    for sx in (-0.165, 0.165):
        for sy in (-0.28, 0.28):
            _bm_cyl(bm_b, 0.054, 0.054, 0.054, sx, sy, -0.01, segs=18, mat_idx=2, rot_y=math.pi * 0.5)
    m_body = _finish_mesh(f"{name}_body", bm_b, mlist)
    body = _make_part(f"{name}_body", m_body, root, (0.0, 0.0, 0.56), coll)

    # Athletic digitigrade-angled tapered legs with molded ceramic upper fairing & woven knee gaiters
    bm_ul = bmesh.new()
    ul_st = [
        (0.02,  0.032, 0.044, 0.0, 0.000, 2.1, 1),
        (-0.08, 0.030, 0.042, 0.0, 0.018, 2.1, 0),
        (-0.20, 0.024, 0.034, 0.0, 0.040, 2.0, 0),
        (-0.28, 0.025, 0.031, 0.0, 0.054, 2.0, 6),  # woven fabric knee gaiter swept slightly aft!
    ]
    _bm_loft_z(bm_ul, ul_st, segs=18)
    m_ul = _finish_mesh(f"{name}_legU", bm_ul, mlist)

    bm_ll = bmesh.new()
    ll_st = [
        (0.015, 0.024, 0.029, 0.0, 0.052, 2.0, 6),
        (-0.10, 0.021, 0.025, 0.0, 0.030, 2.0, 2),
        (-0.24, 0.016, 0.019, 0.0, 0.004, 2.0, 2),
        (-0.285, 0.024, 0.028, 0.0, -0.004, 2.0, 3), # rounded rubber paw touching Z=0!
        (-0.305, 0.020, 0.024, 0.0, -0.004, 2.0, 3),
    ]
    _bm_loft_z(bm_ll, ll_st, segs=16)
    m_ll = _finish_mesh(f"{name}_legL", bm_ll, mlist)

    legs: dict[str, tuple[bpy.types.Object, bpy.types.Object]] = {}
    for key, sx, sy in (("fl", 0.195, -0.28), ("fr", -0.195, -0.28), ("rl", 0.195, 0.28), ("rr", -0.195, 0.28)):
        up = _make_part(f"{name}_{key}_u", m_ul, body, (sx, sy, -0.01), coll)
        lo = _make_part(f"{name}_{key}_l", m_ll, up, (0.0, 0.0, -0.28), coll)
        legs[key] = (up, lo)

    return QuadrupedPorter(root=root, body=body, legs=legs, waypoints=waypoints, speed=speed, phase=phase)


# ---------- 4. Refined 6-Wheel Rocker-Bogie Delivery Bot ----------

@dataclass
class DeliveryBot:
    root: bpy.types.Object
    wheels: list[bpy.types.Object]
    waypoints: list[tuple[float, float]]
    speed: float
    seg_lens: list[float] = field(default_factory=list)
    total_len: float = 1.0

    def __post_init__(self):
        self.seg_lens = [
            math.hypot(self.waypoints[i + 1][0] - self.waypoints[i][0], self.waypoints[i + 1][1] - self.waypoints[i][1])
            for i in range(len(self.waypoints) - 1)
        ]
        self.total_len = max(sum(self.seg_lens), 1e-4)


def build_delivery_bot(
    name: str,
    rmats: RobotMaterials,
    waypoints: list[tuple[float, float]],
    speed: float = 1.22,
    livery: str = "warm",
    collection: bpy.types.Collection | None = None,
) -> DeliveryBot:
    """Refined 2300 kerb-crawling 6-wheel courier with lofted aerodynamic composite clamshell hull,
    flush curved optical fascia, elastomer rub-rail, and rotating hub-motor wheels."""
    coll = collection or get_collection("Robots")
    stripe = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    mlist = [rmats.ceramic_warm, stripe, rmats.anodized_dark, rmats.rubber_worn, rmats.visor_dark, rmats.status_amber, rmats.alloy_brushed]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = (waypoints[0][0], waypoints[0][1], 0.0)

    bm = bmesh.new()
    # Continuous lofted clamshell hull (smooth pebble taper front & back!)
    hull_st = [
        (-0.40, 0.165, 0.095, 0.0, 0.34, 2.4, 4),   # flush curved optical brow nose
        (-0.32, 0.228, 0.145, 0.0, 0.36, 2.7, 0),   # front shoulder
        (0.0,   0.238, 0.158, 0.0, 0.37, 2.8, 0),   # main cargo clamshell
        (0.32,  0.228, 0.148, 0.0, 0.36, 2.7, 0),   # rear shoulder
        (0.40,  0.160, 0.100, 0.0, 0.34, 2.4, 2),   # tapered tail
    ]
    _bm_loft_y(bm, hull_st, segs=24, z_split_mat=(0.28, 1, 0))
    # Perimeter dark rubber rub-rail bumper & lower chassis
    _bm_box(bm, 0.44, 0.72, 0.09, 0.0, 0.0, 0.18, mat_idx=2, bevel=0.025)
    _bm_box(bm, 0.48, 0.77, 0.044, 0.0, 0.0, 0.21, mat_idx=3, bevel=0.018)
    _bm_cyl(bm, 0.038, 0.034, 0.032, 0.0, -0.20, 0.535, segs=16, mat_idx=2)
    _bm_box(bm, 0.032, 0.008, 0.008, 0.0, -0.405, 0.39, mat_idx=5)

    for sx in (-0.23, 0.23):
        _bm_strut(bm, (sx, -0.24, 0.10), (sx, 0.0, 0.19), 0.014, 0.014, segs=8, mat_idx=6)
        _bm_strut(bm, (sx, 0.24, 0.10), (sx, 0.0, 0.19), 0.014, 0.014, segs=8, mat_idx=6)
        _bm_strut(bm, (sx, 0.0, 0.10), (sx, 0.0, 0.19), 0.014, 0.014, segs=8, mat_idx=6)

    m_body = _finish_mesh(f"{name}_body", bm, mlist)
    _make_part(f"{name}_body", m_body, root, (0.0, 0.0, 0.0), coll)

    bm_w = bmesh.new()
    _bm_cyl(bm_w, 0.10, 0.10, 0.056, 0.0, 0.0, 0.0, segs=20, mat_idx=3, rot_y=math.pi * 0.5)
    _bm_cyl(bm_w, 0.054, 0.054, 0.062, 0.0, 0.0, 0.0, segs=14, mat_idx=6, rot_y=math.pi * 0.5)
    _bm_box(bm_w, 0.066, 0.075, 0.016, 0.0, 0.0, 0.0, mat_idx=2)
    m_wheel = _finish_mesh(f"{name}_wheel", bm_w, mlist)

    wheels: list[bpy.types.Object] = []
    for sx in (-0.255, 0.255):
        for wy in (-0.24, 0.0, 0.24):
            wheels.append(_make_part(f"{name}_w_{sx:+.0f}_{wy:+.0f}", m_wheel, root, (sx, wy, 0.10), coll))

    return DeliveryBot(root=root, wheels=wheels, waypoints=waypoints, speed=speed)


# ---------- 5. Refined 2300 London Autonomous Passenger Pod (aerodynamic lofted capsule) ----------

@dataclass
class PassengerPod:
    root: bpy.types.Object
    wheels: list[bpy.types.Object]
    passengers: list[dict]
    waypoints: list[tuple[float, float]]
    speed: float
    seg_lens: list[float] = field(default_factory=list)
    total_len: float = 1.0

    def __post_init__(self):
        self.seg_lens = [
            math.hypot(self.waypoints[i + 1][0] - self.waypoints[i][0], self.waypoints[i + 1][1] - self.waypoints[i][1])
            for i in range(len(self.waypoints) - 1)
        ]
        self.total_len = max(sum(self.seg_lens), 1e-4)


def build_guided_lane_strip(
    name: str,
    waypoints: list[tuple[float, float]],
    rmats: RobotMaterials,
    collection: bpy.types.Collection | None = None,
) -> None:
    """Lay a single subtle narrow flush inlaid bronze-and-stone strip marking the autonomous
    passenger-pod lane on the level shared surface (no railway-like twin tracks or raised kerbs)."""
    coll = collection or get_collection("Robots")
    bm = bmesh.new()
    # Narrow 9 cm flush inlaid bronze guide band (z = 0.0035 m, flush with pale setts & slabs)
    strip_w = 0.085
    for i in range(len(waypoints) - 1):
        p0 = Vector((waypoints[i][0], waypoints[i][1], 0.0))
        p1 = Vector((waypoints[i + 1][0], waypoints[i + 1][1], 0.0))
        d = p1 - p0
        if d.length < 0.1:
            continue
        mid = 0.5 * (p0 + p1)
        ang = math.atan2(d.y, d.x)
        _bm_box(bm, d.length + 0.04, strip_w, 0.004, mid.x, mid.y, 0.0035, mat_idx=0, rot_z=ang)
    me = _finish_mesh(name, bm, [rmats.guide_brass])
    obj = bpy.data.objects.new(name, me)
    link_obj(obj, coll)


def build_passenger_pod(
    name: str,
    rmats: RobotMaterials,
    waypoints: list[tuple[float, float]],
    speed: float = 1.85,
    livery: str = "burgundy",
    seed: int = 100,
    with_passengers: bool = True,
    collection: bpy.types.Collection | None = None,
) -> PassengerPod:
    """Refined 2300 London micro-transit autonomous passenger pod (~2.80 m x 1.40 m x 1.66 m):
    smoothly lofted double-curved aerodynamic lower hull in warm limestone-ceramic & heritage
    burgundy/sage skirt, tapered curved wraparound panoramic glass greenhouse, sleek pebble roof
    canopy with flush sensor dome, interior upholstered lounge benches, seated MakeHuman passengers,
    and 4 spinning transit wheels grounded at Z = 0.0."""
    coll = collection or get_collection("Robots")
    band = rmats.ceramic_burgundy if livery == "burgundy" else rmats.ceramic_sage
    mlist = [
        rmats.ceramic_warm, band, rmats.anodized_dark, rmats.rubber_worn,
        rmats.pod_glass, rmats.fabric_stone, rmats.light_warm, rmats.status_amber, rmats.alloy_brushed,
    ]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = (waypoints[0][0], waypoints[0][1], 0.0)

    bm = bmesh.new()
    # 1. Double-curved smoothly lofted lower transit hull (z = 0.22..0.72, softly tapered nose & tail!)
    hull_st = [
        (-1.40, 0.44, 0.16, 0.0, 0.44, 2.4, 1),   # sleek rounded nose
        (-1.26, 0.64, 0.23, 0.0, 0.46, 2.8, 1),   # front corner curve
        (-0.95, 0.69, 0.25, 0.0, 0.47, 3.0, 0),   # front wheel arch zone
        (0.0,   0.70, 0.26, 0.0, 0.48, 3.0, 0),   # mid cabin hull
        (0.95,  0.69, 0.25, 0.0, 0.47, 3.0, 0),   # rear wheel arch zone
        (1.26,  0.64, 0.23, 0.0, 0.46, 2.8, 1),   # rear corner curve
        (1.40,  0.44, 0.16, 0.0, 0.44, 2.4, 1),   # sleek rounded tail
    ]
    # Split lower skirt into rich heritage burgundy/sage below z = 0.48 and warm limestone ceramic above!
    _bm_loft_y(bm, hull_st, segs=32, z_split_mat=(0.50, 1, 0))

    # Subtle dark lower rocker sill + flush slim front warm-white / rear amber light signatures
    _bm_box(bm, 1.24, 2.42, 0.09, 0.0, 0.0, 0.22, mat_idx=2, bevel=0.025)
    for sy, lmi in ((-1.38, 6), (1.38, 7)):
        _bm_box(bm, 0.56, 0.04, 0.022, 0.0, sy, 0.52, mat_idx=lmi, bevel=0.008)

    # 2. Continuous curved wraparound panoramic glass greenhouse + flush beltline rim!
    glass_st = [
        (0.68, 0.635, 1.18, 0.0, 0.0, 2.8, 2),   # dark anodized window sill gasket
        (0.72, 0.630, 1.17, 0.0, 0.0, 2.8, 4),   # beltline glass base
        (0.96, 0.605, 1.12, 0.0, 0.0, 2.7, 4),   # gentle outward tumblehome bow
        (1.24, 0.568, 1.05, 0.0, 0.0, 2.6, 4),   # upper glass taper
        (1.46, 0.525, 0.96, 0.0, 0.0, 2.5, 4),   # meets roof rail seamlessly!
    ]
    _bm_loft_z(bm, glass_st, segs=36, cap_bottom=False, cap_top=False)

    # Curved flush interior mullions computed directly on the exact glass super-ellipse surface (zero floating pillars!)
    mullion_angles = (
        math.radians(40.0), math.radians(140.0), math.radians(220.0), math.radians(320.0),
        math.radians(18.0), math.radians(162.0), math.radians(198.0), math.radians(342.0),
    )
    for mi_idx, ang in enumerate(mullion_angles):
        rad_m = 0.022 if mi_idx < 4 else 0.013
        pts_m = []
        for (gz, grx, gry, _, _, gexp, _) in glass_st[1:]:
            mx, my = _superellipse_pt(ang, grx * 0.965, gry * 0.965, gexp)
            pts_m.append((mx, my, gz))
        for k in range(len(pts_m) - 1):
            _bm_strut(bm, pts_m[k], pts_m[k + 1], rad_m, rad_m * 0.94, segs=8, mat_idx=2)

    # 3. Sleek low-slung pebble-contoured warm-ceramic roof canopy + flush dark sensor spine
    roof_st = [
        (1.44, 0.530, 0.97, 0.0, 0.0, 2.5, 2),   # dark flush roof window seal
        (1.49, 0.542, 1.00, 0.0, 0.0, 2.5, 0),   # sculpted ceramic roof shoulder
        (1.55, 0.470, 0.88, 0.0, 0.0, 2.3, 0),   # crown dome
        (1.59, 0.330, 0.66, 0.0, 0.0, 2.1, 2),   # flush dark solar/sensor spine
    ]
    _bm_loft_z(bm, roof_st, segs=32, cap_bottom=True, cap_top=True)

    # 4. Warm interior lounge bench seats (facing across cabin, real seated passengers visible through glass!)
    for sy, back_y in ((0.66, 0.86), (-0.66, -0.86)):
        _bm_box(bm, 0.98, 0.42, 0.09, 0.0, sy, 0.64, mat_idx=5, bevel=0.032)
        _bm_box(bm, 0.98, 0.11, 0.40, 0.0, back_y, 0.88, mat_idx=5, bevel=0.032)

    m_pod = _finish_mesh(f"{name}_hull", bm, mlist)
    _make_part(f"{name}_hull", m_pod, root, (0.0, 0.0, 0.0), coll)

    # 4 recessed sculpted transit wheels (tucked cleanly into lower hull silhouette, touching Z=0.0!)
    bm_w = bmesh.new()
    _bm_cyl(bm_w, 0.24, 0.24, 0.125, 0.0, 0.0, 0.0, segs=24, mat_idx=3, rot_y=math.pi * 0.5)
    _bm_cyl(bm_w, 0.155, 0.155, 0.132, 0.0, 0.0, 0.0, segs=18, mat_idx=8, rot_y=math.pi * 0.5)
    _bm_cyl(bm_w, 0.075, 0.075, 0.138, 0.0, 0.0, 0.0, segs=14, mat_idx=2, rot_y=math.pi * 0.5)
    m_w = _finish_mesh(f"{name}_wheel", bm_w, mlist)

    wheels: list[bpy.types.Object] = []
    for sx in (-0.60, 0.60):
        for sy in (-0.90, 0.90):
            wheels.append(_make_part(f"{name}_w_{sx:+.0f}_{sy:+.0f}", m_w, root, (sx, sy, 0.24), coll))

    passengers: list[dict] = []
    if with_passengers:
        p1 = humans.build_human(
            f"{name}_Pass1",
            seed=seed,
            loc=(-0.20, 0.62, 0.26),
            heading=0.0,
            allow_hat=False,
            with_parasol=False,
            carry="phone_r",
            collection=coll,
        )
        p1["arm"].parent = root
        humans.pose_sitting(p1, variant=0, t_sec=0.0, seat_height=0.42)
        passengers.append(p1)

        if seed % 2 == 0:
            p2 = humans.build_human(
                f"{name}_Pass2",
                seed=seed + 17,
                loc=(0.22, -0.62, 0.26),
                heading=math.pi,
                allow_hat=False,
                with_parasol=False,
                carry="coffee_r",
                collection=coll,
            )
            p2["arm"].parent = root
            humans.pose_sitting(p2, variant=1, t_sec=0.0, seat_height=0.42)
            passengers.append(p2)

    return PassengerPod(root=root, wheels=wheels, passengers=passengers, waypoints=waypoints, speed=speed)


# ---------- Per-frame deterministic animation for all 2300 robots & passenger pods ----------

@dataclass
class RoboticsState:
    humanoids: list[HumanoidRobot] = field(default_factory=list)
    heritage_rigs: list[HeritageMaintenanceRig] = field(default_factory=list)
    quadrupeds: list[QuadrupedPorter] = field(default_factory=list)
    delivery_bots: list[DeliveryBot] = field(default_factory=list)
    pods: list[PassengerPod] = field(default_factory=list)


def animate_robotics(
    state: RoboticsState | None,
    scene: bpy.types.Scene,
    frame: int,
    fps: int = 30,
    motion_blur: bool = True,
) -> None:
    """Deterministically animate all robots, heritage conservation rigs, quadrupeds, delivery bots,
    and guided passenger pods for `frame` (supporting arbitrary jumps and 180-deg motion blur)."""
    if state is None:
        return
    t_now = frame / float(fps)
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)

    for hr in state.humanoids:
        if hr.role == "walk_parcel" and len(hr.waypoints) >= 2:
            if motion_blur and hr.root.animation_data:
                hr.root.animation_data_clear()
            for df in df_list:
                f = frame + df
                t = max(0.0, f / float(fps))
                dist = hr.speed * t
                x, y, hdg = _sample_polyline(hr.waypoints, hr.seg_lens, hr.total_len, dist, ping_pong=True)
                hr.root.location = (x, y, 0.0)
                hr.root.rotation_euler = (0.0, 0.0, hdg)
                if motion_blur:
                    hr.root.keyframe_insert(data_path="location", frame=f)
                    hr.root.keyframe_insert(data_path="rotation_euler", frame=f)
            dist_now = hr.speed * t_now
            ph = hr.phase + (dist_now / 0.66) * math.pi
            s, c = math.sin(ph), math.cos(ph)
            hr.torso.location.z = 0.855 + 0.014 * abs(c)
            hr.torso.rotation_euler = (0.035, 0.018 * s, -0.045 * s)
            hr.head.rotation_euler = (-0.02, 0.0, 0.06 * math.sin(0.5 * t_now + hr.phase))
            hr.thigh_l.rotation_euler = (-0.34 * s, 0.0, 0.0)
            hr.shin_l.rotation_euler = (max(0.03, 0.38 * max(0.0, c) + 0.06), 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.34 * s, 0.0, 0.0)
            hr.shin_r.rotation_euler = (max(0.03, 0.38 * max(0.0, -c) + 0.06), 0.0, 0.0)
            hr.arm_l.rotation_euler = (-0.42, 0.0, -0.14)
            hr.forearm_l.rotation_euler = (-1.12, 0.0, 0.0)
            hr.arm_r.rotation_euler = (-0.42, 0.0, 0.14)
            hr.forearm_r.rotation_euler = (-1.12, 0.0, 0.0)
        elif hr.role == "sweep":
            sw = math.sin(1.40 * t_now + hr.phase)
            # Natural relaxed athletic sweeping stance: slight forward lean, knees softly bent, left foot
            # stepped forward, both gloved hands actively guiding the diagonal sweep-vac wand!
            hr.torso.location.z = 0.835
            hr.torso.rotation_euler = (0.11, 0.025 * sw, 0.12 + 0.14 * sw)
            hr.head.rotation_euler = (0.26, 0.0, 0.08 * sw)
            hr.arm_r.rotation_euler = (-0.42, -0.22, 0.06)
            hr.forearm_r.rotation_euler = (-0.95, 0.0, 0.0)
            hr.arm_l.rotation_euler = (-0.52, 0.34, -0.06)
            hr.forearm_l.rotation_euler = (-0.34, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.22, 0.0, 0.0)
            hr.shin_l.rotation_euler = (0.24, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.14, 0.0, 0.0)
            hr.shin_r.rotation_euler = (0.12, 0.0, 0.0)
        else:  # "tend_planter"
            sw = math.sin(0.85 * t_now + hr.phase)
            hr.torso.location.z = 0.785
            hr.torso.rotation_euler = (0.28, 0.025 * sw, 0.08 * sw)
            hr.head.rotation_euler = (0.20, 0.0, -0.06 * sw)
            hr.arm_l.rotation_euler = (-0.78 + 0.08 * sw, 0.0, -0.10)
            hr.forearm_l.rotation_euler = (-0.54, 0.0, 0.0)
            hr.arm_r.rotation_euler = (-0.72 - 0.10 * sw, 0.0, 0.10)
            hr.forearm_r.rotation_euler = (-0.60 + 0.12 * sw, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.32, 0.0, 0.0)
            hr.shin_l.rotation_euler = (0.32, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (-0.22, 0.0, 0.0)
            hr.shin_r.rotation_euler = (0.22, 0.0, 0.0)

    for rig in state.heritage_rigs:
        scan = math.sin(0.55 * t_now + rig.phase)
        fine = math.sin(1.70 * t_now + rig.phase * 1.4)
        rig.turret.rotation_euler = (0.0, 0.0, 0.20 * scan)
        rig.scanner_head.rotation_euler = (0.10 + 0.08 * math.cos(0.45 * t_now + rig.phase), 0.0, -0.10 * scan)
        rig.arm_r_upper.rotation_euler = (0.22 + 0.14 * scan, 0.0, 0.10 + 0.12 * fine)
        rig.arm_r_lower.rotation_euler = (-0.26 - 0.10 * scan, 0.0, -0.08 * fine)
        rig.arm_l_upper.rotation_euler = (0.16 + 0.10 * scan, 0.0, -0.12 - 0.06 * fine)
        rig.arm_l_lower.rotation_euler = (-0.22 - 0.08 * scan, 0.0, 0.08 * fine)

    for qp in state.quadrupeds:
        if motion_blur and qp.root.animation_data:
            qp.root.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            dist = qp.speed * t
            x, y, hdg = _sample_polyline(qp.waypoints, qp.seg_lens, qp.total_len, dist, ping_pong=True)
            qp.root.location = (x, y, 0.0)
            qp.root.rotation_euler = (0.0, 0.0, hdg)
            if motion_blur:
                qp.root.keyframe_insert(data_path="location", frame=f)
                qp.root.keyframe_insert(data_path="rotation_euler", frame=f)
        dist_now = qp.speed * t_now
        ph = qp.phase + (dist_now / 0.56) * math.pi
        qp.body.location.z = 0.555 + 0.012 * abs(math.cos(ph))
        qp.body.rotation_euler = (0.022 * math.sin(ph), 0.022 * math.cos(ph), 0.0)
        for key, p_off in (("fl", 0.0), ("rr", 0.0), ("fr", math.pi), ("rl", math.pi)):
            s = math.sin(ph + p_off)
            c = math.cos(ph + p_off)
            up, lo = qp.legs[key]
            up.rotation_euler = (-0.26 * s - 0.16, 0.0, 0.0)
            lo.rotation_euler = (0.34 + 0.32 * max(0.0, c), 0.0, 0.0)

    for db in state.delivery_bots:
        if motion_blur and db.root.animation_data:
            db.root.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            dist = db.speed * t
            x, y, hdg = _sample_polyline(db.waypoints, db.seg_lens, db.total_len, dist, ping_pong=False)
            db.root.location = (x, y, 0.0)
            db.root.rotation_euler = (0.0, 0.0, hdg)
            if motion_blur:
                db.root.keyframe_insert(data_path="location", frame=f)
                db.root.keyframe_insert(data_path="rotation_euler", frame=f)
        ang = (db.speed * t_now) / 0.10
        for w in db.wheels:
            w.rotation_euler = (-ang, 0.0, 0.0)

    for pod in state.pods:
        if motion_blur and pod.root.animation_data:
            pod.root.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            dist = pod.speed * t
            x, y, hdg = _sample_polyline(pod.waypoints, pod.seg_lens, pod.total_len, dist, ping_pong=False)
            pod.root.location = (x, y, 0.0)
            pod.root.rotation_euler = (0.0, 0.0, hdg)
            if motion_blur:
                pod.root.keyframe_insert(data_path="location", frame=f)
                pod.root.keyframe_insert(data_path="rotation_euler", frame=f)
        ang = (pod.speed * t_now) / 0.24
        for w in pod.wheels:
            w.rotation_euler = (-ang, 0.0, 0.0)
        for pi, p in enumerate(pod.passengers):
            humans.pose_sitting(p, variant=pi, t_sec=t_now, seat_height=0.42)
