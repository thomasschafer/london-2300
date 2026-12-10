"""2300 City of London street robotics and guided autonomous passenger pods (DESIGN.md).

Designed as believable products of a mature, unremarkable everyday robotics industry — muted
matte ceramic/composite shells, soft woven-fabric joint coverings, anodized actuators, realistic
wear and lower road-dust grime, tiny subdued operational status indicators (zero sci-fi neon or
chrome). Built from bevelled procedural meshes with hierarchical rigid parts so per-frame
animation only updates object transforms (minimal Cycles persistent-data sync overhead):

  1. HumanoidServiceRobot — soft-covered ~1.64 m service humanoids (parcel courier, pavement
     sweeper, planter/café tender) with calm walking gait & articulated working arm motion.
  2. HeritageMaintenanceRig — compact stabilised scissor-lift conservation rig with outriggers,
     safety barriers, umbilical hose, and dual-arm Portland stone restoration robot working calmly
     on historic facades.
  3. QuadrupedPorter — ~0.78 m 4-legged cargo porter carrying strapped weatherproof cases with
     synchronized diagonal quadruped walking gait.
  4. DeliveryBot — detailed 6-wheel rocker-bogie kerb-crawling autonomous courier with spinning
     hub-motor wheels, chamfered cargo hatch, sensor bar, and perimeter rub-rail.
  5. PassengerPod — ~2.75 m walking-pace autonomous urban transit pod on guided lanes, with
     curved panoramic glass, interior benches, rotating wheels, and seated MakeHuman passengers.

Local axes for all mobile units: faces -Y forward, +X left, wheels/feet touch Z = 0.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Euler, Vector

from . import humans
from .scene_utils import get_collection, link_obj


# ---------- Industrial product shaders with wear, scuffs & lower road-dust grime ----------

def _worn_ceramic_mat(
    name: str,
    base_rgb: tuple[float, float, float],
    rough_lo: float = 0.36,
    rough_hi: float = 0.58,
    metallic: float = 0.06,
) -> bpy.types.Material:
    """Matte industrial ceramic-composite shell with subtle surface wear, micro-scuffs & dust grime."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_wear = nt.nodes.new("ShaderNodeTexNoise")
    n_wear.inputs["Scale"].default_value = 9.0
    n_wear.inputs["Detail"].default_value = 6.0
    n_wear.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n_wear.inputs["Vector"])

    # Lower height dust/splash grime band (near Z = 0..0.38 m in object space)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    dust_h = nt.nodes.new("ShaderNodeMapRange")
    dust_h.clamp = True
    dust_h.inputs["From Min"].default_value = 0.0
    dust_h.inputs["From Max"].default_value = 0.42
    dust_h.inputs["To Min"].default_value = 0.28
    dust_h.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Z"], dust_h.inputs["Value"])

    # Subtle albedo variation + lower road-dust darkening
    col_var = nt.nodes.new("ShaderNodeMix")
    col_var.data_type = "RGBA"
    col_var.inputs["A"].default_value = (*base_rgb, 1.0)
    col_var.inputs["B"].default_value = (base_rgb[0] * 0.86, base_rgb[1] * 0.85, base_rgb[2] * 0.82, 1.0)
    nt.links.new(n_wear.outputs["Fac"], col_var.inputs["Factor"])

    dust_mix = nt.nodes.new("ShaderNodeMix")
    dust_mix.data_type = "RGBA"
    dust_mix.inputs["B"].default_value = (0.26, 0.24, 0.21, 1.0)
    nt.links.new(dust_h.outputs["Result"], dust_mix.inputs["Factor"])
    nt.links.new(col_var.outputs["Result"], dust_mix.inputs["A"])
    nt.links.new(dust_mix.outputs["Result"], bsdf.inputs["Base Color"])

    mr_r = nt.nodes.new("ShaderNodeMapRange")
    mr_r.clamp = True
    mr_r.inputs["To Min"].default_value = rough_lo
    mr_r.inputs["To Max"].default_value = rough_hi
    nt.links.new(n_wear.outputs["Fac"], mr_r.inputs["Value"])
    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
        bsdf.inputs["Coat Roughness"].default_value = 0.35

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(n_wear.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _fabric_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    """Soft woven-fabric shell / joint bellows covering (warm tactile, zero sci-fi gloss)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.58
        bsdf.inputs["Sheen Roughness"].default_value = 0.48
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 180.0
    n.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.16
    b.inputs["Distance"].default_value = 0.002
    nt.links.new(n.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _metal_mat(name: str, rgb: tuple[float, float, float], rough: float = 0.38, metallic: float = 0.82) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 24.0
    n.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = max(0.15, rough - 0.10)
    mr.inputs["To Max"].default_value = min(0.85, rough + 0.14)
    nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    return m


def _pod_glass_mat(name: str) -> bpy.types.Material:
    """Thin-sheet architectural transit glazing with realistic sky reflection and visible cabin interior."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.04, 0.06, 0.07, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.04
    bsdf.inputs["IOR"].default_value = 1.52
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.02

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.76, 0.82, 0.80, 1.0)

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.0
    mr.inputs["To Min"].default_value = 0.22
    mr.inputs["To Max"].default_value = 0.92
    nt.links.new(lw.outputs["Facing"], mr.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def _emissive_dot_mat(name: str, rgb: tuple[float, float, float], strength: float = 2.2) -> bpy.types.Material:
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
        ceramic_warm=_worn_ceramic_mat("Rob_CeramicWarm", (0.64, 0.61, 0.56), 0.38, 0.56),
        ceramic_sage=_worn_ceramic_mat("Rob_CeramicSage", (0.28, 0.37, 0.31), 0.40, 0.60),
        ceramic_burgundy=_worn_ceramic_mat("Rob_CeramicBurgundy", (0.20, 0.042, 0.052), 0.34, 0.52),
        ceramic_ochre=_worn_ceramic_mat("Rob_CeramicOchre", (0.56, 0.43, 0.20), 0.42, 0.62),
        ceramic_slate=_worn_ceramic_mat("Rob_CeramicSlate", (0.24, 0.27, 0.30), 0.38, 0.56),
        fabric_charcoal=_fabric_mat("Rob_FabricCharcoal", (0.13, 0.14, 0.15)),
        fabric_stone=_fabric_mat("Rob_FabricStone", (0.44, 0.42, 0.38)),
        fabric_olive=_fabric_mat("Rob_FabricOlive", (0.22, 0.27, 0.22)),
        anodized_dark=_metal_mat("Rob_AnodizedDark", (0.11, 0.12, 0.13), rough=0.38, metallic=0.80),
        alloy_brushed=_metal_mat("Rob_AlloyBrushed", (0.46, 0.47, 0.48), rough=0.36, metallic=0.86),
        rubber_worn=_worn_ceramic_mat("Rob_RubberWorn", (0.07, 0.072, 0.075), 0.72, 0.90, metallic=0.0),
        visor_dark=_metal_mat("Rob_VisorDark", (0.02, 0.025, 0.032), rough=0.07, metallic=0.15),
        pod_glass=_pod_glass_mat("Rob_PodGlass"),
        status_amber=_emissive_dot_mat("Rob_StatusAmber", (0.95, 0.58, 0.12), strength=2.4),
        status_teal=_emissive_dot_mat("Rob_StatusTeal", (0.18, 0.72, 0.52), strength=1.8),
        light_warm=_emissive_dot_mat("Rob_LightWarm", (1.0, 0.92, 0.76), strength=2.8),
        guide_brass=_metal_mat("Rob_GuideBrass", (0.42, 0.36, 0.24), rough=0.52, metallic=0.72),
    )


# ---------- Clean bevelled BMesh geometry helpers ----------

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


# ---------- 1. Humanoid Service Robot (~1.64 m tall) ----------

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
    """Build articulated ceramic + soft-fabric humanoid service robot meshes (reused per livery)."""
    # Slots: 0=ceramic_warm, 1=accent_mat, 2=vest_mat, 3=fabric_charcoal, 4=anodized_dark, 5=visor_dark, 6=rubber_worn, 7=status_teal
    mlist = [rmats.ceramic_warm, accent_mat, vest_mat, rmats.fabric_charcoal, rmats.anodized_dark, rmats.visor_dark, rmats.rubber_worn, rmats.status_teal]

    # Pelvis + upper torso (origin at hip level z=0.86): soft woven textile body over rounded matte-ceramic plates
    bm_t = bmesh.new()
    _bm_box(bm_t, 0.30, 0.19, 0.15, 0.0, 0.0, 0.02, mat_idx=2, bevel=0.055)
    _bm_cyl(bm_t, 0.115, 0.135, 0.18, 0.0, 0.0, 0.15, segs=18, mat_idx=3)
    # Tailored soft-fabric torso shell + warm-ceramic sternum/collar plate & dorsal pack
    _bm_box(bm_t, 0.37, 0.23, 0.36, 0.0, 0.0, 0.38, mat_idx=2, bevel=0.075)
    _bm_box(bm_t, 0.26, 0.06, 0.22, 0.0, -0.105, 0.40, mat_idx=0, bevel=0.032)
    _bm_box(bm_t, 0.24, 0.09, 0.25, 0.0, 0.115, 0.38, mat_idx=0, bevel=0.035)
    # Muted municipal shoulder yoke stripe + tiny teal status dot
    _bm_box(bm_t, 0.375, 0.235, 0.052, 0.0, 0.0, 0.49, mat_idx=1, bevel=0.018)
    _bm_box(bm_t, 0.024, 0.008, 0.010, 0.08, -0.136, 0.45, mat_idx=7)
    for sx in (-0.20, 0.20):
        _bm_cyl(bm_t, 0.052, 0.052, 0.06, sx, 0.0, 0.48, segs=14, mat_idx=3, rot_y=math.pi * 0.5)
    m_torso = _finish_mesh("Proto_HumRob_Torso", bm_t, mlist)

    # Head (friendly, calm matte-ceramic rounded form + curved dark recessed optical visor, zero creepy face!)
    bm_h = bmesh.new()
    _bm_cyl(bm_h, 0.048, 0.042, 0.085, 0.0, 0.0, 0.035, segs=14, mat_idx=3)
    _bm_box(bm_h, 0.158, 0.190, 0.198, 0.0, -0.008, 0.165, mat_idx=0, bevel=0.062)
    _bm_box(bm_h, 0.134, 0.045, 0.068, 0.0, -0.090, 0.172, mat_idx=5, bevel=0.020)
    _bm_box(bm_h, 0.016, 0.008, 0.006, 0.0, -0.114, 0.212, mat_idx=7)
    m_head = _finish_mesh("Proto_HumRob_Head", bm_h, mlist)

    # Upper arm (soft textile sleeve over rounded ceramic shoulder cap)
    bm_ua = bmesh.new()
    _bm_cyl(bm_ua, 0.054, 0.045, 0.27, 0.0, 0.0, -0.135, segs=16, mat_idx=2)
    _bm_cyl(bm_ua, 0.056, 0.050, 0.11, 0.0, 0.0, -0.08, segs=16, mat_idx=0)
    _bm_cyl(bm_ua, 0.040, 0.040, 0.054, 0.0, 0.0, -0.27, segs=12, mat_idx=3, rot_y=math.pi * 0.5)
    m_uarm = _finish_mesh("Proto_HumRob_UpperArm", bm_ua, mlist)

    # Forearm + soft 3-fingered utility gripper
    bm_fa = bmesh.new()
    _bm_cyl(bm_fa, 0.043, 0.033, 0.25, 0.0, 0.0, -0.125, segs=14, mat_idx=0)
    _bm_box(bm_fa, 0.052, 0.064, 0.075, 0.0, -0.008, -0.27, mat_idx=4, bevel=0.014)
    for fx in (-0.018, 0.018):
        _bm_box(bm_fa, 0.014, 0.018, 0.055, fx, -0.022, -0.325, mat_idx=6, bevel=0.004)
    m_farm = _finish_mesh("Proto_HumRob_Forearm", bm_fa, mlist)

    # Thigh (soft woven fabric leg cover + matte-ceramic knee guard)
    bm_th = bmesh.new()
    _bm_cyl(bm_th, 0.078, 0.062, 0.40, 0.0, 0.0, -0.20, segs=16, mat_idx=3)
    _bm_box(bm_th, 0.125, 0.135, 0.24, 0.0, -0.01, -0.21, mat_idx=0, bevel=0.045)
    _bm_cyl(bm_th, 0.050, 0.050, 0.085, 0.0, 0.0, -0.41, segs=14, mat_idx=4, rot_y=math.pi * 0.5)
    m_thigh = _finish_mesh("Proto_HumRob_Thigh", bm_th, mlist)

    # Shin + articulated foot pad (sole at z = -0.45 = Z=0.0!)
    bm_sh = bmesh.new()
    _bm_cyl(bm_sh, 0.058, 0.044, 0.38, 0.0, 0.0, -0.19, segs=14, mat_idx=3)
    _bm_box(bm_sh, 0.098, 0.105, 0.26, 0.0, -0.012, -0.19, mat_idx=0, bevel=0.032)
    _bm_box(bm_sh, 0.098, 0.22, 0.055, 0.0, -0.042, -0.415, mat_idx=4, bevel=0.016)
    _bm_box(bm_sh, 0.104, 0.23, 0.022, 0.0, -0.042, -0.439, mat_idx=6, bevel=0.005)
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
    vest = rmats.fabric_olive if livery == "sage" else rmats.fabric_stone
    meshes = _build_humanoid_meshes(rmats, accent, vest)

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, heading)

    torso = _make_part(f"{name}_torso", meshes["torso"], root, (0.0, 0.0, 0.86), coll)
    head = _make_part(f"{name}_head", meshes["head"], torso, (0.0, 0.0, 0.56), coll)
    arm_l = _make_part(f"{name}_armL", meshes["uarm"], torso, (0.21, 0.0, 0.48), coll)
    forearm_l = _make_part(f"{name}_farmL", meshes["farm"], arm_l, (0.0, 0.0, -0.27), coll)
    arm_r = _make_part(f"{name}_armR", meshes["uarm"], torso, (-0.21, 0.0, 0.48), coll)
    forearm_r = _make_part(f"{name}_farmR", meshes["farm"], arm_r, (0.0, 0.0, -0.27), coll)
    thigh_l = _make_part(f"{name}_thighL", meshes["thigh"], torso, (0.095, 0.0, 0.0), coll)
    shin_l = _make_part(f"{name}_shinL", meshes["shin"], thigh_l, (0.0, 0.0, -0.41), coll)
    thigh_r = _make_part(f"{name}_thighR", meshes["thigh"], torso, (-0.095, 0.0, 0.0), coll)
    shin_r = _make_part(f"{name}_shinR", meshes["shin"], thigh_r, (0.0, 0.0, -0.41), coll)

    # Role-specific carried tool / parcel
    if role == "walk_parcel":
        bm_p = bmesh.new()
        _bm_box(bm_p, 0.34, 0.25, 0.22, 0.0, -0.32, 0.22, mat_idx=0, bevel=0.012)
        _bm_box(bm_p, 0.35, 0.26, 0.03, 0.0, -0.32, 0.32, mat_idx=1, bevel=0.005)
        m_p = _finish_mesh(f"{name}_parcel", bm_p, [rmats.ceramic_ochre, rmats.anodized_dark])
        _make_part(f"{name}_parcel", m_p, torso, (0.0, 0.0, 0.0), coll)
    elif role == "sweep":
        # Quiet 2300 rotary brush/suction street sweeper wand mounted cleanly to torso in front of the
        # robot so the brush head rests FLAT on the pavement (Z = 0.025 m) and sweeps smoothly!
        bm_s = bmesh.new()
        _bm_strut(bm_s, (-0.17, -0.34, 0.24), (-0.06, -0.68, -0.81), 0.014, 0.013, segs=10, mat_idx=0)
        _bm_box(bm_s, 0.38, 0.15, 0.068, -0.06, -0.69, -0.80, mat_idx=1, bevel=0.018)
        _bm_box(bm_s, 0.36, 0.12, 0.036, -0.06, -0.69, -0.835, mat_idx=2, bevel=0.008)
        m_s = _finish_mesh(f"{name}_sweeper", bm_s, [rmats.alloy_brushed, accent, rmats.rubber_worn])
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
    """Compact wheeled conservation scissor-lift platform + dual-arm Portland stone restoration robot
    working directly alongside a listed stone facade (faces -Y toward the wall!)."""
    coll = collection or get_collection("Robots")
    mlist = [rmats.ceramic_ochre, rmats.ceramic_warm, rmats.anodized_dark, rmats.alloy_brushed, rmats.rubber_worn, rmats.visor_dark, rmats.status_amber]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, heading)

    # 1. Grounded wheeled chassis, 4 deployed outrigger jacks, scissor-lift pantograph, safety-railed work deck & pavement work barrier
    bm_rig = bmesh.new()
    # Compact electric base chassis (1.45 m x 1.05 m x 0.34 m, bottom clearance 0.14 m)
    _bm_box(bm_rig, 1.42, 1.02, 0.32, 0.0, 0.0, 0.30, mat_idx=0, bevel=0.025)
    _bm_box(bm_rig, 1.36, 0.96, 0.06, 0.0, 0.0, 0.48, mat_idx=2, bevel=0.01)
    # 4 heavy rubber wheels grounded at Z = 0.0 (radius 0.17 m)
    for wx in (-0.54, 0.54):
        for wy in (-0.52, 0.52):
            _bm_cyl(bm_rig, 0.17, 0.17, 0.11, wx, wy, 0.17, segs=16, mat_idx=4, rot_x=math.pi * 0.5)
            _bm_cyl(bm_rig, 0.08, 0.08, 0.12, wx, wy, 0.17, segs=12, mat_idx=3, rot_x=math.pi * 0.5)
    # 4 deployed outrigger levelling pads touching Z = 0.0
    for ox in (-0.82, 0.82):
        for oy in (-0.62, 0.62):
            _bm_strut(bm_rig, (ox * 0.72, oy * 0.72, 0.26), (ox, oy, 0.14), 0.024, 0.022, segs=8, mat_idx=2)
            _bm_cyl(bm_rig, 0.022, 0.022, 0.14, ox, oy, 0.09, segs=10, mat_idx=3)
            _bm_cyl(bm_rig, 0.095, 0.085, 0.028, ox, oy, 0.014, segs=12, mat_idx=4)

    # 3-stage X-scissor lift linkage rising cleanly from z=0.48 to z=deck_height
    n_stages = 3
    z0 = 0.48
    dz = (deck_height - z0) / n_stages
    for st in range(n_stages):
        za = z0 + st * dz
        zb = za + dz
        for sy in (-0.36, 0.36):
            _bm_strut(bm_rig, (-0.56, sy, za), (0.56, sy, zb), 0.022, 0.022, segs=6, mat_idx=2)
            _bm_strut(bm_rig, (0.56, sy, za), (-0.56, sy, zb), 0.022, 0.022, segs=6, mat_idx=2)
        # Cross tie bars at mid-pin
        _bm_strut(bm_rig, (0.0, -0.38, 0.5 * (za + zb)), (0.0, 0.38, 0.5 * (za + zb)), 0.018, 0.018, segs=6, mat_idx=3)

    # Elevated work deck + brushed-alloy low conservation safety rails + tool/lime-mortar cabinet
    _bm_box(bm_rig, 1.56, 1.10, 0.09, 0.0, 0.0, deck_height + 0.045, mat_idx=2, bevel=0.012)
    _bm_box(bm_rig, 1.52, 1.06, 0.04, 0.0, 0.0, deck_height + 0.10, mat_idx=0, bevel=0.008)
    rail_z = deck_height + 0.88
    for rx in (-0.74, 0.74):
        for ry in (-0.50, 0.50):
            _bm_cyl(bm_rig, 0.016, 0.016, 0.82, rx, ry, deck_height + 0.48, segs=8, mat_idx=3)
    for rz in (deck_height + 0.48, rail_z):
        _bm_strut(bm_rig, (-0.74, 0.50, rz), (0.74, 0.50, rz), 0.014, 0.014, segs=6, mat_idx=3)
        _bm_strut(bm_rig, (-0.74, -0.50, rz), (-0.74, 0.50, rz), 0.014, 0.014, segs=6, mat_idx=3)
        _bm_strut(bm_rig, (0.74, -0.50, rz), (0.74, 0.50, rz), 0.014, 0.014, segs=6, mat_idx=3)
    # Tool / HEPA dust-extraction box on deck right side
    _bm_box(bm_rig, 0.36, 0.42, 0.44, 0.46, 0.16, deck_height + 0.32, mat_idx=1, bevel=0.02)
    # Small muted amber safety beacon on rear corner post
    _bm_cyl(bm_rig, 0.028, 0.024, 0.055, 0.74, 0.50, rail_z + 0.04, segs=10, mat_idx=6)

    # Flexible black power/suction umbilical hose running from base chassis up to the work deck
    umb_pts = [
        (0.55, 0.40, 0.46),
        (0.66, 0.44, 0.46 + 0.32 * (deck_height - 0.46)),
        (0.58, 0.42, 0.46 + 0.66 * (deck_height - 0.46)),
        (0.52, 0.36, deck_height + 0.12),
    ]
    for ui in range(len(umb_pts) - 1):
        _bm_strut(bm_rig, umb_pts[ui], umb_pts[ui + 1], 0.018, 0.018, segs=8, mat_idx=4)

    # Low folding pavement heritage-conservation barriers around base (+Y public side)
    for bx in (-0.95, 0.95):
        _bm_box(bm_rig, 0.04, 0.04, 0.72, bx, 0.95, 0.36, mat_idx=2)
        _bm_box(bm_rig, 0.18, 0.24, 0.03, bx, 0.95, 0.015, mat_idx=4)
    _bm_box(bm_rig, 1.92, 0.025, 0.12, 0.0, 0.95, 0.62, mat_idx=0, bevel=0.005)
    _bm_box(bm_rig, 1.92, 0.025, 0.06, 0.0, 0.95, 0.34, mat_idx=1, bevel=0.004)

    m_rig = _finish_mesh(f"{name}_rig", bm_rig, mlist)
    _make_part(f"{name}_rig", m_rig, root, (0.0, 0.0, 0.0), coll)

    # 2. Mounted dual-arm heritage stone-conservation robot on deck (-Y faces the Portland stone facade!)
    bm_tur = bmesh.new()
    _bm_cyl(bm_tur, 0.20, 0.16, 0.22, 0.0, 0.0, 0.11, segs=16, mat_idx=2)
    _bm_box(bm_tur, 0.34, 0.28, 0.44, 0.0, 0.02, 0.42, mat_idx=1, bevel=0.04)
    _bm_box(bm_tur, 0.35, 0.29, 0.07, 0.0, 0.02, 0.54, mat_idx=0, bevel=0.012)
    m_tur = _finish_mesh(f"{name}_turret", bm_tur, mlist)
    turret = _make_part(f"{name}_turret", m_tur, root, (-0.12, -0.14, deck_height + 0.12), coll)

    # Optical lidar/photogrammetry scanner head
    bm_sc = bmesh.new()
    _bm_cyl(bm_sc, 0.038, 0.035, 0.12, 0.0, 0.0, 0.06, segs=12, mat_idx=2)
    _bm_box(bm_sc, 0.18, 0.14, 0.11, 0.0, -0.02, 0.16, mat_idx=1, bevel=0.025)
    _bm_box(bm_sc, 0.15, 0.04, 0.055, 0.0, -0.085, 0.16, mat_idx=5, bevel=0.01)
    m_sc = _finish_mesh(f"{name}_scanner", bm_sc, mlist)
    scanner_head = _make_part(f"{name}_scanner", m_sc, turret, (0.0, -0.02, 0.64), coll)

    # Articulated conservation arms (reach forward along -Y toward the stone!)
    bm_au = bmesh.new()
    _bm_cyl(bm_au, 0.045, 0.045, 0.08, 0.0, 0.0, 0.0, segs=14, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_box(bm_au, 0.072, 0.44, 0.072, 0.0, -0.22, 0.0, mat_idx=1, bevel=0.016)
    m_au = _finish_mesh(f"{name}_armU", bm_au, mlist)

    # Left lower arm: soft micro-vacuum extraction shroud
    bm_al = bmesh.new()
    _bm_cyl(bm_al, 0.038, 0.038, 0.07, 0.0, 0.0, 0.0, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_box(bm_al, 0.058, 0.42, 0.058, 0.0, -0.21, 0.0, mat_idx=0, bevel=0.014)
    _bm_cyl(bm_al, 0.058, 0.028, 0.12, 0.0, -0.46, 0.0, segs=14, mat_idx=4, rot_x=math.pi * 0.5)
    m_al = _finish_mesh(f"{name}_armL_vac", bm_al, mlist)

    # Right lower arm: precision micro-laser / stone-conservation applicator nozzle
    bm_ar = bmesh.new()
    _bm_cyl(bm_ar, 0.038, 0.038, 0.07, 0.0, 0.0, 0.0, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_box(bm_ar, 0.058, 0.42, 0.058, 0.0, -0.21, 0.0, mat_idx=0, bevel=0.014)
    _bm_cyl(bm_ar, 0.026, 0.012, 0.14, 0.0, -0.47, 0.0, segs=12, mat_idx=3, rot_x=math.pi * 0.5)
    m_ar = _finish_mesh(f"{name}_armR_noz", bm_ar, mlist)

    arm_l_u = _make_part(f"{name}_armLU", m_au, turret, (0.21, -0.02, 0.50), coll)
    arm_l_l = _make_part(f"{name}_armLL", m_al, arm_l_u, (0.0, -0.43, 0.0), coll)
    arm_r_u = _make_part(f"{name}_armRU", m_au, turret, (-0.21, -0.02, 0.50), coll)
    arm_r_l = _make_part(f"{name}_armRL", m_ar, arm_r_u, (0.0, -0.43, 0.0), coll)

    return HeritageMaintenanceRig(
        root=root, turret=turret,
        arm_l_upper=arm_l_u, arm_l_lower=arm_l_l,
        arm_r_upper=arm_r_u, arm_r_lower=arm_r_l,
        scanner_head=scanner_head, phase=phase,
    )


# ---------- 3. Quadruped Porter (~0.78 m shoulder height, 4 articulated legs + cargo pack) ----------

@dataclass
class QuadrupedPorter:
    root: bpy.types.Object
    body: bpy.types.Object
    legs: dict[str, tuple[bpy.types.Object, bpy.types.Object]]  # "fl", "fr", "rl", "rr" -> (upper, lower)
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
    coll = collection or get_collection("Robots")
    shell = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    mlist = [shell, rmats.ceramic_warm, rmats.anodized_dark, rmats.rubber_worn, rmats.visor_dark, rmats.status_amber, rmats.fabric_charcoal]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = (waypoints[0][0], waypoints[0][1], 0.0)

    # Sculpted industrial spine chassis (length 0.92 m, width 0.34 m, hip height z = 0.56 m)
    bm_b = bmesh.new()
    _bm_box(bm_b, 0.30, 0.86, 0.16, 0.0, 0.0, 0.0, mat_idx=0, bevel=0.042)
    _bm_box(bm_b, 0.24, 0.82, 0.05, 0.0, 0.0, -0.075, mat_idx=2, bevel=0.015)
    # Recessed front stereo-camera & LiDAR nose (-Y forward) + tiny amber indicator
    _bm_box(bm_b, 0.20, 0.08, 0.10, 0.0, -0.43, 0.01, mat_idx=4, bevel=0.022)
    _bm_box(bm_b, 0.032, 0.01, 0.012, 0.0, -0.472, 0.055, mat_idx=5)
    # Top modular cargo rack + 2 strapped weatherproof porter cases
    _bm_box(bm_b, 0.34, 0.64, 0.028, 0.0, 0.04, 0.098, mat_idx=2, bevel=0.008)
    _bm_box(bm_b, 0.34, 0.32, 0.20, 0.0, -0.10, 0.21, mat_idx=1, bevel=0.02)
    _bm_box(bm_b, 0.32, 0.24, 0.16, 0.0, 0.20, 0.19, mat_idx=6, bevel=0.02)
    # Cargo straps
    for sy in (-0.16, -0.04, 0.20):
        _bm_box(bm_b, 0.355, 0.028, 0.21, 0.0, sy, 0.20, mat_idx=2)
    # 4 shoulder actuator housings
    for sx in (-0.175, 0.175):
        for sy in (-0.31, 0.31):
            _bm_cyl(bm_b, 0.058, 0.058, 0.065, sx, sy, -0.01, segs=14, mat_idx=2, rot_y=math.pi * 0.5)
    m_body = _finish_mesh(f"{name}_body", bm_b, mlist)
    body = _make_part(f"{name}_body", m_body, root, (0.0, 0.0, 0.56), coll)

    # Upper leg (length 0.28 m) & lower leg + rubber hoof (length 0.31 m -> standing height ~0.56 m!)
    bm_ul = bmesh.new()
    _bm_box(bm_ul, 0.048, 0.072, 0.28, 0.0, 0.0, -0.14, mat_idx=0, bevel=0.014)
    _bm_cyl(bm_ul, 0.036, 0.036, 0.062, 0.0, 0.0, -0.28, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
    m_ul = _finish_mesh(f"{name}_legU", bm_ul, mlist)

    bm_ll = bmesh.new()
    _bm_cyl(bm_ll, 0.026, 0.018, 0.28, 0.0, 0.0, -0.14, segs=10, mat_idx=2)
    _bm_cyl(bm_ll, 0.032, 0.032, 0.045, 0.0, 0.0, -0.295, segs=12, mat_idx=3)  # worn rubber hoof
    m_ll = _finish_mesh(f"{name}_legL", bm_ll, mlist)

    legs: dict[str, tuple[bpy.types.Object, bpy.types.Object]] = {}
    for key, sx, sy in (("fl", 0.205, -0.31), ("fr", -0.205, -0.31), ("rl", 0.205, 0.31), ("rr", -0.205, 0.31)):
        up = _make_part(f"{name}_{key}_u", m_ul, body, (sx, sy, -0.01), coll)
        lo = _make_part(f"{name}_{key}_l", m_ll, up, (0.0, 0.0, -0.28), coll)
        legs[key] = (up, lo)

    return QuadrupedPorter(root=root, body=body, legs=legs, waypoints=waypoints, speed=speed, phase=phase)


# ---------- 4. Upgraded 6-Wheel Rocker-Bogie Delivery Bot ----------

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
    """Detailed 2300 kerb-crawling 6-wheel rocker-bogie courier with rotating wheels, sculpted lid,
    perimeter rubber bumper, recessed optical sensor bar, and subtle operator livery stripe."""
    coll = collection or get_collection("Robots")
    stripe = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    mlist = [rmats.ceramic_warm, stripe, rmats.anodized_dark, rmats.rubber_worn, rmats.visor_dark, rmats.status_amber, rmats.alloy_brushed]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = (waypoints[0][0], waypoints[0][1], 0.0)

    bm = bmesh.new()
    # Lower articulated chassis & perimeter rubber rub-rail bumper
    _bm_box(bm, 0.44, 0.74, 0.11, 0.0, 0.0, 0.18, mat_idx=2, bevel=0.022)
    _bm_box(bm, 0.48, 0.78, 0.052, 0.0, 0.0, 0.20, mat_idx=3, bevel=0.018)
    # Sculpted bevelled upper composite cargo shell + recessed split hatch seam + muted livery band
    _bm_box(bm, 0.46, 0.72, 0.29, 0.0, 0.01, 0.37, mat_idx=0, bevel=0.055)
    _bm_box(bm, 0.47, 0.66, 0.045, 0.0, 0.01, 0.34, mat_idx=1, bevel=0.010)
    _bm_box(bm, 0.41, 0.62, 0.018, 0.0, 0.01, 0.51, mat_idx=2, bevel=0.005)
    # Recessed front optical visor bar (-Y) + low-profile roof LiDAR puck + tiny amber yield light
    _bm_box(bm, 0.36, 0.06, 0.075, 0.0, -0.345, 0.34, mat_idx=4, bevel=0.018)
    _bm_cyl(bm, 0.042, 0.036, 0.042, 0.0, -0.22, 0.535, segs=14, mat_idx=2)
    _bm_box(bm, 0.036, 0.01, 0.010, 0.0, -0.376, 0.41, mat_idx=5)
    # Rocker-bogie suspension struts on both sides
    for sx in (-0.23, 0.23):
        _bm_strut(bm, (sx, -0.24, 0.10), (sx, 0.0, 0.19), 0.014, 0.014, segs=8, mat_idx=6)
        _bm_strut(bm, (sx, 0.24, 0.10), (sx, 0.0, 0.19), 0.014, 0.014, segs=8, mat_idx=6)
        _bm_strut(bm, (sx, 0.0, 0.10), (sx, 0.0, 0.19), 0.014, 0.014, segs=8, mat_idx=6)

    m_body = _finish_mesh(f"{name}_body", bm, mlist)
    _make_part(f"{name}_body", m_body, root, (0.0, 0.0, 0.0), coll)

    # Shared wheel mesh (radius 0.10 m, width 0.058 m -> bottom sits at Z=0.0 when placed at z=0.10!)
    bm_w = bmesh.new()
    _bm_cyl(bm_w, 0.10, 0.10, 0.056, 0.0, 0.0, 0.0, segs=18, mat_idx=3, rot_y=math.pi * 0.5)
    _bm_cyl(bm_w, 0.052, 0.052, 0.062, 0.0, 0.0, 0.0, segs=12, mat_idx=6, rot_y=math.pi * 0.5)
    _bm_box(bm_w, 0.066, 0.075, 0.016, 0.0, 0.0, 0.0, mat_idx=2)
    m_wheel = _finish_mesh(f"{name}_wheel", bm_w, mlist)

    wheels: list[bpy.types.Object] = []
    for sx in (-0.255, 0.255):
        for wy in (-0.24, 0.0, 0.24):
            wheels.append(_make_part(f"{name}_w_{sx:+.0f}_{wy:+.0f}", m_wheel, root, (sx, wy, 0.10), coll))

    return DeliveryBot(root=root, wheels=wheels, waypoints=waypoints, speed=speed)


# ---------- 5. Small Autonomous Passenger Pod on Guided Lanes ----------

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
    """Lay subtle flush inlaid bronze/stone magnetic guide rails along a passenger-pod lane (z=0.005 m)."""
    coll = collection or get_collection("Robots")
    bm = bmesh.new()
    half_gauge = 0.54
    strip_w = 0.042
    for i in range(len(waypoints) - 1):
        p0 = Vector((waypoints[i][0], waypoints[i][1], 0.0))
        p1 = Vector((waypoints[i + 1][0], waypoints[i + 1][1], 0.0))
        d = p1 - p0
        if d.length < 0.1:
            continue
        tang = d.normalized()
        perp = Vector((-tang.y, tang.x, 0.0))
        mid = 0.5 * (p0 + p1)
        ang = math.atan2(d.y, d.x)
        for sign in (-1.0, 1.0):
            c = mid + perp * (sign * half_gauge)
            _bm_box(bm, d.length, strip_w, 0.008, c.x, c.y, 0.004, mat_idx=0, rot_z=ang)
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
    """Walking-pace 2300 London autonomous passenger pod (~2.72 m x 1.38 m x 1.66 m):
    sculpted stone-grey & heritage-burgundy/sage lower hull, curved dark-mullioned panoramic glass
    cabin, roof LiDAR fairing, interior benches with real seated MakeHuman passengers, and 4
    rotating wheels sitting cleanly on the granite setts."""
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
    # Lower structural sill & dark underbody chassis (ground clearance 0.18 m, interior floor z=0.28 m)
    _bm_box(bm, 1.34, 2.58, 0.14, 0.0, 0.0, 0.23, mat_idx=2, bevel=0.03)
    # Sculpted rounded lower composite bodywork (warm stone-grey + richer heritage London transit band)
    _bm_box(bm, 1.38, 2.70, 0.44, 0.0, 0.0, 0.48, mat_idx=0, bevel=0.11)
    _bm_box(bm, 1.40, 2.64, 0.19, 0.0, 0.0, 0.54, mat_idx=1, bevel=0.04)
    # Front & rear subtle bumper rails + flush warm-white running lights & amber corner markers
    for sy in (-1.34, 1.34):
        _bm_box(bm, 1.12, 0.06, 0.09, 0.0, sy, 0.28, mat_idx=3, bevel=0.02)
        _bm_box(bm, 0.72, 0.025, 0.026, 0.0, sy * 1.015, 0.56, mat_idx=6 if sy < 0 else 7, bevel=0.006)
    # Corner panoramic window mullions (4 slim tapered dark-anodized A/B pillars)
    for sx in (-0.60, 0.60):
        for sy in (-1.10, 1.10):
            _bm_strut(bm, (sx, sy, 0.68), (sx * 0.92, sy * 0.92, 1.54), 0.036, 0.030, segs=8, mat_idx=2)
    # Side sliding-door frame mullions
    for sx in (-0.61, 0.61):
        for sy in (-0.42, 0.42):
            _bm_strut(bm, (sx, sy, 0.68), (sx * 0.93, sy, 1.54), 0.018, 0.016, segs=6, mat_idx=2)
    # Sculpted roof canopy + dark perimeter roof rail + low-profile sensor/solar fairing
    _bm_box(bm, 1.24, 2.28, 0.12, 0.0, 0.0, 1.56, mat_idx=0, bevel=0.05)
    _bm_box(bm, 1.18, 2.16, 0.04, 0.0, 0.0, 1.51, mat_idx=2, bevel=0.015)
    _bm_box(bm, 0.96, 1.65, 0.055, 0.0, 0.0, 1.63, mat_idx=2, bevel=0.022)
    _bm_cyl(bm, 0.055, 0.048, 0.055, 0.0, -0.78, 1.66, segs=14, mat_idx=2)
    # Seamless tucked architectural glazing panels sitting cleanly inside the mullions & roof rail
    _bm_box(bm, 1.06, 0.018, 0.82, 0.0, -1.04, 1.10, mat_idx=4, rot_x=math.radians(-6.0))
    _bm_box(bm, 1.06, 0.018, 0.82, 0.0, 1.04, 1.10, mat_idx=4, rot_x=math.radians(6.0))
    _bm_box(bm, 0.018, 2.02, 0.81, -0.57, 0.0, 1.10, mat_idx=4, rot_y=math.radians(-3.5))
    _bm_box(bm, 0.018, 2.02, 0.81, 0.57, 0.0, 1.10, mat_idx=4, rot_y=math.radians(3.5))
    # Interior warm upholstered facing bench seats (rear seat facing -Y forward at y=+0.66, front seat at y=-0.66)
    _bm_box(bm, 1.06, 0.46, 0.09, 0.0, 0.66, 0.64, mat_idx=5, bevel=0.025)
    _bm_box(bm, 1.06, 0.11, 0.46, 0.0, 0.88, 0.90, mat_idx=5, bevel=0.025)
    _bm_box(bm, 1.06, 0.46, 0.09, 0.0, -0.66, 0.64, mat_idx=5, bevel=0.025)
    _bm_box(bm, 1.06, 0.11, 0.46, 0.0, -0.88, 0.90, mat_idx=5, bevel=0.025)

    m_pod = _finish_mesh(f"{name}_hull", bm, mlist)
    _make_part(f"{name}_hull", m_pod, root, (0.0, 0.0, 0.0), coll)

    # 4 recessed rubber transit wheels (radius 0.24 m -> centre z=0.24 touches Z=0.0!)
    bm_w = bmesh.new()
    _bm_cyl(bm_w, 0.24, 0.24, 0.13, 0.0, 0.0, 0.0, segs=22, mat_idx=3, rot_y=math.pi * 0.5)
    _bm_cyl(bm_w, 0.145, 0.145, 0.14, 0.0, 0.0, 0.0, segs=16, mat_idx=8, rot_y=math.pi * 0.5)
    _bm_box(bm_w, 0.146, 0.20, 0.032, 0.0, 0.0, 0.0, mat_idx=2)
    m_w = _finish_mesh(f"{name}_wheel", bm_w, mlist)

    wheels: list[bpy.types.Object] = []
    for sx in (-0.64, 0.64):
        for sy in (-0.90, 0.90):
            wheels.append(_make_part(f"{name}_w_{sx:+.0f}_{sy:+.0f}", m_w, root, (sx, sy, 0.24), coll))

    # Seat 1-2 real MakeHuman passengers inside the glass cabin!
    passengers: list[dict] = []
    if with_passengers:
        p1 = humans.build_human(
            f"{name}_Pass1",
            seed=seed,
            loc=(-0.22, 0.62, 0.26),
            heading=0.0,  # facing -Y forward inside pod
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
                loc=(0.24, -0.62, 0.26),
                heading=math.pi,  # facing +Y across cabin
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

    # 1. Humanoid service robots (calm smooth walking gait, street sweeping, or planter tending)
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
            ph = hr.phase + (dist_now / 0.64) * math.pi
            s, c = math.sin(ph), math.cos(ph)
            hr.torso.location.z = 0.855 + 0.014 * abs(c)
            hr.torso.rotation_euler = (0.04, 0.02 * s, -0.05 * s)
            hr.head.rotation_euler = (-0.03, 0.0, 0.06 * math.sin(0.5 * t_now + hr.phase))
            # Smooth bipedal knee-flex walking stride
            hr.thigh_l.rotation_euler = (-0.36 * s, 0.0, 0.0)
            hr.shin_l.rotation_euler = (max(0.04, 0.42 * max(0.0, c) + 0.08), 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.36 * s, 0.0, 0.0)
            hr.shin_r.rotation_euler = (max(0.04, 0.42 * max(0.0, -c) + 0.08), 0.0, 0.0)
            # Holding courier parcel steadily in front of torso
            hr.arm_l.rotation_euler = (-0.42, 0.0, -0.14)
            hr.forearm_l.rotation_euler = (-1.15, 0.0, 0.0)
            hr.arm_r.rotation_euler = (-0.42, 0.0, 0.14)
            hr.forearm_r.rotation_euler = (-1.15, 0.0, 0.0)
        elif hr.role == "sweep":
            sw = math.sin(1.45 * t_now + hr.phase)
            hr.torso.location.z = 0.855
            hr.torso.rotation_euler = (0.06, 0.02 * sw, 0.16 * sw)
            hr.head.rotation_euler = (0.28, 0.0, 0.10 * sw)
            hr.arm_r.rotation_euler = (-0.52, 0.0, 0.12)
            hr.forearm_r.rotation_euler = (-0.58, 0.0, 0.0)
            hr.arm_l.rotation_euler = (-0.36, 0.0, -0.18)
            hr.forearm_l.rotation_euler = (-0.64, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.10, 0.0, 0.0)
            hr.shin_l.rotation_euler = (0.10, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.08, 0.0, 0.0)
            hr.shin_r.rotation_euler = (0.04, 0.0, 0.0)
        else:  # "tend_planter"
            sw = math.sin(0.85 * t_now + hr.phase)
            hr.torso.location.z = 0.78
            hr.torso.rotation_euler = (0.30, 0.03 * sw, 0.08 * sw)
            hr.head.rotation_euler = (0.22, 0.0, -0.06 * sw)
            hr.arm_l.rotation_euler = (-0.82 + 0.08 * sw, 0.0, -0.12)
            hr.forearm_l.rotation_euler = (-0.55, 0.0, 0.0)
            hr.arm_r.rotation_euler = (-0.75 - 0.10 * sw, 0.0, 0.12)
            hr.forearm_r.rotation_euler = (-0.62 + 0.12 * sw, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.34, 0.0, 0.0)
            hr.shin_l.rotation_euler = (0.34, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (-0.24, 0.0, 0.0)
            hr.shin_r.rotation_euler = (0.24, 0.0, 0.0)

    # 2. Heritage maintenance rigs (calm, deliberate stone-cleaning sweep along Portland stone facade)
    for rig in state.heritage_rigs:
        scan = math.sin(0.55 * t_now + rig.phase)
        fine = math.sin(1.70 * t_now + rig.phase * 1.4)
        rig.turret.rotation_euler = (0.0, 0.0, 0.20 * scan)
        rig.scanner_head.rotation_euler = (0.10 + 0.08 * math.cos(0.45 * t_now + rig.phase), 0.0, -0.10 * scan)
        rig.arm_r_upper.rotation_euler = (0.22 + 0.14 * scan, 0.0, 0.10 + 0.12 * fine)
        rig.arm_r_lower.rotation_euler = (-0.26 - 0.10 * scan, 0.0, -0.08 * fine)
        rig.arm_l_upper.rotation_euler = (0.16 + 0.10 * scan, 0.0, -0.12 - 0.06 * fine)
        rig.arm_l_lower.rotation_euler = (-0.22 - 0.08 * scan, 0.0, 0.08 * fine)

    # 3. Quadruped porters (authentic diagonal-trot gait: FL+RR in phase, FR+RL anti-phase)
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
        qp.body.rotation_euler = (0.025 * math.sin(ph), 0.025 * math.cos(ph), 0.0)
        for key, p_off in (("fl", 0.0), ("rr", 0.0), ("fr", math.pi), ("rl", math.pi)):
            s = math.sin(ph + p_off)
            c = math.cos(ph + p_off)
            up, lo = qp.legs[key]
            # Natural reverse-knee stride (knee flexes back on lift, plants clean on stance)
            up.rotation_euler = (-0.28 * s - 0.18, 0.0, 0.0)
            lo.rotation_euler = (0.36 + 0.34 * max(0.0, c), 0.0, 0.0)

    # 4. 6-wheel delivery bots (smooth travel + rotating wheels)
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

    # 5. Guided autonomous passenger pods (smooth walking-pace motion + spinning wheels + subtle seated passengers)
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
