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


def _conservation_scrim_mat(name: str) -> bpy.types.Material:
    """Delicate open-weave gossamer heritage conservation mesh: fine procedural woven lattice
    threads (~16% thread fill, ~84% completely transparent open mesh) so historic carvings and
    stonework remain clearly legible right through the protective catch-scrim."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.74, 0.71, 0.65, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.96, 0.96, 0.95, 1.0)

    # Procedural fine cross-hatch weave (checker/wave threads) -> ~85% open see-through mesh!
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    wx = nt.nodes.new("ShaderNodeTexWave")
    wx.wave_type = "BANDS"
    wx.bands_direction = "X"
    wx.inputs["Scale"].default_value = 34.0
    nt.links.new(pos, wx.inputs["Vector"])
    wz = nt.nodes.new("ShaderNodeTexWave")
    wz.wave_type = "BANDS"
    wz.bands_direction = "Z"
    wz.inputs["Scale"].default_value = 34.0
    nt.links.new(pos, wz.inputs["Vector"])

    wmax = nt.nodes.new("ShaderNodeMath")
    wmax.operation = "MAXIMUM"
    nt.links.new(wx.outputs["Fac"], wmax.inputs[0])
    nt.links.new(wz.outputs["Fac"], wmax.inputs[1])

    # Only the very crests (>0.82) are opaque thread; everything else is crisp transparent air!
    opac = nt.nodes.new("ShaderNodeMapRange")
    opac.clamp = True
    opac.inputs["From Min"].default_value = 0.78
    opac.inputs["From Max"].default_value = 0.92
    opac.inputs["To Min"].default_value = 0.90  # transparent factor in open gaps
    opac.inputs["To Max"].default_value = 0.35  # thread translucency
    nt.links.new(wmax.outputs["Value"], opac.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(opac.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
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
    fabric_apron: bpy.types.Material
    fabric_oat: bpy.types.Material
    upholstery_warm: bpy.types.Material
    wood_trim: bpy.types.Material
    anodized_dark: bpy.types.Material
    alloy_brushed: bpy.types.Material
    rubber_worn: bpy.types.Material
    visor_dark: bpy.types.Material
    pod_glass: bpy.types.Material
    status_amber: bpy.types.Material
    status_teal: bpy.types.Material
    light_warm: bpy.types.Material
    guide_brass: bpy.types.Material
    conservation_scrim: bpy.types.Material
    portland_fresh: bpy.types.Material
    produce_green: bpy.types.Material
    produce_tomato: bpy.types.Material


def build_robot_materials() -> RobotMaterials:
    return RobotMaterials(
        ceramic_warm=_worn_ceramic_mat("Rob_CeramicWarm", (0.66, 0.63, 0.57), 0.40, 0.60),
        ceramic_sage=_worn_ceramic_mat("Rob_CeramicSage", (0.26, 0.34, 0.28), 0.42, 0.62),
        ceramic_burgundy=_worn_ceramic_mat("Rob_CeramicBurgundy", (0.28, 0.10, 0.09), 0.40, 0.58),
        ceramic_ochre=_worn_ceramic_mat("Rob_CeramicOchre", (0.52, 0.40, 0.22), 0.42, 0.62),
        ceramic_slate=_worn_ceramic_mat("Rob_CeramicSlate", (0.23, 0.26, 0.29), 0.40, 0.58),
        fabric_charcoal=_tailored_fabric_mat("Rob_FabricCharcoal", (0.12, 0.125, 0.135)),
        fabric_stone=_tailored_fabric_mat("Rob_FabricStone", (0.48, 0.45, 0.40)),
        fabric_olive=_tailored_fabric_mat("Rob_FabricOlive", (0.23, 0.28, 0.22)),
        fabric_slate=_tailored_fabric_mat("Rob_FabricSlate", (0.20, 0.23, 0.26)),
        fabric_apron=_tailored_fabric_mat("Rob_FabricApron", (0.46, 0.31, 0.21)),
        fabric_oat=_tailored_fabric_mat("Rob_FabricOat", (0.62, 0.58, 0.50)),
        upholstery_warm=_tailored_fabric_mat("Rob_UpholsteryWarm", (0.50, 0.34, 0.23), weave_scale=160.0),
        wood_trim=_worn_ceramic_mat("Rob_WoodTrim", (0.44, 0.30, 0.18), 0.58, 0.74, metallic=0.0, dust_height=0.25),
        anodized_dark=_metal_mat("Rob_AnodizedDark", (0.11, 0.115, 0.125), rough=0.38, metallic=0.78),
        alloy_brushed=_metal_mat("Rob_AlloyBrushed", (0.46, 0.47, 0.48), rough=0.38, metallic=0.84),
        rubber_worn=_worn_ceramic_mat("Rob_RubberWorn", (0.068, 0.070, 0.074), 0.74, 0.90, metallic=0.0),
        visor_dark=_visor_sapphire_mat("Rob_VisorDark"),
        pod_glass=_pod_glass_mat("Rob_PodGlass"),
        status_amber=_emissive_dot_mat("Rob_StatusAmber", (0.95, 0.62, 0.20), strength=1.6),
        status_teal=_emissive_dot_mat("Rob_StatusTeal", (0.26, 0.68, 0.52), strength=1.3),
        light_warm=_emissive_dot_mat("Rob_LightWarm", (0.98, 0.92, 0.78), strength=1.8),
        guide_brass=_metal_mat("Rob_GuideBrass", (0.40, 0.34, 0.22), rough=0.52, metallic=0.72),
        conservation_scrim=_conservation_scrim_mat("Rob_ConservationScrim"),
        portland_fresh=_worn_ceramic_mat("Rob_PortlandFresh", (0.78, 0.75, 0.69), 0.72, 0.86, metallic=0.0, dust_height=0.0),
        produce_green=_tailored_fabric_mat("Rob_ProduceGreen", (0.11, 0.24, 0.07), weave_scale=90.0),
        produce_tomato=_worn_ceramic_mat("Rob_ProduceTomato", (0.48, 0.10, 0.06), 0.34, 0.48, metallic=0.0, dust_height=0.0),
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


def _build_humanoid_meshes(
    rmats: RobotMaterials,
    accent_mat: bpy.types.Material,
    cover_mat: bpy.types.Material,
    has_apron: bool = False,
) -> dict[str, bpy.types.Mesh]:
    """Build a mature-industry 2300 service humanoid (~1.58 m tall, slim non-mannequin industrial
    proportions):
      - Padded matte-ceramic shells wrapped in muted knitted/woven fabric covers with wear marks
      - Clearly articulated mechanical anodized joints at shoulders, elbows, hips, knees & ankles
        (immediately reads as an industrial service robot, NOT a dressed human mannequin!)
      - Compact horizontal matte-ceramic & fabric-hooded sensor head with a SIMPLE CALM LIGHT-STRIP
        FACE (zero human skull helmet, zero shiny black visor!)
      - Owner livery: woven café apron (`has_apron=True`) or subtle City municipal crest sash."""
    # Slots: 0=ceramic_warm, 1=accent_mat, 2=cover_mat, 3=fabric_charcoal, 4=anodized_dark,
    #        5=light_warm (simple face light strip!), 6=rubber_worn, 7=fabric_apron, 8=guide_brass
    mlist = [
        rmats.ceramic_warm, accent_mat, cover_mat, rmats.fabric_charcoal,
        rmats.anodized_dark, rmats.light_warm, rmats.rubber_worn, rmats.fabric_apron, rmats.guide_brass,
    ]

    # 1. Slim industrial articulated torso with padded ceramic core + knitted fabric cover & owner livery
    bm_t = bmesh.new()
    # Exposed dark mechanical waist/pelvis actuator bridge (clearly robotic, never mannequin!)
    pelvis_st = [
        (-0.070, 0.092, 0.068, 0.0, 0.004, 2.2, 4),
        (-0.015, 0.125, 0.082, 0.0, 0.002, 2.3, 0),   # padded ceramic hip girdle
        (0.055,  0.118, 0.078, 0.0, 0.002, 2.3, 4),   # dark anodized waist gimbal
        (0.115,  0.095, 0.070, 0.0, 0.002, 2.2, 3),   # pleated knit waist flex gaiter
        (0.165,  0.128, 0.092, 0.0, 0.000, 2.4, 2),   # lower knitted torso shell
        (0.285,  0.156, 0.108, 0.0, -0.002, 2.5, 2),  # padded knit chest shell
        (0.395,  0.164, 0.106, 0.0, 0.002, 2.4, 2),   # upper shoulder housing
        (0.450,  0.132, 0.086, 0.0, 0.004, 2.2, 0),   # matte ceramic collar yoke
        (0.485,  0.058, 0.056, 0.0, 0.004, 2.0, 4),   # slim mechanical neck actuator column
        (0.528,  0.044, 0.044, 0.0, 0.004, 2.0, 4),
    ]
    _bm_loft_z(bm_t, pelvis_st, segs=32, cap_bottom=True, cap_top=True)

    # Rear compact replaceable battery & tool pack module (practical working appliance detail!)
    _bm_box(bm_t, 0.20, 0.085, 0.24, 0.0, 0.125, 0.30, mat_idx=0, bevel=0.022)
    _bm_box(bm_t, 0.16, 0.022, 0.18, 0.0, 0.162, 0.30, mat_idx=1, bevel=0.008)
    # Exposed mechanical shoulder rotary hubs (+X / -X)
    for sx in (-0.158, 0.158):
        _bm_cyl(bm_t, 0.042, 0.042, 0.055, sx, 0.002, 0.395, segs=18, mat_idx=4, rot_y=math.pi * 0.5)
        _bm_cyl(bm_t, 0.024, 0.024, 0.062, sx, 0.002, 0.395, segs=14, mat_idx=0, rot_y=math.pi * 0.5)

    if has_apron:
        # Owner livery: woven café apron with front pocket draped cleanly over the knit cover!
        _bm_box(bm_t, 0.23, 0.024, 0.44, 0.0, -0.114, 0.155, mat_idx=7, bevel=0.008)
        _bm_box(bm_t, 0.15, 0.018, 0.11, 0.0, -0.126, 0.125, mat_idx=7, bevel=0.004)  # front pocket
        # Apron waist tie band wrapping around the knit waist
        _bm_box(bm_t, 0.29, 0.22, 0.028, 0.0, 0.0, 0.19, mat_idx=7, bevel=0.006)
    else:
        # Municipal City of London livery: subtle diagonal brass-accented sash & matte civic crest badge
        _bm_box(bm_t, 0.062, 0.016, 0.044, 0.062, -0.112, 0.355, mat_idx=8, bevel=0.004)
        _bm_box(bm_t, 0.042, 0.018, 0.024, 0.062, -0.116, 0.355, mat_idx=1, bevel=0.002)
        _bm_box(bm_t, 0.27, 0.21, 0.036, 0.0, 0.0, 0.21, mat_idx=1, bevel=0.008)

    m_torso = _finish_mesh("Proto_HumRob_Torso", bm_t, mlist)

    # 2. Compact Non-Mannequin Industrial Sensor Head with SIMPLE CALM LIGHT-STRIP FACE!
    #    (Horizontal rounded-pill matte ceramic & fabric-hooded head, zero human skull/visor!)
    bm_h = bmesh.new()
    # Neck swivel joint
    _bm_cyl(bm_h, 0.038, 0.042, 0.065, 0.0, 0.004, 0.025, segs=18, mat_idx=4)
    # Smooth horizontal pill sensor pod lofted along Y (front face -Y, fabric-hooded rear +Y)
    head_y_st = [
        (-0.072, 0.082, 0.044, 0.0, 0.108, 3.0, 4),   # recessed matte-dark ceramic front face bezel
        (-0.062, 0.096, 0.056, 0.0, 0.108, 3.0, 0),   # smooth matte pale-ceramic front brow rim
        (-0.015, 0.102, 0.062, 0.0, 0.110, 2.8, 0),   # ceramic mid-shell
        (0.038,  0.098, 0.060, 0.0, 0.110, 2.6, 2),   # knitted fabric rear acoustic hood!
        (0.078,  0.076, 0.048, 0.0, 0.110, 2.3, 2),   # rounded rear cap
        (0.096,  0.040, 0.028, 0.0, 0.110, 2.0, 2),
    ]
    _bm_loft_y(bm_h, head_y_st, segs=28, cap_front=True, cap_back=True)
    # Simple calm warm-white horizontal light-strip face (friendly, non-uncanny 2300 appliance!)
    _bm_box(bm_h, 0.112, 0.012, 0.014, 0.0, -0.076, 0.110, mat_idx=5, bevel=0.004)
    # Two tiny matte dark stereo micro-lenses tucked discreetly below the light strip
    for lx in (-0.038, 0.038):
        _bm_cyl(bm_h, 0.007, 0.007, 0.008, lx, -0.075, 0.088, segs=12, mat_idx=4, rot_x=math.pi * 0.5)
    m_head = _finish_mesh("Proto_HumRob_Head", bm_h, mlist)

    # 3. Slim Articulated Upper Arm: padded fabric-covered shell + exposed dark elbow rotary joint
    bm_ua = bmesh.new()
    ua_st = [
        (0.025,  0.034, 0.036, 0.0, 0.0, 2.2, 4),     # mechanical shoulder hub collar
        (-0.025, 0.046, 0.048, 0.0, 0.0, 2.2, 2),     # padded knit upper sleeve
        (-0.145, 0.042, 0.044, 0.0, 0.0, 2.2, 2),
        (-0.220, 0.036, 0.038, 0.0, 0.0, 2.1, 0),     # ceramic elbow cuff
        (-0.265, 0.028, 0.030, 0.0, 0.0, 2.0, 4),     # visible mechanical elbow pivot!
    ]
    _bm_loft_z(bm_ua, ua_st, segs=20)
    _bm_cyl(bm_ua, 0.030, 0.030, 0.064, 0.0, 0.0, -0.265, segs=16, mat_idx=4, rot_y=math.pi * 0.5)
    m_uarm = _finish_mesh("Proto_HumRob_UpperArm", bm_ua, mlist)

    # 4. Slim Industrial Forearm + Padded Ceramic Shell + 3-Finger Soft-Gripper Hand
    bm_fa = bmesh.new()
    fa_st = [
        (0.015,  0.030, 0.032, 0.0, 0.0, 2.0, 4),
        (-0.040, 0.038, 0.040, 0.0, -0.002, 2.2, 0),  # matte ceramic forearm shell
        (-0.165, 0.030, 0.032, 0.0, -0.004, 2.2, 0),
        (-0.225, 0.022, 0.024, 0.0, -0.004, 2.0, 4),  # exposed wrist gimbal
        (-0.275, 0.020, 0.034, 0.0, -0.008, 2.2, 6),  # soft rubberized industrial gripper palm
        (-0.325, 0.016, 0.026, 0.0, -0.012, 2.1, 6),  # curved soft-tip fingers
    ]
    _bm_loft_z(bm_fa, fa_st, segs=20)
    m_farm = _finish_mesh("Proto_HumRob_Forearm", bm_fa, mlist)

    # 5. Slim Articulated Industrial Thigh (knitted fabric gaiter sleeve + visible mechanical knee hub)
    bm_th = bmesh.new()
    th_st = [
        (0.030,  0.054, 0.058, 0.0, 0.002, 2.1, 4),   # mechanical hip socket
        (-0.035, 0.068, 0.072, 0.0, 0.000, 2.2, 2),   # padded knitted thigh sleeve
        (-0.185, 0.060, 0.064, 0.0, -0.003, 2.2, 2),
        (-0.315, 0.050, 0.054, 0.0, -0.004, 2.1, 0),  # ceramic knee guard cap
        (-0.385, 0.038, 0.042, 0.0, -0.002, 2.0, 4),  # mechanical knee joint
    ]
    _bm_loft_z(bm_th, th_st, segs=22)
    _bm_cyl(bm_th, 0.038, 0.038, 0.088, 0.0, 0.0, -0.390, segs=16, mat_idx=4, rot_y=math.pi * 0.5)
    m_thigh = _finish_mesh("Proto_HumRob_Thigh", bm_th, mlist)

    # 6. Slim Lower Leg (padded knit shin gaiter + ceramic cuff + quiet rubberized work foot touching Z=0)
    bm_sh = bmesh.new()
    sh_st = [
        (0.015,  0.040, 0.044, 0.0, -0.002, 2.0, 4),
        (-0.075, 0.050, 0.056, 0.0, 0.006,  2.2, 2),  # padded knit shin sleeve
        (-0.220, 0.040, 0.044, 0.0, 0.002,  2.2, 0),  # matte ceramic lower shin
        (-0.320, 0.030, 0.034, 0.0, 0.000,  2.0, 4),  # slim mechanical ankle actuator
        (-0.375, 0.034, 0.044, 0.0, -0.010, 2.1, 4),
    ]
    _bm_loft_z(bm_sh, sh_st, segs=20)
    foot_st = [
        (-0.155, 0.026, 0.012, 0.0, -0.415, 2.0, 6),
        (-0.105, 0.046, 0.022, 0.0, -0.408, 2.2, 0),
        (-0.035, 0.048, 0.028, 0.0, -0.402, 2.2, 0),
        (0.045,  0.044, 0.026, 0.0, -0.404, 2.2, 4),
        (0.080,  0.030, 0.018, 0.0, -0.412, 2.0, 6),
    ]
    _bm_loft_y(bm_sh, foot_st, segs=18, z_split_mat=(-0.416, 6, 0))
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
    """Build an A8 mature-industry 2300 humanoid service robot (~1.58 m) visibly doing a job:
    roles = 'cafe_crate', 'serve_table', 'sweep', 'water_bed', 'walk_companion' (or legacy 'walk_parcel'/'tend_planter')."""
    coll = collection or get_collection("Robots")
    has_apron = role in ("cafe_crate", "serve_table")
    accent = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    cover = rmats.fabric_oat if has_apron else (rmats.fabric_olive if livery == "sage" else (rmats.fabric_stone if livery == "ochre" else rmats.fabric_slate))
    meshes = _build_humanoid_meshes(rmats, accent, cover, has_apron=has_apron)

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, heading)

    # Compact ~1.58 m total height (pelvis at 0.82 m, head top at ~1.56 m)
    torso = _make_part(f"{name}_torso", meshes["torso"], root, (0.0, 0.0, 0.82), coll)
    head = _make_part(f"{name}_head", meshes["head"], torso, (0.0, 0.0, 0.51), coll)
    arm_l = _make_part(f"{name}_armL", meshes["uarm"], torso, (0.168, 0.002, 0.395), coll)
    forearm_l = _make_part(f"{name}_farmL", meshes["farm"], arm_l, (0.0, 0.0, -0.265), coll)
    arm_r = _make_part(f"{name}_armR", meshes["uarm"], torso, (-0.168, 0.002, 0.395), coll)
    forearm_r = _make_part(f"{name}_farmR", meshes["farm"], arm_r, (0.0, 0.0, -0.265), coll)
    thigh_l = _make_part(f"{name}_thighL", meshes["thigh"], torso, (0.082, 0.0, 0.0), coll)
    shin_l = _make_part(f"{name}_shinL", meshes["shin"], thigh_l, (0.0, 0.0, -0.39), coll)
    thigh_r = _make_part(f"{name}_thighR", meshes["thigh"], torso, (-0.082, 0.0, 0.0), coll)
    shin_r = _make_part(f"{name}_shinR", meshes["shin"], thigh_r, (0.0, 0.0, -0.39), coll)

    if role in ("walk_parcel", "cafe_crate"):
        # Slatted timber produce crate overflowing with leafy greens & tomatoes held cleanly in both hands!
        bm_p = bmesh.new()
        _bm_box(bm_p, 0.36, 0.26, 0.19, 0.0, -0.32, 0.20, mat_idx=0, bevel=0.008)
        _bm_box(bm_p, 0.32, 0.22, 0.10, 0.0, -0.32, 0.31, mat_idx=1, bevel=0.025)   # leafy herbs/greens
        _bm_box(bm_p, 0.14, 0.14, 0.09, -0.08, -0.30, 0.34, mat_idx=2, bevel=0.022)  # tomatoes
        _bm_box(bm_p, 0.12, 0.12, 0.08, 0.09, -0.34, 0.33, mat_idx=1, bevel=0.020)
        m_p = _finish_mesh(f"{name}_crate", bm_p, [rmats.wood_trim, rmats.produce_green, rmats.produce_tomato])
        _make_part(f"{name}_crate", m_p, torso, (0.0, 0.0, 0.0), coll)
    elif role == "serve_table":
        # Woven-trimmed bronze café tray carrying two ceramic cups & a small ceramic teapot!
        bm_tr = bmesh.new()
        _bm_cyl(bm_tr, 0.19, 0.18, 0.018, 0.0, -0.34, 0.24, segs=22, mat_idx=0)
        _bm_cyl(bm_tr, 0.036, 0.032, 0.068, -0.075, -0.33, 0.285, segs=14, mat_idx=1)
        _bm_cyl(bm_tr, 0.036, 0.032, 0.068, 0.070, -0.36, 0.285, segs=14, mat_idx=1)
        _bm_cyl(bm_tr, 0.055, 0.044, 0.105, 0.015, -0.27, 0.305, segs=16, mat_idx=2)
        m_tr = _finish_mesh(f"{name}_tray", bm_tr, [rmats.wood_trim, rmats.ceramic_warm, rmats.ceramic_sage])
        _make_part(f"{name}_tray", m_tr, torso, (0.0, 0.0, 0.0), coll)
    elif role == "sweep":
        # Sleek 2300 municipal drainage-rill sweep-vac wand gripped by both hands down to Z=0.02 m!
        bm_s = bmesh.new()
        _bm_strut(bm_s, (-0.11, -0.34, 0.21), (0.30, -0.58, -0.75), 0.012, 0.011, segs=12, mat_idx=0)
        _bm_strut(bm_s, (-0.11, -0.34, 0.21), (-0.06, -0.37, 0.10), 0.017, 0.016, segs=12, mat_idx=2)
        _bm_strut(bm_s, (0.00, -0.40, -0.02), (0.05, -0.43, -0.12), 0.016, 0.015, segs=12, mat_idx=2)
        sw_st = [
            (-0.71, 0.19, 0.055, 0.30, -0.59, 2.6, 1),
            (-0.74, 0.21, 0.068, 0.30, -0.59, 2.8, 1),
            (-0.78, 0.20, 0.062, 0.30, -0.59, 2.8, 2),
        ]
        _bm_loft_z(bm_s, sw_st, segs=20)
        m_s = _finish_mesh(f"{name}_sweeper", bm_s, [rmats.anodized_dark, accent, rmats.rubber_worn])
        _make_part(f"{name}_sweeper", m_s, torso, (0.0, 0.0, 0.0), coll)
    elif role in ("water_bed", "tend_planter"):
        # Compact municipal garden watering tank on back + slim brass-nozzle watering wand extended forward!
        bm_w = bmesh.new()
        _bm_cyl(bm_w, 0.075, 0.075, 0.28, 0.0, 0.16, 0.30, segs=16, mat_idx=1)
        _bm_strut(bm_w, (-0.12, -0.32, 0.18), (-0.06, -0.78, -0.10), 0.010, 0.009, segs=10, mat_idx=0)
        _bm_cyl(bm_w, 0.036, 0.014, 0.07, -0.06, -0.81, -0.12, segs=14, mat_idx=2, rot_x=math.radians(65.0))
        m_w = _finish_mesh(f"{name}_waterwand", bm_w, [rmats.anodized_dark, rmats.ceramic_sage, rmats.guide_brass])
        _make_part(f"{name}_waterwand", m_w, torso, (0.0, 0.0, 0.0), coll)

    return HumanoidRobot(
        root=root, torso=torso, head=head,
        arm_l=arm_l, forearm_l=forearm_l, arm_r=arm_r, forearm_r=forearm_r,
        thigh_l=thigh_l, shin_l=shin_l, thigh_r=thigh_r, shin_r=shin_r,
        role=role, waypoints=waypoints or [loc[:2]], speed=speed, phase=phase,
    )


# ---------- 2. A9: Cable-Suspended Spider-Like Heritage Conservation Rig (ZERO scissor lifts!) ----------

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


def build_cable_conservation_rig(
    name: str,
    rmats: RobotMaterials,
    rig_loc: tuple[float, float, float],
    normal_xy: tuple[float, float],
    cable_anchor_z: float,
    cable_spread_x: float = 2.6,
    mesh_drop: float = 3.2,
    ground_zone_loc: tuple[float, float, float] | None = None,
    phase: float = 0.0,
    collection: bpy.types.Collection | None = None,
) -> HeritageMaintenanceRig:
    """A9 cable-suspended spider-like heritage conservation rig mounted directly on historic masonry:
      - Taut twin suspension cables + lateral stabilizers anchored to the upper cornice/pediment
      - Compact spider-like matte-ceramic & bronze chassis with 4 soft-footed stabilizer legs braced
        lightly against the historic Portland carving
      - Dual precision articulated arms with soft cellulose poulticing pads working gently on stone
      - Translucent woven protective conservation mesh hung neatly below the work area
      - Optional small ground work zone with soft barrier & crisp stack of new Portland stone blocks."""
    coll = collection or get_collection("Robots")
    # Slots: 0=ceramic_warm, 1=anodized_dark, 2=guide_brass, 3=rubber_worn,
    #        4=light_warm, 5=conservation_scrim, 6=portland_fresh, 7=wood_trim, 8=fabric_stone
    mlist = [
        rmats.ceramic_warm, rmats.anodized_dark, rmats.guide_brass, rmats.rubber_worn,
        rmats.light_warm, rmats.conservation_scrim, rmats.portland_fresh, rmats.wood_trim, rmats.fabric_stone,
    ]

    nx, ny = normal_xy
    nlen = max(math.hypot(nx, ny), 1e-6)
    nx, ny = nx / nlen, ny / nlen
    # Local -Y points INTO the wall (-nx, -ny); local +Y points OUTWARD toward the street (+nx, +ny).
    # In Blender Z-rotation: local -Y is (sin(h), -cos(h)) -> want (-nx, -ny) => h = atan2(-nx, ny)
    heading = math.atan2(-nx, ny)

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = rig_loc
    root.rotation_euler = (0.0, 0.0, heading)

    dz_up = max(1.6, cable_anchor_z - rig_loc[2])

    # 1. Taut suspension cables, upper bronze cornice anchor clamps, and translucent protective mesh scrim!
    bm_static = bmesh.new()
    for sx in (-1.0, 1.0):
        # Upper bronze cornice anchor clamp & pulley block
        ax, ay, az = sx * cable_spread_x * 0.5, -0.22, dz_up
        _bm_box(bm_static, 0.24, 0.26, 0.14, ax, ay, az, mat_idx=2, bevel=0.015)
        # Taut braided steel/aramid primary suspension cable down to spider rig eye
        _bm_strut(bm_static, (sx * 0.34, 0.08, 0.28), (ax, ay + 0.12, az - 0.04), 0.014, 0.014, segs=8, mat_idx=1)
        # Secondary diagonal tension cable for vibration damping
        _bm_strut(bm_static, (sx * 0.38, 0.18, -0.10), (ax * 1.18, ay + 0.08, az - 0.15), 0.010, 0.010, segs=6, mat_idx=1)

    # Lightweight gossamer single-sheet protective conservation mesh hung neatly BELOW the spider legs
    # (so all 4 spider legs & both poulticing arms remain 100% unobstructed in front of the carving!)
    scrim_w = max(2.2, cable_spread_x * 0.92)
    scrim_z_top = -0.68
    scrim_z_bot = scrim_z_top - min(mesh_drop, 2.2)
    # Slim bronze perimeter frame bars + open single-quad gossamer woven catch-mesh
    _bm_strut(bm_static, (-scrim_w * 0.5, 0.30, scrim_z_top), (scrim_w * 0.5, 0.30, scrim_z_top), 0.018, 0.018, segs=8, mat_idx=2)
    _bm_strut(bm_static, (-scrim_w * 0.5, 0.30, scrim_z_bot), (scrim_w * 0.5, 0.30, scrim_z_bot), 0.016, 0.016, segs=8, mat_idx=2)
    for sx in (-1.0, 1.0):
        _bm_strut(bm_static, (sx * scrim_w * 0.5, 0.30, scrim_z_top), (sx * scrim_w * 0.5, 0.30, scrim_z_bot), 0.012, 0.012, segs=6, mat_idx=2)
        _bm_strut(bm_static, (sx * scrim_w * 0.5, 0.30, scrim_z_top), (sx * scrim_w * 0.5, -0.35, scrim_z_top + 0.16), 0.009, 0.009, segs=6, mat_idx=1)
        _bm_strut(bm_static, (sx * scrim_w * 0.5, 0.30, scrim_z_bot), (sx * scrim_w * 0.5, -0.35, scrim_z_bot), 0.009, 0.009, segs=6, mat_idx=1)
    # Single-sheet gossamer catch-scrim quad (never double-walled opaque box!)
    v0 = bm_static.verts.new((-scrim_w * 0.49, 0.30, scrim_z_bot))
    v1 = bm_static.verts.new((scrim_w * 0.49, 0.30, scrim_z_bot))
    v2 = bm_static.verts.new((scrim_w * 0.49, 0.30, scrim_z_top))
    v3 = bm_static.verts.new((-scrim_w * 0.49, 0.30, scrim_z_top))
    f_scrim = bm_static.faces.new((v0, v1, v2, v3))
    f_scrim.material_index = 5

    m_static = _finish_mesh(f"{name}_cables_mesh", bm_static, mlist)
    _make_part(f"{name}_cables_mesh", m_static, root, (0.0, 0.0, 0.0), coll)

    # 2. Compact Spider-Like Conservation Chassis + 4 Articulated Soft-Footed Stabilizer Legs braced on stone!
    bm_tur = bmesh.new()
    # Sculpted flattened-octagonal pale ceramic & bronze spider chassis
    body_st = [
        (-0.22, 0.32, 0.14, 0.0, 0.18, 2.8, 0),
        (-0.08, 0.42, 0.18, 0.0, 0.18, 3.0, 0),
        (0.10,  0.42, 0.18, 0.0, 0.18, 3.0, 2),
        (0.24,  0.34, 0.15, 0.0, 0.18, 2.8, 0),
    ]
    _bm_loft_z(bm_tur, body_st, segs=24)
    # Calm thin warm-white operational light strip across rear/side housing (visible from street!)
    _bm_box(bm_tur, 0.28, 0.018, 0.022, 0.0, 0.365, 0.02, mat_idx=4, bevel=0.005)
    # Small poultice reagent canisters mounted neatly on the spider carapace
    for cx in (-0.20, 0.20):
        _bm_cyl(bm_tur, 0.065, 0.065, 0.24, cx, 0.26, 0.02, segs=16, mat_idx=2)

    # 4 splayed articulated spider stabilizer legs arching outward and touching the stone with soft pale pads!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            hip = (sx * 0.34, 0.16, sz * 0.14)
            knee = (sx * 0.78, 0.28, sz * 0.48)
            foot = (sx * 0.88, -0.32, sz * 0.56)
            _bm_strut(bm_tur, hip, knee, 0.032, 0.026, segs=10, mat_idx=1)
            _bm_strut(bm_tur, knee, foot, 0.026, 0.020, segs=10, mat_idx=0)
            _bm_cyl(bm_tur, 0.042, 0.042, 0.055, knee[0], knee[1], knee[2], segs=12, mat_idx=2, rot_y=math.pi * 0.5)
            # Soft pale rubberized conservation contact pad resting gently against carved stone!
            _bm_cyl(bm_tur, 0.085, 0.072, 0.045, foot[0], foot[1] - 0.02, foot[2], segs=16, mat_idx=3, rot_x=math.pi * 0.5)

    m_tur = _finish_mesh(f"{name}_spider_body", bm_tur, mlist)
    turret = _make_part(f"{name}_spider_body", m_tur, root, (0.0, 0.0, 0.0), coll)

    # Compact optical photogrammetry scanner head perched on top of spider body
    bm_sc = bmesh.new()
    _bm_box(bm_sc, 0.16, 0.12, 0.09, 0.0, -0.02, 0.06, mat_idx=0, bevel=0.018)
    _bm_box(bm_sc, 0.11, 0.015, 0.020, 0.0, -0.082, 0.06, mat_idx=4, bevel=0.004)
    m_sc = _finish_mesh(f"{name}_scanner", bm_sc, mlist)
    scanner_head = _make_part(f"{name}_scanner", m_sc, turret, (0.0, 0.04, 0.26), coll)

    # Dual precision articulated soft-tipped poulticing & lime-cleaning arms reaching into -Y stonework!
    bm_au = bmesh.new()
    _bm_cyl(bm_au, 0.040, 0.040, 0.07, 0.0, 0.0, 0.0, segs=14, mat_idx=1, rot_y=math.pi * 0.5)
    _bm_strut(bm_au, (0.0, 0.0, 0.0), (0.0, -0.42, 0.0), 0.030, 0.024, segs=12, mat_idx=0)
    m_au = _finish_mesh(f"{name}_armU", bm_au, mlist)

    bm_al = bmesh.new()
    _bm_cyl(bm_al, 0.032, 0.032, 0.06, 0.0, 0.0, 0.0, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_strut(bm_al, (0.0, 0.0, 0.0), (0.0, -0.38, 0.0), 0.024, 0.018, segs=10, mat_idx=1)
    # Soft pale cellulose poulticing pad gently pressing onto carved relief
    _bm_cyl(bm_al, 0.058, 0.048, 0.065, 0.0, -0.41, 0.0, segs=16, mat_idx=6, rot_x=math.pi * 0.5)
    m_al = _finish_mesh(f"{name}_armL_poultice", bm_al, mlist)

    bm_ar = bmesh.new()
    _bm_cyl(bm_ar, 0.032, 0.032, 0.06, 0.0, 0.0, 0.0, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
    _bm_strut(bm_ar, (0.0, 0.0, 0.0), (0.0, -0.38, 0.0), 0.024, 0.018, segs=10, mat_idx=1)
    # Precision soft mist / micro-brush cleaning nozzle
    _bm_cyl(bm_ar, 0.024, 0.012, 0.11, 0.0, -0.43, 0.0, segs=14, mat_idx=2, rot_x=math.pi * 0.5)
    m_ar = _finish_mesh(f"{name}_armR_brush", bm_ar, mlist)

    arm_l_u = _make_part(f"{name}_armLU", m_au, turret, (0.22, 0.04, 0.04), coll)
    arm_l_l = _make_part(f"{name}_armLL", m_al, arm_l_u, (0.0, -0.42, 0.0), coll)
    arm_r_u = _make_part(f"{name}_armRU", m_au, turret, (-0.22, 0.04, 0.04), coll)
    arm_r_l = _make_part(f"{name}_armRL", m_ar, arm_r_u, (0.0, -0.42, 0.0), coll)

    # 3. Ground Work Zone (optional): soft fabric-and-bronze barrier + neat stack of crisp new Portland blocks!
    if ground_zone_loc is not None:
        bm_g = bmesh.new()
        # Low timber stone pallet
        _bm_box(bm_g, 1.48, 1.05, 0.11, 0.0, 0.0, 0.055, mat_idx=7, bevel=0.008)
        # 4 crisp newly-cut pale Portland replacement ashlar blocks stacked cleanly on the pallet!
        _bm_box(bm_g, 0.62, 0.46, 0.36, -0.34, -0.22, 0.29, mat_idx=6, bevel=0.006)
        _bm_box(bm_g, 0.62, 0.46, 0.36, 0.34, -0.22, 0.29, mat_idx=6, bevel=0.006)
        _bm_box(bm_g, 0.64, 0.44, 0.36, -0.32, 0.26, 0.29, mat_idx=6, bevel=0.006)
        _bm_box(bm_g, 0.58, 0.44, 0.34, -0.02, -0.18, 0.64, mat_idx=6, bevel=0.006, rot_z=0.06)
        # Compact low bronze tool chest beside blocks
        _bm_box(bm_g, 0.52, 0.36, 0.32, 0.36, 0.26, 0.27, mat_idx=1, bevel=0.015)
        # Soft woven-fabric & bronze low pedestrian stanchion barrier enclosing the stone zone
        corners = [(-1.18, -0.82), (1.18, -0.82), (1.18, 0.82), (-1.18, 0.82)]
        for ci, (bx, by) in enumerate(corners):
            _bm_cyl(bm_g, 0.022, 0.022, 0.82, bx, by, 0.41, segs=10, mat_idx=2)
            _bm_cyl(bm_g, 0.11, 0.11, 0.03, bx, by, 0.015, segs=12, mat_idx=1)
            nx_c, ny_c = corners[(ci + 1) % 4]
            # Soft woven stone-fabric tension banner strap between stanchions
            mx, my = 0.5 * (bx + nx_c), 0.5 * (by + ny_c)
            slen = math.hypot(nx_c - bx, ny_c - by)
            sang = math.atan2(ny_c - by, nx_c - bx)
            _bm_box(bm_g, slen - 0.06, 0.022, 0.16, mx, my, 0.68, mat_idx=8, rot_z=sang)
        m_g = _finish_mesh(f"{name}_ground_zone", bm_g, mlist)
        g_obj = bpy.data.objects.new(f"{name}_ground_zone", m_g)
        link_obj(g_obj, coll)
        g_obj.location = ground_zone_loc
        g_obj.rotation_euler = (0.0, 0.0, heading)

    return HeritageMaintenanceRig(
        root=root, turret=turret,
        arm_l_upper=arm_l_u, arm_l_lower=arm_l_l,
        arm_r_upper=arm_r_u, arm_r_lower=arm_r_l,
        scanner_head=scanner_head, phase=phase,
    )


# ---------- 3. A10: Larger Fabric-Skirted Quadruped Porter (~1.18 m shoulder height!) ----------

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
    speed: float = 1.15,
    phase: float = 0.0,
    livery: str = "sage",
    collection: bpy.types.Collection | None = None,
) -> QuadrupedPorter:
    """A10 larger (~1.18 m shoulder height) 2300 cargo quadruped with woven fabric-skirted legs,
    calm horizontal light-strip optical brow, and strapped wooden/woven supply crates on its saddle."""
    coll = collection or get_collection("Robots")
    shell = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    skirt_mat = rmats.fabric_olive if livery == "sage" else rmats.fabric_stone
    # Slots: 0=shell, 1=ceramic_warm, 2=anodized_dark, 3=rubber_worn, 4=light_warm,
    #        5=skirt_mat, 6=wood_trim, 7=fabric_oat, 8=produce_green
    mlist = [shell, rmats.ceramic_warm, rmats.anodized_dark, rmats.rubber_worn, rmats.light_warm, skirt_mat, rmats.wood_trim, rmats.fabric_oat, rmats.produce_green]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = (waypoints[0][0], waypoints[0][1], 0.0)

    # Larger ~1.28 m long ceramic-and-fabric torso standing at Z = 1.02 m (1.18 m shoulder height!)
    bm_b = bmesh.new()
    body_st = [
        (-0.64, 0.125, 0.070, 0.0, 0.010, 2.4, 2),   # matte dark front sensor nose
        (-0.54, 0.195, 0.112, 0.0, 0.005, 2.5, 0),   # nose fairing
        (-0.32, 0.235, 0.132, 0.0, 0.0,   2.6, 1),   # pale ceramic shoulder saddle
        (0.0,   0.222, 0.124, 0.0, 0.0,   2.5, 5),   # woven textile mid-body wrap
        (0.32,  0.232, 0.130, 0.0, 0.0,   2.6, 1),   # rear hip saddle
        (0.55,  0.185, 0.104, 0.0, 0.008, 2.5, 0),   # tail taper
        (0.64,  0.110, 0.062, 0.0, 0.014, 2.2, 2),   # rear battery cap
    ]
    _bm_loft_y(bm_b, body_st, segs=24)
    # Calm thin horizontal light-strip brow
    _bm_box(bm_b, 0.16, 0.014, 0.016, 0.0, -0.646, 0.018, mat_idx=4, bevel=0.004)

    # Contoured cargo rack + TWO strapped wooden/woven supply crates lashed onto the back!
    _bm_box(bm_b, 0.44, 0.88, 0.04, 0.0, 0.0, 0.145, mat_idx=2, bevel=0.01)
    _bm_box(bm_b, 0.42, 0.36, 0.24, 0.0, -0.22, 0.28, mat_idx=6, bevel=0.012)     # front slatted timber crate
    _bm_box(bm_b, 0.36, 0.28, 0.09, 0.0, -0.22, 0.42, mat_idx=8, bevel=0.025)     # leafy produce peaking out
    _bm_box(bm_b, 0.42, 0.40, 0.28, 0.0, 0.21, 0.30, mat_idx=7, bevel=0.020)      # rear woven cargo crate
    # Dark tension webbing straps lashing crates securely to the frame
    for sy in (-0.28, -0.14, 0.12, 0.30):
        _bm_box(bm_b, 0.45, 0.032, 0.32, 0.0, sy, 0.28, mat_idx=2, bevel=0.004)
    for sx in (-0.235, 0.235):
        for sy in (-0.38, 0.38):
            _bm_cyl(bm_b, 0.074, 0.074, 0.072, sx, sy, -0.02, segs=18, mat_idx=2, rot_y=math.pi * 0.5)
    m_body = _finish_mesh(f"{name}_body", bm_b, mlist)
    body = _make_part(f"{name}_body", m_body, root, (0.0, 0.0, 1.02), coll)

    # Woven fabric-skirted articulated upper & lower legs (~0.51 m upper + ~0.51 m lower -> ground at Z=0!)
    bm_ul = bmesh.new()
    ul_st = [
        (0.03,  0.056, 0.072, 0.0, 0.000, 2.2, 5),   # pleated woven fabric hip skirt!
        (-0.12, 0.064, 0.078, 0.0, 0.024, 2.2, 5),   # flared weatherproof leg skirt
        (-0.30, 0.056, 0.066, 0.0, 0.058, 2.1, 5),   # lower thigh fabric sleeve
        (-0.46, 0.044, 0.052, 0.0, 0.088, 2.1, 5),   # woven knee gaiter cuff
        (-0.51, 0.034, 0.040, 0.0, 0.096, 2.0, 2),   # mechanical knee joint
    ]
    _bm_loft_z(bm_ul, ul_st, segs=18)
    m_ul = _finish_mesh(f"{name}_legU", bm_ul, mlist)

    bm_ll = bmesh.new()
    ll_st = [
        (0.02,  0.042, 0.048, 0.0, 0.094, 2.1, 5),   # upper shin fabric gaiter
        (-0.14, 0.044, 0.050, 0.0, 0.062, 2.1, 5),   # lower weatherproof leg skirt
        (-0.32, 0.036, 0.040, 0.0, 0.022, 2.0, 1),   # pale ceramic ankle guard
        (-0.46, 0.024, 0.028, 0.0, 0.000, 2.0, 2),   # slim mechanical pastern
        (-0.50, 0.038, 0.044, 0.0, -0.006, 2.0, 3),  # wide soft padded rubber foot touching Z=0!
        (-0.525, 0.032, 0.038, 0.0, -0.006, 2.0, 3),
    ]
    _bm_loft_z(bm_ll, ll_st, segs=16)
    m_ll = _finish_mesh(f"{name}_legL", bm_ll, mlist)

    legs: dict[str, tuple[bpy.types.Object, bpy.types.Object]] = {}
    for key, sx, sy in (("fl", 0.275, -0.38), ("fr", -0.275, -0.38), ("rl", 0.275, 0.38), ("rr", -0.275, 0.38)):
        up = _make_part(f"{name}_{key}_u", m_ul, body, (sx, sy, -0.02), coll)
        lo = _make_part(f"{name}_{key}_l", m_ll, up, (0.0, 0.0, -0.50), coll)
        legs[key] = (up, lo)

    return QuadrupedPorter(root=root, body=body, legs=legs, waypoints=waypoints, speed=speed, phase=phase)


# ---------- 4. A10: Flush Building-Side Underground Freight Lift ----------

def build_freight_lift(
    name: str,
    rmats: RobotMaterials,
    loc: tuple[float, float, float],
    heading: float,
    lift_z: float = 0.56,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """A10 flush building-side underground freight lift raised cleanly out of the York-stone street
    with a recessed dark pit, stainless scissor struts, stone-clad platform deck, and stacked crates."""
    coll = collection or get_collection("Robots")
    # Slots: 0=anodized_dark, 1=guide_brass, 2=alloy_brushed, 3=ceramic_warm, 4=wood_trim, 5=fabric_oat, 6=status_amber
    mlist = [rmats.anodized_dark, rmats.guide_brass, rmats.alloy_brushed, rmats.ceramic_warm, rmats.wood_trim, rmats.fabric_oat, rmats.status_amber]

    bm = bmesh.new()
    w, d = 1.82, 1.24
    # Flush dark bronze perimeter paving kerb inset cleanly at Z = 0.006 m
    _bm_box(bm, w + 0.16, d + 0.16, 0.016, 0.0, 0.0, 0.008, mat_idx=1)
    # Recessed dark underground shaft cover/pit interior
    _bm_box(bm, w - 0.04, d - 0.04, 0.018, 0.0, 0.0, 0.011, mat_idx=0)
    # Four tiny recessed warm-amber floor safety pips at lift corners
    for sx in (-w * 0.5 - 0.03, w * 0.5 + 0.03):
        for sy in (-d * 0.5 - 0.03, d * 0.5 + 0.03):
            _bm_box(bm, 0.06, 0.06, 0.020, sx, sy, 0.010, mat_idx=6)

    # Hydraulic scissor lift mechanism rising smoothly to `lift_z`
    for sy in (-d * 0.34, d * 0.34):
        _bm_strut(bm, (-w * 0.36, sy, 0.02), (w * 0.36, sy, lift_z - 0.04), 0.024, 0.024, segs=8, mat_idx=2)
        _bm_strut(bm, (w * 0.36, sy, 0.02), (-w * 0.36, sy, lift_z - 0.04), 0.024, 0.024, segs=8, mat_idx=2)

    # Raised stone-clad lift deck platform (matches street paving when closed!) + bronze trim edge
    _bm_box(bm, w, d, 0.075, 0.0, 0.0, lift_z, mat_idx=1, bevel=0.008)
    _bm_box(bm, w - 0.06, d - 0.06, 0.025, 0.0, 0.0, lift_z + 0.042, mat_idx=3)
    # Stacked wooden & woven supply crates ready to unload into the café / grocer
    _bm_box(bm, 0.62, 0.46, 0.38, -0.44, -0.18, lift_z + 0.24, mat_idx=4, bevel=0.010)
    _bm_box(bm, 0.56, 0.44, 0.36, 0.32, -0.16, lift_z + 0.23, mat_idx=5, bevel=0.014)
    _bm_box(bm, 0.58, 0.42, 0.32, -0.36, 0.28, lift_z + 0.21, mat_idx=4, bevel=0.010, rot_z=0.08)
    _bm_box(bm, 0.52, 0.38, 0.28, -0.40, -0.16, lift_z + 0.56, mat_idx=5, bevel=0.012, rot_z=-0.05)

    mesh = _finish_mesh(name, bm, mlist)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, coll)
    obj.location = loc
    obj.rotation_euler = (0.0, 0.0, heading)
    return obj


# ---------- 5. Refined 6-Wheel Rocker-Bogie Delivery Bot ----------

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
    speed: float = 1.65,
    livery: str = "warm",
    seed: int = 100,
    with_passengers: bool = True,
    with_luggage: bool = False,
    collection: bpy.types.Collection | None = None,
) -> PassengerPod:
    """A10 2300 London slow-moving autonomous passenger pod (<= 8 km/h, ~2.64 m x 1.46 m x 1.88 m):
      - Symmetric bidirectional micro-mover: NO windscreen and NO bonnet!
      - Low step-in timber floor (z = 0.24 m) ringed by a 360-deg soft rubber/fabric bumper skirt
      - Open-sided airy cabin above waist height: pale ceramic + oiled-wood trim waist panels,
        4 slim corner pillars supporting a sculpted curved shade-canopy roof
      - Warm terracotta-woven facing bench seats (2-4 passengers clearly visible from the street!)
      - Calm thin warm-white/amber status light strip inlaid flush at both symmetric ends."""
    coll = collection or get_collection("Robots")
    trim_band = rmats.ceramic_sage if livery == "sage" else rmats.wood_trim
    # Slots: 0=ceramic_warm, 1=trim_band, 2=anodized_dark, 3=rubber_worn (soft bumper skirt),
    #        4=wood_trim (floor & trim), 5=upholstery_warm (seats), 6=light_warm (status strip),
    #        7=fabric_oat (luggage/cushions), 8=alloy_brushed
    mlist = [
        rmats.ceramic_warm, trim_band, rmats.anodized_dark, rmats.rubber_worn,
        rmats.wood_trim, rmats.upholstery_warm, rmats.light_warm, rmats.fabric_oat, rmats.alloy_brushed,
    ]

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = (waypoints[0][0], waypoints[0][1], 0.0)

    bm = bmesh.new()

    # 1. 360-degree soft dark rubber/fabric pedestrian bumper skirt (z = 0.09..0.38 m) — symmetric front/rear!
    bumper_st = [
        (-1.32, 0.56, 0.13, 0.0, 0.24, 3.0, 3),
        (-1.18, 0.72, 0.15, 0.0, 0.25, 3.4, 3),
        (0.0,   0.73, 0.15, 0.0, 0.25, 3.4, 3),
        (1.18,  0.72, 0.15, 0.0, 0.25, 3.4, 3),
        (1.32,  0.56, 0.13, 0.0, 0.24, 3.0, 3),
    ]
    _bm_loft_y(bm, bumper_st, segs=32)

    # Low step-in oiled-wood cabin floor deck (z = 0.28 m)
    _bm_box(bm, 1.32, 2.34, 0.06, 0.0, 0.0, 0.30, mat_idx=4, bevel=0.015)

    # 2. Half-height pale-ceramic & oiled-wood symmetric end bulkheads (NO bonnet, NO windscreen!)
    for sy_sign in (-1.0, 1.0):
        ey = sy_sign * 1.12
        # Curved pale-ceramic half-height end cowl (z = 0.36..0.94 m)
        _bm_box(bm, 1.36, 0.30, 0.58, 0.0, ey, 0.65, mat_idx=0, bevel=0.065)
        # Warm oiled-wood upper waist rail cap
        _bm_box(bm, 1.32, 0.24, 0.065, 0.0, ey, 0.95, mat_idx=4, bevel=0.020)
        # Calm thin flush warm-white status light strip inlaid at both ends
        _bm_box(bm, 0.66, 0.025, 0.022, 0.0, sy_sign * 1.28, 0.72, mat_idx=6, bevel=0.005)
        # Subtle corner half-height side cheek wings leaving a wide 1.16 m open-sided step-in doorway!
        for sx in (-0.66, 0.66):
            _bm_box(bm, 0.09, 0.54, 0.56, sx, sy_sign * 0.86, 0.64, mat_idx=0, bevel=0.024)
            _bm_box(bm, 0.10, 0.56, 0.05, sx, sy_sign * 0.86, 0.94, mat_idx=1, bevel=0.014)

    # 3. Four slim tapered corner canopy posts + light floating pale-ceramic & timber sun canopy roof!
    for sx in (-0.64, 0.64):
        for sy in (-1.08, 1.08):
            _bm_strut(bm, (sx, sy, 0.92), (sx * 0.90, sy * 0.94, 1.80), 0.032, 0.024, segs=12, mat_idx=2)
    # Sculpted curved pale-ceramic shade canopy roof with warm timber underside ribs (open-sided below!)
    roof_st = [
        (1.78, 0.62, 1.10, 0.0, 0.0, 3.2, 4),   # warm timber roof soffit underside
        (1.83, 0.65, 1.15, 0.0, 0.0, 3.2, 0),   # pale matte ceramic roof perimeter
        (1.88, 0.58, 1.04, 0.0, 0.0, 2.8, 0),   # gentle dome crown
        (1.91, 0.36, 0.72, 0.0, 0.0, 2.4, 2),   # flush dark PV / lidar crown cap
    ]
    _bm_loft_z(bm, roof_st, segs=32, cap_bottom=True, cap_top=True)

    # 4. Warm terracotta-upholstered facing lounge benches (2-4 facing seats, clearly visible in open sides!)
    for sy, back_y in ((0.64, 0.90), (-0.64, -0.90)):
        # Timber bench base box + plush warm-woven seat cushion & gently angled backrest
        _bm_box(bm, 1.12, 0.44, 0.22, 0.0, sy, 0.42, mat_idx=4, bevel=0.018)
        _bm_box(bm, 1.10, 0.44, 0.11, 0.0, sy, 0.58, mat_idx=5, bevel=0.036)
        _bm_box(bm, 1.10, 0.12, 0.44, 0.0, back_y, 0.84, mat_idx=5, bevel=0.036)
        # Slim bronze grab-handle bar along each side cheek
        for sx in (-0.60, 0.60):
            _bm_strut(bm, (sx, sy * 0.65, 0.96), (sx, sy * 1.15, 0.96), 0.014, 0.014, segs=8, mat_idx=2)

    # Optional woven luggage & strapped market baskets resting on the facing seat!
    if with_luggage:
        _bm_box(bm, 0.42, 0.28, 0.32, -0.24, -0.64, 0.79, mat_idx=7, bevel=0.028, rot_z=0.10)
        _bm_box(bm, 0.44, 0.04, 0.34, -0.24, -0.64, 0.79, mat_idx=4, bevel=0.006, rot_z=0.10)
        _bm_box(bm, 0.34, 0.26, 0.24, 0.22, -0.60, 0.75, mat_idx=4, bevel=0.022, rot_z=-0.14)
        _bm_box(bm, 0.30, 0.22, 0.18, 0.02, -0.18, 0.42, mat_idx=7, bevel=0.024, rot_z=0.18)

    m_pod = _finish_mesh(f"{name}_hull", bm, mlist)
    _make_part(f"{name}_hull", m_pod, root, (0.0, 0.0, 0.0), coll)

    # 4 recessed compact rubber transit wheels (touching Z = 0.0 cleanly!)
    bm_w = bmesh.new()
    _bm_cyl(bm_w, 0.20, 0.20, 0.11, 0.0, 0.0, 0.0, segs=22, mat_idx=3, rot_y=math.pi * 0.5)
    _bm_cyl(bm_w, 0.125, 0.125, 0.118, 0.0, 0.0, 0.0, segs=16, mat_idx=8, rot_y=math.pi * 0.5)
    _bm_cyl(bm_w, 0.060, 0.060, 0.124, 0.0, 0.0, 0.0, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
    m_w = _finish_mesh(f"{name}_wheel", bm_w, mlist)

    wheels: list[bpy.types.Object] = []
    for sx in (-0.58, 0.58):
        for sy in (-0.86, 0.86):
            wheels.append(_make_part(f"{name}_w_{sx:+.0f}_{sy:+.0f}", m_w, root, (sx, sy, 0.20), coll))

    passengers: list[dict] = []
    if with_passengers:
        # Seat 1: elderly/senior passenger (or adult) sitting comfortably on the rear-facing bench
        p1 = humans.build_human(
            f"{name}_Pass1",
            seed=seed,
            loc=(-0.18, 0.62, 0.31),
            heading=0.0,
            allow_hat=True,
            with_parasol=False,
            carry="none",
            is_elderly=(not with_luggage),
            collection=coll,
        )
        p1["arm"].parent = root
        humans.pose_sitting(p1, variant=0, t_sec=0.0, seat_height=0.38)
        passengers.append(p1)

        if not with_luggage:
            p2 = humans.build_human(
                f"{name}_Pass2",
                seed=seed + 17,
                loc=(0.24, -0.62, 0.31),
                heading=math.pi,
                allow_hat=False,
                with_parasol=False,
                carry="coffee_r",
                collection=coll,
            )
            p2["arm"].parent = root
            humans.pose_sitting(p2, variant=2, t_sec=0.0, seat_height=0.38)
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
        if hr.role in ("walk_parcel", "cafe_crate", "walk_companion") and len(hr.waypoints) >= 2:
            if hr.root.animation_data:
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
            ph = hr.phase + (dist_now / 0.62) * math.pi
            s, c = math.sin(ph), math.cos(ph)
            hr.torso.location.z = 0.815 + 0.014 * abs(c)
            hr.torso.rotation_euler = (0.032, 0.016 * s, -0.042 * s)
            hr.head.rotation_euler = (-0.02, 0.0, 0.06 * math.sin(0.5 * t_now + hr.phase))
            hr.thigh_l.rotation_euler = (-0.32 * s, 0.0, 0.0)
            hr.shin_l.rotation_euler = (max(0.03, 0.36 * max(0.0, c) + 0.06), 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.32 * s, 0.0, 0.0)
            hr.shin_r.rotation_euler = (max(0.03, 0.36 * max(0.0, -c) + 0.06), 0.0, 0.0)
            if hr.role == "walk_companion":
                # Gentle natural arm swing walking beside an elderly resident
                hr.arm_l.rotation_euler = (0.24 * s, 0.0, -0.06)
                hr.forearm_l.rotation_euler = (-0.28, 0.0, 0.0)
                hr.arm_r.rotation_euler = (-0.24 * s, 0.0, 0.06)
                hr.forearm_r.rotation_euler = (-0.28, 0.0, 0.0)
            else:
                # Holding produce crate cleanly between both soft grippers
                hr.arm_l.rotation_euler = (-0.42, 0.0, -0.14)
                hr.forearm_l.rotation_euler = (-1.12, 0.0, 0.0)
                hr.arm_r.rotation_euler = (-0.42, 0.0, 0.14)
                hr.forearm_r.rotation_euler = (-1.12, 0.0, 0.0)
        elif hr.role == "serve_table":
            sw = math.sin(0.65 * t_now + hr.phase)
            hr.torso.location.z = 0.815
            hr.torso.rotation_euler = (0.05, 0.015 * sw, 0.06 * sw)
            hr.head.rotation_euler = (0.14, 0.0, -0.06 * sw)
            hr.arm_l.rotation_euler = (-0.40, 0.0, -0.12)
            hr.forearm_l.rotation_euler = (-1.18, 0.0, 0.0)
            hr.arm_r.rotation_euler = (-0.40, 0.0, 0.12)
            hr.forearm_r.rotation_euler = (-1.18, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.06, 0.0, 0.0)
            hr.shin_l.rotation_euler = (0.06, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.05, 0.0, 0.0)
            hr.shin_r.rotation_euler = (0.04, 0.0, 0.0)
        elif hr.role == "sweep":
            sw = math.sin(1.40 * t_now + hr.phase)
            hr.torso.location.z = 0.800
            hr.torso.rotation_euler = (0.11, 0.025 * sw, 0.12 + 0.14 * sw)
            hr.head.rotation_euler = (0.24, 0.0, 0.08 * sw)
            hr.arm_r.rotation_euler = (-0.42, -0.22, 0.06)
            hr.forearm_r.rotation_euler = (-0.95, 0.0, 0.0)
            hr.arm_l.rotation_euler = (-0.52, 0.34, -0.06)
            hr.forearm_l.rotation_euler = (-0.34, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.22, 0.0, 0.0)
            hr.shin_l.rotation_euler = (0.24, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.14, 0.0, 0.0)
            hr.shin_r.rotation_euler = (0.12, 0.0, 0.0)
        else:  # "water_bed" / "tend_planter"
            sw = math.sin(0.85 * t_now + hr.phase)
            hr.torso.location.z = 0.775
            hr.torso.rotation_euler = (0.18, 0.022 * sw, 0.09 * sw)
            hr.head.rotation_euler = (0.22, 0.0, -0.06 * sw)
            hr.arm_l.rotation_euler = (-0.52 + 0.06 * sw, 0.0, -0.10)
            hr.forearm_l.rotation_euler = (-0.58, 0.0, 0.0)
            hr.arm_r.rotation_euler = (-0.64 - 0.10 * sw, 0.0, 0.12)
            hr.forearm_r.rotation_euler = (-0.52 + 0.10 * sw, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.20, 0.0, 0.0)
            hr.shin_l.rotation_euler = (0.20, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (-0.12, 0.0, 0.0)
            hr.shin_r.rotation_euler = (0.12, 0.0, 0.0)

    for rig in state.heritage_rigs:
        scan = math.sin(0.55 * t_now + rig.phase)
        fine = math.sin(1.70 * t_now + rig.phase * 1.4)
        rig.turret.rotation_euler = (0.0, 0.0, 0.03 * scan)
        rig.scanner_head.rotation_euler = (0.08 + 0.06 * math.cos(0.45 * t_now + rig.phase), 0.0, -0.08 * scan)
        rig.arm_r_upper.rotation_euler = (0.12 + 0.10 * scan, 0.0, 0.08 + 0.10 * fine)
        rig.arm_r_lower.rotation_euler = (-0.18 - 0.08 * scan, 0.0, -0.06 * fine)
        rig.arm_l_upper.rotation_euler = (0.10 + 0.08 * scan, 0.0, -0.08 - 0.05 * fine)
        rig.arm_l_lower.rotation_euler = (-0.16 - 0.06 * scan, 0.0, 0.06 * fine)

    for qp in state.quadrupeds:
        if qp.root.animation_data:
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
        ph = qp.phase + (dist_now / 0.72) * math.pi
        qp.body.location.z = 1.015 + 0.016 * abs(math.cos(ph))
        qp.body.rotation_euler = (0.020 * math.sin(ph), 0.020 * math.cos(ph), 0.0)
        for key, p_off in (("fl", 0.0), ("rr", 0.0), ("fr", math.pi), ("rl", math.pi)):
            s = math.sin(ph + p_off)
            c = math.cos(ph + p_off)
            up, lo = qp.legs[key]
            up.rotation_euler = (-0.24 * s - 0.14, 0.0, 0.0)
            lo.rotation_euler = (0.30 + 0.28 * max(0.0, c), 0.0, 0.0)

    for db in state.delivery_bots:
        if db.root.animation_data:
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
        if pod.root.animation_data:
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
        ang = (pod.speed * t_now) / 0.20
        for w in pod.wheels:
            w.rotation_euler = (-ang, 0.0, 0.0)
        for pi, p in enumerate(pod.passengers):
            humans.pose_sitting(p, variant=pi * 2, t_sec=t_now, seat_height=0.38)
