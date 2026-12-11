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
import os
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

from . import humans
from .config import ASSETS_DIR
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


def _tailored_fabric_mat(
    name: str,
    rgb: tuple[float, float, float],
    weave_scale: float = 240.0,
    wash_fade: float = 0.24,
    dust_height: float = 0.44,
) -> bpy.types.Material:
    """Tailored 3D-knitted / technical woven textile cover for mature-2300 robots:
    - Orthogonal woven + fine knit micro-relief (reads unmistakably as real fabric up close!)
    - Subtle wash-fading on sun-exposed shoulders & raised seams + crease AO
    - Authentic lower-leg / ankle street dust gradient (world Z = 0..dust_height)
    - Strong grazing cloth Sheen, matte roughness, zero plastic specular glare."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # Macro wash-wear mottling & sun-faded shoulder highlights
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 6.5
    n_macro.inputs["Detail"].default_value = 5.0
    n_macro.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n_macro.inputs["Vector"])

    # Orthogonal woven + fine-knit micro-weave texture (Warp X + Weft Z + yarn fuzz)
    wx = nt.nodes.new("ShaderNodeTexWave")
    wx.wave_type = "BANDS"
    wx.bands_direction = "X"
    wx.inputs["Scale"].default_value = weave_scale * 0.45
    wx.inputs["Distortion"].default_value = 1.2
    nt.links.new(tc.outputs["Object"], wx.inputs["Vector"])

    wz = nt.nodes.new("ShaderNodeTexWave")
    wz.wave_type = "BANDS"
    wz.bands_direction = "Z"
    wz.inputs["Scale"].default_value = weave_scale * 0.45
    wz.inputs["Distortion"].default_value = 1.2
    nt.links.new(tc.outputs["Object"], wz.inputs["Vector"])

    weave_comb = nt.nodes.new("ShaderNodeMix")
    weave_comb.data_type = "FLOAT"
    weave_comb.inputs["Factor"].default_value = 0.50
    nt.links.new(wx.outputs["Fac"], weave_comb.inputs["A"])
    nt.links.new(wz.outputs["Fac"], weave_comb.inputs["B"])

    # Subtle marl-yarn variation (washed heather tone like real knitted wool-linen outerwear)
    col_yarn = nt.nodes.new("ShaderNodeMix")
    col_yarn.data_type = "RGBA"
    col_yarn.inputs["A"].default_value = (rgb[0] * 0.84, rgb[1] * 0.84, rgb[2] * 0.82, 1.0)
    col_yarn.inputs["B"].default_value = (min(1.0, rgb[0] * 1.12 + 0.025), min(1.0, rgb[1] * 1.11 + 0.025), min(1.0, rgb[2] * 1.09 + 0.022), 1.0)
    nt.links.new(weave_comb.outputs["Result"], col_yarn.inputs["Factor"])

    # Wash-faded patches (subtle pale worn look on elbows/shoulders/seams)
    fade_col = (
        min(1.0, rgb[0] * 0.72 + 0.22),
        min(1.0, rgb[1] * 0.72 + 0.21),
        min(1.0, rgb[2] * 0.72 + 0.19),
        1.0,
    )
    f_fac = nt.nodes.new("ShaderNodeMapRange")
    f_fac.clamp = True
    f_fac.inputs["From Min"].default_value = 0.42
    f_fac.inputs["From Max"].default_value = 0.76
    f_fac.inputs["To Min"].default_value = 0.0
    f_fac.inputs["To Max"].default_value = wash_fade
    nt.links.new(n_macro.outputs["Fac"], f_fac.inputs["Value"])

    col_wash = nt.nodes.new("ShaderNodeMix")
    col_wash.data_type = "RGBA"
    col_wash.inputs["B"].default_value = fade_col
    nt.links.new(f_fac.outputs["Result"], col_wash.inputs["Factor"])
    nt.links.new(col_yarn.outputs["Result"], col_wash.inputs["A"])

    # Authentic lower-hem / ankle street dust gradient (world Z = 0..dust_height)
    cur_col = col_wash.outputs["Result"]
    if dust_height > 0.0:
        sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geom.outputs["Position"], sep_z.inputs["Vector"])
        dust_h = nt.nodes.new("ShaderNodeMapRange")
        dust_h.interpolation_type = "SMOOTHSTEP"
        dust_h.clamp = True
        dust_h.inputs["From Min"].default_value = 0.03
        dust_h.inputs["From Max"].default_value = dust_height
        dust_h.inputs["To Min"].default_value = 0.34
        dust_h.inputs["To Max"].default_value = 0.0
        nt.links.new(sep_z.outputs["Z"], dust_h.inputs["Value"])

        dust_mix = nt.nodes.new("ShaderNodeMix")
        dust_mix.data_type = "RGBA"
        dust_mix.inputs["B"].default_value = (0.28, 0.26, 0.22, 1.0)
        nt.links.new(dust_h.outputs["Result"], dust_mix.inputs["Factor"])
        nt.links.new(cur_col, dust_mix.inputs["A"])
        cur_col = dust_mix.outputs["Result"]

    # Rich seam & crease Ambient Occlusion
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.22
    ao_pow = nt.nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 1.25
    nt.links.new(ao.outputs["AO"], ao_pow.inputs[0])

    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.68
    nt.links.new(cur_col, ao_mix.inputs["A"])
    nt.links.new(ao_pow.outputs["Value"], ao_mix.inputs["B"])
    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.14
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.86
        bsdf.inputs["Sheen Roughness"].default_value = 0.36
    if "Sheen Tint" in bsdf.inputs:
        bsdf.inputs["Sheen Tint"].default_value = (
            min(1.0, rgb[0] * 0.45 + 0.55),
            min(1.0, rgb[1] * 0.45 + 0.55),
            min(1.0, rgb[2] * 0.45 + 0.55),
            1.0,
        )

    # Woven yarn bump + subtle macro fabric drape micro-ripples
    b_macro = nt.nodes.new("ShaderNodeBump")
    b_macro.inputs["Strength"].default_value = 0.16
    b_macro.inputs["Distance"].default_value = 0.005
    nt.links.new(n_macro.outputs["Fac"], b_macro.inputs["Height"])

    b_weave = nt.nodes.new("ShaderNodeBump")
    b_weave.inputs["Strength"].default_value = 0.26
    b_weave.inputs["Distance"].default_value = 0.0022
    nt.links.new(weave_comb.outputs["Result"], b_weave.inputs["Height"])
    nt.links.new(b_macro.outputs["Normal"], b_weave.inputs["Normal"])
    nt.links.new(b_weave.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _rib_knit_gaiter_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    """Flexible accordion rib-knit textile gaiter covering articulated robot joints (neck, shoulders,
    elbows, waist, knees & ankles) — reads like high-craft technical knitwear, zero black ball joints!"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    tc = nt.nodes.new("ShaderNodeTexCoord")
    rib = nt.nodes.new("ShaderNodeTexWave")
    rib.wave_type = "BANDS"
    rib.bands_direction = "Z"
    rib.inputs["Scale"].default_value = 34.0
    rib.inputs["Distortion"].default_value = 0.35
    nt.links.new(tc.outputs["Object"], rib.inputs["Vector"])

    # Darkened valley between knit ribs + marl highlight on rib crests
    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["A"].default_value = (rgb[0] * 0.48, rgb[1] * 0.48, rgb[2] * 0.48, 1.0)
    col.inputs["B"].default_value = (rgb[0] * 1.06, rgb[1] * 1.06, rgb[2] * 1.04, 1.0)
    nt.links.new(rib.outputs["Fac"], col.inputs["Factor"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.16
    ao_m = nt.nodes.new("ShaderNodeMix")
    ao_m.data_type = "RGBA"
    ao_m.blend_type = "MULTIPLY"
    ao_m.inputs["Factor"].default_value = 0.55
    nt.links.new(col.outputs["Result"], ao_m.inputs["A"])
    nt.links.new(ao.outputs["AO"], ao_m.inputs["B"])
    nt.links.new(ao_m.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.12
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.78
        bsdf.inputs["Sheen Roughness"].default_value = 0.38

    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.58
    b.inputs["Distance"].default_value = 0.0045
    nt.links.new(rib.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _frosted_light_strip_mat(name: str) -> bpy.types.Material:
    """Calm, recessed frosted-opal horizontal light-strip face (subtle 3-segment diffused warm glow,
    zero harsh sci-fi neon or dark glass visor!)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.94, 0.90, 0.80, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.24
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (1.0, 0.88, 0.66, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 2.6
    return m


def _city_crest_patch_mat(name: str = "Rob_CityCrestPatch") -> bpy.types.Material:
    """Woven canvas City of London civic livery chest patch (`CITY · 041` + St George shield)."""
    gen_dir = os.path.join(ASSETS_DIR, "generated")
    os.makedirs(gen_dir, exist_ok=True)
    path = os.path.join(gen_dir, "robot_city_patch_2300.png")
    if not os.path.exists(path):
        w, h = 512, 256
        img = Image.new("RGB", (w, h), (222, 214, 196))
        draw = ImageDraw.Draw(img)
        # Stitched muted moss-olive border
        draw.rectangle([10, 10, w - 11, h - 11], outline=(76, 88, 72), width=10)
        draw.rectangle([24, 24, w - 25, h - 25], outline=(146, 140, 126), width=3)
        # Minimalist City of London shield + red cross on the left third
        sx0, sy0, sx1, sy1 = 56, 54, 168, 182
        draw.polygon([(sx0, sy0), (sx1, sy0), (sx1, 134), ((sx0 + sx1) // 2, sy1), (sx0, 134)], fill=(238, 232, 220), outline=(62, 66, 60))
        cx_s = (sx0 + sx1) // 2
        cy_s = (sy0 + 148) // 2
        draw.rectangle([cx_s - 9, sy0 + 6, cx_s + 9, sy1 - 14], fill=(154, 48, 42))
        draw.rectangle([sx0 + 6, cy_s - 9, sx1 - 6, cy_s + 9], fill=(154, 48, 42))
        # Clean civic typography
        try:
            font_lg = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 48)
            font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
        except OSError:
            font_lg = ImageFont.load_default()
            font_sm = ImageFont.load_default()
        draw.text((196, 68), "CITY OF", fill=(48, 54, 48), font=font_sm)
        draw.text((196, 102), "LONDON", fill=(42, 48, 42), font=font_lg)
        draw.text((198, 164), "WORKS · 041", fill=(104, 96, 84), font=font_sm)
        img.save(path)

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path, check_existing=True)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.70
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
    gaiter_sage: bpy.types.Material
    gaiter_oat: bpy.types.Material
    gaiter_slate: bpy.types.Material
    canvas_strap: bpy.types.Material
    city_patch: bpy.types.Material
    broom_bristle: bpy.types.Material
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
        ceramic_warm=_worn_ceramic_mat("Rob_CeramicWarm", (0.72, 0.69, 0.63), 0.36, 0.54),
        ceramic_sage=_worn_ceramic_mat("Rob_CeramicSage", (0.28, 0.35, 0.29), 0.40, 0.58),
        ceramic_burgundy=_worn_ceramic_mat("Rob_CeramicBurgundy", (0.28, 0.10, 0.09), 0.40, 0.58),
        ceramic_ochre=_worn_ceramic_mat("Rob_CeramicOchre", (0.52, 0.40, 0.22), 0.42, 0.62),
        ceramic_slate=_worn_ceramic_mat("Rob_CeramicSlate", (0.24, 0.27, 0.30), 0.40, 0.58),
        fabric_charcoal=_tailored_fabric_mat("Rob_FabricCharcoal", (0.14, 0.145, 0.15)),
        fabric_stone=_tailored_fabric_mat("Rob_FabricStone", (0.49, 0.45, 0.39)),
        fabric_olive=_tailored_fabric_mat("Rob_FabricOlive", (0.25, 0.30, 0.24)),
        fabric_slate=_tailored_fabric_mat("Rob_FabricSlate", (0.23, 0.27, 0.30)),
        fabric_apron=_tailored_fabric_mat("Rob_FabricApron", (0.44, 0.29, 0.20), weave_scale=180.0, wash_fade=0.28),
        fabric_oat=_tailored_fabric_mat("Rob_FabricOat", (0.60, 0.56, 0.48)),
        gaiter_sage=_rib_knit_gaiter_mat("Rob_GaiterSage", (0.18, 0.21, 0.17)),
        gaiter_oat=_rib_knit_gaiter_mat("Rob_GaiterOat", (0.38, 0.35, 0.30)),
        gaiter_slate=_rib_knit_gaiter_mat("Rob_GaiterSlate", (0.17, 0.19, 0.21)),
        canvas_strap=_tailored_fabric_mat("Rob_CanvasStrap", (0.31, 0.25, 0.17), weave_scale=160.0, wash_fade=0.22, dust_height=0.0),
        city_patch=_city_crest_patch_mat("Rob_CityCrestPatch"),
        broom_bristle=_tailored_fabric_mat("Rob_BroomBristle", (0.46, 0.35, 0.19), weave_scale=90.0, wash_fade=0.12, dust_height=0.14),
        upholstery_warm=_tailored_fabric_mat("Rob_UpholsteryWarm", (0.50, 0.34, 0.23), weave_scale=160.0),
        wood_trim=_worn_ceramic_mat("Rob_WoodTrim", (0.44, 0.30, 0.18), 0.56, 0.72, metallic=0.0, dust_height=0.25),
        anodized_dark=_metal_mat("Rob_AnodizedDark", (0.14, 0.145, 0.15), rough=0.40, metallic=0.72),
        alloy_brushed=_metal_mat("Rob_AlloyBrushed", (0.52, 0.51, 0.49), rough=0.36, metallic=0.80),
        rubber_worn=_worn_ceramic_mat("Rob_RubberWorn", (0.085, 0.085, 0.088), 0.76, 0.92, metallic=0.0),
        visor_dark=_visor_sapphire_mat("Rob_VisorDark"),
        pod_glass=_pod_glass_mat("Rob_PodGlass"),
        status_amber=_emissive_dot_mat("Rob_StatusAmber", (0.95, 0.62, 0.20), strength=1.6),
        status_teal=_emissive_dot_mat("Rob_StatusTeal", (0.26, 0.68, 0.52), strength=1.3),
        light_warm=_frosted_light_strip_mat("Rob_LightWarm"),
        guide_brass=_metal_mat("Rob_GuideBrass", (0.44, 0.36, 0.22), rough=0.46, metallic=0.74),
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


def _bm_add_uv_patch(
    bm: bmesh.types.BMesh,
    width: float,
    height: float,
    cx: float,
    cy: float,
    cz: float,
    tilt_x: float = 0.0,
    tilt_z: float = 0.0,
    mat_idx: int = 0,
) -> None:
    """Add a slightly raised UV-mapped fabric patch facing -Y on the front of the robot torso."""
    uv_layer = bm.loops.layers.uv.verify()
    hw, hh = width * 0.5, height * 0.5
    # Facing -Y: viewer looking from -Y toward +Y sees +X on their left, -X on their right!
    # Wait: viewer forward = +Y, up = +Z -> viewer right = +Y x +Z = +X? No: (+Y) x (+Z) = +X!
    # So left-to-right across the viewer's image is -X to +X!
    corners = [(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    cx_r, sx_r = math.cos(tilt_x), math.sin(tilt_x)
    cz_r, sz_r = math.cos(tilt_z), math.sin(tilt_z)
    verts = []
    for x, y, z in corners:
        # Tilt around X then Z
        y1 = y * cx_r - z * sx_r
        z1 = y * sx_r + z * cx_r
        x2 = x * cz_r - y1 * sz_r
        y2 = x * sz_r + y1 * cz_r
        verts.append(bm.verts.new((cx + x2, cy + y2, cz + z1)))
    f = bm.faces.new(verts)
    f.material_index = mat_idx
    f.smooth = False
    for loop, uv in zip(f.loops, uvs):
        loop[uv_layer].uv = uv


def _build_humanoid_meshes(
    rmats: RobotMaterials,
    accent_mat: bpy.types.Material,
    cover_mat: bpy.types.Material,
    gaiter_mat: bpy.types.Material,
    has_apron: bool = False,
    is_companion: bool = False,
) -> dict[str, bpy.types.Mesh]:
    """Build a mature-industry 2300 consumer/civic humanoid service robot (~1.60 m tall) designed
    like a high-craft contemporary product (Dieter Rams / Bang & Olufsen / Muji / Arc'teryx) 200
    years more mature — ZERO mannequin silhouette, ZERO black visor, ZERO exposed ball joints:
      - Continuous tailored 3D-knitted / quilted technical textile outerwear over padded compliant
        under-shells, with sculpted quilted contour baffles, tailored seam piping, curved jacket
        hem, wash fading & lower-cuff dust wear
      - Corrugated rib-knit flexible textile gaiters smoothly bridging neck, shoulders, elbows,
        waist, knees, and ankles (compliant soft-robotics covers, never black mannequin spheres!)
      - Compact, calm acoustic-fabric & warm-ceramic pebble head with a delicate curved recessed
        frosted-opal horizontal light-strip face (pale matte ceramic front, zero dark visor!)
      - Authentic owner liveries: woven City of London chest patch + waxed-canvas utility strap
        & hip tool pouch (municipal), contoured wrapped linen café apron + tucked dishcloth
        (café), or soft draped woven collar shawl (companion)
      - Sculpted multi-fingered soft-elastomer hands and realistic cushioned knit/ceramic work shoes."""
    # Slots:
    #  0=ceramic_warm, 1=accent_mat, 2=cover_mat, 3=gaiter_mat, 4=anodized_dark,
    #  5=light_warm (recessed frosted light-strip), 6=rubber_worn, 7=fabric_apron,
    #  8=guide_brass, 9=canvas_strap, 10=city_patch, 11=alloy_brushed, 12=fabric_oat
    mlist = [
        rmats.ceramic_warm, accent_mat, cover_mat, gaiter_mat,
        rmats.anodized_dark, rmats.light_warm, rmats.rubber_worn, rmats.fabric_apron,
        rmats.guide_brass, rmats.canvas_strap, rmats.city_patch, rmats.alloy_brushed,
        rmats.fabric_oat,
    ]

    # 1. Tailored Quilted Soft-Shell Torso + Padded Shoulder Yoke + Rib-Knit Turtleneck Collar
    bm_t = bmesh.new()
    # Continuous tailored jacket/smock silhouette over a rib-knit flexible hip skirt (40 radial segs!)
    # Smooth sloped raglan shoulders (zero boxy shelf!) + soft quilted contour ribs + draped tunic hem
    torso_st = [
        (-0.085, 0.108, 0.078, 0.0,  0.004, 2.2, 3),  # rib-knit flexible pelvis/hip gaiter
        (-0.025, 0.132, 0.092, 0.0,  0.002, 2.3, 3),  # hip flex core
        (0.032,  0.150, 0.104, 0.0,  0.000, 2.4, 2),  # tailored jacket hem flare (drapes cleanly over hips!)
        (0.085,  0.138, 0.098, 0.0, -0.001, 2.4, 2),  # tailored waist taper
        (0.148,  0.134, 0.096, 0.0, -0.002, 2.3, 2),  # subtle quilted baffle seam
        (0.198,  0.146, 0.106, 0.0, -0.004, 2.4, 2),  # padded mid-torso soft baffle
        (0.255,  0.148, 0.108, 0.0, -0.004, 2.4, 2),  # subtle chest stitch contour
        (0.320,  0.160, 0.114, 0.0, -0.004, 2.4, 2),  # padded upper chest shell
        (0.378,  0.156, 0.106, 0.0,  0.000, 2.2, 2),  # gently sloping raglan upper shoulder!
        (0.416,  0.128, 0.090, 0.0,  0.003, 2.1, 2),  # soft curved knit collar shoulder slope
        (0.438,  0.102, 0.078, 0.0,  0.005, 2.1, 0),  # refined matte warm-ceramic collar ring
        (0.456,  0.068, 0.066, 0.0,  0.005, 2.0, 3),  # rib-knit turtleneck neck gaiter base
        (0.512,  0.056, 0.056, 0.0,  0.003, 2.0, 3),  # rib-knit neck gaiter top (seamless collar!)
    ]
    _bm_loft_z(bm_t, torso_st, segs=40, cap_bottom=True, cap_top=True)

    # Subtle vertical front jacket placket seam + warm-ceramic collar accent clasp
    _bm_box(bm_t, 0.018, 0.016, 0.36, 0.0, -0.108, 0.22, mat_idx=3, bevel=0.005)
    _bm_box(bm_t, 0.032, 0.014, 0.012, 0.0, -0.095, 0.430, mat_idx=11, bevel=0.003)  # brushed collar clasp

    # Sculpted dorsal ceramic battery/service pack flush-integrated into the upper back
    # (Dieter Rams appliance details: soft chamfered shell, recessed carry bar, hairline parting seam, tiny status dot)
    pack_st = [
        (0.14, 0.088, 0.032, 0.0, 0.118, 2.8, 0),
        (0.18, 0.108, 0.044, 0.0, 0.128, 3.0, 0),
        (0.35, 0.106, 0.044, 0.0, 0.130, 3.0, 0),
        (0.39, 0.084, 0.030, 0.0, 0.118, 2.8, 0),
    ]
    _bm_loft_z(bm_t, pack_st, segs=24, cap_bottom=True, cap_top=True)
    # Recessed brushed-alloy service handle + cooling slot accents on rear pack
    _bm_box(bm_t, 0.10, 0.014, 0.014, 0.0, 0.174, 0.355, mat_idx=11, bevel=0.004)
    for vz in (0.22, 0.24, 0.26):
        _bm_box(bm_t, 0.11, 0.008, 0.006, 0.0, 0.172, vz, mat_idx=4, bevel=0.002)
    _bm_cyl(bm_t, 0.006, 0.006, 0.008, 0.068, 0.173, 0.355, segs=10, mat_idx=5, rot_x=math.pi * 0.5)

    # Rounded raglan knit shoulder cups bridging torso cleanly into upper sleeves (zero exposed metal drums!)
    for sx in (-0.156, 0.156):
        _bm_cyl(bm_t, 0.056, 0.050, 0.058, sx, -0.002, 0.388, segs=20, mat_idx=3, rot_y=math.pi * 0.5)

    if has_apron:
        # Owner livery (Café): contoured wrap-around woven linen café apron hugging the front torso loft!
        apron_segs = 18
        apron_rows = [
            (-0.075, 0.148, 0.104, -0.82, 0.82),  # lower curved apron hem below waist
            (0.020,  0.156, 0.109, -0.86, 0.86),
            (0.115,  0.148, 0.106, -0.92, 0.92),  # waist gather
            (0.190,  0.154, 0.110, -0.96, 0.96),  # waist tie zone
            (0.295,  0.148, 0.116, -0.68, 0.68),  # narrower bib rising over chest
            (0.390,  0.126, 0.112, -0.52, 0.52),  # bib top edge
        ]
        rings_f = []
        rings_b = []
        for z_r, rx_r, ry_r, a0, a1 in apron_rows:
            rf = []
            rb = []
            for k in range(apron_segs + 1):
                u = k / apron_segs
                ang = -math.pi * 0.5 + a0 + (a1 - a0) * u
                x_o, y_o = rx_r * math.cos(ang), ry_r * math.sin(ang)
                rf.append(bm_t.verts.new((x_o, y_o - 0.007, z_r)))
                rb.append(bm_t.verts.new((x_o * 0.97, y_o + 0.003, z_r)))
            rings_f.append(rf)
            rings_b.append(rb)
        for ri in range(len(rings_f) - 1):
            for k in range(apron_segs):
                f1 = bm_t.faces.new((rings_f[ri][k], rings_f[ri][k + 1], rings_f[ri + 1][k + 1], rings_f[ri + 1][k]))
                f1.material_index = 7
                f1.smooth = True
                f2 = bm_t.faces.new((rings_b[ri][k + 1], rings_b[ri][k], rings_b[ri + 1][k], rings_b[ri + 1][k + 1]))
                f2.material_index = 7
                f2.smooth = True
        # Apron waist tie band + curved front pocket + folded pale-oat cloth tucked cleanly over pocket!
        _bm_loft_z(bm_t, [(0.176, 0.155, 0.112, 0.0, -0.002, 2.5, 7), (0.204, 0.155, 0.112, 0.0, -0.002, 2.5, 7)], segs=32, cap_bottom=False, cap_top=False)
        _bm_box(bm_t, 0.175, 0.020, 0.125, 0.0, -0.118, 0.085, mat_idx=7, bevel=0.006)
        _bm_box(bm_t, 0.068, 0.016, 0.115, 0.048, -0.129, 0.112, mat_idx=12, bevel=0.006, rot_z=-0.08)
    elif is_companion:
        # Owner livery (Companion): soft draped woven cardigan/shawl collar over warm ribbed knit
        shawl_st = [
            (0.320, 0.176, 0.120, 0.0, -0.002, 2.5, 12),
            (0.395, 0.178, 0.118, 0.0,  0.000, 2.5, 12),
            (0.440, 0.146, 0.098, 0.0,  0.004, 2.3, 12),
        ]
        _bm_loft_z(bm_t, shawl_st, segs=36, cap_bottom=True, cap_top=True)
    else:
        # Owner livery (City of London Municipal): waxed-canvas cross-body utility strap, brushed-bronze
        # buckle, compact hip tool pouch, AND stitched woven City of London chest patch (`CITY · 041`)!
        _bm_strut(bm_t, (-0.115, -0.094, 0.410), (0.142, -0.104, 0.105), 0.022, 0.022, segs=10, mat_idx=9)
        _bm_strut(bm_t, (-0.115,  0.094, 0.410), (0.142,  0.098, 0.105), 0.022, 0.022, segs=10, mat_idx=9)
        _bm_strut(bm_t, (-0.115, -0.094, 0.410), (-0.115, 0.094, 0.410), 0.022, 0.022, segs=10, mat_idx=9)
        # Brushed-bronze utility buckle on front diagonal strap
        _bm_box(bm_t, 0.036, 0.016, 0.028, -0.010, -0.114, 0.285, mat_idx=8, bevel=0.004, rot_z=0.12)
        # Compact stitched waxed-canvas hip tool pouch on left hip
        _bm_box(bm_t, 0.056, 0.125, 0.135, 0.162, -0.012, 0.095, mat_idx=9, bevel=0.014)
        _bm_box(bm_t, 0.062, 0.130, 0.042, 0.164, -0.012, 0.148, mat_idx=9, bevel=0.010)  # pouch flap
        _bm_cyl(bm_t, 0.008, 0.008, 0.010, 0.192, -0.012, 0.128, segs=10, mat_idx=8, rot_y=math.pi * 0.5)  # brass snap
        # Raised stitched woven City of London chest livery patch on upper left chest (+X side)
        _bm_box(bm_t, 0.096, 0.010, 0.052, 0.072, -0.112, 0.340, mat_idx=12, bevel=0.003, rot_z=0.22)
        _bm_add_uv_patch(bm_t, 0.090, 0.046, 0.073, -0.119, 0.340, tilt_x=0.05, tilt_z=0.22, mat_idx=10)

    m_torso = _finish_mesh("Proto_HumRob_Torso", bm_t, mlist)

    # 2. Mature-Product Acoustic-Fabric & Warm-Ceramic Pebble Head (ZERO visor, ZERO box, ZERO skull!)
    #    Think Bang & Olufsen / Dieter Rams / Muji acoustic sculpture: soft knitted wool-weave shell
    #    wrapping crown/sides/back, transitioning via a chamfered brushed-alloy ring to a smooth
    #    warm matte-ceramic face with a delicate curved recessed frosted-opal horizontal light-strip.
    bm_h = bmesh.new()
    # Soft rib-knit neck collar base blending seamlessly into the torso turtleneck
    _bm_loft_z(
        bm_h,
        [
            (-0.010, 0.058, 0.058, 0.0, 0.004, 2.0, 3),
            (0.036,  0.054, 0.054, 0.0, 0.002, 2.0, 3),
            (0.062,  0.062, 0.064, 0.0, 0.000, 2.1, 0),  # matte ceramic chin/underside cradle
        ],
        segs=28, cap_bottom=True, cap_top=True,
    )
    # Smooth sculpted Bang & Olufsen / Dieter Rams rounded cushion-pebble head (ZERO mannequin egg, ZERO visor!):
    # Slightly wider, flatter architectural proportions (~16.6 cm W x 15.8 cm D x 12.6 cm H) with a
    # crisp horizontal brushed-alloy parting ring separating the smooth matte warm-ceramic face from the
    # seamless acoustic-knit rear & crown shell, plus a CLEARLY VISIBLE curved warm-amber light-strip!
    head_y_st = [
        (-0.074, 0.048, 0.032, 0.0, 0.112, 2.8, 0),   # flat-curved matte warm-ceramic front face
        (-0.068, 0.072, 0.048, 0.0, 0.114, 2.8, 0),   # sculpted ceramic face perimeter
        (-0.048, 0.082, 0.058, 0.0, 0.116, 2.6, 0),   # ceramic cheek/brow wrap
        (-0.036, 0.084, 0.060, 0.0, 0.116, 2.6, 11),  # crisp 5 mm brushed-alloy parting bezel
        (-0.024, 0.085, 0.062, 0.0, 0.117, 2.5, 2),   # seamless woven acoustic-knit hood
        (0.020,  0.084, 0.063, 0.0, 0.118, 2.4, 2),
        (0.060,  0.070, 0.056, 0.0, 0.116, 2.2, 2),
        (0.082,  0.044, 0.038, 0.0, 0.113, 2.1, 2),
        (0.092,  0.018, 0.016, 0.0, 0.110, 2.0, 2),
    ]
    _bm_loft_y(bm_h, head_y_st, segs=36, cap_front=True, cap_back=True)

    # CLEARLY VISIBLE curved horizontal light-strip nestled in a crisp slim dark-anodised bezel
    # cleanly PROUD of the front ceramic face (y = -0.079 at center -> ZERO burying inside the shell!)
    n_seg_ls = 11
    for k in range(n_seg_ls):
        u0 = -1.0 + 2.0 * (k / n_seg_ls)
        u1 = -1.0 + 2.0 * ((k + 1) / n_seg_ls)
        um = 0.5 * (u0 + u1)
        lx = um * 0.056
        ly = -0.078 + 0.014 * (um * um)
        ang_z = -math.atan(0.028 * um / 0.056)
        # Crisp slim dark-anodised micro-channel bezel (15 mm tall) framing the light-strip
        _bm_box(bm_h, 0.013, 0.008, 0.016, lx, ly + 0.0025, 0.116, mat_idx=4, bevel=0.0025, rot_z=ang_z)
        # Luminous frosted-opal warm cream-amber light-strip (9 mm tall, 3 calm segments!)
        if abs(abs(um) - 0.56) > 0.08:
            _bm_box(bm_h, 0.0125, 0.006, 0.0095, lx, ly - 0.0015, 0.116, mat_idx=5, bevel=0.002, rot_z=ang_z)

    # Two tiny, discreet flush optical micro-apertures (5 mm) cleanly on the outer ceramic chin below the light-strip
    for lx in (-0.028, 0.028):
        _bm_cyl(bm_h, 0.005, 0.005, 0.006, lx, -0.076, 0.095, segs=12, mat_idx=4, rot_x=math.pi * 0.5)
    m_head = _finish_mesh("Proto_HumRob_Head", bm_h, mlist)

    # 3. Tailored Padded Knit Upper Arm + Rib-Knit Flexible Elbow Gaiter (ZERO exposed black ball joints!)
    bm_ua = bmesh.new()
    ua_st = [
        (0.032,  0.046, 0.048, 0.0, 0.0, 2.2, 3),     # rib-knit shoulder sleeve head
        (-0.015, 0.054, 0.056, 0.0, 0.0, 2.3, 2),     # tailored padded knit upper sleeve
        (-0.115, 0.049, 0.051, 0.0, 0.0, 2.3, 2),
        (-0.185, 0.045, 0.047, 0.0, 0.0, 2.2, 2),     # gentle sleeve taper
        (-0.218, 0.048, 0.050, 0.0, 0.0, 2.2, 2),     # subtle tailored elbow cuff fold
        (-0.235, 0.040, 0.042, 0.0, 0.0, 2.1, 3),     # flexible rib-knit elbow gaiter
        (-0.282, 0.037, 0.039, 0.0, 0.0, 2.1, 3),
    ]
    _bm_loft_z(bm_ua, ua_st, segs=24)
    # Subtle stitched elbow reinforcement patch on outer rear (+Y)
    _bm_box(bm_ua, 0.044, 0.016, 0.068, 0.0, 0.039, -0.255, mat_idx=9, bevel=0.008)
    m_uarm = _finish_mesh("Proto_HumRob_UpperArm", bm_ua, mlist)

    # 4. Tailored Forearm (knit cuff -> wipe-clean warm-ceramic work guard -> sculpted articulated hand!)
    bm_fa = bmesh.new()
    fa_st = [
        (0.022,  0.038, 0.040, 0.0, 0.0,    2.1, 3),  # rib-knit elbow blend
        (-0.032, 0.044, 0.046, 0.0, -0.001, 2.2, 2),  # upper forearm tailored sleeve
        (-0.105, 0.040, 0.042, 0.0, -0.002, 2.2, 2),  # knit sleeve cuff hem
        (-0.118, 0.037, 0.039, 0.0, -0.002, 2.2, 0),  # matte warm-ceramic wipe-clean forearm cuff
        (-0.195, 0.031, 0.033, 0.0, -0.003, 2.2, 0),
        (-0.214, 0.026, 0.028, 0.0, -0.003, 2.1, 11), # slim brushed-alloy wrist ring
        (-0.232, 0.024, 0.028, 0.0, -0.004, 2.1, 3),  # compact knit wrist flex collar
    ]
    _bm_loft_z(bm_fa, fa_st, segs=24)
    # Sculpted ergonomic soft-elastomer working hand (contoured palm + opposing thumb + 3 curved fingers!)
    _bm_box(bm_fa, 0.028, 0.056, 0.066, 0.0, -0.008, -0.264, mat_idx=6, bevel=0.011)
    _bm_box(bm_fa, 0.012, 0.046, 0.050, 0.012, -0.006, -0.262, mat_idx=0, bevel=0.005)  # warm-ceramic back-of-hand pad
    # Three curved articulated gripping fingers
    for fi, fy in enumerate((-0.024, -0.007, 0.010)):
        _bm_strut(bm_fa, (0.0, fy, -0.292), (-0.006, fy - 0.014, -0.326), 0.0075, 0.006, segs=8, mat_idx=6)
        _bm_strut(bm_fa, (-0.006, fy - 0.014, -0.326), (-0.012, fy - 0.006, -0.344), 0.006, 0.005, segs=8, mat_idx=6)
    # Opposing thumb curling forward around grips
    _bm_strut(bm_fa, (0.0, -0.032, -0.260), (-0.010, -0.054, -0.286), 0.0085, 0.007, segs=8, mat_idx=6)
    _bm_strut(bm_fa, (-0.010, -0.054, -0.286), (-0.014, -0.044, -0.304), 0.007, 0.0055, segs=8, mat_idx=6)
    m_farm = _finish_mesh("Proto_HumRob_Forearm", bm_fa, mlist)

    # 5. Tailored Tapered Knit Trousers (Thigh + Stitched Working Knee Pad + Rib-Knit Knee Gaiter)
    bm_th = bmesh.new()
    th_st = [
        (0.038,  0.066, 0.070, 0.0,  0.002, 2.2, 3),  # rib-knit hip flex join
        (-0.025, 0.076, 0.080, 0.0,  0.000, 2.3, 2),  # tailored padded upper trouser
        (-0.165, 0.068, 0.072, 0.0, -0.002, 2.3, 2),
        (-0.295, 0.058, 0.062, 0.0, -0.004, 2.2, 2),  # slight fabric crease fold above knee
        (-0.330, 0.061, 0.065, 0.0, -0.005, 2.2, 2),
        (-0.360, 0.050, 0.054, 0.0, -0.003, 2.1, 3),  # flexible rib-knit knee gaiter!
        (-0.405, 0.048, 0.052, 0.0, -0.001, 2.1, 3),
    ]
    _bm_loft_z(bm_th, th_st, segs=26)
    # Contoured stitched tonal waxed-canvas working knee patch on front (-Y) — harmonious & understated!
    _bm_box(bm_th, 0.068, 0.020, 0.088, 0.0, -0.053, -0.372, mat_idx=9, bevel=0.012)
    _bm_box(bm_th, 0.050, 0.009, 0.058, 0.0, -0.062, -0.372, mat_idx=3, bevel=0.006)
    m_thigh = _finish_mesh("Proto_HumRob_Thigh", bm_th, mlist)

    # 6. Lower Leg (Tapered Knit Trouser Calf + Rib-Knit Ankle Gaiter + Dark Cushioned Knit Work Shoe)
    bm_sh = bmesh.new()
    sh_st = [
        (0.020,  0.048, 0.052, 0.0, -0.001, 2.1, 3),  # rib-knit knee blend
        (-0.065, 0.058, 0.064, 0.0,  0.006, 2.3, 2),  # tailored knit calf
        (-0.215, 0.048, 0.052, 0.0,  0.003, 2.2, 2),
        (-0.290, 0.045, 0.048, 0.0,  0.001, 2.2, 2),  # subtle trouser cuff gather
        (-0.305, 0.036, 0.038, 0.0,  0.000, 2.1, 3),  # rib-knit ankle cuff
        (-0.355, 0.038, 0.044, 0.0, -0.006, 2.1, 3),
    ]
    _bm_loft_z(bm_sh, sh_st, segs=24)
    # Realistic low-profile dark cushioned 2300 work sneaker (tonal knit upper, canvas heel counter, vulcanised rubber sole!)
    foot_st = [
        (-0.168, 0.028, 0.014, 0.0, -0.408, 2.1, 6),  # rounded rubber toe bumper
        (-0.135, 0.046, 0.024, 0.0, -0.400, 2.3, 3),  # tonal rib-knit toe box
        (-0.065, 0.052, 0.032, 0.0, -0.394, 2.3, 3),  # knit vamp
        (0.010,  0.048, 0.036, 0.0, -0.392, 2.3, 9),  # waxed-canvas heel counter!
        (0.072,  0.042, 0.030, 0.0, -0.396, 2.2, 9),
        (0.092,  0.024, 0.018, 0.0, -0.406, 2.0, 6),
    ]
    _bm_loft_y(bm_sh, foot_st, segs=22, z_split_mat=(-0.408, 6, 3))
    # Subtle muted-stone cushioned midsole + dark vulcanised rubber outsole touching Z=-0.42
    _bm_box(bm_sh, 0.092, 0.235, 0.013, 0.0, -0.038, -0.406, mat_idx=3, bevel=0.006)
    _bm_box(bm_sh, 0.096, 0.242, 0.010, 0.0, -0.038, -0.415, mat_idx=6, bevel=0.004)
    m_shin = _finish_mesh("Proto_HumRob_Shin", bm_sh, mlist)

    return {
        "torso": m_torso, "head": m_head, "uarm": m_uarm, "farm": m_farm,
        "thigh": m_thigh, "shin": m_shin,
    }


def _compute_hand_local_torso(
    shoulder_loc: tuple[float, float, float],
    arm_rot: tuple[float, float, float],
    forearm_rot: tuple[float, float, float],
) -> Vector:
    """Exact forward kinematics of the humanoid robot hand palm center in torso-local space."""
    from mathutils import Euler
    p_sh = Vector(shoulder_loc)
    m_arm = Euler(arm_rot, "XYZ").to_matrix()
    p_elb = p_sh + m_arm @ Vector((0.0, 0.0, -0.275))
    m_fa = m_arm @ Euler(forearm_rot, "XYZ").to_matrix()
    return p_elb + m_fa @ Vector((0.0, -0.012, -0.285))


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
    """Build a mature-2300 consumer/civic humanoid service robot (~1.60 m) visibly doing a job:
    roles = 'cafe_crate', 'serve_table', 'sweep', 'water_bed', 'walk_companion'."""
    coll = collection or get_collection("Robots")
    has_apron = role in ("cafe_crate", "serve_table")
    is_companion = role == "walk_companion"
    accent = rmats.ceramic_sage if livery == "sage" else (rmats.ceramic_ochre if livery == "ochre" else rmats.ceramic_slate)
    if has_apron:
        cover = rmats.fabric_oat
        gaiter = rmats.gaiter_oat
    elif is_companion:
        cover = rmats.fabric_stone
        gaiter = rmats.gaiter_oat
    elif livery == "sage":
        cover = rmats.fabric_olive
        gaiter = rmats.gaiter_sage
    elif livery == "ochre":
        cover = rmats.fabric_stone
        gaiter = rmats.gaiter_oat
    else:
        cover = rmats.fabric_slate
        gaiter = rmats.gaiter_slate

    meshes = _build_humanoid_meshes(rmats, accent, cover, gaiter, has_apron=has_apron, is_companion=is_companion)

    root = bpy.data.objects.new(name, None)
    link_obj(root, coll)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, heading)

    # Graceful ~1.60 m proportions (pelvis at 0.81 m, pebble head top at ~1.58 m)
    torso = _make_part(f"{name}_torso", meshes["torso"], root, (0.0, 0.0, 0.81), coll)
    head = _make_part(f"{name}_head", meshes["head"], torso, (0.0, 0.0, 0.505), coll)
    arm_l = _make_part(f"{name}_armL", meshes["uarm"], torso, (0.174, -0.002, 0.392), coll)
    forearm_l = _make_part(f"{name}_farmL", meshes["farm"], arm_l, (0.0, 0.0, -0.275), coll)
    arm_r = _make_part(f"{name}_armR", meshes["uarm"], torso, (-0.174, -0.002, 0.392), coll)
    forearm_r = _make_part(f"{name}_farmR", meshes["farm"], arm_r, (0.0, 0.0, -0.275), coll)
    thigh_l = _make_part(f"{name}_thighL", meshes["thigh"], torso, (0.086, 0.0, 0.0), coll)
    shin_l = _make_part(f"{name}_shinL", meshes["shin"], thigh_l, (0.0, 0.0, -0.39), coll)
    thigh_r = _make_part(f"{name}_thighR", meshes["thigh"], torso, (-0.086, 0.0, 0.0), coll)
    shin_r = _make_part(f"{name}_shinR", meshes["shin"], thigh_r, (0.0, 0.0, -0.39), coll)

    if role in ("walk_parcel", "cafe_crate"):
        # Slatted timber produce crate overflowing with leafy greens & tomatoes held cleanly in both hands!
        bm_p = bmesh.new()
        _bm_box(bm_p, 0.38, 0.27, 0.19, 0.0, -0.32, 0.20, mat_idx=0, bevel=0.008)
        _bm_box(bm_p, 0.34, 0.23, 0.10, 0.0, -0.32, 0.31, mat_idx=1, bevel=0.025)
        _bm_box(bm_p, 0.14, 0.14, 0.09, -0.08, -0.30, 0.34, mat_idx=2, bevel=0.022)
        _bm_box(bm_p, 0.12, 0.12, 0.08, 0.09, -0.34, 0.33, mat_idx=1, bevel=0.020)
        m_p = _finish_mesh(f"{name}_crate", bm_p, [rmats.wood_trim, rmats.produce_green, rmats.produce_tomato])
        _make_part(f"{name}_crate", m_p, torso, (0.0, 0.0, 0.0), coll)
    elif role == "serve_table":
        # Oiled-wood café tray carrying two ceramic cups & a small stoneware teapot!
        bm_tr = bmesh.new()
        _bm_cyl(bm_tr, 0.195, 0.185, 0.018, 0.0, -0.34, 0.24, segs=24, mat_idx=0)
        _bm_cyl(bm_tr, 0.036, 0.032, 0.068, -0.075, -0.33, 0.285, segs=14, mat_idx=1)
        _bm_cyl(bm_tr, 0.036, 0.032, 0.068, 0.070, -0.36, 0.285, segs=14, mat_idx=1)
        _bm_cyl(bm_tr, 0.055, 0.044, 0.105, 0.015, -0.27, 0.305, segs=16, mat_idx=2)
        m_tr = _finish_mesh(f"{name}_tray", bm_tr, [rmats.wood_trim, rmats.ceramic_warm, rmats.ceramic_sage])
        _make_part(f"{name}_tray", m_tr, torso, (0.0, 0.0, 0.0), coll)
    elif role == "sweep":
        # Crafted 2300 civic street broom (turned ash wood shaft, elastomer grip wraps, brushed-bronze
        # ferrule, warm-ceramic brush block, and fanned natural-fibre bristles) aligned EXACTLY through
        # both hands' FK palm positions in the working sweeping stance!
        p_hr = _compute_hand_local_torso((-0.174, -0.002, 0.392), (-0.34, -0.24, 0.10), (-1.12, 0.0, 0.0))
        p_hl = _compute_hand_local_torso((0.174, -0.002, 0.392), (-0.54, 0.22, -0.08), (-0.54, 0.0, 0.0))
        axis = (p_hl - p_hr).normalized()
        p_top = p_hr - axis * 0.24
        # Solve along shaft so broom bristles sweep cleanly on the granite rill at Z = 0.005 m
        t_head = (-0.615 - p_hr.z) / min(axis.z, -0.25)
        p_head = p_hr + axis * t_head

        bm_s = bmesh.new()
        # Turned ash-wood shaft
        _bm_strut(bm_s, tuple(p_top), tuple(p_head), 0.0145, 0.0135, segs=14, mat_idx=0)
        # Wrapped elastomer grip sleeves right inside both robot hands
        _bm_strut(bm_s, tuple(p_hr - axis * 0.06), tuple(p_hr + axis * 0.06), 0.0175, 0.0175, segs=14, mat_idx=3)
        _bm_strut(bm_s, tuple(p_hl - axis * 0.06), tuple(p_hl + axis * 0.06), 0.0175, 0.0175, segs=14, mat_idx=3)
        # Brushed-bronze cap & ferrule collar joining shaft to brush block
        _bm_strut(bm_s, tuple(p_top - axis * 0.02), tuple(p_top + axis * 0.015), 0.0155, 0.0155, segs=12, mat_idx=1)
        _bm_strut(bm_s, tuple(p_head - axis * 0.065), tuple(p_head + axis * 0.015), 0.018, 0.022, segs=14, mat_idx=1)
        # Sculpted warm-ceramic / ash-wood brush block + wide fanned natural-fibre bristles!
        bx, by, bz = p_head.x, p_head.y, p_head.z
        _bm_box(bm_s, 0.34, 0.064, 0.036, bx, by, bz - 0.012, mat_idx=2, bevel=0.010, rot_z=0.32)
        # Fanned natural-fibre street broom bristles touching the stone surface cleanly
        bristle_st = [
            (bz - 0.028, 0.162, 0.028, bx, by, 2.6, 4),
            (bz - 0.062, 0.182, 0.038, bx, by, 2.7, 4),
            (bz - 0.098, 0.198, 0.048, bx, by, 2.8, 4),
        ]
        _bm_loft_z(bm_s, bristle_st, segs=22)
        m_s = _finish_mesh(f"{name}_sweeper", bm_s, [rmats.wood_trim, rmats.guide_brass, rmats.ceramic_warm, rmats.rubber_worn, rmats.broom_bristle])
        _make_part(f"{name}_sweeper", m_s, torso, (0.0, 0.0, 0.0), coll)
    elif role in ("water_bed", "tend_planter"):
        # Compact municipal garden watering tank on back + slim brass-nozzle watering wand extended forward!
        bm_w = bmesh.new()
        _bm_cyl(bm_w, 0.075, 0.075, 0.28, 0.0, 0.175, 0.29, segs=16, mat_idx=1)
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
            # Natural dynamic weight-shifted working stance: left foot stepped forward, right foot braced back,
            # soft athletic knee bend, slight forward lean & torso twist into the sweep, head looking down at broom!
            sw = math.sin(1.40 * t_now + hr.phase)
            hr.torso.location.z = 0.772
            hr.torso.rotation_euler = (0.15, 0.025 * sw, 0.18 + 0.10 * sw)
            hr.head.rotation_euler = (0.24, 0.0, -0.10 + 0.06 * sw)
            hr.arm_r.rotation_euler = (-0.34, -0.24, 0.10)
            hr.forearm_r.rotation_euler = (-1.12, 0.0, 0.0)
            hr.arm_l.rotation_euler = (-0.54, 0.22, -0.08)
            hr.forearm_l.rotation_euler = (-0.54, 0.0, 0.0)
            hr.thigh_l.rotation_euler = (-0.42, 0.0, 0.08)
            hr.shin_l.rotation_euler = (0.40, 0.0, 0.0)
            hr.thigh_r.rotation_euler = (0.14, 0.0, -0.08)
            hr.shin_r.rotation_euler = (0.22, 0.0, 0.0)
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
