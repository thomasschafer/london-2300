"""CC0 Poly Haven PBR textures, London Portland-stone weathering, paving wear, and procedural sign/clock textures.

Downloads CC0 textures from Poly Haven on first use into assets/polyhaven/ (gitignored) so the
scene bootstraps identically on a fresh Linux GPU machine.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass

import bpy
from PIL import Image, ImageDraw, ImageFont

from .config import ASSETS_DIR, POLYHAVEN_CACHE_DIR

GENERATED_TEX_DIR = os.path.join(ASSETS_DIR, "generated")


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "london-2300-scene-builder/1.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return r.read()


def polyhaven_pbr_paths(asset: str, res: str = "1k") -> dict[str, str]:
    """Download (once) a CC0 Poly Haven PBR texture set into assets/polyhaven/<asset>/."""
    d = os.path.join(POLYHAVEN_CACHE_DIR, asset)
    os.makedirs(d, exist_ok=True)
    maps = {"diff": "Diffuse", "rough": "Rough", "nor": "nor_gl"}
    paths = {k: os.path.join(d, f"{asset}_{k}_{res}.jpg") for k in maps}
    if not all(os.path.exists(p) for p in paths.values()):
        print(f"Downloading CC0 Poly Haven texture '{asset}' ({res})...", flush=True)
        files = json.loads(_fetch_bytes(f"https://api.polyhaven.com/files/{asset}"))
        for k, key in maps.items():
            if key not in files:
                raise RuntimeError(f"Poly Haven asset {asset} missing {key} map")
            tmp = paths[k] + ".tmp"
            with open(tmp, "wb") as f:
                f.write(_fetch_bytes(files[key][res]["jpg"]["url"]))
            os.replace(tmp, paths[k])
    return paths


def polyhaven_hdri_path(asset: str, res: str = "2k") -> str:
    """Download (once) a CC0 Poly Haven HDRI (.hdr) into assets/polyhaven/<asset>/."""
    d = os.path.join(POLYHAVEN_CACHE_DIR, asset)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{asset}_{res}.hdr")
    if not os.path.exists(path):
        print(f"Downloading CC0 Poly Haven HDRI '{asset}' ({res})...", flush=True)
        files = json.loads(_fetch_bytes(f"https://api.polyhaven.com/files/{asset}"))
        url = files["hdri"][res]["hdr"]["url"]
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(_fetch_bytes(url))
        os.replace(tmp, path)
    return path


def _new_principled(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing, existing.node_tree, existing.node_tree.nodes["Principled BSDF"]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    return m, nt, bsdf


def _load_image_box(
    nt: bpy.types.NodeTree,
    path: str,
    vec_out,
    is_color: bool,
    blend: float = 0.25,
) -> bpy.types.Node:
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path, check_existing=True)
    tex.image.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    tex.projection = "BOX"
    tex.projection_blend = blend
    nt.links.new(vec_out, tex.inputs["Vector"])
    return tex


def _add_world_weathering_chain(
    nt: bpy.types.NodeTree,
    base_color_out,
    rough_out,
    *,
    ao_distance: float = 3.2,
    ao_soot_strength: float = 0.58,
    soot_rgb: tuple[float, float, float] = (0.09, 0.085, 0.08),
    bleach_rgb: tuple[float, float, float] | None = (0.76, 0.74, 0.69),
    bleach_strength: float = 0.28,
    base_grime_height: float = 1.9,
    base_grime_strength: float = 0.42,
    streak_strength: float = 0.34,
    replaced_block_strength: float = 0.0,
):
    """Layer realistic London weathering over any PBR albedo/roughness stream:
      1. Ambient Occlusion soot accumulation in crevices, under cornices, and inside porticoes
      2. Vertical rain streaks (soot drips vs bleached rain-washed patches)
      3. Ground-level splash grime & dampness (world Z = 0..base_grime_height)
      4. Optional occasional visibly newer replaced Portland stone blocks
    Returns (weathered_color_out, weathered_rough_out).
    """
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos_out = geom.outputs["Position"]

    cur_col = base_color_out

    # 1. Occasional visibly newer replaced Portland stone blocks (DESIGN.md)
    if replaced_block_strength > 0.0:
        sep_r = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(pos_out, sep_r.inputs["Vector"])
        sum_xy = nt.nodes.new("ShaderNodeMath")
        sum_xy.operation = "ADD"
        nt.links.new(sep_r.outputs["X"], sum_xy.inputs[0])
        nt.links.new(sep_r.outputs["Y"], sum_xy.inputs[1])
        comb_r = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(sum_xy.outputs["Value"], comb_r.inputs["X"])
        nt.links.new(sep_r.outputs["Z"], comb_r.inputs["Y"])

        # Brick node outputs distinct greyscale values per block when Color1/Color2 span 0..1
        blk = nt.nodes.new("ShaderNodeTexBrick")
        blk.offset = 0.5
        blk.inputs["Scale"].default_value = 0.85
        blk.inputs["Mortar Size"].default_value = 0.004
        blk.inputs["Brick Width"].default_value = 0.95
        blk.inputs["Row Height"].default_value = 0.48
        blk.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
        blk.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1.0)
        blk.inputs["Mortar"].default_value = (0.5, 0.5, 0.5, 1.0)
        nt.links.new(comb_r.outputs["Vector"], blk.inputs["Vector"])

        # Only top ~10% brightest random cells read as newer replacement stone
        rep_mask = nt.nodes.new("ShaderNodeMapRange")
        rep_mask.clamp = True
        rep_mask.inputs["From Min"].default_value = 0.86
        rep_mask.inputs["From Max"].default_value = 0.94
        rep_mask.inputs["To Min"].default_value = 0.0
        rep_mask.inputs["To Max"].default_value = replaced_block_strength
        nt.links.new(blk.outputs["Color"], rep_mask.inputs["Value"])

        mix_rep = nt.nodes.new("ShaderNodeMix")
        mix_rep.data_type = "RGBA"
        mix_rep.inputs["B"].default_value = (0.78, 0.74, 0.66, 1.0)
        nt.links.new(rep_mask.outputs["Result"], mix_rep.inputs["Factor"])
        nt.links.new(cur_col, mix_rep.inputs["A"])
        cur_col = mix_rep.outputs["Result"]

    # 2. Rain-bleached sugary patches (exposed surfaces)
    if bleach_rgb is not None and bleach_strength > 0.0:
        b_noise = nt.nodes.new("ShaderNodeTexNoise")
        b_noise.inputs["Scale"].default_value = 0.16
        b_noise.inputs["Detail"].default_value = 6.0
        b_noise.inputs["Roughness"].default_value = 0.65
        nt.links.new(pos_out, b_noise.inputs["Vector"])

        b_fac = nt.nodes.new("ShaderNodeMapRange")
        b_fac.clamp = True
        b_fac.inputs["From Min"].default_value = 0.50
        b_fac.inputs["From Max"].default_value = 0.76
        b_fac.inputs["To Min"].default_value = 0.0
        b_fac.inputs["To Max"].default_value = bleach_strength
        nt.links.new(b_noise.outputs["Fac"], b_fac.inputs["Value"])

        mix_b = nt.nodes.new("ShaderNodeMix")
        mix_b.data_type = "RGBA"
        mix_b.inputs["B"].default_value = (*bleach_rgb, 1.0)
        nt.links.new(b_fac.outputs["Result"], mix_b.inputs["Factor"])
        nt.links.new(cur_col, mix_b.inputs["A"])
        cur_col = mix_b.outputs["Result"]

    # 3. Vertical soot/rain streaks
    if streak_strength > 0.0:
        s_map = nt.nodes.new("ShaderNodeMapping")
        s_map.inputs["Scale"].default_value = (0.55, 0.55, 0.07)
        nt.links.new(pos_out, s_map.inputs["Vector"])
        s_noise = nt.nodes.new("ShaderNodeTexNoise")
        s_noise.inputs["Scale"].default_value = 1.9
        s_noise.inputs["Detail"].default_value = 7.0
        s_noise.inputs["Roughness"].default_value = 0.68
        nt.links.new(s_map.outputs["Vector"], s_noise.inputs["Vector"])

        s_fac = nt.nodes.new("ShaderNodeMapRange")
        s_fac.clamp = True
        s_fac.inputs["From Min"].default_value = 0.46
        s_fac.inputs["From Max"].default_value = 0.76
        s_fac.inputs["To Min"].default_value = 0.0
        s_fac.inputs["To Max"].default_value = streak_strength
        nt.links.new(s_noise.outputs["Fac"], s_fac.inputs["Value"])

        mix_s = nt.nodes.new("ShaderNodeMix")
        mix_s.data_type = "RGBA"
        mix_s.inputs["B"].default_value = (*soot_rgb, 1.0)
        nt.links.new(s_fac.outputs["Result"], mix_s.inputs["Factor"])
        nt.links.new(cur_col, mix_s.inputs["A"])
        cur_col = mix_s.outputs["Result"]

    # 4. Ambient Occlusion soot in sheltered recesses, cornices, porticoes, column flutes
    if ao_soot_strength > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = ao_distance

        ao_inv = nt.nodes.new("ShaderNodeMapRange")
        ao_inv.clamp = True
        ao_inv.inputs["From Min"].default_value = 0.25
        ao_inv.inputs["From Max"].default_value = 0.92
        ao_inv.inputs["To Min"].default_value = ao_soot_strength
        ao_inv.inputs["To Max"].default_value = 0.0
        nt.links.new(ao.outputs["AO"], ao_inv.inputs["Value"])

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.inputs["B"].default_value = (*soot_rgb, 1.0)
        nt.links.new(ao_inv.outputs["Result"], mix_ao.inputs["Factor"])
        nt.links.new(cur_col, mix_ao.inputs["A"])
        cur_col = mix_ao.outputs["Result"]

    # 5. Ground-level splash grime (world Z = 0..base_grime_height)
    cur_rough = rough_out
    if base_grime_strength > 0.0:
        sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(pos_out, sep_z.inputs["Vector"])

        g_noise = nt.nodes.new("ShaderNodeTexNoise")
        g_noise.inputs["Scale"].default_value = 1.4
        g_noise.inputs["Detail"].default_value = 5.0
        nt.links.new(pos_out, g_noise.inputs["Vector"])

        z_pert = nt.nodes.new("ShaderNodeMath")
        z_pert.operation = "ADD"
        nt.links.new(sep_z.outputs["Z"], z_pert.inputs[0])
        n_scale = nt.nodes.new("ShaderNodeMath")
        n_scale.operation = "MULTIPLY"
        n_scale.inputs[1].default_value = 0.85
        nt.links.new(g_noise.outputs["Fac"], n_scale.inputs[0])
        nt.links.new(n_scale.outputs["Value"], z_pert.inputs[1])

        g_fac = nt.nodes.new("ShaderNodeMapRange")
        g_fac.clamp = True
        g_fac.inputs["From Min"].default_value = 0.15
        g_fac.inputs["From Max"].default_value = base_grime_height
        g_fac.inputs["To Min"].default_value = base_grime_strength
        g_fac.inputs["To Max"].default_value = 0.0
        nt.links.new(z_pert.outputs["Value"], g_fac.inputs["Value"])

        mix_g = nt.nodes.new("ShaderNodeMix")
        mix_g.data_type = "RGBA"
        mix_g.inputs["B"].default_value = (0.11, 0.105, 0.095, 1.0)
        nt.links.new(g_fac.outputs["Result"], mix_g.inputs["Factor"])
        nt.links.new(cur_col, mix_g.inputs["A"])
        cur_col = mix_g.outputs["Result"]

        # Slightly raise roughness in grimy lower band
        r_add = nt.nodes.new("ShaderNodeMath")
        r_add.operation = "ADD"
        r_add.use_clamp = True
        nt.links.new(rough_out, r_add.inputs[0])
        r_boost = nt.nodes.new("ShaderNodeMath")
        r_boost.operation = "MULTIPLY"
        r_boost.inputs[1].default_value = 0.18
        nt.links.new(g_fac.outputs["Result"], r_boost.inputs[0])
        nt.links.new(r_boost.outputs["Value"], r_add.inputs[1])
        cur_rough = r_add.outputs["Value"]

    return cur_col, cur_rough


def make_pbr_weathered_material(
    name: str,
    polyhaven_asset: str,
    scale: float = 0.35,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rough_mult: float = 1.0,
    normal_strength: float = 0.85,
    res: str = "1k",
    **weather_kw,
) -> bpy.types.Material:
    """Real CC0 Poly Haven PBR texture set (world-space box projected) + London weathering chain."""
    paths = polyhaven_pbr_paths(polyhaven_asset, res=res)
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(geom.outputs["Position"], mp.inputs["Vector"])

    diff = _load_image_box(nt, paths["diff"], mp.outputs["Vector"], is_color=True)
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False)
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False)

    # Apply tint to PBR diffuse
    col_out = diff.outputs["Color"]
    if tint != (1.0, 1.0, 1.0):
        t_mix = nt.nodes.new("ShaderNodeMix")
        t_mix.data_type = "RGBA"
        t_mix.blend_type = "MULTIPLY"
        t_mix.inputs["Factor"].default_value = 1.0
        t_mix.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(col_out, t_mix.inputs["A"])
        col_out = t_mix.outputs["Result"]

    # Scale roughness
    r_mul = nt.nodes.new("ShaderNodeMath")
    r_mul.operation = "MULTIPLY"
    r_mul.use_clamp = True
    r_mul.inputs[1].default_value = rough_mult
    nt.links.new(rough.outputs["Color"], r_mul.inputs[0])

    # Layer London weathering
    w_col, w_rough = _add_world_weathering_chain(nt, col_out, r_mul.outputs["Value"], **weather_kw)
    nt.links.new(w_col, bsdf.inputs["Base Color"])
    nt.links.new(w_rough, bsdf.inputs["Roughness"])

    # Normal map
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = normal_strength
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_worn_paving_pbr(
    name: str,
    polyhaven_asset: str,
    scale: float,
    tint: tuple[float, float, float],
    stain_rgb: tuple[float, float, float],
    rough_range: tuple[float, float] = (0.48, 0.88),
    normal_strength: float = 0.9,
) -> bpy.types.Material:
    """Real CC0 PBR paving with irregular slab/sett tonal variation, foot-traffic wear, and damp stains."""
    paths = polyhaven_pbr_paths(polyhaven_asset, res="1k")
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Subtle low-frequency UV warp breaks up rigid tiling across large piazzas
    warp_noise = nt.nodes.new("ShaderNodeTexNoise")
    warp_noise.inputs["Scale"].default_value = 0.06
    warp_noise.inputs["Detail"].default_value = 3.0
    nt.links.new(pos, warp_noise.inputs["Vector"])

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(pos, mp.inputs["Vector"])

    diff = _load_image_box(nt, paths["diff"], mp.outputs["Vector"], is_color=True, blend=0.15)
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False, blend=0.15)
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False, blend=0.15)

    # Tint base paving albedo
    t_mix = nt.nodes.new("ShaderNodeMix")
    t_mix.data_type = "RGBA"
    t_mix.blend_type = "MULTIPLY"
    t_mix.inputs["Factor"].default_value = 1.0
    t_mix.inputs["B"].default_value = (*tint, 1.0)
    nt.links.new(diff.outputs["Color"], t_mix.inputs["A"])

    # Multi-scale macro staining & foot-traffic darkening (breaks up CG uniformity)
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.08
    macro.inputs["Detail"].default_value = 7.0
    macro.inputs["Roughness"].default_value = 0.68
    nt.links.new(pos, macro.inputs["Vector"])

    # Secondary smaller stain blotches (gum/rainwater/leaf-tannin wear)
    stains = nt.nodes.new("ShaderNodeTexNoise")
    stains.inputs["Scale"].default_value = 0.42
    stains.inputs["Detail"].default_value = 6.0
    stains.inputs["Roughness"].default_value = 0.72
    nt.links.new(pos, stains.inputs["Vector"])

    stain_fac = nt.nodes.new("ShaderNodeMapRange")
    stain_fac.clamp = True
    stain_fac.inputs["From Min"].default_value = 0.44
    stain_fac.inputs["From Max"].default_value = 0.76
    stain_fac.inputs["To Min"].default_value = 0.0
    stain_fac.inputs["To Max"].default_value = 0.45
    nt.links.new(macro.outputs["Fac"], stain_fac.inputs["Value"])

    m_stain = nt.nodes.new("ShaderNodeMix")
    m_stain.data_type = "RGBA"
    m_stain.inputs["B"].default_value = (*stain_rgb, 1.0)
    nt.links.new(stain_fac.outputs["Result"], m_stain.inputs["Factor"])
    nt.links.new(t_mix.outputs["Result"], m_stain.inputs["A"])

    # Local smaller blotches
    blotch_fac = nt.nodes.new("ShaderNodeMapRange")
    blotch_fac.clamp = True
    blotch_fac.inputs["From Min"].default_value = 0.56
    blotch_fac.inputs["From Max"].default_value = 0.80
    blotch_fac.inputs["To Min"].default_value = 0.0
    blotch_fac.inputs["To Max"].default_value = 0.25
    nt.links.new(stains.outputs["Fac"], blotch_fac.inputs["Value"])

    m_blotch = nt.nodes.new("ShaderNodeMix")
    m_blotch.data_type = "RGBA"
    m_blotch.inputs["B"].default_value = (*(c * 0.62 for c in stain_rgb), 1.0)
    nt.links.new(blotch_fac.outputs["Result"], m_blotch.inputs["Factor"])
    nt.links.new(m_stain.outputs["Result"], m_blotch.inputs["A"])

    # AO darkening where paving meets walls/steps/plinths
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 1.6
    ao_fac = nt.nodes.new("ShaderNodeMapRange")
    ao_fac.clamp = True
    ao_fac.inputs["From Min"].default_value = 0.25
    ao_fac.inputs["From Max"].default_value = 0.90
    ao_fac.inputs["To Min"].default_value = 0.48
    ao_fac.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_fac.inputs["Value"])

    m_ao = nt.nodes.new("ShaderNodeMix")
    m_ao.data_type = "RGBA"
    m_ao.inputs["B"].default_value = (0.10, 0.095, 0.09, 1.0)
    nt.links.new(ao_fac.outputs["Result"], m_ao.inputs["Factor"])
    nt.links.new(m_blotch.outputs["Result"], m_ao.inputs["A"])
    nt.links.new(m_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Worn sheen variation: pedestrian paths slightly smoother, stains rougher
    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["From Min"].default_value = 0.15
    r_map.inputs["From Max"].default_value = 0.90
    r_map.inputs["To Min"].default_value = rough_range[0]
    r_map.inputs["To Max"].default_value = rough_range[1]
    nt.links.new(rough.outputs["Color"], r_map.inputs["Value"])

    r_mod = nt.nodes.new("ShaderNodeMath")
    r_mod.operation = "MULTIPLY"
    r_mod.use_clamp = True
    nt.links.new(r_map.outputs["Result"], r_mod.inputs[0])
    r_var = nt.nodes.new("ShaderNodeMapRange")
    r_var.clamp = True
    r_var.inputs["From Min"].default_value = 0.30
    r_var.inputs["From Max"].default_value = 0.72
    r_var.inputs["To Min"].default_value = 0.78
    r_var.inputs["To Max"].default_value = 1.18
    nt.links.new(macro.outputs["Fac"], r_var.inputs["Value"])
    nt.links.new(r_var.outputs["Result"], r_mod.inputs[1])
    nt.links.new(r_mod.outputs["Value"], bsdf.inputs["Roughness"])

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = normal_strength
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_striped_poultry_stone(name: str = "no1_poultry_striped") -> bpy.types.Material:
    """No 1 Poultry's banded pink & yellow sandstone with real stone PBR normal + 300 years of weathering."""
    paths = polyhaven_pbr_paths("concrete_wall_006", res="1k")
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.35, 0.35, 0.35)
    nt.links.new(pos, mp.inputs["Vector"])
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False)
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False)

    # Sharp horizontal pink / yellow sandstone courses (~1.3m period)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 0.44
    wave.inputs["Distortion"].default_value = 0.06
    nt.links.new(pos, wave.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.46, 0.22, 0.17, 1.0)  # weathered pink sandstone
    ramp.color_ramp.elements[1].position = 0.48
    ramp.color_ramp.elements[1].color = (0.59, 0.45, 0.24, 1.0)  # warm ochre-yellow sandstone
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])

    r_mul = nt.nodes.new("ShaderNodeMath")
    r_mul.operation = "MULTIPLY"
    r_mul.use_clamp = True
    r_mul.inputs[1].default_value = 1.05
    nt.links.new(rough.outputs["Color"], r_mul.inputs[0])

    w_col, w_rough = _add_world_weathering_chain(
        nt,
        ramp.outputs["Color"],
        r_mul.outputs["Value"],
        ao_distance=2.5,
        ao_soot_strength=0.50,
        bleach_rgb=(0.68, 0.56, 0.40),
        bleach_strength=0.18,
        base_grime_height=2.0,
        base_grime_strength=0.45,
        streak_strength=0.32,
    )
    nt.links.new(w_col, bsdf.inputs["Base Color"])
    nt.links.new(w_rough, bsdf.inputs["Roughness"])

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.65
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _find_serif_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/System/Library/Fonts/Supplemental/Baskerville.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def generate_royal_exchange_inscription() -> tuple[str, str]:
    """Generate crisp albedo + bump textures for the Royal Exchange frieze inscription."""
    os.makedirs(GENERATED_TEX_DIR, exist_ok=True)
    col_path = os.path.join(GENERATED_TEX_DIR, "royal_exchange_frieze_col.png")
    bump_path = os.path.join(GENERATED_TEX_DIR, "royal_exchange_frieze_bump.png")
    if os.path.exists(col_path) and os.path.exists(bump_path):
        return col_path, bump_path

    w, h = 2048, 220
    text = "THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"
    col_img = Image.new("RGB", (w, h), (168, 160, 145))
    bump_img = Image.new("L", (w, h), 205)

    draw_c = ImageDraw.Draw(col_img)
    draw_b = ImageDraw.Draw(bump_img)

    # Subtle horizontal moulded frieze borders
    for y in (12, 18, h - 18, h - 12):
        draw_c.line([(20, y), (w - 20, y)], fill=(125, 118, 108), width=3)
        draw_b.line([(20, y), (w - 20, y)], fill=120, width=3)

    font = _find_serif_font(56)
    bbox = draw_c.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (w - tw) // 2
    ty = (h - th) // 2 - 4

    # Soft dark recessed engraving shadow + carved Roman capitals
    draw_c.text((tx + 2, ty + 2), text, fill=(52, 48, 44), font=font)
    draw_c.text((tx, ty), text, fill=(76, 70, 64), font=font)
    draw_b.text((tx, ty), text, fill=35, font=font)

    col_img.save(col_path)
    bump_img.save(bump_path)
    return col_path, bump_path


def generate_clock_face(filename: str, bg_rgb: tuple[int, int, int], ring_rgb: tuple[int, int, int], hand_rgb: tuple[int, int, int]) -> str:
    """Generate a crisp 10:30 classical/postmodern architectural clock dial texture."""
    os.makedirs(GENERATED_TEX_DIR, exist_ok=True)
    path = os.path.join(GENERATED_TEX_DIR, filename)
    if os.path.exists(path):
        return path

    sz = 512
    img = Image.new("RGB", (sz, sz), bg_rgb)
    draw = ImageDraw.Draw(img)
    cx, cy = sz // 2, sz // 2
    r_outer = 238
    draw.ellipse((cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer), outline=ring_rgb, width=16)
    draw.ellipse((cx - 196, cy - 196, cx + 196, cy + 196), outline=ring_rgb, width=4)

    font = _find_serif_font(34)
    numerals = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
    for i, num in enumerate(numerals):
        ang = math.radians(i * 30 - 90)
        rx = cx + int(162 * math.cos(ang))
        ry = cy + int(162 * math.sin(ang))
        bb = draw.textbbox((0, 0), num, font=font)
        draw.text((rx - (bb[2] - bb[0]) // 2, ry - (bb[3] - bb[1]) // 2), num, fill=ring_rgb, font=font)
        # Minute tick
        x0, y0 = cx + int(202 * math.cos(ang)), cy + int(202 * math.sin(ang))
        x1, y1 = cx + int(222 * math.cos(ang)), cy + int(222 * math.sin(ang))
        draw.line([(x0, y0), (x1, y1)], fill=ring_rgb, width=5)

    # Hands set to ~10:30 AM (June morning!)
    hour_ang = math.radians((10.5 / 12.0) * 360.0 - 90.0)
    min_ang = math.radians((30.0 / 60.0) * 360.0 - 90.0)
    draw.line([(cx, cy), (cx + int(108 * math.cos(hour_ang)), cy + int(108 * math.sin(hour_ang)))], fill=hand_rgb, width=14)
    draw.line([(cx, cy), (cx + int(158 * math.cos(min_ang)), cy + int(158 * math.sin(min_ang)))], fill=hand_rgb, width=9)
    draw.ellipse((cx - 14, cy - 14, cx + 14, cy + 14), fill=hand_rgb)

    img.save(path)
    return path


def make_frieze_inscription_mat() -> bpy.types.Material:
    """UV-mapped weathered Portland stone frieze with engraved Royal Exchange inscription."""
    col_path, bump_path = generate_royal_exchange_inscription()
    m, nt, bsdf = _new_principled("royal_exchange_inscription")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = bpy.data.images.load(col_path, check_existing=True)
    t_col.image.colorspace_settings.name = "sRGB"
    t_col.extension = "CLIP"
    nt.links.new(tc.outputs["UV"], t_col.inputs["Vector"])

    t_bmp = nt.nodes.new("ShaderNodeTexImage")
    t_bmp.image = bpy.data.images.load(bump_path, check_existing=True)
    t_bmp.image.colorspace_settings.name = "Non-Color"
    t_bmp.extension = "CLIP"
    nt.links.new(tc.outputs["UV"], t_bmp.inputs["Vector"])

    # Add subtle AO soot weathering over the inscription stone
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 2.4
    ao_fac = nt.nodes.new("ShaderNodeMapRange")
    ao_fac.clamp = True
    ao_fac.inputs["From Min"].default_value = 0.3
    ao_fac.inputs["From Max"].default_value = 0.92
    ao_fac.inputs["To Min"].default_value = 0.45
    ao_fac.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_fac.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (0.10, 0.095, 0.09, 1.0)
    nt.links.new(ao_fac.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(t_col.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.82
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.04
    nt.links.new(t_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_clock_mat(name: str, filename: str, bg_rgb, ring_rgb, hand_rgb) -> bpy.types.Material:
    path = generate_clock_face(filename, bg_rgb, ring_rgb, hand_rgb)
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path, check_existing=True)
    tex.image.colorspace_settings.name = "sRGB"
    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.35
    return m


def make_architectural_glass(name: str, tint: tuple[float, float, float], rough: float = 0.06) -> bpy.types.Material:
    """Realistic dark reflective architectural glazing (shows warm sky reflections + dark interior depth)."""
    m, nt, bsdf = _new_principled(name)
    bsdf.inputs["Base Color"].default_value = (*tint, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = 0.12
    bsdf.inputs["IOR"].default_value = 1.52
    bsdf.inputs["Coat Weight"].default_value = 0.65
    bsdf.inputs["Coat Roughness"].default_value = 0.03

    # Subtle glass pane wave warp (real architectural panes aren't laser-flat mirrors)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 0.6
    n.inputs["Detail"].default_value = 2.0
    nt.links.new(geom.outputs["Position"], n.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.015
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_simple_weathered_metal(
    name: str,
    rgb: tuple[float, float, float],
    patina_rgb: tuple[float, float, float],
    rough: float = 0.45,
    metal: float = 0.72,
) -> bpy.types.Material:
    """Weathered bronze, verdigris copper, or dark architectural ironwork with AO patina."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.8
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 1.2

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*rgb, 1.0)
    mix.inputs["B"].default_value = (*patina_rgb, 1.0)
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.inputs["B"].default_value = (*(c * 0.45 for c in rgb), 1.0)
    inv = nt.nodes.new("ShaderNodeMapRange")
    inv.clamp = True
    inv.inputs["From Min"].default_value = 0.25
    inv.inputs["From Max"].default_value = 0.90
    inv.inputs["To Min"].default_value = 0.55
    inv.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], inv.inputs["Value"])
    nt.links.new(inv.outputs["Result"], mix_ao.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m


def make_foliage_mat(name: str, rgb1: tuple[float, float, float], rgb2: tuple[float, float, float]) -> bpy.types.Material:
    """Matte sunlit Mediterranean/urban foliage for balcony planters, green roofs, and tower sky gardens."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.8
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*rgb1, 1.0)
    mix.inputs["B"].default_value = (*rgb2, 1.0)
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.72
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.18
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.05
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_awning_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    """Matte woven sun-shading fabric for ground-floor café/shopfront awnings."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 2.2
    nt.links.new(geom.outputs["Position"], wave.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*rgb, 1.0)
    mix.inputs["B"].default_value = (*(c * 0.84 for c in rgb), 1.0)
    nt.links.new(wave.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88
    return m


def make_distant_facade_material(
    name: str,
    wall_rgb: tuple[float, float, float],
    window_rgb: tuple[float, float, float] = (0.025, 0.032, 0.042),
    floor_h: float = 3.8,
    bay_w: float = 3.2,
    window_ratio: float = 0.40,
    rough: float = 0.84,
) -> bpy.types.Material:
    """Lightweight procedural facade for distant context blocks (>180 m from camera)."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])

    add_xy = nt.nodes.new("ShaderNodeMath"); add_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], add_xy.inputs[0]); nt.links.new(sep.outputs["Y"], add_xy.inputs[1])

    mod_x = nt.nodes.new("ShaderNodeMath"); mod_x.operation = "WRAP"
    mod_x.inputs[1].default_value = 0.0; mod_x.inputs[2].default_value = bay_w
    nt.links.new(add_xy.outputs["Value"], mod_x.inputs[0])

    mod_z = nt.nodes.new("ShaderNodeMath"); mod_z.operation = "WRAP"
    mod_z.inputs[1].default_value = 0.0; mod_z.inputs[2].default_value = floor_h
    nt.links.new(sep.outputs["Z"], mod_z.inputs[0])

    norm_x = nt.nodes.new("ShaderNodeMath"); norm_x.operation = "DIVIDE"; norm_x.inputs[1].default_value = bay_w
    nt.links.new(mod_x.outputs["Value"], norm_x.inputs[0])
    norm_z = nt.nodes.new("ShaderNodeMath"); norm_z.operation = "DIVIDE"; norm_z.inputs[1].default_value = floor_h
    nt.links.new(mod_z.outputs["Value"], norm_z.inputs[0])

    mx = 0.5 * (1.0 - window_ratio)
    gt_x = nt.nodes.new("ShaderNodeMath"); gt_x.operation = "GREATER_THAN"; gt_x.inputs[1].default_value = mx
    lt_x = nt.nodes.new("ShaderNodeMath"); lt_x.operation = "LESS_THAN"; lt_x.inputs[1].default_value = 1.0 - mx
    nt.links.new(norm_x.outputs["Value"], gt_x.inputs[0]); nt.links.new(norm_x.outputs["Value"], lt_x.inputs[0])
    in_x = nt.nodes.new("ShaderNodeMath"); in_x.operation = "MULTIPLY"
    nt.links.new(gt_x.outputs["Value"], in_x.inputs[0]); nt.links.new(lt_x.outputs["Value"], in_x.inputs[1])

    gt_z = nt.nodes.new("ShaderNodeMath"); gt_z.operation = "GREATER_THAN"; gt_z.inputs[1].default_value = 0.32
    lt_z = nt.nodes.new("ShaderNodeMath"); lt_z.operation = "LESS_THAN"; lt_z.inputs[1].default_value = 0.80
    nt.links.new(norm_z.outputs["Value"], gt_z.inputs[0]); nt.links.new(norm_z.outputs["Value"], lt_z.inputs[0])
    in_z = nt.nodes.new("ShaderNodeMath"); in_z.operation = "MULTIPLY"
    nt.links.new(gt_z.outputs["Value"], in_z.inputs[0]); nt.links.new(lt_z.outputs["Value"], in_z.inputs[1])

    win = nt.nodes.new("ShaderNodeMath"); win.operation = "MULTIPLY"
    nt.links.new(in_x.outputs["Value"], win.inputs[0]); nt.links.new(in_z.outputs["Value"], win.inputs[1])

    col = nt.nodes.new("ShaderNodeMix"); col.data_type = "RGBA"
    col.inputs["A"].default_value = (*wall_rgb, 1.0)
    col.inputs["B"].default_value = (*window_rgb, 1.0)
    nt.links.new(win.outputs["Value"], col.inputs["Factor"])
    nt.links.new(col.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    return m


def make_simple_mat(name: str, rgb: tuple[float, float, float], rough: float = 0.65, metal: float = 0.0) -> bpy.types.Material:
    m, _, bsdf = _new_principled(name)
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m


@dataclass
class MaterialPalette:
    portland_clean: bpy.types.Material
    portland_weathered: bpy.types.Material
    portland_dark: bpy.types.Material
    portland_column: bpy.types.Material
    royal_exchange_inscription: bpy.types.Material
    poultry_clock: bpy.types.Material
    royal_exchange_clock: bpy.types.Material
    poultry_striped: bpy.types.Material
    poultry_trim: bpy.types.Material
    york_stone: bpy.types.Material
    granite_setts: bpy.types.Material
    drainage_stone: bpy.types.Material
    roof_slate: bpy.types.Material
    roof_copper: bpy.types.Material
    bronze_patina: bpy.types.Material
    dark_iron: bpy.types.Material
    dark_glass: bpy.types.Material
    shopfront_glass: bpy.types.Material
    solar_tile: bpy.types.Material
    timber_fins: bpy.types.Material
    terracotta_wall: bpy.types.Material
    reclaimed_brick: bpy.types.Material
    warm_limestone: bpy.types.Material
    pale_concrete: bpy.types.Material
    warm_sandstone: bpy.types.Material
    foliage_planter: bpy.types.Material
    foliage_skygarden: bpy.types.Material
    awnings: list[bpy.types.Material]
    sky_tower_frame: bpy.types.Material
    sky_tower_core: bpy.types.Material
    infill_solid_walls: list[bpy.types.Material]
    infill_facades: list[bpy.types.Material]


def make_portland_ashlar_pbr(
    name: str,
    tint: tuple[float, float, float],
    *,
    ao_distance: float = 1.6,
    ao_soot_strength: float = 0.34,
    bleach_strength: float = 0.28,
    base_grime_height: float = 1.6,
    base_grime_strength: float = 0.34,
    streak_strength: float = 0.30,
    replaced_block_strength: float = 0.42,
    ashlar_mortar_strength: float = 0.14,
    block_scale: float = 1.05,
) -> bpy.types.Material:
    """Dressed London Portland limestone: fine PBR limestone grain + crisp ashlar stone courses,
    rain-bleached faces, subtle AO soot under ledges, vertical rain streaks, base splash grime,
    and occasional visibly newer replacement Portland stone blocks."""
    paths = polyhaven_pbr_paths("concrete_wall_006", res="1k")
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.36, 0.36, 0.36)
    nt.links.new(pos, mp.inputs["Vector"])

    diff = _load_image_box(nt, paths["diff"], mp.outputs["Vector"], is_color=True)
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False)
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False)

    # Lift concrete_wall_006's dark diffuse texture (~0.32 linear) into authentic bright London Portland limestone
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 0.65
    hsv.inputs["Value"].default_value = 1.95
    nt.links.new(diff.outputs["Color"], hsv.inputs["Color"])

    # Tint lifted stone base into warm-cool London Portland limestone
    t_mix = nt.nodes.new("ShaderNodeMix")
    t_mix.data_type = "RGBA"
    t_mix.blend_type = "MULTIPLY"
    t_mix.inputs["Factor"].default_value = 1.0
    t_mix.inputs["B"].default_value = (*tint, 1.0)
    nt.links.new(hsv.outputs["Color"], t_mix.inputs["A"])
    col_out = t_mix.outputs["Result"]

    # Dressed ashlar stone-to-stone variation & subtle mortar seams (no medieval rubble look!)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])
    sum_xy = nt.nodes.new("ShaderNodeMath"); sum_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], sum_xy.inputs[0]); nt.links.new(sep.outputs["Y"], sum_xy.inputs[1])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sum_xy.outputs["Value"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Y"])

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = block_scale
    brick.inputs["Mortar Size"].default_value = 0.008
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Brick Width"].default_value = 0.92
    brick.inputs["Row Height"].default_value = 0.44
    brick.inputs["Color1"].default_value = (0.94, 0.93, 0.90, 1.0)
    brick.inputs["Color2"].default_value = (1.06, 1.04, 1.00, 1.0)
    brick.inputs["Mortar"].default_value = (0.70, 0.68, 0.65, 1.0)
    nt.links.new(comb.outputs["Vector"], brick.inputs["Vector"])

    if ashlar_mortar_strength > 0.0:
        ash_mix = nt.nodes.new("ShaderNodeMix")
        ash_mix.data_type = "RGBA"
        ash_mix.blend_type = "MULTIPLY"
        ash_mix.inputs["Factor"].default_value = 0.85
        nt.links.new(col_out, ash_mix.inputs["A"])
        nt.links.new(brick.outputs["Color"], ash_mix.inputs["B"])
        col_out = ash_mix.outputs["Result"]

    r_mul = nt.nodes.new("ShaderNodeMath")
    r_mul.operation = "MULTIPLY"
    r_mul.use_clamp = True
    r_mul.inputs[1].default_value = 1.02
    nt.links.new(rough.outputs["Color"], r_mul.inputs[0])

    w_col, w_rough = _add_world_weathering_chain(
        nt,
        col_out,
        r_mul.outputs["Value"],
        ao_distance=ao_distance,
        ao_soot_strength=ao_soot_strength,
        soot_rgb=(0.14, 0.135, 0.13),
        bleach_rgb=(0.86, 0.84, 0.79),
        bleach_strength=bleach_strength,
        base_grime_height=base_grime_height,
        base_grime_strength=base_grime_strength,
        streak_strength=streak_strength,
        replaced_block_strength=replaced_block_strength,
    )
    nt.links.new(w_col, bsdf.inputs["Base Color"])
    nt.links.new(w_rough, bsdf.inputs["Roughness"])

    # Combine fine limestone normal map + subtle dressed ashlar joint bump
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.38
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    if ashlar_mortar_strength > 0.0:
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = ashlar_mortar_strength
        bump.inputs["Distance"].default_value = 0.015
        bump.invert = True
        nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(nm.outputs["Normal"], bump.inputs["Normal"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def build_materials() -> MaterialPalette:
    """Create and return the shared Chunk 2 PBR + London weathering material palette."""
    # Dressed London Portland limestone (authentic luminous pale cream-grey limestone with subtle replacement blocks)
    portland_clean = make_portland_ashlar_pbr(
        "portland_clean",
        tint=(0.94, 0.91, 0.85),
        ao_distance=1.4,
        ao_soot_strength=0.24,
        bleach_strength=0.26,
        base_grime_height=1.4,
        base_grime_strength=0.28,
        streak_strength=0.20,
        replaced_block_strength=0.14,
        ashlar_mortar_strength=0.12,
    )
    portland_weathered = make_portland_ashlar_pbr(
        "portland_weathered",
        tint=(0.84, 0.81, 0.75),
        ao_distance=1.8,
        ao_soot_strength=0.32,
        bleach_strength=0.30,
        base_grime_height=1.6,
        base_grime_strength=0.34,
        streak_strength=0.28,
        replaced_block_strength=0.18,
        ashlar_mortar_strength=0.15,
    )
    portland_dark = make_portland_ashlar_pbr(
        "portland_dark",
        tint=(0.64, 0.62, 0.57),
        ao_distance=1.6,
        ao_soot_strength=0.34,
        bleach_strength=0.12,
        base_grime_height=1.8,
        base_grime_strength=0.36,
        streak_strength=0.22,
        replaced_block_strength=0.08,
        ashlar_mortar_strength=0.20,
        block_scale=0.88,
    )
    # Smooth carved Portland stone for fluted columns, capitals & sculptures
    portland_column = make_portland_ashlar_pbr(
        "portland_column",
        tint=(0.96, 0.93, 0.87),
        ao_distance=0.65,
        ao_soot_strength=0.20,
        bleach_strength=0.25,
        base_grime_height=1.1,
        base_grime_strength=0.22,
        streak_strength=0.20,
        replaced_block_strength=0.0,
        ashlar_mortar_strength=0.0,
    )

    poultry_striped = make_striped_poultry_stone("no1_poultry_striped")
    poultry_trim = make_pbr_weathered_material(
        "no1_poultry_trim",
        "concrete_wall_006",
        scale=0.40,
        tint=(0.68, 0.52, 0.32),
        rough_mult=1.05,
        normal_strength=0.65,
        ao_distance=2.4,
        ao_soot_strength=0.48,
        bleach_rgb=None,
        base_grime_height=1.8,
        base_grime_strength=0.40,
        streak_strength=0.28,
    )

    # Real CC0 PBR paving with irregular staining, foot-traffic wear & edge AO
    york_stone = make_worn_paving_pbr(
        "york_stone_paving",
        "stone_tiles_02",
        scale=0.26,
        tint=(0.88, 0.84, 0.76),
        stain_rgb=(0.30, 0.28, 0.24),
        rough_range=(0.50, 0.88),
        normal_strength=0.80,
    )
    granite_setts = make_worn_paving_pbr(
        "granite_setts",
        "cobblestone_floor_04",
        scale=0.58,
        tint=(0.62, 0.61, 0.59),
        stain_rgb=(0.18, 0.18, 0.17),
        rough_range=(0.44, 0.84),
        normal_strength=1.05,
    )
    drainage_stone = make_simple_mat("drainage_stone", (0.16, 0.16, 0.15), rough=0.68)

    roof_slate = make_pbr_weathered_material(
        "roof_slate",
        "roof_slates_02",
        scale=0.45,
        tint=(0.42, 0.44, 0.48),
        rough_mult=0.95,
        normal_strength=0.85,
        ao_soot_strength=0.30,
        bleach_rgb=None,
        base_grime_strength=0.0,
        streak_strength=0.15,
    )
    roof_copper = make_simple_weathered_metal("roof_copper_patina", (0.17, 0.34, 0.28), (0.28, 0.46, 0.38), rough=0.54, metal=0.52)
    bronze_patina = make_simple_weathered_metal("bronze_patina", (0.10, 0.14, 0.11), (0.18, 0.28, 0.22), rough=0.42, metal=0.76)
    dark_iron = make_simple_weathered_metal("dark_iron", (0.07, 0.075, 0.08), (0.14, 0.13, 0.12), rough=0.48, metal=0.78)

    dark_glass = make_architectural_glass("dark_glass", (0.025, 0.036, 0.045), rough=0.06)
    shopfront_glass = make_architectural_glass("shopfront_glass", (0.04, 0.042, 0.038), rough=0.05)
    # 2300 photovoltaic surfaces that read as dark glazed architectural tiles
    solar_tile = make_architectural_glass("solar_tile", (0.03, 0.042, 0.068), rough=0.14)

    # 2300 infill real PBR materials (for 3D-detailed nearby buildings)
    terracotta_wall = make_pbr_weathered_material(
        "infill_terracotta_pbr",
        "clay_plaster",
        scale=0.35,
        tint=(0.56, 0.30, 0.20),
        rough_mult=1.08,
        normal_strength=0.72,
        ao_soot_strength=0.50,
        bleach_rgb=(0.64, 0.42, 0.32),
        bleach_strength=0.15,
        base_grime_height=1.7,
        base_grime_strength=0.42,
        streak_strength=0.30,
    )
    reclaimed_brick = make_pbr_weathered_material(
        "infill_reclaimed_brick_pbr",
        "brick_wall_001",
        scale=0.52,
        tint=(0.68, 0.54, 0.46),
        rough_mult=1.05,
        normal_strength=0.95,
        ao_soot_strength=0.55,
        bleach_rgb=None,
        base_grime_height=1.9,
        base_grime_strength=0.48,
        streak_strength=0.28,
    )
    warm_limestone = make_pbr_weathered_material(
        "infill_limestone_pbr",
        "white_sandstone_blocks_02",
        scale=0.40,
        tint=(0.74, 0.69, 0.59),
        rough_mult=1.06,
        normal_strength=0.68,
        ao_soot_strength=0.52,
        bleach_rgb=(0.80, 0.77, 0.70),
        bleach_strength=0.22,
        base_grime_height=1.8,
        base_grime_strength=0.42,
        streak_strength=0.30,
        replaced_block_strength=0.30,
    )
    pale_concrete = make_pbr_weathered_material(
        "infill_concrete_pbr",
        "concrete_wall_006",
        scale=0.30,
        tint=(0.74, 0.72, 0.68),
        rough_mult=1.02,
        normal_strength=0.65,
        ao_soot_strength=0.52,
        bleach_rgb=(0.78, 0.77, 0.74),
        bleach_strength=0.20,
        base_grime_height=1.8,
        base_grime_strength=0.44,
        streak_strength=0.32,
    )
    warm_sandstone = make_pbr_weathered_material(
        "infill_sandstone_pbr",
        "sandstone_blocks_04",
        scale=0.42,
        tint=(0.74, 0.60, 0.44),
        rough_mult=1.08,
        normal_strength=0.78,
        ao_soot_strength=0.54,
        bleach_rgb=(0.78, 0.68, 0.55),
        bleach_strength=0.18,
        base_grime_height=1.8,
        base_grime_strength=0.44,
        streak_strength=0.30,
    )
    timber_fins = make_pbr_weathered_material(
        "engineered_timber_pbr",
        "brown_planks_03",
        scale=0.55,
        tint=(0.72, 0.58, 0.42),
        rough_mult=1.02,
        normal_strength=0.75,
        ao_soot_strength=0.42,
        bleach_rgb=(0.64, 0.57, 0.48),
        bleach_strength=0.18,
        base_grime_height=1.2,
        base_grime_strength=0.30,
        streak_strength=0.18,
    )

    foliage_planter = make_foliage_mat("foliage_planter", (0.11, 0.21, 0.08), (0.20, 0.30, 0.13))
    foliage_skygarden = make_foliage_mat("foliage_skygarden", (0.13, 0.22, 0.11), (0.20, 0.29, 0.16))

    awnings = [
        make_awning_mat("awning_terracotta", (0.42, 0.18, 0.13)),
        make_awning_mat("awning_olive", (0.20, 0.25, 0.17)),
        make_awning_mat("awning_cream", (0.62, 0.57, 0.48)),
        make_awning_mat("awning_slate", (0.17, 0.21, 0.25)),
        make_awning_mat("awning_ochre", (0.50, 0.37, 0.19)),
    ]

    # Calm 2300 eastern super-tall materials: muted warm stone/bronze lattice + soft dark-tinted core
    sky_tower_frame = make_simple_mat("sky_tower_frame", (0.24, 0.235, 0.225), rough=0.80)
    sky_tower_core = make_architectural_glass("sky_tower_core", (0.07, 0.085, 0.095), rough=0.28)

    # Solid wall pool for 3D-detailed nearby context buildings
    infill_solid_walls = [
        warm_limestone,
        terracotta_wall,
        reclaimed_brick,
        warm_sandstone,
        pale_concrete,
        timber_fins,
    ]

    # Lightweight procedural facades for far-away context buildings (>180 m)
    infill_facades = [
        make_distant_facade_material("dist_limestone", (0.46, 0.43, 0.37)),
        make_distant_facade_material("dist_terracotta", (0.40, 0.23, 0.17)),
        make_distant_facade_material("dist_brick", (0.33, 0.20, 0.16)),
        make_distant_facade_material("dist_timber", (0.40, 0.31, 0.23)),
        make_distant_facade_material("dist_concrete", (0.48, 0.46, 0.43)),
        make_distant_facade_material("dist_sandstone", (0.47, 0.38, 0.29)),
    ]

    royal_exchange_inscription = make_frieze_inscription_mat()
    poultry_clock = make_clock_mat(
        "no1_poultry_clock",
        "no1_poultry_clock.png",
        bg_rgb=(36, 36, 38),
        ring_rgb=(218, 196, 146),
        hand_rgb=(235, 215, 165),
    )
    royal_exchange_clock = make_clock_mat(
        "royal_exchange_clock",
        "royal_exchange_clock.png",
        bg_rgb=(225, 218, 204),
        ring_rgb=(34, 34, 36),
        hand_rgb=(28, 28, 30),
    )

    return MaterialPalette(
        portland_clean=portland_clean,
        portland_weathered=portland_weathered,
        portland_dark=portland_dark,
        portland_column=portland_column,
        royal_exchange_inscription=royal_exchange_inscription,
        poultry_clock=poultry_clock,
        royal_exchange_clock=royal_exchange_clock,
        poultry_striped=poultry_striped,
        poultry_trim=poultry_trim,
        york_stone=york_stone,
        granite_setts=granite_setts,
        drainage_stone=drainage_stone,
        roof_slate=roof_slate,
        roof_copper=roof_copper,
        bronze_patina=bronze_patina,
        dark_iron=dark_iron,
        dark_glass=dark_glass,
        shopfront_glass=shopfront_glass,
        solar_tile=solar_tile,
        timber_fins=timber_fins,
        terracotta_wall=terracotta_wall,
        reclaimed_brick=reclaimed_brick,
        warm_limestone=warm_limestone,
        pale_concrete=pale_concrete,
        warm_sandstone=warm_sandstone,
        foliage_planter=foliage_planter,
        foliage_skygarden=foliage_skygarden,
        awnings=awnings,
        sky_tower_frame=sky_tower_frame,
        sky_tower_core=sky_tower_core,
        infill_solid_walls=infill_solid_walls,
        infill_facades=infill_facades,
    )
