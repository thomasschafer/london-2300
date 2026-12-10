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
    # Kept very subtle (8-12% cleaner lift, aligned with ashlar courses) so repairs never read as glitches.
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

        blk = nt.nodes.new("ShaderNodeTexBrick")
        blk.offset = 0.5
        blk.inputs["Scale"].default_value = 1.05
        blk.inputs["Mortar Size"].default_value = 0.008
        blk.inputs["Brick Width"].default_value = 0.92
        blk.inputs["Row Height"].default_value = 0.44
        blk.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
        blk.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1.0)
        blk.inputs["Mortar"].default_value = (0.5, 0.5, 0.5, 1.0)
        nt.links.new(comb_r.outputs["Vector"], blk.inputs["Vector"])

        rep_mask = nt.nodes.new("ShaderNodeMapRange")
        rep_mask.clamp = True
        rep_mask.inputs["From Min"].default_value = 0.89
        rep_mask.inputs["From Max"].default_value = 0.96
        rep_mask.inputs["To Min"].default_value = 0.0
        rep_mask.inputs["To Max"].default_value = replaced_block_strength
        nt.links.new(blk.outputs["Color"], rep_mask.inputs["Value"])

        mix_rep = nt.nodes.new("ShaderNodeMix")
        mix_rep.data_type = "RGBA"
        mix_rep.inputs["B"].default_value = (0.85, 0.82, 0.75, 1.0)
        nt.links.new(rep_mask.outputs["Result"], mix_rep.inputs["Factor"])
        nt.links.new(cur_col, mix_rep.inputs["A"])
        cur_col = mix_rep.outputs["Result"]

    # 2. Rain-bleached sugary patches (exposed surfaces) & macro mottled stone variation
    if bleach_rgb is not None and bleach_strength > 0.0:
        b_noise = nt.nodes.new("ShaderNodeTexNoise")
        b_noise.inputs["Scale"].default_value = 0.14
        b_noise.inputs["Detail"].default_value = 6.0
        b_noise.inputs["Roughness"].default_value = 0.65
        nt.links.new(pos_out, b_noise.inputs["Vector"])

        b_fac = nt.nodes.new("ShaderNodeMapRange")
        b_fac.clamp = True
        b_fac.inputs["From Min"].default_value = 0.46
        b_fac.inputs["From Max"].default_value = 0.66
        b_fac.inputs["To Min"].default_value = 0.0
        b_fac.inputs["To Max"].default_value = bleach_strength
        nt.links.new(b_noise.outputs["Fac"], b_fac.inputs["Value"])

        mix_b = nt.nodes.new("ShaderNodeMix")
        mix_b.data_type = "RGBA"
        mix_b.inputs["B"].default_value = (*bleach_rgb, 1.0)
        nt.links.new(b_fac.outputs["Result"], mix_b.inputs["Factor"])
        nt.links.new(cur_col, mix_b.inputs["A"])
        cur_col = mix_b.outputs["Result"]

    # 3. Vertical soot/rain-drip streaks (two-scale vertical noise tuned to Blender Perlin [0.35..0.68] range)
    if streak_strength > 0.0:
        # Broad rain-wash / soot-drip bands across masonry facades
        s_map = nt.nodes.new("ShaderNodeMapping")
        s_map.inputs["Scale"].default_value = (0.75, 0.75, 0.075)
        nt.links.new(pos_out, s_map.inputs["Vector"])
        s_noise = nt.nodes.new("ShaderNodeTexNoise")
        s_noise.inputs["Scale"].default_value = 2.4
        s_noise.inputs["Detail"].default_value = 8.0
        s_noise.inputs["Roughness"].default_value = 0.68
        nt.links.new(s_map.outputs["Vector"], s_noise.inputs["Vector"])

        # Fine sharp runoff streaks (under sills, ledges & rustication channels)
        f_map = nt.nodes.new("ShaderNodeMapping")
        f_map.inputs["Scale"].default_value = (1.85, 1.85, 0.14)
        nt.links.new(pos_out, f_map.inputs["Vector"])
        f_noise = nt.nodes.new("ShaderNodeTexNoise")
        f_noise.inputs["Scale"].default_value = 3.2
        f_noise.inputs["Detail"].default_value = 7.0
        f_noise.inputs["Roughness"].default_value = 0.70
        nt.links.new(f_map.outputs["Vector"], f_noise.inputs["Vector"])

        # Combine broad & fine streaks
        s_comb = nt.nodes.new("ShaderNodeMix")
        s_comb.data_type = "FLOAT"
        s_comb.inputs["Factor"].default_value = 0.42
        nt.links.new(s_noise.outputs["Fac"], s_comb.inputs["A"])
        nt.links.new(f_noise.outputs["Fac"], s_comb.inputs["B"])

        s_fac = nt.nodes.new("ShaderNodeMapRange")
        s_fac.clamp = True
        s_fac.inputs["From Min"].default_value = 0.45
        s_fac.inputs["From Max"].default_value = 0.61
        s_fac.inputs["To Min"].default_value = 0.0
        s_fac.inputs["To Max"].default_value = streak_strength
        nt.links.new(s_comb.outputs["Result"], s_fac.inputs["Value"])

        mix_s = nt.nodes.new("ShaderNodeMix")
        mix_s.data_type = "RGBA"
        mix_s.inputs["B"].default_value = (*soot_rgb, 1.0)
        nt.links.new(s_fac.outputs["Result"], mix_s.inputs["Factor"])
        nt.links.new(cur_col, mix_s.inputs["A"])
        cur_col = mix_s.outputs["Result"]

    # 4. Ambient Occlusion soot in sheltered recesses, under cornices, ledges, capitals & porticoes
    if ao_soot_strength > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = ao_distance

        ao_inv = nt.nodes.new("ShaderNodeMapRange")
        ao_inv.clamp = True
        ao_inv.inputs["From Min"].default_value = 0.22
        ao_inv.inputs["From Max"].default_value = 0.90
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
    col_path = os.path.join(GENERATED_TEX_DIR, "royal_exchange_frieze_col_v2.png")
    bump_path = os.path.join(GENERATED_TEX_DIR, "royal_exchange_frieze_bump_v2.png")
    if os.path.exists(col_path) and os.path.exists(bump_path):
        return col_path, bump_path

    w, h = 2048, 220
    text = "THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"
    col_img = Image.new("RGB", (w, h), (226, 220, 206))
    bump_img = Image.new("L", (w, h), 205)

    draw_c = ImageDraw.Draw(col_img)
    draw_b = ImageDraw.Draw(bump_img)

    # Subtle horizontal moulded frieze borders
    for y in (12, 18, h - 18, h - 12):
        draw_c.line([(20, y), (w - 20, y)], fill=(172, 165, 152), width=3)
        draw_b.line([(20, y), (w - 20, y)], fill=120, width=3)

    font = _find_serif_font(56)
    bbox = draw_c.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (w - tw) // 2
    ty = (h - th) // 2 - 4

    # Soft dark recessed engraving shadow + carved Roman capitals
    draw_c.text((tx + 2, ty + 2), text, fill=(78, 73, 66), font=font)
    draw_c.text((tx, ty), text, fill=(104, 98, 88), font=font)
    draw_b.text((tx, ty), text, fill=35, font=font)

    col_img.save(col_path)
    bump_img.save(bump_path)
    return col_path, bump_path


def generate_bank_station_sign() -> str:
    """Generate a weathered heritage enamel 'BANK / UNDERGROUND' roundel plaque."""
    os.makedirs(GENERATED_TEX_DIR, exist_ok=True)
    path = os.path.join(GENERATED_TEX_DIR, "bank_station_roundel.png")
    if os.path.exists(path):
        return path

    sz = 512
    img = Image.new("RGB", (sz, sz), (232, 226, 214))
    draw = ImageDraw.Draw(img)
    cx, cy = sz // 2, sz // 2
    # Weathered heritage London crimson ring & navy bar
    draw.ellipse((cx - 210, cy - 210, cx + 210, cy + 210), fill=(158, 36, 30))
    draw.ellipse((cx - 134, cy - 134, cx + 134, cy + 134), fill=(232, 226, 214))
    draw.rectangle((18, cy - 48, sz - 18, cy + 48), fill=(24, 44, 92))
    font = _find_serif_font(62)
    text = "BANK"
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((cx - tw // 2, cy - th // 2 - 6), text, fill=(238, 234, 224), font=font)
    img.save(path)
    return path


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
    ao.inputs["Distance"].default_value = 1.6
    ao_fac = nt.nodes.new("ShaderNodeMapRange")
    ao_fac.clamp = True
    ao_fac.inputs["From Min"].default_value = 0.14
    ao_fac.inputs["From Max"].default_value = 0.68
    ao_fac.inputs["To Min"].default_value = 0.28
    ao_fac.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_fac.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (0.18, 0.175, 0.165, 1.0)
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


def make_churchyard_lawn_mat(name: str = "churchyard_lawn") -> bpy.types.Material:
    """Sun-dappled summer London park turf for St Paul's Churchyard lawns (Clip C only).
    Combines macro dry/lush grass patches, subtle mowing variation, fine blade-scale noise,
    contact AO darkening along kerbs/blankets/trees, and crisp multi-scale grass bump."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Macro summer lawn patches (lush green vs slightly sun-warmed dry June patches)
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.22
    macro.inputs["Detail"].default_value = 5.0
    macro.inputs["Roughness"].default_value = 0.65
    nt.links.new(pos, macro.inputs["Vector"])

    # Medium turf clumping
    med = nt.nodes.new("ShaderNodeTexNoise")
    med.inputs["Scale"].default_value = 2.6
    med.inputs["Detail"].default_value = 7.0
    med.inputs["Roughness"].default_value = 0.72
    nt.links.new(pos, med.inputs["Vector"])

    # Fine individual grass-blade grain
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 24.0
    fine.inputs["Detail"].default_value = 10.0
    fine.inputs["Roughness"].default_value = 0.85
    nt.links.new(pos, fine.inputs["Vector"])

    # Base lush turf vs sun-warmed olive-straw grass
    mix_macro = nt.nodes.new("ShaderNodeMix")
    mix_macro.data_type = "RGBA"
    mix_macro.inputs["A"].default_value = (0.075, 0.155, 0.042, 1.0)
    mix_macro.inputs["B"].default_value = (0.185, 0.215, 0.075, 1.0)
    macro_ramp = nt.nodes.new("ShaderNodeMapRange")
    macro_ramp.clamp = True
    macro_ramp.inputs["From Min"].default_value = 0.34
    macro_ramp.inputs["From Max"].default_value = 0.72
    nt.links.new(macro.outputs["Fac"], macro_ramp.inputs["Value"])
    nt.links.new(macro_ramp.outputs["Result"], mix_macro.inputs["Factor"])

    # High-frequency blade-to-blade colour speckle (breaks up CG smoothness completely!)
    mix_blade = nt.nodes.new("ShaderNodeMix")
    mix_blade.data_type = "RGBA"
    mix_blade.inputs["B"].default_value = (0.048, 0.095, 0.028, 1.0)
    blade_fac = nt.nodes.new("ShaderNodeMapRange")
    blade_fac.clamp = True
    blade_fac.inputs["From Min"].default_value = 0.25
    blade_fac.inputs["From Max"].default_value = 0.75
    blade_fac.inputs["To Min"].default_value = 0.0
    blade_fac.inputs["To Max"].default_value = 0.52
    nt.links.new(fine.outputs["Fac"], blade_fac.inputs["Value"])
    nt.links.new(blade_fac.outputs["Result"], mix_blade.inputs["Factor"])
    nt.links.new(mix_macro.outputs["Result"], mix_blade.inputs["A"])

    # Contact AO darkening around stone kerbs, picnic blankets, benches & tree trunks
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 1.4
    ao_inv = nt.nodes.new("ShaderNodeMapRange")
    ao_inv.clamp = True
    ao_inv.inputs["From Min"].default_value = 0.20
    ao_inv.inputs["From Max"].default_value = 0.92
    ao_inv.inputs["To Min"].default_value = 0.55
    ao_inv.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_inv.inputs["Value"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.inputs["B"].default_value = (0.035, 0.062, 0.022, 1.0)
    nt.links.new(ao_inv.outputs["Result"], mix_ao.inputs["Factor"])
    nt.links.new(mix_blade.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Matte grass roughness with subtle variation
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.76
    rough_map.inputs["To Max"].default_value = 0.94
    nt.links.new(med.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.14

    # Combined medium + fine grass blade bump so raking morning sunlight catches turf grain
    h_mix = nt.nodes.new("ShaderNodeMath")
    h_mix.operation = "MULTIPLY_ADD"
    h_mix.inputs[1].default_value = 0.65
    nt.links.new(fine.outputs["Fac"], h_mix.inputs[0])
    nt.links.new(med.outputs["Fac"], h_mix.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.72
    bump.inputs["Distance"].default_value = 0.06
    nt.links.new(h_mix.outputs["Value"], bump.inputs["Height"])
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
    portland_sculpture: bpy.types.Material
    stpauls_portland_wall: bpy.types.Material
    stpauls_portland_trim: bpy.types.Material
    royal_exchange_inscription: bpy.types.Material
    poultry_clock: bpy.types.Material
    royal_exchange_clock: bpy.types.Material
    bank_station_sign: bpy.types.Material
    poultry_striped: bpy.types.Material
    poultry_trim: bpy.types.Material
    york_stone: bpy.types.Material
    granite_setts: bpy.types.Material
    drainage_stone: bpy.types.Material
    roof_slate: bpy.types.Material
    roof_copper: bpy.types.Material
    lead_dome: bpy.types.Material
    gilded_gold: bpy.types.Material
    churchyard_lawn: bpy.types.Material
    churchyard_path: bpy.types.Material
    churchyard_flowerbed: bpy.types.Material
    bronze_patina: bpy.types.Material
    bronze_satin: bpy.types.Material
    dark_iron: bpy.types.Material
    cast_iron_grate: bpy.types.Material
    dark_glass: bpy.types.Material
    shopfront_glass: bpy.types.Material
    solar_tile: bpy.types.Material
    timber_fins: bpy.types.Material
    bench_timber: bpy.types.Material
    terracotta_wall: bpy.types.Material
    reclaimed_brick: bpy.types.Material
    warm_limestone: bpy.types.Material
    pale_concrete: bpy.types.Material
    warm_sandstone: bpy.types.Material
    foliage_planter: bpy.types.Material
    foliage_skygarden: bpy.types.Material
    bark_london_plane: bpy.types.Material
    bark_mediterranean: bpy.types.Material
    leaf_london_plane: bpy.types.Material
    leaf_holm_oak: bpy.types.Material
    leaf_stone_pine: bpy.types.Material
    leaf_olive: bpy.types.Material
    leaf_rain_garden: bpy.types.Material
    soil_mulch: bpy.types.Material
    shade_sails: list[bpy.types.Material]
    walbrook_water: bpy.types.Material
    walbrook_bed: bpy.types.Material
    puddle_water: bpy.types.Material
    cafe_table_top: bpy.types.Material
    cafe_chair_metal: bpy.types.Material
    cafe_ceramic: bpy.types.Material
    robot_body: bpy.types.Material
    robot_trim: bpy.types.Material
    robot_rubber: bpy.types.Material
    awnings: list[bpy.types.Material]
    sky_tower_facade: bpy.types.Material
    sky_tower_frame: bpy.types.Material
    sky_tower_core: bpy.types.Material
    # 2300 Vertical City (supertall mountain range, sky bridges, elevated parks, wind turbines)
    supertall_pv_skin: bpy.types.Material
    supertall_adaptive_warm: bpy.types.Material
    supertall_adaptive_cool: bpy.types.Material
    supertall_adaptive_timber: bpy.types.Material
    supertall_composite_dark: bpy.types.Material
    supertall_mineral_pale: bpy.types.Material
    supertall_timber_hybrid: bpy.types.Material
    supertall_bronze_alloy: bpy.types.Material
    supertall_forest_foliage: bpy.types.Material
    supertall_turbine_white: bpy.types.Material
    vertiport_deck: bpy.types.Material
    # 2300 Air Traffic (eVTOL air taxis, cargo drones, garden-tending drones)
    aircraft_hull_light: bpy.types.Material
    aircraft_hull_cargo: bpy.types.Material
    aircraft_hull_garden: bpy.types.Material
    aircraft_canopy: bpy.types.Material
    aircraft_carbon: bpy.types.Material
    aircraft_nav_white: bpy.types.Material
    aircraft_nav_amber: bpy.types.Material
    infill_solid_walls: list[bpy.types.Material]
    infill_facades: list[bpy.types.Material]


def make_york_stone_paving(name: str = "york_stone_paving") -> bpy.types.Material:
    """Authentic London York-stone pedestrian paving: large worn rectangular sandstone slabs
    (0.92 m x 0.60 m running bond), subtle slab-to-slab buff-grey tone & height unevenness,
    fine sandstone grain, permeable dark joints, foot-traffic sheen, stains, and sparse damp patches."""
    paths = polyhaven_pbr_paths("concrete_wall_006", res="1k")
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Fine sandstone micro-grain & normal (box projected)
    mp_fine = nt.nodes.new("ShaderNodeMapping")
    mp_fine.inputs["Scale"].default_value = (0.85, 0.85, 0.85)
    nt.links.new(pos, mp_fine.inputs["Vector"])
    grain_diff = _load_image_box(nt, paths["diff"], mp_fine.outputs["Vector"], is_color=True, blend=0.20)
    grain_rough = _load_image_box(nt, paths["rough"], mp_fine.outputs["Vector"], is_color=False, blend=0.20)
    grain_nor = _load_image_box(nt, paths["nor"], mp_fine.outputs["Vector"], is_color=False, blend=0.20)

    # World-XY rectangular York-stone slab layout with subtle organic hand-laid jitter
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])
    comb_xy = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb_xy.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb_xy.inputs["Y"])

    # Slight edge-wear wobble along joints (prevents laser-straight CG gridlines)
    edge_wobble = nt.nodes.new("ShaderNodeTexNoise")
    edge_wobble.inputs["Scale"].default_value = 3.2
    edge_wobble.inputs["Detail"].default_value = 4.0
    nt.links.new(pos, edge_wobble.inputs["Vector"])

    wob_mix = nt.nodes.new("ShaderNodeMix")
    wob_mix.data_type = "VECTOR"
    wob_mix.inputs["Factor"].default_value = 0.014
    nt.links.new(comb_xy.outputs["Vector"], wob_mix.inputs["A"])
    nt.links.new(edge_wobble.outputs["Color"], wob_mix.inputs["B"])

    slabs = nt.nodes.new("ShaderNodeTexBrick")
    slabs.offset = 0.5
    slabs.inputs["Scale"].default_value = 1.0
    slabs.inputs["Mortar Size"].default_value = 0.016
    slabs.inputs["Mortar Smooth"].default_value = 0.30
    slabs.inputs["Bias"].default_value = -0.08
    slabs.inputs["Brick Width"].default_value = 1.15
    slabs.inputs["Row Height"].default_value = 0.72
    # Worn warm buff-grey London York sandstone slabs (never bright bathroom tile!)
    slabs.inputs["Color1"].default_value = (0.31, 0.29, 0.245, 1.0)
    slabs.inputs["Color2"].default_value = (0.45, 0.42, 0.36, 1.0)
    slabs.inputs["Mortar"].default_value = (0.14, 0.135, 0.125, 1.0)
    nt.links.new(wob_mix.outputs["Result"], slabs.inputs["Vector"])

    # Remap fine stone grain around 0.85..1.12 so slabs have authentic sandstone grit & flecking
    g_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(grain_diff.outputs["Color"], g_bw.inputs["Color"])
    g_rng = nt.nodes.new("ShaderNodeMapRange")
    g_rng.clamp = True
    g_rng.inputs["From Min"].default_value = 0.15
    g_rng.inputs["From Max"].default_value = 0.65
    g_rng.inputs["To Min"].default_value = 0.85
    g_rng.inputs["To Max"].default_value = 1.12
    nt.links.new(g_bw.outputs["Val"], g_rng.inputs["Value"])

    col_grain = nt.nodes.new("ShaderNodeMix")
    col_grain.data_type = "RGBA"
    col_grain.blend_type = "MULTIPLY"
    col_grain.inputs["Factor"].default_value = 1.0
    nt.links.new(slabs.outputs["Color"], col_grain.inputs["A"])
    nt.links.new(g_rng.outputs["Result"], col_grain.inputs["B"])

    # Macro foot-traffic wear & varied urban staining (tuned to Blender noise [0.35..0.68] range!)
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.085
    macro.inputs["Detail"].default_value = 6.0
    macro.inputs["Roughness"].default_value = 0.65
    nt.links.new(pos, macro.inputs["Vector"])

    stains = nt.nodes.new("ShaderNodeTexNoise")
    stains.inputs["Scale"].default_value = 0.52
    stains.inputs["Detail"].default_value = 6.0
    stains.inputs["Roughness"].default_value = 0.72
    nt.links.new(pos, stains.inputs["Vector"])

    m_fac = nt.nodes.new("ShaderNodeMapRange")
    m_fac.clamp = True
    m_fac.inputs["From Min"].default_value = 0.44
    m_fac.inputs["From Max"].default_value = 0.64
    m_fac.inputs["To Min"].default_value = 0.0
    m_fac.inputs["To Max"].default_value = 0.44
    nt.links.new(macro.outputs["Fac"], m_fac.inputs["Value"])

    mix_macro = nt.nodes.new("ShaderNodeMix")
    mix_macro.data_type = "RGBA"
    mix_macro.inputs["B"].default_value = (0.20, 0.19, 0.165, 1.0)
    nt.links.new(m_fac.outputs["Result"], mix_macro.inputs["Factor"])
    nt.links.new(col_grain.outputs["Result"], mix_macro.inputs["A"])

    # Smaller dark stains (coffee/leaf-tannin/scuffs)
    s_fac = nt.nodes.new("ShaderNodeMapRange")
    s_fac.clamp = True
    s_fac.inputs["From Min"].default_value = 0.53
    s_fac.inputs["From Max"].default_value = 0.67
    s_fac.inputs["To Min"].default_value = 0.0
    s_fac.inputs["To Max"].default_value = 0.34
    nt.links.new(stains.outputs["Fac"], s_fac.inputs["Value"])

    mix_st = nt.nodes.new("ShaderNodeMix")
    mix_st.data_type = "RGBA"
    mix_st.inputs["B"].default_value = (0.12, 0.115, 0.105, 1.0)
    nt.links.new(s_fac.outputs["Result"], mix_st.inputs["Factor"])
    nt.links.new(mix_macro.outputs["Result"], mix_st.inputs["A"])

    # Occasional subtle damp / spilt-water patches (darkened stone + low roughness specular reflection)
    damp_n = nt.nodes.new("ShaderNodeTexNoise")
    damp_n.inputs["Scale"].default_value = 0.22
    damp_n.inputs["Detail"].default_value = 5.0
    damp_n.inputs["Roughness"].default_value = 0.60
    nt.links.new(pos, damp_n.inputs["Vector"])

    damp_mask = nt.nodes.new("ShaderNodeMapRange")
    damp_mask.clamp = True
    damp_mask.inputs["From Min"].default_value = 0.72
    damp_mask.inputs["From Max"].default_value = 0.78
    damp_mask.inputs["To Min"].default_value = 0.0
    damp_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(damp_n.outputs["Fac"], damp_mask.inputs["Value"])

    mix_damp = nt.nodes.new("ShaderNodeMix")
    mix_damp.data_type = "RGBA"
    mix_damp.blend_type = "MULTIPLY"
    mix_damp.inputs["B"].default_value = (0.58, 0.58, 0.58, 1.0)
    nt.links.new(damp_mask.outputs["Result"], mix_damp.inputs["Factor"])
    nt.links.new(mix_st.outputs["Result"], mix_damp.inputs["A"])

    # AO darkening where paving meets walls/plinths/planters
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 1.2
    ao_fac = nt.nodes.new("ShaderNodeMapRange")
    ao_fac.clamp = True
    ao_fac.inputs["From Min"].default_value = 0.15
    ao_fac.inputs["From Max"].default_value = 0.78
    ao_fac.inputs["To Min"].default_value = 0.38
    ao_fac.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_fac.inputs["Value"])

    m_ao = nt.nodes.new("ShaderNodeMix")
    m_ao.data_type = "RGBA"
    m_ao.inputs["B"].default_value = (0.16, 0.155, 0.145, 1.0)
    nt.links.new(ao_fac.outputs["Result"], m_ao.inputs["Factor"])
    nt.links.new(mix_damp.outputs["Result"], m_ao.inputs["A"])
    nt.links.new(m_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness: worn sandstone sheen (0.54..0.84) dropping to glossy wet (0.09) on damp patches
    r_base = nt.nodes.new("ShaderNodeMapRange")
    r_base.clamp = True
    r_base.inputs["From Min"].default_value = 0.20
    r_base.inputs["From Max"].default_value = 0.85
    r_base.inputs["To Min"].default_value = 0.54
    r_base.inputs["To Max"].default_value = 0.84
    nt.links.new(grain_rough.outputs["Color"], r_base.inputs["Value"])

    r_wet = nt.nodes.new("ShaderNodeMix")
    r_wet.data_type = "FLOAT"
    r_wet.inputs["B"].default_value = 0.09
    nt.links.new(damp_mask.outputs["Result"], r_wet.inputs["Factor"])
    nt.links.new(r_base.outputs["Result"], r_wet.inputs["A"])
    nt.links.new(r_wet.outputs["Result"], bsdf.inputs["Roughness"])

    coat_scale = nt.nodes.new("ShaderNodeMath")
    coat_scale.operation = "MULTIPLY"
    coat_scale.inputs[1].default_value = 0.75
    nt.links.new(damp_mask.outputs["Result"], coat_scale.inputs[0])
    nt.links.new(coat_scale.outputs["Value"], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = 0.04

    # Normal chain: fine sandstone micro-normal + riven surface undulation + recessed rectangular slab joints
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.42
    nt.links.new(grain_nor.outputs["Color"], nm.inputs["Color"])

    # Subtle per-slab unevenness & riven sandstone height bump
    riven = nt.nodes.new("ShaderNodeTexNoise")
    riven.inputs["Scale"].default_value = 1.8
    riven.inputs["Detail"].default_value = 5.0
    nt.links.new(pos, riven.inputs["Vector"])

    # Combine slab tone (gives subtle per-slab step height!) + riven undulation
    slab_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(slabs.outputs["Color"], slab_bw.inputs["Color"])

    bump_riven = nt.nodes.new("ShaderNodeBump")
    bump_riven.inputs["Strength"].default_value = 0.22
    bump_riven.inputs["Distance"].default_value = 0.015
    nt.links.new(riven.outputs["Fac"], bump_riven.inputs["Height"])
    nt.links.new(nm.outputs["Normal"], bump_riven.inputs["Normal"])

    bump_joint = nt.nodes.new("ShaderNodeBump")
    bump_joint.inputs["Strength"].default_value = 0.46
    bump_joint.inputs["Distance"].default_value = 0.020
    bump_joint.invert = True
    nt.links.new(slabs.outputs["Fac"], bump_joint.inputs["Height"])
    nt.links.new(bump_riven.outputs["Normal"], bump_joint.inputs["Normal"])

    bump_step = nt.nodes.new("ShaderNodeBump")
    bump_step.inputs["Strength"].default_value = 0.22
    bump_step.inputs["Distance"].default_value = 0.010
    nt.links.new(slab_bw.outputs["Val"], bump_step.inputs["Height"])
    nt.links.new(bump_joint.outputs["Normal"], bump_step.inputs["Normal"])
    nt.links.new(bump_step.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_sky_tower_facade(name: str = "sky_tower_facade") -> bpy.types.Material:
    """Solid architectural 2300 super-tall facade: warm pale precast limestone floor plates & spandrels
    alternating with deep, shaded matte window bays (no mirror-sky hollow wireframe effect)."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])

    # Horizontal floor plates every 4.2 m
    mod_z = nt.nodes.new("ShaderNodeMath")
    mod_z.operation = "WRAP"
    mod_z.inputs[1].default_value = 0.0
    mod_z.inputs[2].default_value = 4.2
    nt.links.new(sep.outputs["Z"], mod_z.inputs[0])

    norm_z = nt.nodes.new("ShaderNodeMath")
    norm_z.operation = "DIVIDE"
    norm_z.inputs[1].default_value = 4.2
    nt.links.new(mod_z.outputs["Value"], norm_z.inputs[0])

    # Vertical mullion piers every 2.8 m
    sum_xy = nt.nodes.new("ShaderNodeMath")
    sum_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], sum_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], sum_xy.inputs[1])

    mod_x = nt.nodes.new("ShaderNodeMath")
    mod_x.operation = "WRAP"
    mod_x.inputs[1].default_value = 0.0
    mod_x.inputs[2].default_value = 2.8
    nt.links.new(sum_xy.outputs["Value"], mod_x.inputs[0])

    norm_x = nt.nodes.new("ShaderNodeMath")
    norm_x.operation = "DIVIDE"
    norm_x.inputs[1].default_value = 2.8
    nt.links.new(mod_x.outputs["Value"], norm_x.inputs[0])

    # Recessed window opening: z in [0.48, 0.88] (60% solid horizontal floor-plate & spandrel mass!), x in [0.22, 0.78]
    gt_z = nt.nodes.new("ShaderNodeMath"); gt_z.operation = "GREATER_THAN"; gt_z.inputs[1].default_value = 0.48
    lt_z = nt.nodes.new("ShaderNodeMath"); lt_z.operation = "LESS_THAN"; lt_z.inputs[1].default_value = 0.88
    nt.links.new(norm_z.outputs["Value"], gt_z.inputs[0]); nt.links.new(norm_z.outputs["Value"], lt_z.inputs[0])
    in_z = nt.nodes.new("ShaderNodeMath"); in_z.operation = "MULTIPLY"
    nt.links.new(gt_z.outputs["Value"], in_z.inputs[0]); nt.links.new(lt_z.outputs["Value"], in_z.inputs[1])

    gt_x = nt.nodes.new("ShaderNodeMath"); gt_x.operation = "GREATER_THAN"; gt_x.inputs[1].default_value = 0.22
    lt_x = nt.nodes.new("ShaderNodeMath"); lt_x.operation = "LESS_THAN"; lt_x.inputs[1].default_value = 0.78
    nt.links.new(norm_x.outputs["Value"], gt_x.inputs[0]); nt.links.new(norm_x.outputs["Value"], lt_x.inputs[0])
    in_x = nt.nodes.new("ShaderNodeMath"); in_x.operation = "MULTIPLY"
    nt.links.new(gt_x.outputs["Value"], in_x.inputs[0]); nt.links.new(lt_x.outputs["Value"], in_x.inputs[1])

    is_win = nt.nodes.new("ShaderNodeMath"); is_win.operation = "MULTIPLY"
    nt.links.new(in_z.outputs["Value"], is_win.inputs[0]); nt.links.new(in_x.outputs["Value"], is_win.inputs[1])

    # Solid warm architectural stone/terracotta spandrels & piers vs deep dark shaded interior window bays
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.30, 0.275, 0.24, 1.0)  # substantial solid warm stone floor plates
    mix_col.inputs["B"].default_value = (0.02, 0.028, 0.038, 1.0)  # deep shaded interior floor glazing
    nt.links.new(is_win.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    mix_r = nt.nodes.new("ShaderNodeMix")
    mix_r.data_type = "FLOAT"
    mix_r.inputs["A"].default_value = 0.85
    mix_r.inputs["B"].default_value = 0.34
    nt.links.new(is_win.outputs["Value"], mix_r.inputs["Factor"])
    nt.links.new(mix_r.outputs["Result"], bsdf.inputs["Roughness"])
    return m


def make_supertall_pv_skin(name: str = "supertall_pv_skin") -> bpy.types.Material:
    """Dark, faintly iridescent photovoltaic architectural tiling for 2300 supertalls.
    Reads as calm dark slate-indigo tiling with subtle grazing-angle petrol/bronze sheen, never neon."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])
    sum_xy = nt.nodes.new("ShaderNodeMath")
    sum_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], sum_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], sum_xy.inputs[1])

    uv_tile = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sum_xy.outputs["Value"], uv_tile.inputs["X"])
    nt.links.new(sep.outputs["Z"], uv_tile.inputs["Y"])

    # Photovoltaic tile modules (~3.6 m x 4.2 m) with subtle tile-to-tile tonal shift
    tiles = nt.nodes.new("ShaderNodeTexBrick")
    tiles.offset = 0.5
    tiles.inputs["Scale"].default_value = 0.28
    tiles.inputs["Mortar Size"].default_value = 0.022
    tiles.inputs["Mortar Smooth"].default_value = 0.25
    tiles.inputs["Brick Width"].default_value = 1.0
    tiles.inputs["Row Height"].default_value = 1.15
    tiles.inputs["Color1"].default_value = (0.026, 0.034, 0.048, 1.0)
    tiles.inputs["Color2"].default_value = (0.044, 0.054, 0.072, 1.0)
    tiles.inputs["Mortar"].default_value = (0.014, 0.016, 0.020, 1.0)
    nt.links.new(uv_tile.outputs["Vector"], tiles.inputs["Vector"])

    # Faint grazing-angle thin-film iridescence (subtle petrol-teal / muted bronze-violet shift)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.24

    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.018
    macro.inputs["Detail"].default_value = 3.0
    nt.links.new(pos, macro.inputs["Vector"])

    irid_col = nt.nodes.new("ShaderNodeMix")
    irid_col.data_type = "RGBA"
    irid_col.inputs["A"].default_value = (0.040, 0.072, 0.090, 1.0)  # muted petrol-blue
    irid_col.inputs["B"].default_value = (0.072, 0.060, 0.082, 1.0)  # subtle dusky violet-bronze
    nt.links.new(macro.outputs["Fac"], irid_col.inputs["Factor"])

    irid_fac = nt.nodes.new("ShaderNodeMath")
    irid_fac.operation = "MULTIPLY"
    irid_fac.use_clamp = True
    irid_fac.inputs[1].default_value = 0.38
    nt.links.new(lw.outputs["Facing"], irid_fac.inputs[0])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    nt.links.new(irid_fac.outputs["Value"], col_mix.inputs["Factor"])
    nt.links.new(tiles.outputs["Color"], col_mix.inputs["A"])
    nt.links.new(irid_col.outputs["Result"], col_mix.inputs["B"])
    nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Metallic"].default_value = 0.22
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.0
    rough_map.inputs["From Max"].default_value = 1.0
    rough_map.inputs["To Min"].default_value = 0.34
    rough_map.inputs["To Max"].default_value = 0.52
    nt.links.new(tiles.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Coat Weight"].default_value = 0.16
    bsdf.inputs["Coat Roughness"].default_value = 0.34

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.38
    bump.inputs["Distance"].default_value = 0.12
    bump.invert = True
    nt.links.new(tiles.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_supertall_adaptive_facade(
    name: str,
    spandrel_rgb: tuple[float, float, float],
    shade_rgb: tuple[float, float, float],
    glass_rgb: tuple[float, float, float] = (0.022, 0.032, 0.044),
    floor_h: float = 4.2,
    bay_w: float = 3.4,
) -> bpy.types.Material:
    """Inhabited 2300 supertall facade with floor plates, deep window bays, and patchy sun-tracking
    adaptive shading zones (louvre screens shifting density across multi-storey zones)."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])

    # Horizontal floor-plate rhythm
    mod_z = nt.nodes.new("ShaderNodeMath")
    mod_z.operation = "WRAP"
    mod_z.inputs[1].default_value = 0.0
    mod_z.inputs[2].default_value = floor_h
    nt.links.new(sep.outputs["Z"], mod_z.inputs[0])
    norm_z = nt.nodes.new("ShaderNodeMath")
    norm_z.operation = "DIVIDE"
    norm_z.inputs[1].default_value = floor_h
    nt.links.new(mod_z.outputs["Value"], norm_z.inputs[0])

    # Vertical bay rhythm
    sum_xy = nt.nodes.new("ShaderNodeMath")
    sum_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], sum_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], sum_xy.inputs[1])
    mod_x = nt.nodes.new("ShaderNodeMath")
    mod_x.operation = "WRAP"
    mod_x.inputs[1].default_value = 0.0
    mod_x.inputs[2].default_value = bay_w
    nt.links.new(sum_xy.outputs["Value"], mod_x.inputs[0])
    norm_x = nt.nodes.new("ShaderNodeMath")
    norm_x.operation = "DIVIDE"
    norm_x.inputs[1].default_value = bay_w
    nt.links.new(mod_x.outputs["Value"], norm_x.inputs[0])

    gt_z = nt.nodes.new("ShaderNodeMath"); gt_z.operation = "GREATER_THAN"; gt_z.inputs[1].default_value = 0.42
    lt_z = nt.nodes.new("ShaderNodeMath"); lt_z.operation = "LESS_THAN"; lt_z.inputs[1].default_value = 0.90
    nt.links.new(norm_z.outputs["Value"], gt_z.inputs[0]); nt.links.new(norm_z.outputs["Value"], lt_z.inputs[0])
    in_z = nt.nodes.new("ShaderNodeMath"); in_z.operation = "MULTIPLY"
    nt.links.new(gt_z.outputs["Value"], in_z.inputs[0]); nt.links.new(lt_z.outputs["Value"], in_z.inputs[1])

    gt_x = nt.nodes.new("ShaderNodeMath"); gt_x.operation = "GREATER_THAN"; gt_x.inputs[1].default_value = 0.18
    lt_x = nt.nodes.new("ShaderNodeMath"); lt_x.operation = "LESS_THAN"; lt_x.inputs[1].default_value = 0.82
    nt.links.new(norm_x.outputs["Value"], gt_x.inputs[0]); nt.links.new(norm_x.outputs["Value"], lt_x.inputs[0])
    in_x = nt.nodes.new("ShaderNodeMath"); in_x.operation = "MULTIPLY"
    nt.links.new(gt_x.outputs["Value"], in_x.inputs[0]); nt.links.new(lt_x.outputs["Value"], in_x.inputs[1])

    is_win = nt.nodes.new("ShaderNodeMath"); is_win.operation = "MULTIPLY"
    nt.links.new(in_z.outputs["Value"], is_win.inputs[0]); nt.links.new(in_x.outputs["Value"], is_win.inputs[1])

    # Adaptive shading zone mask: architectural block cells (~20-35 m zones) varying shutter openness
    zone_uv = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sum_xy.outputs["Value"], zone_uv.inputs["X"])
    nt.links.new(sep.outputs["Z"], zone_uv.inputs["Y"])

    zone_brick = nt.nodes.new("ShaderNodeTexBrick")
    zone_brick.offset = 0.35
    zone_brick.inputs["Scale"].default_value = 0.045
    zone_brick.inputs["Mortar Size"].default_value = 0.0
    zone_brick.inputs["Brick Width"].default_value = 1.4
    zone_brick.inputs["Row Height"].default_value = 0.65
    zone_brick.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
    zone_brick.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(zone_uv.outputs["Vector"], zone_brick.inputs["Vector"])

    # Modulate with broad sun-response wave so adaptive shading drifts organically across height
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.0085
    macro.inputs["Detail"].default_value = 3.0
    nt.links.new(pos, macro.inputs["Vector"])

    shade_lvl = nt.nodes.new("ShaderNodeMix")
    shade_lvl.data_type = "FLOAT"
    shade_lvl.inputs["Factor"].default_value = 0.45
    nt.links.new(zone_brick.outputs["Color"], shade_lvl.inputs["A"])
    nt.links.new(macro.outputs["Fac"], shade_lvl.inputs["B"])

    shade_ramp = nt.nodes.new("ShaderNodeMapRange")
    shade_ramp.clamp = True
    shade_ramp.inputs["From Min"].default_value = 0.32
    shade_ramp.inputs["From Max"].default_value = 0.74
    shade_ramp.inputs["To Min"].default_value = 0.08
    shade_ramp.inputs["To Max"].default_value = 0.88
    nt.links.new(shade_lvl.outputs["Result"], shade_ramp.inputs["Value"])

    # Window bay colour: deep shaded glass blended with adaptive louvre screen
    win_col = nt.nodes.new("ShaderNodeMix")
    win_col.data_type = "RGBA"
    win_col.inputs["A"].default_value = (*glass_rgb, 1.0)
    win_col.inputs["B"].default_value = (*shade_rgb, 1.0)
    nt.links.new(shade_ramp.outputs["Result"], win_col.inputs["Factor"])

    # Subtle macro stone/mineral variation on spandrels so giant facades never look flat CG
    span_col = nt.nodes.new("ShaderNodeMix")
    span_col.data_type = "RGBA"
    span_col.inputs["A"].default_value = (*spandrel_rgb, 1.0)
    span_col.inputs["B"].default_value = (*(c * 0.82 for c in spandrel_rgb), 1.0)
    nt.links.new(macro.outputs["Fac"], span_col.inputs["Factor"])

    final_col = nt.nodes.new("ShaderNodeMix")
    final_col.data_type = "RGBA"
    nt.links.new(is_win.outputs["Value"], final_col.inputs["Factor"])
    nt.links.new(span_col.outputs["Result"], final_col.inputs["A"])
    nt.links.new(win_col.outputs["Result"], final_col.inputs["B"])
    nt.links.new(final_col.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness: matte spandrels (0.82), recessed glass vs adaptive louvres (0.30..0.72) — zero flat mirror glare
    win_rough = nt.nodes.new("ShaderNodeMix")
    win_rough.data_type = "FLOAT"
    win_rough.inputs["A"].default_value = 0.30
    win_rough.inputs["B"].default_value = 0.72
    nt.links.new(shade_ramp.outputs["Result"], win_rough.inputs["Factor"])

    final_rough = nt.nodes.new("ShaderNodeMix")
    final_rough.data_type = "FLOAT"
    final_rough.inputs["A"].default_value = 0.82
    nt.links.new(is_win.outputs["Value"], final_rough.inputs["Factor"])
    nt.links.new(win_rough.outputs["Result"], final_rough.inputs["B"])
    nt.links.new(final_rough.outputs["Result"], bsdf.inputs["Roughness"])

    # Subtle recessed window bump so sun catches horizontal spandrel edges at distance
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.38
    bump.inputs["Distance"].default_value = 0.28
    bump.invert = True
    nt.links.new(is_win.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_supertall_structure_mat(
    name: str,
    rgb_a: tuple[float, float, float],
    rgb_b: tuple[float, float, float],
    rough: float = 0.62,
    metal: float = 0.18,
) -> bpy.types.Material:
    """Architectural structural exoskeleton material (carbon composite, self-healing mineral concrete,
    or engineered timber-hybrid) with subtle macro variation and joint weathering."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Broad architectural variation + slight vertical rain-wash tone
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.04, 0.04, 0.012)
    nt.links.new(pos, mp.inputs["Vector"])
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 1.6
    n.inputs["Detail"].default_value = 5.0
    n.inputs["Roughness"].default_value = 0.62
    nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*rgb_a, 1.0)
    mix.inputs["B"].default_value = (*rgb_b, 1.0)
    nt.links.new(n.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m


def make_supertall_forest_mat(name: str = "supertall_forest_foliage") -> bpy.types.Material:
    """Photorealistic deep multi-species woodland canopy shader for sky gardens and elevated parks.
    Uses dark pine/holm-oak shadow greens, muted olive/plane sunlit crowns, high-frequency leaf-clump
    dappled shadow breakup, and AO crevice darkening so forests at 400-1000 m never look pastel."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Tree-to-tree species variation (~6-9 m cells)
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 0.18
    nt.links.new(pos, vor.inputs["Vector"])

    # Fine branch/leaf-clump shadow dappling (~1.2 m)
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 0.95
    fine.inputs["Detail"].default_value = 8.0
    fine.inputs["Roughness"].default_value = 0.78
    nt.links.new(pos, fine.inputs["Vector"])

    # Micro foliage speckling (~0.35 m) for deep botanical texture
    micro = nt.nodes.new("ShaderNodeTexNoise")
    micro.inputs["Scale"].default_value = 2.8
    micro.inputs["Detail"].default_value = 6.0
    micro.inputs["Roughness"].default_value = 0.80
    nt.links.new(pos, micro.inputs["Vector"])

    fac = nt.nodes.new("ShaderNodeMix")
    fac.data_type = "FLOAT"
    fac.inputs["Factor"].default_value = 0.55
    nt.links.new(vor.outputs["Color"], fac.inputs["A"])
    nt.links.new(fine.outputs["Fac"], fac.inputs["B"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["A"].default_value = (0.018, 0.042, 0.016, 1.0)  # deep evergreen / canopy shadow
    col.inputs["B"].default_value = (0.072, 0.118, 0.038, 1.0)  # muted sunlit summer olive/plane
    nt.links.new(fac.outputs["Result"], col.inputs["Factor"])

    # Darken deep inner canopy crevices with AO + micro dappled shadows
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 6.5
    ao_dark = nt.nodes.new("ShaderNodeMix")
    ao_dark.data_type = "RGBA"
    ao_dark.blend_type = "MULTIPLY"
    ao_dark.inputs["Factor"].default_value = 0.72
    nt.links.new(col.outputs["Result"], ao_dark.inputs["A"])
    nt.links.new(ao.outputs["Color"], ao_dark.inputs["B"])

    # Micro shadow speckle
    sp_map = nt.nodes.new("ShaderNodeMapRange")
    sp_map.clamp = True
    sp_map.inputs["From Min"].default_value = 0.28
    sp_map.inputs["From Max"].default_value = 0.72
    sp_map.inputs["To Min"].default_value = 0.52
    sp_map.inputs["To Max"].default_value = 1.15
    nt.links.new(micro.outputs["Fac"], sp_map.inputs["Value"])

    final_c = nt.nodes.new("ShaderNodeMix")
    final_c.data_type = "RGBA"
    final_c.blend_type = "MULTIPLY"
    final_c.inputs["Factor"].default_value = 1.0
    nt.links.new(ao_dark.outputs["Result"], final_c.inputs["A"])
    nt.links.new(sp_map.outputs["Result"], final_c.inputs["B"])
    nt.links.new(final_c.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.86
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.06
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.82
    bump.inputs["Distance"].default_value = 0.45
    nt.links.new(fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_emissive_nav_mat(name: str, rgb: tuple[float, float, float], strength: float = 14.0) -> bpy.types.Material:
    """Small subtle aviation position / docking / beacon light (physical, non-neon)."""
    m, nt, bsdf = _new_principled(name)
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.25
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = strength
    return m


def make_london_plane_bark(name: str = "bark_london_plane") -> bpy.types.Material:
    """Characteristic flaking mottled cream-olive-brown London plane bark over CC0 PBR bark normal."""
    paths = polyhaven_pbr_paths("bark_brown_02", res="1k")
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.9, 0.9, 0.9)
    nt.links.new(pos, mp.inputs["Vector"])
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False)
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False)

    # Elongated vertical flaking camo patches (Platanus x acerifolia)
    camo_map = nt.nodes.new("ShaderNodeMapping")
    camo_map.inputs["Scale"].default_value = (2.8, 2.8, 1.1)
    nt.links.new(pos, camo_map.inputs["Vector"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 1.9
    nt.links.new(camo_map.outputs["Vector"], vor.inputs["Vector"])

    n_det = nt.nodes.new("ShaderNodeTexNoise")
    n_det.inputs["Scale"].default_value = 6.5
    n_det.inputs["Detail"].default_value = 6.0
    nt.links.new(pos, n_det.inputs["Vector"])

    mix_idx = nt.nodes.new("ShaderNodeMix")
    mix_idx.data_type = "FLOAT"
    mix_idx.inputs["Factor"].default_value = 0.35
    nt.links.new(vor.outputs["Color"], mix_idx.inputs["A"])
    nt.links.new(n_det.outputs["Fac"], mix_idx.inputs["B"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.14, 0.13, 0.10, 1.0)  # dark olive-brown outer bark
    e1 = ramp.color_ramp.elements.new(0.55)
    e1.color = (0.28, 0.27, 0.20, 1.0)  # sage-khaki middle plate
    ramp.color_ramp.elements[2].position = 0.78
    ramp.color_ramp.elements[2].color = (0.48, 0.45, 0.36, 1.0)  # pale cream-buff fresh flake
    nt.links.new(mix_idx.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    r_mul = nt.nodes.new("ShaderNodeMath")
    r_mul.operation = "MULTIPLY"
    r_mul.use_clamp = True
    r_mul.inputs[1].default_value = 1.05
    nt.links.new(rough.outputs["Color"], r_mul.inputs[0])
    nt.links.new(r_mul.outputs["Value"], bsdf.inputs["Roughness"])

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.65
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_botanical_leaf_mat(
    name: str,
    rgb1: tuple[float, float, float],
    rgb2: tuple[float, float, float],
    rough: float = 0.48,
    sss: float = 0.22,
) -> bpy.types.Material:
    """Fast-rendering botanical leaf shader (zero alpha transparency stack!) with world/object variation
    and warm sunlit subsurface translucency."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.4
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    fac_mix = nt.nodes.new("ShaderNodeMix")
    fac_mix.data_type = "FLOAT"
    fac_mix.inputs["Factor"].default_value = 0.35
    nt.links.new(noise.outputs["Fac"], fac_mix.inputs["A"])
    nt.links.new(oi.outputs["Random"], fac_mix.inputs["B"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["A"].default_value = (*rgb1, 1.0)
    col.inputs["B"].default_value = (*rgb2, 1.0)
    nt.links.new(fac_mix.outputs["Result"], col.inputs["Factor"])
    nt.links.new(col.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = rough
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Radius"].default_value = (0.015, 0.025, 0.006)
    return m


def make_shade_sail_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    """Sunlit translucent tensioned architectural canopy fabric (glows warmly in morning sun)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    weave = nt.nodes.new("ShaderNodeTexWave")
    weave.inputs["Scale"].default_value = 4.5
    nt.links.new(geom.outputs["Position"], weave.inputs["Vector"])

    c_mix = nt.nodes.new("ShaderNodeMix")
    c_mix.data_type = "RGBA"
    c_mix.inputs["A"].default_value = (*rgb, 1.0)
    c_mix.inputs["B"].default_value = (*(c * 0.90 for c in rgb), 1.0)
    nt.links.new(weave.outputs["Fac"], c_mix.inputs["Factor"])
    nt.links.new(c_mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.82

    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(c_mix.outputs["Result"], trans.inputs["Color"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = 0.34
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return m


def make_walbrook_water_mat(name: str = "walbrook_water") -> bpy.types.Material:
    """Clear running water for the daylit Walbrook stone rill (refractive + directional stream ripples)."""
    m, nt, bsdf = _new_principled(name)
    bsdf.inputs["Base Color"].default_value = (0.58, 0.68, 0.64, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.035
    bsdf.inputs["IOR"].default_value = 1.333
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.92
    bsdf.inputs["Coat Weight"].default_value = 0.45
    bsdf.inputs["Coat Roughness"].default_value = 0.02

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.name = "FlowMapping"
    mp.inputs["Scale"].default_value = (2.4, 5.5, 2.0)
    nt.links.new(geom.outputs["Position"], mp.inputs["Vector"])

    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 2.6
    n1.inputs["Detail"].default_value = 5.0
    n1.inputs["Roughness"].default_value = 0.55
    nt.links.new(mp.outputs["Vector"], n1.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.022
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_puddle_mat(name: str = "puddle_water") -> bpy.types.Material:
    """Feathered glossy spilt-water street puddle blending seamlessly into York stone with zero hard edges."""
    m, nt, bsdf = _new_principled(name)
    bsdf.inputs["Base Color"].default_value = (0.12, 0.125, 0.12, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.02
    bsdf.inputs["IOR"].default_value = 1.333
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.45
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.015

    # Soft organic radial fade from center -> 0 at polygon boundary so puddles never look like cutouts!
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    nt.links.new(tc.outputs["Object"], vlen.inputs[0])

    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 3.2
    n.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])

    n_off = nt.nodes.new("ShaderNodeMath")
    n_off.operation = "MULTIPLY"
    n_off.inputs[1].default_value = 0.26
    nt.links.new(n.outputs["Fac"], n_off.inputs[0])

    dist_pert = nt.nodes.new("ShaderNodeMath")
    dist_pert.operation = "ADD"
    nt.links.new(vlen.outputs["Value"], dist_pert.inputs[0])
    nt.links.new(n_off.outputs["Value"], dist_pert.inputs[1])

    fade = nt.nodes.new("ShaderNodeMapRange")
    fade.clamp = True
    fade.inputs["From Min"].default_value = 0.25
    fade.inputs["From Max"].default_value = 0.72
    fade.inputs["To Min"].default_value = 0.58
    fade.inputs["To Max"].default_value = 0.0
    nt.links.new(dist_pert.outputs["Value"], fade.inputs["Value"])
    nt.links.new(fade.outputs["Result"], bsdf.inputs["Alpha"])
    return m


def make_bank_station_sign_mat() -> bpy.types.Material:
    path = generate_bank_station_sign()
    m, nt, bsdf = _new_principled("bank_station_sign")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path, check_existing=True)
    tex.image.colorspace_settings.name = "sRGB"
    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.32
    bsdf.inputs["Coat Weight"].default_value = 0.35
    return m


def make_portland_ashlar_pbr(
    name: str,
    base_rgb: tuple[float, float, float],
    *,
    ao_distance: float = 1.3,
    ao_soot_strength: float = 0.28,
    bleach_strength: float = 0.24,
    base_grime_height: float = 1.25,
    base_grime_strength: float = 0.22,
    streak_strength: float = 0.18,
    replaced_block_strength: float = 0.12,
    ashlar_mortar_strength: float = 0.12,
    block_scale: float = 1.05,
) -> bpy.types.Material:
    """Dressed London Portland oolitic limestone: pale creamy off-white base (reads light even in shade),
    subtle fine stone micro-grain from CC0 PBR, crisp ashlar courses, localized AO crevice soot,
    streaky rain-drip accents, rain-bleached faces, and very subtle mason replacement stones."""
    paths = polyhaven_pbr_paths("concrete_wall_006", res="1k")
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.42, 0.42, 0.42)
    nt.links.new(pos, mp.inputs["Vector"])

    diff = _load_image_box(nt, paths["diff"], mp.outputs["Vector"], is_color=True)
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False)
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False)

    # Extract subtle fine limestone micro-variation (+/-7%) from PBR diffuse without darkening base albedo!
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(diff.outputs["Color"], bw.inputs["Color"])
    grain = nt.nodes.new("ShaderNodeMapRange")
    grain.clamp = True
    grain.inputs["From Min"].default_value = 0.15
    grain.inputs["From Max"].default_value = 0.60
    grain.inputs["To Min"].default_value = 0.93
    grain.inputs["To Max"].default_value = 1.06
    nt.links.new(bw.outputs["Val"], grain.inputs["Value"])

    # True pale creamy off-white Portland stone base modulated by subtle stone grain
    t_mix = nt.nodes.new("ShaderNodeMix")
    t_mix.data_type = "RGBA"
    t_mix.blend_type = "MULTIPLY"
    t_mix.inputs["Factor"].default_value = 1.0
    t_mix.inputs["A"].default_value = (*base_rgb, 1.0)
    nt.links.new(grain.outputs["Result"], t_mix.inputs["B"])
    col_out = t_mix.outputs["Result"]

    # Dressed ashlar stone-to-stone variation & crisp hairline mortar seams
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
    brick.inputs["Color1"].default_value = (0.96, 0.95, 0.93, 1.0)
    brick.inputs["Color2"].default_value = (1.03, 1.02, 1.00, 1.0)
    brick.inputs["Mortar"].default_value = (0.80, 0.78, 0.74, 1.0)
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
    r_mul.inputs[1].default_value = 1.00
    nt.links.new(rough.outputs["Color"], r_mul.inputs[0])

    w_col, w_rough = _add_world_weathering_chain(
        nt,
        col_out,
        r_mul.outputs["Value"],
        ao_distance=ao_distance,
        ao_soot_strength=ao_soot_strength,
        soot_rgb=(0.11, 0.105, 0.095),
        bleach_rgb=(0.78, 0.76, 0.70),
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
    nm.inputs["Strength"].default_value = 0.30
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
    """Create and return the shared PBR + London weathering + street-layer material palette."""
    # Pale creamy London Portland limestone with rich, authentic London weathering:
    # pale creamy base (stays light in north-facing shade), crisp dark rain streaks under cornices/sills,
    # sheltered AO crevice soot, ground-level splash staining, and rain-bleached exposed patches.
    portland_clean = make_portland_ashlar_pbr(
        "portland_clean",
        base_rgb=(0.64, 0.61, 0.54),
        ao_distance=2.0,
        ao_soot_strength=0.46,
        bleach_strength=0.26,
        base_grime_height=1.65,
        base_grime_strength=0.36,
        streak_strength=0.36,
        replaced_block_strength=0.07,
        ashlar_mortar_strength=0.16,
    )
    portland_weathered = make_portland_ashlar_pbr(
        "portland_weathered",
        base_rgb=(0.58, 0.55, 0.48),
        ao_distance=2.4,
        ao_soot_strength=0.56,
        bleach_strength=0.34,
        base_grime_height=1.95,
        base_grime_strength=0.44,
        streak_strength=0.48,
        replaced_block_strength=0.08,
        ashlar_mortar_strength=0.18,
    )
    portland_dark = make_portland_ashlar_pbr(
        "portland_dark",
        base_rgb=(0.47, 0.45, 0.39),
        ao_distance=2.1,
        ao_soot_strength=0.52,
        bleach_strength=0.18,
        base_grime_height=2.0,
        base_grime_strength=0.46,
        streak_strength=0.38,
        replaced_block_strength=0.05,
        ashlar_mortar_strength=0.22,
        block_scale=0.88,
    )
    # Smooth carved creamy Portland stone for fluted columns & capitals
    portland_column = make_portland_ashlar_pbr(
        "portland_column",
        base_rgb=(0.65, 0.62, 0.55),
        ao_distance=1.1,
        ao_soot_strength=0.44,
        bleach_strength=0.28,
        base_grime_height=1.45,
        base_grime_strength=0.32,
        streak_strength=0.36,
        replaced_block_strength=0.0,
        ashlar_mortar_strength=0.0,
    )
    # High-relief carved Portland pediment sculpture: pale bleached ridges + deep dark soot in carved recesses
    portland_sculpture = make_portland_ashlar_pbr(
        "portland_sculpture",
        base_rgb=(0.66, 0.63, 0.56),
        ao_distance=1.45,
        ao_soot_strength=0.78,
        bleach_strength=0.32,
        base_grime_height=0.0,
        base_grime_strength=0.0,
        streak_strength=0.44,
        replaced_block_strength=0.0,
        ashlar_mortar_strength=0.0,
    )

    poultry_striped = make_striped_poultry_stone("no1_poultry_striped")
    poultry_trim = make_pbr_weathered_material(
        "no1_poultry_trim",
        "concrete_wall_006",
        scale=0.40,
        tint=(0.74, 0.58, 0.38),
        rough_mult=1.05,
        normal_strength=0.60,
        ao_distance=2.0,
        ao_soot_strength=0.38,
        bleach_rgb=None,
        base_grime_height=1.5,
        base_grime_strength=0.32,
        streak_strength=0.22,
    )

    # Large worn rectangular York-stone sandstone slabs + granite setts
    york_stone = make_york_stone_paving("york_stone_paving")
    granite_setts = make_worn_paving_pbr(
        "granite_setts",
        "cobblestone_floor_04",
        scale=0.58,
        tint=(0.64, 0.63, 0.60),
        stain_rgb=(0.20, 0.20, 0.19),
        rough_range=(0.44, 0.84),
        normal_strength=1.00,
    )
    drainage_stone = make_simple_mat("drainage_stone", (0.20, 0.20, 0.19), rough=0.68)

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
    # St Paul's iconic weathered silvery blue-grey lead dome & Baroque cupola sheeting
    lead_dome = make_simple_weathered_metal("stpauls_lead_dome", (0.21, 0.24, 0.27), (0.34, 0.37, 0.40), rough=0.56, metal=0.26)
    # Weathered gilded bronze/gold leaf (St Paul's Ball & Cross, Golden Gallery, Bow dragon vane)
    gilded_gold = make_simple_weathered_metal("gilded_gold", (0.82, 0.62, 0.19), (0.64, 0.46, 0.14), rough=0.28, metal=0.92)
    # Warm sun-baked summer London churchyard lawn (St Paul's Churchyard & Bow Churchyard)
    churchyard_lawn = make_churchyard_lawn_mat("churchyard_lawn")
    # St Paul's Cathedral close-range Portland stone shaders (rich chiaroscuro soot under cornices/arches
    # + bleached sugary-white exposed ashlar & trim, separate from Clip A/B Portland shaders!)
    stpauls_portland_wall = make_portland_ashlar_pbr(
        "stpauls_portland_wall",
        base_rgb=(0.61, 0.58, 0.51),
        ao_distance=2.8,
        ao_soot_strength=0.62,
        bleach_strength=0.34,
        base_grime_height=2.2,
        base_grime_strength=0.44,
        streak_strength=0.46,
        replaced_block_strength=0.14,
        ashlar_mortar_strength=0.22,
        block_scale=0.92,
    )
    stpauls_portland_trim = make_portland_ashlar_pbr(
        "stpauls_portland_trim",
        base_rgb=(0.70, 0.67, 0.60),
        ao_distance=2.2,
        ao_soot_strength=0.52,
        bleach_strength=0.36,
        base_grime_height=1.6,
        base_grime_strength=0.32,
        streak_strength=0.34,
        replaced_block_strength=0.08,
        ashlar_mortar_strength=0.10,
        block_scale=1.05,
    )
    # Warm buff bound-gravel / dressed stone garden walkway inside St Paul's Churchyard
    churchyard_path = make_worn_paving_pbr(
        "churchyard_path",
        "concrete_wall_006",
        scale=0.65,
        tint=(0.66, 0.61, 0.51),
        stain_rgb=(0.45, 0.41, 0.34),
        rough_range=(0.68, 0.90),
        normal_strength=0.72,
    )
    # Rich perennial flowerbed planting soil + warm summer foliage base
    churchyard_flowerbed = make_foliage_mat("churchyard_flowerbed", (0.09, 0.16, 0.06), (0.28, 0.18, 0.24))
    bronze_patina = make_simple_weathered_metal("bronze_patina", (0.10, 0.14, 0.11), (0.18, 0.28, 0.22), rough=0.42, metal=0.76)
    bronze_satin = make_simple_weathered_metal("bronze_satin", (0.14, 0.12, 0.09), (0.18, 0.16, 0.12), rough=0.38, metal=0.82)
    dark_iron = make_simple_weathered_metal("dark_iron", (0.07, 0.075, 0.08), (0.14, 0.13, 0.12), rough=0.48, metal=0.78)
    cast_iron_grate = make_simple_weathered_metal("cast_iron_grate", (0.08, 0.082, 0.085), (0.16, 0.14, 0.12), rough=0.58, metal=0.72)

    dark_glass = make_architectural_glass("dark_glass", (0.025, 0.036, 0.045), rough=0.06)
    shopfront_glass = make_architectural_glass("shopfront_glass", (0.04, 0.042, 0.038), rough=0.05)
    solar_tile = make_architectural_glass("solar_tile", (0.03, 0.042, 0.068), rough=0.14)

    # 2300 infill real PBR materials
    terracotta_wall = make_pbr_weathered_material(
        "infill_terracotta_pbr",
        "clay_plaster",
        scale=0.35,
        tint=(0.58, 0.32, 0.21),
        rough_mult=1.08,
        normal_strength=0.72,
        ao_soot_strength=0.38,
        bleach_rgb=(0.66, 0.44, 0.34),
        bleach_strength=0.15,
        base_grime_height=1.5,
        base_grime_strength=0.32,
        streak_strength=0.22,
    )
    reclaimed_brick = make_pbr_weathered_material(
        "infill_reclaimed_brick_pbr",
        "brick_wall_001",
        scale=0.52,
        tint=(0.72, 0.56, 0.47),
        rough_mult=1.05,
        normal_strength=0.95,
        ao_soot_strength=0.40,
        bleach_rgb=None,
        base_grime_height=1.6,
        base_grime_strength=0.36,
        streak_strength=0.22,
    )
    warm_limestone = make_pbr_weathered_material(
        "infill_limestone_pbr",
        "white_sandstone_blocks_02",
        scale=0.40,
        tint=(0.78, 0.73, 0.63),
        rough_mult=1.06,
        normal_strength=0.65,
        ao_soot_strength=0.36,
        bleach_rgb=(0.84, 0.80, 0.73),
        bleach_strength=0.20,
        base_grime_height=1.5,
        base_grime_strength=0.30,
        streak_strength=0.20,
        replaced_block_strength=0.10,
    )
    pale_concrete = make_pbr_weathered_material(
        "infill_concrete_pbr",
        "concrete_wall_006",
        scale=0.30,
        tint=(0.78, 0.76, 0.71),
        rough_mult=1.02,
        normal_strength=0.60,
        ao_soot_strength=0.36,
        bleach_rgb=(0.82, 0.80, 0.76),
        bleach_strength=0.18,
        base_grime_height=1.5,
        base_grime_strength=0.32,
        streak_strength=0.22,
    )
    warm_sandstone = make_pbr_weathered_material(
        "infill_sandstone_pbr",
        "sandstone_blocks_04",
        scale=0.42,
        tint=(0.78, 0.64, 0.47),
        rough_mult=1.08,
        normal_strength=0.75,
        ao_soot_strength=0.38,
        bleach_rgb=(0.82, 0.72, 0.58),
        bleach_strength=0.16,
        base_grime_height=1.5,
        base_grime_strength=0.32,
        streak_strength=0.22,
    )
    timber_fins = make_pbr_weathered_material(
        "engineered_timber_pbr",
        "brown_planks_03",
        scale=0.55,
        tint=(0.76, 0.62, 0.44),
        rough_mult=1.02,
        normal_strength=0.75,
        ao_soot_strength=0.34,
        bleach_rgb=(0.68, 0.60, 0.50),
        bleach_strength=0.16,
        base_grime_height=1.0,
        base_grime_strength=0.24,
        streak_strength=0.15,
    )
    bench_timber = make_pbr_weathered_material(
        "bench_timber_pbr",
        "brown_planks_03",
        scale=1.1,
        tint=(0.84, 0.68, 0.46),
        rough_mult=0.88,
        normal_strength=0.55,
        ao_soot_strength=0.22,
        bleach_rgb=(0.74, 0.64, 0.50),
        bleach_strength=0.14,
        base_grime_height=0.0,
        base_grime_strength=0.0,
        streak_strength=0.0,
    )

    # Foliage, bark, soil, shade sails, Walbrook water, street furniture & delivery robots
    foliage_planter = make_foliage_mat("foliage_planter", (0.11, 0.21, 0.08), (0.20, 0.30, 0.13))
    foliage_skygarden = make_foliage_mat("foliage_skygarden", (0.14, 0.24, 0.11), (0.22, 0.32, 0.16))
    bark_london_plane = make_london_plane_bark("bark_london_plane")
    bark_mediterranean = make_pbr_weathered_material(
        "bark_mediterranean",
        "bark_brown_02",
        scale=0.95,
        tint=(0.68, 0.56, 0.46),
        rough_mult=1.05,
        normal_strength=0.95,
        ao_soot_strength=0.28,
        bleach_rgb=None,
        base_grime_height=0.8,
        base_grime_strength=0.25,
        streak_strength=0.0,
    )
    leaf_london_plane = make_botanical_leaf_mat("leaf_london_plane", (0.055, 0.14, 0.032), (0.13, 0.23, 0.06), rough=0.48, sss=0.20)
    leaf_holm_oak = make_botanical_leaf_mat("leaf_holm_oak", (0.035, 0.085, 0.032), (0.08, 0.14, 0.055), rough=0.44, sss=0.14)
    leaf_stone_pine = make_botanical_leaf_mat("leaf_stone_pine", (0.045, 0.105, 0.038), (0.095, 0.16, 0.06), rough=0.52, sss=0.15)
    leaf_olive = make_botanical_leaf_mat("leaf_olive", (0.12, 0.17, 0.11), (0.21, 0.25, 0.18), rough=0.56, sss=0.18)
    leaf_rain_garden = make_botanical_leaf_mat("leaf_rain_garden", (0.065, 0.15, 0.042), (0.15, 0.24, 0.075), rough=0.50, sss=0.20)
    soil_mulch = make_pbr_weathered_material(
        "soil_mulch_pbr",
        "brown_mud_leaves_01",
        scale=0.90,
        tint=(0.62, 0.55, 0.46),
        rough_mult=1.02,
        normal_strength=0.90,
        ao_soot_strength=0.25,
        bleach_rgb=None,
        base_grime_height=0.0,
        base_grime_strength=0.0,
        streak_strength=0.0,
    )

    shade_sails = [
        make_shade_sail_mat("shade_sail_cream", (0.68, 0.63, 0.53)),
        make_shade_sail_mat("shade_sail_sand", (0.60, 0.52, 0.41)),
        make_shade_sail_mat("shade_sail_ochre", (0.58, 0.43, 0.26)),
    ]
    walbrook_water = make_walbrook_water_mat("walbrook_water")
    walbrook_bed = make_worn_paving_pbr(
        "walbrook_bed",
        "cobblestone_floor_04",
        scale=1.25,
        tint=(0.24, 0.27, 0.23),
        stain_rgb=(0.10, 0.13, 0.10),
        rough_range=(0.14, 0.30),
        normal_strength=1.1,
    )
    puddle_water = make_puddle_mat("puddle_water")

    cafe_table_top = make_simple_mat("cafe_table_top", (0.76, 0.73, 0.68), rough=0.28)
    cafe_chair_metal = make_simple_weathered_metal("cafe_chair_metal", (0.12, 0.18, 0.15), (0.16, 0.22, 0.18), rough=0.40, metal=0.68)
    cafe_ceramic = make_simple_mat("cafe_ceramic", (0.82, 0.80, 0.76), rough=0.18)

    robot_body = make_simple_mat("robot_body", (0.64, 0.62, 0.57), rough=0.38, metal=0.05)
    robot_trim = make_simple_mat("robot_trim", (0.09, 0.095, 0.10), rough=0.42, metal=0.25)
    robot_rubber = make_simple_mat("robot_rubber", (0.05, 0.05, 0.055), rough=0.82, metal=0.0)

    awnings = [
        make_awning_mat("awning_terracotta", (0.42, 0.18, 0.13)),
        make_awning_mat("awning_olive", (0.20, 0.25, 0.17)),
        make_awning_mat("awning_cream", (0.62, 0.57, 0.48)),
        make_awning_mat("awning_slate", (0.17, 0.21, 0.25)),
        make_awning_mat("awning_ochre", (0.50, 0.37, 0.19)),
    ]

    # Calm 2300 eastern super-tall materials: solid stone-clad facade + darker bronze-stone exoskeleton
    sky_tower_facade = make_sky_tower_facade("sky_tower_facade")
    sky_tower_frame = make_simple_mat("sky_tower_frame", (0.19, 0.18, 0.165), rough=0.78)
    sky_tower_core = make_simple_mat("sky_tower_core", (0.045, 0.05, 0.055), rough=0.88)

    # 2300 Vertical City material suite (supertalls, PV skins, adaptive facades, sky parks, wind turbines)
    supertall_pv_skin = make_supertall_pv_skin("supertall_pv_skin")
    supertall_adaptive_warm = make_supertall_adaptive_facade(
        "supertall_adaptive_warm",
        spandrel_rgb=(0.34, 0.315, 0.275),
        shade_rgb=(0.24, 0.20, 0.155),
        floor_h=4.2,
        bay_w=3.2,
    )
    supertall_adaptive_cool = make_supertall_adaptive_facade(
        "supertall_adaptive_cool",
        spandrel_rgb=(0.28, 0.30, 0.32),
        shade_rgb=(0.15, 0.18, 0.21),
        floor_h=4.0,
        bay_w=3.0,
    )
    supertall_adaptive_timber = make_supertall_adaptive_facade(
        "supertall_adaptive_timber",
        spandrel_rgb=(0.33, 0.26, 0.195),
        shade_rgb=(0.22, 0.17, 0.12),
        floor_h=4.1,
        bay_w=3.1,
    )
    supertall_composite_dark = make_supertall_structure_mat(
        "supertall_composite_dark", (0.10, 0.105, 0.115), (0.15, 0.155, 0.165), rough=0.52, metal=0.34
    )
    supertall_mineral_pale = make_supertall_structure_mat(
        "supertall_mineral_pale", (0.37, 0.355, 0.325), (0.45, 0.435, 0.40), rough=0.78, metal=0.04
    )
    supertall_timber_hybrid = make_supertall_structure_mat(
        "supertall_timber_hybrid", (0.28, 0.21, 0.15), (0.36, 0.28, 0.20), rough=0.68, metal=0.06
    )
    supertall_bronze_alloy = make_supertall_structure_mat(
        "supertall_bronze_alloy", (0.18, 0.16, 0.13), (0.25, 0.22, 0.18), rough=0.46, metal=0.52
    )
    supertall_forest_foliage = make_supertall_forest_mat("supertall_forest_foliage")
    supertall_turbine_white = make_simple_mat("supertall_turbine_white", (0.22, 0.23, 0.25), rough=0.44, metal=0.28)
    vertiport_deck = make_supertall_structure_mat(
        "vertiport_deck", (0.18, 0.19, 0.20), (0.24, 0.25, 0.26), rough=0.68, metal=0.14
    )

    # 2300 Air Traffic materials (quiet electric air taxis, cargo drones, garden-tending drones)
    aircraft_hull_light = make_simple_mat("aircraft_hull_light", (0.76, 0.75, 0.72), rough=0.26, metal=0.12)
    aircraft_hull_cargo = make_simple_mat("aircraft_hull_cargo", (0.30, 0.33, 0.36), rough=0.40, metal=0.32)
    aircraft_hull_garden = make_simple_mat("aircraft_hull_garden", (0.58, 0.60, 0.52), rough=0.36, metal=0.12)
    aircraft_canopy = make_architectural_glass("aircraft_canopy", (0.018, 0.028, 0.042), rough=0.04)
    aircraft_carbon = make_simple_mat("aircraft_carbon", (0.075, 0.08, 0.088), rough=0.42, metal=0.28)
    aircraft_nav_white = make_emissive_nav_mat("aircraft_nav_white", (1.0, 0.94, 0.82), strength=18.0)
    aircraft_nav_amber = make_emissive_nav_mat("aircraft_nav_amber", (1.0, 0.64, 0.22), strength=12.0)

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
        make_distant_facade_material("dist_limestone", (0.52, 0.49, 0.43)),
        make_distant_facade_material("dist_terracotta", (0.44, 0.26, 0.19)),
        make_distant_facade_material("dist_brick", (0.37, 0.23, 0.18)),
        make_distant_facade_material("dist_timber", (0.44, 0.35, 0.26)),
        make_distant_facade_material("dist_concrete", (0.54, 0.52, 0.48)),
        make_distant_facade_material("dist_sandstone", (0.52, 0.42, 0.32)),
    ]

    royal_exchange_inscription = make_frieze_inscription_mat()
    bank_station_sign = make_bank_station_sign_mat()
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
        portland_sculpture=portland_sculpture,
        stpauls_portland_wall=stpauls_portland_wall,
        stpauls_portland_trim=stpauls_portland_trim,
        royal_exchange_inscription=royal_exchange_inscription,
        poultry_clock=poultry_clock,
        royal_exchange_clock=royal_exchange_clock,
        bank_station_sign=bank_station_sign,
        poultry_striped=poultry_striped,
        poultry_trim=poultry_trim,
        york_stone=york_stone,
        granite_setts=granite_setts,
        drainage_stone=drainage_stone,
        roof_slate=roof_slate,
        roof_copper=roof_copper,
        lead_dome=lead_dome,
        gilded_gold=gilded_gold,
        churchyard_lawn=churchyard_lawn,
        churchyard_path=churchyard_path,
        churchyard_flowerbed=churchyard_flowerbed,
        bronze_patina=bronze_patina,
        bronze_satin=bronze_satin,
        dark_iron=dark_iron,
        cast_iron_grate=cast_iron_grate,
        dark_glass=dark_glass,
        shopfront_glass=shopfront_glass,
        solar_tile=solar_tile,
        timber_fins=timber_fins,
        bench_timber=bench_timber,
        terracotta_wall=terracotta_wall,
        reclaimed_brick=reclaimed_brick,
        warm_limestone=warm_limestone,
        pale_concrete=pale_concrete,
        warm_sandstone=warm_sandstone,
        foliage_planter=foliage_planter,
        foliage_skygarden=foliage_skygarden,
        bark_london_plane=bark_london_plane,
        bark_mediterranean=bark_mediterranean,
        leaf_london_plane=leaf_london_plane,
        leaf_holm_oak=leaf_holm_oak,
        leaf_stone_pine=leaf_stone_pine,
        leaf_olive=leaf_olive,
        leaf_rain_garden=leaf_rain_garden,
        soil_mulch=soil_mulch,
        shade_sails=shade_sails,
        walbrook_water=walbrook_water,
        walbrook_bed=walbrook_bed,
        puddle_water=puddle_water,
        cafe_table_top=cafe_table_top,
        cafe_chair_metal=cafe_chair_metal,
        cafe_ceramic=cafe_ceramic,
        robot_body=robot_body,
        robot_trim=robot_trim,
        robot_rubber=robot_rubber,
        awnings=awnings,
        sky_tower_facade=sky_tower_facade,
        sky_tower_frame=sky_tower_frame,
        sky_tower_core=sky_tower_core,
        supertall_pv_skin=supertall_pv_skin,
        supertall_adaptive_warm=supertall_adaptive_warm,
        supertall_adaptive_cool=supertall_adaptive_cool,
        supertall_adaptive_timber=supertall_adaptive_timber,
        supertall_composite_dark=supertall_composite_dark,
        supertall_mineral_pale=supertall_mineral_pale,
        supertall_timber_hybrid=supertall_timber_hybrid,
        supertall_bronze_alloy=supertall_bronze_alloy,
        supertall_forest_foliage=supertall_forest_foliage,
        supertall_turbine_white=supertall_turbine_white,
        vertiport_deck=vertiport_deck,
        aircraft_hull_light=aircraft_hull_light,
        aircraft_hull_cargo=aircraft_hull_cargo,
        aircraft_hull_garden=aircraft_hull_garden,
        aircraft_canopy=aircraft_canopy,
        aircraft_carbon=aircraft_carbon,
        aircraft_nav_white=aircraft_nav_white,
        aircraft_nav_amber=aircraft_nav_amber,
        infill_solid_walls=infill_solid_walls,
        infill_facades=infill_facades,
    )
