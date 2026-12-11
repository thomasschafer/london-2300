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


def _make_stochastic_box_vec(
    nt: bpy.types.NodeTree,
    pos_out,
    scale: float,
    *,
    cell_scale: float = 0.28,
    preserve_z_courses: bool = True,
):
    """Break visible PBR image tiling & repeated hole/crack tells by offsetting box-projected
    coordinates per macro Voronoi cell and per object instance (keeping Z aligned when horizontal
    masonry courses must stay level)."""
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = cell_scale
    vor.inputs["Randomness"].default_value = 0.85
    nt.links.new(pos_out, vor.inputs["Vector"])

    sep_v = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(vor.outputs["Color"], sep_v.inputs["Color"])

    # Combine Voronoi cell hash with per-object Random so every pier/building samples a unique patch
    ox_add = nt.nodes.new("ShaderNodeMath")
    ox_add.operation = "MULTIPLY_ADD"
    ox_add.inputs[1].default_value = 3.7
    nt.links.new(sep_v.outputs["Red"], ox_add.inputs[0])
    nt.links.new(oi.outputs["Random"], ox_add.inputs[2])

    oy_add = nt.nodes.new("ShaderNodeMath")
    oy_add.operation = "MULTIPLY_ADD"
    oy_add.inputs[1].default_value = 3.7
    nt.links.new(sep_v.outputs["Green"], oy_add.inputs[0])
    nt.links.new(oi.outputs["Random"], oy_add.inputs[2])

    comb_off = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(ox_add.outputs["Value"], comb_off.inputs["X"])
    nt.links.new(oy_add.outputs["Value"], comb_off.inputs["Y"])
    if not preserve_z_courses:
        oz_mul = nt.nodes.new("ShaderNodeMath")
        oz_mul.operation = "MULTIPLY"
        oz_mul.inputs[1].default_value = 3.1
        nt.links.new(sep_v.outputs["Blue"], oz_mul.inputs[0])
        nt.links.new(oz_mul.outputs["Value"], comb_off.inputs["Z"])
    else:
        comb_off.inputs["Z"].default_value = 0.0

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(pos_out, mp.inputs["Vector"])

    vec_add = nt.nodes.new("ShaderNodeVectorMath")
    vec_add.operation = "ADD"
    nt.links.new(mp.outputs["Vector"], vec_add.inputs[0])
    nt.links.new(comb_off.outputs["Vector"], vec_add.inputs[1])
    return vec_add.outputs["Vector"]


def _add_procedural_stone_grain(
    nt: bpy.types.NodeTree,
    pos_out,
    *,
    grain_scale: float = 6.5,
    bump_strength: float = 0.24,
    rough_lo: float = 0.64,
    rough_hi: float = 0.88,
):
    """Non-repeating multi-octave oolitic limestone / sandstone micro-grain, roughness & fine bump.
    Replaces tiled concrete_wall_006 (which carried repeating tie-rod bolt holes and cracks)."""
    n_med = nt.nodes.new("ShaderNodeTexNoise")
    n_med.inputs["Scale"].default_value = grain_scale
    n_med.inputs["Detail"].default_value = 8.0
    n_med.inputs["Roughness"].default_value = 0.68
    nt.links.new(pos_out, n_med.inputs["Vector"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = grain_scale * 7.2
    n_fine.inputs["Detail"].default_value = 6.0
    n_fine.inputs["Roughness"].default_value = 0.72
    nt.links.new(pos_out, n_fine.inputs["Vector"])

    # Subtle fossil/pore pitting via Voronoi F1
    n_pore = nt.nodes.new("ShaderNodeTexVoronoi")
    n_pore.inputs["Scale"].default_value = grain_scale * 4.5
    nt.links.new(pos_out, n_pore.inputs["Vector"])

    comb = nt.nodes.new("ShaderNodeMix")
    comb.data_type = "FLOAT"
    comb.inputs["Factor"].default_value = 0.42
    nt.links.new(n_med.outputs["Fac"], comb.inputs["A"])
    nt.links.new(n_fine.outputs["Fac"], comb.inputs["B"])

    grain_mul = nt.nodes.new("ShaderNodeMapRange")
    grain_mul.clamp = True
    grain_mul.inputs["From Min"].default_value = 0.28
    grain_mul.inputs["From Max"].default_value = 0.72
    grain_mul.inputs["To Min"].default_value = 0.89
    grain_mul.inputs["To Max"].default_value = 1.09
    nt.links.new(comb.outputs["Result"], grain_mul.inputs["Value"])

    rough_out = nt.nodes.new("ShaderNodeMapRange")
    rough_out.clamp = True
    rough_out.inputs["From Min"].default_value = 0.28
    rough_out.inputs["From Max"].default_value = 0.72
    rough_out.inputs["To Min"].default_value = rough_lo
    rough_out.inputs["To Max"].default_value = rough_hi
    nt.links.new(comb.outputs["Result"], rough_out.inputs["Value"])

    h_mix = nt.nodes.new("ShaderNodeMix")
    h_mix.data_type = "FLOAT"
    h_mix.inputs["Factor"].default_value = 0.16
    nt.links.new(comb.outputs["Result"], h_mix.inputs["A"])
    nt.links.new(n_pore.outputs["Distance"], h_mix.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.010
    nt.links.new(h_mix.outputs["Result"], bump.inputs["Height"])
    return grain_mul.outputs["Result"], rough_out.outputs["Result"], bump.outputs["Normal"]


def _add_world_weathering_chain(
    nt: bpy.types.NodeTree,
    base_color_out,
    rough_out,
    *,
    ao_distance: float = 3.6,
    ao_soot_strength: float = 0.76,
    soot_rgb: tuple[float, float, float] = (0.030, 0.028, 0.026),
    bleach_rgb: tuple[float, float, float] | None = (0.85, 0.83, 0.78),
    bleach_strength: float = 0.44,
    base_grime_height: float = 1.8,
    base_grime_strength: float = 0.56,
    streak_strength: float = 0.58,
    replaced_block_strength: float = 0.0,
    replaced_block_rgb: tuple[float, float, float] = (0.84, 0.79, 0.69),
):
    """Layer unmistakable, distance-readable London weathering over any masonry albedo/roughness stream:
      1. Rain-washed chalk-white exposed vertical & upper faces (high AO, open to rain)
      2. Dual-scale Ambient Occlusion carbon-sulphation black crusts in sheltered recesses,
         under cornices, inside window reveals/pediments, flutes, and soffits
      3. Multi-orientation vertical dark runoff streaks pouring below projections & ledges
      4. Distinct 30-55 cm dark pavement splash grime band + damp green algae low down
      5. Discrete visibly cleaner replacement ashlar blocks (applied after soot so repairs read!)
      6. Macro roughness modulation breaking up uniform CG specular response."""
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos_out = geom.outputs["Position"]

    cur_col = base_color_out

    # Dual-scale Cycles AO: broad overhang/portico shelter + tight architectural recess/flute shelter
    ao_broad = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_broad.samples = 4
    ao_broad.inputs["Distance"].default_value = ao_distance

    ao_tight = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_tight.samples = 4
    ao_tight.inputs["Distance"].default_value = max(0.65, min(1.35, ao_distance * 0.40))

    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    # 1. Rain-washed chalky-white exposed Portland/limestone faces (works on BOTH vertical walls & ledges!)
    if bleach_rgb is not None and bleach_strength > 0.0:
        b_noise = nt.nodes.new("ShaderNodeTexNoise")
        b_noise.inputs["Scale"].default_value = 0.16
        b_noise.inputs["Detail"].default_value = 6.0
        b_noise.inputs["Roughness"].default_value = 0.66
        nt.links.new(pos_out, b_noise.inputs["Vector"])

        # Open sky/rain-exposed stone (AO > 0.74) bleaches bright chalky white
        ao_exp = nt.nodes.new("ShaderNodeMapRange")
        ao_exp.clamp = True
        ao_exp.inputs["From Min"].default_value = 0.72
        ao_exp.inputs["From Max"].default_value = 0.96
        ao_exp.inputs["To Min"].default_value = 0.0
        ao_exp.inputs["To Max"].default_value = 1.0
        nt.links.new(ao_broad.outputs["AO"], ao_exp.inputs["Value"])

        # Vertical walls (Normal.Z = 0) ARE rain-washed in London wind-driven rain; only undersides stay sheltered!
        up_exp = nt.nodes.new("ShaderNodeMapRange")
        up_exp.clamp = True
        up_exp.inputs["From Min"].default_value = -0.18
        up_exp.inputs["From Max"].default_value = 0.08
        up_exp.inputs["To Min"].default_value = 0.0
        up_exp.inputs["To Max"].default_value = 1.0
        nt.links.new(sep_n.outputs["Z"], up_exp.inputs["Value"])

        exp_mul = nt.nodes.new("ShaderNodeMath")
        exp_mul.operation = "MULTIPLY"
        nt.links.new(ao_exp.outputs["Result"], exp_mul.inputs[0])
        nt.links.new(up_exp.outputs["Result"], exp_mul.inputs[1])

        b_fac = nt.nodes.new("ShaderNodeMapRange")
        b_fac.clamp = True
        b_fac.inputs["From Min"].default_value = 0.34
        b_fac.inputs["From Max"].default_value = 0.66
        b_fac.inputs["To Min"].default_value = 0.35 * bleach_strength
        b_fac.inputs["To Max"].default_value = bleach_strength
        nt.links.new(b_noise.outputs["Fac"], b_fac.inputs["Value"])

        b_geom = nt.nodes.new("ShaderNodeMath")
        b_geom.operation = "MULTIPLY"
        b_geom.use_clamp = True
        nt.links.new(b_fac.outputs["Result"], b_geom.inputs[0])
        nt.links.new(exp_mul.outputs["Value"], b_geom.inputs[1])

        mix_b = nt.nodes.new("ShaderNodeMix")
        mix_b.data_type = "RGBA"
        mix_b.inputs["B"].default_value = (*bleach_rgb, 1.0)
        nt.links.new(b_geom.outputs["Value"], mix_b.inputs["Factor"])
        nt.links.new(cur_col, mix_b.inputs["A"])
        cur_col = mix_b.outputs["Result"]

    # 2. High-contrast vertical rain-runoff streaks below projections, cornices, sills & finials
    #    (isotropic in world XY so streaks read crisply on N/S, E/W, and angled walls alike!)
    if streak_strength > 0.0:
        s_map = nt.nodes.new("ShaderNodeMapping")
        s_map.inputs["Scale"].default_value = (0.85, 0.85, 0.055)
        nt.links.new(pos_out, s_map.inputs["Vector"])
        s_noise = nt.nodes.new("ShaderNodeTexNoise")
        s_noise.inputs["Scale"].default_value = 1.85
        s_noise.inputs["Detail"].default_value = 8.0
        s_noise.inputs["Roughness"].default_value = 0.72
        nt.links.new(s_map.outputs["Vector"], s_noise.inputs["Vector"])

        f_map = nt.nodes.new("ShaderNodeMapping")
        f_map.inputs["Scale"].default_value = (2.6, 2.6, 0.11)
        nt.links.new(pos_out, f_map.inputs["Vector"])
        f_noise = nt.nodes.new("ShaderNodeTexNoise")
        f_noise.inputs["Scale"].default_value = 2.4
        f_noise.inputs["Detail"].default_value = 7.0
        f_noise.inputs["Roughness"].default_value = 0.72
        nt.links.new(f_map.outputs["Vector"], f_noise.inputs["Vector"])

        s_comb = nt.nodes.new("ShaderNodeMix")
        s_comb.data_type = "FLOAT"
        s_comb.inputs["Factor"].default_value = 0.48
        nt.links.new(s_noise.outputs["Fac"], s_comb.inputs["A"])
        nt.links.new(f_noise.outputs["Fac"], s_comb.inputs["B"])

        # Sharp vertical streak mask: distinct dark runoff fingers clearly visible at 20-80 m!
        s_fac = nt.nodes.new("ShaderNodeMapRange")
        s_fac.clamp = True
        s_fac.inputs["From Min"].default_value = 0.43
        s_fac.inputs["From Max"].default_value = 0.56
        s_fac.inputs["To Min"].default_value = 0.0
        s_fac.inputs["To Max"].default_value = min(0.92, streak_strength * 1.25)
        nt.links.new(s_comb.outputs["Result"], s_fac.inputs["Value"])

        # Strongest below sheltered overhangs/sills/cornices (low AO), clearly legible on open walls too
        ao_drip = nt.nodes.new("ShaderNodeMapRange")
        ao_drip.clamp = True
        ao_drip.inputs["From Min"].default_value = 0.42
        ao_drip.inputs["From Max"].default_value = 0.98
        ao_drip.inputs["To Min"].default_value = 1.0
        ao_drip.inputs["To Max"].default_value = 0.55
        nt.links.new(ao_broad.outputs["AO"], ao_drip.inputs["Value"])

        # Keep horizontal top faces mostly free of vertical wall-drip streaks
        vert_w = nt.nodes.new("ShaderNodeMapRange")
        vert_w.clamp = True
        vert_w.inputs["From Min"].default_value = 0.45
        vert_w.inputs["From Max"].default_value = 0.85
        vert_w.inputs["To Min"].default_value = 1.0
        vert_w.inputs["To Max"].default_value = 0.15
        nt.links.new(sep_n.outputs["Z"], vert_w.inputs["Value"])

        s_mod1 = nt.nodes.new("ShaderNodeMath")
        s_mod1.operation = "MULTIPLY"
        nt.links.new(s_fac.outputs["Result"], s_mod1.inputs[0])
        nt.links.new(ao_drip.outputs["Result"], s_mod1.inputs[1])

        s_mod = nt.nodes.new("ShaderNodeMath")
        s_mod.operation = "MULTIPLY"
        s_mod.use_clamp = True
        nt.links.new(s_mod1.outputs["Value"], s_mod.inputs[0])
        nt.links.new(vert_w.outputs["Result"], s_mod.inputs[1])

        mix_s = nt.nodes.new("ShaderNodeMix")
        mix_s.data_type = "RGBA"
        mix_s.inputs["B"].default_value = (*soot_rgb, 1.0)
        nt.links.new(s_mod.outputs["Value"], mix_s.inputs["Factor"])
        nt.links.new(cur_col, mix_s.inputs["A"])
        cur_col = mix_s.outputs["Result"]

    # 3. Deep sheltered carbon-sulphation black crusts (under cornices, sills, window pediments,
    #    pilaster channels, flutes & soffits) — London Portland stone's unmistakable chiaroscuro!
    cur_rough = rough_out
    if ao_soot_strength > 0.0:
        ao_b_inv = nt.nodes.new("ShaderNodeMapRange")
        ao_b_inv.clamp = True
        ao_b_inv.inputs["From Min"].default_value = 0.46
        ao_b_inv.inputs["From Max"].default_value = 0.95
        ao_b_inv.inputs["To Min"].default_value = 1.0
        ao_b_inv.inputs["To Max"].default_value = 0.0
        nt.links.new(ao_broad.outputs["AO"], ao_b_inv.inputs["Value"])

        ao_t_inv = nt.nodes.new("ShaderNodeMapRange")
        ao_t_inv.clamp = True
        ao_t_inv.inputs["From Min"].default_value = 0.52
        ao_t_inv.inputs["From Max"].default_value = 0.97
        ao_t_inv.inputs["To Min"].default_value = 1.0
        ao_t_inv.inputs["To Max"].default_value = 0.0
        nt.links.new(ao_tight.outputs["AO"], ao_t_inv.inputs["Value"])

        ao_max = nt.nodes.new("ShaderNodeMath")
        ao_max.operation = "MAXIMUM"
        nt.links.new(ao_b_inv.outputs["Result"], ao_max.inputs[0])
        nt.links.new(ao_t_inv.outputs["Result"], ao_max.inputs[1])

        # Organic soot-crust edge noise so black deposits look ragged & mineral, never smooth CG AO!
        crust_n = nt.nodes.new("ShaderNodeTexNoise")
        crust_n.inputs["Scale"].default_value = 0.95
        crust_n.inputs["Detail"].default_value = 7.0
        crust_n.inputs["Roughness"].default_value = 0.72
        nt.links.new(pos_out, crust_n.inputs["Vector"])

        crust_mod = nt.nodes.new("ShaderNodeMapRange")
        crust_mod.clamp = True
        crust_mod.inputs["From Min"].default_value = 0.25
        crust_mod.inputs["From Max"].default_value = 0.75
        crust_mod.inputs["To Min"].default_value = 0.72 * ao_soot_strength
        crust_mod.inputs["To Max"].default_value = min(0.94, 1.18 * ao_soot_strength)
        nt.links.new(crust_n.outputs["Fac"], crust_mod.inputs["Value"])

        ao_soot = nt.nodes.new("ShaderNodeMath")
        ao_soot.operation = "MULTIPLY"
        ao_soot.use_clamp = True
        nt.links.new(ao_max.outputs["Value"], ao_soot.inputs[0])
        nt.links.new(crust_mod.outputs["Result"], ao_soot.inputs[1])

        # Downward-facing sheltered soffits accumulate thick black London sulphation crust
        under_fac = nt.nodes.new("ShaderNodeMapRange")
        under_fac.clamp = True
        under_fac.inputs["From Min"].default_value = -0.65
        under_fac.inputs["From Max"].default_value = -0.05
        under_fac.inputs["To Min"].default_value = min(0.92, ao_soot_strength * 1.15)
        under_fac.inputs["To Max"].default_value = 0.0
        nt.links.new(sep_n.outputs["Z"], under_fac.inputs["Value"])

        soot_tot = nt.nodes.new("ShaderNodeMath")
        soot_tot.operation = "MAXIMUM"
        soot_tot.use_clamp = True
        nt.links.new(ao_soot.outputs["Value"], soot_tot.inputs[0])
        nt.links.new(under_fac.outputs["Result"], soot_tot.inputs[1])

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.inputs["B"].default_value = (*soot_rgb, 1.0)
        nt.links.new(soot_tot.outputs["Value"], mix_ao.inputs["Factor"])
        nt.links.new(cur_col, mix_ao.inputs["A"])
        cur_col = mix_ao.outputs["Result"]

        # Black sulphation crusts are rougher & chalkier than rain-washed smooth limestone
        r_soot = nt.nodes.new("ShaderNodeMath")
        r_soot.operation = "MULTIPLY_ADD"
        r_soot.use_clamp = True
        r_soot.inputs[1].default_value = 0.24
        nt.links.new(soot_tot.outputs["Value"], r_soot.inputs[0])
        nt.links.new(cur_rough, r_soot.inputs[2])
        cur_rough = r_soot.outputs["Value"]

    # 4. Pavement-level splash grime band (intense 30-55 cm splash + fading damp rise + low algae)
    if base_grime_strength > 0.0:
        sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(pos_out, sep_z.inputs["Vector"])

        g_noise = nt.nodes.new("ShaderNodeTexNoise")
        g_noise.inputs["Scale"].default_value = 1.8
        g_noise.inputs["Detail"].default_value = 6.0
        nt.links.new(pos_out, g_noise.inputs["Vector"])

        z_pert = nt.nodes.new("ShaderNodeMath")
        z_pert.operation = "ADD"
        nt.links.new(sep_z.outputs["Z"], z_pert.inputs[0])
        n_scale = nt.nodes.new("ShaderNodeMath")
        n_scale.operation = "MULTIPLY"
        n_scale.inputs[1].default_value = 0.42
        nt.links.new(g_noise.outputs["Fac"], n_scale.inputs[0])
        nt.links.new(n_scale.outputs["Value"], z_pert.inputs[1])

        # Sharp lower splash band (Z = 0..0.62 m) + softer rising urban grime up to base_grime_height
        g_low = nt.nodes.new("ShaderNodeMapRange")
        g_low.clamp = True
        g_low.inputs["From Min"].default_value = 0.08
        g_low.inputs["From Max"].default_value = 0.62
        g_low.inputs["To Min"].default_value = min(0.86, base_grime_strength * 1.25)
        g_low.inputs["To Max"].default_value = 0.0
        nt.links.new(z_pert.outputs["Value"], g_low.inputs["Value"])

        g_hi = nt.nodes.new("ShaderNodeMapRange")
        g_hi.clamp = True
        g_hi.inputs["From Min"].default_value = 0.15
        g_hi.inputs["From Max"].default_value = base_grime_height
        g_hi.inputs["To Min"].default_value = base_grime_strength * 0.68
        g_hi.inputs["To Max"].default_value = 0.0
        nt.links.new(z_pert.outputs["Value"], g_hi.inputs["Value"])

        g_fac = nt.nodes.new("ShaderNodeMath")
        g_fac.operation = "MAXIMUM"
        g_fac.use_clamp = True
        nt.links.new(g_low.outputs["Result"], g_fac.inputs[0])
        nt.links.new(g_hi.outputs["Result"], g_fac.inputs[1])

        mix_g = nt.nodes.new("ShaderNodeMix")
        mix_g.data_type = "RGBA"
        mix_g.inputs["B"].default_value = (0.055, 0.052, 0.046, 1.0)
        nt.links.new(g_fac.outputs["Value"], mix_g.inputs["Factor"])
        nt.links.new(cur_col, mix_g.inputs["A"])
        cur_col = mix_g.outputs["Result"]

        # Patchy damp green-olive algae hugging Z = 0..0.58 m at shaded wall bases
        alg_z = nt.nodes.new("ShaderNodeMapRange")
        alg_z.clamp = True
        alg_z.inputs["From Min"].default_value = 0.04
        alg_z.inputs["From Max"].default_value = 0.58
        alg_z.inputs["To Min"].default_value = 0.52
        alg_z.inputs["To Max"].default_value = 0.0
        nt.links.new(z_pert.outputs["Value"], alg_z.inputs["Value"])

        alg_n = nt.nodes.new("ShaderNodeMapRange")
        alg_n.clamp = True
        alg_n.inputs["From Min"].default_value = 0.48
        alg_n.inputs["From Max"].default_value = 0.70
        alg_n.inputs["To Min"].default_value = 0.0
        alg_n.inputs["To Max"].default_value = 1.0
        nt.links.new(g_noise.outputs["Fac"], alg_n.inputs["Value"])

        alg_f = nt.nodes.new("ShaderNodeMath")
        alg_f.operation = "MULTIPLY"
        alg_f.use_clamp = True
        nt.links.new(alg_z.outputs["Result"], alg_f.inputs[0])
        nt.links.new(alg_n.outputs["Result"], alg_f.inputs[1])

        mix_alg = nt.nodes.new("ShaderNodeMix")
        mix_alg.data_type = "RGBA"
        mix_alg.inputs["B"].default_value = (0.045, 0.090, 0.026, 1.0)
        nt.links.new(alg_f.outputs["Value"], mix_alg.inputs["Factor"])
        nt.links.new(cur_col, mix_alg.inputs["A"])
        cur_col = mix_alg.outputs["Result"]

        r_damp = nt.nodes.new("ShaderNodeMix")
        r_damp.data_type = "FLOAT"
        r_damp.inputs["B"].default_value = 0.48
        nt.links.new(alg_f.outputs["Value"], r_damp.inputs["Factor"])
        nt.links.new(cur_rough, r_damp.inputs["A"])
        cur_rough = r_damp.outputs["Result"]

    # 5. Occasional visibly newer replacement ashlar blocks (applied AFTER soot/streaks so
    #    conservation repairs genuinely stand out as crisp paler/warmer dressed blocks!)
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
        blk.inputs["Scale"].default_value = 1.0
        blk.inputs["Mortar Size"].default_value = 0.008
        blk.inputs["Brick Width"].default_value = 1.05
        blk.inputs["Row Height"].default_value = 0.48
        blk.inputs["Color1"].default_value = (0.0, 0.0, 0.0, 1.0)
        blk.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1.0)
        blk.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(comb_r.outputs["Vector"], blk.inputs["Vector"])

        # ~13% of blocks are discrete newer warm honey-cream Portland replacement stones (clearly legible!)
        rep_mask = nt.nodes.new("ShaderNodeMapRange")
        rep_mask.clamp = True
        rep_mask.inputs["From Min"].default_value = 0.84
        rep_mask.inputs["From Max"].default_value = 0.88
        rep_mask.inputs["To Min"].default_value = 0.0
        rep_mask.inputs["To Max"].default_value = min(0.92, replaced_block_strength * 1.45)
        nt.links.new(blk.outputs["Color"], rep_mask.inputs["Value"])

        # Keep replacements on vertical masonry walls (above ground splash zone, not undersides)
        rep_z = nt.nodes.new("ShaderNodeMapRange")
        rep_z.clamp = True
        rep_z.inputs["From Min"].default_value = 0.7
        rep_z.inputs["From Max"].default_value = 1.4
        nt.links.new(sep_r.outputs["Z"], rep_z.inputs["Value"])

        rep_f = nt.nodes.new("ShaderNodeMath")
        rep_f.operation = "MULTIPLY"
        rep_f.use_clamp = True
        nt.links.new(rep_mask.outputs["Result"], rep_f.inputs[0])
        nt.links.new(rep_z.outputs["Result"], rep_f.inputs[1])

        mix_rep = nt.nodes.new("ShaderNodeMix")
        mix_rep.data_type = "RGBA"
        mix_rep.inputs["B"].default_value = (*replaced_block_rgb, 1.0)
        nt.links.new(rep_f.outputs["Value"], mix_rep.inputs["Factor"])
        nt.links.new(cur_col, mix_rep.inputs["A"])
        cur_col = mix_rep.outputs["Result"]

    # 6. Macro roughness modulation across every masonry surface (breaks up flat uniform CG specular response!)
    rm_noise = nt.nodes.new("ShaderNodeTexNoise")
    rm_noise.inputs["Scale"].default_value = 0.32
    rm_noise.inputs["Detail"].default_value = 5.0
    rm_noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(pos_out, rm_noise.inputs["Vector"])

    rm_range = nt.nodes.new("ShaderNodeMapRange")
    rm_range.clamp = True
    rm_range.inputs["From Min"].default_value = 0.30
    rm_range.inputs["From Max"].default_value = 0.72
    rm_range.inputs["To Min"].default_value = 0.76
    rm_range.inputs["To Max"].default_value = 1.24
    nt.links.new(rm_noise.outputs["Fac"], rm_range.inputs["Value"])

    r_final = nt.nodes.new("ShaderNodeMath")
    r_final.operation = "MULTIPLY"
    r_final.use_clamp = True
    nt.links.new(cur_rough, r_final.inputs[0])
    nt.links.new(rm_range.outputs["Result"], r_final.inputs[1])

    return cur_col, r_final.outputs["Value"]


def _apply_bevel_and_edge_wear(
    nt: bpy.types.NodeTree,
    bsdf: bpy.types.Node,
    col_out,
    rough_out,
    normal_out,
    *,
    bevel_radius: float = 0.032,
    edge_wear_rgb: tuple[float, float, float] = (0.78, 0.76, 0.70),
    edge_wear_strength: float = 0.24,
    edge_rough: float = 0.90,
) -> None:
    """Round razor-sharp architectural 90-degree edges via Cycles Bevel normal and blend
    chipped/worn pale arrises along geometric edges."""
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    bev = nt.nodes.new("ShaderNodeBevel")
    bev.samples = 2
    bev.inputs["Radius"].default_value = bevel_radius
    if normal_out is not None:
        nt.links.new(normal_out, bev.inputs["Normal"])

    # Geometric edge mask = 1 - dot(BevelNormal, TrueNormal)
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(bev.outputs["Normal"], dot.inputs[0])
    nt.links.new(geom.outputs["Normal"], dot.inputs[1])

    edge_f = nt.nodes.new("ShaderNodeMapRange")
    edge_f.clamp = True
    edge_f.inputs["From Min"].default_value = 0.996
    edge_f.inputs["From Max"].default_value = 0.92
    edge_f.inputs["To Min"].default_value = 0.0
    edge_f.inputs["To Max"].default_value = edge_wear_strength
    nt.links.new(dot.outputs["Value"], edge_f.inputs["Value"])

    # Break edge wear organically with noise so arrises look chipped, not uniformly outlined
    e_noise = nt.nodes.new("ShaderNodeTexNoise")
    e_noise.inputs["Scale"].default_value = 5.5
    e_noise.inputs["Detail"].default_value = 6.0
    nt.links.new(geom.outputs["Position"], e_noise.inputs["Vector"])

    edge_mod = nt.nodes.new("ShaderNodeMath")
    edge_mod.operation = "MULTIPLY"
    edge_mod.use_clamp = True
    nt.links.new(edge_f.outputs["Result"], edge_mod.inputs[0])
    nt.links.new(e_noise.outputs["Fac"], edge_mod.inputs[1])

    col_w = nt.nodes.new("ShaderNodeMix")
    col_w.data_type = "RGBA"
    col_w.inputs["B"].default_value = (*edge_wear_rgb, 1.0)
    nt.links.new(edge_mod.outputs["Value"], col_w.inputs["Factor"])
    nt.links.new(col_out, col_w.inputs["A"])
    nt.links.new(col_w.outputs["Result"], bsdf.inputs["Base Color"])

    r_w = nt.nodes.new("ShaderNodeMix")
    r_w.data_type = "FLOAT"
    r_w.inputs["B"].default_value = edge_rough
    nt.links.new(edge_mod.outputs["Value"], r_w.inputs["Factor"])
    nt.links.new(rough_out, r_w.inputs["A"])
    nt.links.new(r_w.outputs["Result"], bsdf.inputs["Roughness"])

    nt.links.new(bev.outputs["Normal"], bsdf.inputs["Normal"])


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
    """Real CC0 Poly Haven PBR texture set (stochastically offset to eliminate repeating cracks/holes!)
    + per-object variation + London weathering chain. Uses procedural oolitic stone grain when
    `polyhaven_asset == 'concrete_wall_006'` to completely eliminate its repeating tie-rod holes."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    if polyhaven_asset == "concrete_wall_006":
        grain_mul, rough_out, norm_out = _add_procedural_stone_grain(
            nt, pos, grain_scale=max(3.5, scale * 14.0), bump_strength=min(0.42, normal_strength * 0.45),
        )
        t_mix = nt.nodes.new("ShaderNodeMix")
        t_mix.data_type = "RGBA"
        t_mix.blend_type = "MULTIPLY"
        t_mix.inputs["Factor"].default_value = 1.0
        t_mix.inputs["A"].default_value = (*tint, 1.0)
        nt.links.new(grain_mul, t_mix.inputs["B"])
        col_out = t_mix.outputs["Result"]
        r_in = rough_out
    else:
        paths = polyhaven_pbr_paths(polyhaven_asset, res=res)
        stoch_vec = _make_stochastic_box_vec(nt, pos, scale, cell_scale=0.30, preserve_z_courses=True)
        diff = _load_image_box(nt, paths["diff"], stoch_vec, is_color=True)
        rough = _load_image_box(nt, paths["rough"], stoch_vec, is_color=False)
        nor = _load_image_box(nt, paths["nor"], stoch_vec, is_color=False)

        col_out = diff.outputs["Color"]
        if tint != (1.0, 1.0, 1.0):
            t_mix = nt.nodes.new("ShaderNodeMix")
            t_mix.data_type = "RGBA"
            t_mix.blend_type = "MULTIPLY"
            t_mix.inputs["Factor"].default_value = 1.0
            t_mix.inputs["B"].default_value = (*tint, 1.0)
            nt.links.new(col_out, t_mix.inputs["A"])
            col_out = t_mix.outputs["Result"]
        r_in = rough.outputs["Color"]
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
        norm_out = nm.outputs["Normal"]

    # Subtle per-object brightness & warmth variation so adjacent buildings/piers never look identical
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    v_rng = nt.nodes.new("ShaderNodeMapRange")
    v_rng.clamp = True
    v_rng.inputs["To Min"].default_value = 0.88
    v_rng.inputs["To Max"].default_value = 1.12
    nt.links.new(oi.outputs["Random"], v_rng.inputs["Value"])
    obj_var = nt.nodes.new("ShaderNodeMix")
    obj_var.data_type = "RGBA"
    obj_var.blend_type = "MULTIPLY"
    obj_var.inputs["Factor"].default_value = 1.0
    nt.links.new(col_out, obj_var.inputs["A"])
    nt.links.new(v_rng.outputs["Result"], obj_var.inputs["B"])

    r_mul = nt.nodes.new("ShaderNodeMath")
    r_mul.operation = "MULTIPLY"
    r_mul.use_clamp = True
    r_mul.inputs[1].default_value = rough_mult
    nt.links.new(r_in, r_mul.inputs[0])

    # Layer London weathering + bevelled rounded arrises
    w_col, w_rough = _add_world_weathering_chain(nt, obj_var.outputs["Result"], r_mul.outputs["Value"], **weather_kw)

    _apply_bevel_and_edge_wear(
        nt, bsdf, w_col, w_rough, norm_out,
        bevel_radius=0.028,
        edge_wear_rgb=(min(1.0, tint[0] * 0.92), min(1.0, tint[1] * 0.90), min(1.0, tint[2] * 0.85)),
        edge_wear_strength=0.22,
    )
    return m


def make_reclaimed_brick_pbr(name: str = "infill_reclaimed_brick_pbr") -> bpy.types.Material:
    """London reclaimed brickwork with strong brick-to-brick colour & roughness variation,
    stochastic tile-breaking, deeply recessed lime-stained mortar, bevelled corners, sill/cornice soot, and damp base algae."""
    paths = polyhaven_pbr_paths("brick_wall_001", res="1k")
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    stoch_vec = _make_stochastic_box_vec(nt, pos, 0.52, cell_scale=0.35, preserve_z_courses=True)
    diff = _load_image_box(nt, paths["diff"], stoch_vec, is_color=True)
    rough = _load_image_box(nt, paths["rough"], stoch_vec, is_color=False)
    nor = _load_image_box(nt, paths["nor"], stoch_vec, is_color=False)

    # World-space per-brick colour variation (London stock yellow-ochre, russet red, smoky kiln dark!)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])
    sum_xy = nt.nodes.new("ShaderNodeMath"); sum_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], sum_xy.inputs[0]); nt.links.new(sep.outputs["Y"], sum_xy.inputs[1])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sum_xy.outputs["Value"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Y"])

    b_var = nt.nodes.new("ShaderNodeTexBrick")
    b_var.offset = 0.5
    b_var.inputs["Scale"].default_value = 3.8
    b_var.inputs["Mortar Size"].default_value = 0.028
    b_var.inputs["Mortar Smooth"].default_value = 0.25
    b_var.inputs["Brick Width"].default_value = 0.90
    b_var.inputs["Row Height"].default_value = 0.30
    b_var.inputs["Color1"].default_value = (0.38, 0.22, 0.16, 1.0)
    b_var.inputs["Color2"].default_value = (0.92, 0.72, 0.50, 1.0)
    b_var.inputs["Mortar"].default_value = (0.32, 0.30, 0.26, 1.0)
    nt.links.new(comb.outputs["Vector"], b_var.inputs["Vector"])

    # Per-building kiln-batch variation via Object Info -> Random
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    hue_b = nt.nodes.new("ShaderNodeHueSaturation")
    h_map = nt.nodes.new("ShaderNodeMapRange")
    h_map.inputs["To Min"].default_value = 0.46
    h_map.inputs["To Max"].default_value = 0.54
    nt.links.new(oi.outputs["Random"], h_map.inputs["Value"])
    v_map = nt.nodes.new("ShaderNodeMapRange")
    v_map.inputs["To Min"].default_value = 0.85
    v_map.inputs["To Max"].default_value = 1.15
    nt.links.new(oi.outputs["Random"], v_map.inputs["Value"])
    nt.links.new(h_map.outputs["Result"], hue_b.inputs["Hue"])
    nt.links.new(v_map.outputs["Result"], hue_b.inputs["Value"])
    nt.links.new(b_var.outputs["Color"], hue_b.inputs["Color"])

    # Multiply PBR brick detail by varied kiln brick tones
    col_m = nt.nodes.new("ShaderNodeMix")
    col_m.data_type = "RGBA"
    col_m.blend_type = "MULTIPLY"
    col_m.inputs["Factor"].default_value = 0.92
    nt.links.new(diff.outputs["Color"], col_m.inputs["A"])
    nt.links.new(hue_b.outputs["Color"], col_m.inputs["B"])

    r_mul = nt.nodes.new("ShaderNodeMath")
    r_mul.operation = "MULTIPLY"
    r_mul.use_clamp = True
    r_mul.inputs[1].default_value = 1.05
    nt.links.new(rough.outputs["Color"], r_mul.inputs[0])

    w_col, w_rough = _add_world_weathering_chain(
        nt, col_m.outputs["Result"], r_mul.outputs["Value"],
        ao_distance=2.6,
        ao_soot_strength=0.68,
        soot_rgb=(0.036, 0.033, 0.030),
        bleach_rgb=(0.66, 0.56, 0.46),
        bleach_strength=0.16,
        base_grime_height=1.7,
        base_grime_strength=0.52,
        streak_strength=0.44,
    )

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.05
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])

    # Recessed stained mortar bump
    mbump = nt.nodes.new("ShaderNodeBump")
    mbump.inputs["Strength"].default_value = 0.35
    mbump.inputs["Distance"].default_value = 0.020
    mbump.invert = True
    nt.links.new(b_var.outputs["Fac"], mbump.inputs["Height"])
    nt.links.new(nm.outputs["Normal"], mbump.inputs["Normal"])

    _apply_bevel_and_edge_wear(
        nt, bsdf, w_col, w_rough, mbump.outputs["Normal"],
        bevel_radius=0.022, edge_wear_rgb=(0.56, 0.40, 0.30), edge_wear_strength=0.22,
    )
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
    """Real CC0 PBR paving with stochastic tile-breaking, irregular tonal variation, foot-traffic wear, and damp stains."""
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    if polyhaven_asset == "concrete_wall_006":
        grain_mul, grain_rough, grain_nor_out = _add_procedural_stone_grain(
            nt, pos, grain_scale=max(4.5, scale * 10.0), bump_strength=min(0.42, normal_strength * 0.45),
            rough_lo=rough_range[0], rough_hi=rough_range[1],
        )
        t_mix = nt.nodes.new("ShaderNodeMix")
        t_mix.data_type = "RGBA"
        t_mix.blend_type = "MULTIPLY"
        t_mix.inputs["Factor"].default_value = 1.0
        t_mix.inputs["A"].default_value = (*tint, 1.0)
        nt.links.new(grain_mul, t_mix.inputs["B"])
        base_rough_out = grain_rough
        base_nor_out = grain_nor_out
    else:
        paths = polyhaven_pbr_paths(polyhaven_asset, res="1k")
        stoch_vec = _make_stochastic_box_vec(nt, pos, scale, cell_scale=0.35, preserve_z_courses=False)
        diff = _load_image_box(nt, paths["diff"], stoch_vec, is_color=True, blend=0.15)
        rough = _load_image_box(nt, paths["rough"], stoch_vec, is_color=False, blend=0.15)
        nor = _load_image_box(nt, paths["nor"], stoch_vec, is_color=False, blend=0.15)

        t_mix = nt.nodes.new("ShaderNodeMix")
        t_mix.data_type = "RGBA"
        t_mix.blend_type = "MULTIPLY"
        t_mix.inputs["Factor"].default_value = 1.0
        t_mix.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(diff.outputs["Color"], t_mix.inputs["A"])
        base_rough_out = rough.outputs["Color"]
        nm_p = nt.nodes.new("ShaderNodeNormalMap")
        nm_p.inputs["Strength"].default_value = normal_strength
        nt.links.new(nor.outputs["Color"], nm_p.inputs["Color"])
        base_nor_out = nm_p.outputs["Normal"]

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
    ao.samples = 4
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
    nt.links.new(base_rough_out, r_map.inputs["Value"])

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

    nt.links.new(base_nor_out, bsdf.inputs["Normal"])
    return m


def make_striped_poultry_stone(name: str = "no1_poultry_striped") -> bpy.types.Material:
    """No 1 Poultry's banded pink & yellow Australian sandstone with dressed ashlar block joints,
    non-repeating sandstone micro-grain, and heavy 300-year London weathering (black cornice/bay soot,
    dark vertical rain-runoff streaks below parapet/clock/sills, faded rain-washed faces, dark base
    splash grime, occasional newer replacement sandstone blocks, and bevelled arrises)."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    grain_mul, rough_out, grain_norm = _add_procedural_stone_grain(
        nt, pos, grain_scale=5.5, bump_strength=0.28, rough_lo=0.68, rough_hi=0.90,
    )

    # Sharp horizontal pink / yellow sandstone courses (~1.3m period)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 0.44
    wave.inputs["Distortion"].default_value = 0.04
    nt.links.new(pos, wave.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.42, 0.21, 0.16, 1.0)  # weathered faded terracotta-pink sandstone
    ramp.color_ramp.elements[1].position = 0.48
    ramp.color_ramp.elements[1].color = (0.54, 0.41, 0.22, 1.0)  # aged warm ochre-yellow sandstone
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])

    # Dressed sandstone cladding block-to-block variation & recessed mortar joints within each stripe!
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])
    sum_xy = nt.nodes.new("ShaderNodeMath"); sum_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], sum_xy.inputs[0]); nt.links.new(sep.outputs["Y"], sum_xy.inputs[1])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sum_xy.outputs["Value"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Y"])

    cladding = nt.nodes.new("ShaderNodeTexBrick")
    cladding.offset = 0.5
    cladding.inputs["Scale"].default_value = 1.0
    cladding.inputs["Mortar Size"].default_value = 0.010
    cladding.inputs["Mortar Smooth"].default_value = 0.25
    cladding.inputs["Brick Width"].default_value = 1.10
    cladding.inputs["Row Height"].default_value = 0.56
    cladding.inputs["Color1"].default_value = (0.86, 0.85, 0.83, 1.0)
    cladding.inputs["Color2"].default_value = (1.10, 1.08, 1.05, 1.0)
    cladding.inputs["Mortar"].default_value = (0.58, 0.56, 0.52, 1.0)
    nt.links.new(comb.outputs["Vector"], cladding.inputs["Vector"])

    # Multiply stripes by grain and block variation
    m1 = nt.nodes.new("ShaderNodeMix")
    m1.data_type = "RGBA"
    m1.blend_type = "MULTIPLY"
    m1.inputs["Factor"].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], m1.inputs["A"])
    nt.links.new(grain_mul, m1.inputs["B"])

    m2 = nt.nodes.new("ShaderNodeMix")
    m2.data_type = "RGBA"
    m2.blend_type = "MULTIPLY"
    m2.inputs["Factor"].default_value = 0.85
    nt.links.new(m1.outputs["Result"], m2.inputs["A"])
    nt.links.new(cladding.outputs["Color"], m2.inputs["B"])

    w_col, w_rough = _add_world_weathering_chain(
        nt,
        m2.outputs["Result"],
        rough_out,
        ao_distance=3.4,
        ao_soot_strength=0.78,
        soot_rgb=(0.038, 0.035, 0.032),
        bleach_rgb=(0.68, 0.58, 0.44),
        bleach_strength=0.34,
        base_grime_height=2.1,
        base_grime_strength=0.62,
        streak_strength=0.68,
        replaced_block_strength=0.22,
        replaced_block_rgb=(0.62, 0.46, 0.28),
    )

    bump_j = nt.nodes.new("ShaderNodeBump")
    bump_j.inputs["Strength"].default_value = 0.24
    bump_j.inputs["Distance"].default_value = 0.016
    bump_j.invert = True
    nt.links.new(cladding.outputs["Fac"], bump_j.inputs["Height"])
    nt.links.new(grain_norm, bump_j.inputs["Normal"])

    _apply_bevel_and_edge_wear(
        nt, bsdf, w_col, w_rough, bump_j.outputs["Normal"],
        bevel_radius=0.028,
        edge_wear_rgb=(0.66, 0.56, 0.42),
        edge_wear_strength=0.26,
        edge_rough=0.90,
    )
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


def _find_sans_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/GillSans.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return _find_serif_font(size)


def generate_royal_exchange_inscription() -> tuple[str, str]:
    """Generate razor-sharp 2x-supersampled albedo + deep bump textures for the Royal Exchange
    frieze inscription ('THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF', B7)."""
    os.makedirs(GENERATED_TEX_DIR, exist_ok=True)
    col_path = os.path.join(GENERATED_TEX_DIR, "royal_exchange_frieze_col_v3.png")
    bump_path = os.path.join(GENERATED_TEX_DIR, "royal_exchange_frieze_bump_v3.png")
    if os.path.exists(col_path) and os.path.exists(bump_path):
        return col_path, bump_path

    w, h = 4096, 320
    text = "THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"
    col_img = Image.new("RGB", (w, h), (222, 215, 200))
    bump_img = Image.new("L", (w, h), 215)

    draw_c = ImageDraw.Draw(col_img)
    draw_b = ImageDraw.Draw(bump_img)

    for y in (18, 28, h - 28, h - 18):
        draw_c.line([(36, y), (w - 36, y)], fill=(154, 146, 132), width=6)
        draw_b.line([(36, y), (w - 36, y)], fill=100, width=6)

    font = _find_serif_font(124)
    bbox = draw_c.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (w - tw) // 2 - bbox[0]
    ty = (h - th) // 2 - bbox[1] - 4

    # High-contrast deeply V-carved darkened Roman capitals readable from across Bank junction
    draw_c.text((tx + 5, ty + 6), text, fill=(38, 35, 30), font=font)
    draw_c.text((tx, ty), text, fill=(56, 52, 46), font=font)
    draw_b.text((tx, ty), text, fill=18, font=font)

    col_img.save(col_path)
    bump_img.save(bump_path)
    return col_path, bump_path


def generate_bank_station_sign() -> str:
    """A9: Generate crisp vitreous-enamel & inlaid-brass crossbar nameplate for the 3D cast-bronze
    Bank station Underground roundel on its carved stone plinth."""
    os.makedirs(GENERATED_TEX_DIR, exist_ok=True)
    path = os.path.join(GENERATED_TEX_DIR, "bank_station_bar_2300_v3.png")
    if os.path.exists(path):
        return path

    w, h = 1024, 200
    img = Image.new("RGB", (w, h), (28, 38, 52))
    draw = ImageDraw.Draw(img)
    # Brushed-brass top & bottom enamel trim fillets
    draw.rectangle((0, 0, w - 1, 14), fill=(184, 152, 92))
    draw.rectangle((0, h - 15, w - 1, h - 1), fill=(184, 152, 92))
    draw.rectangle((0, 0, 14, h - 1), fill=(184, 152, 92))
    draw.rectangle((w - 15, 0, w - 1, h - 1), fill=(184, 152, 92))
    font = _find_sans_font(104)
    text = "BANK · TUBE"
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text(((w - tw) // 2 - bb[0], (h - th) // 2 - bb[1] - 2), text, fill=(232, 212, 166), font=font)
    img.save(path)
    return path


def generate_clock_face(
    filename: str,
    bg_rgb: tuple[int, int, int],
    ring_rgb: tuple[int, int, int],
    hand_rgb: tuple[int, int, int],
    hour: int = 10,
    minute: int = 30,
) -> str:
    """Generate a high-resolution, 2x-supersampled, legible classical/postmodern architectural
    clock dial texture with crisp bold Roman numerals and tapered hands set to `hour:minute`."""
    os.makedirs(GENERATED_TEX_DIR, exist_ok=True)
    path = os.path.join(GENERATED_TEX_DIR, filename)
    if os.path.exists(path):
        return path

    # Render at 2048x2048 and downsample to 1024x1024 (LANCZOS) so thin serifs never alias or garble
    sz = 2048
    img = Image.new("RGB", (sz, sz), bg_rgb)
    draw = ImageDraw.Draw(img)
    cx, cy = sz // 2, sz // 2

    # Outer bezel rings & crisp minute chapter track
    draw.ellipse((cx - 960, cy - 960, cx + 960, cy + 960), outline=ring_rgb, width=54)
    draw.ellipse((cx - 860, cy - 860, cx + 860, cy + 860), outline=ring_rgb, width=16)
    draw.ellipse((cx - 778, cy - 778, cx + 778, cy + 778), outline=ring_rgb, width=10)
    draw.ellipse((cx - 505, cy - 505, cx + 505, cy + 505), outline=ring_rgb, width=8)

    # 60 crisp minute ticks around chapter ring
    for m_i in range(60):
        ang = math.radians(m_i * 6.0 - 90.0)
        is_hr = (m_i % 5 == 0)
        r0 = 782 if is_hr else 806
        r1 = 852
        w_t = 22 if is_hr else 8
        draw.line(
            [(cx + int(r0 * math.cos(ang)), cy + int(r0 * math.sin(ang))),
             (cx + int(r1 * math.cos(ang)), cy + int(r1 * math.sin(ang)))],
            fill=ring_rgb,
            width=w_t,
        )

    # Bold high-contrast Roman numerals (watchmaker's IIII for classic London dials) centered accurately
    font_big = _find_serif_font(156)
    font_med = _find_serif_font(134)
    numerals = ["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]
    for i, num in enumerate(numerals):
        ang = math.radians(i * 30.0 - 90.0)
        r_num = 640
        rx = cx + int(r_num * math.cos(ang))
        ry = cy + int(r_num * math.sin(ang))
        fnt = font_med if len(num) >= 3 else font_big
        bb = draw.textbbox((0, 0), num, font=fnt)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        draw.text((rx - tw // 2 - bb[0], ry - th // 2 - bb[1]), num, fill=ring_rgb, font=fnt)

    def _draw_tapered_hand(ang_rad: float, length: float, tail: float, w_base: float, w_tip: float) -> None:
        ca, sa = math.cos(ang_rad), math.sin(ang_rad)
        px, py = -sa, ca
        pts = [
            (cx - tail * ca - w_base * 0.65 * px, cy - tail * sa - w_base * 0.65 * py),
            (cx - tail * ca + w_base * 0.65 * px, cy - tail * sa + w_base * 0.65 * py),
            (cx + length * 0.80 * ca + w_tip * 1.45 * px, cy + length * 0.80 * sa + w_tip * 1.45 * py),
            (cx + length * ca, cy + length * sa),
            (cx + length * 0.80 * ca - w_tip * 1.45 * px, cy + length * 0.80 * sa - w_tip * 1.45 * py),
        ]
        draw.polygon(pts, fill=hand_rgb)

    hr_frac = ((hour % 12) + minute / 60.0) / 12.0
    min_frac = (minute % 60) / 60.0
    hour_ang = math.radians(hr_frac * 360.0 - 90.0)
    min_ang = math.radians(min_frac * 360.0 - 90.0)

    _draw_tapered_hand(hour_ang, length=460.0, tail=105.0, w_base=34.0, w_tip=18.0)
    _draw_tapered_hand(min_ang, length=670.0, tail=135.0, w_base=24.0, w_tip=12.0)
    draw.ellipse((cx - 56, cy - 56, cx + 56, cy + 56), fill=hand_rgb)
    draw.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=bg_rgb)

    img = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    img.save(path)
    return path


def generate_sign_panel(
    filename: str,
    lines: list[str],
    style: str = "carved_stone",
    bg_rgb: tuple[int, int, int] | None = None,
    fg_rgb: tuple[int, int, int] | None = None,
    width: int = 1024,
    height: int = 256,
) -> tuple[str, str]:
    """Generate a crisp 2x-supersampled architectural signage texture (color + subtle bump)
    in mature 2300 materials: carved_stone, brass_inlaid, painted_wood, or programmable_glass."""
    os.makedirs(GENERATED_TEX_DIR, exist_ok=True)
    col_path = os.path.join(GENERATED_TEX_DIR, filename)
    bump_path = os.path.join(GENERATED_TEX_DIR, filename.replace(".png", "_bump.png"))
    if os.path.exists(col_path) and os.path.exists(bump_path):
        return col_path, bump_path

    w2, h2 = width * 2, height * 2
    defaults = {
        "carved_stone": ((214, 206, 190), (84, 78, 69), (168, 160, 146)),
        "brass_inlaid": ((44, 46, 48), (206, 180, 122), (144, 124, 84)),
        "painted_wood": ((52, 66, 56), (228, 222, 206), (168, 162, 146)),
        "programmable_glass": ((24, 28, 32), (196, 188, 168), (82, 92, 98)),
    }
    d_bg, d_fg, d_border = defaults.get(style, defaults["carved_stone"])
    bg = bg_rgb or d_bg
    fg = fg_rgb or d_fg

    col = Image.new("RGB", (w2, h2), bg)
    bump = Image.new("L", (w2, h2), 180 if style == "carved_stone" else 128)
    dc = ImageDraw.Draw(col)
    db = ImageDraw.Draw(bump)

    # Subtle architectural border rule
    pad = max(14, h2 // 18)
    if style == "programmable_glass":
        dc.rectangle((pad, pad, w2 - pad, h2 - pad), outline=d_border, width=4)
        # Thin divider rule beneath header line
        if len(lines) >= 2:
            div_y = int(h2 * 0.30)
            dc.line([(pad * 2, div_y), (w2 - pad * 2, div_y)], fill=d_border, width=3)
    else:
        dc.rectangle((pad, pad, w2 - pad, h2 - pad), outline=d_border, width=6)
        db.rectangle((pad, pad, w2 - pad, h2 - pad), outline=90 if style == "carved_stone" else 175, width=6)

    n_lines = max(1, len(lines))
    for idx, txt in enumerate(lines):
        if style == "programmable_glass":
            f_sz = int(h2 * (0.135 if idx == 0 else 0.115))
            fnt = _find_sans_font(f_sz)
            bb = dc.textbbox((0, 0), txt, font=fnt)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx = pad * 2 + 12 - bb[0]
            slot_h = (h2 - pad * 3) / float(n_lines)
            ty = int(pad * 1.5 + (idx + 0.5) * slot_h - th * 0.5 - bb[1])
            line_col = fg if idx == 0 else (168, 164, 152)
            dc.text((tx, ty), txt, fill=line_col, font=fnt)
        else:
            base_frac = 0.50 if n_lines == 1 else (0.36 if idx == 0 else 0.25)
            f_sz = int(h2 * base_frac)
            fnt = _find_serif_font(f_sz) if style in ("carved_stone", "brass_inlaid") else _find_sans_font(f_sz)
            # Shrink font cleanly if line exceeds 86% of panel width
            while f_sz > 32:
                bb = dc.textbbox((0, 0), txt, font=fnt)
                if (bb[2] - bb[0]) <= w2 * 0.86:
                    break
                f_sz = int(f_sz * 0.90)
                fnt = _find_serif_font(f_sz) if style in ("carved_stone", "brass_inlaid") else _find_sans_font(f_sz)
            bb = dc.textbbox((0, 0), txt, font=fnt)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx = (w2 - tw) // 2 - bb[0]
            if n_lines == 1:
                ty = (h2 - th) // 2 - bb[1]
            else:
                cy_frac = 0.34 if idx == 0 else 0.72
                ty = int(h2 * cy_frac - th * 0.5 - bb[1])
            if style == "carved_stone":
                dc.text((tx + 4, ty + 4), txt, fill=(64, 58, 50), font=fnt)
                dc.text((tx, ty), txt, fill=fg, font=fnt)
                db.text((tx, ty), txt, fill=32, font=fnt)
            elif style == "brass_inlaid":
                dc.text((tx, ty), txt, fill=fg, font=fnt)
                db.text((tx, ty), txt, fill=228, font=fnt)
            else:
                dc.text((tx, ty), txt, fill=fg, font=fnt)
                db.text((tx, ty), txt, fill=148, font=fnt)

    col = col.resize((width, height), Image.Resampling.LANCZOS)
    bump = bump.resize((width, height), Image.Resampling.LANCZOS)
    col.save(col_path)
    bump.save(bump_path)
    return col_path, bump_path


def make_sign_panel_mat(
    name: str,
    filename: str,
    lines: list[str],
    style: str = "carved_stone",
    bg_rgb: tuple[int, int, int] | None = None,
    fg_rgb: tuple[int, int, int] | None = None,
    width: int = 1024,
    height: int = 256,
) -> bpy.types.Material:
    """Build a physically grounded 2300 signage material (carved stone, brass inlaid, painted wood,
    or low-contrast matte programmable-glass civic panel)."""
    col_path, bump_path = generate_sign_panel(filename, lines, style=style, bg_rgb=bg_rgb, fg_rgb=fg_rgb, width=width, height=height)
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = bpy.data.images.load(col_path, check_existing=True)
    t_col.image.colorspace_settings.name = "sRGB"
    t_col.extension = "CLIP"
    nt.links.new(tc.outputs["UV"], t_col.inputs["Vector"])
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

    if style == "programmable_glass":
        bsdf.inputs["Roughness"].default_value = 0.24
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.65
            bsdf.inputs["Coat Roughness"].default_value = 0.08
        if "Emission Color" in bsdf.inputs:
            nt.links.new(t_col.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 0.35
    else:
        t_bmp = nt.nodes.new("ShaderNodeTexImage")
        t_bmp.image = bpy.data.images.load(bump_path, check_existing=True)
        t_bmp.image.colorspace_settings.name = "Non-Color"
        t_bmp.extension = "CLIP"
        nt.links.new(tc.outputs["UV"], t_bmp.inputs["Vector"])

        bsdf.inputs["Roughness"].default_value = 0.78 if style == "carved_stone" else (0.36 if style == "brass_inlaid" else 0.64)
        bsdf.inputs["Metallic"].default_value = 0.42 if style == "brass_inlaid" else 0.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.38 if style == "carved_stone" else 0.22
        bump.inputs["Distance"].default_value = 0.02
        nt.links.new(t_bmp.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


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
    ao.samples = 4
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


def make_clock_mat(
    name: str,
    filename: str,
    bg_rgb,
    ring_rgb,
    hand_rgb,
    hour: int = 10,
    minute: int = 30,
) -> bpy.types.Material:
    path = generate_clock_face(filename, bg_rgb, ring_rgb, hand_rgb, hour=hour, minute=minute)
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path, check_existing=True)
    tex.image.colorspace_settings.name = "sRGB"
    nt.links.new(tc.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.32
    return m


def make_architectural_glass(
    name: str,
    tint: tuple[float, float, float],
    rough: float = 0.025,
    is_shopfront: bool = False,
    has_blinds: bool = True,
    interior_emission: float = 0.045,
) -> bpy.types.Material:
    """Physically layered architectural window glazing:
      - True single-layer dielectric Fresnel (IOR = 1.52, zero double-coat mirror!) blending:
          (a) A visible 3D view-parallax recessed interior room behind the glass (recessed back wall,
              warm ceiling / soft interior lights, shelves/counters on shopfronts, per-bay varied
              roller blinds & occasional warm lamps on upper floors, or leaded quarry dark nave on
              cathedral/church glazing)
          (b) Matching Cycles scene reflection of street, trees & pale June sky at grazing angles
      - Gentle per-pane tilt + float-glass pillow ripple + subtle lower-pane dust/grime roughness."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    norm = geom.outputs["Normal"]
    inc = geom.outputs["Incoming"]  # points from shading point TOWARD camera

    # 1. Per-bay & per-pane world quantization aligned to real storeys (never splits a shopfront door!)
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep_p.inputs["Vector"])

    # Coarse room-bay cell (~3.6 m wide x storey height)
    floor_h = 4.9 if is_shopfront else 3.6
    mp_room = nt.nodes.new("ShaderNodeMapping")
    mp_room.inputs["Scale"].default_value = (0.28, 0.28, 1.0 / floor_h)
    nt.links.new(pos, mp_room.inputs["Vector"])
    room_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    room_vor.inputs["Scale"].default_value = 1.0
    room_vor.inputs["Randomness"].default_value = 0.0
    nt.links.new(mp_room.outputs["Vector"], room_vor.inputs["Vector"])
    sep_r = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(room_vor.outputs["Color"], sep_r.inputs["Color"])

    # Fine pane-grid cell for subtle glass-pane tilt variation (~1.4 m x storey height on shopfronts, ~1.2 m x 1.8 m uppers)
    mp_pane = nt.nodes.new("ShaderNodeMapping")
    mp_pane.inputs["Scale"].default_value = (0.65, 0.65, 0.20 if is_shopfront else 0.52)
    nt.links.new(pos, mp_pane.inputs["Vector"])
    pane_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    pane_vor.inputs["Scale"].default_value = 1.0
    pane_vor.inputs["Randomness"].default_value = 0.0
    nt.links.new(mp_pane.outputs["Vector"], pane_vor.inputs["Vector"])

    # 2. Per-pane slight normal tilt + float-glass roller-wave ripple (subtle & natural, never broken!)
    tilt_off = nt.nodes.new("ShaderNodeVectorMath")
    tilt_off.operation = "SUBTRACT"
    tilt_off.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(pane_vor.outputs["Color"], tilt_off.inputs[0])

    tilt_sc = nt.nodes.new("ShaderNodeVectorMath")
    tilt_sc.operation = "SCALE"
    tilt_sc.inputs["Scale"].default_value = 0.015 if is_shopfront else 0.022
    nt.links.new(tilt_off.outputs["Vector"], tilt_sc.inputs[0])

    n_add = nt.nodes.new("ShaderNodeVectorMath")
    n_add.operation = "ADD"
    nt.links.new(norm, n_add.inputs[0])
    nt.links.new(tilt_sc.outputs["Vector"], n_add.inputs[1])

    n_norm = nt.nodes.new("ShaderNodeVectorMath")
    n_norm.operation = "NORMALIZE"
    nt.links.new(n_add.outputs["Vector"], n_norm.inputs[0])

    wave_n = nt.nodes.new("ShaderNodeTexNoise")
    wave_n.inputs["Scale"].default_value = 0.85 if is_shopfront else 1.25
    wave_n.inputs["Detail"].default_value = 2.0
    nt.links.new(pos, wave_n.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.014 if is_shopfront else (0.040 if not has_blinds else 0.020)
    bump.inputs["Distance"].default_value = 0.010
    nt.links.new(wave_n.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(n_norm.outputs["Vector"], bump.inputs["Normal"])
    glass_normal = bump.outputs["Normal"]

    # 3. True 3D view-ray parallax intersection onto a recessed interior room plane behind the glass:
    #    P_int = Position - Incoming * (room_depth / max(dot(Incoming, Normal), 0.22))
    dot_in = nt.nodes.new("ShaderNodeVectorMath")
    dot_in.operation = "DOT_PRODUCT"
    nt.links.new(inc, dot_in.inputs[0])
    nt.links.new(norm, dot_in.inputs[1])

    dn_abs = nt.nodes.new("ShaderNodeMath")
    dn_abs.operation = "ABSOLUTE"
    nt.links.new(dot_in.outputs["Value"], dn_abs.inputs[0])

    dn_safe = nt.nodes.new("ShaderNodeMath")
    dn_safe.operation = "MAXIMUM"
    dn_safe.inputs[1].default_value = 0.22
    nt.links.new(dn_abs.outputs["Value"], dn_safe.inputs[0])

    depth_div = nt.nodes.new("ShaderNodeMath")
    depth_div.operation = "DIVIDE"
    depth_div.inputs[0].default_value = -2.8 if is_shopfront else -2.2
    nt.links.new(dn_safe.outputs["Value"], depth_div.inputs[1])

    ray_step = nt.nodes.new("ShaderNodeVectorMath")
    ray_step.operation = "SCALE"
    nt.links.new(inc, ray_step.inputs[0])
    nt.links.new(depth_div.outputs["Value"], ray_step.inputs["Scale"])

    p_int = nt.nodes.new("ShaderNodeVectorMath")
    p_int.operation = "ADD"
    nt.links.new(pos, p_int.inputs[0])
    nt.links.new(ray_step.outputs["Vector"], p_int.inputs[1])

    sep_int = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(p_int.outputs["Vector"], sep_int.inputs["Vector"])

    # Height fraction inside recessed interior room (parallax-shifted Z!)
    mod_iz = nt.nodes.new("ShaderNodeMath")
    mod_iz.operation = "WRAP"
    mod_iz.inputs[1].default_value = 0.0
    mod_iz.inputs[2].default_value = floor_h
    nt.links.new(sep_int.outputs["Z"], mod_iz.inputs[0])
    iz_frac = nt.nodes.new("ShaderNodeMath")
    iz_frac.operation = "DIVIDE"
    iz_frac.inputs[1].default_value = floor_h
    nt.links.new(mod_iz.outputs["Value"], iz_frac.inputs[0])

    # Surface height fraction on glass plane (for blinds right behind the glass!)
    mod_sz = nt.nodes.new("ShaderNodeMath")
    mod_sz.operation = "WRAP"
    mod_sz.inputs[1].default_value = 0.0
    mod_sz.inputs[2].default_value = floor_h
    nt.links.new(sep_p.outputs["Z"], mod_sz.inputs[0])
    sz_frac = nt.nodes.new("ShaderNodeMath")
    sz_frac.operation = "DIVIDE"
    sz_frac.inputs[1].default_value = floor_h
    nt.links.new(mod_sz.outputs["Value"], sz_frac.inputs[0])

    # Interior architectural structure (vertical pillars/shelving silhouettes + recessed back wall + soft ceiling)
    # Use vertically stretched Voronoi/Noise at P_int (NEVER horizontal zebra stripes across shopfronts!)
    mp_int_v = nt.nodes.new("ShaderNodeMapping")
    mp_int_v.inputs["Scale"].default_value = (0.75, 0.75, 0.18)
    nt.links.new(p_int.outputs["Vector"], mp_int_v.inputs["Vector"])

    int_struct = nt.nodes.new("ShaderNodeTexNoise")
    int_struct.inputs["Scale"].default_value = 1.4
    int_struct.inputs["Detail"].default_value = 4.0
    int_struct.inputs["Roughness"].default_value = 0.55
    nt.links.new(mp_int_v.outputs["Vector"], int_struct.inputs["Vector"])

    # Soft localized warm interior ceiling pendant pools (Voronoi F1 circles high up inside room!)
    mp_pend = nt.nodes.new("ShaderNodeMapping")
    mp_pend.inputs["Scale"].default_value = (0.42, 0.42, 0.20)
    nt.links.new(p_int.outputs["Vector"], mp_pend.inputs["Vector"])
    pend_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    pend_vor.inputs["Scale"].default_value = 1.0
    pend_vor.inputs["Randomness"].default_value = 0.35
    nt.links.new(mp_pend.outputs["Vector"], pend_vor.inputs["Vector"])
    pend_spot = nt.nodes.new("ShaderNodeMapRange")
    pend_spot.clamp = True
    pend_spot.inputs["From Min"].default_value = 0.08
    pend_spot.inputs["From Max"].default_value = 0.38
    pend_spot.inputs["To Min"].default_value = 1.0
    pend_spot.inputs["To Max"].default_value = 0.12
    nt.links.new(pend_vor.outputs["Distance"], pend_spot.inputs["Value"])

    # Realistic vertical interior brightness gradient: darker floor/counter (<0.26), subtle warm mid wall,
    # slightly brighter upper wall/ceiling bays (keeps shopfronts realistically recessed & dim in daylight!)
    ceil_grad = nt.nodes.new("ShaderNodeMapRange")
    ceil_grad.clamp = True
    ceil_grad.inputs["From Min"].default_value = 0.18
    ceil_grad.inputs["From Max"].default_value = 0.85
    ceil_grad.inputs["To Min"].default_value = 0.24
    ceil_grad.inputs["To Max"].default_value = 1.05
    nt.links.new(iz_frac.outputs["Value"], ceil_grad.inputs["Value"])

    # Per-room interior wall palette (recessed warm timber/plaster/stone, realistically darker than sunlit street!)
    wall_col = nt.nodes.new("ShaderNodeMix")
    wall_col.data_type = "RGBA"
    if is_shopfront:
        wall_col.inputs["A"].default_value = (0.042, 0.034, 0.025, 1.0)  # deep warm walnut/plaster café interior
        wall_col.inputs["B"].default_value = (0.072, 0.062, 0.048, 1.0)  # subtle warm stone bathhouse/shop interior
    elif has_blinds:
        wall_col.inputs["A"].default_value = (0.022, 0.025, 0.028, 1.0)
        wall_col.inputs["B"].default_value = (0.068, 0.060, 0.048, 1.0)
    else:
        # Cathedral / church nave interior: deep vaulted stone cavern with faint warm depth
        wall_col.inputs["A"].default_value = (*tint, 1.0)
        wall_col.inputs["B"].default_value = (0.024, 0.021, 0.017, 1.0)
    nt.links.new(sep_r.outputs["Green"], wall_col.inputs["Factor"])

    # Modulate interior wall by subtle vertical column/shelf shadows & vertical depth gradient
    st_rng = nt.nodes.new("ShaderNodeMapRange")
    st_rng.clamp = True
    st_rng.inputs["From Min"].default_value = 0.25
    st_rng.inputs["From Max"].default_value = 0.78
    st_rng.inputs["To Min"].default_value = 0.42
    st_rng.inputs["To Max"].default_value = 1.30
    nt.links.new(int_struct.outputs["Fac"], st_rng.inputs["Value"])

    int_lit_fac = nt.nodes.new("ShaderNodeMath")
    int_lit_fac.operation = "MULTIPLY"
    nt.links.new(st_rng.outputs["Result"], int_lit_fac.inputs[0])
    nt.links.new(ceil_grad.outputs["Result"], int_lit_fac.inputs[1])

    int_base = nt.nodes.new("ShaderNodeMix")
    int_base.data_type = "RGBA"
    int_base.blend_type = "MULTIPLY"
    int_base.inputs["Factor"].default_value = 1.0
    nt.links.new(wall_col.outputs["Result"], int_base.inputs["A"])
    nt.links.new(int_lit_fac.outputs["Value"], int_base.inputs["B"])

    # Per-bay varied roller blinds (ONLY on upper-floor windows with has_blinds=True!)
    if has_blinds and not is_shopfront:
        blind_cut = nt.nodes.new("ShaderNodeMapRange")
        blind_cut.clamp = False
        blind_cut.inputs["From Min"].default_value = 0.0
        blind_cut.inputs["From Max"].default_value = 1.0
        blind_cut.inputs["To Min"].default_value = 0.35
        blind_cut.inputs["To Max"].default_value = 1.35
        nt.links.new(sep_r.outputs["Red"], blind_cut.inputs["Value"])

        is_blind = nt.nodes.new("ShaderNodeMath")
        is_blind.operation = "GREATER_THAN"
        nt.links.new(sz_frac.outputs["Value"], is_blind.inputs[0])
        nt.links.new(blind_cut.outputs["Result"], is_blind.inputs[1])

        # Varied blind fabric tones (warm linen, stone grey, pale oat)
        blind_col = nt.nodes.new("ShaderNodeMix")
        blind_col.data_type = "RGBA"
        blind_col.inputs["A"].default_value = (0.12, 0.115, 0.105, 1.0)
        blind_col.inputs["B"].default_value = (0.24, 0.22, 0.18, 1.0)
        nt.links.new(sep_r.outputs["Blue"], blind_col.inputs["Factor"])

        with_blind = nt.nodes.new("ShaderNodeMix")
        with_blind.data_type = "RGBA"
        nt.links.new(is_blind.outputs["Value"], with_blind.inputs["Factor"])
        nt.links.new(int_base.outputs["Result"], with_blind.inputs["A"])
        nt.links.new(blind_col.outputs["Result"], with_blind.inputs["B"])
        interior_col_out = with_blind.outputs["Result"]
        blind_factor_out = is_blind.outputs["Value"]
    else:
        interior_col_out = int_base.outputs["Result"]
        blind_factor_out = None

    # Restrained warm interior room/pendant illumination (localized ceiling spots + faint warm depth,
    # NEVER an overbright glowing beige panel in shaded streets!)
    lit_mask = nt.nodes.new("ShaderNodeMapRange")
    lit_mask.clamp = True
    lit_mask.inputs["From Min"].default_value = 0.25 if is_shopfront else 0.64
    lit_mask.inputs["From Max"].default_value = 0.80 if is_shopfront else 0.92
    lit_mask.inputs["To Min"].default_value = 0.025 if is_shopfront else 0.0
    lit_mask.inputs["To Max"].default_value = 0.095 if is_shopfront else 0.085
    nt.links.new(sep_r.outputs["Blue"], lit_mask.inputs["Value"])

    # Soft ceiling pendant glow pools inside upper room zone (iz_frac > 0.62)
    pendant_z = nt.nodes.new("ShaderNodeMapRange")
    pendant_z.clamp = True
    pendant_z.inputs["From Min"].default_value = 0.56
    pendant_z.inputs["From Max"].default_value = 0.88
    pendant_z.inputs["To Min"].default_value = 0.20
    pendant_z.inputs["To Max"].default_value = 1.0
    nt.links.new(iz_frac.outputs["Value"], pendant_z.inputs["Value"])

    em_s0 = nt.nodes.new("ShaderNodeMath")
    em_s0.operation = "MULTIPLY"
    nt.links.new(lit_mask.outputs["Result"], em_s0.inputs[0])
    nt.links.new(pendant_z.outputs["Result"], em_s0.inputs[1])

    em_s = nt.nodes.new("ShaderNodeMath")
    em_s.operation = "MULTIPLY"
    nt.links.new(em_s0.outputs["Value"], em_s.inputs[0])
    nt.links.new(pend_spot.outputs["Result"], em_s.inputs[1])

    if blind_factor_out is not None:
        b_dim = nt.nodes.new("ShaderNodeMix")
        b_dim.data_type = "FLOAT"
        b_dim.inputs["A"].default_value = 1.0
        b_dim.inputs["B"].default_value = 0.22
        nt.links.new(blind_factor_out, b_dim.inputs["Factor"])
        em_b = nt.nodes.new("ShaderNodeMath")
        em_b.operation = "MULTIPLY"
        nt.links.new(em_s.outputs["Value"], em_b.inputs[0])
        nt.links.new(b_dim.outputs["Result"], em_b.inputs[1])
        em_strength_out = em_b.outputs["Value"]
    else:
        em_strength_out = em_s.outputs["Value"]

    # Interior shader: recessed room diffuse + subtle warm interior lighting!
    int_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(interior_col_out, int_bsdf.inputs["Base Color"])
    int_bsdf.inputs["Roughness"].default_value = 0.88
    if "Specular IOR Level" in int_bsdf.inputs:
        int_bsdf.inputs["Specular IOR Level"].default_value = 0.04
    if "Emission Color" in int_bsdf.inputs:
        int_bsdf.inputs["Emission Color"].default_value = (1.0, 0.82, 0.56, 1.0)
        if interior_emission > 0.0:
            nt.links.new(em_strength_out, int_bsdf.inputs["Emission Strength"])
        else:
            int_bsdf.inputs["Emission Strength"].default_value = 0.0
    if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
        m.cycles.emission_sampling = "NONE"

    # 4. Physical glass reflection layer: subtle dirt/dust roughness variation + matching Cycles reflections!
    dirt_n = nt.nodes.new("ShaderNodeTexNoise")
    dirt_n.inputs["Scale"].default_value = 2.6
    dirt_n.inputs["Detail"].default_value = 6.0
    nt.links.new(pos, dirt_n.inputs["Vector"])

    r_dirt = nt.nodes.new("ShaderNodeMapRange")
    r_dirt.clamp = True
    r_dirt.inputs["From Min"].default_value = 0.35
    r_dirt.inputs["From Max"].default_value = 0.78
    r_dirt.inputs["To Min"].default_value = rough
    r_dirt.inputs["To Max"].default_value = min(0.12, rough + 0.048)
    nt.links.new(dirt_n.outputs["Fac"], r_dirt.inputs["Value"])

    glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Color"].default_value = (0.92, 0.96, 0.95, 1.0)
    nt.links.new(r_dirt.outputs["Result"], glossy.inputs["Roughness"])
    nt.links.new(glass_normal, glossy.inputs["Normal"])

    # True physical single-layer dielectric Fresnel (IOR = 1.52 -> ~7% head-on, ~65-88% grazing!)
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.52
    nt.links.new(glass_normal, fres.inputs["Normal"])

    fres_dg = nt.nodes.new("ShaderNodeMapRange")
    fres_dg.clamp = True
    fres_dg.inputs["From Min"].default_value = 0.0
    fres_dg.inputs["From Max"].default_value = 1.0
    fres_dg.inputs["To Min"].default_value = 0.08 if is_shopfront else 0.09
    fres_dg.inputs["To Max"].default_value = 0.88
    nt.links.new(fres.outputs["Fac"], fres_dg.inputs["Value"])

    mix_glass = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fres_dg.outputs["Result"], mix_glass.inputs["Fac"])
    nt.links.new(int_bsdf.outputs["BSDF"], mix_glass.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix_glass.inputs[2])
    nt.links.new(mix_glass.outputs["Shader"], out.inputs["Surface"])
    return m


def make_simple_weathered_metal(
    name: str,
    rgb: tuple[float, float, float],
    patina_rgb: tuple[float, float, float],
    rough: float = 0.45,
    metal: float = 0.72,
    verdigris_mode: bool = False,
) -> bpy.types.Material:
    """Weathered bronze, verdigris copper, or dark architectural ironwork with geometry-driven
    recess darkening, upward-facing rain verdigris patina, worn bright high points, and roughness variation."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.4
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.68
    nt.links.new(pos, noise.inputs["Vector"])

    # Vertical patina drip noise
    drip_mp = nt.nodes.new("ShaderNodeMapping")
    drip_mp.inputs["Scale"].default_value = (3.2, 3.2, 0.45)
    nt.links.new(pos, drip_mp.inputs["Vector"])
    drip = nt.nodes.new("ShaderNodeTexNoise")
    drip.inputs["Scale"].default_value = 2.6
    drip.inputs["Detail"].default_value = 6.0
    nt.links.new(drip_mp.outputs["Vector"], drip.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 1.2

    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    # Patina factor: for verdigris bronze, concentrate turquoise mineral crust on rain-caught upper faces & drips!
    if verdigris_mode:
        up_m = nt.nodes.new("ShaderNodeMapRange")
        up_m.clamp = True
        up_m.inputs["From Min"].default_value = -0.15
        up_m.inputs["From Max"].default_value = 0.65
        up_m.inputs["To Min"].default_value = 0.25
        up_m.inputs["To Max"].default_value = 1.0
        nt.links.new(sep_n.outputs["Z"], up_m.inputs["Value"])

        p_blend = nt.nodes.new("ShaderNodeMix")
        p_blend.data_type = "FLOAT"
        p_blend.inputs["Factor"].default_value = 0.48
        nt.links.new(noise.outputs["Fac"], p_blend.inputs["A"])
        nt.links.new(drip.outputs["Fac"], p_blend.inputs["B"])

        p_ramp = nt.nodes.new("ShaderNodeMapRange")
        p_ramp.clamp = True
        p_ramp.inputs["From Min"].default_value = 0.38
        p_ramp.inputs["From Max"].default_value = 0.68
        nt.links.new(p_blend.outputs["Result"], p_ramp.inputs["Value"])

        patina_fac = nt.nodes.new("ShaderNodeMath")
        patina_fac.operation = "MULTIPLY"
        patina_fac.use_clamp = True
        nt.links.new(p_ramp.outputs["Result"], patina_fac.inputs[0])
        nt.links.new(up_m.outputs["Result"], patina_fac.inputs[1])
        patina_out = patina_fac.outputs["Value"]
    else:
        patina_out = noise.outputs["Fac"]

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*rgb, 1.0)
    mix.inputs["B"].default_value = (*patina_rgb, 1.0)
    nt.links.new(patina_out, mix.inputs["Factor"])

    # Deep dark oxidized metal in sheltered recesses (AO)
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.inputs["B"].default_value = (*(c * 0.28 for c in rgb), 1.0)
    inv = nt.nodes.new("ShaderNodeMapRange")
    inv.clamp = True
    inv.inputs["From Min"].default_value = 0.22
    inv.inputs["From Max"].default_value = 0.88
    inv.inputs["To Min"].default_value = 0.72
    inv.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], inv.inputs["Value"])
    nt.links.new(inv.outputs["Result"], mix_ao.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], mix_ao.inputs["A"])

    # Worn bright burnished high points via Cycles Bevel edge mask!
    bev = nt.nodes.new("ShaderNodeBevel")
    bev.samples = 2
    bev.inputs["Radius"].default_value = 0.020
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(bev.outputs["Normal"], dot.inputs[0])
    nt.links.new(geom.outputs["Normal"], dot.inputs[1])
    wear = nt.nodes.new("ShaderNodeMapRange")
    wear.clamp = True
    wear.inputs["From Min"].default_value = 0.994
    wear.inputs["From Max"].default_value = 0.88
    wear.inputs["To Min"].default_value = 0.0
    wear.inputs["To Max"].default_value = 0.58 if verdigris_mode else 0.35
    nt.links.new(dot.outputs["Value"], wear.inputs["Value"])

    col_final = nt.nodes.new("ShaderNodeMix")
    col_final.data_type = "RGBA"
    col_final.inputs["B"].default_value = (0.44, 0.33, 0.18, 1.0) if verdigris_mode else (*(min(1.0, c * 1.45) for c in rgb), 1.0)
    nt.links.new(wear.outputs["Result"], col_final.inputs["Factor"])
    nt.links.new(mix_ao.outputs["Result"], col_final.inputs["A"])
    nt.links.new(col_final.outputs["Result"], bsdf.inputs["Base Color"])

    # Real copper-carbonate verdigris is MATTE mineral (low metallic, high roughness); worn high points are shiny metal!
    if verdigris_mode:
        m_mix = nt.nodes.new("ShaderNodeMix")
        m_mix.data_type = "FLOAT"
        m_mix.inputs["A"].default_value = metal
        m_mix.inputs["B"].default_value = 0.08
        nt.links.new(patina_out, m_mix.inputs["Factor"])
        m_wear = nt.nodes.new("ShaderNodeMix")
        m_wear.data_type = "FLOAT"
        m_wear.inputs["B"].default_value = 0.94
        nt.links.new(wear.outputs["Result"], m_wear.inputs["Factor"])
        nt.links.new(m_mix.outputs["Result"], m_wear.inputs["A"])
        nt.links.new(m_wear.outputs["Result"], bsdf.inputs["Metallic"])

        r_mix = nt.nodes.new("ShaderNodeMix")
        r_mix.data_type = "FLOAT"
        r_mix.inputs["A"].default_value = rough
        r_mix.inputs["B"].default_value = 0.82
        nt.links.new(patina_out, r_mix.inputs["Factor"])
        r_wear = nt.nodes.new("ShaderNodeMix")
        r_wear.data_type = "FLOAT"
        r_wear.inputs["B"].default_value = 0.24
        nt.links.new(wear.outputs["Result"], r_wear.inputs["Factor"])
        nt.links.new(r_mix.outputs["Result"], r_wear.inputs["A"])
        nt.links.new(r_wear.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        r_var = nt.nodes.new("ShaderNodeMapRange")
        r_var.clamp = True
        r_var.inputs["From Min"].default_value = 0.25
        r_var.inputs["From Max"].default_value = 0.75
        r_var.inputs["To Min"].default_value = max(0.18, rough - 0.14)
        r_var.inputs["To Max"].default_value = min(0.90, rough + 0.16)
        nt.links.new(noise.outputs["Fac"], r_var.inputs["Value"])
        nt.links.new(r_var.outputs["Result"], bsdf.inputs["Roughness"])
        bsdf.inputs["Metallic"].default_value = metal

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bev.outputs["Normal"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_weathered_lead_dome_mat(name: str = "stpauls_lead_dome") -> bpy.types.Material:
    """Authentic weathered London lead sheeting for St Paul's Dome: MATTE, chalky mottled
    grey-white lead carbonate patina (NEVER glassy blue!), dark charcoal rain streaks along
    standing seams, AO darkening under gallery ledges, and subtle hammered sheet undulation."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Broad chalky lead-carbonate mottling (pale silvery grey-white patches)
    mottle = nt.nodes.new("ShaderNodeTexNoise")
    mottle.inputs["Scale"].default_value = 0.26
    mottle.inputs["Detail"].default_value = 7.0
    mottle.inputs["Roughness"].default_value = 0.68
    nt.links.new(pos, mottle.inputs["Vector"])

    # Vertical rain-runoff streaks running down the dome ribs & standing seams
    s_map = nt.nodes.new("ShaderNodeMapping")
    s_map.inputs["Scale"].default_value = (1.15, 1.15, 0.10)
    nt.links.new(pos, s_map.inputs["Vector"])
    streaks = nt.nodes.new("ShaderNodeTexNoise")
    streaks.inputs["Scale"].default_value = 2.8
    streaks.inputs["Detail"].default_value = 8.0
    streaks.inputs["Roughness"].default_value = 0.72
    nt.links.new(s_map.outputs["Vector"], streaks.inputs["Vector"])

    # Fine sheet oxidation grain
    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 4.2
    grain.inputs["Detail"].default_value = 6.0
    nt.links.new(pos, grain.inputs["Vector"])

    # Base chalky pale grey-white weathered lead (zero saturated blue!)
    c_base = nt.nodes.new("ShaderNodeMix")
    c_base.data_type = "RGBA"
    c_base.inputs["A"].default_value = (0.32, 0.33, 0.33, 1.0)  # mid weathered lead grey
    c_base.inputs["B"].default_value = (0.56, 0.57, 0.56, 1.0)  # chalky white lead carbonate bloom
    m_ramp = nt.nodes.new("ShaderNodeMapRange")
    m_ramp.clamp = True
    m_ramp.inputs["From Min"].default_value = 0.32
    m_ramp.inputs["From Max"].default_value = 0.70
    nt.links.new(mottle.outputs["Fac"], m_ramp.inputs["Value"])
    nt.links.new(m_ramp.outputs["Result"], c_base.inputs["Factor"])

    # Dark vertical seam/runoff streaks
    st_fac = nt.nodes.new("ShaderNodeMapRange")
    st_fac.clamp = True
    st_fac.inputs["From Min"].default_value = 0.48
    st_fac.inputs["From Max"].default_value = 0.66
    st_fac.inputs["To Min"].default_value = 0.0
    st_fac.inputs["To Max"].default_value = 0.58
    nt.links.new(streaks.outputs["Fac"], st_fac.inputs["Value"])

    c_streak = nt.nodes.new("ShaderNodeMix")
    c_streak.data_type = "RGBA"
    c_streak.inputs["B"].default_value = (0.14, 0.145, 0.15, 1.0)
    nt.links.new(st_fac.outputs["Result"], c_streak.inputs["Factor"])
    nt.links.new(c_base.outputs["Result"], c_streak.inputs["A"])

    # AO soot along standing-seam ribs and under Golden/Stone Gallery ledges
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 2.4
    ao_inv = nt.nodes.new("ShaderNodeMapRange")
    ao_inv.clamp = True
    ao_inv.inputs["From Min"].default_value = 0.25
    ao_inv.inputs["From Max"].default_value = 0.92
    ao_inv.inputs["To Min"].default_value = 0.62
    ao_inv.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_inv.inputs["Value"])

    c_ao = nt.nodes.new("ShaderNodeMix")
    c_ao.data_type = "RGBA"
    c_ao.inputs["B"].default_value = (0.09, 0.095, 0.10, 1.0)
    nt.links.new(ao_inv.outputs["Result"], c_ao.inputs["Factor"])
    nt.links.new(c_streak.outputs["Result"], c_ao.inputs["A"])
    nt.links.new(c_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # MATTE lead carbonate patina: high roughness (0.72..0.92) & low metallic (0.14)
    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["From Min"].default_value = 0.25
    r_map.inputs["From Max"].default_value = 0.78
    r_map.inputs["To Min"].default_value = 0.72
    r_map.inputs["To Max"].default_value = 0.92
    nt.links.new(grain.outputs["Fac"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.14

    # Subtle hand-dressed lead sheet waviness
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.04
    nt.links.new(mottle.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_foliage_mat(name: str, rgb1: tuple[float, float, float], rgb2: tuple[float, float, float]) -> bpy.types.Material:
    """Rich dark olive/sage Mediterranean foliage for balcony planters, pergolas & roof gardens
    with inner AO shade, leaf-scale bump, and zero waxy sky sheen."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.2
    noise.inputs["Detail"].default_value = 7.0
    nt.links.new(pos, noise.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*rgb1, 1.0)
    mix.inputs["B"].default_value = (*rgb2, 1.0)
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.75
    ao_m = nt.nodes.new("ShaderNodeMix")
    ao_m.data_type = "RGBA"
    ao_m.blend_type = "MULTIPLY"
    ao_m.inputs["Factor"].default_value = 0.65
    nt.links.new(mix.outputs["Result"], ao_m.inputs["A"])
    nt.links.new(ao.outputs["AO"], ao_m.inputs["B"])
    nt.links.new(ao_m.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.78
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.16
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.14
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.04
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_churchyard_lawn_mat(name: str = "churchyard_lawn") -> bpy.types.Material:
    """2300 hotter-climate St Paul's Churchyard dry summer-gold meadow, creeping thyme, and pale
    limestone gravel planting (A7): replaces lush green turf with sun-cured golden-straw meadow
    grasses, dusky-mauve & silvery-sage thyme mats, warm pale gravel pockets, and contact AO."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Macro meadow drift: sun-cured golden straw vs pale warm dry grass
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.22
    macro.inputs["Detail"].default_value = 6.0
    macro.inputs["Roughness"].default_value = 0.68
    nt.links.new(pos, macro.inputs["Vector"])

    # Pale limestone gravel pockets & dry footpath margins
    gravel_n = nt.nodes.new("ShaderNodeTexNoise")
    gravel_n.inputs["Scale"].default_value = 0.34
    gravel_n.inputs["Detail"].default_value = 5.0
    gravel_n.inputs["Roughness"].default_value = 0.70
    nt.links.new(pos, gravel_n.inputs["Vector"])

    # Creeping thyme mat patches (silvery-sage + muted purple-mauve summer bloom)
    thyme_n = nt.nodes.new("ShaderNodeTexNoise")
    thyme_n.inputs["Scale"].default_value = 0.52
    thyme_n.inputs["Detail"].default_value = 6.0
    thyme_n.inputs["Roughness"].default_value = 0.72
    nt.links.new(pos, thyme_n.inputs["Vector"])

    # Medium dry-meadow clumping & pebble bump
    med = nt.nodes.new("ShaderNodeTexNoise")
    med.inputs["Scale"].default_value = 3.8
    med.inputs["Detail"].default_value = 7.0
    med.inputs["Roughness"].default_value = 0.76
    nt.links.new(pos, med.inputs["Vector"])

    # Fine dry-meadow stalk & gravel aggregate grain
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 42.0
    fine.inputs["Detail"].default_value = 10.0
    fine.inputs["Roughness"].default_value = 0.88
    nt.links.new(pos, fine.inputs["Vector"])

    # Base dry summer-gold meadow palette (warm ochre-straw to sun-bleached wheat-gold, muted olive undertone)
    mix_macro = nt.nodes.new("ShaderNodeMix")
    mix_macro.data_type = "RGBA"
    mix_macro.inputs["A"].default_value = (0.165, 0.145, 0.068, 1.0)  # warm dry olive-ochre meadow thatch
    mix_macro.inputs["B"].default_value = (0.335, 0.265, 0.125, 1.0)  # sun-cured summer-gold dry grass
    macro_ramp = nt.nodes.new("ShaderNodeMapRange")
    macro_ramp.clamp = True
    macro_ramp.inputs["From Min"].default_value = 0.30
    macro_ramp.inputs["From Max"].default_value = 0.72
    nt.links.new(macro.outputs["Fac"], macro_ramp.inputs["Value"])
    nt.links.new(macro_ramp.outputs["Result"], mix_macro.inputs["Factor"])

    # Fine stalk-level thatch darkening
    mix_blade = nt.nodes.new("ShaderNodeMix")
    mix_blade.data_type = "RGBA"
    mix_blade.inputs["B"].default_value = (0.095, 0.078, 0.042, 1.0)
    blade_fac = nt.nodes.new("ShaderNodeMapRange")
    blade_fac.clamp = True
    blade_fac.inputs["From Min"].default_value = 0.24
    blade_fac.inputs["From Max"].default_value = 0.76
    blade_fac.inputs["To Min"].default_value = 0.0
    blade_fac.inputs["To Max"].default_value = 0.55
    nt.links.new(fine.outputs["Fac"], blade_fac.inputs["Value"])
    nt.links.new(blade_fac.outputs["Result"], mix_blade.inputs["Factor"])
    nt.links.new(mix_macro.outputs["Result"], mix_blade.inputs["A"])

    # Blend in low creeping thyme patches (silvery-sage foliage + subtle dusty-mauve thyme flowers)
    thyme_fac = nt.nodes.new("ShaderNodeMapRange")
    thyme_fac.clamp = True
    thyme_fac.inputs["From Min"].default_value = 0.58
    thyme_fac.inputs["From Max"].default_value = 0.74
    thyme_fac.inputs["To Min"].default_value = 0.0
    thyme_fac.inputs["To Max"].default_value = 0.82
    nt.links.new(thyme_n.outputs["Fac"], thyme_fac.inputs["Value"])

    thyme_col = nt.nodes.new("ShaderNodeMix")
    thyme_col.data_type = "RGBA"
    thyme_col.inputs["A"].default_value = (0.105, 0.125, 0.082, 1.0)  # silvery-sage thyme leaf
    thyme_col.inputs["B"].default_value = (0.205, 0.135, 0.185, 1.0)  # dusty summer-thyme mauve bloom
    nt.links.new(fine.outputs["Fac"], thyme_col.inputs["Factor"])

    mix_thyme = nt.nodes.new("ShaderNodeMix")
    mix_thyme.data_type = "RGBA"
    nt.links.new(thyme_fac.outputs["Result"], mix_thyme.inputs["Factor"])
    nt.links.new(mix_blade.outputs["Result"], mix_thyme.inputs["A"])
    nt.links.new(thyme_col.outputs["Result"], mix_thyme.inputs["B"])

    # Pale warm Thames-shingle / limestone gravel pockets & dry margins
    gravel_fac = nt.nodes.new("ShaderNodeMapRange")
    gravel_fac.clamp = True
    gravel_fac.inputs["From Min"].default_value = 0.60
    gravel_fac.inputs["From Max"].default_value = 0.75
    gravel_fac.inputs["To Min"].default_value = 0.0
    gravel_fac.inputs["To Max"].default_value = 0.88
    nt.links.new(gravel_n.outputs["Fac"], gravel_fac.inputs["Value"])

    mix_worn = nt.nodes.new("ShaderNodeMix")
    mix_worn.data_type = "RGBA"
    mix_worn.inputs["B"].default_value = (0.34, 0.30, 0.235, 1.0)  # pale warm limestone/flint gravel
    nt.links.new(gravel_fac.outputs["Result"], mix_worn.inputs["Factor"])
    nt.links.new(mix_thyme.outputs["Result"], mix_worn.inputs["A"])

    # Contact AO darkening around stone kerbs, picnic blankets, benches & tree trunks
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 1.4
    ao_inv = nt.nodes.new("ShaderNodeMapRange")
    ao_inv.clamp = True
    ao_inv.inputs["From Min"].default_value = 0.18
    ao_inv.inputs["From Max"].default_value = 0.90
    ao_inv.inputs["To Min"].default_value = 0.56
    ao_inv.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_inv.inputs["Value"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.inputs["B"].default_value = (0.065, 0.055, 0.032, 1.0)
    nt.links.new(ao_inv.outputs["Result"], mix_ao.inputs["Factor"])
    nt.links.new(mix_worn.outputs["Result"], mix_ao.inputs["A"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Matte dry-meadow & gravel roughness (prevents grazing specular washout!)
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.84
    rough_map.inputs["To Max"].default_value = 0.96
    nt.links.new(med.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.12
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.04
        bsdf.inputs["Sheen Roughness"].default_value = 0.85

    # Combined medium + fine grass blade bump so raking morning sunlight catches turf grain
    h_mix = nt.nodes.new("ShaderNodeMath")
    h_mix.operation = "MULTIPLY_ADD"
    h_mix.inputs[1].default_value = 0.72
    nt.links.new(fine.outputs["Fac"], h_mix.inputs[0])
    nt.links.new(med.outputs["Fac"], h_mix.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.85
    bump.inputs["Distance"].default_value = 0.055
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
    window_rgb: tuple[float, float, float] = (0.020, 0.028, 0.040),
    floor_h: float = 3.8,
    bay_w: float = 3.2,
    window_ratio: float = 0.44,
    rough: float = 0.86,
) -> bpy.types.Material:
    """Rich procedural facade for distant context blocks (never a stark flat white grid box):
    adds stone/timber weathering variation, recessed reflective glazing, subtle shutters,
    horizontal cornice bands, and per-building tint variation."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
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

    gt_z = nt.nodes.new("ShaderNodeMath"); gt_z.operation = "GREATER_THAN"; gt_z.inputs[1].default_value = 0.28
    lt_z = nt.nodes.new("ShaderNodeMath"); lt_z.operation = "LESS_THAN"; lt_z.inputs[1].default_value = 0.82
    nt.links.new(norm_z.outputs["Value"], gt_z.inputs[0]); nt.links.new(norm_z.outputs["Value"], lt_z.inputs[0])
    in_z = nt.nodes.new("ShaderNodeMath"); in_z.operation = "MULTIPLY"
    nt.links.new(gt_z.outputs["Value"], in_z.inputs[0]); nt.links.new(lt_z.outputs["Value"], in_z.inputs[1])

    win = nt.nodes.new("ShaderNodeMath"); win.operation = "MULTIPLY"
    nt.links.new(in_x.outputs["Value"], win.inputs[0]); nt.links.new(in_z.outputs["Value"], win.inputs[1])

    # Warm stone/timber weathering + vertical rain streaks + per-building tint variation
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.08
    noise.inputs["Detail"].default_value = 5.0
    nt.links.new(pos, noise.inputs["Vector"])

    # Warm muted heritage/2300 palette (never stark white!)
    wr = (wall_rgb[0] * 0.78, wall_rgb[1] * 0.75, wall_rgb[2] * 0.70, 1.0)
    wr_dark = (wall_rgb[0] * 0.48, wall_rgb[1] * 0.45, wall_rgb[2] * 0.42, 1.0)
    wall_var = nt.nodes.new("ShaderNodeMix"); wall_var.data_type = "RGBA"
    wall_var.inputs["A"].default_value = wr_dark
    wall_var.inputs["B"].default_value = wr
    nt.links.new(noise.outputs["Fac"], wall_var.inputs["Factor"])

    # Subtle per-object brightness variation
    tint = nt.nodes.new("ShaderNodeMapRange"); tint.clamp = True
    tint.inputs["To Min"].default_value = 0.78; tint.inputs["To Max"].default_value = 1.08
    nt.links.new(obj_info.outputs["Random"], tint.inputs["Value"])
    wall_tinted = nt.nodes.new("ShaderNodeMix"); wall_tinted.data_type = "RGBA"; wall_tinted.blend_type = "MULTIPLY"
    wall_tinted.inputs["Factor"].default_value = 1.0
    nt.links.new(wall_var.outputs["Result"], wall_tinted.inputs["A"])
    nt.links.new(tint.outputs["Result"], wall_tinted.inputs["B"])

    col = nt.nodes.new("ShaderNodeMix"); col.data_type = "RGBA"
    col.inputs["B"].default_value = (*window_rgb, 1.0)
    nt.links.new(win.outputs["Value"], col.inputs["Factor"])
    nt.links.new(wall_tinted.outputs["Result"], col.inputs["A"])
    nt.links.new(col.outputs["Result"], bsdf.inputs["Base Color"])

    # Glossy recessed glass windows vs matte weathered stone walls
    r_mix = nt.nodes.new("ShaderNodeMix"); r_mix.data_type = "FLOAT"
    r_mix.inputs["A"].default_value = rough
    r_mix.inputs["B"].default_value = 0.08
    nt.links.new(win.outputs["Value"], r_mix.inputs["Factor"])
    nt.links.new(r_mix.outputs["Result"], bsdf.inputs["Roughness"])

    if "Coat Weight" in bsdf.inputs:
        c_mix = nt.nodes.new("ShaderNodeMix"); c_mix.data_type = "FLOAT"
        c_mix.inputs["A"].default_value = 0.0; c_mix.inputs["B"].default_value = 0.75
        nt.links.new(win.outputs["Value"], c_mix.inputs["Factor"])
        nt.links.new(c_mix.outputs["Result"], bsdf.inputs["Coat Weight"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55; bump.inputs["Distance"].default_value = 0.18
    bump.invert = True
    nt.links.new(win.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_rammed_earth_mat(name: str = "rammed_earth_2300") -> bpy.types.Material:
    """Compacted layered warm-limestone & ochre rammed-earth ground-storey walls for 2300 infill.
    Uses irregular multi-scale compacted lift horizons + aggregate grit + per-building colour shift
    (zero repetitive sine-wave stripes!)."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Horizontally stretched anisotropic compacted lift strata (irregular sedimentary layers, not sine waves!)
    mp_lift = nt.nodes.new("ShaderNodeMapping")
    mp_lift.inputs["Scale"].default_value = (0.14, 0.14, 1.85)
    nt.links.new(pos, mp_lift.inputs["Vector"])
    lift_n = nt.nodes.new("ShaderNodeTexNoise")
    lift_n.inputs["Scale"].default_value = 1.6
    lift_n.inputs["Detail"].default_value = 8.0
    lift_n.inputs["Roughness"].default_value = 0.68
    lift_n.inputs["Distortion"].default_value = 0.35
    nt.links.new(mp_lift.outputs["Vector"], lift_n.inputs["Vector"])

    # Fine mineral aggregate & sandy pore grit
    grit = nt.nodes.new("ShaderNodeTexNoise")
    grit.inputs["Scale"].default_value = 26.0
    grit.inputs["Detail"].default_value = 8.0
    grit.inputs["Roughness"].default_value = 0.78
    nt.links.new(pos, grit.inputs["Vector"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["A"].default_value = (0.44, 0.36, 0.27, 1.0)
    col.inputs["B"].default_value = (0.58, 0.50, 0.40, 1.0)
    nt.links.new(lift_n.outputs["Fac"], col.inputs["Factor"])

    # Per-building subtle earth-batch variation
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    v_rng = nt.nodes.new("ShaderNodeMapRange")
    v_rng.clamp = True
    v_rng.inputs["To Min"].default_value = 0.86
    v_rng.inputs["To Max"].default_value = 1.14
    nt.links.new(oi.outputs["Random"], v_rng.inputs["Value"])
    col_obj = nt.nodes.new("ShaderNodeMix")
    col_obj.data_type = "RGBA"
    col_obj.blend_type = "MULTIPLY"
    col_obj.inputs["Factor"].default_value = 1.0
    nt.links.new(col.outputs["Result"], col_obj.inputs["A"])
    nt.links.new(v_rng.outputs["Result"], col_obj.inputs["B"])

    r_val = nt.nodes.new("ShaderNodeValue")
    r_val.outputs[0].default_value = 0.88

    col_w, rough_w = _add_world_weathering_chain(
        nt, col_obj.outputs["Result"],
        r_val.outputs[0],
        ao_distance=2.6,
        ao_soot_strength=0.46,
        bleach_rgb=(0.66, 0.60, 0.50),
        bleach_strength=0.16,
        base_grime_height=1.25,
        base_grime_strength=0.48,
        streak_strength=0.30,
    )
    nt.links.new(col_w, bsdf.inputs["Base Color"])
    nt.links.new(rough_w, bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.020
    nt.links.new(grit.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_timber_shutter_mat(name: str = "timber_shutter_2300", rgb: tuple[float, float, float] = (0.38, 0.27, 0.17)) -> bpy.types.Material:
    """Horizontal louvered external timber/ceramic sun shutters with per-bay & per-building weathering variation."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    louvre = nt.nodes.new("ShaderNodeTexWave")
    louvre.wave_type = "BANDS"
    louvre.bands_direction = "Z"
    louvre.inputs["Scale"].default_value = 14.0
    louvre.inputs["Distortion"].default_value = 0.25
    nt.links.new(pos, louvre.inputs["Vector"])

    # Per-bay sun-bleaching & patina variation (Voronoi ~3.2 m bay cells so adjacent shutters differ!)
    bay_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    bay_vor.inputs["Scale"].default_value = 0.30
    bay_vor.inputs["Randomness"].default_value = 0.15
    nt.links.new(pos, bay_vor.inputs["Vector"])
    bay_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(bay_vor.outputs["Color"], bay_bw.inputs["Color"])
    bay_val = nt.nodes.new("ShaderNodeMapRange")
    bay_val.clamp = True
    bay_val.inputs["To Min"].default_value = 0.72
    bay_val.inputs["To Max"].default_value = 1.24
    nt.links.new(bay_bw.outputs["Val"], bay_val.inputs["Value"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["A"].default_value = (*(c * 0.40 for c in rgb), 1.0)
    col.inputs["B"].default_value = (*rgb, 1.0)
    nt.links.new(louvre.outputs["Fac"], col.inputs["Factor"])

    col_v = nt.nodes.new("ShaderNodeMix")
    col_v.data_type = "RGBA"
    col_v.blend_type = "MULTIPLY"
    col_v.inputs["Factor"].default_value = 1.0
    nt.links.new(col.outputs["Result"], col_v.inputs["A"])
    nt.links.new(bay_val.outputs["Result"], col_v.inputs["B"])

    nt.links.new(col_v.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 0.03
    nt.links.new(louvre.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_robot_fabric_mat(
    name: str,
    base_rgb: tuple[float, float, float],
    wear_rgb: tuple[float, float, float],
) -> bpy.types.Material:
    """Knitted/woven technical fabric cover for 2300 service robots with real weave grain,
    cloth sheen, and subtle wear/wash marks from daily urban use."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    weave = nt.nodes.new("ShaderNodeTexNoise")
    weave.inputs["Scale"].default_value = 85.0
    weave.inputs["Detail"].default_value = 6.0
    weave.inputs["Roughness"].default_value = 0.75
    nt.links.new(pos, weave.inputs["Vector"])

    wear = nt.nodes.new("ShaderNodeTexNoise")
    wear.inputs["Scale"].default_value = 5.5
    wear.inputs["Detail"].default_value = 5.0
    wear.inputs["Roughness"].default_value = 0.65
    nt.links.new(pos, wear.inputs["Vector"])

    wear_fac = nt.nodes.new("ShaderNodeMapRange")
    wear_fac.clamp = True
    wear_fac.inputs["From Min"].default_value = 0.44
    wear_fac.inputs["From Max"].default_value = 0.68
    wear_fac.inputs["To Min"].default_value = 0.0
    wear_fac.inputs["To Max"].default_value = 0.55
    nt.links.new(wear.outputs["Fac"], wear_fac.inputs["Value"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["A"].default_value = (*base_rgb, 1.0)
    col.inputs["B"].default_value = (*wear_rgb, 1.0)
    nt.links.new(wear_fac.outputs["Result"], col.inputs["Factor"])
    nt.links.new(col.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.86
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.62
        bsdf.inputs["Sheen Roughness"].default_value = 0.55

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(weave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_conservation_mesh_mat(name: str = "conservation_mesh_2300") -> bpy.types.Material:
    """Translucent woven architectural heritage conservation scrim draped below spider rigs."""
    m, nt, bsdf = _new_principled(name)
    bsdf.inputs["Base Color"].default_value = (0.76, 0.74, 0.69, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.84
    bsdf.inputs["Alpha"].default_value = 0.36
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.35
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
    portland_verdigris_plinth: bpy.types.Material
    stpauls_portland_wall: bpy.types.Material
    stpauls_portland_trim: bpy.types.Material
    royal_exchange_inscription: bpy.types.Material
    poultry_clock: bpy.types.Material
    royal_exchange_clock: bpy.types.Material
    bow_clock: bpy.types.Material
    stpauls_clock: bpy.types.Material
    bank_station_sign: bpy.types.Material
    rammed_earth: bpy.types.Material
    engineered_timber: bpy.types.Material
    timber_shutter: bpy.types.Material
    laundry_linens: list[bpy.types.Material]
    shop_signs: dict[str, bpy.types.Material]
    wayfinding_inlay: bpy.types.Material
    robot_fabric_sage: bpy.types.Material
    robot_fabric_oat: bpy.types.Material
    robot_fabric_slate: bpy.types.Material
    robot_fabric_apron: bpy.types.Material
    robot_light_strip: bpy.types.Material
    conservation_mesh: bpy.types.Material
    portland_fresh_cut: bpy.types.Material
    poultry_striped: bpy.types.Material
    poultry_trim: bpy.types.Material
    york_stone: bpy.types.Material
    granite_setts: bpy.types.Material
    granite_kerb: bpy.types.Material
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
    cathedral_glass: bpy.types.Material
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
    bark_stone_pine: bpy.types.Material
    bark_olive: bpy.types.Material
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
    (1.15 m x 0.72 m running bond), rich slab-to-slab cool-grey/warm-buff tonal & height unevenness,
    non-repeating sandstone micro-grain (zero bolt-hole decals!), permeable dark joints, foot-traffic
    sheen, stains, hairline cracks, and sparse damp patches."""
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Non-repeating procedural sandstone micro-grain & roughness
    grain_mul, grain_rough, grain_norm = _add_procedural_stone_grain(
        nt, pos, grain_scale=8.5, bump_strength=0.26, rough_lo=0.44, rough_hi=0.86,
    )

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
    wob_mix.inputs["Factor"].default_value = 0.018
    nt.links.new(comb_xy.outputs["Vector"], wob_mix.inputs["A"])
    nt.links.new(edge_wobble.outputs["Color"], wob_mix.inputs["B"])

    slabs = nt.nodes.new("ShaderNodeTexBrick")
    slabs.offset = 0.5
    slabs.inputs["Scale"].default_value = 1.0
    slabs.inputs["Mortar Size"].default_value = 0.017
    slabs.inputs["Mortar Smooth"].default_value = 0.35
    slabs.inputs["Bias"].default_value = -0.05
    slabs.inputs["Brick Width"].default_value = 1.15
    slabs.inputs["Row Height"].default_value = 0.72
    # Varied worn London York sandstone slabs (cool slate-buff to warm weathered sandstone, realistic albedo!)
    slabs.inputs["Color1"].default_value = (0.21, 0.20, 0.175, 1.0)
    slabs.inputs["Color2"].default_value = (0.39, 0.36, 0.30, 1.0)
    slabs.inputs["Mortar"].default_value = (0.10, 0.095, 0.088, 1.0)
    nt.links.new(wob_mix.outputs["Result"], slabs.inputs["Vector"])

    # Secondary hue shift per slab (some slabs read slightly cooler blue-grey, others warm ochre-buff)
    slab_hue_n = nt.nodes.new("ShaderNodeTexBrick")
    slab_hue_n.offset = 0.5
    slab_hue_n.inputs["Scale"].default_value = 1.0
    slab_hue_n.inputs["Mortar Size"].default_value = 0.017
    slab_hue_n.inputs["Brick Width"].default_value = 1.15
    slab_hue_n.inputs["Row Height"].default_value = 0.72
    slab_hue_n.inputs["Color1"].default_value = (0.92, 0.96, 1.04, 1.0)   # cool grey-stone slab tint
    slab_hue_n.inputs["Color2"].default_value = (1.07, 1.00, 0.90, 1.0)   # warm buff-sandstone slab tint
    slab_hue_n.inputs["Mortar"].default_value = (1.0, 1.0, 1.0, 1.0)
    # Offset phase slightly by swapping XY hash? No, shift vector by (17.3, 9.1) to get uncorrelated per-slab tint!
    mp_sh = nt.nodes.new("ShaderNodeMapping")
    mp_sh.inputs["Location"].default_value = (17.25, 8.64, 0.0)
    nt.links.new(wob_mix.outputs["Result"], mp_sh.inputs["Vector"])
    nt.links.new(mp_sh.outputs["Vector"], slab_hue_n.inputs["Vector"])

    col_slab_var = nt.nodes.new("ShaderNodeMix")
    col_slab_var.data_type = "RGBA"
    col_slab_var.blend_type = "MULTIPLY"
    col_slab_var.inputs["Factor"].default_value = 0.85
    nt.links.new(slabs.outputs["Color"], col_slab_var.inputs["A"])
    nt.links.new(slab_hue_n.outputs["Color"], col_slab_var.inputs["B"])

    col_grain = nt.nodes.new("ShaderNodeMix")
    col_grain.data_type = "RGBA"
    col_grain.blend_type = "MULTIPLY"
    col_grain.inputs["Factor"].default_value = 1.0
    nt.links.new(col_slab_var.outputs["Result"], col_grain.inputs["A"])
    nt.links.new(grain_mul, col_grain.inputs["B"])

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

    # Fine hairline slab cracks (Voronoi Distance-to-Edge masked to ~18% of slabs!)
    crack_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    crack_vor.feature = "DISTANCE_TO_EDGE"
    crack_vor.inputs["Scale"].default_value = 0.82
    nt.links.new(pos, crack_vor.inputs["Vector"])

    crack_line = nt.nodes.new("ShaderNodeMapRange")
    crack_line.clamp = True
    crack_line.inputs["From Min"].default_value = 0.0
    crack_line.inputs["From Max"].default_value = 0.011
    crack_line.inputs["To Min"].default_value = 1.0
    crack_line.inputs["To Max"].default_value = 0.0
    nt.links.new(crack_vor.outputs["Distance"], crack_line.inputs["Value"])

    crack_zone = nt.nodes.new("ShaderNodeMapRange")
    crack_zone.clamp = True
    crack_zone.inputs["From Min"].default_value = 0.62
    crack_zone.inputs["From Max"].default_value = 0.76
    nt.links.new(macro.outputs["Fac"], crack_zone.inputs["Value"])

    crack_f = nt.nodes.new("ShaderNodeMath")
    crack_f.operation = "MULTIPLY"
    crack_f.use_clamp = True
    nt.links.new(crack_line.outputs["Result"], crack_f.inputs[0])
    nt.links.new(crack_zone.outputs["Result"], crack_f.inputs[1])

    mix_crk = nt.nodes.new("ShaderNodeMix")
    mix_crk.data_type = "RGBA"
    mix_crk.inputs["B"].default_value = (0.08, 0.075, 0.070, 1.0)
    nt.links.new(crack_f.outputs["Value"], mix_crk.inputs["Factor"])
    nt.links.new(mix_st.outputs["Result"], mix_crk.inputs["A"])

    # Subtle urban pavement micro-specks (flattened dark/pale gum & tar dots!)
    gum_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    gum_vor.inputs["Scale"].default_value = 4.6
    nt.links.new(pos, gum_vor.inputs["Vector"])
    gum_dot = nt.nodes.new("ShaderNodeMapRange")
    gum_dot.clamp = True
    gum_dot.inputs["From Min"].default_value = 0.0
    gum_dot.inputs["From Max"].default_value = 0.055
    gum_dot.inputs["To Min"].default_value = 0.42
    gum_dot.inputs["To Max"].default_value = 0.0
    nt.links.new(gum_vor.outputs["Distance"], gum_dot.inputs["Value"])
    # Sparse mask so only ~8% of cells have a tiny gum speck
    gum_sp = nt.nodes.new("ShaderNodeMapRange")
    gum_sp.clamp = True
    gum_sp.inputs["From Min"].default_value = 0.88
    gum_sp.inputs["From Max"].default_value = 0.96
    nt.links.new(gum_vor.outputs["Color"], gum_sp.inputs["Value"])
    gum_f = nt.nodes.new("ShaderNodeMath")
    gum_f.operation = "MULTIPLY"
    gum_f.use_clamp = True
    nt.links.new(gum_dot.outputs["Result"], gum_f.inputs[0])
    nt.links.new(gum_sp.outputs["Result"], gum_f.inputs[1])

    mix_gum = nt.nodes.new("ShaderNodeMix")
    mix_gum.data_type = "RGBA"
    mix_gum.inputs["B"].default_value = (0.09, 0.088, 0.085, 1.0)
    nt.links.new(gum_f.outputs["Value"], mix_gum.inputs["Factor"])
    nt.links.new(mix_crk.outputs["Result"], mix_gum.inputs["A"])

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
    mix_damp.inputs["B"].default_value = (0.56, 0.56, 0.56, 1.0)
    nt.links.new(damp_mask.outputs["Result"], mix_damp.inputs["Factor"])
    nt.links.new(mix_gum.outputs["Result"], mix_damp.inputs["A"])

    # Strong contact AO darkening under every wall, plinth, bollard, bench, bike & pedestrian!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 1.65
    ao_fac = nt.nodes.new("ShaderNodeMapRange")
    ao_fac.clamp = True
    ao_fac.inputs["From Min"].default_value = 0.14
    ao_fac.inputs["From Max"].default_value = 0.84
    ao_fac.inputs["To Min"].default_value = 0.62
    ao_fac.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_fac.inputs["Value"])

    m_ao = nt.nodes.new("ShaderNodeMix")
    m_ao.data_type = "RGBA"
    m_ao.inputs["B"].default_value = (0.09, 0.088, 0.082, 1.0)
    nt.links.new(ao_fac.outputs["Result"], m_ao.inputs["Factor"])
    nt.links.new(mix_damp.outputs["Result"], m_ao.inputs["A"])
    nt.links.new(m_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness: pedestrian wear sheen (0.40..0.88) modulated by macro traffic paths, wet patches -> 0.08
    r_wet = nt.nodes.new("ShaderNodeMix")
    r_wet.data_type = "FLOAT"
    r_wet.inputs["B"].default_value = 0.08
    nt.links.new(damp_mask.outputs["Result"], r_wet.inputs["Factor"])
    nt.links.new(grain_rough, r_wet.inputs["A"])
    nt.links.new(r_wet.outputs["Result"], bsdf.inputs["Roughness"])

    coat_scale = nt.nodes.new("ShaderNodeMath")
    coat_scale.operation = "MULTIPLY"
    coat_scale.inputs[1].default_value = 0.78
    nt.links.new(damp_mask.outputs["Result"], coat_scale.inputs[0])
    nt.links.new(coat_scale.outputs["Value"], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = 0.035

    # Camera-distance anti-moiré attenuation for fine slab joints & cracks past 26..72 m!
    cam_d = nt.nodes.new("ShaderNodeCameraData")
    near_w = nt.nodes.new("ShaderNodeMapRange")
    near_w.clamp = True
    near_w.inputs["From Min"].default_value = 26.0
    near_w.inputs["From Max"].default_value = 72.0
    near_w.inputs["To Min"].default_value = 1.0
    near_w.inputs["To Max"].default_value = 0.15
    nt.links.new(cam_d.outputs["View Z Depth"], near_w.inputs["Value"])

    # Normal chain: fine sandstone micro-normal + riven surface + recessed joints + hairline cracks + per-slab step
    riven = nt.nodes.new("ShaderNodeTexNoise")
    riven.inputs["Scale"].default_value = 1.8
    riven.inputs["Detail"].default_value = 5.0
    nt.links.new(pos, riven.inputs["Vector"])

    slab_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(slabs.outputs["Color"], slab_bw.inputs["Color"])

    bump_riven = nt.nodes.new("ShaderNodeBump")
    bump_riven.inputs["Strength"].default_value = 0.26
    bump_riven.inputs["Distance"].default_value = 0.018
    nt.links.new(riven.outputs["Fac"], bump_riven.inputs["Height"])
    nt.links.new(grain_norm, bump_riven.inputs["Normal"])

    # Combine slab joint + hairline crack into recessed height channel, scaled by distance anti-moiré
    jc_max = nt.nodes.new("ShaderNodeMath")
    jc_max.operation = "MAXIMUM"
    nt.links.new(slabs.outputs["Fac"], jc_max.inputs[0])
    nt.links.new(crack_f.outputs["Value"], jc_max.inputs[1])

    j_str = nt.nodes.new("ShaderNodeMath")
    j_str.operation = "MULTIPLY"
    j_str.inputs[1].default_value = 0.62
    nt.links.new(near_w.outputs["Result"], j_str.inputs[0])

    bump_joint = nt.nodes.new("ShaderNodeBump")
    bump_joint.inputs["Distance"].default_value = 0.025
    bump_joint.invert = True
    nt.links.new(j_str.outputs["Value"], bump_joint.inputs["Strength"])
    nt.links.new(jc_max.outputs["Value"], bump_joint.inputs["Height"])
    nt.links.new(bump_riven.outputs["Normal"], bump_joint.inputs["Normal"])

    bump_step = nt.nodes.new("ShaderNodeBump")
    bump_step.inputs["Strength"].default_value = 0.30
    bump_step.inputs["Distance"].default_value = 0.014
    nt.links.new(slab_bw.outputs["Val"], bump_step.inputs["Height"])
    nt.links.new(bump_joint.outputs["Normal"], bump_step.inputs["Normal"])
    nt.links.new(bump_step.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_granite_setts_paving(name: str = "granite_setts") -> bpy.types.Material:
    """Real London granite-sett shared surface: individually raised, sunk & tilted variegated
    granite setts (cool Cornish silver-grey, warm pink-buff Aberdeen granite, mid-charcoal),
    gritty dark sandy joints with sparse moss flecks, organic row wobble, and distance anti-moiré."""
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Distance anti-moiré factor (fades crisp sett joints smoothly past 16..52 m so distant streets NEVER shimmer!)
    cam_d = nt.nodes.new("ShaderNodeCameraData")
    near_w = nt.nodes.new("ShaderNodeMapRange")
    near_w.clamp = True
    near_w.inputs["From Min"].default_value = 16.0
    near_w.inputs["From Max"].default_value = 52.0
    near_w.inputs["To Min"].default_value = 1.0
    near_w.inputs["To Max"].default_value = 0.0
    nt.links.new(cam_d.outputs["View Z Depth"], near_w.inputs["Value"])

    # Slight hand-laid organic row wobble
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])
    comb_xy = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sep.outputs["X"], comb_xy.inputs["X"])
    nt.links.new(sep.outputs["Y"], comb_xy.inputs["Y"])

    wob = nt.nodes.new("ShaderNodeTexNoise")
    wob.inputs["Scale"].default_value = 1.45
    wob.inputs["Detail"].default_value = 5.0
    nt.links.new(pos, wob.inputs["Vector"])

    wob_uv = nt.nodes.new("ShaderNodeMix")
    wob_uv.data_type = "VECTOR"
    wob_uv.inputs["Factor"].default_value = 0.058
    nt.links.new(comb_xy.outputs["Vector"], wob_uv.inputs["A"])
    nt.links.new(wob.outputs["Color"], wob_uv.inputs["B"])

    # Hand-laid London granite setts (~0.145 m x 0.095 m) with richer stone-to-stone variety
    setts = nt.nodes.new("ShaderNodeTexBrick")
    setts.offset = 0.47
    setts.inputs["Scale"].default_value = 1.0
    setts.inputs["Mortar Size"].default_value = 0.013
    setts.inputs["Mortar Smooth"].default_value = 0.62
    setts.inputs["Brick Width"].default_value = 0.145
    setts.inputs["Row Height"].default_value = 0.095
    setts.inputs["Color1"].default_value = (0.19, 0.19, 0.195, 1.0)   # dark cool Aberdeen granite
    setts.inputs["Color2"].default_value = (0.40, 0.37, 0.34, 1.0)    # warm pale pink-buff granite
    setts.inputs["Mortar"].default_value = (0.12, 0.115, 0.105, 1.0)  # gritty recessed sand joints
    nt.links.new(wob_uv.outputs["Result"], setts.inputs["Vector"])

    # Second per-sett chromatic tint (mixes cool blue-grey Cornish granite with warm rose-buff Aberdeen granite!)
    sett_tint_n = nt.nodes.new("ShaderNodeTexVoronoi")
    sett_tint_n.inputs["Scale"].default_value = 7.5
    sett_tint_n.inputs["Randomness"].default_value = 0.4
    nt.links.new(wob_uv.outputs["Result"], sett_tint_n.inputs["Vector"])
    sep_st = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(sett_tint_n.outputs["Color"], sep_st.inputs["Color"])
    st_mix = nt.nodes.new("ShaderNodeMix")
    st_mix.data_type = "RGBA"
    st_mix.inputs["A"].default_value = (0.86, 0.90, 0.98, 1.0)  # cool silver-blue granite
    st_mix.inputs["B"].default_value = (1.12, 0.98, 0.90, 1.0)  # warm pink-buff granite
    nt.links.new(sep_st.outputs["Red"], st_mix.inputs["Factor"])

    setts_tinted = nt.nodes.new("ShaderNodeMix")
    setts_tinted.data_type = "RGBA"
    setts_tinted.blend_type = "MULTIPLY"
    setts_tinted.inputs["Factor"].default_value = 0.85
    nt.links.new(setts.outputs["Color"], setts_tinted.inputs["A"])
    nt.links.new(st_mix.outputs["Result"], setts_tinted.inputs["B"])

    # Subtle kerbside / joint weed & moss green specks tucked right inside recessed joints!
    weed_n = nt.nodes.new("ShaderNodeTexNoise")
    weed_n.inputs["Scale"].default_value = 1.8
    weed_n.inputs["Detail"].default_value = 6.0
    nt.links.new(pos, weed_n.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 1.5

    # Weed mask = inside joint * near kerb/object (low AO) * patchy noise
    ao_kerb = nt.nodes.new("ShaderNodeMapRange")
    ao_kerb.clamp = True
    ao_kerb.inputs["From Min"].default_value = 0.25
    ao_kerb.inputs["From Max"].default_value = 0.85
    ao_kerb.inputs["To Min"].default_value = 0.85
    ao_kerb.inputs["To Max"].default_value = 0.08
    nt.links.new(ao.outputs["AO"], ao_kerb.inputs["Value"])

    w_patch = nt.nodes.new("ShaderNodeMapRange")
    w_patch.clamp = True
    w_patch.inputs["From Min"].default_value = 0.52
    w_patch.inputs["From Max"].default_value = 0.68
    nt.links.new(weed_n.outputs["Fac"], w_patch.inputs["Value"])

    w_m1 = nt.nodes.new("ShaderNodeMath"); w_m1.operation = "MULTIPLY"
    nt.links.new(setts.outputs["Fac"], w_m1.inputs[0]); nt.links.new(w_patch.outputs["Result"], w_m1.inputs[1])
    w_m2 = nt.nodes.new("ShaderNodeMath"); w_m2.operation = "MULTIPLY"; w_m2.use_clamp = True
    nt.links.new(w_m1.outputs["Value"], w_m2.inputs[0]); nt.links.new(ao_kerb.outputs["Result"], w_m2.inputs[1])

    col_weed = nt.nodes.new("ShaderNodeMix")
    col_weed.data_type = "RGBA"
    col_weed.inputs["B"].default_value = (0.065, 0.115, 0.032, 1.0)
    nt.links.new(w_m2.outputs["Value"], col_weed.inputs["Factor"])
    nt.links.new(setts_tinted.outputs["Result"], col_weed.inputs["A"])

    # Far anti-moiré filtered average sett colour (eliminates high-frequency aliasing in distance!)
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.12
    macro.inputs["Detail"].default_value = 6.0
    nt.links.new(pos, macro.inputs["Vector"])

    far_col = nt.nodes.new("ShaderNodeMix")
    far_col.data_type = "RGBA"
    far_col.inputs["A"].default_value = (0.24, 0.23, 0.215, 1.0)
    far_col.inputs["B"].default_value = (0.34, 0.325, 0.30, 1.0)
    nt.links.new(macro.outputs["Fac"], far_col.inputs["Factor"])

    # Patchy urban road dust & wheel-track wear breaking up uniform cobble joint contrast
    dust_fac = nt.nodes.new("ShaderNodeMapRange")
    dust_fac.clamp = True
    dust_fac.inputs["From Min"].default_value = 0.36
    dust_fac.inputs["From Max"].default_value = 0.72
    dust_fac.inputs["To Min"].default_value = 0.10
    dust_fac.inputs["To Max"].default_value = 0.40
    nt.links.new(macro.outputs["Fac"], dust_fac.inputs["Value"])

    col_dust = nt.nodes.new("ShaderNodeMix")
    col_dust.data_type = "RGBA"
    nt.links.new(dust_fac.outputs["Result"], col_dust.inputs["Factor"])
    nt.links.new(col_weed.outputs["Result"], col_dust.inputs["A"])
    nt.links.new(far_col.outputs["Result"], col_dust.inputs["B"])

    col_lod = nt.nodes.new("ShaderNodeMix")
    col_lod.data_type = "RGBA"
    nt.links.new(near_w.outputs["Result"], col_lod.inputs["Factor"])
    nt.links.new(far_col.outputs["Result"], col_lod.inputs["A"])
    nt.links.new(col_dust.outputs["Result"], col_lod.inputs["B"])

    # Contact AO & urban traffic grime
    ao_dark = nt.nodes.new("ShaderNodeMapRange")
    ao_dark.clamp = True
    ao_dark.inputs["From Min"].default_value = 0.18
    ao_dark.inputs["From Max"].default_value = 0.86
    ao_dark.inputs["To Min"].default_value = 0.56
    ao_dark.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_dark.inputs["Value"])

    col_ao = nt.nodes.new("ShaderNodeMix")
    col_ao.data_type = "RGBA"
    col_ao.inputs["B"].default_value = (0.06, 0.058, 0.054, 1.0)
    nt.links.new(ao_dark.outputs["Result"], col_ao.inputs["Factor"])
    nt.links.new(col_lod.outputs["Result"], col_ao.inputs["A"])
    nt.links.new(col_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Polished worn granite crowns (0.34..0.52) vs rough gritty sandy joints (0.90)
    r_sett = nt.nodes.new("ShaderNodeMix")
    r_sett.data_type = "FLOAT"
    r_sett.inputs["A"].default_value = 0.42
    r_sett.inputs["B"].default_value = 0.90
    nt.links.new(setts.outputs["Fac"], r_sett.inputs["Factor"])

    r_mod = nt.nodes.new("ShaderNodeMapRange")
    r_mod.clamp = True
    r_mod.inputs["From Min"].default_value = 0.30
    r_mod.inputs["From Max"].default_value = 0.72
    r_mod.inputs["To Min"].default_value = 0.76
    r_mod.inputs["To Max"].default_value = 1.22
    nt.links.new(macro.outputs["Fac"], r_mod.inputs["Value"])

    r_out = nt.nodes.new("ShaderNodeMath")
    r_out.operation = "MULTIPLY"
    r_out.use_clamp = True
    nt.links.new(r_sett.outputs["Result"], r_out.inputs[0])
    nt.links.new(r_mod.outputs["Result"], r_out.inputs[1])
    nt.links.new(r_out.outputs["Value"], bsdf.inputs["Roughness"])

    # Non-repeating crystalline granite micro-grain + pillowed sett joints + per-sett tilt/height jitter
    _, _, grain_norm = _add_procedural_stone_grain(nt, pos, grain_scale=28.0, bump_strength=0.28)

    # Per-sett slight normal tilt so individual granite crowns catch raking sun unevenly!
    tilt_off = nt.nodes.new("ShaderNodeVectorMath")
    tilt_off.operation = "SUBTRACT"
    tilt_off.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(sett_tint_n.outputs["Color"], tilt_off.inputs[0])
    tilt_sc = nt.nodes.new("ShaderNodeVectorMath")
    tilt_sc.operation = "SCALE"
    tilt_amt = nt.nodes.new("ShaderNodeMath")
    tilt_amt.operation = "MULTIPLY"
    tilt_amt.inputs[1].default_value = 0.085
    nt.links.new(near_w.outputs["Result"], tilt_amt.inputs[0])
    nt.links.new(tilt_off.outputs["Vector"], tilt_sc.inputs[0])
    nt.links.new(tilt_amt.outputs["Value"], tilt_sc.inputs["Scale"])
    tilt_add = nt.nodes.new("ShaderNodeVectorMath")
    tilt_add.operation = "ADD"
    nt.links.new(grain_norm, tilt_add.inputs[0])
    nt.links.new(tilt_sc.outputs["Vector"], tilt_add.inputs[1])
    tilt_norm = nt.nodes.new("ShaderNodeVectorMath")
    tilt_norm.operation = "NORMALIZE"
    nt.links.new(tilt_add.outputs["Vector"], tilt_norm.inputs[0])

    b_j_str = nt.nodes.new("ShaderNodeMath")
    b_j_str.operation = "MULTIPLY"
    b_j_str.inputs[1].default_value = 0.68
    nt.links.new(near_w.outputs["Result"], b_j_str.inputs[0])

    bump_sett = nt.nodes.new("ShaderNodeBump")
    bump_sett.inputs["Distance"].default_value = 0.024
    bump_sett.invert = True
    nt.links.new(b_j_str.outputs["Value"], bump_sett.inputs["Strength"])
    nt.links.new(setts.outputs["Fac"], bump_sett.inputs["Height"])
    nt.links.new(tilt_norm.outputs["Vector"], bump_sett.inputs["Normal"])

    # Individual raised / sunk sett height variation!
    sett_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(setts.outputs["Color"], sett_bw.inputs["Color"])
    b_h_str = nt.nodes.new("ShaderNodeMath")
    b_h_str.operation = "MULTIPLY"
    b_h_str.inputs[1].default_value = 0.45
    nt.links.new(near_w.outputs["Result"], b_h_str.inputs[0])

    bump_ht = nt.nodes.new("ShaderNodeBump")
    bump_ht.inputs["Distance"].default_value = 0.018
    nt.links.new(b_h_str.outputs["Value"], bump_ht.inputs["Strength"])
    nt.links.new(sett_bw.outputs["Val"], bump_ht.inputs["Height"])
    nt.links.new(bump_sett.outputs["Normal"], bump_ht.inputs["Normal"])
    nt.links.new(bump_ht.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_granite_kerb_mat(name: str = "granite_kerb") -> bpy.types.Material:
    """Dressed Cornish/Aberdeen silver-grey granite kerb blocks with bevelled arrises, non-repeating crystalline grain & gutter grime."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    grain_mul, grain_rough, grain_norm = _add_procedural_stone_grain(
        nt, pos, grain_scale=18.0, bump_strength=0.28, rough_lo=0.46, rough_hi=0.78,
    )

    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.9
    macro.inputs["Detail"].default_value = 4.0
    nt.links.new(pos, macro.inputs["Vector"])

    base_c = nt.nodes.new("ShaderNodeMix")
    base_c.data_type = "RGBA"
    base_c.inputs["A"].default_value = (0.30, 0.30, 0.29, 1.0)
    base_c.inputs["B"].default_value = (0.44, 0.42, 0.40, 1.0)
    nt.links.new(macro.outputs["Fac"], base_c.inputs["Factor"])

    col_g = nt.nodes.new("ShaderNodeMix")
    col_g.data_type = "RGBA"
    col_g.blend_type = "MULTIPLY"
    col_g.inputs["Factor"].default_value = 1.0
    nt.links.new(base_c.outputs["Result"], col_g.inputs["A"])
    nt.links.new(grain_mul, col_g.inputs["B"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.65
    ao_inv = nt.nodes.new("ShaderNodeMapRange")
    ao_inv.clamp = True
    ao_inv.inputs["From Min"].default_value = 0.18
    ao_inv.inputs["From Max"].default_value = 0.88
    ao_inv.inputs["To Min"].default_value = 0.55
    ao_inv.inputs["To Max"].default_value = 0.0
    nt.links.new(ao.outputs["AO"], ao_inv.inputs["Value"])

    col_ao = nt.nodes.new("ShaderNodeMix")
    col_ao.data_type = "RGBA"
    col_ao.inputs["B"].default_value = (0.09, 0.09, 0.085, 1.0)
    nt.links.new(ao_inv.outputs["Result"], col_ao.inputs["Factor"])
    nt.links.new(col_g.outputs["Result"], col_ao.inputs["A"])

    _apply_bevel_and_edge_wear(
        nt, bsdf, col_ao.outputs["Result"], grain_rough, grain_norm,
        bevel_radius=0.018, edge_wear_rgb=(0.60, 0.59, 0.56), edge_wear_strength=0.30, edge_rough=0.58,
    )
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
    """Dark graphite-blue photovoltaic architectural tiling for 2300 supertalls:
    crisp Fresnel sky reflections, per-tile micro-tilt variation, subtle grazing-angle
    violet/emerald-green thin-film iridescence, and fine anodized dark seams."""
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

    # Fine photovoltaic shingle/tile modules (~3.2 m x 3.6 m) in deep graphite-blue
    tiles = nt.nodes.new("ShaderNodeTexBrick")
    tiles.offset = 0.5
    tiles.inputs["Scale"].default_value = 0.30
    tiles.inputs["Mortar Size"].default_value = 0.022
    tiles.inputs["Mortar Smooth"].default_value = 0.18
    tiles.inputs["Brick Width"].default_value = 1.0
    tiles.inputs["Row Height"].default_value = 1.12
    tiles.inputs["Color1"].default_value = (0.007, 0.013, 0.032, 1.0)
    tiles.inputs["Color2"].default_value = (0.014, 0.025, 0.056, 1.0)
    tiles.inputs["Mortar"].default_value = (0.036, 0.042, 0.054, 1.0)
    nt.links.new(uv_tile.outputs["Vector"], tiles.inputs["Vector"])

    # Grazing-angle thin-film iridescence: faint violet-indigo / emerald-teal shift at oblique sun/view
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.38

    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.014
    macro.inputs["Detail"].default_value = 3.0
    nt.links.new(pos, macro.inputs["Vector"])

    irid_col = nt.nodes.new("ShaderNodeMix")
    irid_col.data_type = "RGBA"
    irid_col.inputs["A"].default_value = (0.018, 0.095, 0.088, 1.0)  # subtle emerald-teal thin film
    irid_col.inputs["B"].default_value = (0.075, 0.036, 0.132, 1.0)  # subtle indigo-violet thin film
    nt.links.new(macro.outputs["Fac"], irid_col.inputs["Factor"])

    irid_fac = nt.nodes.new("ShaderNodeMath")
    irid_fac.operation = "MULTIPLY"
    irid_fac.use_clamp = True
    irid_fac.inputs[1].default_value = 0.68
    nt.links.new(lw.outputs["Facing"], irid_fac.inputs[0])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    nt.links.new(irid_fac.outputs["Value"], col_mix.inputs["Factor"])
    nt.links.new(tiles.outputs["Color"], col_mix.inputs["A"])
    nt.links.new(irid_col.outputs["Result"], col_mix.inputs["B"])
    nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])

    # Reflective glass-over-silicon photovoltaic finish
    bsdf.inputs["Metallic"].default_value = 0.28
    bsdf.inputs["IOR"].default_value = 1.56
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.0
    rough_map.inputs["From Max"].default_value = 1.0
    rough_map.inputs["To Min"].default_value = 0.065
    rough_map.inputs["To Max"].default_value = 0.19
    nt.links.new(tiles.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Coat Weight"].default_value = 0.90
    bsdf.inputs["Coat IOR"].default_value = 1.56
    bsdf.inputs["Coat Roughness"].default_value = 0.08

    # Subtle per-tile architectural micro-tilt
    mp_t = nt.nodes.new("ShaderNodeMapping")
    mp_t.inputs["Scale"].default_value = (0.30, 0.30, 0.26)
    nt.links.new(pos, mp_t.inputs["Vector"])
    t_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    t_vor.inputs["Scale"].default_value = 1.0
    t_vor.inputs["Randomness"].default_value = 0.0
    nt.links.new(mp_t.outputs["Vector"], t_vor.inputs["Vector"])

    t_off = nt.nodes.new("ShaderNodeVectorMath")
    t_off.operation = "SUBTRACT"
    t_off.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(t_vor.outputs["Color"], t_off.inputs[0])
    t_sc = nt.nodes.new("ShaderNodeVectorMath")
    t_sc.operation = "SCALE"
    t_sc.inputs["Scale"].default_value = 0.014
    nt.links.new(t_off.outputs["Vector"], t_sc.inputs[0])
    n_add = nt.nodes.new("ShaderNodeVectorMath")
    n_add.operation = "ADD"
    nt.links.new(geom.outputs["Normal"], n_add.inputs[0])
    nt.links.new(t_sc.outputs["Vector"], n_add.inputs[1])
    n_norm = nt.nodes.new("ShaderNodeVectorMath")
    n_norm.operation = "NORMALIZE"
    nt.links.new(n_add.outputs["Vector"], n_norm.inputs[0])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.08
    bump.invert = True
    nt.links.new(tiles.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(n_norm.outputs["Vector"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if "Coat Normal" in bsdf.inputs:
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Coat Normal"])
    return m


def make_supertall_adaptive_facade(
    name: str,
    spandrel_rgb: tuple[float, float, float],
    shade_rgb: tuple[float, float, float],
    glass_rgb: tuple[float, float, float] = (0.015, 0.025, 0.044),
    floor_h: float = 4.2,
    bay_w: float = 3.2,
) -> bpy.types.Material:
    """2300 supertall adaptive louvre & dark-glazing facade: continuous horizontal floor slabs
    and fine sun-tracking pale adaptive louvre bands shifting organically across tower height
    over deep dark Fresnel glazing (no blocky 2020s perforated window-grid holes)."""
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs["Vector"])

    # Continuous horizontal floor-slab rhythm (4.2 m storeys)
    mod_z = nt.nodes.new("ShaderNodeMath")
    mod_z.operation = "WRAP"
    mod_z.inputs[1].default_value = 0.0
    mod_z.inputs[2].default_value = floor_h
    nt.links.new(sep.outputs["Z"], mod_z.inputs[0])
    norm_z = nt.nodes.new("ShaderNodeMath")
    norm_z.operation = "DIVIDE"
    norm_z.inputs[1].default_value = floor_h
    nt.links.new(mod_z.outputs["Value"], norm_z.inputs[0])

    # Thin horizontal floor-plate ribbon (bottom 22% of storey) + continuous panoramic glazing/louvre ribbon (top 78%)
    is_glass_band = nt.nodes.new("ShaderNodeMath")
    is_glass_band.operation = "GREATER_THAN"
    is_glass_band.inputs[1].default_value = 0.22
    nt.links.new(norm_z.outputs["Value"], is_glass_band.inputs[0])

    # Fine horizontal adaptive louvre slats within each storey (3 slats per storey)
    mod_slat = nt.nodes.new("ShaderNodeMath")
    mod_slat.operation = "WRAP"
    mod_slat.inputs[1].default_value = 0.0
    mod_slat.inputs[2].default_value = floor_h / 3.0
    nt.links.new(sep.outputs["Z"], mod_slat.inputs[0])
    slat_stripe = nt.nodes.new("ShaderNodeMapRange")
    slat_stripe.clamp = True
    slat_stripe.inputs["From Min"].default_value = 0.35
    slat_stripe.inputs["From Max"].default_value = 0.85
    slat_stripe.inputs["To Min"].default_value = 0.0
    slat_stripe.inputs["To Max"].default_value = 1.0
    nt.links.new(mod_slat.outputs["Value"], slat_stripe.inputs["Value"])

    # Broad smooth sun-tracking adaptive louvre bands sweeping organically across the facade (~35-60 m zones)
    sum_xy = nt.nodes.new("ShaderNodeMath")
    sum_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], sum_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], sum_xy.inputs[1])

    band_pos = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sum_xy.outputs["Value"], band_pos.inputs["X"])
    z_stretch = nt.nodes.new("ShaderNodeMath")
    z_stretch.operation = "MULTIPLY"
    z_stretch.inputs[1].default_value = 1.8
    nt.links.new(sep.outputs["Z"], z_stretch.inputs[0])
    nt.links.new(z_stretch.outputs["Value"], band_pos.inputs["Y"])

    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 0.011
    macro.inputs["Detail"].default_value = 3.0
    macro.inputs["Roughness"].default_value = 0.45
    nt.links.new(band_pos.outputs["Vector"], macro.inputs["Vector"])

    # Horizontal louvre-band openness: ~55% deep reflective dark glass, ~45% pale adaptive louvre bands
    louvre_zone = nt.nodes.new("ShaderNodeMapRange")
    louvre_zone.interpolation_type = "SMOOTHSTEP"
    louvre_zone.clamp = True
    louvre_zone.inputs["From Min"].default_value = 0.44
    louvre_zone.inputs["From Max"].default_value = 0.66
    louvre_zone.inputs["To Min"].default_value = 0.0
    louvre_zone.inputs["To Max"].default_value = 0.90
    nt.links.new(macro.outputs["Fac"], louvre_zone.inputs["Value"])

    louvre_mask = nt.nodes.new("ShaderNodeMath")
    louvre_mask.operation = "MULTIPLY"
    louvre_mask.use_clamp = True
    nt.links.new(louvre_zone.outputs["Result"], louvre_mask.inputs[0])
    nt.links.new(slat_stripe.outputs["Result"], louvre_mask.inputs[1])

    # Subtle per-bay interior variation
    mp_bay = nt.nodes.new("ShaderNodeMapping")
    mp_bay.inputs["Scale"].default_value = (1.0 / bay_w, 1.0 / bay_w, 1.0 / floor_h)
    nt.links.new(pos, mp_bay.inputs["Vector"])
    bay_vor = nt.nodes.new("ShaderNodeTexVoronoi")
    bay_vor.inputs["Scale"].default_value = 1.0
    bay_vor.inputs["Randomness"].default_value = 0.0
    nt.links.new(mp_bay.outputs["Vector"], bay_vor.inputs["Vector"])
    sep_bv = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(bay_vor.outputs["Color"], sep_bv.inputs["Color"])

    win_col = nt.nodes.new("ShaderNodeMix")
    win_col.data_type = "RGBA"
    win_col.inputs["A"].default_value = (*glass_rgb, 1.0)
    win_col.inputs["B"].default_value = (*shade_rgb, 1.0)
    nt.links.new(louvre_mask.outputs["Value"], win_col.inputs["Factor"])

    span_col = nt.nodes.new("ShaderNodeMix")
    span_col.data_type = "RGBA"
    span_col.inputs["A"].default_value = (*spandrel_rgb, 1.0)
    span_col.inputs["B"].default_value = (*(c * 0.84 for c in spandrel_rgb), 1.0)
    nt.links.new(macro.outputs["Fac"], span_col.inputs["Factor"])

    final_col = nt.nodes.new("ShaderNodeMix")
    final_col.data_type = "RGBA"
    nt.links.new(is_glass_band.outputs["Value"], final_col.inputs["Factor"])
    nt.links.new(span_col.outputs["Result"], final_col.inputs["A"])
    nt.links.new(win_col.outputs["Result"], final_col.inputs["B"])
    nt.links.new(final_col.outputs["Result"], bsdf.inputs["Base Color"])

    win_rough = nt.nodes.new("ShaderNodeMix")
    win_rough.data_type = "FLOAT"
    win_rough.inputs["A"].default_value = 0.05
    win_rough.inputs["B"].default_value = 0.58
    nt.links.new(louvre_mask.outputs["Value"], win_rough.inputs["Factor"])

    final_rough = nt.nodes.new("ShaderNodeMix")
    final_rough.data_type = "FLOAT"
    final_rough.inputs["A"].default_value = 0.68
    nt.links.new(is_glass_band.outputs["Value"], final_rough.inputs["Factor"])
    nt.links.new(win_rough.outputs["Result"], final_rough.inputs["B"])
    nt.links.new(final_rough.outputs["Result"], bsdf.inputs["Roughness"])

    open_glass = nt.nodes.new("ShaderNodeMath")
    open_glass.operation = "SUBTRACT"
    open_glass.use_clamp = True
    open_glass.inputs[0].default_value = 1.0
    nt.links.new(louvre_mask.outputs["Value"], open_glass.inputs[1])

    coat_mask = nt.nodes.new("ShaderNodeMath")
    coat_mask.operation = "MULTIPLY"
    coat_mask.use_clamp = True
    nt.links.new(is_glass_band.outputs["Value"], coat_mask.inputs[0])
    nt.links.new(open_glass.outputs["Value"], coat_mask.inputs[1])
    nt.links.new(coat_mask.outputs["Value"], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat IOR"].default_value = 1.54
    bsdf.inputs["Coat Roughness"].default_value = 0.04

    lit_bay = nt.nodes.new("ShaderNodeMapRange")
    lit_bay.clamp = True
    lit_bay.inputs["From Min"].default_value = 0.84
    lit_bay.inputs["From Max"].default_value = 0.97
    lit_bay.inputs["To Min"].default_value = 0.0
    lit_bay.inputs["To Max"].default_value = 0.11
    nt.links.new(sep_bv.outputs["Red"], lit_bay.inputs["Value"])

    em_m = nt.nodes.new("ShaderNodeMath")
    em_m.operation = "MULTIPLY"
    nt.links.new(lit_bay.outputs["Result"], em_m.inputs[0])
    nt.links.new(coat_mask.outputs["Value"], em_m.inputs[1])
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (1.0, 0.88, 0.68, 1.0)
        nt.links.new(em_m.outputs["Value"], bsdf.inputs["Emission Strength"])

    # Subtle per-pane micro-tilt + crisp horizontal louvre/slab depth bump
    p_off = nt.nodes.new("ShaderNodeVectorMath")
    p_off.operation = "SUBTRACT"
    p_off.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(bay_vor.outputs["Color"], p_off.inputs[0])
    p_sc = nt.nodes.new("ShaderNodeVectorMath")
    p_sc.operation = "SCALE"
    p_sc.inputs["Scale"].default_value = 0.012
    nt.links.new(p_off.outputs["Vector"], p_sc.inputs[0])
    n_add = nt.nodes.new("ShaderNodeVectorMath")
    n_add.operation = "ADD"
    nt.links.new(geom.outputs["Normal"], n_add.inputs[0])
    nt.links.new(p_sc.outputs["Vector"], n_add.inputs[1])
    n_norm = nt.nodes.new("ShaderNodeVectorMath")
    n_norm.operation = "NORMALIZE"
    nt.links.new(n_add.outputs["Vector"], n_norm.inputs[0])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.36
    bump.inputs["Distance"].default_value = 0.25
    bump.invert = True
    nt.links.new(open_glass.outputs["Value"], bump.inputs["Height"])
    nt.links.new(n_norm.outputs["Vector"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if "Coat Normal" in bsdf.inputs:
        nt.links.new(n_norm.outputs["Vector"], bsdf.inputs["Coat Normal"])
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
    col.inputs["A"].default_value = (0.032, 0.088, 0.022, 1.0)  # deep evergreen / canopy shadow
    col.inputs["B"].default_value = (0.175, 0.315, 0.062, 1.0)  # rich sunlit summer sky-forest green
    nt.links.new(fac.outputs["Result"], col.inputs["Factor"])

    # Darken deep inner canopy crevices with AO + micro dappled shadows
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 6.5
    ao_dark = nt.nodes.new("ShaderNodeMix")
    ao_dark.data_type = "RGBA"
    ao_dark.blend_type = "MULTIPLY"
    ao_dark.inputs["Factor"].default_value = 0.58
    nt.links.new(col.outputs["Result"], ao_dark.inputs["A"])
    nt.links.new(ao.outputs["Color"], ao_dark.inputs["B"])

    # Micro shadow speckle
    sp_map = nt.nodes.new("ShaderNodeMapRange")
    sp_map.clamp = True
    sp_map.inputs["From Min"].default_value = 0.28
    sp_map.inputs["From Max"].default_value = 0.72
    sp_map.inputs["To Min"].default_value = 0.62
    sp_map.inputs["To Max"].default_value = 1.25
    nt.links.new(micro.outputs["Fac"], sp_map.inputs["Value"])

    final_c = nt.nodes.new("ShaderNodeMix")
    final_c.data_type = "RGBA"
    final_c.blend_type = "MULTIPLY"
    final_c.inputs["Factor"].default_value = 1.0
    nt.links.new(ao_dark.outputs["Result"], final_c.inputs["A"])
    nt.links.new(sp_map.outputs["Result"], final_c.inputs["B"])
    nt.links.new(final_c.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.78
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.16
        bsdf.inputs["Subsurface Radius"].default_value = (0.04, 0.07, 0.015)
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
    if hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
        m.cycles.emission_sampling = "NONE"
    return m


def make_london_plane_bark(name: str = "bark_london_plane") -> bpy.types.Material:
    """Photorealistic flaking London plane bark (Platanus x acerifolia):
    - Domain-warped organic rounded flaking bark plates (7-15 cm, NOT giant geometric camo decals!)
    - Physical stepped flaking plate-edge relief bump via Voronoi DISTANCE_TO_EDGE + CC0 bark micro-normal
    - Multi-age bark layers (dark cracked charcoal-olive old plates -> warm khaki-grey -> pale buff inner bark)
    - Roughness contrast (rough outer bark vs smoother freshly exposed buff inner bark)
    - Base root-flare damp urban grime & subtle low green moss/algae (Z < 1.4 m) + crotch AO darkening."""
    paths = polyhaven_pbr_paths("bark_brown_02", res="1k")
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.35, 1.35, 1.35)
    nt.links.new(pos, mp.inputs["Vector"])
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False)
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False)

    # Strong organic domain warp so flaking bark plates have rounded, flowing botanical edges (zero polygonal tiles!)
    warp_n = nt.nodes.new("ShaderNodeTexNoise")
    warp_n.inputs["Scale"].default_value = 3.2
    warp_n.inputs["Detail"].default_value = 5.0
    warp_n.inputs["Roughness"].default_value = 0.58
    nt.links.new(pos, warp_n.inputs["Vector"])

    warp_mix = nt.nodes.new("ShaderNodeMix")
    warp_mix.data_type = "VECTOR"
    warp_mix.inputs["Factor"].default_value = 0.34
    nt.links.new(pos, warp_mix.inputs["A"])
    nt.links.new(warp_n.outputs["Color"], warp_mix.inputs["B"])

    # Smooth vertically elongated organic flaking patches (10-22 cm exfoliating bark sheets)
    plate_map = nt.nodes.new("ShaderNodeMapping")
    plate_map.inputs["Scale"].default_value = (5.2, 5.2, 3.0)
    nt.links.new(warp_mix.outputs["Result"], plate_map.inputs["Vector"])

    # Smooth-F1 + soft noise blend produces realistic exfoliating London plane plates without harsh tile borders!
    n_patch = nt.nodes.new("ShaderNodeTexNoise")
    n_patch.inputs["Scale"].default_value = 1.65
    n_patch.inputs["Detail"].default_value = 4.0
    n_patch.inputs["Roughness"].default_value = 0.52
    nt.links.new(plate_map.outputs["Vector"], n_patch.inputs["Vector"])

    vor_plate = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_plate.feature = "SMOOTH_F1"
    vor_plate.inputs["Scale"].default_value = 1.05
    vor_plate.inputs["Smoothness"].default_value = 0.32
    vor_plate.inputs["Randomness"].default_value = 0.88
    nt.links.new(plate_map.outputs["Vector"], vor_plate.inputs["Vector"])

    # Subtle plate-edge peeling lip ONLY for relief normal bump (never painted as black grout lines!)
    vor_edge = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_edge.feature = "DISTANCE_TO_EDGE"
    vor_edge.inputs["Scale"].default_value = 1.05
    vor_edge.inputs["Randomness"].default_value = 0.88
    nt.links.new(plate_map.outputs["Vector"], vor_edge.inputs["Vector"])

    edge_step = nt.nodes.new("ShaderNodeMapRange")
    edge_step.interpolation_type = "SMOOTHSTEP"
    edge_step.clamp = True
    edge_step.inputs["From Min"].default_value = 0.0
    edge_step.inputs["From Max"].default_value = 0.065
    edge_step.inputs["To Min"].default_value = 0.0
    edge_step.inputs["To Max"].default_value = 1.0
    nt.links.new(vor_edge.outputs["Distance"], edge_step.inputs["Value"])

    # Combine organic noise sheets + rounded Voronoi plates for authentic exfoliating mottling
    plate_bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(vor_plate.outputs["Color"], plate_bw.inputs["Color"])
    idx_mix = nt.nodes.new("ShaderNodeMix")
    idx_mix.data_type = "FLOAT"
    idx_mix.inputs["Factor"].default_value = 0.58
    nt.links.new(plate_bw.outputs["Val"], idx_mix.inputs["A"])
    nt.links.new(n_patch.outputs["Fac"], idx_mix.inputs["B"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[0].color = (0.088, 0.082, 0.066, 1.0)  # dark weathered grey-brown outer bark
    e1 = ramp.color_ramp.elements.new(0.47)
    e1.color = (0.165, 0.158, 0.125, 1.0)  # mature London grey-olive bark
    e2 = ramp.color_ramp.elements.new(0.67)
    e2.color = (0.275, 0.258, 0.192, 1.0)  # warm khaki-olive mid flake
    ramp.color_ramp.elements[3].position = 0.80
    ramp.color_ramp.elements[3].color = (0.395, 0.360, 0.270, 1.0)  # freshly exposed pale cream-buff inner bark
    nt.links.new(idx_mix.outputs["Result"], ramp.inputs["Fac"])

    # Very subtle shadow lip on exfoliating plate edges (never dark tiled seams!)
    edge_dark = nt.nodes.new("ShaderNodeMix")
    edge_dark.data_type = "RGBA"
    edge_dark.blend_type = "MULTIPLY"
    edge_dark.inputs["Factor"].default_value = 0.10
    nt.links.new(ramp.outputs["Color"], edge_dark.inputs["A"])
    nt.links.new(edge_step.outputs["Result"], edge_dark.inputs["B"])

    # Mature London plane lower bole (Z < 2.2 m): persistent darker fissured grey-brown bark + mossy root grime!
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep_z.inputs["Vector"])
    z_fissure = nt.nodes.new("ShaderNodeMapRange")
    z_fissure.interpolation_type = "SMOOTHSTEP"
    z_fissure.clamp = True
    z_fissure.inputs["From Min"].default_value = 0.35
    z_fissure.inputs["From Max"].default_value = 2.35
    z_fissure.inputs["To Min"].default_value = 0.62
    z_fissure.inputs["To Max"].default_value = 0.0
    nt.links.new(sep_z.outputs["Z"], z_fissure.inputs["Value"])

    lower_mix = nt.nodes.new("ShaderNodeMix")
    lower_mix.data_type = "RGBA"
    lower_mix.inputs["B"].default_value = (0.092, 0.084, 0.070, 1.0)  # rough persistent lower-trunk urban grey-brown
    nt.links.new(z_fissure.outputs["Result"], lower_mix.inputs["Factor"])
    nt.links.new(edge_dark.outputs["Result"], lower_mix.inputs["A"])

    z_grime = nt.nodes.new("ShaderNodeMapRange")
    z_grime.interpolation_type = "SMOOTHSTEP"
    z_grime.clamp = True
    z_grime.inputs["From Min"].default_value = 0.12
    z_grime.inputs["From Max"].default_value = 1.25
    z_grime.inputs["To Min"].default_value = 0.72
    z_grime.inputs["To Max"].default_value = 0.0
    nt.links.new(sep_z.outputs["Z"], z_grime.inputs["Value"])

    grime_mul = nt.nodes.new("ShaderNodeMath")
    grime_mul.operation = "MULTIPLY"
    grime_mul.use_clamp = True
    nt.links.new(z_grime.outputs["Result"], grime_mul.inputs[0])
    nt.links.new(warp_n.outputs["Fac"], grime_mul.inputs[1])

    grime_mix = nt.nodes.new("ShaderNodeMix")
    grime_mix.data_type = "RGBA"
    grime_mix.inputs["B"].default_value = (0.044, 0.056, 0.032, 1.0)  # damp mossy urban root-flare grime
    nt.links.new(grime_mul.outputs["Value"], grime_mix.inputs["Factor"])
    nt.links.new(lower_mix.outputs["Result"], grime_mix.inputs["A"])

    # Subtle Cycles AO in branch crotches and root buttresses
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.85
    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.55
    nt.links.new(grime_mix.outputs["Result"], ao_mix.inputs["A"])
    nt.links.new(ao.outputs["AO"], ao_mix.inputs["B"])
    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness: outer dark plates rough (~0.92), freshly flaked inner buff bark slightly smoother (~0.70)
    r_inv = nt.nodes.new("ShaderNodeMapRange")
    r_inv.clamp = True
    r_inv.inputs["From Min"].default_value = 0.20
    r_inv.inputs["From Max"].default_value = 0.88
    r_inv.inputs["To Min"].default_value = 0.92
    r_inv.inputs["To Max"].default_value = 0.70
    nt.links.new(idx_mix.outputs["Result"], r_inv.inputs["Value"])
    r_comb = nt.nodes.new("ShaderNodeMath")
    r_comb.operation = "MULTIPLY"
    r_comb.use_clamp = True
    nt.links.new(rough.outputs["Color"], r_comb.inputs[0])
    nt.links.new(r_inv.outputs["Result"], r_comb.inputs[1])
    nt.links.new(r_comb.outputs["Value"], bsdf.inputs["Roughness"])

    # Layered relief normal: PBR bark micro-normal + crisp stepped flaking plate edge bump + plate depth
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 0.92
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])

    plate_h = nt.nodes.new("ShaderNodeMath")
    plate_h.operation = "MULTIPLY_ADD"
    plate_h.inputs[1].default_value = 0.65
    nt.links.new(edge_step.outputs["Result"], plate_h.inputs[0])
    nt.links.new(plate_bw.outputs["Val"], plate_h.inputs[2])

    bump_plate = nt.nodes.new("ShaderNodeBump")
    bump_plate.inputs["Strength"].default_value = 0.78
    bump_plate.inputs["Distance"].default_value = 0.014
    nt.links.new(plate_h.outputs["Value"], bump_plate.inputs["Height"])
    nt.links.new(nm.outputs["Normal"], bump_plate.inputs["Normal"])
    nt.links.new(bump_plate.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_species_bark(
    name: str,
    outer_rgb: tuple[float, float, float],
    fissure_rgb: tuple[float, float, float],
    fissure_scale: tuple[float, float, float] = (8.0, 8.0, 2.2),
    bump_strength: float = 0.85,
) -> bpy.types.Material:
    """Fissured Mediterranean bark (Italian stone pine terracotta-grey plates, holm oak dark cracked
    bark, or pale silvery gnarled olive bark) with deep fissure relief, AO, and base soil grime."""
    paths = polyhaven_pbr_paths("bark_brown_02", res="1k")
    m, nt, bsdf = _new_principled(name)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.4, 1.4, 1.4)
    nt.links.new(pos, mp.inputs["Vector"])
    nor = _load_image_box(nt, paths["nor"], mp.outputs["Vector"], is_color=False)
    rough = _load_image_box(nt, paths["rough"], mp.outputs["Vector"], is_color=False)

    # Vertical domain-warped bark fissures
    warp = nt.nodes.new("ShaderNodeTexNoise")
    warp.inputs["Scale"].default_value = 4.0
    warp.inputs["Detail"].default_value = 5.0
    nt.links.new(pos, warp.inputs["Vector"])
    wmix = nt.nodes.new("ShaderNodeMix")
    wmix.data_type = "VECTOR"
    wmix.inputs["Factor"].default_value = 0.16
    nt.links.new(pos, wmix.inputs["A"])
    nt.links.new(warp.outputs["Color"], wmix.inputs["B"])

    fmap = nt.nodes.new("ShaderNodeMapping")
    fmap.inputs["Scale"].default_value = fissure_scale
    nt.links.new(wmix.outputs["Result"], fmap.inputs["Vector"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 1.0
    nt.links.new(fmap.outputs["Vector"], vor.inputs["Vector"])

    fiss = nt.nodes.new("ShaderNodeMapRange")
    fiss.interpolation_type = "SMOOTHSTEP"
    fiss.clamp = True
    fiss.inputs["From Min"].default_value = 0.02
    fiss.inputs["From Max"].default_value = 0.22
    fiss.inputs["To Min"].default_value = 0.0
    fiss.inputs["To Max"].default_value = 1.0
    nt.links.new(vor.outputs["Distance"], fiss.inputs["Value"])

    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["A"].default_value = (*fissure_rgb, 1.0)
    col.inputs["B"].default_value = (*outer_rgb, 1.0)
    nt.links.new(fiss.outputs["Result"], col.inputs["Factor"])

    # Base grime near soil/mulch (Z < 1.1 m) + AO
    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep_z.inputs["Vector"])
    zg = nt.nodes.new("ShaderNodeMapRange")
    zg.clamp = True
    zg.inputs["From Min"].default_value = 0.12
    zg.inputs["From Max"].default_value = 1.15
    zg.inputs["To Min"].default_value = 0.55
    zg.inputs["To Max"].default_value = 0.0
    nt.links.new(sep_z.outputs["Z"], zg.inputs["Value"])

    gmix = nt.nodes.new("ShaderNodeMix")
    gmix.data_type = "RGBA"
    gmix.inputs["B"].default_value = (0.045, 0.042, 0.032, 1.0)
    nt.links.new(zg.outputs["Result"], gmix.inputs["Factor"])
    nt.links.new(col.outputs["Result"], gmix.inputs["A"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = 0.75
    aom = nt.nodes.new("ShaderNodeMix")
    aom.data_type = "RGBA"
    aom.blend_type = "MULTIPLY"
    aom.inputs["Factor"].default_value = 0.55
    nt.links.new(gmix.outputs["Result"], aom.inputs["A"])
    nt.links.new(ao.outputs["AO"], aom.inputs["B"])
    nt.links.new(aom.outputs["Result"], bsdf.inputs["Base Color"])

    rm = nt.nodes.new("ShaderNodeMath")
    rm.operation = "MULTIPLY"
    rm.use_clamp = True
    rm.inputs[1].default_value = 1.08
    nt.links.new(rough.outputs["Color"], rm.inputs[0])
    nt.links.new(rm.outputs["Value"], bsdf.inputs["Roughness"])

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.05
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.022
    nt.links.new(fiss.outputs["Result"], bump.inputs["Height"])
    nt.links.new(nm.outputs["Normal"], bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_botanical_leaf_mat(
    name: str,
    rgb1: tuple[float, float, float],
    rgb2: tuple[float, float, float],
    translucency_rgb: tuple[float, float, float] = (0.30, 0.44, 0.045),
    translucency_fac: float = 0.36,
    underside_rgb: tuple[float, float, float] | None = None,
    rough: float = 0.22,
    coat: float = 0.0,
    inner_ao_dist: float = 3.0,
) -> bpy.types.Material:
    """Photorealistic thin-sheet botanical leaf shader (ZERO alpha-transparency ray stack!):
    - Deep natural olive-green albedo with per-tree (`Object Info -> Random`), macro branch-cluster,
      and per-leaf variation
    - Deep inner-canopy Ambient Occlusion shade so crowns have dark interior depth
    - True Cycles `Translucent BSDF` backlighting so morning sun glows warm yellow-green through leaves
    - Tight, low-F0 specular cuticle (`Specular IOR Level ~ 0.18..0.28`, `Roughness ~ 0.16..0.24`,
      ZERO waxy coat!) so ONLY the small fraction of leaves angled at the sun catch crisp warm
      sun-coloured glints, with ZERO waxy pale-cyan sky blanket on sky-facing leaves!"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    pos = geom.outputs["Position"]

    # Macro branch-level tone variation (~1.4 m) + per-leaf variation (~14 cm)
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 0.95
    n_macro.inputs["Detail"].default_value = 4.0
    nt.links.new(pos, n_macro.inputs["Vector"])

    n_leaf = nt.nodes.new("ShaderNodeTexNoise")
    n_leaf.inputs["Scale"].default_value = 11.5
    n_leaf.inputs["Detail"].default_value = 3.0
    nt.links.new(pos, n_leaf.inputs["Vector"])

    fac_a = nt.nodes.new("ShaderNodeMix")
    fac_a.data_type = "FLOAT"
    fac_a.inputs["Factor"].default_value = 0.48
    nt.links.new(n_macro.outputs["Fac"], fac_a.inputs["A"])
    nt.links.new(n_leaf.outputs["Fac"], fac_a.inputs["B"])

    # Stronger per-tree foliage tone & hue variation via Object Info -> Random
    fac_mix = nt.nodes.new("ShaderNodeMix")
    fac_mix.data_type = "FLOAT"
    fac_mix.inputs["Factor"].default_value = 0.38
    nt.links.new(fac_a.outputs["Result"], fac_mix.inputs["A"])
    nt.links.new(oi.outputs["Random"], fac_mix.inputs["B"])

    upper_col = nt.nodes.new("ShaderNodeMix")
    upper_col.data_type = "RGBA"
    upper_col.inputs["A"].default_value = (*rgb1, 1.0)
    upper_col.inputs["B"].default_value = (*rgb2, 1.0)
    nt.links.new(fac_mix.outputs["Result"], upper_col.inputs["Factor"])

    # Per-tree subtle hue/value shift so neighbouring trees of the same species differ visibly
    tree_hsv = nt.nodes.new("ShaderNodeHueSaturation")
    h_shift = nt.nodes.new("ShaderNodeMapRange")
    h_shift.inputs["To Min"].default_value = 0.475
    h_shift.inputs["To Max"].default_value = 0.525
    nt.links.new(oi.outputs["Random"], h_shift.inputs["Value"])
    v_shift = nt.nodes.new("ShaderNodeMapRange")
    v_shift.inputs["To Min"].default_value = 0.84
    v_shift.inputs["To Max"].default_value = 1.18
    nt.links.new(oi.outputs["Random"], v_shift.inputs["Value"])
    nt.links.new(h_shift.outputs["Result"], tree_hsv.inputs["Hue"])
    nt.links.new(v_shift.outputs["Result"], tree_hsv.inputs["Value"])
    nt.links.new(upper_col.outputs["Result"], tree_hsv.inputs["Color"])

    # Underside colour (warmer matte olive/sage, never bright pale-cyan!)
    under = underside_rgb or (min(1.0, rgb2[0] * 1.12), min(1.0, rgb2[1] * 1.10), min(1.0, rgb2[2] * 1.06))
    side_mix = nt.nodes.new("ShaderNodeMix")
    side_mix.data_type = "RGBA"
    side_mix.inputs["B"].default_value = (*under, 1.0)
    nt.links.new(geom.outputs["Backfacing"], side_mix.inputs["Factor"])
    nt.links.new(tree_hsv.outputs["Color"], side_mix.inputs["A"])

    # Deep inner-canopy shade via Cycles Ambient Occlusion (gives rich dark crown interiors!)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 2
    ao.inputs["Distance"].default_value = inner_ao_dist
    ao_remap = nt.nodes.new("ShaderNodeMapRange")
    ao_remap.clamp = True
    ao_remap.inputs["From Min"].default_value = 0.14
    ao_remap.inputs["From Max"].default_value = 0.88
    ao_remap.inputs["To Min"].default_value = 0.22
    ao_remap.inputs["To Max"].default_value = 1.05
    nt.links.new(ao.outputs["AO"], ao_remap.inputs["Value"])

    col_shaded = nt.nodes.new("ShaderNodeMix")
    col_shaded.data_type = "RGBA"
    col_shaded.blend_type = "MULTIPLY"
    col_shaded.inputs["Factor"].default_value = 1.0
    nt.links.new(side_mix.outputs["Result"], col_shaded.inputs["A"])
    nt.links.new(ao_remap.outputs["Result"], col_shaded.inputs["B"])
    nt.links.new(col_shaded.outputs["Result"], bsdf.inputs["Base Color"])

    # Satin botanical cuticle on upper face (roughness >= 0.38 prevents 1-2 px sun-disc fireflies)
    # vs soft matte underside; ZERO clearcoat so blue sky never washes out upward leaves.
    r_upper = nt.nodes.new("ShaderNodeMapRange")
    r_upper.clamp = True
    r_upper.inputs["From Min"].default_value = 0.30
    r_upper.inputs["From Max"].default_value = 0.72
    r_upper.inputs["To Min"].default_value = max(0.38, rough + 0.08)
    r_upper.inputs["To Max"].default_value = min(0.58, max(0.48, rough + 0.22))
    nt.links.new(n_leaf.outputs["Fac"], r_upper.inputs["Value"])

    r_side = nt.nodes.new("ShaderNodeMix")
    r_side.data_type = "FLOAT"
    r_side.inputs["B"].default_value = 0.76
    nt.links.new(geom.outputs["Backfacing"], r_side.inputs["Factor"])
    nt.links.new(r_upper.outputs["Result"], r_side.inputs["A"])
    nt.links.new(r_side.outputs["Result"], bsdf.inputs["Roughness"])

    # Low dielectric F0 (~1.2-1.8% normal reflection) -> kills sky-facing glare & specular fireflies
    if "Specular IOR Level" in bsdf.inputs:
        sp_var = nt.nodes.new("ShaderNodeMapRange")
        sp_var.clamp = True
        sp_var.inputs["From Min"].default_value = 0.35
        sp_var.inputs["From Max"].default_value = 0.75
        sp_var.inputs["To Min"].default_value = 0.12
        sp_var.inputs["To Max"].default_value = 0.20
        nt.links.new(n_leaf.outputs["Fac"], sp_var.inputs["Value"])

        sp_side = nt.nodes.new("ShaderNodeMix")
        sp_side.data_type = "FLOAT"
        sp_side.inputs["B"].default_value = 0.07
        nt.links.new(geom.outputs["Backfacing"], sp_side.inputs["Factor"])
        nt.links.new(sp_var.outputs["Result"], sp_side.inputs["A"])
        nt.links.new(sp_side.outputs["Result"], bsdf.inputs["Specular IOR Level"])

    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0

    # Gentle botanical leaf-vein micro-bump (soft curvature without sharp firefly normals)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(n_leaf.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Real thin-sheet backlit translucency (glows warm yellow-green when sunlight hits the opposite face!)
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    t_shaded = nt.nodes.new("ShaderNodeMix")
    t_shaded.data_type = "RGBA"
    t_shaded.blend_type = "MULTIPLY"
    t_shaded.inputs["Factor"].default_value = 1.0
    t_shaded.inputs["A"].default_value = (*translucency_rgb, 1.0)
    nt.links.new(ao_remap.outputs["Result"], t_shaded.inputs["B"])
    nt.links.new(t_shaded.outputs["Result"], trans.inputs["Color"])
    nt.links.new(bump.outputs["Normal"], trans.inputs["Normal"])

    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = translucency_fac
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return m


def make_shade_sail_mat(name: str, rgb: tuple[float, float, float]) -> bpy.types.Material:
    """Translucent tensioned 2300 architectural shade canopy (A7): glows warmly from beneath in
    June morning sun with a subtle structural weave & rib texture, AND transmits spatially
    modulated dappled sunlight onto the street paving below via zero-overhead shadow-ray shaping."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out = nt.nodes["Material Output"]

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Woven architectural PTFE/linen-composite tension grid + subtle organic sunlit dapple pattern
    weave_x = nt.nodes.new("ShaderNodeTexWave")
    weave_x.wave_type = "BANDS"
    weave_x.bands_direction = "X"
    weave_x.inputs["Scale"].default_value = 1.65
    weave_x.inputs["Distortion"].default_value = 0.8
    nt.links.new(pos, weave_x.inputs["Vector"])

    weave_y = nt.nodes.new("ShaderNodeTexWave")
    weave_y.wave_type = "BANDS"
    weave_y.bands_direction = "Y"
    weave_y.inputs["Scale"].default_value = 1.65
    weave_y.inputs["Distortion"].default_value = 0.8
    nt.links.new(pos, weave_y.inputs["Vector"])

    dapple_n = nt.nodes.new("ShaderNodeTexNoise")
    dapple_n.inputs["Scale"].default_value = 0.85
    dapple_n.inputs["Detail"].default_value = 4.0
    nt.links.new(pos, dapple_n.inputs["Vector"])

    grid_mul = nt.nodes.new("ShaderNodeMath")
    grid_mul.operation = "MULTIPLY"
    nt.links.new(weave_x.outputs["Fac"], grid_mul.inputs[0])
    nt.links.new(weave_y.outputs["Fac"], grid_mul.inputs[1])

    dapple_mix = nt.nodes.new("ShaderNodeMix")
    dapple_mix.data_type = "FLOAT"
    dapple_mix.inputs["Factor"].default_value = 0.45
    nt.links.new(grid_mul.outputs["Value"], dapple_mix.inputs["A"])
    nt.links.new(dapple_n.outputs["Fac"], dapple_mix.inputs["B"])

    c_mix = nt.nodes.new("ShaderNodeMix")
    c_mix.data_type = "RGBA"
    c_mix.inputs["A"].default_value = (*rgb, 1.0)
    c_mix.inputs["B"].default_value = (*(min(1.0, c * 1.16) for c in rgb), 1.0)
    nt.links.new(dapple_mix.outputs["Result"], c_mix.inputs["Factor"])
    nt.links.new(c_mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72

    # Strong physical translucency so the canopy glows brightly overhead against the June sky
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    trans_col = nt.nodes.new("ShaderNodeMix")
    trans_col.data_type = "RGBA"
    trans_col.inputs["Factor"].default_value = 0.35
    trans_col.inputs["B"].default_value = (1.0, 0.96, 0.88, 1.0)
    nt.links.new(c_mix.outputs["Result"], trans_col.inputs["A"])
    nt.links.new(trans_col.outputs["Result"], trans.inputs["Color"])

    vis_sh = nt.nodes.new("ShaderNodeMixShader")
    vis_sh.inputs["Fac"].default_value = 0.56
    nt.links.new(bsdf.outputs["BSDF"], vis_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], vis_sh.inputs[2])

    # Dappled shadow-ray transmission: crisp sunlit-dapple mesh modulation on street & pedestrians below!
    dapple_trans = nt.nodes.new("ShaderNodeMapRange")
    dapple_trans.interpolation_type = "SMOOTHSTEP"
    dapple_trans.clamp = True
    dapple_trans.inputs["From Min"].default_value = 0.20
    dapple_trans.inputs["From Max"].default_value = 0.74
    dapple_trans.inputs["To Min"].default_value = 0.28   # soft filtered shade under ribs
    dapple_trans.inputs["To Max"].default_value = 0.84   # bright warm dappled sunbeams through open weave!
    nt.links.new(dapple_mix.outputs["Result"], dapple_trans.inputs["Value"])

    # Warm sunlit transparency tint matching the woven canopy hue
    transp_col = nt.nodes.new("ShaderNodeMix")
    transp_col.data_type = "RGBA"
    transp_col.inputs["A"].default_value = (0.36, 0.34, 0.30, 1.0)
    transp_col.inputs["B"].default_value = (0.94, 0.90, 0.82, 1.0)
    nt.links.new(dapple_trans.outputs["Result"], transp_col.inputs["Factor"])

    shadow_bsdf = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(transp_col.outputs["Result"], shadow_bsdf.inputs["Color"])

    lp = nt.nodes.new("ShaderNodeLightPath")
    final_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], final_sh.inputs["Fac"])
    nt.links.new(vis_sh.outputs["Shader"], final_sh.inputs[1])
    nt.links.new(shadow_bsdf.outputs["BSDF"], final_sh.inputs[2])
    nt.links.new(final_sh.outputs["Shader"], out.inputs["Surface"])
    return m


def make_walbrook_water_mat(name: str = "walbrook_water") -> bpy.types.Material:
    """Clear running water for the daylit Walbrook stone rill (single-layer Fresnel dielectric,
    zero double-coat mirror sliver fireflies, crisp flowing stream ripples)."""
    m, nt, bsdf = _new_principled(name)
    bsdf.inputs["Base Color"].default_value = (0.32, 0.44, 0.40, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.065
    bsdf.inputs["IOR"].default_value = 1.333
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.78
    bsdf.inputs["Coat Weight"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42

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
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.018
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
    ao_distance: float = 2.8,
    ao_soot_strength: float = 0.78,
    bleach_strength: float = 0.56,
    base_grime_height: float = 1.75,
    base_grime_strength: float = 0.56,
    streak_strength: float = 0.58,
    replaced_block_strength: float = 0.52,
    ashlar_mortar_strength: float = 0.18,
    block_scale: float = 1.02,
) -> bpy.types.Material:
    """Authentic London Portland oolitic limestone with unmistakable chiaroscuro weathering:
    non-repeating procedural oolitic grain (zero tiled concrete_wall_006 bolt holes!), dressed
    ashlar block-to-block variation & mortar seams, jet-black sheltered sulphation crusts under
    cornices/sills/pediments/flutes, chalk-white rain-washed exposed faces, dark vertical runoff
    streaks below projections, dark pavement splash grime + algae, and visibly newer replacement stones."""
    m, nt, bsdf = _new_principled(name)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    grain_mul, rough_out, grain_norm = _add_procedural_stone_grain(
        nt, pos, grain_scale=6.2, bump_strength=0.22, rough_lo=0.62, rough_hi=0.86,
    )

    # Pale Portland limestone base modulated by non-repeating fine oolitic limestone grain
    t_mix = nt.nodes.new("ShaderNodeMix")
    t_mix.data_type = "RGBA"
    t_mix.blend_type = "MULTIPLY"
    t_mix.inputs["Factor"].default_value = 1.0
    t_mix.inputs["A"].default_value = (*base_rgb, 1.0)
    nt.links.new(grain_mul, t_mix.inputs["B"])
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
    brick.inputs["Mortar Size"].default_value = 0.009
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Brick Width"].default_value = 0.96
    brick.inputs["Row Height"].default_value = 0.46
    brick.inputs["Color1"].default_value = (0.88, 0.87, 0.84, 1.0)
    brick.inputs["Color2"].default_value = (1.08, 1.07, 1.04, 1.0)
    brick.inputs["Mortar"].default_value = (0.56, 0.54, 0.50, 1.0)
    nt.links.new(comb.outputs["Vector"], brick.inputs["Vector"])

    if ashlar_mortar_strength > 0.0:
        ash_mix = nt.nodes.new("ShaderNodeMix")
        ash_mix.data_type = "RGBA"
        ash_mix.blend_type = "MULTIPLY"
        ash_mix.inputs["Factor"].default_value = 0.88
        nt.links.new(col_out, ash_mix.inputs["A"])
        nt.links.new(brick.outputs["Color"], ash_mix.inputs["B"])
        col_out = ash_mix.outputs["Result"]

    w_col, w_rough = _add_world_weathering_chain(
        nt,
        col_out,
        rough_out,
        ao_distance=ao_distance,
        ao_soot_strength=ao_soot_strength,
        soot_rgb=(0.011, 0.010, 0.009),
        bleach_rgb=(0.86, 0.84, 0.79),
        bleach_strength=bleach_strength,
        base_grime_height=base_grime_height,
        base_grime_strength=base_grime_strength,
        streak_strength=streak_strength,
        replaced_block_strength=replaced_block_strength,
        replaced_block_rgb=(0.89, 0.79, 0.56),
    )

    # Combine fine oolitic grain bump + recessed ashlar joint bump + Cycles Bevel edge rounding!
    if ashlar_mortar_strength > 0.0:
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = ashlar_mortar_strength
        bump.inputs["Distance"].default_value = 0.018
        bump.invert = True
        nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(grain_norm, bump.inputs["Normal"])
        norm_in = bump.outputs["Normal"]
    else:
        norm_in = grain_norm

    _apply_bevel_and_edge_wear(
        nt, bsdf, w_col, w_rough, norm_in,
        bevel_radius=0.028,
        edge_wear_rgb=(0.86, 0.84, 0.78),
        edge_wear_strength=0.30,
        edge_rough=0.88,
    )
    return m


def make_portland_verdigris_plinth(name: str = "portland_verdigris_plinth") -> bpy.types.Material:
    """Weathered Portland stone pedestal stained by turquoise-green copper runoff from bronze statues above."""
    m = make_portland_ashlar_pbr(
        name,
        base_rgb=(0.56, 0.53, 0.46),
        ao_distance=2.2,
        ao_soot_strength=0.62,
        bleach_strength=0.32,
        base_grime_height=1.6,
        base_grime_strength=0.44,
        streak_strength=0.45,
        replaced_block_strength=0.0,
        ashlar_mortar_strength=0.20,
    )
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    col_link = bsdf.inputs["Base Color"].links[0].from_socket

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    pos = geom.outputs["Position"]

    # Vertical turquoise-malachite copper-carbonate runoff curtains pouring down from bronze statue above
    # while leaving ~60% pale weathered Portland stone visible across the lower/side pedestal faces.
    s_map = nt.nodes.new("ShaderNodeMapping")
    s_map.inputs["Scale"].default_value = (4.2, 4.2, 0.14)
    nt.links.new(pos, s_map.inputs["Vector"])
    drip = nt.nodes.new("ShaderNodeTexNoise")
    drip.inputs["Scale"].default_value = 3.2
    drip.inputs["Detail"].default_value = 8.0
    drip.inputs["Roughness"].default_value = 0.70
    nt.links.new(s_map.outputs["Vector"], drip.inputs["Vector"])

    sep_z = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep_z.inputs["Vector"])
    z_band = nt.nodes.new("ShaderNodeMapRange")
    z_band.clamp = True
    z_band.inputs["From Min"].default_value = 1.15
    z_band.inputs["From Max"].default_value = 3.85
    z_band.inputs["To Min"].default_value = 0.04
    z_band.inputs["To Max"].default_value = 0.84
    nt.links.new(sep_z.outputs["Z"], z_band.inputs["Value"])

    d_ramp = nt.nodes.new("ShaderNodeMapRange")
    d_ramp.clamp = True
    d_ramp.inputs["From Min"].default_value = 0.47
    d_ramp.inputs["From Max"].default_value = 0.65
    nt.links.new(drip.outputs["Fac"], d_ramp.inputs["Value"])

    stain_f = nt.nodes.new("ShaderNodeMath")
    stain_f.operation = "MULTIPLY"
    stain_f.use_clamp = True
    nt.links.new(z_band.outputs["Result"], stain_f.inputs[0])
    nt.links.new(d_ramp.outputs["Result"], stain_f.inputs[1])

    mix_v = nt.nodes.new("ShaderNodeMix")
    mix_v.data_type = "RGBA"
    mix_v.inputs["B"].default_value = (0.08, 0.42, 0.33, 1.0)  # streaky turquoise bronze run-off on stone
    nt.links.new(stain_f.outputs["Value"], mix_v.inputs["Factor"])
    nt.links.new(col_link, mix_v.inputs["A"])
    nt.links.new(mix_v.outputs["Result"], bsdf.inputs["Base Color"])
    return m


def build_materials() -> MaterialPalette:
    """Create and return the shared PBR + London weathering + street-layer material palette."""
    # Pale creamy London Portland limestone with unmistakable 300-year London chiaroscuro weathering:
    # jet-black carbon-sulphation crusts in sheltered recesses/cornices/sills, chalk-white rain-washed
    # exposed faces, crisp dark vertical runoff streaks below projections, dark pavement splash band,
    # and visibly distinct newer replacement ashlar blocks.
    portland_clean = make_portland_ashlar_pbr(
        "portland_clean",
        base_rgb=(0.56, 0.53, 0.47),
        ao_distance=2.8,
        ao_soot_strength=0.72,
        bleach_strength=0.58,
        base_grime_height=1.75,
        base_grime_strength=0.52,
        streak_strength=0.56,
        replaced_block_strength=0.30,
        ashlar_mortar_strength=0.18,
    )
    portland_weathered = make_portland_ashlar_pbr(
        "portland_weathered",
        base_rgb=(0.48, 0.45, 0.39),
        ao_distance=3.6,
        ao_soot_strength=0.86,
        bleach_strength=0.66,
        base_grime_height=2.1,
        base_grime_strength=0.62,
        streak_strength=0.72,
        replaced_block_strength=0.36,
        ashlar_mortar_strength=0.22,
    )
    portland_dark = make_portland_ashlar_pbr(
        "portland_dark",
        base_rgb=(0.38, 0.36, 0.31),
        ao_distance=2.8,
        ao_soot_strength=0.78,
        bleach_strength=0.34,
        base_grime_height=2.1,
        base_grime_strength=0.64,
        streak_strength=0.56,
        replaced_block_strength=0.26,
        ashlar_mortar_strength=0.24,
        block_scale=0.88,
    )
    # Fluted Portland stone columns & capitals (bright rain-washed outer flutes vs black soot under capitals/neckings!)
    portland_column = make_portland_ashlar_pbr(
        "portland_column",
        base_rgb=(0.57, 0.54, 0.48),
        ao_distance=1.8,
        ao_soot_strength=0.78,
        bleach_strength=0.58,
        base_grime_height=1.55,
        base_grime_strength=0.48,
        streak_strength=0.54,
        replaced_block_strength=0.0,
        ashlar_mortar_strength=0.0,
    )
    # High-relief carved Portland pediment sculpture: bright chalk-white ridges + pitch-black carved recesses
    portland_sculpture = make_portland_ashlar_pbr(
        "portland_sculpture",
        base_rgb=(0.58, 0.55, 0.49),
        ao_distance=1.7,
        ao_soot_strength=0.92,
        bleach_strength=0.64,
        base_grime_height=0.0,
        base_grime_strength=0.0,
        streak_strength=0.62,
        replaced_block_strength=0.0,
        ashlar_mortar_strength=0.0,
    )
    portland_verdigris_plinth = make_portland_verdigris_plinth("portland_verdigris_plinth")

    poultry_striped = make_striped_poultry_stone("no1_poultry_striped")
    poultry_trim = make_pbr_weathered_material(
        "no1_poultry_trim",
        "concrete_wall_006",
        scale=0.40,
        tint=(0.64, 0.50, 0.34),
        rough_mult=1.05,
        normal_strength=0.65,
        ao_distance=2.8,
        ao_soot_strength=0.72,
        bleach_rgb=(0.74, 0.62, 0.46),
        bleach_strength=0.28,
        base_grime_height=1.7,
        base_grime_strength=0.54,
        streak_strength=0.56,
    )

    # Large worn rectangular York-stone sandstone slabs + variegated granite setts + dressed granite kerbs
    york_stone = make_york_stone_paving("york_stone_paving")
    granite_setts = make_granite_setts_paving("granite_setts")
    granite_kerb = make_granite_kerb_mat("granite_kerb")
    drainage_stone = make_simple_mat("drainage_stone", (0.16, 0.16, 0.155), rough=0.72)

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
    roof_copper = make_simple_weathered_metal("roof_copper_patina", (0.14, 0.24, 0.20), (0.19, 0.42, 0.32), rough=0.62, metal=0.42, verdigris_mode=True)
    # St Paul's iconic MATTE weathered chalky grey-white lead dome sheeting (NEVER glassy blue!)
    lead_dome = make_weathered_lead_dome_mat("stpauls_lead_dome")
    # Weathered gilded bronze/gold leaf (St Paul's Ball & Cross, Golden Gallery, Bow dragon vane)
    gilded_gold = make_simple_weathered_metal("gilded_gold", (0.82, 0.62, 0.19), (0.64, 0.46, 0.14), rough=0.28, metal=0.92)
    # Warm sun-baked summer London churchyard lawn (St Paul's Churchyard & Bow Churchyard)
    churchyard_lawn = make_churchyard_lawn_mat("churchyard_lawn")
    # St Paul's Cathedral close-range Portland stone shaders (signature London chiaroscuro:
    # jet-black carbon sulphation crusts under cornices/pediments/arches/drum peristyle, bright
    # chalk-white rain-washed exposed ashlar, vertical dark streaks below every sill & cornice,
    # dark 30-55 cm street-splash band, and visibly cleaner conservation replacement stones!)
    stpauls_portland_wall = make_portland_ashlar_pbr(
        "stpauls_portland_wall",
        base_rgb=(0.50, 0.47, 0.41),
        ao_distance=3.8,
        ao_soot_strength=0.90,
        bleach_strength=0.68,
        base_grime_height=2.2,
        base_grime_strength=0.66,
        streak_strength=0.78,
        replaced_block_strength=0.58,
        ashlar_mortar_strength=0.24,
        block_scale=0.92,
    )
    stpauls_portland_trim = make_portland_ashlar_pbr(
        "stpauls_portland_trim",
        base_rgb=(0.62, 0.59, 0.53),
        ao_distance=3.0,
        ao_soot_strength=0.82,
        bleach_strength=0.66,
        base_grime_height=1.6,
        base_grime_strength=0.50,
        streak_strength=0.64,
        replaced_block_strength=0.42,
        ashlar_mortar_strength=0.12,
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
    bronze_patina = make_simple_weathered_metal("bronze_patina", (0.09, 0.085, 0.065), (0.14, 0.36, 0.27), rough=0.44, metal=0.80, verdigris_mode=True)
    bronze_satin = make_simple_weathered_metal("bronze_satin", (0.14, 0.12, 0.09), (0.18, 0.16, 0.12), rough=0.38, metal=0.82)
    dark_iron = make_simple_weathered_metal("dark_iron", (0.07, 0.075, 0.08), (0.14, 0.13, 0.12), rough=0.48, metal=0.78)
    cast_iron_grate = make_simple_weathered_metal("cast_iron_grate", (0.08, 0.082, 0.085), (0.16, 0.14, 0.12), rough=0.58, metal=0.72)

    dark_glass = make_architectural_glass("dark_glass", (0.044, 0.046, 0.048), rough=0.030, is_shopfront=False, has_blinds=True, interior_emission=0.08)
    cathedral_glass = make_architectural_glass("cathedral_glass", (0.020, 0.024, 0.028), rough=0.036, is_shopfront=False, has_blinds=False, interior_emission=0.0)
    shopfront_glass = make_architectural_glass("shopfront_glass", (0.055, 0.052, 0.044), rough=0.030, is_shopfront=True, has_blinds=False, interior_emission=0.24)
    solar_tile = make_architectural_glass("solar_tile", (0.018, 0.030, 0.052), rough=0.10, is_shopfront=False, has_blinds=False, interior_emission=0.0)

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
    reclaimed_brick = make_reclaimed_brick_pbr("infill_reclaimed_brick_pbr")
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
    foliage_planter = make_foliage_mat("foliage_planter", (0.045, 0.088, 0.028), (0.115, 0.165, 0.052))
    foliage_skygarden = make_foliage_mat("foliage_skygarden", (0.08, 0.145, 0.048), (0.14, 0.21, 0.075))
    bark_london_plane = make_london_plane_bark("bark_london_plane")
    bark_mediterranean = make_species_bark(
        "bark_mediterranean",
        outer_rgb=(0.11, 0.095, 0.082),
        fissure_rgb=(0.042, 0.036, 0.030),
        fissure_scale=(10.5, 10.5, 3.8),
        bump_strength=0.88,
    )
    bark_stone_pine = make_species_bark(
        "bark_stone_pine",
        outer_rgb=(0.20, 0.145, 0.115),
        fissure_rgb=(0.24, 0.115, 0.062),  # characteristic warm reddish-terracotta stone pine bark fissures!
        fissure_scale=(6.5, 6.5, 2.0),
        bump_strength=0.95,
    )
    bark_olive = make_species_bark(
        "bark_olive",
        outer_rgb=(0.23, 0.215, 0.195),   # pale silvery-ash ancient olive bark
        fissure_rgb=(0.068, 0.062, 0.052),
        fissure_scale=(9.0, 9.0, 2.4),
        bump_strength=0.92,
    )
    # Darker realistic olive-green albedos + crisp tight sun-coloured leaf glints (zero waxy cyan sky sheen!)
    leaf_london_plane = make_botanical_leaf_mat(
        "leaf_london_plane",
        rgb1=(0.024, 0.056, 0.012),
        rgb2=(0.064, 0.108, 0.022),
        translucency_rgb=(0.32, 0.48, 0.042),
        translucency_fac=0.38,
        underside_rgb=(0.068, 0.098, 0.030),
        rough=0.22,
        coat=0.0,
        inner_ao_dist=3.4,
    )
    leaf_holm_oak = make_botanical_leaf_mat(
        "leaf_holm_oak",
        rgb1=(0.016, 0.040, 0.014),
        rgb2=(0.046, 0.074, 0.026),
        translucency_rgb=(0.15, 0.24, 0.045),
        translucency_fac=0.24,
        underside_rgb=(0.125, 0.142, 0.105),  # warm silvery-sage felted underside (never cyan!)
        rough=0.19,
        coat=0.0,
        inner_ao_dist=2.4,
    )
    leaf_stone_pine = make_botanical_leaf_mat(
        "leaf_stone_pine",
        rgb1=(0.020, 0.052, 0.018),
        rgb2=(0.054, 0.090, 0.030),
        translucency_rgb=(0.20, 0.31, 0.048),
        translucency_fac=0.30,
        rough=0.26,
        coat=0.0,
        inner_ao_dist=2.6,
    )
    leaf_olive = make_botanical_leaf_mat(
        "leaf_olive",
        rgb1=(0.052, 0.078, 0.038),
        rgb2=(0.102, 0.128, 0.068),
        translucency_rgb=(0.20, 0.27, 0.085),
        translucency_fac=0.28,
        underside_rgb=(0.175, 0.195, 0.148),  # muted warm silvery-olive underside (zero cyan glare!)
        rough=0.26,
        coat=0.0,
        inner_ao_dist=1.8,
    )
    leaf_rain_garden = make_botanical_leaf_mat(
        "leaf_rain_garden",
        rgb1=(0.032, 0.078, 0.018),
        rgb2=(0.088, 0.142, 0.034),
        translucency_rgb=(0.28, 0.42, 0.052),
        translucency_fac=0.36,
        rough=0.24,
        coat=0.0,
        inner_ao_dist=0.9,
    )
    soil_mulch = make_pbr_weathered_material(
        "soil_mulch_pbr",
        "brown_mud_leaves_01",
        scale=1.35,
        tint=(0.44, 0.38, 0.31),
        rough_mult=1.06,
        normal_strength=1.15,
        ao_soot_strength=0.42,
        bleach_rgb=None,
        base_grime_height=0.0,
        base_grime_strength=0.0,
        streak_strength=0.0,
    )

    shade_sails = [
        make_shade_sail_mat("shade_sail_cream", (0.64, 0.58, 0.48)),
        make_shade_sail_mat("shade_sail_sand", (0.58, 0.50, 0.39)),
        make_shade_sail_mat("shade_sail_ochre", (0.56, 0.45, 0.32)),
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

    # 2300 Vertical City material suite: dark graphite-blue PV tiling, pale adaptive louvre
    # bands, pale composite & engineered timber-hybrid megaframes, and sunlit turbine blades
    supertall_pv_skin = make_supertall_pv_skin("supertall_pv_skin")
    supertall_adaptive_warm = make_supertall_adaptive_facade(
        "supertall_adaptive_warm",
        spandrel_rgb=(0.50, 0.47, 0.42),
        shade_rgb=(0.56, 0.52, 0.45),
        floor_h=4.2,
        bay_w=3.2,
    )
    supertall_adaptive_cool = make_supertall_adaptive_facade(
        "supertall_adaptive_cool",
        spandrel_rgb=(0.44, 0.46, 0.49),
        shade_rgb=(0.50, 0.53, 0.56),
        floor_h=4.0,
        bay_w=3.0,
    )
    supertall_adaptive_timber = make_supertall_adaptive_facade(
        "supertall_adaptive_timber",
        spandrel_rgb=(0.44, 0.31, 0.19),
        shade_rgb=(0.50, 0.37, 0.24),
        floor_h=4.1,
        bay_w=3.1,
    )
    supertall_composite_dark = make_supertall_structure_mat(
        "supertall_composite_dark", (0.14, 0.15, 0.17), (0.20, 0.21, 0.23), rough=0.42, metal=0.34
    )
    supertall_mineral_pale = make_supertall_structure_mat(
        "supertall_mineral_pale", (0.42, 0.40, 0.37), (0.52, 0.49, 0.45), rough=0.66, metal=0.05
    )
    supertall_timber_hybrid = make_supertall_structure_mat(
        "supertall_timber_hybrid", (0.34, 0.23, 0.13), (0.44, 0.31, 0.19), rough=0.58, metal=0.05
    )
    supertall_bronze_alloy = make_supertall_structure_mat(
        "supertall_bronze_alloy", (0.24, 0.19, 0.14), (0.34, 0.27, 0.20), rough=0.36, metal=0.58
    )
    supertall_forest_foliage = make_supertall_forest_mat("supertall_forest_foliage")
    supertall_turbine_white = make_simple_mat("supertall_turbine_white", (0.68, 0.67, 0.64), rough=0.36, metal=0.10)
    vertiport_deck = make_supertall_structure_mat(
        "vertiport_deck", (0.22, 0.23, 0.25), (0.28, 0.29, 0.31), rough=0.62, metal=0.18
    )

    # 2300 Air Traffic materials (quiet electric air taxis catching sun glints at 400-800 m)
    aircraft_hull_light = make_simple_mat("aircraft_hull_light", (0.86, 0.85, 0.82), rough=0.16, metal=0.35)
    aircraft_hull_cargo = make_simple_mat("aircraft_hull_cargo", (0.36, 0.39, 0.42), rough=0.32, metal=0.38)
    aircraft_hull_garden = make_simple_mat("aircraft_hull_garden", (0.58, 0.60, 0.52), rough=0.36, metal=0.12)
    aircraft_canopy = make_architectural_glass("aircraft_canopy", (0.018, 0.028, 0.042), rough=0.04)
    aircraft_carbon = make_simple_mat("aircraft_carbon", (0.075, 0.08, 0.088), rough=0.42, metal=0.28)
    aircraft_nav_white = make_emissive_nav_mat("aircraft_nav_white", (1.0, 0.95, 0.86), strength=28.0)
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
    # Distinct crisp 2x-supersampled clocks (~10:30 am with natural 1-3 min landmark variation!)
    poultry_clock = make_clock_mat(
        "no1_poultry_clock",
        "no1_poultry_clock_v2.png",
        bg_rgb=(36, 36, 38),
        ring_rgb=(224, 200, 144),
        hand_rgb=(238, 218, 166),
        hour=10,
        minute=28,
    )
    royal_exchange_clock = make_clock_mat(
        "royal_exchange_clock",
        "royal_exchange_clock_v2.png",
        bg_rgb=(228, 221, 206),
        ring_rgb=(34, 33, 32),
        hand_rgb=(24, 24, 26),
        hour=10,
        minute=27,
    )
    bow_clock = make_clock_mat(
        "bow_clock",
        "bow_clock_v2.png",
        bg_rgb=(28, 30, 34),
        ring_rgb=(232, 202, 128),
        hand_rgb=(244, 216, 142),
        hour=10,
        minute=31,
    )
    stpauls_clock = make_clock_mat(
        "stpauls_clock",
        "stpauls_clock_v2.png",
        bg_rgb=(26, 28, 30),
        ring_rgb=(234, 206, 132),
        hand_rgb=(244, 218, 148),
        hour=10,
        minute=33,
    )

    # A3 2300 mid-rise infill materials: rammed earth, engineered CLT timber, louvered shutters, drying linens
    rammed_earth = make_rammed_earth_mat("rammed_earth_2300")
    engineered_timber = make_pbr_weathered_material(
        "engineered_timber_2300",
        "brown_planks_03",
        scale=0.52,
        tint=(0.82, 0.68, 0.50),
        rough_mult=0.92,
        normal_strength=0.55,
        ao_soot_strength=0.24,
        bleach_rgb=(0.72, 0.64, 0.54),
        bleach_strength=0.22,
        base_grime_height=0.8,
        base_grime_strength=0.18,
        streak_strength=0.18,
    )
    timber_shutter = make_timber_shutter_mat("timber_shutter_2300", (0.40, 0.29, 0.19))
    laundry_linens = [
        make_robot_fabric_mat("laundry_linen_oat", (0.76, 0.72, 0.64), (0.68, 0.64, 0.56)),
        make_robot_fabric_mat("laundry_linen_sage", (0.48, 0.54, 0.46), (0.40, 0.46, 0.39)),
        make_robot_fabric_mat("laundry_linen_clay", (0.62, 0.44, 0.34), (0.54, 0.38, 0.30)),
    ]

    # A9 & B7: Crisp high-res 2300 signage (carved stone, inlaid brass, painted wood, calm matte
    # programmable-glass panels) with subtle 300-year typographic/language drift and zero tiny smeared subtitles!
    shop_signs = {
        "bank_museum": make_sign_panel_mat(
            "sign_bank_museum", "sign_bank_museum_2300_v3.png",
            ["BANK MUSEUM · EST 1694"],
            style="brass_inlaid", width=1536, height=320,
        ),
        "cool_refuge": make_sign_panel_mat(
            "sign_cool_refuge", "sign_cool_refuge_2300_v3.png",
            ["KOOL REFUGE · MIST & WATER"],
            style="carved_stone", width=1536, height=320,
        ),
        "repair_workshop": make_sign_panel_mat(
            "sign_repair_workshop", "sign_repair_workshop_2300_v3.png",
            ["FIX & REMAKE WORKSHP"],
            style="brass_inlaid", bg_rgb=(44, 40, 36), width=1536, height=320,
        ),
        "tea_room": make_sign_panel_mat(
            "sign_tea_room", "sign_tea_room_2300_v3.png",
            ["SITY TEA ROOM"],
            style="painted_wood", bg_rgb=(44, 62, 50), width=1536, height=320,
        ),
        "grocer": make_sign_panel_mat(
            "sign_grocer", "sign_grocer_2300_v3.png",
            ["CHEEPSIDE GROCR · PRODUSE"],
            style="painted_wood", bg_rgb=(82, 50, 36), width=1536, height=320,
        ),
        "clinic": make_sign_panel_mat(
            "sign_clinic", "sign_clinic_2300_v3.png",
            ["WARD CLINIC · WALK-IN"],
            style="carved_stone", width=1536, height=320,
        ),
        "prog_glass_bank": make_sign_panel_mat(
            "sign_prog_glass_bank", "sign_prog_glass_bank_2300_v3.png",
            ["SITY OF LONDON · BANK", "10:28   31°C   SHADE ACTIVE", "ST PAULS 6 MIN  ·  POD 8 KM/H", "WALBROOK MIST OPEN"],
            style="programmable_glass", width=1024, height=640,
        ),
        "prog_glass_cheapside": make_sign_panel_mat(
            "sign_prog_glass_cheapside", "sign_prog_glass_cheapside_2300_v3.png",
            ["CHEEPSIDE · BOW WARD", "10:31   31°C   MISTING ON", "KOOL REFUGE 30 M · FIX COURT", "ST PAULS MEADOW 3 MIN"],
            style="programmable_glass", width=1024, height=640,
        ),
        "prog_glass_stpauls": make_sign_panel_mat(
            "sign_prog_glass_stpauls", "sign_prog_glass_stpauls_2300_v3.png",
            ["ST PAULS PRESINKT", "10:33   30°C   STONE CARE", "NORTH MEADOW OPEN · FOUNTAIN", "SHADE WALK · PATERNOSTR"],
            style="programmable_glass", width=1024, height=640,
        ),
    }
    wayfinding_inlay = make_emissive_nav_mat("wayfinding_inlay_2300", (0.92, 0.66, 0.26), strength=0.65)

    # A8/A9/A10 mature-industry robot knitted covers, calm light-strip face, conservation scrim & fresh stone
    robot_fabric_sage = make_robot_fabric_mat("robot_fabric_sage", (0.28, 0.34, 0.29), (0.36, 0.40, 0.35))
    robot_fabric_oat = make_robot_fabric_mat("robot_fabric_oat", (0.58, 0.54, 0.47), (0.48, 0.44, 0.38))
    robot_fabric_slate = make_robot_fabric_mat("robot_fabric_slate", (0.24, 0.27, 0.30), (0.32, 0.34, 0.36))
    robot_fabric_apron = make_robot_fabric_mat("robot_fabric_apron", (0.44, 0.32, 0.22), (0.52, 0.40, 0.30))
    robot_light_strip = make_emissive_nav_mat("robot_light_strip", (0.98, 0.90, 0.72), strength=1.8)
    conservation_mesh = make_conservation_mesh_mat("conservation_mesh_2300")
    portland_fresh_cut = make_pbr_weathered_material(
        "portland_fresh_cut",
        "concrete_wall_006",
        scale=0.9,
        tint=(0.94, 0.91, 0.85),
        rough_mult=0.92,
        normal_strength=0.40,
        ao_soot_strength=0.06,
        bleach_rgb=None,
        base_grime_height=0.0,
        base_grime_strength=0.0,
        streak_strength=0.0,
    )

    return MaterialPalette(
        portland_clean=portland_clean,
        portland_weathered=portland_weathered,
        portland_dark=portland_dark,
        portland_column=portland_column,
        portland_sculpture=portland_sculpture,
        portland_verdigris_plinth=portland_verdigris_plinth,
        stpauls_portland_wall=stpauls_portland_wall,
        stpauls_portland_trim=stpauls_portland_trim,
        royal_exchange_inscription=royal_exchange_inscription,
        poultry_clock=poultry_clock,
        royal_exchange_clock=royal_exchange_clock,
        bow_clock=bow_clock,
        stpauls_clock=stpauls_clock,
        bank_station_sign=bank_station_sign,
        rammed_earth=rammed_earth,
        engineered_timber=engineered_timber,
        timber_shutter=timber_shutter,
        laundry_linens=laundry_linens,
        shop_signs=shop_signs,
        wayfinding_inlay=wayfinding_inlay,
        robot_fabric_sage=robot_fabric_sage,
        robot_fabric_oat=robot_fabric_oat,
        robot_fabric_slate=robot_fabric_slate,
        robot_fabric_apron=robot_fabric_apron,
        robot_light_strip=robot_light_strip,
        conservation_mesh=conservation_mesh,
        portland_fresh_cut=portland_fresh_cut,
        poultry_striped=poultry_striped,
        poultry_trim=poultry_trim,
        york_stone=york_stone,
        granite_setts=granite_setts,
        granite_kerb=granite_kerb,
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
        cathedral_glass=cathedral_glass,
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
        bark_stone_pine=bark_stone_pine,
        bark_olive=bark_olive,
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
