"""Plausible procedural materials (and Poly Haven cache helper) for London 2300.

Chunk 1 establishes realistic tonal values, stone coursing, weathering variation,
and matte/gloss roughness response so blockouts already read as sunlit London masonry
rather than flat grey CG primitives. Later chunks can upgrade individual materials
to high-res CC0 textures or richer shader graphs without changing caller code.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass

import bpy

from .config import POLYHAVEN_CACHE_DIR


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "london-2300-scene-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def polyhaven_pbr_paths(asset: str, res: str = "1k") -> dict[str, str]:
    """Download (once) a CC0 Poly Haven PBR texture set into assets/polyhaven/<asset>/."""
    d = os.path.join(POLYHAVEN_CACHE_DIR, asset)
    os.makedirs(d, exist_ok=True)
    maps = {"diff": "Diffuse", "rough": "Rough", "nor": "nor_gl"}
    paths = {k: os.path.join(d, f"{asset}_{k}_{res}.jpg") for k in maps}
    if not all(os.path.exists(p) for p in paths.values()):
        files = json.loads(_fetch_bytes(f"https://api.polyhaven.com/files/{asset}"))
        for k, key in maps.items():
            if key not in files:
                raise RuntimeError(f"Poly Haven asset {asset} missing {key} map")
            with open(paths[k], "wb") as f:
                f.write(_fetch_bytes(files[key][res]["jpg"]["url"]))
    return paths


def _new_principled(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing, existing.node_tree, existing.node_tree.nodes["Principled BSDF"]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    return m, nt, bsdf


def make_weathered_stone(
    name: str,
    base_rgb: tuple[float, float, float],
    soot_rgb: tuple[float, float, float],
    bleached_rgb: tuple[float, float, float] | None = None,
    rough_range: tuple[float, float] = (0.72, 0.92),
    block_scale: float = 0.55,
    bump_strength: float = 0.14,
) -> bpy.types.Material:
    """Portland / classical limestone with ashlar block variation, rain bleaching, and vertical soot streaks."""
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Large-scale weathering patches (rain-washed vs sooty)
    weather = nt.nodes.new("ShaderNodeTexNoise")
    weather.inputs["Scale"].default_value = 0.14
    weather.inputs["Detail"].default_value = 6.0
    weather.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], weather.inputs["Vector"])

    # Vertical soot streaks (stretched in Z)
    streak_map = nt.nodes.new("ShaderNodeMapping")
    streak_map.inputs["Scale"].default_value = (0.45, 0.45, 0.08)
    nt.links.new(tc.outputs["Object"], streak_map.inputs["Vector"])
    streaks = nt.nodes.new("ShaderNodeTexNoise")
    streaks.inputs["Scale"].default_value = 1.6
    streaks.inputs["Detail"].default_value = 5.0
    nt.links.new(streak_map.outputs["Vector"], streaks.inputs["Vector"])

    # Ashlar stone block variation (brick texture in world/object XY+Z)
    # Combine X+Y so ashlar joints appear on all wall orientations
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    add_xy = nt.nodes.new("ShaderNodeMath")
    add_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], add_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], add_xy.inputs[1])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(add_xy.outputs["Value"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Y"])

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = block_scale
    brick.inputs["Mortar Size"].default_value = 0.008
    brick.inputs["Mortar Smooth"].default_value = 0.25
    brick.inputs["Brick Width"].default_value = 0.85
    brick.inputs["Row Height"].default_value = 0.42
    brick.inputs["Color1"].default_value = (*base_rgb, 1.0)
    brick.inputs["Color2"].default_value = (
        *(c * 0.92 for c in (bleached_rgb or base_rgb)),
        1.0,
    )
    brick.inputs["Mortar"].default_value = (*(c * 0.72 for c in base_rgb), 1.0)
    nt.links.new(comb.outputs["Vector"], brick.inputs["Vector"])

    # Mix ashlar colour with soot streaks
    soot_fac = nt.nodes.new("ShaderNodeMapRange")
    soot_fac.inputs["From Min"].default_value = 0.42
    soot_fac.inputs["From Max"].default_value = 0.78
    soot_fac.inputs["To Min"].default_value = 0.0
    soot_fac.inputs["To Max"].default_value = 0.52
    nt.links.new(streaks.outputs["Fac"], soot_fac.inputs["Value"])

    mix_soot = nt.nodes.new("ShaderNodeMix")
    mix_soot.data_type = "RGBA"
    mix_soot.inputs["B"].default_value = (*soot_rgb, 1.0)
    nt.links.new(soot_fac.outputs["Result"], mix_soot.inputs["Factor"])
    nt.links.new(brick.outputs["Color"], mix_soot.inputs["A"])

    if bleached_rgb is not None:
        bleach_fac = nt.nodes.new("ShaderNodeMapRange")
        bleach_fac.inputs["From Min"].default_value = 0.52
        bleach_fac.inputs["From Max"].default_value = 0.78
        bleach_fac.inputs["To Min"].default_value = 0.0
        bleach_fac.inputs["To Max"].default_value = 0.35
        nt.links.new(weather.outputs["Fac"], bleach_fac.inputs["Value"])
        mix_bleach = nt.nodes.new("ShaderNodeMix")
        mix_bleach.data_type = "RGBA"
        mix_bleach.inputs["B"].default_value = (*bleached_rgb, 1.0)
        nt.links.new(bleach_fac.outputs["Result"], mix_bleach.inputs["Factor"])
        nt.links.new(mix_soot.outputs["Result"], mix_bleach.inputs["A"])
        nt.links.new(mix_bleach.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(mix_soot.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness variation
    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.3
    rmap.inputs["From Max"].default_value = 0.75
    rmap.inputs["To Min"].default_value = rough_range[0]
    rmap.inputs["To Max"].default_value = rough_range[1]
    nt.links.new(weather.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    # Stone grain + mortar joint bump
    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 18.0
    grain.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])

    bump_mix = nt.nodes.new("ShaderNodeMath")
    bump_mix.operation = "ADD"
    nt.links.new(grain.outputs["Fac"], bump_mix.inputs[0])
    mortar_inv = nt.nodes.new("ShaderNodeMath")
    mortar_inv.operation = "MULTIPLY"
    mortar_inv.inputs[1].default_value = -0.6
    nt.links.new(brick.outputs["Fac"], mortar_inv.inputs[0])
    nt.links.new(mortar_inv.outputs["Value"], bump_mix.inputs[1])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.03
    nt.links.new(bump_mix.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_smooth_weathered_stone(
    name: str,
    base_rgb: tuple[float, float, float],
    soot_rgb: tuple[float, float, float],
    bleached_rgb: tuple[float, float, float],
    rough_range: tuple[float, float] = (0.68, 0.88),
) -> bpy.types.Material:
    """Smooth carved Portland stone for columns, pediments, and sculptures (no rectangular brick grid)."""
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Vertical rain-wash & soot variation
    streak_map = nt.nodes.new("ShaderNodeMapping")
    streak_map.inputs["Scale"].default_value = (0.7, 0.7, 0.12)
    nt.links.new(tc.outputs["Object"], streak_map.inputs["Vector"])
    streaks = nt.nodes.new("ShaderNodeTexNoise")
    streaks.inputs["Scale"].default_value = 1.8
    streaks.inputs["Detail"].default_value = 6.0
    nt.links.new(streak_map.outputs["Vector"], streaks.inputs["Vector"])

    soot_fac = nt.nodes.new("ShaderNodeMapRange")
    soot_fac.inputs["From Min"].default_value = 0.45
    soot_fac.inputs["From Max"].default_value = 0.78
    soot_fac.inputs["To Min"].default_value = 0.0
    soot_fac.inputs["To Max"].default_value = 0.48
    nt.links.new(streaks.outputs["Fac"], soot_fac.inputs["Value"])

    mix_soot = nt.nodes.new("ShaderNodeMix")
    mix_soot.data_type = "RGBA"
    mix_soot.inputs["A"].default_value = (*base_rgb, 1.0)
    mix_soot.inputs["B"].default_value = (*soot_rgb, 1.0)
    nt.links.new(soot_fac.outputs["Result"], mix_soot.inputs["Factor"])

    bleach = nt.nodes.new("ShaderNodeTexNoise")
    bleach.inputs["Scale"].default_value = 0.35
    bleach.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], bleach.inputs["Vector"])
    b_fac = nt.nodes.new("ShaderNodeMapRange")
    b_fac.inputs["From Min"].default_value = 0.52
    b_fac.inputs["From Max"].default_value = 0.76
    b_fac.inputs["To Min"].default_value = 0.0
    b_fac.inputs["To Max"].default_value = 0.32
    nt.links.new(bleach.outputs["Fac"], b_fac.inputs["Value"])

    mix_bleach = nt.nodes.new("ShaderNodeMix")
    mix_bleach.data_type = "RGBA"
    mix_bleach.inputs["B"].default_value = (*bleached_rgb, 1.0)
    nt.links.new(b_fac.outputs["Result"], mix_bleach.inputs["Factor"])
    nt.links.new(mix_soot.outputs["Result"], mix_bleach.inputs["A"])
    nt.links.new(mix_bleach.outputs["Result"], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.3
    rmap.inputs["From Max"].default_value = 0.75
    rmap.inputs["To Min"].default_value = rough_range[0]
    rmap.inputs["To Max"].default_value = rough_range[1]
    nt.links.new(bleach.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 22.0
    grain.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], grain.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(grain.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_striped_poultry_stone(name: str = "no1_poultry_striped") -> bpy.types.Material:
    """No 1 Poultry's iconic horizontal banded pink and yellow sandstone (300 years weathered)."""
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Horizontal stripe wave along world Z (~1.35m band period -> pink / yellow alternation)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 0.42
    wave.inputs["Distortion"].default_value = 0.08
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    # Pink sandstone band vs warm ochre-yellow sandstone band
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.50, 0.25, 0.20, 1.0)
    ramp.color_ramp.elements[1].position = 0.48
    ramp.color_ramp.elements[1].color = (0.64, 0.50, 0.27, 1.0)
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])

    # Add 300 years of weathering noise
    grime = nt.nodes.new("ShaderNodeTexNoise")
    grime.inputs["Scale"].default_value = 0.25
    grime.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], grime.inputs["Vector"])

    g_fac = nt.nodes.new("ShaderNodeMapRange")
    g_fac.inputs["From Min"].default_value = 0.45
    g_fac.inputs["From Max"].default_value = 0.8
    g_fac.inputs["To Min"].default_value = 0.0
    g_fac.inputs["To Max"].default_value = 0.30
    nt.links.new(grime.outputs["Fac"], g_fac.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (0.16, 0.14, 0.12, 1.0)
    nt.links.new(g_fac.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.78
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(grime.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_paving(
    name: str,
    color1: tuple[float, float, float],
    color2: tuple[float, float, float],
    mortar: tuple[float, float, float],
    scale: float,
    brick_w: float,
    row_h: float,
    rough_range: tuple[float, float] = (0.62, 0.86),
    bump_strength: float = 0.16,
) -> bpy.types.Material:
    """Pale high-albedo York stone slabs or shared-space granite setts with weathering."""
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = scale
    brick.inputs["Mortar Size"].default_value = 0.025
    brick.inputs["Mortar Smooth"].default_value = 0.2
    brick.inputs["Brick Width"].default_value = brick_w
    brick.inputs["Row Height"].default_value = row_h
    brick.inputs["Color1"].default_value = (*color1, 1.0)
    brick.inputs["Color2"].default_value = (*color2, 1.0)
    brick.inputs["Mortar"].default_value = (*mortar, 1.0)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])

    # Broad foot-traffic and moisture tonal variation
    wear = nt.nodes.new("ShaderNodeTexNoise")
    wear.inputs["Scale"].default_value = 0.09
    wear.inputs["Detail"].default_value = 6.0
    wear.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], wear.inputs["Vector"])

    w_fac = nt.nodes.new("ShaderNodeMapRange")
    w_fac.inputs["From Min"].default_value = 0.35
    w_fac.inputs["From Max"].default_value = 0.72
    w_fac.inputs["To Min"].default_value = 0.0
    w_fac.inputs["To Max"].default_value = 0.28
    nt.links.new(wear.outputs["Fac"], w_fac.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (*(c * 0.68 for c in color2), 1.0)
    nt.links.new(w_fac.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(brick.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.3
    rmap.inputs["From Max"].default_value = 0.75
    rmap.inputs["To Min"].default_value = rough_range[0]
    rmap.inputs["To Max"].default_value = rough_range[1]
    nt.links.new(wear.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_facade_material(
    name: str,
    wall_rgb: tuple[float, float, float],
    window_rgb: tuple[float, float, float] = (0.025, 0.032, 0.042),
    floor_h: float = 3.8,
    bay_w: float = 3.2,
    window_ratio: float = 0.44,
    rough: float = 0.82,
) -> bpy.types.Material:
    """Procedural 2300 context-building facade: masonry piers/spandrels + recessed shaded windows."""
    m, nt, bsdf = _new_principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Horizontal coordinate along wall (X + Y works cleanly for most street angles)
    add_xy = nt.nodes.new("ShaderNodeMath")
    add_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], add_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], add_xy.inputs[1])

    # Modulo for horizontal bay
    mod_x = nt.nodes.new("ShaderNodeMath")
    mod_x.operation = "WRAP"
    mod_x.inputs[1].default_value = 0.0
    mod_x.inputs[2].default_value = bay_w
    nt.links.new(add_xy.outputs["Value"], mod_x.inputs[0])

    # Modulo for vertical floor
    mod_z = nt.nodes.new("ShaderNodeMath")
    mod_z.operation = "WRAP"
    mod_z.inputs[1].default_value = 0.0
    mod_z.inputs[2].default_value = floor_h
    nt.links.new(sep.outputs["Z"], mod_z.inputs[0])

    # Normalized 0..1 inside bay & floor
    norm_x = nt.nodes.new("ShaderNodeMath")
    norm_x.operation = "DIVIDE"
    norm_x.inputs[1].default_value = bay_w
    nt.links.new(mod_x.outputs["Value"], norm_x.inputs[0])

    norm_z = nt.nodes.new("ShaderNodeMath")
    norm_z.operation = "DIVIDE"
    norm_z.inputs[1].default_value = floor_h
    nt.links.new(mod_z.outputs["Value"], norm_z.inputs[0])

    # Window mask: inside [margin_x, 1-margin_x] and [0.32, 0.82]
    margin_x = 0.5 * (1.0 - window_ratio)
    gt_x0 = nt.nodes.new("ShaderNodeMath"); gt_x0.operation = "GREATER_THAN"; gt_x0.inputs[1].default_value = margin_x
    lt_x1 = nt.nodes.new("ShaderNodeMath"); lt_x1.operation = "LESS_THAN"; lt_x1.inputs[1].default_value = 1.0 - margin_x
    nt.links.new(norm_x.outputs["Value"], gt_x0.inputs[0])
    nt.links.new(norm_x.outputs["Value"], lt_x1.inputs[0])
    in_x = nt.nodes.new("ShaderNodeMath"); in_x.operation = "MULTIPLY"
    nt.links.new(gt_x0.outputs["Value"], in_x.inputs[0])
    nt.links.new(lt_x1.outputs["Value"], in_x.inputs[1])

    gt_z0 = nt.nodes.new("ShaderNodeMath"); gt_z0.operation = "GREATER_THAN"; gt_z0.inputs[1].default_value = 0.32
    lt_z1 = nt.nodes.new("ShaderNodeMath"); lt_z1.operation = "LESS_THAN"; lt_z1.inputs[1].default_value = 0.82
    nt.links.new(norm_z.outputs["Value"], gt_z0.inputs[0])
    nt.links.new(norm_z.outputs["Value"], lt_z1.inputs[0])
    in_z = nt.nodes.new("ShaderNodeMath"); in_z.operation = "MULTIPLY"
    nt.links.new(gt_z0.outputs["Value"], in_z.inputs[0])
    nt.links.new(lt_z1.outputs["Value"], in_z.inputs[1])

    # Keep ground floor slightly taller / darker shopfront look? Keep simple: above z=1.2m
    above_gnd = nt.nodes.new("ShaderNodeMath"); above_gnd.operation = "GREATER_THAN"; above_gnd.inputs[1].default_value = 0.8
    nt.links.new(sep.outputs["Z"], above_gnd.inputs[0])

    win_mask0 = nt.nodes.new("ShaderNodeMath"); win_mask0.operation = "MULTIPLY"
    nt.links.new(in_x.outputs["Value"], win_mask0.inputs[0])
    nt.links.new(in_z.outputs["Value"], win_mask0.inputs[1])

    win_mask = nt.nodes.new("ShaderNodeMath"); win_mask.operation = "MULTIPLY"
    nt.links.new(win_mask0.outputs["Value"], win_mask.inputs[0])
    nt.links.new(above_gnd.outputs["Value"], win_mask.inputs[1])

    # Subtle noise variation across masonry wall
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.15
    noise.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    wall_var = nt.nodes.new("ShaderNodeMix")
    wall_var.data_type = "RGBA"
    wall_var.inputs["A"].default_value = (*wall_rgb, 1.0)
    wall_var.inputs["B"].default_value = (*(c * 0.78 for c in wall_rgb), 1.0)
    nt.links.new(noise.outputs["Fac"], wall_var.inputs["Factor"])

    # Mix masonry and dark recessed glass
    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs["B"].default_value = (*window_rgb, 1.0)
    nt.links.new(win_mask.outputs["Value"], col_mix.inputs["Factor"])
    nt.links.new(wall_var.outputs["Result"], col_mix.inputs["A"])
    nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])

    # Smooth glass vs matte masonry roughness (shaded deep-reveal glass, not mirror-like)
    r_mix = nt.nodes.new("ShaderNodeMapRange")
    r_mix.inputs["From Min"].default_value = 0.0
    r_mix.inputs["From Max"].default_value = 1.0
    r_mix.inputs["To Min"].default_value = rough
    r_mix.inputs["To Max"].default_value = 0.18
    nt.links.new(win_mask.outputs["Value"], r_mix.inputs["Value"])
    nt.links.new(r_mix.outputs["Result"], bsdf.inputs["Roughness"])

    # Reduce specular sky glare on recessed shaded windows
    spec_mix = nt.nodes.new("ShaderNodeMapRange")
    spec_mix.inputs["From Min"].default_value = 0.0
    spec_mix.inputs["From Max"].default_value = 1.0
    spec_mix.inputs["To Min"].default_value = 0.35
    spec_mix.inputs["To Max"].default_value = 0.22
    nt.links.new(win_mask.outputs["Value"], spec_mix.inputs["Value"])
    nt.links.new(spec_mix.outputs["Result"], bsdf.inputs["Specular IOR Level"])

    # Bump recession for windows
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.08
    bump.invert = True
    nt.links.new(win_mask.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def make_simple_mat(
    name: str,
    rgb: tuple[float, float, float],
    rough: float = 0.55,
    metal: float = 0.0,
) -> bpy.types.Material:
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
    poultry_striped: bpy.types.Material
    poultry_trim: bpy.types.Material
    york_stone: bpy.types.Material
    granite_setts: bpy.types.Material
    drainage_stone: bpy.types.Material
    roof_slate: bpy.types.Material
    roof_copper: bpy.types.Material
    bronze_patina: bpy.types.Material
    dark_glass: bpy.types.Material
    warm_glass: bpy.types.Material
    sky_tower_lattice: bpy.types.Material
    sky_tower_glass: bpy.types.Material
    infill_facades: list[bpy.types.Material]


def build_materials() -> MaterialPalette:
    """Create and return the shared material palette for the scene."""
    portland_clean = make_weathered_stone(
        "portland_clean",
        base_rgb=(0.56, 0.53, 0.47),
        soot_rgb=(0.16, 0.15, 0.14),
        bleached_rgb=(0.70, 0.68, 0.63),
        rough_range=(0.72, 0.90),
        block_scale=1.15,
        bump_strength=0.10,
    )
    portland_weathered = make_weathered_stone(
        "portland_weathered",
        base_rgb=(0.49, 0.46, 0.41),
        soot_rgb=(0.11, 0.105, 0.10),
        bleached_rgb=(0.66, 0.64, 0.58),
        rough_range=(0.76, 0.94),
        block_scale=1.10,
        bump_strength=0.12,
    )
    portland_dark = make_weathered_stone(
        "portland_dark",
        base_rgb=(0.30, 0.28, 0.26),
        soot_rgb=(0.08, 0.08, 0.075),
        bleached_rgb=(0.40, 0.38, 0.35),
        rough_range=(0.78, 0.94),
        block_scale=1.20,
        bump_strength=0.12,
    )
    portland_column = make_smooth_weathered_stone(
        "portland_column",
        base_rgb=(0.58, 0.55, 0.49),
        soot_rgb=(0.17, 0.16, 0.15),
        bleached_rgb=(0.72, 0.70, 0.65),
        rough_range=(0.70, 0.88),
    )
    poultry_striped = make_striped_poultry_stone("no1_poultry_striped")
    poultry_trim = make_weathered_stone(
        "no1_poultry_trim",
        base_rgb=(0.50, 0.38, 0.22),
        soot_rgb=(0.18, 0.14, 0.11),
        rough_range=(0.74, 0.90),
        block_scale=1.10,
    )

    # Pale, high-albedo York-stone slabs (climate-adapted 2300 streets, realistic reflectance)
    york_stone = make_paving(
        "york_stone_paving",
        color1=(0.44, 0.41, 0.36),
        color2=(0.38, 0.36, 0.32),
        mortar=(0.24, 0.23, 0.20),
        scale=0.65,
        brick_w=0.95,
        row_h=0.65,
        rough_range=(0.70, 0.88),
        bump_strength=0.14,
    )
    # Shared-space granite setts for the central carriageway / cycle paths
    granite_setts = make_paving(
        "granite_setts",
        color1=(0.28, 0.28, 0.27),
        color2=(0.23, 0.23, 0.22),
        mortar=(0.15, 0.15, 0.14),
        scale=3.4,
        brick_w=0.48,
        row_h=0.30,
        rough_range=(0.60, 0.84),
        bump_strength=0.22,
    )
    drainage_stone = make_simple_mat("drainage_stone", (0.18, 0.18, 0.17), rough=0.68)
    roof_slate = make_simple_mat("roof_slate", (0.10, 0.11, 0.13), rough=0.74)
    roof_copper = make_simple_mat("roof_copper_patina", (0.18, 0.32, 0.27), rough=0.52, metal=0.60)
    bronze_patina = make_simple_mat("bronze_patina", (0.11, 0.17, 0.14), rough=0.44, metal=0.72)
    dark_glass = make_simple_mat("dark_glass", (0.025, 0.035, 0.045), rough=0.12, metal=0.10)
    warm_glass = make_simple_mat("warm_glass", (0.05, 0.055, 0.055), rough=0.14, metal=0.08)

    # Distant 2300 eastern super-tall towers (calm, matte stone/concrete-clad lattice softened by haze)
    sky_tower_lattice = make_facade_material(
        "sky_tower_lattice",
        wall_rgb=(0.36, 0.37, 0.36),
        window_rgb=(0.09, 0.12, 0.15),
        floor_h=4.4,
        bay_w=4.8,
        window_ratio=0.54,
        rough=0.72,
    )
    sky_tower_glass = make_facade_material(
        "sky_tower_glass",
        wall_rgb=(0.30, 0.33, 0.35),
        window_rgb=(0.11, 0.15, 0.19),
        floor_h=4.2,
        bay_w=4.0,
        window_ratio=0.62,
        rough=0.52,
    )

    # 2300 infill palette: stone, terracotta, reclaimed brick, engineered timber (DESIGN.md)
    infill_facades = [
        make_facade_material("infill_limestone", (0.46, 0.43, 0.37), floor_h=3.9, bay_w=3.4, window_ratio=0.40),
        make_facade_material("infill_terracotta", (0.40, 0.22, 0.16), floor_h=3.8, bay_w=3.0, window_ratio=0.38),
        make_facade_material("infill_reclaimed_brick", (0.32, 0.19, 0.15), floor_h=3.6, bay_w=2.8, window_ratio=0.36),
        make_facade_material("infill_timber_stone", (0.39, 0.30, 0.22), floor_h=3.7, bay_w=3.2, window_ratio=0.42),
        make_facade_material("infill_pale_concrete", (0.48, 0.46, 0.43), floor_h=4.0, bay_w=3.6, window_ratio=0.42),
        make_facade_material("infill_warm_sandstone", (0.47, 0.38, 0.28), floor_h=3.8, bay_w=3.2, window_ratio=0.40),
    ]

    return MaterialPalette(
        portland_clean=portland_clean,
        portland_weathered=portland_weathered,
        portland_dark=portland_dark,
        portland_column=portland_column,
        poultry_striped=poultry_striped,
        poultry_trim=poultry_trim,
        york_stone=york_stone,
        granite_setts=granite_setts,
        drainage_stone=drainage_stone,
        roof_slate=roof_slate,
        roof_copper=roof_copper,
        bronze_patina=bronze_patina,
        dark_glass=dark_glass,
        warm_glass=warm_glass,
        sky_tower_lattice=sky_tower_lattice,
        sky_tower_glass=sky_tower_glass,
        infill_facades=infill_facades,
    )
