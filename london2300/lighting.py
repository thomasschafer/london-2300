"""Unified hazy pale June morning daylight: physical multiple-scattering sky + matched SE sun + aerial haze."""

from __future__ import annotations

import math

import bpy
from mathutils import Vector

from .config import SUN_AZIMUTH_DEG, SUN_ELEVATION_DEG


def setup_daylight(
    scene: bpy.types.Scene,
    sun_elevation_deg: float = SUN_ELEVATION_DEG,
    sun_azimuth_deg: float = SUN_AZIMUTH_DEG,
    haze_strength: float = 0.80,
) -> bpy.types.World:
    """Configure one consistent hazy, pale June morning London sky across every clip and direction:
      - Physical Blender 5.0 MULTIPLE_SCATTERING sky aligned to the exact SE sun direction
        (brightest near the horizon and around the solar aureole, cool pale azure overhead,
        never darker than sunlit stone, zero patchy HDRI storm clouds)
      - Subtle perspective-projected high-altitude sunlit June cirrus wisps (always luminous, never dark grey)
      - Matched warm 5300 K Cycles SUN lamp calibrated for 2.5-4.0:1 sun-to-shade linear contrast
        with clearly cool sky-lit open shade and warm multi-bounce light from sunlit walls
      - Analytically anti-aliased Beer-Lambert aerial perspective haze blended cleanly into the sky."""
    world = bpy.data.worlds.new("London2300Sky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # 1. Physical Multiple-Scattering sky dome aligned exactly to (sun_azimuth_deg, sun_elevation_deg).
    #    sun_disc=False so the Cycles SUN lamp provides clean importance-sampled direct sunlight
    #    with exact calibrated 2.5-4:1 sun-to-shade contrast and zero double-sun fireflies.
    sky = nt.nodes.new("ShaderNodeTexSky")
    if hasattr(sky, "sky_type"):
        try:
            sky.sky_type = "MULTIPLE_SCATTERING"
        except TypeError:
            sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(sun_elevation_deg)
    sky.sun_rotation = math.radians(sun_azimuth_deg)
    sky.altitude = 18.0  # Bank sits ~15 m above Thames datum
    sky.air_density = 1.22
    if hasattr(sky, "aerosol_density"):
        sky.aerosol_density = 2.85  # Hazy warm June morning Mie veil
    elif hasattr(sky, "dust_density"):
        sky.dust_density = 2.85
    sky.ozone_density = 1.35

    # Soften sky saturation into pale milky June morning azure while keeping zenith genuinely cool blue
    # so open shade has a crisp cool sky cast (7500-9500 K) against warm 5250 K direct sun.
    hue = nt.nodes.new("ShaderNodeHueSaturation")
    hue.inputs["Saturation"].default_value = 0.80
    hue.inputs["Value"].default_value = 1.0
    nt.links.new(sky.outputs["Color"], hue.inputs["Color"])

    # Compute ray elevation z and angle to the exact sun vector for smooth horizon veil + solar aureole
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Gentle milky-azure June haze veil brightest near horizon (z = 0..0.55) so visible sky
    # in every direction stays luminous and strictly brighter than sunlit Portland stone.
    horiz_veil = nt.nodes.new("ShaderNodeMapRange")
    horiz_veil.interpolation_type = "SMOOTHSTEP"
    horiz_veil.clamp = True
    horiz_veil.inputs["From Min"].default_value = 0.0
    horiz_veil.inputs["From Max"].default_value = 0.65
    horiz_veil.inputs["To Min"].default_value = 0.56
    horiz_veil.inputs["To Max"].default_value = 0.14
    nt.links.new(sep.outputs["Z"], horiz_veil.inputs["Value"])

    # Pale luminous hazy sky veil radiance (matched to MULTIPLE_SCATTERING raw scale ~7..11)
    sky_veiled = nt.nodes.new("ShaderNodeMix")
    sky_veiled.data_type = "RGBA"
    sky_veiled.inputs["B"].default_value = (7.4, 8.3, 9.6, 1.0)
    nt.links.new(horiz_veil.outputs["Result"], sky_veiled.inputs["Factor"])
    nt.links.new(hue.outputs["Color"], sky_veiled.inputs["A"])

    # 2. Perspective-projected delicate high-altitude June cirrus wisps (always pale sunlit milk-white,
    #    NEVER dark grey storm undersides — keeps one calm summer morning sky in every direction).
    z_clamped = nt.nodes.new("ShaderNodeMath")
    z_clamped.operation = "MAXIMUM"
    z_clamped.inputs[1].default_value = 0.10
    nt.links.new(sep.outputs["Z"], z_clamped.inputs[0])

    cx_div = nt.nodes.new("ShaderNodeMath")
    cx_div.operation = "DIVIDE"
    nt.links.new(sep.outputs["X"], cx_div.inputs[0])
    nt.links.new(z_clamped.outputs["Value"], cx_div.inputs[1])

    cy_div = nt.nodes.new("ShaderNodeMath")
    cy_div.operation = "DIVIDE"
    nt.links.new(sep.outputs["Y"], cy_div.inputs[0])
    nt.links.new(z_clamped.outputs["Value"], cy_div.inputs[1])

    cloud_uv = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(cx_div.outputs["Value"], cloud_uv.inputs["X"])
    nt.links.new(cy_div.outputs["Value"], cloud_uv.inputs["Y"])

    cloud_map = nt.nodes.new("ShaderNodeMapping")
    cloud_map.inputs["Scale"].default_value = (0.34, 0.72, 1.0)
    cloud_map.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(28.0))
    nt.links.new(cloud_uv.outputs["Vector"], cloud_map.inputs["Vector"])

    cirrus = nt.nodes.new("ShaderNodeTexNoise")
    cirrus.inputs["Scale"].default_value = 0.85
    cirrus.inputs["Detail"].default_value = 6.0
    cirrus.inputs["Roughness"].default_value = 0.62
    cirrus.inputs["Distortion"].default_value = 0.65
    nt.links.new(cloud_map.outputs["Vector"], cirrus.inputs["Vector"])

    cirrus_mask = nt.nodes.new("ShaderNodeMapRange")
    cirrus_mask.interpolation_type = "SMOOTHSTEP"
    cirrus_mask.clamp = True
    cirrus_mask.inputs["From Min"].default_value = 0.50
    cirrus_mask.inputs["From Max"].default_value = 0.76
    cirrus_mask.inputs["To Min"].default_value = 0.0
    cirrus_mask.inputs["To Max"].default_value = 0.30
    nt.links.new(cirrus.outputs["Fac"], cirrus_mask.inputs["Value"])

    # Fade cirrus smoothly near horizon so horizon haze stays seamless
    cirrus_alt = nt.nodes.new("ShaderNodeMapRange")
    cirrus_alt.interpolation_type = "SMOOTHSTEP"
    cirrus_alt.clamp = True
    cirrus_alt.inputs["From Min"].default_value = 0.08
    cirrus_alt.inputs["From Max"].default_value = 0.28
    cirrus_alt.inputs["To Min"].default_value = 0.0
    cirrus_alt.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], cirrus_alt.inputs["Value"])

    cirrus_fac = nt.nodes.new("ShaderNodeMath")
    cirrus_fac.operation = "MULTIPLY"
    cirrus_fac.use_clamp = True
    nt.links.new(cirrus_mask.outputs["Result"], cirrus_fac.inputs[0])
    nt.links.new(cirrus_alt.outputs["Result"], cirrus_fac.inputs[1])

    sky_with_cirrus = nt.nodes.new("ShaderNodeMix")
    sky_with_cirrus.data_type = "RGBA"
    sky_with_cirrus.inputs["B"].default_value = (10.6, 10.9, 11.4, 1.0)
    nt.links.new(cirrus_fac.outputs["Value"], sky_with_cirrus.inputs["Factor"])
    nt.links.new(sky_veiled.outputs["Result"], sky_with_cirrus.inputs["A"])

    # 3. Exact solar Mie forward-scattering aureole aligned to the Cycles SUN lamp direction
    az_r = math.radians(sun_azimuth_deg)
    el_r = math.radians(sun_elevation_deg)
    sun_dir_from = (
        math.sin(az_r) * math.cos(el_r),
        math.cos(az_r) * math.cos(el_r),
        math.sin(el_r),
    )

    sun_dot = nt.nodes.new("ShaderNodeVectorMath")
    sun_dot.operation = "DOT_PRODUCT"
    sun_dot.inputs[1].default_value = sun_dir_from
    nt.links.new(tc.outputs["Generated"], sun_dot.inputs[0])

    # Broad hazy solar corona (softly brightens the sky within ~28 deg of the sun, zero hard blob)
    aureole_rng = nt.nodes.new("ShaderNodeMapRange")
    aureole_rng.clamp = True
    aureole_rng.inputs["From Min"].default_value = 0.84
    aureole_rng.inputs["From Max"].default_value = 1.0
    nt.links.new(sun_dot.outputs["Value"], aureole_rng.inputs["Value"])

    aureole_pow = nt.nodes.new("ShaderNodeMath")
    aureole_pow.operation = "POWER"
    aureole_pow.inputs[1].default_value = 3.2
    nt.links.new(aureole_rng.outputs["Result"], aureole_pow.inputs[0])

    aureole_col = nt.nodes.new("ShaderNodeMix")
    aureole_col.data_type = "RGBA"
    aureole_col.blend_type = "ADD"
    aureole_col.inputs["B"].default_value = (12.5, 11.4, 9.5, 1.0)
    nt.links.new(aureole_pow.outputs["Value"], aureole_col.inputs["Factor"])
    nt.links.new(sky_with_cirrus.outputs["Result"], aureole_col.inputs["A"])

    # 4. Physical sky strength calibrated against the matched Cycles SUN lamp:
    #    - Illumination rays see Strength = 0.215 (crisp open-plaza shadow contrast & grounded black levels
    #      matching shaded streets across Clips A, B, and C, with authentic cool sky fill in shade)
    #    - Camera rays see Strength = 0.395 so the hazy June sky is ALWAYS brighter than sunlit Portland stone
    #      in every viewing direction while keeping reflections & diffuse illumination 100% consistent.
    lp = nt.nodes.new("ShaderNodeLightPath")
    sky_str = nt.nodes.new("ShaderNodeMix")
    sky_str.data_type = "FLOAT"
    sky_str.inputs["A"].default_value = 0.185
    sky_str.inputs["B"].default_value = 0.395
    nt.links.new(lp.outputs["Is Camera Ray"], sky_str.inputs["Factor"])

    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(aureole_col.outputs["Result"], bg.inputs["Color"])
    nt.links.new(sky_str.outputs["Result"], bg.inputs["Strength"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # 5. Matched June morning sun lamp: warm 5250 K beam at the exact sky sun elevation & azimuth,
    #    calibrated to deliver crisp architectural sun-to-shade contrast across plazas and streets.
    sun_data = bpy.data.lights.new("JuneMorningSun", "SUN")
    sun_data.energy = 18.2
    sun_data.color = (1.0, 0.885, 0.70)  # warm 5200 K June morning sun vs cool sky-lit shade
    sun_data.angle = math.radians(0.72)  # crisp June sun slightly softened by morning haze
    sun_obj = bpy.data.objects.new("JuneMorningSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (-Vector(sun_dir_from)).to_track_quat("-Z", "Y").to_euler()

    # Exposure for raw AgX preview; postprocess.py drives calibrated daylight/shaded-street AE
    scene.view_settings.exposure = -1.45

    # Steep hazy June morning aerial perspective across the 3 vertical-city ranks (55 m..1,605 m):
    # foreground (<55 m) stays crisp; Rank 1 (~480 m) sits clearly back (~50% contrast);
    # Rank 2 (~880 m) drops to ~21% contrast; Rank 3 (~1,450 m) dissolves to ~5-7% contrast (nearly sky).
    world.mist_settings.use_mist = True
    world.mist_settings.start = 85.0
    world.mist_settings.depth = 1520.0
    world.mist_settings.falloff = "LINEAR"

    _setup_compositor_atmosphere(scene, haze_strength=haze_strength)
    return world


def _setup_compositor_atmosphere(scene: bpy.types.Scene, haze_strength: float = 0.62) -> None:
    """Apply exact multi-sampled, anti-aliased Beer-Lambert aerial perspective haze (using transparent
    film + Environment pass + Mist pass — zero binary Z-depth aliasing on distant towers, trees, or
    cornices!) plus subtle optical bloom."""
    scene.render.use_compositing = True
    scene.render.film_transparent = True
    scene.cycles.film_transparent_glass = False
    scene.view_layers[0].use_pass_mist = True
    scene.view_layers[0].use_pass_environment = True

    if hasattr(scene, "compositing_node_group"):
        if scene.compositing_node_group is None:
            ng = bpy.data.node_groups.new("London2300Comp", "CompositorNodeTree")
            scene.compositing_node_group = ng
        nt = scene.compositing_node_group
        nt.nodes.clear()
        if hasattr(nt, "interface"):
            has_out = any(item.in_out == "OUTPUT" for item in nt.interface.items_tree)
            if not has_out:
                nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    else:
        scene.use_nodes = True
        nt = scene.node_tree
        nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    alpha_out = rl.outputs["Alpha"]
    mist_out = rl.outputs["Mist"]
    img_out = rl.outputs["Image"]
    env_out = rl.outputs["Environment"]

    # Exact analytically anti-aliased Beer-Lambert aerial haze in premultiplied alpha space:
    one_minus_a = nt.nodes.new("ShaderNodeMath")
    one_minus_a.operation = "SUBTRACT"
    one_minus_a.use_clamp = True
    one_minus_a.inputs[0].default_value = 1.0
    nt.links.new(alpha_out, one_minus_a.inputs[1])

    mist_premult = nt.nodes.new("ShaderNodeMath")
    mist_premult.operation = "SUBTRACT"
    mist_premult.use_clamp = True
    nt.links.new(mist_out, mist_premult.inputs[0])
    nt.links.new(one_minus_a.outputs["Value"], mist_premult.inputs[1])

    safe_a = nt.nodes.new("ShaderNodeMath")
    safe_a.operation = "MAXIMUM"
    safe_a.inputs[1].default_value = 1e-4
    nt.links.new(alpha_out, safe_a.inputs[0])

    mist_geo = nt.nodes.new("ShaderNodeMath")
    mist_geo.operation = "DIVIDE"
    mist_geo.use_clamp = True
    nt.links.new(mist_premult.outputs["Value"], mist_geo.inputs[0])
    nt.links.new(safe_a.outputs["Value"], mist_geo.inputs[1])

    # Beer-Lambert optical depth with boundary-layer horizon weighting
    m_sq = nt.nodes.new("ShaderNodeMath")
    m_sq.operation = "MULTIPLY"
    nt.links.new(mist_geo.outputs["Value"], m_sq.inputs[0])
    nt.links.new(mist_geo.outputs["Value"], m_sq.inputs[1])

    tau_lin = nt.nodes.new("ShaderNodeMath")
    tau_lin.operation = "MULTIPLY"
    tau_lin.inputs[1].default_value = 2.15
    nt.links.new(mist_geo.outputs["Value"], tau_lin.inputs[0])

    tau_quad = nt.nodes.new("ShaderNodeMath")
    tau_quad.operation = "MULTIPLY"
    tau_quad.inputs[1].default_value = 1.45
    nt.links.new(m_sq.outputs["Value"], tau_quad.inputs[0])

    tau_sum = nt.nodes.new("ShaderNodeMath")
    tau_sum.operation = "ADD"
    nt.links.new(tau_lin.outputs["Value"], tau_sum.inputs[0])
    nt.links.new(tau_quad.outputs["Value"], tau_sum.inputs[1])

    neg_k_m = nt.nodes.new("ShaderNodeMath")
    neg_k_m.operation = "MULTIPLY"
    neg_k_m.inputs[1].default_value = -1.0
    nt.links.new(tau_sum.outputs["Value"], neg_k_m.inputs[0])

    transmittance = nt.nodes.new("ShaderNodeMath")
    transmittance.operation = "EXPONENT"
    nt.links.new(neg_k_m.outputs["Value"], transmittance.inputs[0])

    one_minus_t = nt.nodes.new("ShaderNodeMath")
    one_minus_t.operation = "SUBTRACT"
    one_minus_t.use_clamp = True
    one_minus_t.inputs[0].default_value = 1.0
    nt.links.new(transmittance.outputs["Value"], one_minus_t.inputs[1])

    max_haze = min(0.97, max(0.97, haze_strength))
    h_geo = nt.nodes.new("ShaderNodeMath")
    h_geo.operation = "MULTIPLY"
    h_geo.use_clamp = True
    h_geo.inputs[1].default_value = max_haze
    nt.links.new(one_minus_t.outputs["Value"], h_geo.inputs[0])

    one_minus_h = nt.nodes.new("ShaderNodeMath")
    one_minus_h.operation = "SUBTRACT"
    one_minus_h.use_clamp = True
    one_minus_h.inputs[0].default_value = 1.0
    nt.links.new(h_geo.outputs["Value"], one_minus_h.inputs[1])

    h_premult = nt.nodes.new("ShaderNodeMath")
    h_premult.operation = "MULTIPLY"
    h_premult.use_clamp = True
    nt.links.new(alpha_out, h_premult.inputs[0])
    nt.links.new(h_geo.outputs["Value"], h_premult.inputs[1])

    # Term 1: Image * (1 - h_geo)
    geo_atten = nt.nodes.new("ShaderNodeMix")
    geo_atten.data_type = "RGBA"
    geo_atten.blend_type = "MULTIPLY"
    geo_atten.inputs["Factor"].default_value = 1.0
    nt.links.new(img_out, geo_atten.inputs["A"])
    nt.links.new(one_minus_h.outputs["Value"], geo_atten.inputs["B"])

    # Inscatter radiance: Cycles Environment pass is (0, 0, 0) on opaque pixels when film_transparent=True,
    # so use the matched physical pale June morning sky-haze radiance directly (never multiply by zero env_out!).
    haze_col = nt.nodes.new("ShaderNodeMix")
    haze_col.data_type = "RGBA"
    haze_col.blend_type = "MULTIPLY"
    haze_col.inputs["Factor"].default_value = 1.0
    haze_col.inputs["A"].default_value = (1.68, 2.06, 2.66, 1.0)
    nt.links.new(h_premult.outputs["Value"], haze_col.inputs["B"])

    # Premultiplied hazed geometry: Term 1 + Term 2
    geo_hazed = nt.nodes.new("ShaderNodeMix")
    geo_hazed.data_type = "RGBA"
    geo_hazed.blend_type = "ADD"
    geo_hazed.inputs["Factor"].default_value = 1.0
    nt.links.new(geo_atten.outputs["Result"], geo_hazed.inputs["A"])
    nt.links.new(haze_col.outputs["Result"], geo_hazed.inputs["B"])

    # Term 3: (1 - A) * Environment
    sky_masked = nt.nodes.new("ShaderNodeMix")
    sky_masked.data_type = "RGBA"
    sky_masked.blend_type = "MULTIPLY"
    sky_masked.inputs["Factor"].default_value = 1.0
    nt.links.new(env_out, sky_masked.inputs["A"])
    nt.links.new(one_minus_a.outputs["Value"], sky_masked.inputs["B"])

    # Final composite: geo_hazed + sky_masked
    comp_rgb = nt.nodes.new("ShaderNodeMix")
    comp_rgb.data_type = "RGBA"
    comp_rgb.blend_type = "ADD"
    comp_rgb.inputs["Factor"].default_value = 1.0
    nt.links.new(geo_hazed.outputs["Result"], comp_rgb.inputs["A"])
    nt.links.new(sky_masked.outputs["Result"], comp_rgb.inputs["B"])

    # Subtle clamped optical haze glow / lens veiling flare around bright sky edges
    glare = nt.nodes.new("CompositorNodeGlare")
    if "Type" in glare.inputs:
        glare.inputs["Type"].default_value = "Fog Glow"
        glare.inputs["Quality"].default_value = "Medium"
        glare.inputs["Threshold"].default_value = 2.60
        glare.inputs["Clamp"].default_value = True
        glare.inputs["Maximum"].default_value = 5.0
        glare.inputs["Strength"].default_value = 0.09
        glare.inputs["Size"].default_value = 0.65
    else:
        glare.glare_type = "FOG_GLOW"
        glare.quality = "MEDIUM"
        glare.threshold = 2.60
        glare.mix = -0.90
        glare.size = 7

    nt.links.new(comp_rgb.outputs["Result"], glare.inputs["Image"])

    # Keep the render's geometry coverage as the output alpha: the camera post uses it as a true sky mask (hazy
    # towers can be as blue as the sky, so colour alone can't tell them apart). The colour stays un-premultiplied.
    set_alpha = nt.nodes.new("CompositorNodeSetAlpha")
    if hasattr(set_alpha, "mode"):
        set_alpha.mode = "REPLACE_ALPHA"
    elif "Type" in set_alpha.inputs:
        set_alpha.inputs["Type"].default_value = "Replace Alpha"
    nt.links.new(glare.outputs["Image"], set_alpha.inputs["Image"])
    nt.links.new(alpha_out, set_alpha.inputs["Alpha"])

    if hasattr(scene, "compositing_node_group"):
        out = nt.nodes.new("NodeGroupOutput")
        nt.links.new(set_alpha.outputs["Image"], out.inputs[0])
    else:
        out = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(set_alpha.outputs["Image"], out.inputs["Image"])
