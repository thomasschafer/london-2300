"""Warm hazy June morning daylight: CC0 partly-cloudy sky HDRI + matched SE sun + aerial perspective haze."""

from __future__ import annotations

import math

import bpy
import numpy as np

from .config import SUN_AZIMUTH_DEG, SUN_ELEVATION_DEG
from .materials import polyhaven_hdri_path

SKY_HDRI_ASSET = "kloofendal_48d_partly_cloudy_puresky"


def _find_hdri_sun_azimuth_rad(img: bpy.types.Image) -> float:
    """Locate the sun peak longitude in an equirectangular HDRI so we can rotate it to match our SE sun."""
    w, h = img.size[0], img.size[1]
    if w == 0 or h == 0:
        return 0.0
    # Sample upper hemisphere only (sky dome)
    px = np.array(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
    upper = px[h // 2 :, :, :3]
    lum = 0.2126 * upper[:, :, 0] + 0.7152 * upper[:, :, 1] + 0.0722 * upper[:, :, 2]
    _, max_x = np.unravel_index(int(np.argmax(lum)), lum.shape)
    # In Blender equirectangular Environment Texture:
    # u in [0, 1] maps azimuth phi = (u - 0.5) * 2*pi around Z (u=0.5 -> +X, u=0.75 -> +Y).
    u = (max_x + 0.5) / float(w)
    return (u - 0.5) * 2.0 * math.pi


def setup_daylight(
    scene: bpy.types.Scene,
    sun_elevation_deg: float = SUN_ELEVATION_DEG,
    sun_azimuth_deg: float = SUN_AZIMUTH_DEG,
    haze_strength: float = 0.80,
) -> bpy.types.World:
    """Configure physically grounded hazy June morning London daylight: ONE unified pale, hazy
    partly-cloudy sky dome driving both camera sky and cool open-shade illumination (no extra
    ambient fill), paired with a crisp warm 5300 K Cycles SUN lamp giving 4.5-7.5:1 sunlit-to-shade
    contrast, and consistent Beer-Lambert summer-morning aerial perspective."""
    hdri_path = polyhaven_hdri_path(SKY_HDRI_ASSET, res="2k")
    img = bpy.data.images.load(hdri_path, check_existing=True)

    # Align the HDRI's photographed sun azimuth to our desired SE compass azimuth (CW from +Y North)
    target_phi = math.pi * 0.5 - math.radians(sun_azimuth_deg)
    hdri_sun_phi = _find_hdri_sun_azimuth_rad(img)
    rot_z = hdri_sun_phi - target_phi

    world = bpy.data.worlds.new("London2300Sky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])

    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])

    # Pale, luminous, hazy London June morning sky (soft azure-white all the way up to 35-50 deg pitch,
    # never deep Alpine cobalt!)
    hue = nt.nodes.new("ShaderNodeHueSaturation")
    hue.inputs["Saturation"].default_value = 0.56
    hue.inputs["Value"].default_value = 1.62
    nt.links.new(env.outputs["Color"], hue.inputs["Color"])

    # Gentle cool-airy sky balance (keeps open shade cool without oversaturating upper sky blue)
    cool_tint = nt.nodes.new("ShaderNodeMix")
    cool_tint.data_type = "RGBA"
    cool_tint.blend_type = "MULTIPLY"
    cool_tint.inputs["Factor"].default_value = 1.0
    cool_tint.inputs["B"].default_value = (0.96, 1.03, 1.09, 1.0)
    nt.links.new(hue.outputs["Color"], cool_tint.inputs["A"])

    # Broad hazy June morning Mie/Rayleigh atmospheric veil grading smoothly from z=0 (0.58)
    # up to z=0.85 (0.20) so both eye-level horizons and 35-deg tower look-ups feel genuinely hazy!
    sep_sky = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep_sky.inputs["Vector"])
    horiz_fac = nt.nodes.new("ShaderNodeMapRange")
    horiz_fac.interpolation_type = "SMOOTHSTEP"
    horiz_fac.clamp = True
    horiz_fac.inputs["From Min"].default_value = 0.0
    horiz_fac.inputs["From Max"].default_value = 0.85
    horiz_fac.inputs["To Min"].default_value = 0.58
    horiz_fac.inputs["To Max"].default_value = 0.20
    nt.links.new(sep_sky.outputs["Z"], horiz_fac.inputs["Value"])

    sky_col = nt.nodes.new("ShaderNodeMix")
    sky_col.data_type = "RGBA"
    sky_col.inputs["B"].default_value = (1.10, 1.16, 1.24, 1.0)
    nt.links.new(horiz_fac.outputs["Result"], sky_col.inputs["Factor"])
    nt.links.new(cool_tint.outputs["Result"], sky_col.inputs["A"])

    # Single unified sky radiance for BOTH camera rays and diffuse/glossy illumination:
    # calibrated so open-shade fill stays deep and crisp relative to the warm sun.
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.08
    nt.links.new(sky_col.outputs["Result"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Real June morning sun: warm 5300 K directional beam, realistic 0.68 deg solar disc for crisp
    # architectural shadows with subtle hazy-morning penumbra, delivering ~5:1 sunlit-to-shade contrast.
    az_r = math.radians(sun_azimuth_deg)
    el_r = math.radians(sun_elevation_deg)
    sun_dir_from = (
        math.sin(az_r) * math.cos(el_r),
        math.cos(az_r) * math.cos(el_r),
        math.sin(el_r),
    )
    from mathutils import Vector

    sun_data = bpy.data.lights.new("JuneMorningSun", "SUN")
    sun_data.energy = 16.4
    sun_data.color = (1.0, 0.90, 0.74)  # warm 5300 K summer morning sunlight vs cool sky shade
    sun_data.angle = math.radians(0.68)  # crisp sun disc slightly softened by summer morning air
    sun_obj = bpy.data.objects.new("JuneMorningSun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (-Vector(sun_dir_from)).to_track_quat("-Z", "Y").to_euler()

    # Exposure calibrated for linear HDR handoff (or AgX preview); postprocess.py handles camera AE & tone curve
    scene.view_settings.exposure = -1.10

    # Consistent hazy June morning aerial perspective across 42 m..2,842 m:
    # foreground (<42 m) stays crisp; Rank 1 (~750 m) retains ~68% contrast; Rank 2 (~1.35 km) ~42%;
    # Rank 3 (2.1-2.7 km) softens to ~14-20% contrast, nearly merging into the pale summer sky.
    world.mist_settings.use_mist = True
    world.mist_settings.start = 42.0
    world.mist_settings.depth = 2800.0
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
    #   Cycles outputs Mist = (1 - A) * 1.0 + A * m_geo  and  Image = A * C_geo.
    #   Therefore:
    #     m_geo        = clamp((Mist - (1 - A)) / max(A, 1e-4), 0, 1)
    #     h_geo        = max_haze * (1 - exp(-k * m_geo))
    #     h_premult    = A * h_geo
    #     C_haze       = mix(warm_horizon_radiance, Environment, 0.35)
    #     geo_hazed    = Image * (1 - h_geo) + h_premult * C_haze
    #     final        = geo_hazed + (1 - A) * Environment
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

    # Beer-Lambert optical depth with mild boundary-layer horizon weighting:
    #   tau = 1.25 * m + 1.90 * m^2  (over mist_start=42 m, mist_depth=2800 m)
    #   Rank 1 (~750 m) -> ~67% contrast; Rank 2 (~1.35 km) -> ~42%; Rank 3 (2.1-2.7 km) -> ~14-20%,
    #   nearly merging with the hazy summer sky behind each rank.
    m_sq = nt.nodes.new("ShaderNodeMath")
    m_sq.operation = "MULTIPLY"
    nt.links.new(mist_geo.outputs["Value"], m_sq.inputs[0])
    nt.links.new(mist_geo.outputs["Value"], m_sq.inputs[1])

    tau_lin = nt.nodes.new("ShaderNodeMath")
    tau_lin.operation = "MULTIPLY"
    tau_lin.inputs[1].default_value = 1.25
    nt.links.new(mist_geo.outputs["Value"], tau_lin.inputs[0])

    tau_quad = nt.nodes.new("ShaderNodeMath")
    tau_quad.operation = "MULTIPLY"
    tau_quad.inputs[1].default_value = 1.90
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

    # Cap asymptotic haze at 0.92 so the farthest 2.5-3 km horizon spires nearly merge with the sky
    max_haze = min(0.92, max(0.92, haze_strength))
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

    # Inscatter radiance: luminous pale June morning haze blended 68% with local sky Environment
    # so farthest ranks merge seamlessly into the actual sky behind them
    haze_sky_blend = nt.nodes.new("ShaderNodeMix")
    haze_sky_blend.data_type = "RGBA"
    haze_sky_blend.inputs["Factor"].default_value = 0.68
    haze_sky_blend.inputs["A"].default_value = (1.06, 1.13, 1.20, 1.0)
    nt.links.new(env_out, haze_sky_blend.inputs["B"])

    # Term 2: h_premult * C_haze
    haze_col = nt.nodes.new("ShaderNodeMix")
    haze_col.data_type = "RGBA"
    haze_col.blend_type = "MULTIPLY"
    haze_col.inputs["Factor"].default_value = 1.0
    nt.links.new(haze_sky_blend.outputs["Result"], haze_col.inputs["A"])
    nt.links.new(h_premult.outputs["Value"], haze_col.inputs["B"])

    # Premultiplied hazed geometry: Term 1 + Term 2
    geo_hazed = nt.nodes.new("ShaderNodeMix")
    geo_hazed.data_type = "RGBA"
    geo_hazed.blend_type = "ADD"
    geo_hazed.inputs["Factor"].default_value = 1.0
    nt.links.new(geo_atten.outputs["Result"], geo_hazed.inputs["A"])
    nt.links.new(haze_col.outputs["Result"], geo_hazed.inputs["B"])

    # Term 3: (1 - A) * Environment (exact anti-aliased sky background!)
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
        glare.inputs["Threshold"].default_value = 1.65
        glare.inputs["Clamp"].default_value = True
        glare.inputs["Maximum"].default_value = 4.0
        glare.inputs["Strength"].default_value = 0.11
        glare.inputs["Size"].default_value = 0.65
    else:
        glare.glare_type = "FOG_GLOW"
        glare.quality = "MEDIUM"
        glare.threshold = 1.65
        glare.mix = -0.88
        glare.size = 7

    nt.links.new(comp_rgb.outputs["Result"], glare.inputs["Image"])

    if hasattr(scene, "compositing_node_group"):
        out = nt.nodes.new("NodeGroupOutput")
        nt.links.new(glare.outputs["Image"], out.inputs[0])
    else:
        out = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(glare.outputs["Image"], out.inputs["Image"])
