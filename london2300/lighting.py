"""June morning daylight (Nishita physical sky) and lightweight aerial haze."""

from __future__ import annotations

import math

import bpy

from .config import SUN_AZIMUTH_DEG, SUN_ELEVATION_DEG


def setup_daylight(
    scene: bpy.types.Scene,
    sun_elevation_deg: float = SUN_ELEVATION_DEG,
    sun_azimuth_deg: float = SUN_AZIMUTH_DEG,
    haze_strength: float = 0.36,
) -> bpy.types.World:
    """Configure a warm, slightly hazy June morning (~10:30 BST) sky and aerial haze.

    Coordinate convention: +X = East, +Y = North, +Z = Up.
    In Blender's physical Sky Texture, sun_rotation=0 places the sun at +Y (North)
    and positive rotation turns clockwise from North (E=90, S=180, W=270).
    """
    world = bpy.data.worlds.new("London2300Sky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.36

    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except TypeError:
        sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(1.0)  # slightly softened summer morning sun
    sky.sun_intensity = 0.78
    sky.sun_elevation = math.radians(sun_elevation_deg)
    sky.sun_rotation = math.radians(sun_azimuth_deg)
    sky.altitude = 15.0  # Bank sits ~15m above sea level
    sky.air_density = 1.25
    if hasattr(sky, "aerosol_density"):
        sky.aerosol_density = 2.0  # warm London summer haze (Blender 5.0+)
    elif hasattr(sky, "dust_density"):
        sky.dust_density = 2.0
    sky.ozone_density = 1.35

    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Configure Mist pass for distance aerial perspective (zero volume-render cost)
    world.mist_settings.use_mist = True
    world.mist_settings.start = 50.0
    world.mist_settings.depth = 580.0
    world.mist_settings.falloff = "LINEAR"

    _setup_compositor_haze(scene, haze_strength=haze_strength)
    return world


def _setup_compositor_haze(scene: bpy.types.Scene, haze_strength: float = 0.28) -> None:
    """Blend subtle warm summer morning aerial haze using the Cycles Mist pass."""
    # Blender 5.0 uses scene.compositing_node_group (or legacy scene.use_nodes / scene.node_tree).
    # Handle both cleanly so it works across Blender 4.x and 5.x.
    nt = None
    if hasattr(scene, "compositing_node_group"):
        if scene.compositing_node_group is None:
            ng = bpy.data.node_groups.new("London2300Comp", "CompositorNodeTree")
            scene.compositing_node_group = ng
        nt = scene.compositing_node_group
        nt.nodes.clear()
        # Ensure output socket exists on Blender 5 compositor node group
        if hasattr(nt, "interface"):
            has_out = any(item.in_out == "OUTPUT" for item in nt.interface.items_tree)
            if not has_out:
                nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    else:
        scene.use_nodes = True
        nt = scene.node_tree
        nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    haze_mul = nt.nodes.new("ShaderNodeMath")
    haze_mul.operation = "MULTIPLY"
    haze_mul.inputs[1].default_value = haze_strength

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    # Warm hazy summer sky colour in linear space
    mix.inputs["B"].default_value = (0.52, 0.62, 0.76, 1.0)

    nt.links.new(rl.outputs["Mist"], haze_mul.inputs[0])
    nt.links.new(haze_mul.outputs["Value"], mix.inputs["Factor"])
    nt.links.new(rl.outputs["Image"], mix.inputs["A"])

    if hasattr(scene, "compositing_node_group"):
        out = nt.nodes.new("NodeGroupOutput")
        nt.links.new(mix.outputs["Result"], out.inputs[0])
    else:
        out = nt.nodes.new("CompositorNodeComposite")
        nt.links.new(mix.outputs["Result"], out.inputs["Image"])
