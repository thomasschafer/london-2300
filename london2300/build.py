"""Top-level scene assembly for London 2300."""

from __future__ import annotations

from dataclasses import dataclass

import bpy

from . import humans
from .buildings import build_context_buildings
from .camera import WalkingTrajectory, build_walking_trajectory, create_walking_camera
from .config import CLIP_DURATION, FPS, RES_X, RES_Y
from .crowd import StreetLife, build_crowd_and_vehicles
from .foliage import build_foliage
from .geo import OsmData, load_osm_data
from .landmarks import build_landmarks
from .lighting import setup_daylight
from .materials import MaterialPalette, build_materials
from .scene_utils import reset_scene
from .street_furniture import build_street_furniture
from .streets import build_streets


@dataclass
class SceneState:
    scene: bpy.types.Scene
    camera: bpy.types.Object
    trajectory: WalkingTrajectory
    osm: OsmData
    materials: MaterialPalette
    street_life: StreetLife


def build_scene(
    samples: int = 64,
    scale: int = 100,
    gpu_mode: str = "AUTO",
    motion_blur: bool = True,
    res_x: int = RES_X,
    res_y: int = RES_Y,
    fps: int = FPS,
    duration: float = CLIP_DURATION,
) -> SceneState:
    """Build the full Bank junction + Poultry scene (architecture + 2300 street layer)
    and return a ready-to-render SceneState."""
    scene = reset_scene(
        res_x=res_x,
        res_y=res_y,
        fps=fps,
        samples=samples,
        scale=scale,
        gpu_mode=gpu_mode,
        motion_blur=motion_blur,
    )
    humans.reset_library()

    osm = load_osm_data()
    mats = build_materials()
    setup_daylight(scene)

    excluded_ids, landmark_polys = build_landmarks(osm, mats)
    _, walbrook_line = build_streets(osm, mats, landmark_footprints=landmark_polys)
    build_context_buildings(osm, mats, exclude_ids=excluded_ids, exclude_footprints=landmark_polys)

    # Chunk 3 street layer: urban forest, rain gardens, Poultry shade sails, station entrances,
    # street furniture, micro-details, summer crowd, bicycles, cargo bikes, and delivery robots
    build_foliage(mats, walbrook_line=walbrook_line)
    _, _, seating_spots = build_street_furniture(mats)
    _, street_life = build_crowd_and_vehicles(mats, seating_spots=seating_spots)

    cam_obj = create_walking_camera(scene)
    traj = build_walking_trajectory(duration=duration)

    scene.frame_start = 0
    scene.frame_end = int(round(duration * fps))

    return SceneState(
        scene=scene,
        camera=cam_obj,
        trajectory=traj,
        osm=osm,
        materials=mats,
        street_life=street_life,
    )
