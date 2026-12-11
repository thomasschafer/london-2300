"""Top-level scene assembly for London 2300."""

from __future__ import annotations

from dataclasses import dataclass

import bpy

from . import humans
from .air_traffic import AirTrafficState, build_air_traffic
from .buildings import build_context_buildings
from .camera import WalkingTrajectory, build_walking_trajectory, create_walking_camera
from .config import CLIP_DURATION, CLIP_DURATIONS, DEFAULT_CLIP, FPS, RES_X, RES_Y
from .crowd import StreetLife, build_crowd_and_vehicles
from .foliage import build_foliage
from .geo import OsmData, load_osm_data
from .landmarks import build_landmarks
from .lighting import setup_daylight
from .materials import MaterialPalette, build_materials
from .scene_utils import reset_scene
from .street_furniture import build_street_furniture
from .streets import build_streets
from .vertical_city import VerticalCityState, build_vertical_city
from .wildlife import WildlifeState, build_wildlife


@dataclass
class SceneState:
    scene: bpy.types.Scene
    camera: bpy.types.Object
    trajectory: WalkingTrajectory
    osm: OsmData
    materials: MaterialPalette
    street_life: StreetLife
    vertical_city: VerticalCityState | None = None
    air_traffic: AirTrafficState | None = None
    wildlife: WildlifeState | None = None
    clip: str = DEFAULT_CLIP


def build_scene(
    samples: int = 64,
    scale: int = 100,
    gpu_mode: str = "AUTO",
    motion_blur: bool = True,
    res_x: int = RES_X,
    res_y: int = RES_Y,
    fps: int = FPS,
    duration: float | None = None,
    clip: str = DEFAULT_CLIP,
) -> SceneState:
    """Build the London 2300 scene scoped to `clip` ('A', 'B', or 'C') and return a ready-to-render SceneState."""
    clip_u = clip.upper()
    if clip_u not in CLIP_DURATIONS:
        raise ValueError(f"Unknown clip '{clip}' (expected one of {sorted(CLIP_DURATIONS)})")
    if duration is None:
        duration = CLIP_DURATIONS[clip_u]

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

    osm = load_osm_data(include_west=(clip_u != "A"))
    mats = build_materials()
    setup_daylight(scene)

    excluded_ids, landmark_polys = build_landmarks(osm, mats, clip=clip_u)
    _, walbrook_line, walbrook_seating = build_streets(osm, mats, landmark_footprints=landmark_polys, clip=clip_u)
    build_context_buildings(osm, mats, exclude_ids=excluded_ids, exclude_footprints=landmark_polys, clip=clip_u)
    vertical_city = build_vertical_city(mats, clip=clip_u)

    build_foliage(mats, walbrook_line=walbrook_line, clip=clip_u)
    _, _, seating_spots = build_street_furniture(mats, clip=clip_u)
    _, street_life = build_crowd_and_vehicles(
        mats, seating_spots=seating_spots, walbrook_seating=walbrook_seating, clip=clip_u,
    )
    air_traffic = build_air_traffic(mats, vertical_city, clip=clip_u)
    wildlife = build_wildlife(clip=clip_u)

    cam_obj = create_walking_camera(scene)
    traj = build_walking_trajectory(duration=duration, clip=clip_u)

    scene.frame_start = 0
    scene.frame_end = int(round(duration * fps))

    return SceneState(
        scene=scene,
        camera=cam_obj,
        trajectory=traj,
        osm=osm,
        materials=mats,
        street_life=street_life,
        vertical_city=vertical_city,
        air_traffic=air_traffic,
        wildlife=wildlife,
        clip=clip_u,
    )
