"""London 2300 Air Traffic: organised high-altitude streams (400 - 800 m) of sleek electric air
taxis and cargo gliders following the Thames and the old City roads, active approaches/landings at
slender cantilevered tower ports, and tiny compact horticultural drones hugging tower sky forests.

No flat 'saucer' discs; all meshes are lightweight shared instances animated deterministically per
frame with unwrapped Euler motion blur.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Euler, Vector

from .materials import MaterialPalette
from .scene_utils import get_collection, link_obj
from .vertical_city import DockingPort, SkyGardenAnchor, VerticalCityState


# ---------------------------------------------------------------------------
# Instanced Sleek Aerospace & Compact Horticultural Drone Meshes (+Y forward)
# ---------------------------------------------------------------------------

def _bm_box(bm, sx, sy, sz, cx, cy, cz, rot_x=0.0, rot_y=0.0, rot_z=0.0, mat_idx=0):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    cry, sry = math.cos(rot_y), math.sin(rot_y)
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    faces = set()
    for v in ret["verts"]:
        lx, ly, lz = v.co.x * sx, v.co.y * sy, v.co.z * sz
        if rot_x != 0.0:
            ly, lz = ly * crx - lz * srx, ly * srx + lz * crx
        if rot_y != 0.0:
            lx, lz = lx * cry + lz * sry, -lx * sry + lz * cry
        v.co.x = cx + lx * crz - ly * srz
        v.co.y = cy + lx * srz + ly * crz
        v.co.z = cz + lz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx


def _bm_ellipsoid(bm, rx, ry, rz, cx, cy, cz, subdiv=2, mat_idx=0):
    ret = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    faces = set()
    for v in ret["verts"]:
        v.co.x = cx + v.co.x * rx
        v.co.y = cy + v.co.y * ry
        v.co.z = cz + v.co.z * rz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx
        f.smooth = True


def _build_air_taxi_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Sleek 2300 electric tilt-wing air taxi (~7.6 m long x 6.0 m swept span, forward = +Y).
    Streamlined tapered pearl-white fuselage catching sunlight glints at 400-800 m, dark canopy,
    swept tandem wings with slim tilt-nacelle pods, V-tail, and tiny recognition lights."""
    bm = bmesh.new()
    # Slots: 0=hull_light, 1=canopy, 2=carbon, 3=nav_white, 4=nav_amber
    _bm_ellipsoid(bm, rx=0.92, ry=3.75, rz=0.78, cx=0.0, cy=0.0, cz=0.0, subdiv=2, mat_idx=0)
    _bm_ellipsoid(bm, rx=0.76, ry=1.95, rz=0.58, cx=0.0, cy=0.80, cz=0.34, subdiv=2, mat_idx=1)
    # Swept main & canard wings (clean aircraft silhouette, never a disc!)
    _bm_box(bm, 3.1, 0.85, 0.14, -1.65, -0.55, 0.10, rot_z=math.radians(16.0), mat_idx=0)
    _bm_box(bm, 3.1, 0.85, 0.14, 1.65, -0.55, 0.10, rot_z=math.radians(-16.0), mat_idx=0)
    _bm_box(bm, 2.0, 0.56, 0.11, -1.15, 1.90, -0.06, rot_z=math.radians(12.0), mat_idx=0)
    _bm_box(bm, 2.0, 0.56, 0.11, 1.15, 1.90, -0.06, rot_z=math.radians(-12.0), mat_idx=0)
    # Slim V-tail stabilisers
    _bm_box(bm, 0.12, 1.15, 1.25, -0.82, -3.05, 0.54, rot_y=math.radians(-28.0), mat_idx=0)
    _bm_box(bm, 0.12, 1.15, 1.25, 0.82, -3.05, 0.54, rot_y=math.radians(28.0), mat_idx=0)
    # 4 slim horizontal torpedo tilt-prop nacelles (NOT flat saucer ducts!)
    for sx, sy in ((-3.05, -0.95), (3.05, -0.95), (-2.05, 1.72), (2.05, 1.72)):
        _bm_ellipsoid(bm, 0.22, 0.72, 0.22, sx, sy, 0.08, subdiv=1, mat_idx=2)
    # Crisp tiny sun-glint nose recognition light & tail strobe
    _bm_ellipsoid(bm, 0.22, 0.22, 0.18, 0.0, 3.72, -0.08, subdiv=1, mat_idx=3)
    _bm_ellipsoid(bm, 0.16, 0.16, 0.16, 0.0, -3.55, 0.16, subdiv=1, mat_idx=4)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_AirTaxi")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.aircraft_hull_light, mats.aircraft_canopy, mats.aircraft_carbon, mats.aircraft_nav_white, mats.aircraft_nav_amber):
        mesh.materials.append(m)
    return mesh


def _build_cargo_drone_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Heavy autonomous electric fixed-wing cargo VTOL (~6.8 m long x 5.6 m span, forward = +Y).
    Twin-boom carbon airframe with high wing and underslung freight container."""
    bm = bmesh.new()
    # Slots: 0=hull_cargo, 1=carbon, 2=nav_white, 3=nav_amber
    _bm_box(bm, 1.15, 4.8, 0.58, 0.0, 0.1, 0.82, mat_idx=0)
    _bm_box(bm, 5.5, 0.88, 0.16, 0.0, 0.05, 1.02, mat_idx=0)
    for sx in (-2.15, 2.15):
        _bm_box(bm, 0.22, 5.4, 0.22, sx, -0.1, 0.92, mat_idx=1)
        _bm_box(bm, 0.12, 0.95, 0.88, sx, -2.55, 1.28, mat_idx=0)
    _bm_box(bm, 4.4, 0.58, 0.12, 0.0, -2.55, 1.62, mat_idx=0)
    # Underslung standardised container pod
    _bm_box(bm, 1.50, 3.35, 1.18, 0.0, 0.0, -0.12, mat_idx=1)
    _bm_ellipsoid(bm, 0.18, 0.18, 0.16, 0.0, 2.52, 0.80, subdiv=1, mat_idx=2)
    _bm_ellipsoid(bm, 0.15, 0.15, 0.15, 0.0, -2.50, 1.66, subdiv=1, mat_idx=3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_CargoDrone")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.aircraft_hull_cargo, mats.aircraft_carbon, mats.aircraft_nav_white, mats.aircraft_nav_amber):
        mesh.materials.append(m)
    return mesh


def _build_garden_drone_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Tiny compact articulated 4-arm horticultural drone (~1.05 m span, NO flat saucer disc!).
    Designed to hover tightly around tower sky-forest canopies."""
    bm = bmesh.new()
    # Slots: 0=hull_garden, 1=carbon, 2=nav_amber
    _bm_ellipsoid(bm, 0.28, 0.36, 0.22, 0.0, 0.0, 0.05, subdiv=1, mat_idx=0)
    # 4 slim diagonal carbon arms + compact rotor hubs
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            ang = math.atan2(sy, sx)
            _bm_box(bm, 0.52, 0.055, 0.055, sx * 0.24, sy * 0.24, 0.08, rot_z=ang, mat_idx=1)
            _bm_ellipsoid(bm, 0.09, 0.09, 0.06, sx * 0.44, sy * 0.44, 0.11, subdiv=1, mat_idx=1)
    # Underslung micro-pruning / misting gimbal
    _bm_box(bm, 0.18, 0.28, 0.26, 0.0, 0.08, -0.20, mat_idx=1)
    _bm_ellipsoid(bm, 0.07, 0.07, 0.07, 0.0, 0.0, 0.26, subdiv=1, mat_idx=2)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_GardenDrone")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.aircraft_hull_garden, mats.aircraft_carbon, mats.aircraft_nav_amber):
        mesh.materials.append(m)
    return mesh


# ---------------------------------------------------------------------------
# Flight Path Models
# ---------------------------------------------------------------------------

def _smoothstep(a: float, b: float, x: float) -> float:
    u = max(0.0, min(1.0, (x - a) / max(b - a, 1e-6)))
    return u * u * (3.0 - 2.0 * u)


@dataclass
class CorridorFlight:
    """Steady high-altitude craft flying along an organised 400-800 m sky stream."""
    obj: bpy.types.Object
    p0: Vector
    p1: Vector
    speed: float
    phase0: float
    sway_amp: float = 0.0
    sway_freq: float = 0.0

    def sample(self, t: float) -> tuple[Vector, float, float, float]:
        d = self.p1 - self.p0
        length = max(d.length, 1.0)
        u = (self.phase0 + (self.speed * t) / length) % 1.0
        pos = self.p0 + d * u
        if self.sway_amp > 0.0:
            pos = pos + Vector((0.0, 0.0, self.sway_amp * math.sin(2.0 * math.pi * self.sway_freq * t + self.phase0 * 6.28)))
        yaw = math.atan2(-d.x, d.y)
        pitch = math.atan2(d.z, math.hypot(d.x, d.y))
        return pos, yaw, pitch, 0.0


@dataclass
class DockingFlight:
    """Controlled eVTOL final approach and touchdown at a slender cantilevered tower port."""
    obj: bpy.types.Object
    port: DockingPort
    cycle_dur: float
    phase_offset: float
    is_departure: bool = False
    approach_dist: float = 280.0
    approach_dz: float = 65.0

    def sample(self, t: float) -> tuple[Vector, float, float, float]:
        u = ((t + self.phase_offset) % self.cycle_dur) / self.cycle_dur
        if self.is_departure:
            u = 1.0 - u
        ox = math.sin(self.port.outward_yaw)
        oy = math.cos(self.port.outward_yaw)
        in_dx, in_dy = (-ox, -oy) if not self.is_departure else (ox, oy)
        yaw = math.atan2(-in_dx, in_dy)

        if u < 0.65:
            w = 1.0 - _smoothstep(0.0, 0.65, u)
            horiz = self.approach_dist * (w ** 1.35)
            dz = 9.0 + self.approach_dz * (w ** 1.15)
            lat = 18.0 * math.sin(math.pi * w) * w
            px = self.port.x + ox * horiz - oy * lat
            py = self.port.y + oy * horiz + ox * lat
            pz = self.port.z + dz
            pitch = math.radians(4.0 * math.sin(math.pi * w)) if not self.is_departure else math.radians(-4.5 * math.sin(math.pi * w))
            roll = math.radians(5.0 * w * (1.0 - w))
        elif u < 0.86:
            w = _smoothstep(0.65, 0.86, u)
            px, py = self.port.x, self.port.y
            pz = self.port.z + 9.0 * (1.0 - w) + 0.9
            pitch, roll = 0.0, 0.0
        else:
            px, py, pz = self.port.x, self.port.y, self.port.z + 0.9
            pitch, roll = 0.0, 0.0
        return Vector((px, py, pz)), yaw, pitch, roll


@dataclass
class GardenDroneFlight:
    """Tiny horticultural drone hugging the canopy rim of a tower sky forest."""
    obj: bpy.types.Object
    anchor: SkyGardenAnchor
    omega: float
    phase0: float
    z_amp: float
    r_frac: float = 0.68

    def sample(self, t: float) -> tuple[Vector, float, float, float]:
        a = self.phase0 + self.omega * t
        r = self.anchor.radius * self.r_frac
        px = self.anchor.x + r * math.cos(a)
        py = self.anchor.y + r * math.sin(a)
        pz = self.anchor.z + self.z_amp * math.sin(2.0 * a + 0.7)
        vx = -r * self.omega * math.sin(a)
        vy = r * self.omega * math.cos(a)
        yaw = math.atan2(-vx, vy)
        return Vector((px, py, pz)), yaw, math.radians(-2.5), 0.0


@dataclass
class AirTrafficState:
    collection: bpy.types.Collection
    corridor_flights: list[CorridorFlight] = field(default_factory=list)
    docking_flights: list[DockingFlight] = field(default_factory=list)
    garden_drones: list[GardenDroneFlight] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Builder & Deterministic Per-Frame Animator
# ---------------------------------------------------------------------------

def build_air_traffic(
    mats: MaterialPalette,
    vc_state: VerticalCityState,
    clip: str = "A",
) -> AirTrafficState:
    """Populate 3 organised high-altitude sky streams at 400 - 800 m along the old roads &
    Thames corridor, active approaches to slender tower ports, and tiny garden drones hugging
    the tower forests."""
    coll = get_collection("AirTraffic2300")
    state = AirTrafficState(collection=coll)
    clip_u = clip.upper()
    rng = random.Random(230111)

    taxi_mesh = _build_air_taxi_mesh(mats)
    cargo_mesh = _build_cargo_drone_mesh(mats)
    garden_mesh = _build_garden_drone_mesh(mats)

    # 3 Organised High-Altitude Sky Streams (400 - 800 m — tiny glinting craft in crisp orderly lines!)
    # Each stream: (name, p0, p1, n_aircraft, speed_m_s, cargo_frac)
    corridors = [
        # STREAM 1: Old Road E-W Corridor (Cheapside -> Threadneedle -> Bishopsgate) at 435 m & 515 m
        ("Stream_OldRoad_EB", Vector((-1550.0, 390.0, 435.0)), Vector((1450.0, 140.0, 450.0)), 9, 34.0, 0.25),
        ("Stream_OldRoad_WB", Vector((1450.0, 220.0, 515.0)), Vector((-1550.0, 470.0, 530.0)), 8, 36.0, 0.30),

        # STREAM 2: Bishopsgate / Moorgate N-S Arterial Corridor at 595 m & 670 m (glides through Eastern range!)
        ("Stream_Bishopsgate_NB", Vector((520.0, -550.0, 595.0)), Vector((660.0, 1450.0, 615.0)), 8, 36.0, 0.30),
        ("Stream_Bishopsgate_SB", Vector((580.0, 1480.0, 670.0)), Vector((440.0, -520.0, 650.0)), 7, 38.0, 0.25),

        # STREAM 3: High River Thames / City Express Corridor at 735 m & 785 m (distant glinting high stream!)
        ("Stream_ThamesHigh_EB", Vector((-1650.0, 180.0, 735.0)), Vector((1850.0, -140.0, 755.0)), 7, 42.0, 0.20),
        ("Stream_ThamesHigh_WB", Vector((1850.0, 620.0, 785.0)), Vector((-1650.0, 820.0, 770.0)), 6, 44.0, 0.20),
    ]

    for lname, p0, p1, count, spd, cargo_frac in corridors:
        for i in range(count):
            is_cargo = rng.random() < cargo_frac
            mesh = cargo_mesh if is_cargo else taxi_mesh
            obj = bpy.data.objects.new(f"Air_{lname}_{i}", mesh)
            sc = rng.uniform(0.95, 1.15)
            obj.scale = (sc, sc, sc)
            link_obj(obj, coll)
            # Clean orderly line-astern spacing along each stream (only slight realistic separation jitter)
            phase = ((i + 0.14 * rng.random()) / float(count)) % 1.0
            state.corridor_flights.append(
                CorridorFlight(
                    obj=obj,
                    p0=p0,
                    p1=p1,
                    speed=spd * rng.uniform(0.96, 1.04),
                    phase0=phase,
                    sway_amp=rng.uniform(0.4, 1.1),
                    sway_freq=rng.uniform(0.04, 0.08),
                )
            )

    # 2. Active approaches & touchdowns at the slender cantilevered tower ports!
    # Synchronise hero port phase so an air taxi is cleanly on final approach during each clip's look-up!
    hero_lookup_sec = {"A": 7.9, "B": 19.4, "C": 8.8}.get(clip_u, 7.9)
    focus_xy = {"A": (0.0, 0.0), "B": (-310.0, 76.0), "C": (-575.0, 108.0)}.get(clip_u, (0.0, 0.0))
    ports_sorted = sorted(vc_state.docking_ports, key=lambda p: math.hypot(p.x - focus_xy[0], p.y - focus_xy[1]))

    for pi, port in enumerate(ports_sorted[:6]):
        mesh = taxi_mesh if pi < 4 else cargo_mesh
        obj = bpy.data.objects.new(f"Air_Dock_{port.name}", mesh)
        link_obj(obj, coll)
        cycle_dur = 30.0
        # For the closest two visible tower ports, set phase so u ~ 0.48..0.58 (active visible final approach!)
        # right at `hero_lookup_sec`!
        if pi == 0:
            phase_off = (0.52 * cycle_dur - hero_lookup_sec) % cycle_dur
            is_dep = False
        elif pi == 1:
            phase_off = (0.60 * cycle_dur - hero_lookup_sec) % cycle_dur
            is_dep = False
        else:
            phase_off = (pi * 6.5 + 4.0) % cycle_dur
            is_dep = (pi % 2 == 1)
        state.docking_flights.append(
            DockingFlight(
                obj=obj,
                port=port,
                cycle_dur=cycle_dur,
                phase_offset=phase_off,
                is_departure=is_dep,
                approach_dist=rng.uniform(220.0, 310.0),
                approach_dz=rng.uniform(48.0, 72.0),
            )
        )

    # 3. Tiny compact horticultural drones hugging the nearest tower sky forests (never floating out in mid-air!)
    gardens_sorted = sorted(vc_state.sky_gardens, key=lambda g: math.hypot(g.x - focus_xy[0], g.y - focus_xy[1]))
    for gi, anchor in enumerate(gardens_sorted[:8]):
        obj = bpy.data.objects.new(f"GardenDrone_{gi}", garden_mesh)
        sc = rng.uniform(0.92, 1.12)
        obj.scale = (sc, sc, sc)
        link_obj(obj, coll)
        state.garden_drones.append(
            GardenDroneFlight(
                obj=obj,
                anchor=anchor,
                omega=rng.uniform(0.035, 0.065) * (1.0 if (gi % 2 == 0) else -1.0),
                phase0=rng.uniform(0.0, 2.0 * math.pi),
                z_amp=rng.uniform(1.8, 3.8),
                r_frac=rng.uniform(0.58, 0.74),
            )
        )

    animate_air_traffic(state, bpy.context.scene, frame=0, fps=30, motion_blur=False)
    print(
        f"Built 2300 air traffic (clip {clip_u}): {len(state.corridor_flights)} high-stream flights (435-785 m), "
        f"{len(state.docking_flights)} tower-port landings, {len(state.garden_drones)} close-canopy garden drones",
        flush=True,
    )
    return state


def _keyframe_aircraft(
    obj: bpy.types.Object,
    sampler,
    frame: int,
    fps: int,
    df_list: tuple[int, ...],
    motion_blur: bool,
) -> None:
    if motion_blur and obj.animation_data:
        obj.animation_data_clear()
    prev_euler = None
    for df in df_list:
        f = frame + df
        t = max(0.0, f / float(fps))
        pos, yaw, pitch, roll = sampler(t)
        eul = Euler((pitch, roll, yaw), "XYZ")
        if prev_euler is not None:
            eul = eul.to_matrix().to_euler("XYZ", prev_euler)
        prev_euler = eul
        obj.location = pos
        obj.rotation_euler = eul
        if motion_blur:
            obj.keyframe_insert(data_path="location", frame=f)
            obj.keyframe_insert(data_path="rotation_euler", frame=f)


def animate_air_traffic(
    air_state: AirTrafficState | None,
    scene: bpy.types.Scene,
    frame: int,
    fps: int = 30,
    motion_blur: bool = True,
) -> None:
    """Deterministically pose all high-stream craft, tower-port landings, and garden drones at `frame`."""
    if air_state is None:
        return
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)
    for cf in air_state.corridor_flights:
        _keyframe_aircraft(cf.obj, cf.sample, frame, fps, df_list, motion_blur)
    for df_obj in air_state.docking_flights:
        _keyframe_aircraft(df_obj.obj, df_obj.sample, frame, fps, df_list, motion_blur)
    for gd in air_state.garden_drones:
        _keyframe_aircraft(gd.obj, gd.sample, frame, fps, df_list, motion_blur)
