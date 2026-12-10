"""London 2300 Air Traffic: quiet electric air taxis (eVTOLs) and cargo drones flying in organised
high corridors above the heritage core (165 - 430 m), approaching and docking at cantilevered tower
vertiports, and compact horticultural drones tending elevated tower gardens and sky-bridge parks.

All meshes are shared instances (~180-280 tris each) and deterministically animated per frame with
unwrapped Euler motion blur for headless multi-worker and Runpod rendering.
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
# Instanced Aerospace & Horticultural Drone Meshes (faces +Y forward)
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


def _bm_duct(bm, cx, cy, cz, radius, height, mat_idx=0):
    """Shrouded quiet ducted-fan nacelle."""
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=radius, radius2=radius * 0.92, depth=height)
    faces = set()
    for v in ret["verts"]:
        v.co.x += cx
        v.co.y += cy
        v.co.z += cz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx
        f.smooth = True


def _build_air_taxi_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Sleek 2300 electric VTOL air taxi (~8.0 m long x 6.4 m wingspan, forward = +Y).
    Matte pearl-white aerospace composite fuselage, tinted canopy, tandem wings, 4 shrouded fans,
    tiny warm-white landing/recognition nose light + subtle amber tail strobe."""
    bm = bmesh.new()
    # Slots: 0=hull_light, 1=canopy, 2=carbon, 3=nav_white, 4=nav_amber
    # Streamlined fuselage body
    _bm_ellipsoid(bm, rx=1.18, ry=3.85, rz=0.92, cx=0.0, cy=0.0, cz=0.0, subdiv=2, mat_idx=0)
    # Recessed tinted panoramic passenger canopy
    _bm_ellipsoid(bm, rx=0.98, ry=2.15, rz=0.68, cx=0.0, cy=0.85, cz=0.42, subdiv=2, mat_idx=1)
    # Swept forward & main tandem wings
    _bm_box(bm, 6.2, 1.05, 0.16, 0.0, -0.35, 0.12, mat_idx=0)
    _bm_box(bm, 4.4, 0.72, 0.13, 0.0, 2.05, -0.08, mat_idx=0)
    # Twin canted V-tail fins
    _bm_box(bm, 0.14, 1.25, 1.35, -0.95, -3.15, 0.62, rot_y=math.radians(-26.0), mat_idx=0)
    _bm_box(bm, 0.14, 1.25, 1.35, 0.95, -3.15, 0.62, rot_y=math.radians(26.0), mat_idx=0)
    # 4 quiet shrouded tilt-ducted fans mounted on wingtips
    for sx, sy in ((-3.0, -0.35), (3.0, -0.35), (-2.15, 2.05), (2.15, 2.05)):
        _bm_duct(bm, sx, sy, 0.08, radius=0.62, height=0.42, mat_idx=2)
    # Subtle warm-white nose recognition light & tiny tail anti-collision beacon
    _bm_ellipsoid(bm, 0.24, 0.24, 0.20, 0.0, 3.82, -0.10, subdiv=1, mat_idx=3)
    _bm_ellipsoid(bm, 0.18, 0.18, 0.18, 0.0, -3.65, 0.18, subdiv=1, mat_idx=4)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_AirTaxi")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.aircraft_hull_light, mats.aircraft_canopy, mats.aircraft_carbon, mats.aircraft_nav_white, mats.aircraft_nav_amber):
        mesh.materials.append(m)
    return mesh


def _build_cargo_drone_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Heavy autonomous electric cargo VTOL (~6.2 m long x 5.0 m span, forward = +Y).
    Industrial slate twin-boom frame, underslung matte charcoal cargo container, 4 shrouded rotors."""
    bm = bmesh.new()
    # Slots: 0=hull_cargo, 1=carbon, 2=nav_white, 3=nav_amber
    # Upper central avionics spine & high wing
    _bm_box(bm, 1.35, 4.6, 0.65, 0.0, 0.1, 0.85, mat_idx=0)
    _bm_box(bm, 4.9, 0.95, 0.18, 0.0, 0.0, 1.05, mat_idx=0)
    # Twin carbon rotor booms
    for sx in (-2.05, 2.05):
        _bm_box(bm, 0.24, 5.2, 0.24, sx, 0.0, 0.95, mat_idx=1)
        for sy in (-2.25, 2.25):
            _bm_duct(bm, sx, sy, 0.98, radius=0.68, height=0.38, mat_idx=1)
    # Standardized underslung freight container pod
    _bm_box(bm, 1.65, 3.45, 1.32, 0.0, 0.0, -0.15, mat_idx=1)
    # Subtle recognition lights
    _bm_ellipsoid(bm, 0.20, 0.20, 0.18, 0.0, 2.45, 0.82, subdiv=1, mat_idx=2)
    _bm_ellipsoid(bm, 0.18, 0.18, 0.18, 0.0, -2.25, 0.88, subdiv=1, mat_idx=3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_CargoDrone")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.aircraft_hull_cargo, mats.aircraft_carbon, mats.aircraft_nav_white, mats.aircraft_nav_amber):
        mesh.materials.append(m)
    return mesh


def _build_garden_drone_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Compact horticultural tower-garden tending drone (~2.2 m shroud, forward = +Y).
    Matte pale sage-cream dome, carbon annular shroud, articulated misting/pruning pod, tiny amber work pip."""
    bm = bmesh.new()
    # Slots: 0=hull_garden, 1=carbon, 2=nav_amber
    _bm_ellipsoid(bm, 0.72, 0.72, 0.42, 0.0, 0.0, 0.12, subdiv=1, mat_idx=0)
    _bm_duct(bm, 0.0, 0.0, 0.0, radius=1.12, height=0.26, mat_idx=1)
    # Underslung horticultural sensor / misting arm
    _bm_box(bm, 0.36, 0.55, 0.48, 0.0, 0.15, -0.35, mat_idx=1)
    _bm_ellipsoid(bm, 0.14, 0.14, 0.14, 0.0, 0.0, 0.55, subdiv=1, mat_idx=2)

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
    """Steady high-corridor aircraft flying along a straight/gently-curved organised sky lane."""
    obj: bpy.types.Object
    p0: Vector
    p1: Vector
    speed: float
    phase0: float  # initial normalized progress in [0, 1)
    sway_amp: float = 0.0
    sway_freq: float = 0.0

    def sample(self, t: float) -> tuple[Vector, float, float, float]:
        """Return (pos, yaw_rad_blender_z, pitch_rad, roll_rad)."""
        d = self.p1 - self.p0
        length = max(d.length, 1.0)
        u = (self.phase0 + (self.speed * t) / length) % 1.0
        pos = self.p0 + d * u
        # Gentle atmospheric micro-drift
        if self.sway_amp > 0.0:
            pos = pos + Vector((0.0, 0.0, self.sway_amp * math.sin(2.0 * math.pi * self.sway_freq * t + self.phase0 * 6.28)))
        # Mesh forward is +Y -> Blender Z rotation = atan2(-dx, dy)
        yaw = math.atan2(-d.x, d.y)
        pitch = math.atan2(d.z, math.hypot(d.x, d.y))
        return pos, yaw, pitch, 0.0


@dataclass
class DockingFlight:
    """Realistic eVTOL approach-and-touchdown (or takeoff-and-climb) at a cantilevered tower vertiport."""
    obj: bpy.types.Object
    port: DockingPort
    cycle_dur: float
    phase_offset: float
    is_departure: bool = False
    approach_dist: float = 340.0
    approach_dz: float = 55.0

    def sample(self, t: float) -> tuple[Vector, float, float, float]:
        u = ((t + self.phase_offset) % self.cycle_dur) / self.cycle_dur
        if self.is_departure:
            u = 1.0 - u
        # Outward unit vector from port into clear sky (port.outward_yaw is compass angle CW from +Y)
        ox = math.sin(self.port.outward_yaw)
        oy = math.cos(self.port.outward_yaw)
        # Inbound heading points FROM outer point TOWARD port (-ox, -oy)
        in_dx, in_dy = (-ox, -oy) if not self.is_departure else (ox, oy)
        yaw = math.atan2(-in_dx, in_dy)

        if u < 0.62:
            # Decelerating cruise approach from outer sky -> hover 10 m above pad
            w = 1.0 - _smoothstep(0.0, 0.62, u)
            horiz = self.approach_dist * (w ** 1.35)
            dz = 10.0 + self.approach_dz * (w ** 1.15)
            # Subtle lateral curve on final approach
            lat = 22.0 * math.sin(math.pi * w) * w
            px = self.port.x + ox * horiz - oy * lat
            py = self.port.y + oy * horiz + ox * lat
            pz = self.port.z + dz
            pitch = math.radians(4.5 * math.sin(math.pi * w)) if not self.is_departure else math.radians(-5.0 * math.sin(math.pi * w))
            roll = math.radians(6.0 * w * (1.0 - w))
        elif u < 0.84:
            # Calm vertical descent onto pad (10 m -> 1.1 m)
            w = _smoothstep(0.62, 0.84, u)
            px, py = self.port.x, self.port.y
            pz = self.port.z + 10.0 * (1.0 - w) + 1.1
            pitch, roll = 0.0, 0.0
        else:
            # Resting calmly on the vertiport pad
            px, py, pz = self.port.x, self.port.y, self.port.z + 1.1
            pitch, roll = 0.0, 0.0
        return Vector((px, py, pz)), yaw, pitch, roll


@dataclass
class GardenDroneFlight:
    """Compact horticultural drone slowly patrolling & tending a tower sky garden or elevated park."""
    obj: bpy.types.Object
    anchor: SkyGardenAnchor
    omega: float
    phase0: float
    z_amp: float
    r_frac: float = 0.92

    def sample(self, t: float) -> tuple[Vector, float, float, float]:
        a = self.phase0 + self.omega * t
        r = self.anchor.radius * self.r_frac
        # Smooth organic patrol weaving around the sunlit outer canopy perimeter
        px = self.anchor.x + r * math.cos(a)
        py = self.anchor.y + r * math.sin(a)
        pz = self.anchor.z + self.z_amp * math.sin(2.0 * a + 0.7)
        vx = -r * self.omega * math.sin(a)
        vy = r * self.omega * math.cos(a)
        yaw = math.atan2(-vx, vy)
        return Vector((px, py, pz)), yaw, math.radians(-3.0), 0.0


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
    """Populate organised high sky corridors (165 - 430 m), vertiport docking approaches, and
    garden-tending drones visible across Clips A, B, and C."""
    coll = get_collection("AirTraffic2300")
    state = AirTrafficState(collection=coll)
    clip_u = clip.upper()
    rng = random.Random(230099)

    taxi_mesh = _build_air_taxi_mesh(mats)
    cargo_mesh = _build_cargo_drone_mesh(mats)
    garden_mesh = _build_garden_drone_mesh(mats)

    # 1. Organised High Corridors (following Cheapside/Threadneedle/Bishopsgate, Moorgate N-S,
    #    Farringdon/Clerkenwell northern arterial, and high upper sky lanes — never low over heritage core!)
    # Each lane: (name, p0, p1, n_aircraft, speed_m_s, cargo_frac)
    corridors = [
        # Main E-W Cheapside -> Threadneedle -> Bishopsgate Eastbound lane (z = 182 m)
        ("Lane_Cheapside_EB", Vector((-1500.0, 320.0, 182.0)), Vector((1100.0, 75.0, 195.0)), 7, 28.0, 0.30),
        # Main E-W Bishopsgate -> Cheapside Westbound lane (z = 236 m)
        ("Lane_Cheapside_WB", Vector((1150.0, 140.0, 236.0)), Vector((-1550.0, 390.0, 245.0)), 7, 30.0, 0.35),
        # High Express E-W Corridor directly over Cheapside / Bank sky canyon (z = 315 m)
        ("Lane_Express_EW", Vector((-1650.0, 400.0, 315.0)), Vector((1450.0, 160.0, 328.0)), 6, 35.0, 0.25),
        # Moorgate / Bishopsgate North-South Corridor — Northbound (z = 212 m)
        ("Lane_Bishopsgate_NB", Vector((340.0, -520.0, 212.0)), Vector((480.0, 1380.0, 222.0)), 6, 27.0, 0.35),
        # Moorgate / Bishopsgate North-South Corridor — Southbound (z = 278 m)
        ("Lane_Bishopsgate_SB", Vector((420.0, 1420.0, 278.0)), Vector((280.0, -520.0, 268.0)), 6, 29.0, 0.30),
        # Northern Clerkenwell / Barbican / Shoreditch High Corridor (z = 252 m & 342 m)
        ("Lane_Northern_EB", Vector((-1850.0, 480.0, 252.0)), Vector((1350.0, 580.0, 265.0)), 6, 32.0, 0.35),
        ("Lane_Northern_WB", Vector((1400.0, 650.0, 342.0)), Vector((-1850.0, 540.0, 350.0)), 5, 35.0, 0.25),
        # Cross-Cheapside N-S feeder lane (over New Change / Moorgate, z = 205 m — glides cleanly across Clip B & C!)
        ("Lane_CrossCheap_NS", Vector((-680.0, -320.0, 205.0)), Vector((-420.0, 1180.0, 218.0)), 5, 26.0, 0.30),
        # High Upper-City Diagonal Corridor (NW -> SE, z = 405 m — subtle high glints above skyline)
        ("Lane_UpperDiag", Vector((-1600.0, 920.0, 405.0)), Vector((1500.0, -260.0, 415.0)), 4, 38.0, 0.20),
    ]

    ac_idx = 0
    for lname, p0, p1, count, spd, cargo_frac in corridors:
        for i in range(count):
            is_cargo = rng.random() < cargo_frac
            mesh = cargo_mesh if is_cargo else taxi_mesh
            obj = bpy.data.objects.new(f"Air_{lname}_{i}", mesh)
            # Subtle natural scale variation across vehicle classes (0.92 - 1.12)
            sc = rng.uniform(0.94, 1.12)
            obj.scale = (sc, sc, sc)
            link_obj(obj, coll)
            # Evenly staggered spacing along the corridor with slight organic jitter
            phase = ((i + 0.35 * rng.random()) / float(count)) % 1.0
            state.corridor_flights.append(
                CorridorFlight(
                    obj=obj,
                    p0=p0,
                    p1=p1,
                    speed=spd * rng.uniform(0.92, 1.08),
                    phase0=phase,
                    sway_amp=rng.uniform(0.6, 1.8),
                    sway_freq=rng.uniform(0.05, 0.11),
                )
            )
            ac_idx += 1

    # 2. Tower Vertiport Docking & Departure Flights on real cantilevered tower ports
    # Prioritize ports nearest the active clip's focus so docking is clearly visible in every clip!
    focus_xy = {"A": (0.0, 0.0), "B": (-310.0, 76.0), "C": (-575.0, 108.0)}.get(clip_u, (0.0, 0.0))
    ports_sorted = sorted(vc_state.docking_ports, key=lambda p: math.hypot(p.x - focus_xy[0], p.y - focus_xy[1]))
    for pi, port in enumerate(ports_sorted[:8]):
        is_cargo = (pi % 3 == 2)
        mesh = cargo_mesh if is_cargo else taxi_mesh
        obj = bpy.data.objects.new(f"Air_Dock_{port.name}", mesh)
        link_obj(obj, coll)
        # Stagger phases so active approaches/departures happen right during each clip's look-ups
        state.docking_flights.append(
            DockingFlight(
                obj=obj,
                port=port,
                cycle_dur=rng.uniform(26.0, 34.0),
                phase_offset=(pi * 5.2 + 3.0) % 28.0,
                is_departure=(pi % 2 == 1),
                approach_dist=rng.uniform(280.0, 380.0),
                approach_dz=rng.uniform(42.0, 68.0),
            )
        )

    # 3. Small Horticultural Drones tending the nearest hero tower sky gardens & elevated parks
    gardens_sorted = sorted(vc_state.sky_gardens, key=lambda g: math.hypot(g.x - focus_xy[0], g.y - focus_xy[1]))
    for gi, anchor in enumerate(gardens_sorted[:10]):
        n_drones = 2 if gi < 4 else 1
        for di in range(n_drones):
            obj = bpy.data.objects.new(f"GardenDrone_{gi}_{di}", garden_mesh)
            # Slightly larger industrial horticultural scale (~1.25x) so glints resolve cleanly from 500-750 m
            sc = rng.uniform(1.15, 1.35)
            obj.scale = (sc, sc, sc)
            link_obj(obj, coll)
            state.garden_drones.append(
                GardenDroneFlight(
                    obj=obj,
                    anchor=anchor,
                    omega=rng.uniform(0.045, 0.085) * (1.0 if (di % 2 == 0) else -1.0),
                    phase0=rng.uniform(0.0, 2.0 * math.pi),
                    z_amp=rng.uniform(3.0, 6.5),
                    r_frac=rng.uniform(0.88, 1.12),
                )
            )

    animate_air_traffic(state, bpy.context.scene, frame=0, fps=30, motion_blur=False)
    print(
        f"Built 2300 air traffic (clip {clip_u}): {len(state.corridor_flights)} corridor flights, "
        f"{len(state.docking_flights)} vertiport docking flights, {len(state.garden_drones)} garden-tending drones",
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
    """Deterministically pose all air taxis, cargo drones, and garden drones at `frame`
    (with f-1, f, f+1 keyframes for Cycles 180-degree shutter motion blur)."""
    if air_state is None:
        return
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)
    for cf in air_state.corridor_flights:
        _keyframe_aircraft(cf.obj, cf.sample, frame, fps, df_list, motion_blur)
    for df_obj in air_state.docking_flights:
        _keyframe_aircraft(df_obj.obj, df_obj.sample, frame, fps, df_list, motion_blur)
    for gd in air_state.garden_drones:
        _keyframe_aircraft(gd.obj, gd.sample, frame, fps, df_list, motion_blur)
