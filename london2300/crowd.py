"""Living 2300 City of London streetscape: diverse MakeHuman pedestrians (real CMU mocap gaits,
close passersby moving in both directions, walking pairs/groups, parent+child, sitting & chatting,
exoskeleton assists), city & cargo bicycles, and everyday 2300 robotics & guided passenger pods.

Deterministic per-frame animation hook `animate_street_life(...)` supports arbitrary frame jumps,
headless multi-worker rendering, and Cycles 180-degree motion blur.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import bmesh
import bpy

from . import humans, robots
from .materials import MaterialPalette
from .scene_utils import get_collection, link_obj


def _bm_box(bm, sx, sy, sz, cx, cy, cz, rot_z=0.0, rot_x=0.0, mat_idx=0):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    faces = set()
    for v in ret["verts"]:
        lx, ly, lz = v.co.x * sx, v.co.y * sy, v.co.z * sz
        if rot_x != 0.0:
            ly, lz = ly * crx - lz * srx, ly * srx + lz * crx
        v.co.x = cx + lx * crz - ly * srz
        v.co.y = cy + lx * srz + ly * crz
        v.co.z = cz + lz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx


def _bm_cyl(bm, r1, r2, depth, cx, cy, cz, segs=12, mat_idx=0, rot_x=0.0, rot_y=0.0, rot_z=0.0):
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    cry, sry = math.cos(rot_y), math.sin(rot_y)
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    faces = set()
    for v in ret["verts"]:
        lx, ly, lz = v.co.x, v.co.y, v.co.z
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
        f.smooth = True


def _bm_add_wheel(bm, cy: float, cz: float, radius: float, tyre_r: float, mat_tyre: int, mat_metal: int, n_segs: int = 22, cx: float = 0.0):
    """Build a 2300 sculpted composite tri-spoke aero wheel in the YZ plane at X=cx (rolls along -Y forward)."""
    n_tube = 6
    rings = []
    for i in range(n_segs):
        ang = 2.0 * math.pi * i / n_segs
        ca, sa = math.cos(ang), math.sin(ang)
        ring = []
        for k in range(n_tube):
            b = 2.0 * math.pi * k / n_tube
            r_loc = radius + tyre_r * math.cos(b)
            x_loc = cx + tyre_r * math.sin(b)
            ring.append(bm.verts.new((x_loc, cy + r_loc * ca, cz + r_loc * sa)))
        rings.append(ring)
    for i in range(n_segs):
        inext = (i + 1) % n_segs
        for k in range(n_tube):
            kn = (k + 1) % n_tube
            f = bm.faces.new((rings[i][k], rings[inext][k], rings[inext][kn], rings[i][kn]))
            f.material_index = mat_tyre
            f.smooth = True
    # Clean central hub + 3 sculpted composite aero tri-spokes (unmistakably 2300 composite wheels!)
    _bm_cyl(bm, 0.045, 0.045, 0.075, cx, cy, cz, segs=12, mat_idx=mat_metal, rot_y=math.pi * 0.5)
    for si in range(3):
        ang = (2.0 * math.pi * si / 3.0) + 0.25
        _bm_box(bm, 0.022, radius * 0.94, 0.036, cx, cy + math.cos(ang) * radius * 0.48, cz + math.sin(ang) * radius * 0.48, rot_x=ang, mat_idx=mat_metal)


def _build_bicycle_mesh(name: str, frame_rgb: tuple[float, float, float], mats: MaterialPalette, is_cargo: bool = False) -> bpy.types.Mesh:
    """A10: Build a 2300 sculpted carbon-composite monocoque bicycle OR a 3-wheeled electric-assist
    cargo trike (faces -Y) with deep composite tri-spoke wheels and clean rider knee clearance."""
    bm = bmesh.new()
    frame_mat = bpy.data.materials.new(f"{name}_frame")
    frame_mat.use_nodes = True
    bsdf = frame_mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*frame_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.25
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65

    if is_cargo:
        # 2300 3-wheeled electric-assist Cargo Trike: 1 rear composite wheel + 2 front trike wheels flanking cargo pod!
        _bm_add_wheel(bm, cy=0.78, cz=0.34, radius=0.33, tyre_r=0.032, mat_tyre=1, mat_metal=2, cx=0.0)
        _bm_add_wheel(bm, cy=-0.92, cz=0.26, radius=0.25, tyre_r=0.030, mat_tyre=1, mat_metal=2, cx=-0.34)
        _bm_add_wheel(bm, cy=-0.92, cz=0.26, radius=0.25, tyre_r=0.030, mat_tyre=1, mat_metal=2, cx=+0.34)
        # Sculpted monocoque carbon backbone spine + front axle cross-beam
        _bm_box(bm, 0.095, 1.72, 0.11, 0.0, -0.10, 0.34, mat_idx=0)
        _bm_box(bm, 0.68, 0.075, 0.075, 0.0, -0.92, 0.28, mat_idx=0)
        _bm_cyl(bm, 0.040, 0.040, 0.11, 0.0, 0.08, 0.31, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
        # Sculpted aero seat mast rising cleanly to saddle (0.48, 0.96)
        _bm_box(bm, 0.068, 0.10, 0.72, 0.0, 0.28, 0.62, rot_x=math.radians(30.0), mat_idx=0)
        _bm_box(bm, 0.17, 0.26, 0.06, 0.0, 0.48, 0.96, mat_idx=1)
        for sx in (-0.065, 0.065):
            _bm_box(bm, 0.024, 0.68, 0.065, sx, 0.44, 0.35, mat_idx=0)
        # Integrated aero steering mast & curved handlebars cleanly ahead of knees
        _bm_box(bm, 0.065, 0.095, 0.80, 0.0, -0.18, 0.72, rot_x=math.radians(10.0), mat_idx=0)
        _bm_cyl(bm, 0.017, 0.017, 0.58, 0.0, -0.14, 1.08, segs=10, mat_idx=2, rot_y=math.pi * 0.5)
        # Sculpted curved timber-and-composite front cargo pod sitting between the two front trike wheels!
        _bm_box(bm, 0.56, 0.76, 0.44, 0.0, -0.86, 0.54, mat_idx=3)
        _bm_box(bm, 0.60, 0.80, 0.06, 0.0, -0.86, 0.78, mat_idx=0)
    else:
        # 2300 sculpted monocoque carbon-composite step-through urban e-bike (zero 2020s thin steel diamond frame!)
        _bm_add_wheel(bm, cy=0.58, cz=0.34, radius=0.33, tyre_r=0.028, mat_tyre=1, mat_metal=2, cx=0.0)
        _bm_add_wheel(bm, cy=-0.58, cz=0.34, radius=0.33, tyre_r=0.028, mat_tyre=1, mat_metal=2, cx=0.0)
        _bm_cyl(bm, 0.042, 0.042, 0.11, 0.0, -0.02, 0.31, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
        # Sweeping sculpted monocoque carbon-composite curved main beam (battery-in-frame)
        _bm_box(bm, 0.068, 0.125, 0.68, 0.0, 0.14, 0.61, rot_x=math.radians(26.0), mat_idx=0)
        _bm_box(bm, 0.072, 0.135, 0.76, 0.0, -0.22, 0.54, rot_x=math.radians(-48.0), mat_idx=0)
        _bm_box(bm, 0.062, 0.095, 0.74, 0.0, -0.48, 0.68, rot_x=math.radians(16.0), mat_idx=0)
        # Wide aero composite rear stays & minimalist integrated rear carrier
        for sx in (-0.058, 0.058):
            _bm_box(bm, 0.024, 0.62, 0.068, sx, 0.28, 0.36, mat_idx=0)
            _bm_box(bm, 0.022, 0.56, 0.055, sx, 0.38, 0.58, rot_x=math.radians(-40.0), mat_idx=0)
        _bm_box(bm, 0.15, 0.24, 0.055, 0.0, 0.32, 0.96, mat_idx=1)
        _bm_cyl(bm, 0.016, 0.016, 0.56, 0.0, -0.40, 1.04, segs=10, mat_idx=2, rot_y=math.pi * 0.5)
        _bm_box(bm, 0.16, 0.36, 0.032, 0.0, 0.56, 0.72, mat_idx=3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(frame_mat)
    mesh.materials.append(mats.robot_rubber)
    mesh.materials.append(mats.bronze_satin)
    mesh.materials.append(mats.bench_timber)
    return mesh


def _build_crank_mesh(name: str, mats: MaterialPalette) -> bpy.types.Mesh:
    """Build a rotating bicycle chainring, left/right crank arms (r = 0.155 m), and flat pedals
    at x = +/-0.175 m so the cyclist's feet lock directly onto the pedals with zero clipping."""
    bm = bmesh.new()
    # Chainring disc on right (-X) side
    _bm_cyl(bm, 0.085, 0.085, 0.010, -0.065, 0.0, 0.0, segs=18, mat_idx=1, rot_y=math.pi * 0.5)
    # Left crank arm (+X, extends to -Y at phase=0) + flat pedal at (+0.175, -0.155, 0.0)
    _bm_box(bm, 0.016, 0.165, 0.024, 0.085, -0.078, 0.0, mat_idx=1)
    _bm_cyl(bm, 0.008, 0.008, 0.11, 0.135, -0.155, 0.0, segs=8, mat_idx=1, rot_y=math.pi * 0.5)
    _bm_box(bm, 0.10, 0.085, 0.020, 0.175, -0.155, 0.0, mat_idx=0)
    # Right crank arm (-X, extends to +Y at phase=0) + flat pedal at (-0.175, +0.155, 0.0)
    _bm_box(bm, 0.016, 0.165, 0.024, -0.085, 0.078, 0.0, mat_idx=1)
    _bm_cyl(bm, 0.008, 0.008, 0.11, -0.135, 0.155, 0.0, segs=8, mat_idx=1, rot_y=math.pi * 0.5)
    _bm_box(bm, 0.10, 0.085, 0.020, -0.175, 0.155, 0.0, mat_idx=0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.robot_rubber)
    mesh.materials.append(mats.bronze_satin)
    return mesh


@dataclass
class MovingWalker:
    human: dict
    waypoints: list[tuple[float, float]]
    speed: float
    phase_offset: float
    seg_lens: list[float] = field(default_factory=list)
    total_len: float = 1.0

    def __post_init__(self):
        self.seg_lens = [
            math.hypot(self.waypoints[i + 1][0] - self.waypoints[i][0], self.waypoints[i + 1][1] - self.waypoints[i][1])
            for i in range(len(self.waypoints) - 1)
        ]
        self.total_len = max(sum(self.seg_lens), 1e-4)

    def sample(self, t: float) -> tuple[float, float, float, float]:
        dist = self.speed * t
        cycle = dist % (2.0 * self.total_len)
        if cycle <= self.total_len:
            s, reverse = cycle, False
        else:
            s, reverse = 2.0 * self.total_len - cycle, True

        acc = 0.0
        for i, sl in enumerate(self.seg_lens):
            if s <= acc + sl or i == len(self.seg_lens) - 1:
                u = max(0.0, min(1.0, (s - acc) / max(sl, 1e-6)))
                p0, p1 = self.waypoints[i], self.waypoints[i + 1]
                x = p0[0] + (p1[0] - p0[0]) * u
                y = p0[1] + (p1[1] - p0[1]) * u
                dx = (p0[0] - p1[0]) if reverse else (p1[0] - p0[0])
                dy = (p0[1] - p1[1]) if reverse else (p1[1] - p0[1])
                heading = math.atan2(dx, -dy)
                return x, y, heading, dist
            acc += sl
        return self.waypoints[0][0], self.waypoints[0][1], 0.0, dist


@dataclass
class MovingVehicle:
    obj: bpy.types.Object
    waypoints: list[tuple[float, float]]
    speed: float
    cyclist: dict | None = None
    crank: bpy.types.Object | None = None
    is_cargo: bool = False
    seg_lens: list[float] = field(default_factory=list)
    total_len: float = 1.0

    def __post_init__(self):
        self.seg_lens = [
            math.hypot(self.waypoints[i + 1][0] - self.waypoints[i][0], self.waypoints[i + 1][1] - self.waypoints[i][1])
            for i in range(len(self.waypoints) - 1)
        ]
        self.total_len = max(sum(self.seg_lens), 1e-4)

    def sample(self, t: float) -> tuple[float, float, float, float]:
        dist = (self.speed * t) % self.total_len
        acc = 0.0
        for i, sl in enumerate(self.seg_lens):
            if dist <= acc + sl or i == len(self.seg_lens) - 1:
                u = max(0.0, min(1.0, (dist - acc) / max(sl, 1e-6)))
                p0, p1 = self.waypoints[i], self.waypoints[i + 1]
                x = p0[0] + (p1[0] - p0[0]) * u
                y = p0[1] + (p1[1] - p0[1]) * u
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                heading = math.atan2(dx, -dy)
                return x, y, heading, dist
            acc += sl
        return self.waypoints[0][0], self.waypoints[0][1], 0.0, dist


@dataclass
class IdlePerson:
    human: dict
    kind: str  # "standing", "sitting", "lawn"
    variant: int


@dataclass
class StreetLife:
    walkers: list[MovingWalker]
    vehicles: list[MovingVehicle]
    idlers: list[IdlePerson] = field(default_factory=list)
    robotics: robots.RoboticsState | None = None


def _pair_offset(wps: list[tuple[float, float]], lat_m: float) -> list[tuple[float, float]]:
    """Offset a polyline laterally by `lat_m` metres so two companions walk side by side naturally."""
    out = []
    for i, (x, y) in enumerate(wps):
        p_prev = wps[max(0, i - 1)]
        p_next = wps[min(len(wps) - 1, i + 1)]
        dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        L = max(math.hypot(dx, dy), 1e-6)
        nx, ny = -dy / L, dx / L
        out.append((x + nx * lat_m, y + ny * lat_m))
    return out


@dataclass(frozen=True)
class HumanoidSpec:
    name: str
    role: str
    loc: tuple[float, float, float]
    heading: float
    waypoints: list[tuple[float, float]] | None = None
    speed: float = 1.15
    livery: str = "sage"
    phase: float = 0.0


@dataclass(frozen=True)
class QuadrupedSpec:
    name: str
    waypoints: list[tuple[float, float]]
    speed: float
    phase: float
    livery: str


@dataclass(frozen=True)
class PodSpec:
    name: str
    waypoints: list[tuple[float, float]]
    speed: float
    livery: str
    seed: int
    with_passengers: bool
    with_luggage: bool


@dataclass(frozen=True)
class RigSpec:
    name: str
    rig_loc: tuple[float, float, float]
    normal_xy: tuple[float, float]
    cable_anchor_z: float
    cable_spread_x: float
    mesh_drop: float
    ground_zone_loc: tuple[float, float, float]
    phase: float


@dataclass(frozen=True)
class StreetPlan:
    """Where everyone and everything in a clip's street layer is and how it moves, as plain data, so the
    soundtrack can place sounds where the picture puts their sources. Walker paths and standing spots are
    already moved clear of the camera's route.

    walkers: (waypoints, speed, sex, age_group, race, parasol, exo_kind, carry); they walk with MovingWalker.
    standing: (x, y, heading, sex, age_group, race); balconies: (x, y, z, heading, sex, age_group, race).
    seated_indices: which of street_furniture's seating spots are occupied.
    parked_bikes: (x, y, rot_deg, prototype); moving_bikes: (prototype, waypoints, speed, rider_sex), each
    looping its polyline with MovingVehicle (prototype 3 is the cargo trike).
    """
    walkers: list[tuple]
    seated_indices: list[int]
    standing: list[tuple]
    balconies: list[tuple]
    parked_bikes: list[tuple]
    moving_bikes: list[tuple]
    rigs: list[RigSpec]
    humanoids: list[HumanoidSpec]
    quadrupeds: list[QuadrupedSpec]
    freight_lifts: list[tuple[str, tuple[float, float, float], float, float]]
    pod_lanes: list[tuple[str, list[tuple[float, float]]]]
    pods: list[PodSpec]


def _eval_ping_pong(wps: list[tuple[float, float]], spd: float, t_sec: float) -> tuple[float, float]:
    slens = [math.hypot(wps[i + 1][0] - wps[i][0], wps[i + 1][1] - wps[i][1]) for i in range(len(wps) - 1)]
    tot = max(sum(slens), 1e-4)
    cycle = 2.0 * tot
    d = (spd * t_sec) % cycle
    if d > tot:
        d = cycle - d
    rem = d
    for i, sl in enumerate(slens):
        if rem <= sl or i == len(slens) - 1:
            f = rem / max(sl, 1e-6)
            return (wps[i][0] + (wps[i + 1][0] - wps[i][0]) * f, wps[i][1] + (wps[i + 1][1] - wps[i][1]) * f)
        rem -= sl
    return wps[0]


def street_plan(clip: str) -> StreetPlan:
    """The clip's street layer as data (see StreetPlan)."""
    clip_u = clip.upper()

    # Walker tuple spec:
    # (waypoints, speed, sex, age_group, race, parasol, exo_kind, carry)
    if clip_u == "A":
        # Camera starts (9.5, 13.0) looking Bank of England (t=1.2s), turns east at (5.5, 11.8)
        # looking Royal Exchange (t=5.5s), looks up (t=7.9s), turns SW to Mansion House at (-3.0, 8.2)
        # (t=12.8s), then walks west into Poultry (-14.5, 4.6) -> (-36.0, 5.2) (t=27.2s).
        pair_re = [(34.0, 18.8), (16.5, 13.8), (1.0, 10.5)]
        pair_poultry = [(-74.0, 14.2), (-46.0, 8.0)]
        pair_family = [(42.0, 25.0), (22.0, 18.0)]
        quad_path_a = [(34.0, 6.2), (10.0, 3.0), (-20.0, 0.6), (-50.0, 3.8)]
        companion_path_a = [(28.0, 14.2), (8.0, 11.2), (-14.0, 9.5)]

        walker_specs = [
            # 1. Close passerby walking west TOWARD camera along Bank of England pavement
            ([(21.5, 19.2), (10.5, 16.5), (-4.0, 13.5)], 1.30, "m", "middle", "caucasian", False, None, "satchel"),
            # 2-3. Conversing pair walking TOWARD camera across Royal Exchange plaza (with parasol!)
            (pair_re, 1.22, "f", "young", "african", True, None, "parasol"),
            (_pair_offset(pair_re, -0.78), 1.22, "m", "young", "asian", False, None, "backpack"),
            # 4. Older woman walking steadily across Bank plaza with visible leg-brace Gait Exoskeleton!
            ([(14.5, 10.5), (36.0, 17.5), (56.0, 23.0)], 1.10, "f", "old", "caucasian", False, "gait", None),
            # 5-7. Family group (mother, father & child) strolling together near Threadneedle St
            (pair_family, 1.14, "f", "middle", "mixed_ac", False, None, "tote_l"),
            (_pair_offset(pair_family, 0.68), 1.14, "m", "child", "mixed_ac", False, None, "none"),
            (_pair_offset(pair_family, 1.38), 1.14, "m", "middle", "mixed_ac", False, None, "backpack"),
            # 8. Translucent summer parasol strolling across Bank plaza
            ([(56.0, 29.0), (36.0, 21.5), (18.0, 16.0)], 1.18, "f", "young", "asian", True, None, "parasol"),
            # 9. Elderly resident walking calmly beside their A8 care-companion robot!
            (_pair_offset(companion_path_a, 0.82), 1.02, "f", "old", "caucasian", False, None, "none"),
            # 10. Human owner walking right beside the A10 1.2 m fabric-skirted quadruped porter!
            (_pair_offset(quad_path_a, 0.92), 1.16, "m", "middle", "african", False, None, "satchel"),
            # 11. Porter with visible back-and-hip Carry Exoskeleton along Mansion House north promenade
            ([(-26.0, 2.6), (-2.0, 0.6), (24.0, -0.8)], 1.14, "m", "middle", "caucasian", False, "carry", "exo_crate"),
            # 12. Pedestrian with parasol crossing north of Walbrook toward Mansion House plaza
            ([(20.0, -1.5), (-2.0, -1.2), (-24.0, 2.4)], 1.26, "f", "young", "mixed_sc", True, None, "parasol"),
            # 13. Older gentleman strolling along Cornhill / Mansion House south side of Walbrook
            ([(-18.0, -9.8), (2.0, -12.8), (18.0, -19.5)], 1.06, "m", "old", "caucasian", False, None, "none"),
            # 14-15. Close Poultry pair walking EAST TOWARD camera
            (pair_poultry, 1.24, "f", "young", "caucasian", False, None, "tote_l"),
            (_pair_offset(pair_poultry, 0.78), 1.24, "m", "middle", "african", False, None, "coffee_r"),
            # 16. Close solo commuter with parasol along Poultry north footway
            ([(-66.0, 13.5), (-38.0, 8.8), (-18.0, 7.8)], 1.30, "f", "middle", "asian", True, None, "parasol"),
            # 17. Walker heading west down Poultry ahead of camera
            ([(-48.0, 7.2), (-78.0, 13.8), (-108.0, 22.5)], 1.30, "m", "young", "caucasian", False, None, "backpack"),
            # 18. Older Londoner with Gait Exoskeleton strolling down Poultry south side
            ([(-88.0, 13.0), (-60.0, 5.8), (-42.0, 2.0)], 1.12, "f", "old", "asian", False, "gait", None),
            # 19-20. Deep Poultry crowd depth
            ([(-104.0, 20.5), (-76.0, 13.2), (-58.0, 8.8)], 1.26, "f", "young", "african", False, None, "backpack_coffee"),
            ([(-78.0, 6.2), (-54.0, 0.8)], 1.22, "f", "old", "caucasian", False, None, "tote_l"),
        ]
        chosen_indices = [0, 1, 2, 3, 5, 8, 10, 12]
        standing_specs = [
            (26.2, 16.0, 1.9, "f", "young", "caucasian"),
            (25.3, 16.5, -1.2, "m", "middle", "african"),
            (55.8, 16.5, 2.1, "m", "old", "caucasian"),
            (54.9, 17.1, -1.0, "f", "old", "caucasian"),
            (-50.2, 10.6, 2.3, "f", "young", "asian"),
            (-49.4, 11.2, -0.8, "m", "young", "caucasian"),
            # A5: Cool Refuge visitors cooling off right under the open Cornhill/Bank south arcade!
            (27.5, -3.2, 0.4, "f", "young", "african"),
            (28.8, -3.4, -0.3, "m", "middle", "caucasian"),
            (32.5, -3.6, 0.2, "f", "old", "asian"),
            # A5: Craftsperson working on a bike in the open Poultry Repair Workshop bay!
            (-57.5, 13.8, -2.6, "m", "middle", "mixed_ac"),
        ]
        balcony_specs = [
            (29.0, -5.3, 8.6, 0.1, "f", "middle", "caucasian"),
            (36.5, -4.5, 12.2, 0.2, "m", "young", "asian"),
            (-52.0, 15.6, 8.6, 3.0, "f", "young", "african"),
            (-64.5, 17.2, 12.2, 2.9, "m", "old", "caucasian"),
        ]
        parked_base = [
            (34.2, 22.8, 114.0, 0),
            (35.1, 23.1, 114.0, 1),
            (-29.2, 10.8, 82.0, 3),
            (-28.3, 10.7, 82.0, 0),
            (35.6, -3.6, 82.0, 1),
        ]
        moving_bike_specs = [
            (3, [(64.0, 1.8), (24.0, 4.6), (-22.0, 2.8), (-78.0, 12.2), (-118.0, 24.0)], 3.4, "m"),
            (2, [(-64.0, 9.6), (-92.0, 17.0), (-142.0, 31.0)], 3.0, "f"),
            (3, [(-8.0, 32.0), (1.0, 8.0), (12.0, -14.0), (24.0, -32.0)], 3.1, "m"),
        ]
        pod_lane_a = [(62.0, 0.4), (28.0, 3.2), (-6.0, 2.2), (-46.0, 4.8), (-92.0, 15.2)]
        rigs = [
            RigSpec("ConRig_RoyalExchangePediment", rig_loc=(67.6, 22.6, 22.2), normal_xy=(-0.9838, -0.1791),
                    cable_anchor_z=26.6, cable_spread_x=4.2, mesh_drop=3.8, ground_zone_loc=(62.5, 13.5, 0.0), phase=0.4),
        ]
        humanoids = [
            HumanoidSpec("HumRob_BankSweep", "sweep", (19.2, 9.2, 0.0), 1.2, livery="sage", phase=0.2),
            HumanoidSpec("HumRob_PoultryCafeCrate", "cafe_crate", (-48.0, 11.2, 0.0), 0.0,
                         waypoints=[(-48.0, 11.2), (-78.0, 16.5), (-102.0, 21.8)], speed=1.08, livery="ochre", phase=1.1),
            HumanoidSpec("HumRob_BankCompanion", "walk_companion", companion_path_a[0] + (0.0,), 0.0,
                         waypoints=companion_path_a, speed=1.02, livery="ochre", phase=0.5),
            HumanoidSpec("HumRob_CafeServer", "serve_table", (-16.5, -13.2, 0.0), -2.2, livery="ochre", phase=0.8),
        ]
        quadrupeds = [QuadrupedSpec("QuadPorter_Bank", quad_path_a, speed=1.16, phase=0.7, livery="sage")]
        freight_lifts = [("FreightLift_Poultry", (-54.0, 11.4, 0.0), math.radians(14.0), 0.58)]
        pod_lanes = [("GuidedLane_BankPoultry", pod_lane_a)]
        pods = [
            PodSpec("PassengerPod_A0", [(44.0, 1.8), (24.0, 3.2), (-6.0, 2.2), (-46.0, 4.8), (-92.0, 15.2)],
                    speed=1.65, livery="warm", seed=410, with_passengers=True, with_luggage=False),
            PodSpec("PassengerPod_A1", [(-4.0, 2.2), (-46.0, 4.8), (-92.0, 15.2), (-124.0, 24.5)],
                    speed=1.62, livery="sage", seed=422, with_passengers=True, with_luggage=True),
        ]

    elif clip_u == "B":
        # A4: Busy Cheapside! ~56 diverse 2300 Londoners clustered naturally in the shaded south arcade,
        # under the Cheapside shade canopies, around St Mary-le-Bow & Bow Churchyard, with 4 visible exoskeletons!
        pair_cheap_e = [(-336.0, 82.8), (-300.0, 73.2), (-278.0, 67.2)]
        pair_cheap_s = [(-294.0, 65.5), (-328.0, 74.5), (-372.0, 86.2)]
        pair_cheap_s2 = [(-346.0, 77.2), (-314.0, 68.8), (-282.0, 60.5)]
        pair_family_b = [(-312.0, 79.5), (-346.0, 88.8), (-384.0, 99.0)]
        pair_shade_w = [(-302.0, 67.2), (-336.0, 76.2), (-374.0, 86.8)]
        pair_shade_e = [(-362.0, 85.2), (-326.0, 75.5), (-290.0, 66.2)]
        pair_mid_w = [(-324.0, 72.5), (-356.0, 81.2), (-392.0, 90.8)]
        pair_canopy = [(-308.0, 74.8), (-342.0, 84.0), (-380.0, 94.2)]
        quad_path_b = [(-352.0, 80.5), (-316.0, 70.8), (-286.0, 62.5)]
        walker_specs = [
            (pair_cheap_e, 1.22, "f", "young", "caucasian", True, None, "parasol"),
            (_pair_offset(pair_cheap_e, 0.80), 1.22, "m", "middle", "asian", False, None, "backpack"),
            (pair_cheap_s, 1.18, "f", "young", "african", True, None, "parasol"),
            (_pair_offset(pair_cheap_s, -0.78), 1.18, "f", "middle", "african", False, None, "tote_l"),
            (pair_cheap_s2, 1.20, "m", "young", "caucasian", False, None, "satchel"),
            (_pair_offset(pair_cheap_s2, 0.76), 1.20, "f", "young", "asian", True, None, "parasol"),
            # 1-4. FOUR visible Exoskeleton users right along the Cheapside walk!
            ([(-342.0, 77.2), (-314.0, 69.5), (-288.0, 62.2)], 1.10, "f", "old", "caucasian", False, "gait", None),
            ([(-296.0, 67.0), (-326.0, 75.0), (-360.0, 84.2)], 1.12, "m", "old", "african", False, "gait", None),
            ([(-338.0, 73.5), (-316.0, 68.0), (-294.0, 63.0)], 1.14, "m", "middle", "caucasian", False, "carry", "exo_crate"),
            ([(-306.0, 78.8), (-338.0, 87.2), (-372.0, 96.5)], 1.15, "f", "middle", "asian", False, "carry", "exo_crate"),
            (_pair_offset(quad_path_b, 0.92), 1.15, "m", "middle", "mixed_ac", False, None, "satchel"),
            (pair_family_b, 1.16, "m", "middle", "caucasian", False, None, "backpack"),
            (_pair_offset(pair_family_b, 0.70), 1.16, "f", "child", "caucasian", False, None, "none"),
            (_pair_offset(pair_family_b, 1.42), 1.16, "f", "middle", "caucasian", False, None, "tote_l"),
            (pair_shade_w, 1.20, "f", "middle", "mixed_sc", True, None, "parasol"),
            (_pair_offset(pair_shade_w, 0.80), 1.20, "m", "young", "african", False, None, "coffee_r"),
            (pair_shade_e, 1.24, "f", "young", "caucasian", False, None, "tote_l"),
            (_pair_offset(pair_shade_e, -0.78), 1.24, "m", "middle", "asian", False, None, "satchel"),
            (pair_mid_w, 1.18, "f", "old", "caucasian", True, None, "parasol"),
            (_pair_offset(pair_mid_w, 0.78), 1.18, "m", "old", "caucasian", False, None, "none"),
            (pair_canopy, 1.26, "f", "young", "african", False, None, "backpack_coffee"),
            (_pair_offset(pair_canopy, -0.78), 1.26, "m", "young", "mixed_ac", False, None, "satchel"),
            ([(-331.0, 64.0), (-333.5, 74.0), (-352.0, 82.5)], 1.18, "f", "young", "asian", True, None, "parasol"),
            ([(-288.0, 64.5), (-320.0, 72.8), (-354.0, 82.0)], 1.28, "m", "young", "caucasian", False, None, "backpack"),
            ([(-350.0, 86.2), (-318.0, 77.6), (-286.0, 69.2)], 1.22, "f", "middle", "african", False, None, "tote_l"),
            ([(-366.0, 88.5), (-334.0, 79.8), (-302.0, 71.2)], 1.24, "m", "middle", "asian", False, None, "satchel"),
            ([(-304.0, 76.2), (-336.0, 84.8), (-372.0, 94.5)], 1.20, "f", "young", "caucasian", True, None, "parasol"),
            ([(-318.0, 70.2), (-348.0, 78.5), (-384.0, 88.2)], 1.26, "m", "young", "mixed_sc", False, None, "coffee_r"),
            ([(-378.0, 90.5), (-346.0, 81.8), (-316.0, 73.6)], 1.20, "f", "old", "african", False, None, "none"),
            ([(-356.0, 83.2), (-388.0, 92.0)], 1.26, "m", "middle", "caucasian", False, None, "backpack"),
            ([(-332.0, 85.8), (-368.0, 95.8)], 1.22, "f", "young", "asian", False, None, "tote_l"),
            ([(-398.0, 102.0), (-366.0, 93.2), (-336.0, 85.2)], 1.26, "m", "young", "asian", False, None, "backpack_coffee"),
        ]
        chosen_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        standing_specs = [
            (-295.2, 63.8, 0.3, "f", "young", "caucasian"),
            (-296.3, 64.1, -2.5, "m", "middle", "african"),
            (-304.5, 66.2, 0.5, "f", "middle", "asian"),
            (-305.4, 66.5, -2.2, "f", "young", "asian"),
            (-311.8, 67.8, 0.2, "m", "young", "caucasian"),
            (-318.2, 69.2, 2.8, "f", "middle", "caucasian"),
            (-317.2, 69.5, -0.3, "m", "middle", "asian"),
            (-325.5, 71.2, 0.4, "f", "old", "african"),
            (-326.4, 71.5, -2.4, "m", "old", "african"),
            (-333.5, 72.8, 0.4, "f", "young", "african"),
            (-334.4, 73.1, -2.6, "m", "young", "mixed_ac"),
            (-342.0, 75.5, 0.2, "f", "middle", "caucasian"),
            (-349.0, 91.2, 2.2, "m", "young", "caucasian"),
            (-348.0, 91.0, -1.0, "f", "young", "caucasian"),
        ]
        balcony_specs = [
            (-302.0, 61.5, 8.6, 0.2, "f", "young", "caucasian"),
            (-312.0, 64.2, 12.2, 0.3, "m", "middle", "asian"),
            (-330.0, 69.2, 8.6, 0.2, "f", "old", "african"),
            (-316.0, 86.2, 8.6, 3.0, "m", "young", "mixed_ac"),
            (-336.0, 91.4, 12.2, 3.0, "f", "middle", "caucasian"),
            (-346.0, 73.5, 8.6, 0.2, "m", "young", "caucasian"),
        ]
        parked_base = [
            (-301.8, 81.2, 75.0, 0),
            (-300.9, 81.0, 75.0, 3),
            (-336.5, 71.8, 75.0, 2),
            (-335.6, 71.6, 75.0, 0),
            (-366.0, 96.2, 75.0, 1),
        ]
        moving_bike_specs = [
            (3, [(-318.0, 74.2), (-362.0, 86.2), (-422.0, 102.5)], 3.2, "m"),
            (2, [(-402.0, 94.5), (-352.0, 80.5), (-310.0, 69.5), (-268.0, 58.2)], 3.1, "f"),
            (0, [(-336.0, 79.5), (-384.0, 92.5), (-436.0, 106.8)], 3.3, "m"),
        ]
        pod_lane_b = [(-310.0, 75.5), (-356.0, 88.2), (-418.0, 105.2)]
        rigs = [
            RigSpec("ConRig_BowTower", rig_loc=(-317.61, 66.37, 13.8), normal_xy=(0.2295, 0.9733),
                    cable_anchor_z=20.2, cable_spread_x=3.2, mesh_drop=3.0, ground_zone_loc=(-315.4, 67.4, 0.0), phase=0.8),
        ]
        humanoids = [
            HumanoidSpec("HumRob_BowWaterer", "water_bed", (-326.2, 71.8, 0.0), 0.4, livery="sage", phase=0.5),
            HumanoidSpec("HumRob_CheapSweep", "sweep", (-307.0, 71.5, 0.0), 0.8, livery="sage", phase=0.9),
            HumanoidSpec("HumRob_CheapCafeCrate", "cafe_crate", (-314.0, 80.2, 0.0), 0.0,
                         waypoints=[(-314.0, 80.2), (-348.0, 89.5), (-384.0, 99.0)], speed=1.10, livery="ochre", phase=1.4),
            HumanoidSpec("HumRob_BowServer", "serve_table", (-332.0, 72.2, 0.0), 2.4, livery="ochre", phase=0.3),
        ]
        quadrupeds = [QuadrupedSpec("QuadPorter_Cheapside", quad_path_b, speed=1.15, phase=0.3, livery="sage")]
        freight_lifts = [("FreightLift_Cheapside", (-316.0, 82.2, 0.0), math.radians(15.0), 0.58)]
        pod_lanes = [("GuidedLane_Cheapside", pod_lane_b)]
        pods = [
            PodSpec("PassengerPod_B0", pod_lane_b, speed=1.65, livery="warm", seed=510, with_passengers=True,
                    with_luggage=False),
            PodSpec("PassengerPod_B1", [(-406.0, 97.2), (-352.0, 82.2), (-298.0, 67.5)], speed=1.60, livery="sage",
                    seed=524, with_passengers=True, with_luggage=True),
        ]

    elif clip_u == "C":
        pair_chyd = [(-618.0, 98.2), (-594.0, 98.5), (-574.0, 98.8)]
        pair_family_c = [(-574.0, 99.0), (-580.0, 89.5), (-589.0, 81.5), (-602.0, 92.5)]
        quad_path_c = [(-552.0, 122.0), (-590.0, 119.5), (-632.0, 116.2)]
        walker_specs = [
            (pair_chyd, 1.16, "f", "young", "caucasian", True, None, "parasol"),
            (_pair_offset(pair_chyd, -0.82), 1.16, "m", "young", "mixed_ac", False, None, "backpack"),
            ([(-596.0, 100.8), (-614.0, 101.2), (-636.0, 101.4), (-658.0, 101.6)], 1.22, "f", "middle", "asian", True, None, "parasol"),
            ([(-595.5, 100.2), (-612.0, 99.2), (-634.0, 99.8), (-654.0, 101.0)], 1.10, "f", "old", "caucasian", False, "gait", None),
            (pair_family_c, 1.14, "f", "middle", "african", False, None, "tote_l"),
            (_pair_offset(pair_family_c, 0.68), 1.14, "f", "child", "african", False, None, "none"),
            ([(-588.0, 82.0), (-578.5, 90.0), (-572.5, 99.5)], 1.20, "m", "young", "caucasian", False, None, "satchel"),
            ([(-604.0, 93.5), (-589.0, 82.0), (-583.0, 62.0)], 1.22, "m", "middle", "asian", False, None, "backpack"),
            ([(-606.5, 96.5), (-618.0, 99.4), (-642.0, 100.8), (-656.0, 101.0)], 1.28, "m", "young", "caucasian", False, None, "phone_r"),
            ([(-655.0, 101.2), (-628.0, 99.8), (-605.0, 98.5)], 1.20, "f", "old", "caucasian", True, None, "parasol"),
            ([(-612.0, 99.2), (-603.5, 92.5), (-591.0, 83.5)], 1.18, "f", "young", "mixed_sc", False, None, "coffee_r"),
            ([(-648.0, 100.5), (-618.0, 99.8)], 1.22, "m", "middle", "african", False, None, "satchel"),
            ([(-566.0, 120.2), (-600.0, 118.2), (-642.0, 114.5)], 1.24, "m", "middle", "caucasian", False, "carry", "exo_crate"),
            (_pair_offset(quad_path_c, 0.90), 1.16, "f", "middle", "asian", False, None, "satchel"),
            ([(-578.0, 119.5), (-616.0, 116.5), (-654.0, 113.8)], 1.24, "f", "middle", "caucasian", True, None, "parasol"),
            ([(-626.0, 116.0), (-588.0, 119.2), (-558.0, 120.8)], 1.28, "m", "young", "african", False, None, "backpack_coffee"),
            ([(-550.0, 102.0), (-553.0, 116.0), (-558.0, 134.0)], 1.26, "m", "middle", "caucasian", False, None, "satchel"),
            ([(-564.0, 134.0), (-568.0, 122.0), (-590.0, 119.8)], 1.20, "f", "old", "african", False, None, "none"),
        ]
        chosen_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]
        standing_specs = [
            (-604.2, 97.6, -2.2, "f", "young", "caucasian"),
            (-603.4, 98.3, 1.0, "m", "young", "asian"),
            (-575.0, 100.6, -1.6, "f", "old", "caucasian"),
            (-585.8, 86.4, -2.0, "m", "middle", "african"),
            (-584.9, 86.9, 0.9, "f", "middle", "african"),
            (-616.0, 100.2, -2.6, "m", "young", "mixed_sc"),
        ]
        balcony_specs = []
        parked_base = [
            (-555.0, 126.8, 78.0, 2),
            (-554.0, 126.6, 82.0, 0),
            (-569.0, 122.8, 86.0, 3),
            (-570.0, 122.7, 88.0, 0),
        ]
        moving_bike_specs = [
            (3, [(-548.0, 82.0), (-555.0, 118.0), (-562.0, 148.0)], 3.2, "m"),
            (2, [(-562.0, 120.8), (-604.0, 117.8), (-656.0, 113.5)], 3.1, "f"),
            (3, [(-652.0, 114.2), (-602.0, 118.5), (-556.0, 121.0)], 3.0, "m"),
        ]
        pod_lane_c = [(-548.0, 95.0), (-554.0, 122.0), (-594.0, 120.8), (-642.0, 117.0)]
        rigs = [
            RigSpec("ConRig_StPaulsDrum", rig_loc=(-633.0, 65.5, 58.6), normal_xy=(0.68, 0.73),
                    cable_anchor_z=68.8, cable_spread_x=4.8, mesh_drop=4.8, ground_zone_loc=(-616.5, 86.2, 0.0), phase=1.1),
        ]
        humanoids = [
            HumanoidSpec("HumRob_ChydWaterer", "water_bed", (-581.8, 102.6, 0.0), 0.25, livery="sage", phase=0.9),
        ]
        quadrupeds = [QuadrupedSpec("QuadPorter_NewChange", quad_path_c, speed=1.16, phase=0.5, livery="sage")]
        freight_lifts = []
        pod_lanes = [("GuidedLane_StPaulsOuter", pod_lane_c)]
        pods = [
            PodSpec("PassengerPod_C0", pod_lane_c, speed=1.62, livery="warm", seed=610, with_passengers=True,
                    with_luggage=False),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")


    # Camera clearance: no pedestrian walks through the camera, and nobody stands on its route
    from .camera import build_walking_trajectory
    cam_traj = build_walking_trajectory(clip=clip_u)
    t_samples = [0.25 * k for k in range(int(cam_traj.duration / 0.25) + 1)]
    cam_xy = [
        (float(cam_traj.pos[min(int(round(ts / cam_traj.dt)), len(cam_traj.pos) - 1)][0]),
         float(cam_traj.pos[min(int(round(ts / cam_traj.dt)), len(cam_traj.pos) - 1)][1]))
        for ts in t_samples
    ]

    def _clear_walker_path(wps: list[tuple[float, float]], spd: float, min_cam_d: float = 2.35) -> list[tuple[float, float]]:
        best_wps = wps
        for lat_try in (0.0, 2.4, -2.4, 3.8, -3.8, 5.2, -5.2):
            cand = _pair_offset(wps, lat_try) if lat_try != 0.0 else wps
            worst = min(
                math.hypot(_eval_ping_pong(cand, spd, ts)[0] - cx, _eval_ping_pong(cand, spd, ts)[1] - cy)
                for ts, (cx, cy) in zip(t_samples, cam_xy)
            )
            if worst >= min_cam_d:
                return cand
            best_wps = cand
        return best_wps

    walkers = [(_clear_walker_path(spec[0], spec[1]),) + tuple(spec[1:]) for spec in walker_specs]
    standing = []
    for px, py, hdg, sex, age_grp, race in standing_specs:
        if min(math.hypot(px - cx, py - cy) for cx, cy in cam_xy) < 2.2:
            py -= 2.5
        standing.append((px, py, hdg, sex, age_grp, race))

    return StreetPlan(
        walkers=walkers, seated_indices=chosen_indices, standing=standing, balconies=balcony_specs,
        parked_bikes=parked_base, moving_bikes=moving_bike_specs, rigs=rigs, humanoids=humanoids,
        quadrupeds=quadrupeds, freight_lifts=freight_lifts, pod_lanes=pod_lanes, pods=pods,
    )


def build_crowd_and_vehicles(
    mats: MaterialPalette,
    seating_spots: list[tuple[float, float, float]],
    clip: str = "A",
    walbrook_seating: list[tuple[float, float, float, float]] | None = None,
) -> tuple[bpy.types.Collection, StreetLife]:
    """Populate the active clip's streetscape with photorealistic MakeHuman pedestrians
    (varied ages, ethnicities, builds, close passersby walking in both directions, conversing
    pairs, parent+child, seated & standing groups, exoskeleton assists), bicycles/cargo bikes,
    and everyday 2300 robotics & guided autonomous passenger pods."""
    coll = get_collection("Crowd")
    rob_coll = get_collection("Robots")
    clip_u = clip.upper()
    rng = random.Random(23007 if clip_u == "A" else (23019 if clip_u == "B" else 23029))

    walkers: list[MovingWalker] = []
    vehicles: list[MovingVehicle] = []
    idlers: list[IdlePerson] = []

    rmats = robots.build_robot_materials()
    rob_state = robots.RoboticsState()

    plan = street_plan(clip_u)
    walker_specs = plan.walkers
    chosen_indices = plan.seated_indices
    standing_specs = plan.standing
    balcony_specs = plan.balconies
    parked_base = plan.parked_bikes
    moving_bike_specs = plan.moving_bikes

    for rs in plan.rigs:
        rob_state.heritage_rigs.append(
            robots.build_cable_conservation_rig(
                rs.name, rmats, rig_loc=rs.rig_loc, normal_xy=rs.normal_xy, cable_anchor_z=rs.cable_anchor_z,
                cable_spread_x=rs.cable_spread_x, mesh_drop=rs.mesh_drop, ground_zone_loc=rs.ground_zone_loc,
                phase=rs.phase, collection=rob_coll,
            )
        )
    for hs in plan.humanoids:
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                hs.name, rmats, role=hs.role, loc=hs.loc, heading=hs.heading, waypoints=hs.waypoints,
                speed=hs.speed, livery=hs.livery, phase=hs.phase, collection=rob_coll,
            )
        )
    for qs in plan.quadrupeds:
        rob_state.quadrupeds.append(
            robots.build_quadruped_porter(
                qs.name, rmats, waypoints=qs.waypoints, speed=qs.speed, phase=qs.phase, livery=qs.livery,
                collection=rob_coll,
            )
        )
    for name, loc, heading, lift_z in plan.freight_lifts:
        robots.build_freight_lift(name, rmats, loc=loc, heading=heading, lift_z=lift_z, collection=rob_coll)
    for name, lane in plan.pod_lanes:
        robots.build_guided_lane_strip(name, lane, rmats, collection=rob_coll)
    for ps in plan.pods:
        rob_state.pods.append(
            robots.build_passenger_pod(
                ps.name, rmats, waypoints=ps.waypoints, speed=ps.speed, livery=ps.livery, seed=ps.seed,
                with_passengers=ps.with_passengers, with_luggage=ps.with_luggage, collection=rob_coll,
            )
        )

    seed_off = 0 if clip_u == "A" else (1000 if clip_u == "B" else 2000)

    # 1. Build diverse walking pedestrians (CMU mocap animated, paths already clear of the camera)
    for wi, (wps_safe, spd, sex, age_grp, race, parasol, exo_k, cry) in enumerate(walker_specs):
        h_scale = rng.uniform(0.96, 1.05)
        hum = humans.build_human(
            f"Walker_{wi:02d}",
            seed=300 + seed_off + wi * 17,
            loc=(wps_safe[0][0], wps_safe[0][1], 0.0),
            heading=0.0,
            sex=sex,
            age_group=age_grp,
            race=race,
            height=h_scale,
            allow_hat=(exo_k is None),
            with_parasol=parasol,
            exo_kind=exo_k,
            carry=cry,
            collection=coll,
        )
        walkers.append(MovingWalker(human=hum, waypoints=wps_safe, speed=spd, phase_offset=rng.uniform(0.0, 2.0 * math.pi)))

    # 2. Seated people on benches & outdoor cafés (with subtle living idle/talking motion)
    for si, idx in enumerate(chosen_indices):
        if idx >= len(seating_spots):
            continue
        sx, sy, heading = seating_spots[idx]
        hum = humans.build_human(
            f"Seated_{si:02d}",
            seed=500 + seed_off + si * 23,
            loc=(sx, sy, 0.0),
            heading=heading,
            height=rng.uniform(0.96, 1.04),
            allow_hat=(si % 4 == 0),
            carry=rng.choice(("none", "coffee_r", "phone_r", "none")),
            collection=coll,
        )
        idlers.append(IdlePerson(human=hum, kind="sitting", variant=si))

    # 2b. People seated relaxed on the carved stone steps of the daylit Walbrook channel (Clip A)
    if walbrook_seating:
        for wi, (wx, wy, wz_feet, whdg) in enumerate(walbrook_seating):
            hum = humans.build_human(
                f"WalbrookSeated_{wi:02d}",
                seed=620 + seed_off + wi * 31,
                loc=(wx, wy, wz_feet),
                heading=whdg,
                height=rng.uniform(0.95, 1.04),
                allow_hat=(wi % 2 == 0),
                carry=rng.choice(("coffee_r", "none", "phone_r", "none")),
                collection=coll,
            )
            idlers.append(IdlePerson(human=hum, kind="sitting", variant=wi + 1))

    # 3. Standing conversing groups/pairs (camera-clearance verified!)
    for sti, (px, py, hdg, sex, age_grp, race) in enumerate(standing_specs):
        hum = humans.build_human(
            f"Standing_{sti:02d}",
            seed=700 + seed_off + sti * 19,
            loc=(px, py, 0.0),
            heading=hdg,
            sex=sex,
            age_group=age_grp,
            race=race,
            height=rng.uniform(0.96, 1.04),
            allow_hat=(sti % 3 == 0),
            carry=rng.choice(("none", "coffee_r", "satchel", "tote_l")),
            collection=coll,
        )
        idlers.append(IdlePerson(human=hum, kind="standing", variant=sti))

    # 3b. A5: Upper-floor balcony residents standing & looking out over Bank, Poultry & Cheapside!
    for bi, (bx, by, bz, hdg, sex, age_grp, race) in enumerate(balcony_specs):
        hum = humans.build_human(
            f"BalconyRes_{bi:02d}",
            seed=770 + seed_off + bi * 23,
            loc=(bx, by, bz),
            heading=hdg,
            sex=sex,
            age_group=age_grp,
            race=race,
            height=rng.uniform(0.96, 1.04),
            allow_hat=False,
            carry=rng.choice(("none", "coffee_r")),
            collection=coll,
        )
        idlers.append(IdlePerson(human=hum, kind="standing", variant=bi + 2))

    # 4. Clip C summer churchyard lawn sitters + woven picnic blankets
    if clip_u == "C":
        blanket_specs = [
            (-589.5, 95.8, 22.0, 0),
            (-566.5, 95.0, -18.0, 1),
            (-608.5, 89.5, 12.0, 2),
            (-583.5, 112.2, -8.0, 0),
        ]
        for bi, (bx, by, rdeg, mi) in enumerate(blanket_specs):
            bm_bl = bmesh.new()
            _bm_box(bm_bl, 1.85, 1.45, 0.02, 0.0, 0.0, 0.01, mat_idx=0)
            bmesh.ops.recalc_face_normals(bm_bl, faces=bm_bl.faces)
            mesh_bl = bpy.data.meshes.new(f"LawnBlanket_{bi}")
            bm_bl.to_mesh(mesh_bl)
            bm_bl.free()
            mesh_bl.materials.append(mats.awnings[mi % len(mats.awnings)])
            obj_bl = bpy.data.objects.new(f"LawnBlanket_{bi}", mesh_bl)
            obj_bl.location = (bx, by, 0.125)
            obj_bl.rotation_euler = (0.0, 0.0, math.radians(rdeg))
            link_obj(obj_bl, coll)

        lawn_sitters = [
            (-589.0, 95.5, 2.4, "f", "young", "caucasian"),
            (-590.1, 96.1, -0.7, "m", "young", "african"),
            (-594.8, 94.8, 1.6, "f", "young", "asian"),
            (-595.9, 94.5, -1.5, "f", "middle", "caucasian"),
            (-566.1, 94.7, 2.1, "m", "young", "mixed_ac"),
            (-567.0, 95.4, -0.9, "f", "young", "caucasian"),
            (-608.2, 89.2, 1.8, "f", "middle", "asian"),
            (-609.2, 89.9, -1.2, "m", "middle", "caucasian"),
            (-583.2, 111.9, 0.3, "m", "young", "caucasian"),
            (-584.3, 112.4, -2.5, "f", "young", "mixed_sc"),
        ]
        for li, (lx, ly, hdg, sex, age_grp, race) in enumerate(lawn_sitters):
            hum = humans.build_human(
                f"LawnSitter_{li:02d}",
                seed=900 + seed_off + li * 31,
                loc=(lx, ly, 0.12),
                heading=hdg,
                sex=sex,
                age_group=age_grp,
                race=race,
                height=rng.uniform(0.95, 1.04),
                allow_hat=(li % 4 == 0),
                carry="none",
                collection=coll,
            )
            idlers.append(IdlePerson(human=hum, kind="lawn", variant=li))

    # 5. A10: Sculpted 2300 composite monocoque bikes & 3-wheeled electric cargo trikes (muted mineral tones!)
    bike_sage = _build_bicycle_mesh("Proto_Bike_Sage", (0.20, 0.28, 0.24), mats, is_cargo=False)
    bike_slate = _build_bicycle_mesh("Proto_Bike_Slate", (0.16, 0.18, 0.21), mats, is_cargo=False)
    bike_clay = _build_bicycle_mesh("Proto_Bike_Clay", (0.34, 0.24, 0.19), mats, is_cargo=False)
    cargo_trike = _build_bicycle_mesh("Proto_CargoTrike", (0.18, 0.22, 0.20), mats, is_cargo=True)
    bike_pool = (bike_sage, bike_slate, bike_clay, cargo_trike)

    for pi, (bx, by, rdeg, bi) in enumerate(parked_base):
        bobj = bpy.data.objects.new(f"ParkedBike_{pi}", bike_pool[bi])
        bobj.location = (bx, by, 0.0)
        bobj.rotation_euler = (0.0, math.radians(6.0), math.radians(rdeg))
        link_obj(bobj, coll)

    crank_mesh = _build_crank_mesh("Proto_BikeCrank", mats)
    for ci, (bi, wps, spd, sex) in enumerate(moving_bike_specs):
        bmesh_data = bike_pool[bi]
        is_cargo = (bmesh_data == cargo_trike)
        bobj = bpy.data.objects.new(f"MovingBike_{ci}", bmesh_data)
        bobj.location = (wps[0][0], wps[0][1], 0.0)
        link_obj(bobj, coll)

        # Real rotating bottom-bracket crankset + flat pedals synchronized to rider's feet!
        crank_obj = bpy.data.objects.new(f"MovingBikeCrank_{ci}", crank_mesh)
        crank_obj.parent = bobj
        crank_obj.location = (0.0, 0.08 if is_cargo else -0.02, 0.31)
        link_obj(crank_obj, coll)

        rider = humans.build_human(
            f"Cyclist_{ci}",
            seed=820 + seed_off + ci * 29,
            loc=(0.0, 0.44 if is_cargo else 0.30, 0.0),
            heading=0.0,
            sex=sex,
            age_group="young",
            height=0.99,
            allow_hat=True,
            carry="none",
            is_cyclist=True,
            collection=coll,
        )
        rider["arm"].parent = bobj
        init_ph = ci * 1.4
        crank_obj.rotation_euler = (-init_ph, 0.0, 0.0)
        humans.pose_cycling(rider, pedal_phase=init_ph, is_cargo=is_cargo)
        vehicles.append(MovingVehicle(obj=bobj, waypoints=wps, speed=spd, cyclist=rider, crank=crank_obj, is_cargo=is_cargo))

    street_life = StreetLife(walkers=walkers, vehicles=vehicles, idlers=idlers, robotics=rob_state)
    animate_street_life(street_life, bpy.context.scene, frame=0, fps=30, motion_blur=False)

    n_robs = (
        len(rob_state.humanoids)
        + len(rob_state.heritage_rigs)
        + len(rob_state.quadrupeds)
        + len(rob_state.delivery_bots)
    )
    print(
        f"Built living street layer (clip {clip_u}): {len(walkers)} walkers, {len(idlers)} seated/standing, "
        f"{len(parked_base)} parked bikes, {len(moving_bike_specs)} moving bikes, "
        f"{n_robs} robots (humanoid/heritage/quadruped/delivery), and {len(rob_state.pods)} guided passenger pods",
        flush=True,
    )
    return coll, street_life


def animate_street_life(
    street_life: StreetLife,
    scene: bpy.types.Scene,
    frame: int,
    fps: int = 30,
    motion_blur: bool = True,
) -> None:
    """Deterministically pose & position all pedestrians, cyclists, robots, and passenger pods
    for `frame` (keyframing root motion across f-1, f, f+1 for real Cycles motion blur)."""
    t_now = frame / float(fps)
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)

    for w in street_life.walkers:
        arm = w.human["arm"]
        if arm.animation_data:
            arm.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            x, y, heading, _ = w.sample(t)
            arm.location = (x, y, 0.0)
            arm.rotation_euler = (0.0, 0.0, heading)
            if motion_blur:
                arm.keyframe_insert(data_path="location", frame=f)
                arm.keyframe_insert(data_path="rotation_euler", frame=f)
        _, _, _, dist_now = w.sample(t_now)
        humans.pose_walking(w.human, dist_traveled=dist_now, t_sec=t_now, phase_offset=w.phase_offset)

    for ip in street_life.idlers:
        if ip.kind == "standing":
            humans.pose_standing(ip.human, variant=ip.variant, t_sec=t_now)
        elif ip.kind == "sitting":
            humans.pose_sitting(ip.human, variant=ip.variant, t_sec=t_now)
        else:
            humans.pose_sitting_lawn(ip.human, variant=ip.variant, t_sec=t_now)

    for v in street_life.vehicles:
        obj = v.obj
        if obj.animation_data:
            obj.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            x, y, heading, _ = v.sample(t)
            obj.location = (x, y, 0.0)
            obj.rotation_euler = (0.0, 0.0, heading)
            if motion_blur:
                obj.keyframe_insert(data_path="location", frame=f)
                obj.keyframe_insert(data_path="rotation_euler", frame=f)
        if v.cyclist is not None:
            _, _, _, dist_now = v.sample(t_now)
            ph = dist_now * 1.8
            if v.crank is not None:
                v.crank.rotation_euler = (-ph, 0.0, 0.0)
            humans.pose_cycling(v.cyclist, pedal_phase=ph, is_cargo=v.is_cargo)

    robots.animate_robotics(street_life.robotics, scene, frame=frame, fps=fps, motion_blur=motion_blur)
