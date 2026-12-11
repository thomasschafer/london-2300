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


def _bm_add_wheel(bm, cy: float, cz: float, radius: float, tyre_r: float, mat_tyre: int, mat_metal: int, n_segs: int = 22):
    """Build a realistic spoked bicycle wheel in the YZ plane (rolls along -Y forward)."""
    n_tube = 6
    rings = []
    for i in range(n_segs):
        ang = 2.0 * math.pi * i / n_segs
        ca, sa = math.cos(ang), math.sin(ang)
        ring = []
        for k in range(n_tube):
            b = 2.0 * math.pi * k / n_tube
            r_loc = radius + tyre_r * math.cos(b)
            x_loc = tyre_r * math.sin(b)
            ring.append(bm.verts.new((x_loc, cy + r_loc * ca, cz + r_loc * sa)))
        rings.append(ring)
    for i in range(n_segs):
        inext = (i + 1) % n_segs
        for k in range(n_tube):
            kn = (k + 1) % n_tube
            f = bm.faces.new((rings[i][k], rings[inext][k], rings[inext][kn], rings[i][kn]))
            f.material_index = mat_tyre
            f.smooth = True
    _bm_cyl(bm, 0.024, 0.024, 0.08, 0.0, cy, cz, segs=8, mat_idx=mat_metal, rot_y=math.pi * 0.5)
    for si in range(10):
        ang = math.pi * si / 10.0
        _bm_cyl(bm, 0.0035, 0.0035, radius * 1.92, 0.0, cy, cz, segs=4, mat_idx=mat_metal, rot_x=ang)


def _build_bicycle_mesh(name: str, frame_rgb: tuple[float, float, float], mats: MaterialPalette, is_cargo: bool = False) -> bpy.types.Mesh:
    """Build a realistic Dutch commuter bicycle or front-loading wooden cargo bike (faces -Y)
    with real bottom bracket housing and generous knee clearance behind the cargo box."""
    bm = bmesh.new()
    frame_mat = bpy.data.materials.new(f"{name}_frame")
    frame_mat.use_nodes = True
    bsdf = frame_mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*frame_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["Metallic"].default_value = 0.65

    if is_cargo:
        _bm_add_wheel(bm, cy=0.78, cz=0.34, radius=0.33, tyre_r=0.028, mat_tyre=1, mat_metal=2)
        _bm_add_wheel(bm, cy=-1.24, cz=0.25, radius=0.24, tyre_r=0.028, mat_tyre=1, mat_metal=2)
        # Low backbone beam + bottom bracket shell at (0.0, 0.08, 0.31)
        _bm_box(bm, 0.055, 1.88, 0.065, 0.0, -0.22, 0.31, mat_idx=0)
        _bm_cyl(bm, 0.030, 0.030, 0.10, 0.0, 0.08, 0.31, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
        # Angled seat tube from bottom bracket (0.08, 0.31) up to saddle (0.48, 0.96)
        _bm_cyl(bm, 0.020, 0.020, 0.72, 0.0, 0.28, 0.62, segs=10, mat_idx=0, rot_x=math.radians(30.0))
        _bm_box(bm, 0.16, 0.25, 0.06, 0.0, 0.48, 0.96, mat_idx=1)
        for sx in (-0.055, 0.055):
            _bm_cyl(bm, 0.013, 0.013, 0.62, sx, 0.58, 0.58, segs=6, mat_idx=0, rot_x=math.radians(-38.0))
            _bm_cyl(bm, 0.013, 0.013, 0.68, sx, 0.44, 0.33, segs=6, mat_idx=0, rot_x=math.pi * 0.5)
        # Steering column & swept handlebars cleanly ahead of knees
        _bm_cyl(bm, 0.020, 0.018, 0.82, 0.0, -0.18, 0.72, segs=10, mat_idx=0, rot_x=math.radians(10.0))
        _bm_cyl(bm, 0.015, 0.015, 0.58, 0.0, -0.14, 1.08, segs=10, mat_idx=2, rot_y=math.pi * 0.5)
        # Front-loading wooden cargo box cleanly forward (y = -0.48..-1.18, zero knee/pedal collision!)
        _bm_box(bm, 0.54, 0.70, 0.42, 0.0, -0.83, 0.54, mat_idx=3)
        _bm_box(bm, 0.58, 0.74, 0.045, 0.0, -0.83, 0.76, mat_idx=0)
    else:
        _bm_add_wheel(bm, cy=0.58, cz=0.34, radius=0.33, tyre_r=0.024, mat_tyre=1, mat_metal=2)
        _bm_add_wheel(bm, cy=-0.58, cz=0.34, radius=0.33, tyre_r=0.024, mat_tyre=1, mat_metal=2)
        # Bottom bracket shell at (0.0, -0.02, 0.31)
        _bm_cyl(bm, 0.028, 0.028, 0.10, 0.0, -0.02, 0.31, segs=12, mat_idx=2, rot_y=math.pi * 0.5)
        # Seat tube from (-0.02, 0.31) to (0.30, 0.92), top tube, down tube, head tube
        _bm_cyl(bm, 0.018, 0.018, 0.68, 0.0, 0.14, 0.61, segs=10, mat_idx=0, rot_x=math.radians(26.0))
        _bm_cyl(bm, 0.018, 0.018, 0.66, 0.0, -0.14, 0.75, segs=10, mat_idx=0, rot_x=math.radians(82.0))
        _bm_cyl(bm, 0.020, 0.020, 0.70, 0.0, -0.22, 0.54, segs=10, mat_idx=0, rot_x=math.radians(-48.0))
        _bm_cyl(bm, 0.018, 0.018, 0.74, 0.0, -0.48, 0.68, segs=10, mat_idx=0, rot_x=math.radians(16.0))
        for sx in (-0.05, 0.05):
            _bm_cyl(bm, 0.012, 0.012, 0.56, sx, 0.38, 0.56, segs=6, mat_idx=0, rot_x=math.radians(-40.0))
            _bm_cyl(bm, 0.012, 0.012, 0.58, sx, 0.28, 0.33, segs=6, mat_idx=0, rot_x=math.pi * 0.5)
        _bm_box(bm, 0.15, 0.24, 0.055, 0.0, 0.32, 0.96, mat_idx=1)
        _bm_cyl(bm, 0.014, 0.014, 0.56, 0.0, -0.40, 1.04, segs=10, mat_idx=2, rot_y=math.pi * 0.5)
        _bm_box(bm, 0.14, 0.34, 0.02, 0.0, 0.56, 0.72, mat_idx=2)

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
        ]
        parked_base = [
            (33.5, 22.6, 114.0, 0),
            (34.5, 23.0, 118.0, 1),
            (-25.4, 10.5, 82.0, 2),
            (-24.4, 10.4, 86.0, 0),
            (35.1, -3.7, 78.0, 1),
        ]
        moving_bike_specs = [
            (3, [(64.0, 1.8), (24.0, 4.6), (-22.0, 2.8), (-78.0, 12.2), (-118.0, 24.0)], 3.4, "m"),
            (2, [(-64.0, 9.6), (-92.0, 17.0), (-142.0, 31.0)], 3.0, "f"),
            (3, [(-8.0, 32.0), (1.0, 8.0), (12.0, -14.0), (24.0, -32.0)], 3.1, "m"),
        ]

        # --- Clip A: A8/A9/A10 Mature Robotics, Cable Conservation Rig on Royal Exchange Pediment,
        #             Open-Sided Pods, Larger Quadruped + Owner, and Underground Freight Lift ---
        # A9: Cable-suspended spider conservation rig right ON the Royal Exchange west pediment carvings!
        # (ZERO scissor lifts! Translucent mesh below, ground Portland replacement blocks at portico flank.)
        rob_state.heritage_rigs.append(
            robots.build_cable_conservation_rig(
                "ConRig_RoyalExchangePediment", rmats,
                rig_loc=(71.75, 24.40, 22.35),
                normal_xy=(-0.9838, -0.1791),
                cable_anchor_z=25.2,
                cable_spread_x=2.8,
                mesh_drop=2.0,
                ground_zone_loc=(70.8, 7.6, 0.0),
                phase=0.4,
                collection=rob_coll,
            )
        )
        # A8: Every humanoid service robot has a clear job & owner livery (ZERO idle robots!)
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_BankSweep", rmats, role="sweep", loc=(19.2, 9.2, 0.0), heading=1.2, livery="sage", phase=0.2, collection=rob_coll
            )
        )
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_PoultryCafeCrate", rmats, role="cafe_crate", loc=(-48.0, 11.2, 0.0), heading=0.0,
                waypoints=[(-48.0, 11.2), (-78.0, 16.5), (-102.0, 21.8)], speed=1.08, livery="ochre", phase=1.1, collection=rob_coll
            )
        )
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_BankCompanion", rmats, role="walk_companion", loc=companion_path_a[0] + (0.0,), heading=0.0,
                waypoints=companion_path_a, speed=1.02, livery="ochre", phase=0.5, collection=rob_coll
            )
        )
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_CafeServer", rmats, role="serve_table", loc=(-16.5, -13.2, 0.0), heading=-2.2, livery="ochre", phase=0.8, collection=rob_coll
            )
        )
        # A10: Larger (~1.18 m) fabric-skirted quadruped porter walking right beside its human owner!
        rob_state.quadrupeds.append(
            robots.build_quadruped_porter(
                "QuadPorter_Bank", rmats, waypoints=quad_path_a, speed=1.16, phase=0.7, livery="sage", collection=rob_coll
            )
        )
        # A10: Flush building-side underground freight lift (Poultry north arcade) + single courier unloading nearby
        robots.build_freight_lift(
            "FreightLift_Poultry", rmats, loc=(-96.0, 20.6, 0.0), heading=math.radians(16.0), lift_z=0.56, collection=rob_coll
        )
        rob_state.delivery_bots.append(
            robots.build_delivery_bot(
                "DeliveryBot_0", rmats, waypoints=[(-94.0, 18.8), (-64.0, 11.5), (-34.0, 6.2)], speed=1.12, livery="sage", collection=rob_coll
            )
        )
        # A10: Open-sided symmetric autonomous passenger pods (NO windscreen, NO bonnet!):
        # Pod A0 carries an elderly passenger; Pod A1 carries a passenger + woven luggage!
        pod_lane_a = [(62.0, 0.4), (28.0, 3.2), (-6.0, 2.2), (-46.0, 4.8), (-92.0, 15.2)]
        robots.build_guided_lane_strip("GuidedLane_BankPoultry", pod_lane_a, rmats, collection=rob_coll)
        rob_state.pods.append(
            robots.build_passenger_pod(
                "PassengerPod_A0", rmats, waypoints=[(44.0, 1.8), (24.0, 3.2), (-6.0, 2.2), (-46.0, 4.8), (-92.0, 15.2)],
                speed=1.65, livery="warm", seed=410, with_passengers=True, with_luggage=False, collection=rob_coll
            )
        )
        rob_state.pods.append(
            robots.build_passenger_pod(
                "PassengerPod_A1", rmats, waypoints=[(-4.0, 2.2), (-46.0, 4.8), (-92.0, 15.2), (-124.0, 24.5)],
                speed=1.62, livery="sage", seed=422, with_passengers=True, with_luggage=True, collection=rob_coll
            )
        )

    elif clip_u == "B":
        pair_cheap_e = [(-336.0, 82.8), (-300.0, 73.2), (-278.0, 67.2)]
        pair_cheap_s = [(-306.0, 68.5), (-340.0, 78.2), (-380.0, 89.2)]
        pair_family_b = [(-322.0, 83.2), (-358.0, 93.2), (-396.0, 103.5)]
        quad_path_b = [(-362.0, 83.2), (-322.0, 72.2), (-290.0, 63.5)]
        walker_specs = [
            # Close opposing pair walking EAST toward camera along Cheapside
            (pair_cheap_e, 1.24, "f", "young", "caucasian", True, None, "parasol"),
            (_pair_offset(pair_cheap_e, 0.78), 1.24, "m", "middle", "asian", False, None, "backpack"),
            # South Cheapside footway heading west past St Mary-le-Bow (with parasol)
            (pair_cheap_s, 1.20, "f", "young", "african", True, None, "parasol"),
            (_pair_offset(pair_cheap_s, -0.76), 1.20, "f", "middle", "african", False, None, "tote_l"),
            # Older woman with visible leg-brace Gait Exoskeleton!
            ([(-358.0, 82.0), (-326.0, 72.5), (-296.0, 63.8)], 1.12, "f", "old", "caucasian", False, "gait", None),
            # Human owner walking right beside the A10 1.2 m fabric-skirted quadruped porter!
            (_pair_offset(quad_path_b, 0.90), 1.15, "m", "middle", "mixed_ac", False, None, "satchel"),
            # Bow Churchyard & west side of St Mary-le-Bow + Porter with Carry Exo
            ([(-331.0, 64.0), (-333.5, 74.0), (-352.0, 82.5)], 1.18, "f", "young", "asian", True, None, "parasol"),
            ([(-342.0, 66.5), (-331.0, 70.5), (-312.0, 66.5)], 1.14, "m", "middle", "caucasian", False, "carry", "exo_crate"),
            # Family (parent + child) strolling west down Cheapside north side
            (pair_family_b, 1.18, "m", "middle", "caucasian", False, None, "backpack"),
            (_pair_offset(pair_family_b, 0.68), 1.18, "f", "child", "caucasian", False, None, "none"),
            ([(-335.0, 86.2), (-372.0, 96.5), (-408.0, 106.2)], 1.26, "f", "middle", "mixed_sc", True, None, "parasol"),
            ([(-348.0, 84.5), (-384.0, 94.5), (-418.0, 103.8)], 1.16, "m", "old", "african", False, None, "none"),
            ([(-398.0, 102.0), (-366.0, 93.2), (-336.0, 85.2)], 1.26, "m", "young", "asian", False, None, "backpack_coffee"),
            ([(-412.0, 100.5), (-376.0, 90.8), (-344.0, 82.2)], 1.28, "f", "young", "caucasian", False, None, "satchel"),
            ([(-388.0, 91.5), (-354.0, 82.0), (-324.0, 73.8)], 1.20, "m", "middle", "caucasian", False, None, "none"),
            ([(-364.0, 88.5), (-404.0, 99.5)], 1.30, "f", "young", "african", False, None, "tote_l"),
        ]
        chosen_indices = [1, 2, 3, 4, 5, 9, 13]
        standing_specs = [
            (-318.2, 69.2, 2.8, "f", "middle", "caucasian"),
            (-317.2, 69.5, -0.3, "m", "middle", "asian"),
            (-333.5, 72.8, 0.4, "f", "young", "african"),
            (-349.0, 91.2, 2.2, "m", "young", "caucasian"),
        ]
        parked_base = [
            (-302.0, 80.3, 75.0, 0),
            (-301.0, 80.1, 78.0, 1),
            (-336.5, 72.3, 72.0, 2),
            (-335.5, 72.1, 76.0, 0),
            (-366.0, 96.0, 74.0, 1),
        ]
        moving_bike_specs = [
            (3, [(-318.0, 74.2), (-362.0, 86.2), (-422.0, 102.5)], 3.2, "m"),
            (2, [(-402.0, 94.5), (-352.0, 80.5), (-310.0, 69.5), (-268.0, 58.2)], 3.1, "f"),
            (0, [(-336.0, 79.5), (-384.0, 92.5), (-436.0, 106.8)], 3.3, "m"),
        ]

        # --- Clip B: A8/A9/A10 Robotics, Cable Conservation Rig on St Mary-le-Bow Tower, Freight Lift ---
        # A9: Cable-suspended spider conservation rig on Wren's St Mary-le-Bow north tower masonry!
        rob_state.heritage_rigs.append(
            robots.build_cable_conservation_rig(
                "ConRig_BowTower", rmats,
                rig_loc=(-317.61, 66.37, 12.2),
                normal_xy=(0.2295, 0.9733),
                cable_anchor_z=19.8,
                cable_spread_x=2.6,
                mesh_drop=2.2,
                ground_zone_loc=(-315.4, 67.4, 0.0),
                phase=0.8,
                collection=rob_coll,
            )
        )
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_BowWaterer", rmats, role="water_bed", loc=(-326.2, 71.8, 0.0), heading=0.4, livery="sage", phase=0.5, collection=rob_coll
            )
        )
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_CheapCafeCrate", rmats, role="cafe_crate", loc=(-328.0, 84.5, 0.0), heading=0.0,
                waypoints=[(-328.0, 84.5), (-368.0, 95.5), (-404.0, 105.0)], speed=1.10, livery="ochre", phase=1.4, collection=rob_coll
            )
        )
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_BowServer", rmats, role="serve_table", loc=(-332.0, 72.2, 0.0), heading=2.4, livery="ochre", phase=0.3, collection=rob_coll
            )
        )
        rob_state.quadrupeds.append(
            robots.build_quadruped_porter(
                "QuadPorter_Cheapside", rmats, waypoints=quad_path_b, speed=1.15, phase=0.3, livery="sage", collection=rob_coll
            )
        )
        # A10: Flush underground freight lift beside Cheapside north arcade + 1 unloading delivery bot
        robots.build_freight_lift(
            "FreightLift_Cheapside", rmats, loc=(-344.5, 91.5, 0.0), heading=math.radians(15.0), lift_z=0.56, collection=rob_coll
        )
        rob_state.delivery_bots.append(
            robots.build_delivery_bot(
                "DeliveryBot_B0", rmats, waypoints=[(-342.0, 89.2), (-320.0, 82.8), (-296.0, 76.2)], speed=1.12, livery="warm", collection=rob_coll
            )
        )
        pod_lane_b = [(-310.0, 75.5), (-356.0, 88.2), (-418.0, 105.2)]
        robots.build_guided_lane_strip("GuidedLane_Cheapside", pod_lane_b, rmats, collection=rob_coll)
        rob_state.pods.append(
            robots.build_passenger_pod(
                "PassengerPod_B0", rmats, waypoints=pod_lane_b, speed=1.65, livery="warm", seed=510, with_passengers=True, with_luggage=False, collection=rob_coll
            )
        )
        rob_state.pods.append(
            robots.build_passenger_pod(
                "PassengerPod_B1", rmats, waypoints=[(-406.0, 97.2), (-352.0, 82.2), (-298.0, 67.5)], speed=1.60, livery="sage", seed=524, with_passengers=True, with_luggage=True, collection=rob_coll
            )
        )

    elif clip_u == "C":
        pair_chyd = [(-618.0, 102.8), (-594.0, 104.2), (-574.0, 104.6)]
        pair_family_c = [(-574.0, 99.0), (-580.0, 89.5), (-589.0, 81.5), (-602.0, 92.5)]
        quad_path_c = [(-552.0, 122.0), (-590.0, 119.5), (-632.0, 116.2)]
        walker_specs = [
            # Opposing pair strolling EAST toward camera along the main churchyard garden walk
            (pair_chyd, 1.16, "f", "young", "caucasian", True, None, "parasol"),
            (_pair_offset(pair_chyd, 0.78), 1.16, "m", "young", "mixed_ac", False, None, "backpack"),
            # Strolling west ahead along main garden walk (with parasol)
            ([(-584.0, 103.8), (-598.0, 104.8), (-620.0, 102.4), (-646.0, 101.8)], 1.22, "f", "middle", "asian", True, None, "parasol"),
            # Older woman with visible leg-brace Gait Exoskeleton!
            ([(-589.5, 105.6), (-606.0, 102.8), (-628.0, 101.8), (-654.0, 102.0)], 1.10, "f", "old", "caucasian", False, "gait", None),
            # Family (mother + child + father) strolling past St Paul's East Apse
            (pair_family_c, 1.14, "f", "middle", "african", False, None, "tote_l"),
            (_pair_offset(pair_family_c, 0.68), 1.14, "f", "child", "african", False, None, "none"),
            ([(-588.0, 82.0), (-578.5, 90.0), (-572.5, 99.5)], 1.20, "m", "young", "caucasian", False, None, "satchel"),
            ([(-604.0, 93.5), (-589.0, 82.0), (-583.0, 62.0)], 1.22, "m", "middle", "asian", False, None, "backpack"),
            # North churchyard path around St Paul's Cross & North Transept
            ([(-603.5, 96.5), (-613.0, 101.4), (-642.0, 101.8), (-656.0, 102.0)], 1.28, "m", "young", "caucasian", False, None, "phone_r"),
            ([(-655.0, 102.2), (-628.0, 101.8), (-605.0, 102.2)], 1.20, "f", "old", "caucasian", True, None, "parasol"),
            ([(-612.0, 102.8), (-603.5, 94.5), (-591.0, 83.5)], 1.18, "f", "young", "mixed_sc", False, None, "coffee_r"),
            ([(-648.0, 101.5), (-618.0, 101.8)], 1.22, "m", "middle", "african", False, None, "satchel"),
            # Outer St Paul's Churchyard north pedestrian walk (Porter with Carry Exo + Quadruped owner!)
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
            (-616.0, 101.8, -2.6, "m", "young", "mixed_sc"),
        ]
        parked_base = [
            (-555.0, 126.8, 78.0, 2),
            (-554.0, 126.6, 82.0, 0),
            (-569.0, 122.8, 86.0, 1),
            (-570.0, 122.7, 88.0, 0),
            (-536.2, 98.0, 18.0, 1),
        ]
        moving_bike_specs = [
            (3, [(-548.0, 82.0), (-555.0, 118.0), (-562.0, 148.0)], 3.2, "m"),
            (2, [(-562.0, 120.8), (-604.0, 117.8), (-656.0, 113.5)], 3.1, "f"),
            (3, [(-652.0, 114.2), (-602.0, 118.5), (-556.0, 121.0)], 3.0, "m"),
        ]

        # --- Clip C: A9 Cable Conservation Rig on St Paul's Choir Entablature, B8-Fixed Watering Robot ---
        rob_state.heritage_rigs.append(
            robots.build_cable_conservation_rig(
                "ConRig_StPaulsChoir", rmats,
                rig_loc=(-618.14, 72.48, 24.2),
                normal_xy=(-0.107, 0.994),
                cable_anchor_z=31.8,
                cable_spread_x=3.0,
                mesh_drop=2.2,
                ground_zone_loc=(-616.5, 76.2, 0.0),
                phase=1.1,
                collection=rob_coll,
            )
        )
        # B8 FIX: Placed cleanly on the bound-stone churchyard path (Z=0.0) outside the raised meadow kerb
        # and clear of all benches/sitters, watering the lavender/thyme border!
        rob_state.humanoids.append(
            robots.build_humanoid_robot(
                "HumRob_ChydWaterer", rmats, role="water_bed", loc=(-581.8, 102.6, 0.0), heading=0.25, livery="sage", phase=0.9, collection=rob_coll
            )
        )
        rob_state.quadrupeds.append(
            robots.build_quadruped_porter(
                "QuadPorter_NewChange", rmats, waypoints=quad_path_c, speed=1.16, phase=0.5, livery="sage", collection=rob_coll
            )
        )
        rob_state.delivery_bots.append(
            robots.build_delivery_bot(
                "DeliveryBot_C0", rmats, waypoints=[(-622.0, 117.0), (-584.0, 120.0), (-552.0, 122.5)], speed=1.12, livery="warm", collection=rob_coll
            )
        )
        pod_lane_c = [(-548.0, 95.0), (-554.0, 122.0), (-594.0, 120.8), (-642.0, 117.0)]
        robots.build_guided_lane_strip("GuidedLane_StPaulsOuter", pod_lane_c, rmats, collection=rob_coll)
        rob_state.pods.append(
            robots.build_passenger_pod(
                "PassengerPod_C0", rmats, waypoints=pod_lane_c, speed=1.62, livery="warm", seed=610, with_passengers=True, with_luggage=False, collection=rob_coll
            )
        )
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    seed_off = 0 if clip_u == "A" else (1000 if clip_u == "B" else 2000)

    # 1. Build diverse walking pedestrians (CMU mocap animated!)
    for wi, (wps, spd, sex, age_grp, race, parasol, exo_k, cry) in enumerate(walker_specs):
        h_scale = rng.uniform(0.96, 1.05)
        hum = humans.build_human(
            f"Walker_{wi:02d}",
            seed=300 + seed_off + wi * 17,
            loc=(wps[0][0], wps[0][1], 0.0),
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
        walkers.append(MovingWalker(human=hum, waypoints=wps, speed=spd, phase_offset=rng.uniform(0.0, 2.0 * math.pi)))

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

    # 3. Standing conversing groups/pairs (animated idle breathing, gestures & head turns)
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
            allow_hat=(sti == 2),
            carry=rng.choice(("none", "coffee_r", "satchel", "tote_l")),
            collection=coll,
        )
        idlers.append(IdlePerson(human=hum, kind="standing", variant=sti))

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

    # 5. Bicycles & front-loading wooden cargo bikes with MakeHuman riders
    bike_sage = _build_bicycle_mesh("Proto_Bike_Sage", (0.14, 0.28, 0.22), mats, is_cargo=False)
    bike_navy = _build_bicycle_mesh("Proto_Bike_Navy", (0.08, 0.14, 0.26), mats, is_cargo=False)
    bike_rust = _build_bicycle_mesh("Proto_Bike_Rust", (0.44, 0.16, 0.11), mats, is_cargo=False)
    cargo_bike = _build_bicycle_mesh("Proto_CargoBike", (0.12, 0.18, 0.15), mats, is_cargo=True)
    bike_pool = (bike_sage, bike_navy, bike_rust, cargo_bike)

    for pi, (bx, by, rdeg, bi) in enumerate(parked_base):
        bobj = bpy.data.objects.new(f"ParkedBike_{pi}", bike_pool[bi])
        bobj.location = (bx, by, 0.0)
        bobj.rotation_euler = (0.0, math.radians(6.0), math.radians(rdeg))
        link_obj(bobj, coll)

    crank_mesh = _build_crank_mesh("Proto_BikeCrank", mats)
    for ci, (bi, wps, spd, sex) in enumerate(moving_bike_specs):
        bmesh_data = bike_pool[bi]
        is_cargo = (bmesh_data == cargo_bike)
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
            allow_hat=False,
            carry="backpack",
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
