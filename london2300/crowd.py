"""Living 2300 street crowd: walking, standing, and seated summer pedestrians, city bicycles,
front-loading wooden cargo bikes, and small, low autonomous delivery robots.

Deterministic per-frame animation hook `animate_street_life(...)` supports arbitrary frame jumps,
headless multi-worker rendering, and Cycles 180-degree motion blur.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import bmesh
import bpy

from . import humans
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


def _bm_add_wheel(bm, cy: float, cz: float, radius: float, tyre_r: float, mat_tyre: int, mat_metal: int, n_segs: int = 20):
    """Build a realistic spoked bicycle wheel in the YZ plane (rolls along -Y forward)."""
    # Outer tyre ring (torus-like segmented tube)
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
    # Hub + 8 fine metallic spokes
    _bm_cyl(bm, 0.024, 0.024, 0.08, 0.0, cy, cz, segs=8, mat_idx=mat_metal, rot_y=math.pi * 0.5)
    for si in range(8):
        ang = math.pi * si / 8.0
        _bm_cyl(bm, 0.004, 0.004, radius * 1.92, 0.0, cy, cz, segs=4, mat_idx=mat_metal, rot_x=ang)


def _build_bicycle_mesh(name: str, frame_rgb: tuple[float, float, float], mats: MaterialPalette, is_cargo: bool = False) -> bpy.types.Mesh:
    """Build a realistic Dutch commuter bicycle or front-loading wooden cargo bike (faces -Y)."""
    bm = bmesh.new()
    # Slots: 0=frame_mat, 1=robot_rubber (tyres/grips/saddle), 2=bronze_satin (spokes/bars), 3=bench_timber (cargo box)
    frame_mat = bpy.data.materials.new(f"{name}_frame")
    frame_mat.use_nodes = True
    bsdf = frame_mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*frame_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["Metallic"].default_value = 0.65

    if is_cargo:
        # Front-loading Bakfiets-style cargo bike (total length ~2.25 m, faces -Y)
        _bm_add_wheel(bm, cy=0.72, cz=0.34, radius=0.33, tyre_r=0.028, mat_tyre=1, mat_metal=2)
        _bm_add_wheel(bm, cy=-1.05, cz=0.25, radius=0.24, tyre_r=0.028, mat_tyre=1, mat_metal=2)
        # Low cargo backbone frame
        _bm_box(bm, 0.055, 1.65, 0.065, 0.0, -0.15, 0.32, mat_idx=0)
        # Seat tube + saddle
        _bm_cyl(bm, 0.022, 0.020, 0.62, 0.0, 0.42, 0.62, segs=8, mat_idx=0, rot_x=math.radians(14.0))
        _bm_box(bm, 0.16, 0.25, 0.06, 0.0, 0.49, 0.96, mat_idx=1)
        # Rear stays
        for sx in (-0.06, 0.06):
            _bm_cyl(bm, 0.014, 0.014, 0.56, sx, 0.58, 0.55, segs=6, mat_idx=0, rot_x=math.radians(-42.0))
        # Upright steerer & swept city handlebars
        _bm_cyl(bm, 0.022, 0.020, 0.85, 0.0, -0.06, 0.72, segs=8, mat_idx=0, rot_x=math.radians(12.0))
        _bm_cyl(bm, 0.015, 0.015, 0.58, 0.0, -0.02, 1.12, segs=8, mat_idx=2, rot_y=math.pi * 0.5)
        # Slatted engineered-timber front cargo box
        _bm_box(bm, 0.58, 0.82, 0.44, 0.0, -0.58, 0.58, mat_idx=3)
        _bm_box(bm, 0.62, 0.86, 0.045, 0.0, -0.58, 0.81, mat_idx=0)
    else:
        # Classic London upright city bicycle (faces -Y, wheelbase 1.06 m)
        _bm_add_wheel(bm, cy=0.53, cz=0.34, radius=0.33, tyre_r=0.024, mat_tyre=1, mat_metal=2)
        _bm_add_wheel(bm, cy=-0.53, cz=0.34, radius=0.33, tyre_r=0.024, mat_tyre=1, mat_metal=2)
        # Diamond/step-through tubular frame
        _bm_cyl(bm, 0.018, 0.018, 0.58, 0.0, 0.14, 0.60, segs=8, mat_idx=0, rot_x=math.radians(16.0))   # seat tube
        _bm_cyl(bm, 0.018, 0.018, 0.60, 0.0, -0.14, 0.74, segs=8, mat_idx=0, rot_x=math.radians(82.0))  # top tube
        _bm_cyl(bm, 0.020, 0.020, 0.68, 0.0, -0.14, 0.52, segs=8, mat_idx=0, rot_x=math.radians(-48.0)) # down tube
        _bm_cyl(bm, 0.018, 0.018, 0.72, 0.0, -0.45, 0.68, segs=8, mat_idx=0, rot_x=math.radians(16.0))  # fork/head tube
        for sx in (-0.05, 0.05):
            _bm_cyl(bm, 0.012, 0.012, 0.48, sx, 0.34, 0.52, segs=6, mat_idx=0, rot_x=math.radians(-42.0))
            _bm_cyl(bm, 0.012, 0.012, 0.44, sx, 0.34, 0.34, segs=6, mat_idx=0, rot_x=math.pi * 0.5)
        # Saddle & swept handlebars
        _bm_box(bm, 0.15, 0.24, 0.055, 0.0, 0.22, 0.94, mat_idx=1)
        _bm_cyl(bm, 0.014, 0.014, 0.54, 0.0, -0.40, 1.03, segs=8, mat_idx=2, rot_y=math.pi * 0.5)
        # Subtle rear luggage rack + pannier
        _bm_box(bm, 0.14, 0.34, 0.02, 0.0, 0.52, 0.72, mat_idx=2)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(frame_mat)
    mesh.materials.append(mats.robot_rubber)
    mesh.materials.append(mats.bronze_satin)
    mesh.materials.append(mats.bench_timber)
    return mesh


def _build_delivery_robot_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Grounded, non-sci-fi 2300 low autonomous delivery robot (~0.70 m x 0.46 m x 0.50 m, 6-wheeled):
    matte warm-grey composite cargo shell, dark charcoal sensor visor, rubber tyres — zero glowing neon."""
    bm = bmesh.new()
    # Slots: 0=robot_body (matte off-white/warm grey), 1=robot_trim (dark charcoal sensor band & bumper), 2=robot_rubber (6 tyres)
    # Lower chassis deck
    _bm_box(bm, 0.40, 0.64, 0.12, 0.0, 0.0, 0.16, mat_idx=1)
    # Tapered rounded upper cargo lid (bevelled cleanly so it looks industrial & real)
    ret = bmesh.ops.create_cube(bm, size=1.0)
    for v in ret["verts"]:
        # Taper top slightly inward
        taper = 0.86 if v.co.z > 0 else 1.0
        v.co.x = v.co.x * 0.44 * taper
        v.co.y = v.co.y * 0.68 * taper
        v.co.z = 0.35 + v.co.z * 0.27
    # Front matte sensor visor bar (-Y forward)
    _bm_box(bm, 0.34, 0.05, 0.08, 0.0, -0.33, 0.32, mat_idx=1)
    # Subtle recessed cargo lid seam line
    _bm_box(bm, 0.41, 0.62, 0.025, 0.0, 0.0, 0.46, mat_idx=1)
    # 6 sturdy independent rubber wheels (3 per side)
    for sx in (-0.23, 0.23):
        for wy in (-0.22, 0.0, 0.22):
            _bm_cyl(bm, 0.095, 0.095, 0.055, sx, wy, 0.095, segs=14, mat_idx=2, rot_y=math.pi * 0.5)
            _bm_cyl(bm, 0.045, 0.045, 0.062, sx, wy, 0.095, segs=10, mat_idx=1, rot_y=math.pi * 0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_DeliveryRobot")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.robot_body)
    mesh.materials.append(mats.robot_trim)
    mesh.materials.append(mats.robot_rubber)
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
        """Return (x, y, heading_rad, dist_traveled) along ping-pong / linear route."""
        dist = self.speed * t
        # Smooth ping-pong if route ends before clip finishes
        cycle = dist % (2.0 * self.total_len)
        if cycle <= self.total_len:
            s = cycle
            reverse = False
        else:
            s = 2.0 * self.total_len - cycle
            reverse = True

        acc = 0.0
        for i, sl in enumerate(self.seg_lens):
            if s <= acc + sl or i == len(self.seg_lens) - 1:
                u = max(0.0, min(1.0, (s - acc) / max(sl, 1e-6)))
                p0, p1 = self.waypoints[i], self.waypoints[i + 1]
                x = p0[0] + (p1[0] - p0[0]) * u
                y = p0[1] + (p1[1] - p0[1]) * u
                dx = (p0[0] - p1[0]) if reverse else (p1[0] - p0[0])
                dy = (p0[1] - p1[1]) if reverse else (p1[1] - p0[1])
                # Local human faces -Y -> heading angle where rotated -Y aligns with (dx, dy):
                # rotated (0, -1) = (sin(h), -cos(h)) => h = atan2(dx, -dy)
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
                # Local bike & robot face -Y -> heading = atan2(dx, -dy)
                heading = math.atan2(dx, -dy)
                return x, y, heading, dist
            acc += sl
        return self.waypoints[0][0], self.waypoints[0][1], 0.0, dist


@dataclass
class StreetLife:
    walkers: list[MovingWalker]
    vehicles: list[MovingVehicle]


def build_crowd_and_vehicles(
    mats: MaterialPalette,
    seating_spots: list[tuple[float, float, float]],
    clip: str = "A",
) -> tuple[bpy.types.Collection, StreetLife]:
    """Populate the active clip's streetscape with summer pedestrians (walking, standing, seated),
    bicycles, cargo bikes, and low autonomous delivery robots.

    All pedestrian paths are curated to stay >= 7-9 m from the camera when in view, avoiding
    any close-up CG giveaways while filling the streetscape with natural human scale and life.
    """
    coll = get_collection("Crowd")
    clip_u = clip.upper()
    rng = random.Random(23007 if clip_u == "A" else (23019 if clip_u == "B" else 23029))

    walkers: list[MovingWalker] = []
    vehicles: list[MovingVehicle] = []

    if clip_u == "A":
        walker_specs = [
            ([(28.0, 21.5), (56.0, 34.5)], 1.28, "f", False),
            ([(52.0, 31.8), (22.0, 18.2)], 1.32, "m", False),
            ([(36.5, 24.0), (16.0, 15.0)], 1.18, "f", True),
            ([(48.0, 22.5), (66.0, 24.0), (70.0, 12.0)], 1.25, "m", False),
            ([(64.0, 14.5), (42.0, 18.5), (24.0, 12.0)], 1.35, "f", False),
            ([(50.0, 15.0), (54.0, 29.0)], 1.22, "m", False),
            ([(55.0, -1.5), (22.0, 2.5), (4.0, 1.5)], 1.34, "f", False),
            ([(16.0, -1.8), (48.0, -2.8)], 1.26, "m", False),
            ([(-15.0, -4.5), (0.0, -8.5), (15.0, -15.5)], 1.24, "f", True),
            ([(12.0, -14.0), (-6.0, -5.8), (-16.5, -2.5)], 1.24, "m", False),
            ([(-54.0, 10.2), (-86.0, 17.5), (-112.0, 24.5)], 1.32, "m", False),
            ([(-98.0, 18.0), (-74.0, 12.2), (-58.0, 9.2)], 1.26, "f", False),
            ([(-62.0, 5.2), (-82.0, 11.4), (-106.0, 18.5)], 1.22, "f", False),
            ([(-104.0, 21.2), (-78.0, 14.4), (-62.0, 10.5)], 1.30, "m", False),
            ([(-58.0, -5.0), (-78.0, -11.0)], 1.20, "m", False),
            ([(-76.0, 5.8), (-56.0, -0.5)], 1.24, "f", False),
        ]
        chosen_indices = [0, 2, 3, 5, 8, 10, 12]
        standing_specs = [
            (56.8, 16.5, 2.1, "m"),
            (55.9, 17.1, -1.0, "f"),
            (-50.0, 11.4, 2.5, "f"),
            (-73.5, 5.2, 0.4, "m"),
        ]
        parked_base = [
            (33.5, 22.6, 114.0, 0),
            (34.5, 23.0, 118.0, 1),
            (-25.4, 10.5, 82.0, 2),
            (-24.4, 10.4, 86.0, 0),
            (35.1, -3.7, 78.0, 1),
        ]
        moving_bike_specs = [
            (3, [(66.0, 2.2), (24.0, 5.2), (-22.0, 3.4), (-78.0, 12.6), (-118.0, 24.5)], 3.4, "m"),
            (2, [(-64.0, 9.6), (-92.0, 17.0), (-142.0, 31.0)], 3.0, "f"),
            (3, [(-8.0, 32.0), (1.0, 8.0), (12.0, -14.0), (24.0, -32.0)], 3.1, "m"),
        ]
        robot_specs = [
            ([(20.0, 8.2), (44.0, 5.5), (68.0, 1.5)], 1.22),
            ([(-14.0, 7.6), (-44.0, 8.4), (-78.0, 16.5)], 1.28),
            ([(-58.0, 1.4), (-32.0, 0.8), (-10.0, -2.0), (10.0, -8.5)], 1.18),
        ]
    elif clip_u == "B":
        # Clip B camera walks (-290, 72.0) -> (-323, 81.2) along north-centre of Cheapside.
        # Keep walkers on south pavement, Bow Churchyard, and well ahead/behind along Cheapside!
        walker_specs = [
            # South Cheapside footway heading west past St Mary-le-Bow (10-35m from camera!)
            ([(-306.0, 68.5), (-340.0, 78.2), (-380.0, 89.2)], 1.26, "f", True),   # summer parasol!
            ([(-316.0, 69.2), (-356.0, 80.5), (-394.0, 91.0)], 1.32, "m", False),
            ([(-358.0, 82.0), (-326.0, 72.5), (-296.0, 63.8)], 1.24, "f", False),
            ([(-378.0, 88.0), (-342.0, 78.0), (-310.0, 69.0)], 1.30, "m", False),
            # Bow Churchyard & west side of St Mary-le-Bow
            ([(-331.0, 64.0), (-333.5, 74.0), (-352.0, 82.5)], 1.20, "f", False),
            ([(-342.0, 66.5), (-331.0, 70.5), (-312.0, 66.5)], 1.22, "m", False),
            # Ahead down Cheapside north & centre (starts >= 22m ahead so never crowds lens!)
            ([(-322.0, 83.2), (-358.0, 93.2), (-396.0, 103.5)], 1.34, "m", False),
            ([(-335.0, 86.2), (-372.0, 96.5), (-408.0, 106.2)], 1.28, "f", False),
            ([(-348.0, 84.5), (-384.0, 94.5), (-418.0, 103.8)], 1.25, "f", True),  # parasol further down Cheapside
            ([(-398.0, 102.0), (-366.0, 93.2), (-336.0, 85.2)], 1.28, "m", False),
            ([(-412.0, 100.5), (-376.0, 90.8), (-344.0, 82.2)], 1.30, "f", False),
            ([(-388.0, 91.5), (-354.0, 82.0), (-324.0, 73.8)], 1.22, "m", False),
            # Mid-west Cheapside depth crowd (45-100m ahead)
            ([(-364.0, 88.5), (-404.0, 99.5)], 1.32, "f", False),
            ([(-402.0, 96.5), (-362.0, 85.8)], 1.26, "m", False),
            ([(-375.0, 96.8), (-418.0, 108.5)], 1.24, "m", False),
            ([(-424.0, 104.5), (-386.0, 94.0)], 1.28, "f", False),
        ]
        chosen_indices = [1, 2, 3, 4, 5, 9, 13]
        standing_specs = [
            (-318.2, 69.2, 2.8, "f"),    # admiring St Mary-le-Bow doorway
            (-317.2, 69.5, -0.3, "m"),   # companion chatting outside doorway
            (-333.5, 72.8, 0.4, "f"),    # near Bow Churchyard fountain
            (-349.0, 91.2, 2.2, "m"),    # outside Cheapside café
        ]
        parked_base = [
            (-302.0, 80.3, 75.0, 0),
            (-301.0, 80.1, 78.0, 1),
            (-336.5, 72.3, 72.0, 2),
            (-335.5, 72.1, 76.0, 0),
            (-366.0, 96.0, 74.0, 1),
        ]
        moving_bike_specs = [
            # Cargo bike gliding west down Cheapside well ahead of camera
            (3, [(-318.0, 74.2), (-362.0, 86.2), (-422.0, 102.5)], 3.2, "m"),
            # Commuter cyclist heading east along Cheapside south carriageway (stays >= 8m laterally from camera!)
            (2, [(-402.0, 94.5), (-352.0, 80.5), (-310.0, 69.5), (-268.0, 58.2)], 3.1, "f"),
            # Second commuter cyclist gliding west ahead
            (0, [(-336.0, 79.5), (-384.0, 92.5), (-436.0, 106.8)], 3.3, "m"),
        ]
        robot_specs = [
            # Robot 0: rolling east along south Cheapside margin past St Mary-le-Bow
            ([(-356.0, 79.2), (-322.0, 70.0), (-292.0, 62.0)], 1.20),
            # Robot 1: rolling west ahead down Cheapside north margin
            ([(-316.0, 82.0), (-354.0, 92.2), (-394.0, 103.0)], 1.26),
            # Robot 2: rolling west along Cheapside south margin further ahead
            ([(-342.0, 76.5), (-378.0, 86.5), (-416.0, 97.2)], 1.18),
        ]
    elif clip_u == "C":
        # Clip C camera walks (-564.8, 114.8) -> (-567.2, 112.4) -> (-572.1, 105.0) -> (-589.7, 105.8) -> (-598, 103.6).
        # Busy summer morning in St Paul's Churchyard: walkers on garden paths & north walk,
        # people relaxing on benches & sunlit lawns, standing visitors, cyclists & robots outside the railings!
        walker_specs = [
            # Strolling ahead along the main NE churchyard garden path (stays >= 11m ahead of camera!)
            ([(-581.0, 103.8), (-596.0, 104.8), (-618.0, 102.4), (-646.0, 101.8)], 1.28, "f", True),   # cream parasol!
            ([(-585.5, 105.6), (-604.0, 102.8), (-628.0, 101.8), (-654.0, 102.0)], 1.32, "m", False),
            ([(-591.0, 104.6), (-606.0, 96.5), (-618.0, 94.0)], 1.22, "f", False),
            ([(-638.0, 102.2), (-612.0, 102.6), (-600.0, 103.6)], 1.24, "m", False),
            # Curving east-south garden path (way/1256749260 -> way/100684533) past the East Apse!
            ([(-573.5, 99.0), (-579.0, 89.5), (-588.5, 81.5), (-602.0, 92.5)], 1.26, "f", False),
            ([(-588.0, 82.0), (-578.5, 90.0), (-572.5, 99.5)], 1.22, "m", False),
            ([(-584.5, 68.0), (-588.5, 81.5), (-603.0, 94.5)], 1.28, "f", True),  # parasol near Choir!
            ([(-604.0, 93.5), (-589.0, 82.0), (-583.0, 62.0)], 1.25, "m", False),
            # North churchyard path around St Paul's Cross & North Transept
            ([(-603.5, 96.5), (-613.0, 101.4), (-642.0, 101.8), (-656.0, 102.0)], 1.30, "m", False),
            ([(-655.0, 102.2), (-628.0, 101.8), (-605.0, 102.2)], 1.26, "f", False),
            ([(-612.0, 102.8), (-603.5, 94.5), (-591.0, 83.5)], 1.20, "f", False),
            ([(-648.0, 101.5), (-618.0, 101.8)], 1.24, "m", False),
            # Outer St Paul's Churchyard north pedestrian walk (outside the wrought-iron railings!)
            ([(-566.0, 120.2), (-600.0, 118.2), (-642.0, 114.5)], 1.32, "m", False),
            ([(-638.0, 115.2), (-598.0, 118.8), (-562.0, 120.5)], 1.28, "f", True),  # parasol outside railings!
            ([(-578.0, 119.5), (-616.0, 116.5), (-654.0, 113.8)], 1.26, "f", False),
            ([(-626.0, 116.0), (-588.0, 119.2), (-558.0, 120.8)], 1.30, "m", False),
            # New Change & east churchyard perimeter (kept cleanly east/north of start point (-557.5, 118.2))
            ([(-550.0, 102.0), (-553.0, 116.0), (-558.0, 134.0)], 1.28, "m", False),
            ([(-564.0, 134.0), (-568.0, 122.0), (-590.0, 119.8)], 1.24, "f", False),
            ([(-572.0, 124.0), (-604.0, 121.0)], 1.26, "f", False),
            ([(-608.0, 119.5), (-576.0, 122.0)], 1.30, "m", False),
        ]
        chosen_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]
        standing_specs = [
            (-604.2, 97.6, -2.2, "f"),   # visitor admiring St Paul's Cross & Dome
            (-603.4, 98.3, 1.0, "m"),    # companion chatting beside St Paul's Cross
            (-575.0, 100.6, -1.6, "f"),  # admiring East Apse along garden path
            (-585.8, 86.4, -2.0, "m"),   # taking in the carved Choir flank
            (-584.9, 86.9, 0.9, "f"),    # chatting pair near east lawn
            (-616.0, 101.8, -2.6, "m"),  # visitor gazing up at North Transept portico
        ]
        parked_base = [
            (-555.0, 126.8, 78.0, 2),
            (-554.0, 126.6, 82.0, 0),
            (-569.0, 122.8, 86.0, 1),
            (-570.0, 122.7, 88.0, 0),
            (-536.2, 98.0, 18.0, 1),
        ]
        moving_bike_specs = [
            # Cyclists & cargo bikes glide cleanly along the outer St Paul's Churchyard walk & New Change (outside the railings!)
            (3, [(-548.0, 82.0), (-555.0, 118.0), (-562.0, 148.0)], 3.2, "m"),
            (2, [(-562.0, 120.8), (-604.0, 117.8), (-656.0, 113.5)], 3.1, "f"),
            (3, [(-652.0, 114.2), (-602.0, 118.5), (-556.0, 121.0)], 3.0, "m"),
        ]
        robot_specs = [
            # Delivery robots operate cleanly on the outer City pavements (New Change & north churchyard walk)
            ([(-552.0, 121.5), (-586.0, 119.5), (-628.0, 116.0)], 1.20),
            ([(-622.0, 117.0), (-584.0, 120.0), (-552.0, 122.5)], 1.18),
            ([(-546.0, 92.0), (-553.0, 116.0), (-558.0, 138.0)], 1.22),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    seed_off = 0 if clip_u == "A" else (1000 if clip_u == "B" else 2000)

    for wi, (wps, spd, sex, parasol) in enumerate(walker_specs):
        h_scale = rng.uniform(0.95, 1.05)
        hum = humans.build_human(
            f"Walker_{wi:02d}",
            seed=300 + seed_off + wi * 17,
            loc=(wps[0][0], wps[0][1], 0.0),
            heading=0.0,
            sex=sex,
            height=h_scale,
            allow_hat=True,
            with_parasol=parasol,
            collection=coll,
        )
        walkers.append(MovingWalker(human=hum, waypoints=wps, speed=spd, phase_offset=rng.uniform(0.0, 2.0 * math.pi)))

    for si, idx in enumerate(chosen_indices):
        if idx >= len(seating_spots):
            continue
        sx, sy, heading = seating_spots[idx]
        hum = humans.build_human(
            f"Seated_{si:02d}",
            seed=500 + seed_off + si * 23,
            loc=(sx, sy, 0.0),
            heading=heading,
            height=rng.uniform(0.96, 1.03),
            allow_hat=(si % 3 == 0),
            collection=coll,
        )
        humans.pose_sitting(hum, variant=si)

    for sti, (px, py, hdg, sex) in enumerate(standing_specs):
        hum = humans.build_human(
            f"Standing_{sti:02d}",
            seed=700 + seed_off + sti * 19,
            loc=(px, py, 0.0),
            heading=hdg,
            sex=sex,
            height=rng.uniform(0.96, 1.04),
            allow_hat=(sti == 2),
            collection=coll,
        )
        humans.pose_standing(hum, variant=sti)

    # Clip C summer churchyard lawn sitters + woven picnic blankets on the sunlit real OSM lawns!
    if clip_u == "C":
        blanket_specs = [
            # (x, y, rot_deg, mat_idx) set naturally inside lawns 1216264603, 1216264602, 1216264604, 1216264605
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

        # 10 Londoners sitting/lounging in pairs on the sunlit St Paul's Churchyard lawns (z = 0.12 m)
        lawn_sitters = [
            # Middle NE lawn (1216264603) at comfortable midground distance (~10-12 m from path)
            (-589.0, 95.5, 2.4, "f"),
            (-590.1, 96.1, -0.7, "m"),
            (-594.8, 94.8, 1.6, "f"),
            (-595.9, 94.5, -1.5, "f"),
            # East lawn (1216264602) visible as we step through the NE Gate!
            (-566.1, 94.7, 2.1, "m"),
            (-567.0, 95.4, -0.9, "f"),
            # Lawn near Choir & St Paul's Cross (1216264604)
            (-608.2, 89.2, 1.8, "f"),
            (-609.2, 89.9, -1.2, "m"),
            # North lawn (1216264605) under the London planes
            (-583.2, 111.9, 0.3, "m"),
            (-584.3, 112.4, -2.5, "f"),
        ]
        for li, (lx, ly, hdg, sex) in enumerate(lawn_sitters):
            hum = humans.build_human(
                f"LawnSitter_{li:02d}",
                seed=900 + seed_off + li * 31,
                loc=(lx, ly, 0.12),
                heading=hdg,
                sex=sex,
                height=rng.uniform(0.95, 1.04),
                allow_hat=(li % 3 == 0),
                collection=coll,
            )
            humans.pose_sitting_lawn(hum, variant=li)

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

    for ci, (bi, wps, spd, sex) in enumerate(moving_bike_specs):
        bmesh_data = bike_pool[bi]
        bobj = bpy.data.objects.new(f"MovingBike_{ci}", bmesh_data)
        bobj.location = (wps[0][0], wps[0][1], 0.0)
        link_obj(bobj, coll)
        rider = humans.build_human(
            f"Cyclist_{ci}",
            seed=820 + seed_off + ci * 29,
            loc=(0.0, 0.36 if bmesh_data == cargo_bike else 0.14, 0.04),
            heading=0.0,
            sex=sex,
            height=0.98,
            allow_hat=False,
            collection=coll,
        )
        rider["arm"].parent = bobj
        humans.pose_cycling(rider, pedal_phase=ci * 1.4)
        vehicles.append(MovingVehicle(obj=bobj, waypoints=wps, speed=spd, cyclist=rider))

    robot_mesh = _build_delivery_robot_mesh(mats)
    for ri, (wps, spd) in enumerate(robot_specs):
        robj = bpy.data.objects.new(f"DeliveryRobot_{ri}", robot_mesh)
        robj.location = (wps[0][0], wps[0][1], 0.0)
        link_obj(robj, coll)
        vehicles.append(MovingVehicle(obj=robj, waypoints=wps, speed=spd))

    street_life = StreetLife(walkers=walkers, vehicles=vehicles)
    animate_street_life(street_life, bpy.context.scene, frame=0, fps=30, motion_blur=False)

    print(
        f"Built living street layer (clip {clip_u}): {len(walkers)} walkers, {len(chosen_indices)} seated, "
        f"{len(standing_specs)} standing, {len(parked_base)} parked bikes, "
        f"{len(moving_bike_specs)} moving bikes/cargo bikes, and {len(robot_specs)} delivery robots",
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
    """Deterministically pose & position all moving pedestrians, cyclists, and delivery robots
    for `frame` (keyframing root motion across f-1, f, f+1 for real Cycles motion blur)."""
    t_now = frame / float(fps)
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)

    for w in street_life.walkers:
        arm = w.human["arm"]
        if motion_blur and arm.animation_data:
            arm.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            x, y, heading, dist = w.sample(t)
            arm.location = (x, y, 0.0)
            arm.rotation_euler = (0.0, 0.0, heading)
            if motion_blur:
                arm.keyframe_insert(data_path="location", frame=f)
                arm.keyframe_insert(data_path="rotation_euler", frame=f)
        # Update walking bone gait cycle at current frame t_now
        _, _, _, dist_now = w.sample(t_now)
        phase = w.phase_offset + (dist_now / 0.72) * math.pi
        humans.pose_walking(w.human, phase)

    for v in street_life.vehicles:
        obj = v.obj
        if motion_blur and obj.animation_data:
            obj.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            x, y, heading, dist = v.sample(t)
            obj.location = (x, y, 0.0)
            obj.rotation_euler = (0.0, 0.0, heading)
            if motion_blur:
                obj.keyframe_insert(data_path="location", frame=f)
                obj.keyframe_insert(data_path="rotation_euler", frame=f)
        if v.cyclist is not None:
            _, _, _, dist_now = v.sample(t_now)
            humans.pose_cycling(v.cyclist, pedal_phase=dist_now * 1.8)
