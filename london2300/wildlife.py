"""A13 London 2300 Urban Wildlife: wheeling swifts around Wren steeples & St Paul's dome,
emerald ring-necked parakeets in London plane canopies, pigeons on stone cornices & plinths,
and sunlit bees hovering around lavender, thyme, and rain-garden planting.

Ultra-lightweight instanced meshes with deterministic per-frame animation (negligible VRAM/cost).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import bmesh
import bpy

from .scene_utils import get_collection, link_obj


@dataclass
class CirclingBird:
    obj: bpy.types.Object
    cx: float
    cy: float
    cz: float
    rx: float
    ry: float
    z_amp: float
    omega: float
    phase: float
    tilt_deg: float = 18.0


@dataclass
class HoveringBee:
    obj: bpy.types.Object
    bx: float
    by: float
    bz: float
    phase: float
    freq: float


@dataclass
class WildlifeState:
    collection: bpy.types.Collection
    swifts: list[CirclingBird] = field(default_factory=list)
    parakeets_flying: list[CirclingBird] = field(default_factory=list)
    bees: list[HoveringBee] = field(default_factory=list)


def _simple_mat(name: str, rgb: tuple[float, float, float], rough: float = 0.65, coat: float = 0.0) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if coat > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return m


def _build_swift_mesh() -> bpy.types.Mesh:
    """Sleek dark swept-crescent-winged Common Swift (wingspan ~0.46 m, faces -Y)."""
    bm = bmesh.new()
    m_dark = _simple_mat("Wildlife_SwiftDark", (0.045, 0.042, 0.040), rough=0.62)

    # Streamlined fuselage + forked tail
    bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.022, radius2=0.008, depth=0.17)
    for v in bm.verts:
        v.co.y, v.co.z = v.co.z, v.co.y * 0.72
    # Swept scythe-like crescent wings (unmistakable swift silhouette against bright June sky!)
    for side in (-1.0, 1.0):
        pts = [
            bm.verts.new((side * 0.015, -0.04, 0.0)),
            bm.verts.new((side * 0.13, -0.01, 0.015)),
            bm.verts.new((side * 0.24, 0.08, -0.012)),
            bm.verts.new((side * 0.12, 0.06, 0.004)),
            bm.verts.new((side * 0.015, 0.03, 0.0)),
        ]
        try:
            bm.faces.new(pts if side > 0 else list(reversed(pts)))
        except ValueError:
            pass
        # Forked tail streamer
        tpts = [
            bm.verts.new((0.0, 0.06, 0.0)),
            bm.verts.new((side * 0.032, 0.135, 0.0)),
            bm.verts.new((side * 0.006, 0.105, 0.0)),
        ]
        try:
            bm.faces.new(tpts if side > 0 else list(reversed(tpts)))
        except ValueError:
            pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_Swift")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(m_dark)
    return mesh


def _build_parakeet_mesh(flying: bool = False) -> bpy.types.Mesh:
    """London ring-necked parakeet (emerald green plumage, long slim tail, coral beak)."""
    bm = bmesh.new()
    m_green = _simple_mat("Wildlife_ParakeetGreen", (0.14, 0.44, 0.06), rough=0.58)
    m_beak = _simple_mat("Wildlife_ParakeetBeak", (0.68, 0.10, 0.06), rough=0.35)
    m_ring = _simple_mat("Wildlife_ParakeetRing", (0.04, 0.04, 0.04), rough=0.65)

    # Plump green body + head
    ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    for v in ret["verts"]:
        v.co.x *= 0.042
        v.co.y *= 0.095
        v.co.z *= 0.048
        for f in v.link_faces:
            f.material_index = 0
            f.smooth = True
    ret_h = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.032)
    for v in ret_h["verts"]:
        v.co.y -= 0.095
        v.co.z += 0.025
        for f in v.link_faces:
            f.material_index = 0
            f.smooth = True
    # Coral red hooked beak
    ret_b = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.012, radius2=0.002, depth=0.026)
    for v in ret_b["verts"]:
        v.co.y, v.co.z = -0.128 - v.co.z * 0.5, 0.020 + v.co.y
        for f in v.link_faces:
            f.material_index = 1
    # Dark neck ring collar
    ret_r = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.034, radius2=0.034, depth=0.012)
    for v in ret_r["verts"]:
        v.co.y -= 0.072
        v.co.z += 0.014
        for f in v.link_faces:
            f.material_index = 2
    # Characteristic long slender emerald tail (~0.20 m!)
    ret_t = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.016, radius2=0.004, depth=0.20)
    for v in ret_t["verts"]:
        v.co.y, v.co.z = 0.17 + v.co.z, -0.012 + v.co.y * 0.35
        for f in v.link_faces:
            f.material_index = 0

    if flying:
        for side in (-1.0, 1.0):
            wpts = [
                bm.verts.new((side * 0.025, -0.04, 0.01)),
                bm.verts.new((side * 0.21, -0.01, 0.03)),
                bm.verts.new((side * 0.19, 0.07, 0.00)),
                bm.verts.new((side * 0.025, 0.05, 0.00)),
            ]
            try:
                f = bm.faces.new(wpts if side > 0 else list(reversed(wpts)))
                f.material_index = 0
            except ValueError:
                pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"Proto_Parakeet_{'Fly' if flying else 'Perch'}")
    bm.to_mesh(mesh)
    bm.free()
    for m in (m_green, m_beak, m_ring):
        mesh.materials.append(m)
    return mesh


def _build_pigeon_mesh() -> bpy.types.Mesh:
    """London feral pigeon (blue-grey body, darker wing bars & iridescent slate neck)."""
    bm = bmesh.new()
    m_body = _simple_mat("Wildlife_PigeonGrey", (0.28, 0.30, 0.33), rough=0.72)
    m_neck = _simple_mat("Wildlife_PigeonNeck", (0.11, 0.16, 0.15), rough=0.45, coat=0.35)

    ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    for v in ret["verts"]:
        v.co.x *= 0.058
        v.co.y *= 0.115
        v.co.z *= 0.064
        v.co.z += 0.11
        for f in v.link_faces:
            f.material_index = 0
            f.smooth = True
    ret_h = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.036)
    for v in ret_h["verts"]:
        v.co.y -= 0.095
        v.co.z += 0.185
        for f in v.link_faces:
            f.material_index = 1
            f.smooth = True
    # Tail fan
    ret_t = bmesh.ops.create_cube(bm, size=1.0)
    for v in ret_t["verts"]:
        v.co.x *= 0.075
        v.co.y = 0.145 + v.co.y * 0.11
        v.co.z = 0.095 + v.co.z * 0.018
        for f in v.link_faces:
            f.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_Pigeon")
    bm.to_mesh(mesh)
    bm.free()
    for m in (m_body, m_neck):
        mesh.materials.append(m)
    return mesh


def _build_bee_mesh() -> bpy.types.Mesh:
    """Tiny sunlit golden-amber bumblebee hovering around lavender/thyme flowers."""
    bm = bmesh.new()
    m_bee = _simple_mat("Wildlife_BeeAmber", (0.68, 0.48, 0.08), rough=0.45)
    m_wing = _simple_mat("Wildlife_BeeWing", (0.85, 0.88, 0.90), rough=0.15, coat=0.6)

    ret = bmesh.ops.create_icosphere(bm, subdivisions=0, radius=1.0)
    for v in ret["verts"]:
        v.co.x *= 0.008
        v.co.y *= 0.014
        v.co.z *= 0.008
        for f in v.link_faces:
            f.material_index = 0
    for side in (-1.0, 1.0):
        pts = [
            bm.verts.new((0.0, 0.0, 0.006)),
            bm.verts.new((side * 0.018, 0.004, 0.014)),
            bm.verts.new((side * 0.014, 0.012, 0.010)),
        ]
        try:
            f = bm.faces.new(pts if side > 0 else list(reversed(pts)))
            f.material_index = 1
        except ValueError:
            pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_Bee")
    bm.to_mesh(mesh)
    bm.free()
    for m in (m_bee, m_wing):
        mesh.materials.append(m)
    return mesh


def build_wildlife(clip: str = "A") -> WildlifeState:
    """Populate A13 London 2300 urban wildlife scoped to `clip` ('A', 'B', or 'C')."""
    coll = get_collection("Wildlife2300")
    clip_u = clip.upper()
    rng = random.Random(23091 + ord(clip_u))
    state = WildlifeState(collection=coll)

    m_swift = _build_swift_mesh()
    m_para_perch = _build_parakeet_mesh(flying=False)
    m_para_fly = _build_parakeet_mesh(flying=True)
    m_pigeon = _build_pigeon_mesh()
    m_bee = _build_bee_mesh()

    if clip_u == "A":
        swift_centers = [(68.0, 20.0, 38.0, 26.0, 18.0, 8)]
        parakeet_perches = [
            (22.0, -8.5, 7.6), (23.2, -7.8, 8.1), (-15.0, 14.2, 7.2),
            (-52.0, 16.5, 8.4), (-51.2, 17.1, 8.8), (44.0, 26.0, 9.2),
        ]
        parakeet_fly_centers = [(-30.0, 8.0, 9.8, 22.0, 12.0, 3)]
        pigeon_spots = [
            (66.5, 19.0, 2.42), (66.9, 18.2, 2.42), (67.2, 26.5, 2.42),
            (38.5, 21.8, 3.85), (39.1, 21.6, 3.85), (-22.0, 10.2, 0.0), (-21.4, 10.6, 0.0),
        ]
        bee_beds = [(14.0, -8.2, 0.55), (-4.0, -10.5, 0.55), (-38.0, 11.5, 0.65)]
    elif clip_u == "B":
        # Swifts wheeling high around Wren's St Mary-le-Bow Baroque steeple!
        swift_centers = [(-319.5, 61.5, 52.0, 22.0, 18.0, 12)]
        parakeet_perches = [
            (-292.0, 74.5, 8.2), (-291.2, 75.1, 8.6), (-338.0, 84.0, 7.8),
            (-368.0, 96.5, 8.5), (-367.2, 97.2, 8.9), (-310.0, 66.2, 9.1),
        ]
        parakeet_fly_centers = [(-330.0, 80.0, 10.5, 26.0, 11.0, 4)]
        pigeon_spots = [
            (-322.5, 68.0, 0.0), (-321.8, 68.4, 0.0), (-316.0, 66.8, 0.0),
            (-342.0, 76.5, 0.0), (-341.4, 76.9, 0.0), (-305.0, 79.0, 0.0),
        ]
        bee_beds = [(-326.0, 70.5, 0.65), (-352.0, 84.5, 0.65), (-288.0, 68.0, 0.65)]
    else:
        # Swifts wheeling around St Paul's great lead dome & Baroque lantern!
        swift_centers = [
            (-649.8, 49.7, 78.0, 32.0, 28.0, 14),
            (-608.0, 82.0, 44.0, 24.0, 18.0, 6),
        ]
        parakeet_perches = [
            (-588.0, 108.5, 8.4), (-587.1, 109.0, 8.9), (-604.0, 108.2, 9.2),
            (-572.0, 96.5, 7.6), (-571.3, 97.1, 8.1), (-618.0, 96.0, 8.8),
        ]
        parakeet_fly_centers = [(-592.0, 102.0, 10.8, 22.0, 14.0, 4)]
        pigeon_spots = [
            (-607.0, 99.8, 0.96), (-607.6, 98.9, 0.96), (-606.8, 99.2, 1.82),
            (-576.0, 103.5, 0.0), (-575.4, 103.1, 0.0), (-598.0, 101.0, 0.0),
        ]
        # Sunlit bees over St Paul's churchyard lavender, creeping thyme & dry summer meadow!
        bee_beds = [
            (-582.0, 101.2, 0.55), (-589.5, 97.2, 0.50), (-574.5, 96.8, 0.55),
            (-602.0, 94.5, 0.52), (-595.0, 105.5, 0.55),
        ]

    # 1. Wheeling swifts
    si = 0
    for cx, cy, cz, rx, ry, n in swift_centers:
        for _ in range(n):
            o = bpy.data.objects.new(f"Swift_{si:02d}", m_swift)
            link_obj(o, coll)
            sc = rng.uniform(0.95, 1.20)
            o.scale = (sc, sc, sc)
            state.swifts.append(CirclingBird(
                obj=o, cx=cx + rng.uniform(-6.0, 6.0), cy=cy + rng.uniform(-6.0, 6.0),
                cz=cz + rng.uniform(-6.0, 8.0),
                rx=rx * rng.uniform(0.75, 1.25), ry=ry * rng.uniform(0.75, 1.25),
                z_amp=rng.uniform(1.8, 4.2),
                omega=rng.uniform(0.38, 0.62) * rng.choice((-1.0, 1.0)),
                phase=rng.uniform(0.0, 2.0 * math.pi),
                tilt_deg=rng.uniform(18.0, 32.0),
            ))
            si += 1

    # 2. Perched & flitting emerald ring-necked parakeets
    for pi, (px, py, pz) in enumerate(parakeet_perches):
        o = bpy.data.objects.new(f"ParakeetPerch_{pi:02d}", m_para_perch)
        o.location = (px, py, pz)
        o.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
        link_obj(o, coll)

    pfi = 0
    for cx, cy, cz, rx, ry, n in parakeet_fly_centers:
        for _ in range(n):
            o = bpy.data.objects.new(f"ParakeetFly_{pfi:02d}", m_para_fly)
            link_obj(o, coll)
            state.parakeets_flying.append(CirclingBird(
                obj=o, cx=cx, cy=cy, cz=cz + rng.uniform(-1.5, 2.5),
                rx=rx * rng.uniform(0.7, 1.15), ry=ry * rng.uniform(0.7, 1.15),
                z_amp=rng.uniform(0.8, 1.8),
                omega=rng.uniform(0.32, 0.50),
                phase=rng.uniform(0.0, 2.0 * math.pi),
                tilt_deg=14.0,
            ))
            pfi += 1

    # 3. Perched pigeons on stone steps, plinths, and ledges
    for gi, (gx, gy, gz) in enumerate(pigeon_spots):
        o = bpy.data.objects.new(f"Pigeon_{gi:02d}", m_pigeon)
        o.location = (gx, gy, gz)
        o.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
        link_obj(o, coll)

    # 4. Sunlit hovering bees around lavender & thyme beds
    bi = 0
    for bx, by, bz in bee_beds:
        for _ in range(5):
            o = bpy.data.objects.new(f"Bee_{bi:02d}", m_bee)
            link_obj(o, coll)
            state.bees.append(HoveringBee(
                obj=o,
                bx=bx + rng.uniform(-1.4, 1.4),
                by=by + rng.uniform(-1.4, 1.4),
                bz=bz + rng.uniform(-0.12, 0.28),
                phase=rng.uniform(0.0, 6.28),
                freq=rng.uniform(1.6, 2.8),
            ))
            bi += 1

    animate_wildlife(state, bpy.context.scene, frame=0, fps=30, motion_blur=False)
    print(
        f"Built 2300 urban wildlife (clip {clip_u}): {len(state.swifts)} swifts, "
        f"{len(parakeet_perches) + len(state.parakeets_flying)} ring-necked parakeets, "
        f"{len(pigeon_spots)} pigeons, {len(state.bees)} bees",
        flush=True,
    )
    return state


def animate_wildlife(
    state: WildlifeState | None,
    scene: bpy.types.Scene,
    frame: int,
    fps: int = 30,
    motion_blur: bool = True,
) -> None:
    """Deterministically animate wheeling swifts, flitting parakeets, and hovering bees."""
    if state is None:
        return
    t_now = frame / float(fps)
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)

    for b in state.swifts + state.parakeets_flying:
        if motion_blur and b.obj.animation_data:
            b.obj.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            ang = b.phase + b.omega * t
            x = b.cx + b.rx * math.cos(ang)
            y = b.cy + b.ry * math.sin(ang)
            z = b.cz + b.z_amp * math.sin(ang * 2.0 + b.phase)
            vx = -b.rx * b.omega * math.sin(ang)
            vy = b.ry * b.omega * math.cos(ang)
            hdg = math.atan2(vx, -vy)
            bank = math.radians(b.tilt_deg) * (1.0 if b.omega > 0 else -1.0)
            b.obj.location = (x, y, z)
            b.obj.rotation_euler = (0.0, bank, hdg)
            if motion_blur:
                b.obj.keyframe_insert(data_path="location", frame=f)
                b.obj.keyframe_insert(data_path="rotation_euler", frame=f)

    for bee in state.bees:
        a = bee.phase + bee.freq * t_now
        bee.obj.location = (
            bee.bx + 0.16 * math.sin(a),
            bee.by + 0.14 * math.cos(a * 1.3),
            bee.bz + 0.07 * math.sin(a * 2.1),
        )
        bee.obj.rotation_euler = (0.0, 0.0, a)
