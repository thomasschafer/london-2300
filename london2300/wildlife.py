"""London 2300 urban wildlife (A11 / B5):
- 3D sculpted shaded birds with separate articulated flapping left/right wings
  (cambered 3D airfoil geometry, matte feather shading, sinusoidal wingbeat + glide cycles).
- Wheeling Common Swifts against open sky around St Paul's dome, St Mary-le-Bow steeple,
  and Bank/Royal Exchange skyline.
- Ring-necked parakeets moving as a tight, natural small flock right around the London plane
  canopies (never a lone flat green blob in open mid-sky), plus perched pairs on plane limbs.
- Sculpted 3D feral pigeons on stone cornices, steps, plinths, and plaza paving.
- Sunlit bees hovering over churchyard and street lavender/thyme beds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import bmesh
import bpy

from .scene_utils import get_collection, link_obj


@dataclass
class AnimatedBird:
    body: bpy.types.Object
    wing_l: bpy.types.Object
    wing_r: bpy.types.Object
    cx: float
    cy: float
    cz: float
    rx: float
    ry: float
    z_amp: float
    omega: float
    phase: float
    tilt_deg: float = 20.0
    flap_hz: float = 7.5
    flap_amp_deg: float = 38.0
    flap_phase: float = 0.0
    glide_duty: float = 0.45  # fraction of cycle spent gliding vs flapping
    glide_period: float = 3.2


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
    swifts: list[AnimatedBird] = field(default_factory=list)
    parakeets_flying: list[AnimatedBird] = field(default_factory=list)
    bees: list[HoveringBee] = field(default_factory=list)


def _feather_mat(
    name: str,
    rgb: tuple[float, float, float],
    rgb2: tuple[float, float, float] | None = None,
    rough: float = 0.72,
    sheen: float = 0.15,
) -> bpy.types.Material:
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.18
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen

    if rgb2 is not None:
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 28.0
        noise.inputs["Detail"].default_value = 4.0
        nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = (*rgb, 1.0)
        mix.inputs["B"].default_value = (*rgb2, 1.0)
        nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    return m


def _build_airfoil_wing_mesh(
    name: str,
    side: float,
    sections: list[tuple[float, float, float, float, float]],
    mat_primary: bpy.types.Material,
    mat_tip: bpy.types.Material,
) -> bpy.types.Mesh:
    """Build a closed 3D cambered airfoil wing extending along +X (side=+1) or -X (side=-1).
    Each section is (span_x, y_lead, y_trail, z_mid, thickness). Local origin is shoulder hinge.
    Bird faces -Y, tail is +Y.
    """
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    # 6-point cross section around airfoil: LE, upper-fore, upper-aft, TE, lower-aft, lower-fore
    profile = (
        (0.00, 0.00),
        (0.28, 0.55),
        (0.68, 0.34),
        (1.00, 0.00),
        (0.68, -0.18),
        (0.28, -0.24),
    )
    for sx, yl, yt, zm, th in sections:
        chord = max(0.004, yt - yl)
        ring = []
        for u, v in profile:
            x = side * sx
            y = yl + u * chord
            z = zm + v * th
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    n_p = len(profile)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        is_tip = i >= len(rings) - 3
        for j in range(n_p):
            jn = (j + 1) % n_p
            quad = [r0[j], r1[j], r1[jn], r0[jn]] if side > 0 else [r0[j], r0[jn], r1[jn], r1[j]]
            f = bm.faces.new(quad)
            f.smooth = True
            f.material_index = 1 if is_tip else 0

    # Cap root and tip cleanly
    try:
        f0 = bm.faces.new(list(reversed(rings[0])) if side > 0 else rings[0])
        f0.material_index = 0
    except ValueError:
        pass
    try:
        f1 = bm.faces.new(rings[-1] if side > 0 else list(reversed(rings[-1])))
        f1.material_index = 1
    except ValueError:
        pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_primary)
    mesh.materials.append(mat_tip)
    return mesh


def _build_swift_parts() -> tuple[bpy.types.Mesh, bpy.types.Mesh, bpy.types.Mesh]:
    """Sculpted 3D Common Swift (sooty-brown aerodynamic body, forked tail, swept crescent wings)."""
    m_body = _feather_mat("Wildlife_SwiftBody", (0.048, 0.042, 0.038), (0.078, 0.068, 0.060), rough=0.68)
    m_throat = _feather_mat("Wildlife_SwiftThroat", (0.19, 0.18, 0.16), rough=0.72)
    m_tip = _feather_mat("Wildlife_SwiftTip", (0.028, 0.026, 0.025), rough=0.62)

    bm = bmesh.new()
    # Streamlined lofted 3D fuselage (nose at -Y, tail at +Y)
    body_rings = [
        (-0.105, 0.008, 0.007, 0.005),
        (-0.082, 0.020, 0.017, 0.008),
        (-0.040, 0.030, 0.024, 0.004),
        (0.015, 0.027, 0.021, 0.000),
        (0.068, 0.016, 0.012, -0.002),
        (0.095, 0.009, 0.006, -0.002),
    ]
    verts_rings = []
    n_seg = 10
    for y, rx, rz, z0 in body_rings:
        ring = []
        for k in range(n_seg):
            a = 2.0 * math.pi * k / n_seg
            ring.append(bm.verts.new((rx * math.cos(a), y, z0 + rz * math.sin(a))))
        verts_rings.append(ring)
    for i in range(len(verts_rings) - 1):
        r0, r1 = verts_rings[i], verts_rings[i + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = bm.faces.new([r0[k], r0[kn], r1[kn], r1[k]])
            f.smooth = True
            f.material_index = 1 if (i == 0 and k >= n_seg // 2) else 0
    bm.faces.new(list(reversed(verts_rings[0]))).material_index = 0
    bm.faces.new(verts_rings[-1]).material_index = 0

    # 3D forked tail blades
    for side in (-1.0, 1.0):
        ret_t = bmesh.ops.create_cube(bm, size=1.0)
        for v in ret_t["verts"]:
            u = v.co.y + 0.5  # 0 at root, 1 at fork tip
            w = 0.018 * (1.0 - 0.65 * u)
            v.co.x = side * (0.008 + 0.026 * u) + v.co.x * w
            v.co.y = 0.085 + 0.072 * u
            v.co.z = -0.002 + v.co.z * 0.006
            for f in v.link_faces:
                f.material_index = 2
                f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    m_body_mesh = bpy.data.meshes.new("Proto_SwiftBody")
    bm.to_mesh(m_body_mesh)
    bm.free()
    for mat in (m_body, m_throat, m_tip):
        m_body_mesh.materials.append(mat)

    # Swept scythe-like crescent wings (half-span ~0.27 m -> 0.54 m wingspan, reads cleanly at 40-80 m)
    swift_sections = [
        (0.000, -0.048, 0.040, 0.006, 0.018),
        (0.065, -0.052, 0.032, 0.014, 0.015),
        (0.145, -0.022, 0.048, 0.012, 0.012),
        (0.220, 0.036, 0.082, -0.004, 0.008),
        (0.275, 0.095, 0.118, -0.018, 0.004),
    ]
    wing_l = _build_airfoil_wing_mesh("Proto_SwiftWingL", -1.0, swift_sections, m_body, m_tip)
    wing_r = _build_airfoil_wing_mesh("Proto_SwiftWingR", 1.0, swift_sections, m_body, m_tip)
    return m_body_mesh, wing_l, wing_r


def _build_parakeet_parts() -> tuple[bpy.types.Mesh, bpy.types.Mesh, bpy.types.Mesh, bpy.types.Mesh]:
    """Sculpted 3D London ring-necked parakeet (natural olive-emerald plumage, subtle slate-green
    flight feathers, coral beak, long graduated tail). Returns (fly_body, wing_l, wing_r, perched_mesh)."""
    # Natural realistic feather tones (not neon-green flat plastic!)
    m_green = _feather_mat("Wildlife_ParakeetBody", (0.14, 0.30, 0.075), (0.19, 0.38, 0.095), rough=0.70, sheen=0.22)
    m_wing_tip = _feather_mat("Wildlife_ParakeetWingTip", (0.075, 0.18, 0.070), (0.055, 0.12, 0.065), rough=0.68)
    m_beak = _feather_mat("Wildlife_ParakeetBeak", (0.58, 0.12, 0.07), rough=0.38)
    m_ring = _feather_mat("Wildlife_ParakeetRing", (0.04, 0.04, 0.045), rough=0.72)

    def _make_body(with_folded_wings: bool) -> bpy.types.Mesh:
        bm = bmesh.new()
        # Smooth organic torso
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        for v in ret["verts"]:
            v.co.x *= 0.042
            v.co.y *= 0.092
            v.co.z *= 0.046
            for f in v.link_faces:
                f.material_index = 0
                f.smooth = True
        # Head
        ret_h = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.032)
        for v in ret_h["verts"]:
            v.co.x *= 0.92
            v.co.y = v.co.y * 1.05 - 0.092
            v.co.z = v.co.z * 0.96 + 0.024
            for f in v.link_faces:
                f.material_index = 0
                f.smooth = True
        # Hooked coral beak
        ret_b = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.013, radius2=0.002, depth=0.028)
        for v in ret_b["verts"]:
            v.co.y, v.co.z = -0.126 - v.co.z * 0.5, 0.018 + v.co.y * 0.85
            for f in v.link_faces:
                f.material_index = 2
                f.smooth = True
        # Dark collar ring
        ret_r = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.033, radius2=0.031, depth=0.010)
        for v in ret_r["verts"]:
            v.co.y -= 0.068
            v.co.z += 0.014
            for f in v.link_faces:
                f.material_index = 3
        # Long slender graduated tail (~0.21 m)
        ret_t = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.016, radius2=0.004, depth=0.21)
        for v in ret_t["verts"]:
            v.co.y, v.co.z = 0.175 + v.co.z, -0.010 + v.co.y * 0.32
            for f in v.link_faces:
                f.material_index = 1
                f.smooth = True

        if with_folded_wings:
            for side in (-1.0, 1.0):
                ret_w = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
                for v in ret_w["verts"]:
                    v.co.x = side * (0.036 + abs(v.co.x) * 0.016)
                    v.co.y = 0.018 + v.co.y * 0.095
                    v.co.z = 0.005 + v.co.z * 0.032
                    for f in v.link_faces:
                        f.material_index = 1
                        f.smooth = True

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Proto_Parakeet_{'Perch' if with_folded_wings else 'FlyBody'}")
        bm.to_mesh(mesh)
        bm.free()
        for mat in (m_green, m_wing_tip, m_beak, m_ring):
            mesh.materials.append(mat)
        return mesh

    fly_body = _make_body(with_folded_wings=False)
    perch_mesh = _make_body(with_folded_wings=True)

    # Pointed 3D parakeet wings (wingspan ~0.44 m)
    para_sections = [
        (0.000, -0.044, 0.046, 0.006, 0.018),
        (0.060, -0.042, 0.048, 0.014, 0.016),
        (0.130, -0.018, 0.056, 0.010, 0.012),
        (0.185, 0.016, 0.068, -0.002, 0.007),
        (0.220, 0.045, 0.072, -0.008, 0.003),
    ]
    wing_l = _build_airfoil_wing_mesh("Proto_ParakeetWingL", -1.0, para_sections, m_green, m_wing_tip)
    wing_r = _build_airfoil_wing_mesh("Proto_ParakeetWingR", 1.0, para_sections, m_green, m_wing_tip)
    return fly_body, wing_l, wing_r, perch_mesh


def _build_pigeon_mesh() -> bpy.types.Mesh:
    """Sculpted 3D London feral pigeon (blue-grey body, folded 3D wings with dark bars,
    iridescent green-purple neck, tail fan, beak, and legs resting cleanly at z=0)."""
    bm = bmesh.new()
    m_body = _feather_mat("Wildlife_PigeonGrey", (0.28, 0.30, 0.34), (0.34, 0.36, 0.40), rough=0.74)
    m_neck = _feather_mat("Wildlife_PigeonNeck", (0.11, 0.18, 0.16), (0.18, 0.12, 0.20), rough=0.52, sheen=0.4)
    m_bar = _feather_mat("Wildlife_PigeonBar", (0.07, 0.075, 0.085), rough=0.70)
    m_leg = _feather_mat("Wildlife_PigeonLeg", (0.48, 0.20, 0.18), rough=0.60)

    # Plump chest & body
    ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for v in ret["verts"]:
        v.co.x *= 0.064
        v.co.y *= 0.125
        v.co.z *= 0.068
        v.co.z += 0.125
        for f in v.link_faces:
            f.material_index = 0
            f.smooth = True

    # Folded 3D wings on flanks
    for side in (-1.0, 1.0):
        ret_w = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        for v in ret_w["verts"]:
            v.co.x = side * (0.052 + abs(v.co.x) * 0.022)
            v.co.y = 0.022 + v.co.y * 0.115
            v.co.z = 0.132 + v.co.z * 0.044
            for f in v.link_faces:
                f.material_index = 2 if v.co.y > 0.04 else 0
                f.smooth = True

    # Upright neck + head
    ret_n = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.044, radius2=0.032, depth=0.065)
    for v in ret_n["verts"]:
        v.co.y -= 0.088
        v.co.z += 0.185
        for f in v.link_faces:
            f.material_index = 1
            f.smooth = True
    ret_h = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.034)
    for v in ret_h["verts"]:
        v.co.y -= 0.105
        v.co.z += 0.225
        for f in v.link_faces:
            f.material_index = 1
            f.smooth = True

    # Beak
    ret_bk = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.008, radius2=0.002, depth=0.024)
    for v in ret_bk["verts"]:
        v.co.y, v.co.z = -0.142 - v.co.z * 0.5, 0.218 + v.co.y * 0.5
        for f in v.link_faces:
            f.material_index = 2

    # Tail fan
    ret_t = bmesh.ops.create_cube(bm, size=1.0)
    for v in ret_t["verts"]:
        u = v.co.y + 0.5
        v.co.x *= 0.055 + 0.045 * u
        v.co.y = 0.11 + 0.12 * u
        v.co.z = 0.105 - 0.025 * u + v.co.z * 0.018
        for f in v.link_faces:
            f.material_index = 2
            f.smooth = True

    # Two slender legs touching z=0
    for side in (-1.0, 1.0):
        ret_l = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.006, radius2=0.007, depth=0.075)
        for v in ret_l["verts"]:
            v.co.x += side * 0.024
            v.co.y += 0.005
            v.co.z += 0.038
            for f in v.link_faces:
                f.material_index = 3

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_Pigeon3D")
    bm.to_mesh(mesh)
    bm.free()
    for mat in (m_body, m_neck, m_bar, m_leg):
        mesh.materials.append(mat)
    return mesh


def _build_bee_mesh() -> bpy.types.Mesh:
    """Tiny sunlit golden-amber bumblebee hovering around lavender/thyme flowers."""
    bm = bmesh.new()
    m_bee = _feather_mat("Wildlife_BeeAmber", (0.64, 0.45, 0.08), rough=0.52)
    m_wing = _feather_mat("Wildlife_BeeWing", (0.85, 0.88, 0.90), rough=0.25)

    ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    for v in ret["verts"]:
        v.co.x *= 0.008
        v.co.y *= 0.014
        v.co.z *= 0.008
        for f in v.link_faces:
            f.material_index = 0
            f.smooth = True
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
    for mat in (m_bee, m_wing):
        mesh.materials.append(mat)
    return mesh


def _spawn_animated_bird(
    coll: bpy.types.Collection,
    name: str,
    body_mesh: bpy.types.Mesh,
    wing_l_mesh: bpy.types.Mesh,
    wing_r_mesh: bpy.types.Mesh,
    shoulder_x: float,
    shoulder_z: float,
    scale: float,
    **kwargs,
) -> AnimatedBird:
    body = bpy.data.objects.new(name, body_mesh)
    body.scale = (scale, scale, scale)
    link_obj(body, coll)

    wl = bpy.data.objects.new(f"{name}_WingL", wing_l_mesh)
    wl.parent = body
    wl.location = (-shoulder_x, 0.0, shoulder_z)
    link_obj(wl, coll)

    wr = bpy.data.objects.new(f"{name}_WingR", wing_r_mesh)
    wr.parent = body
    wr.location = (shoulder_x, 0.0, shoulder_z)
    link_obj(wr, coll)

    return AnimatedBird(body=body, wing_l=wl, wing_r=wr, **kwargs)


@dataclass(frozen=True)
class Orbit:
    """A bird wheeling on an ellipse (rx, ry) around (cx, cy, cz), bobbing by z_amp, at omega rad/s, plus its
    wingbeat: bursts of flapping at flap_hz between glides (glide_duty of each glide_period)."""
    scale: float
    cx: float
    cy: float
    cz: float
    rx: float
    ry: float
    z_amp: float
    omega: float
    phase: float
    tilt_deg: float
    flap_hz: float
    flap_amp_deg: float
    flap_phase: float
    glide_duty: float
    glide_period: float

    def position(self, t: float) -> tuple[float, float, float]:
        return orbit_position(self, t)


def orbit_position(b: "Orbit | AnimatedBird", t: float) -> tuple[float, float, float]:
    """Position at time t of a bird wheeling on its orbit."""
    ang = b.phase + b.omega * t
    return (b.cx + b.rx * math.cos(ang), b.cy + b.ry * math.sin(ang), b.cz + b.z_amp * math.sin(ang * 2.0 + b.phase))


@dataclass(frozen=True)
class WildlifePlan:
    """The clip's wildlife as data, so the soundtrack can place calls where the birds are. Perches and pigeons
    are (x, y, z, scale, rot_z); bees are (x, y, z, phase, freq)."""
    swifts: list[Orbit]
    parakeet_perches: list[tuple[float, float, float, float, float]]
    parakeets_flying: list[Orbit]
    pigeons: list[tuple[float, float, float, float, float]]
    bees: list[tuple[float, float, float, float, float]]


def wildlife_plan(clip: str = "A") -> WildlifePlan:
    """Where the clip's birds and bees are (deterministic per clip)."""
    clip_u = clip.upper()
    rng = random.Random(23091 + ord(clip_u))

    if clip_u == "A":
        # Swifts wheeling high over Royal Exchange & Bank sky
        swift_centers = [
            (72.0, 22.0, 42.0, 24.0, 18.0, 10),
            (32.0, 14.0, 34.0, 20.0, 14.0, 6),
        ]
        # Perched parakeets in Bank/Poultry London plane branches
        parakeet_perches = [
            (22.2, -8.2, 7.2), (22.8, -7.8, 7.5),
            (-15.5, 14.5, 7.0), (-14.9, 14.9, 7.3),
            (-52.0, 16.2, 8.1), (-51.4, 16.7, 8.4),
        ]
        # Tight natural flock of 6 parakeets skimming close to the Poultry/Bank plane canopies
        parakeet_flocks = [
            (-24.0, 12.5, 8.8, 12.0, 5.5, 6),
        ]
        # Pigeons clearly visible on Royal Exchange steps/cornice, Wellington plinth, and Bank paving
        pigeon_spots = [
            (63.5, 22.5, 2.42), (64.0, 21.8, 2.42), (64.4, 22.9, 2.42),
            (46.2, 16.5, 0.0), (46.8, 16.0, 0.0), (45.7, 17.2, 0.0),
            (38.2, 22.0, 3.85), (38.9, 21.7, 3.85),
            (18.5, 14.2, 0.0), (19.1, 14.6, 0.0),
            (-20.5, 9.8, 0.0), (-21.1, 10.2, 0.0), (-20.0, 10.5, 0.0),
        ]
        bee_beds = [(14.0, -8.2, 0.55), (-4.0, -10.5, 0.55), (-38.0, 11.5, 0.65)]
    elif clip_u == "B":
        # Swifts wheeling around Wren's St Mary-le-Bow Baroque steeple
        swift_centers = [
            (-319.5, 61.5, 48.0, 20.0, 16.0, 14),
            (-336.0, 76.0, 38.0, 18.0, 14.0, 6),
        ]
        # Perched parakeets right inside Cheapside London plane crowns
        parakeet_perches = [
            (-292.0, 74.5, 7.8), (-291.3, 75.0, 8.1),
            (-336.0, 83.2, 7.5), (-335.4, 83.7, 7.8),
            (-368.0, 95.5, 8.0), (-367.3, 96.0, 8.3),
        ]
        # Tight natural flock of 6 parakeets hugging the Bow / Cheapside London plane canopies
        parakeet_flocks = [
            (-324.0, 75.5, 7.5, 10.5, 4.8, 6),
        ]
        # Pigeons visibly foraging on Cheapside paving & perched on Bow churchyard ledges
        pigeon_spots = [
            (-296.0, 72.8, 0.0), (-295.4, 73.2, 0.0), (-296.6, 73.5, 0.0),
            (-318.0, 69.2, 0.0), (-317.3, 69.6, 0.0), (-318.6, 70.0, 0.0),
            (-322.5, 68.0, 0.0), (-321.8, 68.4, 0.0),
            (-340.5, 78.8, 0.0), (-341.2, 79.3, 0.0),
            (-356.0, 85.2, 0.0), (-355.4, 85.7, 0.0),
        ]
        bee_beds = [(-326.0, 70.5, 0.65), (-352.0, 84.5, 0.65), (-288.0, 68.0, 0.65)]
    else:
        # Swifts wheeling around St Paul's dome & lantern (visibly framed against open sky at climax!)
        swift_centers = [
            (-644.0, 55.0, 74.0, 24.0, 20.0, 16),
            (-628.0, 76.0, 52.0, 20.0, 16.0, 10),
        ]
        # Perched parakeets in St Paul's churchyard London plane crowns
        parakeet_perches = [
            (-588.0, 108.5, 8.0), (-587.2, 109.0, 8.4),
            (-604.0, 108.2, 8.8), (-603.4, 108.7, 9.1),
            (-572.0, 96.5, 7.6), (-571.3, 97.1, 8.0),
        ]
        # Tight natural flock of 6 parakeets wheeling closely around the churchyard plane crowns
        parakeet_flocks = [
            (-596.0, 107.5, 9.4, 10.5, 6.0, 6),
        ]
        # Pigeons on churchyard paving, St Paul's Cross plinth & low stone ledges
        pigeon_spots = [
            (-607.0, 99.8, 0.96), (-607.6, 98.9, 0.96), (-606.8, 99.2, 1.82),
            (-576.0, 103.5, 0.0), (-575.4, 103.1, 0.0), (-576.6, 103.9, 0.0),
            (-592.0, 101.2, 0.0), (-591.3, 101.7, 0.0),
            (-612.0, 95.5, 0.0), (-612.7, 95.9, 0.0), (-611.4, 96.1, 0.0),
        ]
        bee_beds = [
            (-582.0, 101.2, 0.55), (-589.5, 97.2, 0.50), (-574.5, 96.8, 0.55),
            (-602.0, 94.5, 0.52), (-595.0, 105.5, 0.55),
        ]


    swifts: list[Orbit] = []
    for cx, cy, cz, rx, ry, n in swift_centers:
        for idx in range(n):
            # Spread phases cleanly around the orbit so multiple swifts are always in frame
            base_phase = (2.0 * math.pi * idx / max(1, n)) + rng.uniform(-0.18, 0.18)
            sc = rng.uniform(1.22, 1.52) if clip_u == "C" else rng.uniform(1.08, 1.35)
            swifts.append(Orbit(
                scale=sc,
                cx=cx + rng.uniform(-5.0, 5.0),
                cy=cy + rng.uniform(-5.0, 5.0),
                cz=cz + rng.uniform(-5.5, 7.5),
                rx=rx * rng.uniform(0.80, 1.20),
                ry=ry * rng.uniform(0.80, 1.20),
                z_amp=rng.uniform(1.6, 3.8),
                omega=rng.uniform(0.40, 0.60) * (1.0 if idx % 2 == 0 else -1.0),
                phase=base_phase,
                tilt_deg=rng.uniform(20.0, 34.0),
                flap_hz=rng.uniform(7.5, 9.5),
                flap_amp_deg=rng.uniform(34.0, 44.0),
                flap_phase=rng.uniform(0.0, 6.28),
                glide_duty=rng.uniform(0.45, 0.62),
                glide_period=rng.uniform(2.6, 4.2),
            ))

    perches = [(px, py, pz, rng.uniform(0.95, 1.12), rng.uniform(0.0, 2.0 * math.pi))
               for px, py, pz in parakeet_perches]

    flying: list[Orbit] = []
    for cx, cy, cz, rx, ry, n in parakeet_flocks:
        flock_omega = 0.42
        flock_phase = rng.uniform(0.0, 2.0 * math.pi)
        for idx in range(n):
            # Cluster birds within ~0.35 rad of flock_phase + small spatial formation offset
            rel_phase = flock_phase + (idx - n * 0.5) * 0.085 + rng.uniform(-0.03, 0.03)
            sc = rng.uniform(0.96, 1.10)
            flying.append(Orbit(
                scale=sc,
                cx=cx + rng.uniform(-1.6, 1.6),
                cy=cy + rng.uniform(-1.4, 1.4),
                cz=cz + rng.uniform(-0.9, 0.9),
                rx=rx * rng.uniform(0.92, 1.08),
                ry=ry * rng.uniform(0.92, 1.08),
                z_amp=rng.uniform(0.55, 1.15),
                omega=flock_omega,
                phase=rel_phase,
                tilt_deg=rng.uniform(14.0, 22.0),
                flap_hz=rng.uniform(8.5, 10.5),
                flap_amp_deg=rng.uniform(42.0, 52.0),
                flap_phase=rng.uniform(0.0, 6.28),
                glide_duty=0.18,  # parakeets beat wings almost continuously
                glide_period=rng.uniform(2.0, 3.0),
            ))

    pigeons = [(gx, gy, gz, rng.uniform(0.92, 1.12), rng.uniform(0.0, 2.0 * math.pi)) for gx, gy, gz in pigeon_spots]

    bees = []
    for bx, by, bz in bee_beds:
        for _ in range(5):
            bees.append((bx + rng.uniform(-1.4, 1.4), by + rng.uniform(-1.4, 1.4), bz + rng.uniform(-0.12, 0.28),
                         rng.uniform(0.0, 6.28), rng.uniform(1.6, 2.8)))

    return WildlifePlan(swifts=swifts, parakeet_perches=perches, parakeets_flying=flying, pigeons=pigeons, bees=bees)


def _orbit_kwargs(o: Orbit) -> dict:
    return dict(cx=o.cx, cy=o.cy, cz=o.cz, rx=o.rx, ry=o.ry, z_amp=o.z_amp, omega=o.omega, phase=o.phase,
                tilt_deg=o.tilt_deg, flap_hz=o.flap_hz, flap_amp_deg=o.flap_amp_deg, flap_phase=o.flap_phase,
                glide_duty=o.glide_duty, glide_period=o.glide_period)


def build_wildlife(clip: str = "A") -> WildlifeState:
    """Populate London 2300 urban wildlife scoped to `clip` ('A', 'B', or 'C')."""
    coll = get_collection("Wildlife2300")
    clip_u = clip.upper()
    plan = wildlife_plan(clip_u)
    state = WildlifeState(collection=coll)

    swift_body, swift_wl, swift_wr = _build_swift_parts()
    para_body, para_wl, para_wr, para_perch = _build_parakeet_parts()
    pigeon_mesh = _build_pigeon_mesh()
    bee_mesh = _build_bee_mesh()

    # 1. Wheeling 3D flapping swifts
    for si, o in enumerate(plan.swifts):
        state.swifts.append(
            _spawn_animated_bird(
                coll, f"Swift_{si:02d}", swift_body, swift_wl, swift_wr,
                shoulder_x=0.022, shoulder_z=0.005, scale=o.scale, **_orbit_kwargs(o),
            )
        )

    # 2. Perched emerald ring-necked parakeets
    for pi, (px, py, pz, sc, rot) in enumerate(plan.parakeet_perches):
        o = bpy.data.objects.new(f"ParakeetPerch_{pi:02d}", para_perch)
        o.location = (px, py, pz)
        o.scale = (sc, sc, sc)
        o.rotation_euler = (0.0, 0.0, rot)
        link_obj(o, coll)

    # 3. Tight cohesive small flock(s) of flying parakeets near the London plane crowns
    for pfi, o in enumerate(plan.parakeets_flying):
        state.parakeets_flying.append(
            _spawn_animated_bird(
                coll, f"ParakeetFly_{pfi:02d}", para_body, para_wl, para_wr,
                shoulder_x=0.034, shoulder_z=0.008, scale=o.scale, **_orbit_kwargs(o),
            )
        )

    # 4. Sculpted 3D pigeons on steps, plinths, and plaza paving
    for gi, (gx, gy, gz, sc, rot) in enumerate(plan.pigeons):
        o = bpy.data.objects.new(f"Pigeon_{gi:02d}", pigeon_mesh)
        o.location = (gx, gy, gz)
        o.scale = (sc, sc, sc)
        o.rotation_euler = (0.0, 0.0, rot)
        link_obj(o, coll)

    # 5. Sunlit hovering bees around lavender & thyme beds
    for bi, (bx, by, bz, phase, freq) in enumerate(plan.bees):
        o = bpy.data.objects.new(f"Bee_{bi:02d}", bee_mesh)
        link_obj(o, coll)
        state.bees.append(HoveringBee(obj=o, bx=bx, by=by, bz=bz, phase=phase, freq=freq))

    animate_wildlife(state, bpy.context.scene, frame=0, fps=30, motion_blur=False)
    print(
        f"Built 2300 urban wildlife (clip {clip_u}): {len(state.swifts)} swifts, "
        f"{len(plan.parakeet_perches) + len(state.parakeets_flying)} ring-necked parakeets "
        f"({len(state.parakeets_flying)} in canopy flock), "
        f"{len(plan.pigeons)} pigeons, {len(state.bees)} bees",
        flush=True,
    )
    return state


def _wing_flap_angle(b: AnimatedBird, t: float) -> float:
    """Return wing dihedral angle in radians (positive = wing raised up, negative = downstroke)."""
    # Smooth glide/flap envelope so swifts alternate rapid beats with graceful crescent glides
    cycle = ((t + b.flap_phase * 0.37) % b.glide_period) / b.glide_period
    if cycle < b.glide_duty:
        # Gliding with slight natural downward arch (crescent silhouette)
        return math.radians(-10.0 + 4.0 * math.sin(2.0 * math.pi * t * 0.6 + b.flap_phase))
    # Smooth blend into active wingbeat
    u = (cycle - b.glide_duty) / max(1e-3, 1.0 - b.glide_duty)
    env = math.sin(math.pi * u) ** 0.45
    return math.radians(b.flap_amp_deg * env * math.sin(2.0 * math.pi * b.flap_hz * t + b.flap_phase))


def animate_wildlife(
    state: WildlifeState | None,
    scene: bpy.types.Scene,
    frame: int,
    fps: int = 30,
    motion_blur: bool = True,
) -> None:
    """Deterministically animate wheeling flapping swifts, canopy parakeet flock, and bees."""
    if state is None:
        return
    t_now = frame / float(fps)
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)

    for b in state.swifts + state.parakeets_flying:
        if motion_blur:
            for obj in (b.body, b.wing_l, b.wing_r):
                if obj.animation_data:
                    obj.animation_data_clear()
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            ang = b.phase + b.omega * t
            x, y, z = orbit_position(b, t)
            vx = -b.rx * b.omega * math.sin(ang)
            vy = b.ry * b.omega * math.cos(ang)
            vz = b.z_amp * 2.0 * b.omega * math.cos(ang * 2.0 + b.phase)
            hdg = math.atan2(vx, -vy)
            speed_xy = max(0.2, math.hypot(vx, vy))
            pitch = math.atan2(vz, speed_xy) * 0.65
            bank = math.radians(b.tilt_deg) * (1.0 if b.omega > 0 else -1.0)
            b.body.location = (x, y, z)
            b.body.rotation_euler = (pitch, bank, hdg)

            # Articulated wingbeat: right wing rotates around +Y by -flap, left wing by +flap
            flap = _wing_flap_angle(b, t)
            b.wing_r.rotation_euler = (0.0, -flap, 0.0)
            b.wing_l.rotation_euler = (0.0, flap, 0.0)

            if motion_blur:
                b.body.keyframe_insert(data_path="location", frame=f)
                b.body.keyframe_insert(data_path="rotation_euler", frame=f)
                b.wing_l.keyframe_insert(data_path="rotation_euler", frame=f)
                b.wing_r.keyframe_insert(data_path="rotation_euler", frame=f)

    for bee in state.bees:
        a = bee.phase + bee.freq * t_now
        bee.obj.location = (
            bee.bx + 0.16 * math.sin(a),
            bee.by + 0.14 * math.cos(a * 1.3),
            bee.bz + 0.07 * math.sin(a * 2.1),
        )
        bee.obj.rotation_euler = (0.0, 0.0, a)
