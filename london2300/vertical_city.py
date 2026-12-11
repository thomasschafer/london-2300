"""London 2300 Vertical City: spaced alpine mountain range of tapering 680 m - 1.48 km supertall
towers (tripod megaframes, buttressed diagrid spires, and engineered timber-hybrid portals) standing
300-2750 m outside the protected St Paul's heritage precinct in three ranks fading into summer haze.

Features exposed 2.5-4 m pale-composite and timber-hybrid structural megaframes, dark graphite-blue
iridescent PV skins with pale adaptive louvre bands, full-width wind voids every 150-250 m housing
spinning wind turbines and real tree groves, slender cantilevered tower air-taxi docks, and wide
(36-54 m) elevated sky parks / sky bridges ("the second ground") with light ribbed undersides,
hanging greenery, railings, mature edge trees, and tiny people.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Vector

from .materials import MaterialPalette
from .scene_utils import get_collection, link_obj


@dataclass
class DockingPort:
    """World-space slender cantilevered tower air-taxi dock."""
    name: str
    x: float
    y: float
    z: float
    outward_yaw: float  # compass radians CW from +Y pointing into clear sky
    radius: float


@dataclass
class SkyGardenAnchor:
    """World-space terrace anchor for compact garden-tending drones hugging tower forests."""
    name: str
    x: float
    y: float
    z: float
    radius: float
    tower_name: str


@dataclass
class WindTurbineRotor:
    """Animated 3-blade wind-turbine rotor mounted inside a supertall wind void."""
    obj: bpy.types.Object
    axis_yaw: float
    omega_rad_s: float
    phase0: float


@dataclass
class VerticalCityState:
    collection: bpy.types.Collection
    docking_ports: list[DockingPort] = field(default_factory=list)
    sky_gardens: list[SkyGardenAnchor] = field(default_factory=list)
    turbines: list[WindTurbineRotor] = field(default_factory=list)


@dataclass(frozen=True)
class TowerSpec:
    name: str
    x: float
    y: float
    base_r: float       # base circumscribed radius (so overall base width ~ 1.7-2.0 * base_r -> 75-120 m)
    height: float
    rot_deg: float
    archetype: str      # "tripod_megaframe" | "buttress_diagrid" | "timber_twin_portal" | "broad_buttress_crown" | "stepped_arch_monolith"
    skin_variant: int
    has_port: bool = False
    port_z: float = 280.0
    port_side_deg: float = 250.0  # compass bearing CW from +Y pointing outward from tower


@dataclass(frozen=True)
class SkyBridgeSpec:
    name: str
    tower_a: str
    tower_b: str
    z: float
    width: float
    depth: float
    is_park: bool = True


# ---------------------------------------------------------------------------
# Fast BMesh architectural primitives
# ---------------------------------------------------------------------------

def _bm_box(
    bm: bmesh.types.BMesh,
    sx: float,
    sy: float,
    sz: float,
    cx: float,
    cy: float,
    cz: float,
    rot_z: float = 0.0,
    mat_idx: int = 0,
) -> None:
    ret = bmesh.ops.create_cube(bm, size=1.0)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    faces = set()
    for v in ret["verts"]:
        lx, ly, lz = v.co.x * sx, v.co.y * sy, v.co.z * sz
        v.co.x = cx + lx * cr - ly * sr
        v.co.y = cy + lx * sr + ly * cr
        v.co.z = cz + lz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx


def _bm_polygon_prism(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    ring0_xy: list[tuple[float, float]],
    ring1_xy: list[tuple[float, float]],
    rot_z: float,
    wall_mat: int = 1,
    cap_mat: int = 0,
) -> None:
    """Extrude/loft between two 2D local-XY rings from z0 to z1 with identical vertex counts."""
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    bot = [bm.verts.new((cx + lx * cr - ly * sr, cy + lx * sr + ly * cr, z0)) for lx, ly in ring0_xy]
    top = [bm.verts.new((cx + lx * cr - ly * sr, cy + lx * sr + ly * cr, z1)) for lx, ly in ring1_xy]
    n = len(bot)
    for i in range(n):
        j = (i + 1) % n
        try:
            f = bm.faces.new((bot[i], bot[j], top[j], top[i]))
            f.material_index = wall_mat
        except ValueError:
            pass
    try:
        fb = bm.faces.new(list(reversed(bot)))
        fb.material_index = cap_mat
    except ValueError:
        pass
    try:
        ft = bm.faces.new(top)
        ft.material_index = cap_mat
    except ValueError:
        pass


def _tripod_ring(r: float, leg_bulge: float = 0.34, flat_tip: float = 0.28) -> list[tuple[float, float]]:
    """9-vertex / 12-vertex sleek rounded-triangle / tripod cross-section (3 buttressed lobes at 120 deg)."""
    pts: list[tuple[float, float]] = []
    for k in range(3):
        a = k * (2.0 * math.pi / 3.0)
        # Flank left of lobe tip, lobe tip left/right chamfer, waist recess between lobes
        for da, rad_f in (
            (-0.18, 1.0 - flat_tip * 0.12),
            (0.18, 1.0 - flat_tip * 0.12),
            (math.pi / 3.0, 0.56 + leg_bulge * 0.18),
        ):
            ang = a + da
            pts.append((math.cos(ang) * r * rad_f, math.sin(ang) * r * rad_f))
    return pts


def _hex_ring(rx: float, ry: float) -> list[tuple[float, float]]:
    """6-sided sleek aerodynamic hexagon."""
    return [
        (math.cos(k * math.pi / 3.0) * rx, math.sin(k * math.pi / 3.0) * ry)
        for k in range(6)
    ]


def _bm_strut(
    bm: bmesh.types.BMesh,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    thickness: float,
    mat_idx: int = 0,
) -> None:
    v0 = Vector(p0)
    v1 = Vector(p1)
    d = v1 - v0
    length = d.length
    if length < 0.15:
        return
    z_axis = d / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(z_axis.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    x_axis = ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()

    ht = thickness * 0.5
    corners = ((-ht, -ht), (ht, -ht), (ht, ht), (-ht, ht))
    r0 = [bm.verts.new(v0 + x_axis * a + y_axis * b) for a, b in corners]
    r1 = [bm.verts.new(v1 + x_axis * a + y_axis * b) for a, b in corners]
    for fverts in (
        (r0[0], r0[1], r1[1], r1[0]),
        (r0[1], r0[2], r1[2], r1[1]),
        (r0[2], r0[3], r1[3], r1[2]),
        (r0[3], r0[0], r1[0], r1[3]),
        (r0[3], r0[2], r0[1], r0[0]),
        (r1[0], r1[1], r1[2], r1[3]),
    ):
        try:
            f = bm.faces.new(fverts)
            f.material_index = mat_idx
        except ValueError:
            pass


def _bm_tree_with_trunk(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z_base: float,
    crown_r: float,
    tree_h: float,
    rng: random.Random,
    mat_foliage: int,
    mat_trunk: int,
    subdiv: int = 1,
) -> None:
    """Append a realistic branching-silhouette high-altitude tree (visible tapered trunk stem +
    2-3 irregular multi-lobed craggy foliage sub-crowns) so sky forests read as real trees."""
    trunk_h = tree_h * rng.uniform(0.36, 0.48)
    _bm_strut(bm, (cx, cy, z_base), (cx + rng.uniform(-0.4, 0.4), cy + rng.uniform(-0.4, 0.4), z_base + trunk_h), max(0.55, crown_r * 0.15), mat_idx=mat_trunk)

    # 2-3 overlapping irregular craggy crown lobes per tree (breaks up spherical silhouette completely!)
    n_lobes = 3 if subdiv >= 1 else 2
    for li in range(n_lobes):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        off = crown_r * (0.0 if li == 0 else rng.uniform(0.28, 0.48))
        lx = cx + math.cos(ang) * off
        ly = cy + math.sin(ang) * off
        lz = z_base + trunk_h + tree_h * (0.28 if li == 0 else rng.uniform(0.16, 0.36))
        rx = crown_r * (rng.uniform(0.75, 1.05) if li == 0 else rng.uniform(0.55, 0.80))
        ry = rx * rng.uniform(0.84, 1.16)
        rz = tree_h * (rng.uniform(0.26, 0.36) if li == 0 else rng.uniform(0.20, 0.30))

        ret = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        ph1, ph2 = rng.uniform(0.0, 6.28), rng.uniform(0.0, 6.28)
        faces = set()
        for v in ret["verts"]:
            nx, ny, nz = v.co.x, v.co.y, v.co.z
            lobe = 0.86 + 0.26 * math.sin(nx * 4.4 + ph1) * math.cos(ny * 4.1 + ph2) + rng.uniform(-0.14, 0.14)
            v.co.x = lx + nx * rx * lobe
            v.co.y = ly + ny * ry * lobe
            v.co.z = lz + nz * (0.42 if nz < 0.0 else 1.05) * rz * lobe
            for f in v.link_faces:
                faces.add(f)
        for f in faces:
            f.material_index = mat_foliage
            f.smooth = False


def _bm_add_forest_terrace(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z_slab: float,
    rad_x: float,
    rad_y: float,
    max_tree_h: float,
    rot_z: float,
    rng: random.Random,
    mat_foliage: int,
    mat_soil: int,
    n_trees: int,
    subdiv: int = 1,
    ring_only: bool = False,
) -> None:
    """Populate a sky-garden or wind-void terrace with soil/planter bed and realistic branching trees."""
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    _bm_box(bm, rad_x * 1.55, rad_y * 1.55, 2.4, cx, cy, z_slab + 1.0, rot_z=rot_z, mat_idx=mat_soil)

    max_r = min(7.8, max(3.8, min(rad_x, rad_y) * 0.24))
    min_r = max(2.8, max_r * 0.58)
    max_th = min(max_tree_h, 24.0)
    min_th = max(8.5, max_th * 0.52)

    for i in range(n_trees):
        if ring_only:
            ang = (2.0 * math.pi * i / max(n_trees, 1)) + rng.uniform(-0.18, 0.18)
            rf = rng.uniform(0.62, 0.96) if (i % 2 == 0) else rng.uniform(0.45, 0.78)
            lx = math.cos(ang) * rad_x * rf
            ly = math.sin(ang) * rad_y * rf
        else:
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rf = math.sqrt(rng.random()) * 0.88
            lx = math.cos(ang) * rad_x * rf
            ly = math.sin(ang) * rad_y * rf
        wx = cx + lx * cr - ly * sr
        wy = cy + lx * sr + ly * cr
        _bm_tree_with_trunk(
            bm, wx, wy, z_slab + 1.8,
            rng.uniform(min_r, max_r),
            rng.uniform(min_th, max_th),
            rng, mat_foliage, mat_soil, subdiv=subdiv,
        )


def _bm_add_hanging_vine_curtain(
    bm: bmesh.types.BMesh,
    px: float,
    py: float,
    z_top: float,
    drop_len: float,
    width: float,
    rng: random.Random,
    mat_foliage: int,
) -> None:
    """Append an organic tapering cascade of hanging greenery draping down from a sky-park rim."""
    n_clumps = max(2, int(drop_len / 4.2))
    for ci in range(n_clumps):
        u = (ci + 0.5) / float(n_clumps)
        r = width * (1.0 - 0.55 * u) * rng.uniform(0.75, 1.2)
        cz = z_top - u * drop_len
        ret = bmesh.ops.create_icosphere(bm, subdivisions=0, radius=1.0)
        faces = set()
        for v in ret["verts"]:
            v.co.x = px + v.co.x * r * rng.uniform(0.85, 1.2)
            v.co.y = py + v.co.y * r * rng.uniform(0.85, 1.2)
            v.co.z = cz + v.co.z * (drop_len / n_clumps) * 0.78
            for f in v.link_faces:
                faces.add(f)
        for f in faces:
            f.material_index = mat_foliage
            f.smooth = False


def _bm_add_slender_tower_port(
    bm: bmesh.types.BMesh,
    tower_x: float,
    tower_y: float,
    z: float,
    attach_r: float,
    outward_yaw: float,
    mat_frame: int,
    mat_deck: int,
    mat_beacon: int,
) -> tuple[float, float]:
    """Build a slender aerodynamic cantilevered wing-dock integrated into the tower megaframe
    (replaces bulky flat octagonal slabs: sleek ~9 m wide blade pier with tapered underside keel
    and diagonal tension struts back to the tower). Returns touchdown pad (px, py)."""
    # Compass outward_yaw CW from +Y -> direction (sin, cos)
    ox, oy = math.sin(outward_yaw), math.cos(outward_yaw)
    tx, ty = oy, -ox  # perpendicular horizontal axis
    rot_z = math.atan2(oy, ox)  # local +X along outward arm

    arm_len = 22.0
    start_r = attach_r * 0.78
    tip_r = attach_r + arm_len
    mid_r = 0.5 * (start_r + tip_r)
    pad_r = attach_r + arm_len * 0.76

    # Slender tapered aerodynamic deck blade (narrow at attachment, clean landing apron at tip, slim 1.4 m thickness)
    deck_w = 9.2
    _bm_box(bm, tip_r - start_r, deck_w, 1.35, tower_x + ox * mid_r, tower_y + oy * mid_r, z - 0.65, rot_z=rot_z, mat_idx=mat_frame)
    # Dark non-slip docking surface inset cleanly on the outer apron
    px = tower_x + ox * pad_r
    py = tower_y + oy * pad_r
    _bm_box(bm, 11.5, deck_w * 0.84, 0.25, px, py, z + 0.05, rot_z=rot_z, mat_idx=mat_deck)

    # Tapered underside keel & twin diagonal structural struts anchoring cleanly into the tower megaframe
    for side in (-1.0, 1.0):
        p_wall_lo = (tower_x + ox * start_r + tx * side * 3.4, tower_y + oy * start_r + ty * side * 3.4, z - 19.0)
        p_wall_hi = (tower_x + ox * start_r + tx * side * 3.4, tower_y + oy * start_r + ty * side * 3.4, z + 15.0)
        p_tip = (tower_x + ox * (pad_r + 2.5) + tx * side * 3.6, tower_y + oy * (pad_r + 2.5) + ty * side * 3.6, z - 0.9)
        _bm_strut(bm, p_wall_lo, p_tip, 1.65, mat_idx=mat_frame)
        _bm_strut(bm, p_wall_hi, p_tip, 0.85, mat_idx=mat_frame)
        # Tiny restrained aviation touchdown corner pips
        bx = px + ox * 4.8 + tx * side * 3.7
        by = py + oy * 4.8 + ty * side * 3.7
        _bm_box(bm, 0.55, 0.55, 0.45, bx, by, z + 0.32, rot_z=rot_z, mat_idx=mat_beacon)

    return px, py


def _create_wind_turbine_rotor(
    name: str,
    loc: tuple[float, float, float],
    radius: float,
    axis_yaw: float,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    """Sleek 3-blade horizontal-axis architectural wind turbine rotor in pale matte composite."""
    bm = bmesh.new()
    ret_h = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=10,
        radius1=radius * 0.12, radius2=radius * 0.085, depth=radius * 0.36,
    )
    for v in ret_h["verts"]:
        v.co = Vector((v.co.x, v.co.z, -v.co.y))
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    for bi in range(3):
        ang = bi * (2.0 * math.pi / 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        segs = 4
        rings = []
        for si in range(segs + 1):
            u = si / float(segs)
            r = radius * (0.10 + 0.90 * u)
            chord = radius * (0.125 * (1.0 - 0.64 * u) + 0.032)
            thick = chord * 0.26
            pts_loc = [(-chord * 0.45, -thick * 0.5), (chord * 0.55, 0.0), (-chord * 0.45, thick * 0.5)]
            ring = []
            for px, py in pts_loc:
                wx = r * ca - px * sa
                wz = r * sa + px * ca
                wy = py + 0.04 * u * radius
                ring.append(bm.verts.new((wx, wy, wz)))
            rings.append(ring)
        for si in range(segs):
            for k in range(3):
                kn = (k + 1) % 3
                try:
                    f = bm.faces.new((rings[si][k], rings[si + 1][k], rings[si + 1][kn], rings[si][kn]))
                    f.material_index = 0
                    f.smooth = True
                except ValueError:
                    pass
        try:
            f_tip = bm.faces.new(rings[-1])
            f_tip.material_index = 0
        except ValueError:
            pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.supertall_turbine_white)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = (0.0, 0.0, axis_yaw)
    link_obj(obj, coll)
    return obj


# ---------------------------------------------------------------------------
# Material pairings: pale composite or timber-hybrid megaframe + dark PV skin + pale louvre bands
# ---------------------------------------------------------------------------

def _pick_materials(mats: MaterialPalette, variant: int) -> list[bpy.types.Material]:
    """Consistent 2300 supertall material slots:
      0 = exposed megaframe (pale composite or engineered timber-hybrid, 2.5-4 m thick)
      1 = primary facade skin (dark graphite-blue iridescent PV tiling)
      2 = pale adaptive louvre bands (contrasting sunlit horizontal zones)
      3 = dark shaded core / soil / interior wind-void soffit
      4 = high-altitude woodland foliage
      5 = docking apron deck
      6 = restrained aviation beacon
    """
    pairings = [
        # 0: Pale mineral-composite megaframe + dark iridescent PV skin + pale warm louvre bands
        (mats.supertall_mineral_pale, mats.supertall_pv_skin, mats.supertall_adaptive_warm),
        # 1: Engineered timber-hybrid megaframe + dark iridescent PV skin + warm timber adaptive louvres
        (mats.supertall_timber_hybrid, mats.supertall_pv_skin, mats.supertall_adaptive_timber),
        # 2: Pale composite megaframe + cool adaptive louvre bands + dark PV crown/core
        (mats.supertall_mineral_pale, mats.supertall_adaptive_cool, mats.supertall_pv_skin),
        # 3: Warm bronze-composite megaframe + dark iridescent PV skin + pale warm louvre bands
        (mats.supertall_bronze_alloy, mats.supertall_pv_skin, mats.supertall_adaptive_warm),
    ]
    frame_m, primary_m, band_m = pairings[variant % len(pairings)]
    return [
        frame_m,
        primary_m,
        band_m,
        mats.sky_tower_core,
        mats.supertall_forest_foliage,
        mats.vertiport_deck,
        mats.aircraft_nav_amber,
    ]


# ---------------------------------------------------------------------------
# Three Distinct Tapering 2300 Supertall Archetypes (NO boxy rectangular prisms!)
# ---------------------------------------------------------------------------

def _build_tripod_megaframe_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Gracefully tapering tripod / Y-buttressed megatower (wide 90-120 m base tapering smoothly
    to a slender architectural spire), wrapped in a bold 2.6-4.0 m exposed pale-composite or
    timber-hybrid X-diagrid megaframe, dark iridescent PV tiling, pale adaptive louvre zones,
    and full-width pierced wind voids every ~190-230 m housing spinning wind turbines and real trees."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    br = spec.base_r
    subdiv = 1 if lod == "hero" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    def _taper(z: float) -> float:
        # Calm, substantial architectural taper: broad habitable body through mid-height (~0.66 at 0.5H),
        # narrowing gracefully to ~0.32 at 0.90H before the sculpted architectural crown (NOT a needle cone!)
        f = max(0.0, min(1.0, z / h))
        return max(0.18, 1.0 - 0.68 * (f ** 1.15))

    # Full-width wind voids every ~190-220 m (generous 66 m tall pierced sky apertures!)
    void_centers = []
    z_v = 210.0
    while z_v < h * 0.76:
        void_centers.append(z_v)
        z_v += 205.0 if h < 1100.0 else 225.0
    void_half_h = 33.0

    n_tiers = 22 if lod == "hero" else (15 if lod == "mid" else 10)
    tier_h = (h * 0.90) / n_tiers
    built_void_turbines: set[int] = set()

    for ti in range(n_tiers):
        z0, z1 = ti * tier_h, (ti + 1) * tier_h
        zm = 0.5 * (z0 + z1)
        r0, r1 = br * _taper(z0), br * _taper(z1)
        rm = 0.5 * (r0 + r1)

        void_idx = -1
        for vi, vc in enumerate(void_centers):
            if abs(zm - vc) <= void_half_h:
                void_idx = vi
                break

        if void_idx >= 0 and lod != "far":
            # Full-width wind void! Only 3 slender tripod mega-legs pass through the perimeter,
            # leaving ~65% open sky right through the tower body!
            for leg_k in range(3):
                ang = leg_k * (2.0 * math.pi / 3.0)
                lx0, ly0 = math.cos(ang) * r0 * 0.78, math.sin(ang) * r0 * 0.78
                lx1, ly1 = math.cos(ang) * r1 * 0.78, math.sin(ang) * r1 * 0.78
                leg_r0, leg_r1 = r0 * 0.22, r1 * 0.22
                _bm_polygon_prism(
                    bm, spec.x + (0.5 * (lx0 + lx1)) * cr - (0.5 * (ly0 + ly1)) * sr,
                    spec.y + (0.5 * (lx0 + lx1)) * sr + (0.5 * (ly0 + ly1)) * cr,
                    z0, z1, _hex_ring(leg_r0, leg_r0), _hex_ring(leg_r1, leg_r1),
                    rot_z, wall_mat=0, cap_mat=0,
                )
            if void_idx not in built_void_turbines:
                built_void_turbines.add(void_idx)
                vc = void_centers[void_idx]
                z_floor = vc - void_half_h
                r_floor = br * _taper(z_floor)
                # Structural transfer ring slab + real woodland grove at the base of the wind void
                _bm_polygon_prism(bm, spec.x, spec.y, z_floor, z_floor + 4.0, _tripod_ring(r_floor * 1.05), _tripod_ring(r_floor * 1.05), rot_z, 0, 0)
                _bm_add_forest_terrace(
                    bm, spec.x, spec.y, z_floor + 3.6, r_floor * 0.95, r_floor * 0.95, 28.0, rot_z, rng,
                    mat_foliage=4, mat_soil=3, n_trees=34 if lod == "hero" else 16, subdiv=subdiv, ring_only=True,
                )
                if lod == "hero":
                    state.sky_gardens.append(SkyGardenAnchor(
                        f"{spec.name}_VoidGarden_{void_idx}", spec.x, spec.y, z_floor + 16.0, r_floor * 0.90, spec.name,
                    ))
                # Mount twin visible spinning pale-composite wind turbines in the upper wind aperture!
                if lod in ("hero", "mid"):
                    zt = vc + 11.0
                    rt = br * _taper(zt)
                    turb_r = min(25.0, max(13.0, rt * 0.46))
                    _bm_strut(bm, _to_w(-rt * 0.70, 0.0, zt), _to_w(rt * 0.70, 0.0, zt), max(1.8, rt * 0.042), mat_idx=0)
                    for side_off in (-rt * 0.25, rt * 0.25):
                        tx_w, ty_w, _ = _to_w(side_off, 0.0, zt)
                        rotor = _create_wind_turbine_rotor(
                            f"{spec.name}_Turbine_{void_idx}_{'L' if side_off < 0 else 'R'}",
                            (tx_w, ty_w, zt),
                            radius=turb_r * 0.82,
                            axis_yaw=rot_z,
                            mats=mats,
                            coll=coll,
                        )
                        state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.88), rng.uniform(0.0, 6.28)))
        else:
            # Cohesive dark graphite-blue PV tiling (slot 1) punctuated by pale adaptive louvre bands (slot 2)
            wall_m = 2 if (ti % 4 == 2) else 1
            _bm_polygon_prism(bm, spec.x, spec.y, z0, z1, _tripod_ring(r0 * 0.95), _tripod_ring(r1 * 0.95), rot_z, wall_mat=wall_m, cap_mat=0)
            if ti % 2 == 0 and lod != "far":
                _bm_polygon_prism(bm, spec.x, spec.y, z0, z0 + 2.2, _tripod_ring(r0 * 1.005), _tripod_ring(r0 * 1.005), rot_z, 0, 0)

    # Refined 2.4-3.4 m EXPOSED STRUCTURAL MEGAFRAME wrapping the tripod taper (architectural, never pylon-like!)
    if lod in ("hero", "mid"):
        n_diag = 12 if lod == "hero" else 8
        dh = (h * 0.90) / n_diag
        col_t = max(2.5, br * 0.056)
        diag_t = max(1.8, br * 0.036)

        def _mega_nodes(z: float) -> list[tuple[float, float, float]]:
            rz = br * _taper(z) * 1.015
            # 6 outer structural node points (2 flanking each tripod lobe tip)
            pts = []
            for k in range(3):
                a = k * (2.0 * math.pi / 3.0)
                for da in (-0.22, 0.22):
                    pts.append(_to_w(math.cos(a + da) * rz, math.sin(a + da) * rz, z))
            return pts

        for di in range(n_diag):
            z0, z1 = di * dh, (di + 1) * dh
            zm = 0.5 * (z0 + z1)
            in_void = any(abs(zm - vc) <= void_half_h * 0.9 for vc in void_centers)
            n0 = _mega_nodes(z0)
            n1 = _mega_nodes(z1)
            for k in range(6):
                kn = (k + 1) % 6
                # Heavy vertical/tapering spine mega-columns
                _bm_strut(bm, n0[k], n1[k], col_t * (1.0 - 0.35 * (z0 / h)), mat_idx=0)
                # Sweeping X-diagrid lattice braces on the broad faces (skip across open wind voids!)
                if not in_void:
                    dt = diag_t * (1.0 - 0.32 * (z0 / h))
                    _bm_strut(bm, n0[k], n1[kn], dt, mat_idx=0)
                    _bm_strut(bm, n0[kn], n1[k], dt, mat_idx=0)

    # Sweeping lower ground-anchoring tripod buttress fins (adds unmistakable 2300 megastructure flare at base!)
    if lod in ("hero", "mid"):
        but_h = h * 0.34
        for k in range(3):
            ang = k * (2.0 * math.pi / 3.0)
            p_base = _to_w(math.cos(ang) * br * 1.24, math.sin(ang) * br * 1.24, 0.0)
            p_mid = _to_w(math.cos(ang) * br * _taper(but_h * 0.55) * 1.08, math.sin(ang) * br * _taper(but_h * 0.55) * 1.08, but_h * 0.55)
            p_top = _to_w(math.cos(ang) * br * _taper(but_h) * 0.98, math.sin(ang) * br * _taper(but_h) * 0.98, but_h)
            _bm_strut(bm, p_base, p_mid, max(3.6, br * 0.085), mat_idx=0)
            _bm_strut(bm, p_mid, p_top, max(2.8, br * 0.068), mat_idx=0)

    # Sculpted calm architectural crown & slender lantern spire (habitable crown + forested top terrace, NOT a sharp needle!)
    z_c0 = h * 0.90
    r_c0 = br * _taper(z_c0)
    _bm_polygon_prism(bm, spec.x, spec.y, z_c0, h * 0.96, _tripod_ring(r_c0 * 0.90), _tripod_ring(r_c0 * 0.62), rot_z, 2, 0)
    _bm_polygon_prism(bm, spec.x, spec.y, h * 0.96, h * 1.02, _tripod_ring(r_c0 * 0.56), _tripod_ring(r_c0 * 0.34), rot_z, 1, 0)
    _bm_add_forest_terrace(
        bm, spec.x, spec.y, z_c0 + 1.0, r_c0 * 0.84, r_c0 * 0.84, 16.0, rot_z, rng,
        mat_foliage=4, mat_soil=3, n_trees=14 if lod == "hero" else 6, subdiv=subdiv, ring_only=True,
    )
    for k in range(3):
        ang = k * (2.0 * math.pi / 3.0)
        _bm_strut(bm, _to_w(math.cos(ang) * r_c0 * 0.92, math.sin(ang) * r_c0 * 0.92, z_c0), _to_w(math.cos(ang) * r_c0 * 0.28, math.sin(ang) * r_c0 * 0.28, h * 1.03), max(1.4, r_c0 * 0.08), mat_idx=0)

    # Optional slender cantilevered tower docking port
    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        r_p = br * _taper(spec.port_z)
        px, py = _bm_add_slender_tower_port(bm, spec.x, spec.y, spec.port_z, r_p, ang_rad, 0, 5, 6)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.4, ang_rad, 5.5))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_buttress_diagrid_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Monumental buttressed tapered hexagonal spire with 3 terraced sky-forest buttress shoulders,
    heavy 3 m external diagrid megaframe, dark PV skin, pale adaptive louvre bands, and full-width
    upper wind voids with spinning turbines and real woodland canopies."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    br = spec.base_r
    subdiv = 1 if lod == "hero" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    def _taper(z: float) -> float:
        f = max(0.0, min(1.0, z / h))
        return max(0.22, 0.78 * (1.0 - 0.66 * (f ** 1.12)))

    void_z = [h * 0.40, h * 0.67] if h >= 900.0 else [h * 0.54]
    void_half = 31.0
    built_voids: set[int] = set()

    # 1. Central tapering hexagonal spire body
    n_tiers = 20 if lod == "hero" else (14 if lod == "mid" else 9)
    th = (h * 0.91) / n_tiers
    for ti in range(n_tiers):
        z0, z1 = ti * th, (ti + 1) * th
        zm = 0.5 * (z0 + z1)
        r0, r1 = br * _taper(z0), br * _taper(z1)
        vi = next((i for i, vc in enumerate(void_z) if abs(zm - vc) <= void_half), -1)
        if vi >= 0 and lod != "far":
            # Full-width pierced wind void framed by 3 slim perimeter corner piers
            for k in (0, 2, 4):
                ang = k * math.pi / 3.0
                px, py, _ = _to_w(math.cos(ang) * r0 * 0.82, math.sin(ang) * r0 * 0.82, 0.0)
                _bm_polygon_prism(bm, px, py, z0, z1, _hex_ring(r0 * 0.20, r0 * 0.20), _hex_ring(r1 * 0.20, r1 * 0.20), rot_z, 0, 0)
            if vi not in built_voids:
                built_voids.add(vi)
                vc = void_z[vi]
                zf = vc - void_half
                rf = br * _taper(zf)
                _bm_polygon_prism(bm, spec.x, spec.y, zf, zf + 3.8, _hex_ring(rf * 1.06, rf * 1.06), _hex_ring(rf * 1.06, rf * 1.06), rot_z, 0, 0)
                _bm_add_forest_terrace(
                    bm, spec.x, spec.y, zf + 3.5, rf * 0.88, rf * 0.88, 20.0, rot_z, rng,
                    mat_foliage=4, mat_soil=3, n_trees=22 if lod == "hero" else 12, subdiv=subdiv, ring_only=True,
                )
                if lod in ("hero", "mid"):
                    zt = vc + 7.5
                    rt = br * _taper(zt)
                    _bm_strut(bm, _to_w(-rt * 0.72, 0.0, zt), _to_w(rt * 0.72, 0.0, zt), max(1.8, rt * 0.05), mat_idx=0)
                    rotor = _create_wind_turbine_rotor(
                        f"{spec.name}_Turbine_{vi}", (spec.x, spec.y, zt), radius=min(20.0, max(10.0, rt * 0.48)),
                        axis_yaw=rot_z, mats=mats, coll=coll,
                    )
                    state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.85), rng.uniform(0.0, 6.28)))
        else:
            wall_m = 2 if (ti % 4 == 1) else 1
            _bm_polygon_prism(bm, spec.x, spec.y, z0, z1, _hex_ring(r0 * 0.96, r0 * 0.96), _hex_ring(r1 * 0.96, r1 * 0.96), rot_z, wall_m, 0)
            if ti % 2 == 0 and lod != "far":
                _bm_polygon_prism(bm, spec.x, spec.y, z0, z0 + 2.2, _hex_ring(r0 * 1.02, r0 * 1.02), _hex_ring(r0 * 1.02, r0 * 1.02), rot_z, 0, 0)

    # 2. Three soaring structural buttress wings tapering inward & shedding into forested sky shoulders
    wing_fracs = (0.34, 0.50, 0.64)
    for wi, wf in enumerate(wing_fracs):
        ang = wi * (2.0 * math.pi / 3.0) + math.pi / 6.0
        wh = h * wf
        n_ws = 6 if lod != "far" else 3
        wsh = wh / n_ws
        for si in range(n_ws):
            z0, z1 = si * wsh, (si + 1) * wsh
            u0, u1 = z0 / wh, z1 / wh
            reach0 = br * (0.64 - 0.24 * u0)
            reach1 = br * (0.64 - 0.24 * u1)
            rx0, ry0 = br * (0.44 - 0.16 * u0), br * (0.28 - 0.10 * u0)
            rx1, ry1 = br * (0.44 - 0.16 * u1), br * (0.28 - 0.10 * u1)
            mx, my, _ = _to_w(math.cos(ang) * 0.5 * (reach0 + reach1), math.sin(ang) * 0.5 * (reach0 + reach1), 0.0)
            _bm_polygon_prism(bm, mx, my, z0, z1, _hex_ring(rx0, ry0), _hex_ring(rx1, ry1), rot_z + ang, 1 if si % 2 == 0 else 2, 0)
        # Heavy angled structural buttress spine on outer edge
        if lod in ("hero", "mid"):
            p0 = _to_w(math.cos(ang) * br * 1.08, math.sin(ang) * br * 1.08, 0.0)
            p1 = _to_w(math.cos(ang) * br * 0.68, math.sin(ang) * br * 0.68, wh)
            _bm_strut(bm, p0, p1, max(3.2, br * 0.072), mat_idx=0)
        # Real woodland forest planted on top of every buttress shoulder!
        sx, sy, _ = _to_w(math.cos(ang) * br * 0.44, math.sin(ang) * br * 0.44, 0.0)
        _bm_add_forest_terrace(
            bm, sx, sy, wh + 0.5, br * 0.30, br * 0.22, 20.0, rot_z + ang, rng,
            mat_foliage=4, mat_soil=3, n_trees=18 if lod == "hero" else 9, subdiv=subdiv, ring_only=False,
        )
        if lod == "hero" and wi < 2:
            state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_Shoulder_{wi}", sx, sy, wh + 14.0, br * 0.32, spec.name))

    # 3. Bold exposed hexagonal X-diagrid megaframe wrapping the central spire
    if lod in ("hero", "mid"):
        n_diag = 10 if lod == "hero" else 7
        dh = (h * 0.91) / n_diag
        for di in range(n_diag):
            z0, z1 = di * dh, (di + 1) * dh
            zm = 0.5 * (z0 + z1)
            in_v = any(abs(zm - vc) <= void_half * 0.9 for vc in void_z)
            r0, r1 = br * _taper(z0) * 1.03, br * _taper(z1) * 1.03
            c0 = [_to_w(math.cos(k * math.pi / 3.0) * r0, math.sin(k * math.pi / 3.0) * r0, z0) for k in range(6)]
            c1 = [_to_w(math.cos(k * math.pi / 3.0) * r1, math.sin(k * math.pi / 3.0) * r1, z1) for k in range(6)]
            ct = max(2.6, br * 0.058) * (1.0 - 0.32 * (z0 / h))
            dt = max(2.0, br * 0.044) * (1.0 - 0.32 * (z0 / h))
            for k in range(6):
                kn = (k + 1) % 6
                _bm_strut(bm, c0[k], c1[k], ct, mat_idx=0)
                if not in_v:
                    _bm_strut(bm, c0[k], c1[kn], dt, mat_idx=0)
                    _bm_strut(bm, c0[kn], c1[k], dt, mat_idx=0)

    # 4. Calm sculpted hexagonal crown & terraced sky lantern (habitable summit, NOT a needle!)
    zc = h * 0.91
    rc = br * _taper(zc)
    _bm_polygon_prism(bm, spec.x, spec.y, zc, h * 0.98, _hex_ring(rc * 0.94, rc * 0.94), _hex_ring(rc * 0.58, rc * 0.58), rot_z, 2, 0)
    _bm_polygon_prism(bm, spec.x, spec.y, h * 0.98, h * 1.03, _hex_ring(rc * 0.54, rc * 0.54), _hex_ring(rc * 0.30, rc * 0.30), rot_z, 0, 0)

    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        r_p = br * _taper(spec.port_z) * 1.15
        px, py = _bm_add_slender_tower_port(bm, spec.x, spec.y, spec.port_z, r_p, ang_rad, 0, 5, 6)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.4, ang_rad, 5.5))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_timber_twin_portal_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Two gracefully leaning, tapering blades framed in an exposed engineered timber-hybrid or
    pale-composite megaframe, enclosing a soaring central wind canyon crossed every ~190 m by
    full-width forested bridge decks and spinning wind turbines."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    br = spec.base_r
    subdiv = 1 if lod == "hero" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    # Two asymmetric leaning tapered blades
    blades = [(-1.0, h), (1.0, h * 0.90)]
    n_segs = 14 if lod != "far" else 8

    for side, bh in blades:
        sh = bh / n_segs
        for si in range(n_segs):
            z0, z1 = si * sh, (si + 1) * sh
            f0, f1 = z0 / bh, z1 / bh
            # Lean gently inward from 0.62*br at base to 0.24*br near top -> dramatic A-frame silhouette!
            ox0 = side * br * (0.62 - 0.38 * (f0 ** 0.95))
            ox1 = side * br * (0.62 - 0.38 * (f1 ** 0.95))
            rx0 = br * (0.34 * (1.0 - 0.62 * f0))
            ry0 = br * (0.68 * (1.0 - 0.66 * f0))
            rx1 = br * (0.34 * (1.0 - 0.62 * f1))
            ry1 = br * (0.68 * (1.0 - 0.66 * f1))
            mx, my, _ = _to_w(0.5 * (ox0 + ox1), 0.0, 0.0)
            wall_m = 2 if (si % 4 == 2) else 1
            _bm_polygon_prism(bm, mx, my, z0, z1, _hex_ring(rx0, ry0), _hex_ring(rx1, ry1), rot_z, wall_m, 0)
            if lod in ("hero", "mid"):
                # Heavy exposed timber/composite mega-columns & diagonal wind-braces on outer blade faces
                for sy_f in (-0.82, 0.82):
                    p0 = _to_w(ox0 + side * rx0 * 0.95, sy_f * ry0, z0)
                    p1 = _to_w(ox1 + side * rx1 * 0.95, sy_f * ry1, z1)
                    _bm_strut(bm, p0, p1, max(2.4, br * 0.056) * (1.0 - 0.35 * f0), mat_idx=0)
                if si % 2 == 0:
                    p_a0 = _to_w(ox0 + side * rx0 * 0.95, -0.82 * ry0, z0)
                    p_b1 = _to_w(ox1 + side * rx1 * 0.95, 0.82 * ry1, z1)
                    p_b0 = _to_w(ox0 + side * rx0 * 0.95, 0.82 * ry0, z0)
                    p_a1 = _to_w(ox1 + side * rx1 * 0.95, -0.82 * ry1, z1)
                    _bm_strut(bm, p_a0, p_b1, max(1.9, br * 0.042) * (1.0 - 0.3 * f0), mat_idx=0)
                    _bm_strut(bm, p_b0, p_a1, max(1.9, br * 0.042) * (1.0 - 0.3 * f0), mat_idx=0)

    # Full-width forested sky decks & spinning wind turbines crossing the open central wind canyon!
    z_deck = 185.0
    di = 0
    while z_deck < h * 0.78:
        f = z_deck / h
        span_w = br * (1.18 - 0.72 * (f ** 0.95))
        deck_d = br * (1.15 * (1.0 - 0.60 * f))
        _bm_box(bm, span_w, deck_d, 5.5, spec.x, spec.y, z_deck, rot_z=rot_z, mat_idx=0)
        _bm_add_forest_terrace(
            bm, spec.x, spec.y, z_deck + 2.8, span_w * 0.44, deck_d * 0.42, 20.0, rot_z, rng,
            mat_foliage=4, mat_soil=3, n_trees=20 if lod == "hero" else 10, subdiv=subdiv, ring_only=False,
        )
        if lod == "hero" and di < 2:
            state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_DeckGarden_{di}", spec.x, spec.y, z_deck + 14.0, span_w * 0.48, spec.name))
        # Spinning wind turbine suspended in the open wind bay ~52 m above each forest deck
        zt = z_deck + 52.0
        if lod in ("hero", "mid") and zt < h * 0.82:
            ft = zt / h
            tw = br * (1.12 - 0.68 * (ft ** 0.95))
            _bm_strut(bm, _to_w(-tw * 0.46, 0.0, zt), _to_w(tw * 0.46, 0.0, zt), max(1.8, tw * 0.035), mat_idx=0)
            rotor = _create_wind_turbine_rotor(
                f"{spec.name}_Turbine_{di}", (spec.x, spec.y, zt), radius=min(20.0, max(10.0, tw * 0.36)),
                axis_yaw=rot_z, mats=mats, coll=coll,
            )
            state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.85), rng.uniform(0.0, 6.28)))
        z_deck += 210.0
        di += 1

    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        f_p = spec.port_z / h
        r_p = br * (0.92 - 0.45 * f_p)
        px, py = _bm_add_slender_tower_port(bm, spec.x, spec.y, spec.port_z, r_p, ang_rad, 0, 5, 6)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.4, ang_rad, 5.5))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_broad_buttress_crown_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Broad-shouldered stepped-buttress supertall with a calm, flat/chamfered summit crown garden
    and cantilevered timber-and-PV solar pergola (breaks up the skyline against needle spires)."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    br = spec.base_r * 1.12
    subdiv = 1 if lod == "hero" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    # Gentle taper: keeps a stately broad upper silhouette (0.58 at summit, NOT a needle!)
    def _taper(z: float) -> float:
        u = min(1.0, max(0.0, z / h))
        return 1.0 - 0.42 * (u ** 1.05)

    void_z = [h * 0.34, h * 0.66]
    void_half = 32.0
    built_voids: set[int] = set()

    # 1. Broad chamfered octagonal-like core body with rhythmic deep horizontal sun-shades & wind voids
    n_tiers = 16 if lod == "hero" else (11 if lod == "mid" else 7)
    th = (h * 0.96) / n_tiers
    for ti in range(n_tiers):
        z0, z1 = ti * th, (ti + 1) * th
        zm = 0.5 * (z0 + z1)
        r0, r1 = br * _taper(z0), br * _taper(z1)
        vi = next((i for i, vc in enumerate(void_z) if abs(zm - vc) <= void_half), -1)
        if vi >= 0 and lod != "far":
            # Full-width open wind-void atrium held by 4 massive corner mega-piers
            for sx in (-0.72, 0.72):
                for sy in (-0.54, 0.54):
                    px, py, _ = _to_w(sx * r0, sy * r0, 0.0)
                    _bm_box(bm, r0 * 0.24, r0 * 0.24, z1 - z0 + 0.6, px, py, zm, rot_z=rot_z, mat_idx=0)
            if vi not in built_voids:
                built_voids.add(vi)
                vc = void_z[vi]
                zf = vc - void_half
                rf = br * _taper(zf)
                _bm_box(bm, rf * 1.90, rf * 1.44, 4.4, spec.x, spec.y, zf + 2.0, rot_z=rot_z, mat_idx=0)
                _bm_add_forest_terrace(
                    bm, spec.x, spec.y, zf + 4.0, rf * 0.86, rf * 0.64, 21.0, rot_z, rng,
                    mat_foliage=4, mat_soil=3, n_trees=20 if lod == "hero" else 10, subdiv=subdiv, ring_only=False,
                )
                if lod in ("hero", "mid"):
                    zt = vc + 8.0
                    rt = br * _taper(zt)
                    _bm_strut(bm, _to_w(-rt * 0.74, 0.0, zt), _to_w(rt * 0.74, 0.0, zt), max(2.0, rt * 0.045), mat_idx=0)
                    rotor = _create_wind_turbine_rotor(
                        f"{spec.name}_Turbine_{vi}", (spec.x, spec.y, zt), radius=min(20.0, max(10.0, rt * 0.42)),
                        axis_yaw=rot_z, mats=mats, coll=coll,
                    )
                    state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.85), rng.uniform(0.0, 6.28)))
        else:
            wall_m = 2 if (ti % 3 == 1) else 1
            _bm_polygon_prism(
                bm, spec.x, spec.y, z0, z1,
                _hex_ring(r0 * 1.06, r0 * 0.78),
                _hex_ring(r1 * 1.06, r1 * 0.78),
                rot_z, wall_m, 0,
            )
            if ti % 2 == 0 and lod != "far":
                _bm_polygon_prism(
                    bm, spec.x, spec.y, z0, z0 + 2.6,
                    _hex_ring(r0 * 1.12, r0 * 0.84),
                    _hex_ring(r0 * 1.12, r0 * 0.84),
                    rot_z, 0, 0,
                )

    # 2. Broad stepped structural shoulder wings on ±X stepping back into forested sky plazas
    for side, frac_h in ((-1.0, 0.46), (1.0, 0.62)):
        wh = h * frac_h
        n_ws = 5 if lod != "far" else 3
        wsh = wh / n_ws
        for si in range(n_ws):
            z0, z1 = si * wsh, (si + 1) * wsh
            u0, u1 = z0 / wh, z1 / wh
            ox = side * br * (0.86 - 0.16 * 0.5 * (u0 + u1))
            wx0, wy0 = br * (0.42 - 0.08 * u0), br * (0.58 - 0.12 * u0)
            wx1, wy1 = br * (0.42 - 0.08 * u1), br * (0.58 - 0.12 * u1)
            mx, my, _ = _to_w(ox, 0.0, 0.0)
            _bm_polygon_prism(bm, mx, my, z0, z1, _hex_ring(wx0, wy0), _hex_ring(wx1, wy1), rot_z, 1 if si % 2 == 0 else 2, 0)
        # Bold angled mega-buttress legs bracketing each shoulder
        if lod in ("hero", "mid"):
            for sy_f in (-0.48, 0.48):
                p0 = _to_w(side * br * 1.28, sy_f * br, 0.0)
                p1 = _to_w(side * br * 0.92, sy_f * br * 0.82, wh)
                _bm_strut(bm, p0, p1, max(3.4, br * 0.068), mat_idx=0)
        # Lush forested sky shoulder terrace
        sx, sy, _ = _to_w(side * br * 0.72, 0.0, 0.0)
        _bm_add_forest_terrace(
            bm, sx, sy, wh + 0.5, br * 0.36, br * 0.46, 20.0, rot_z, rng,
            mat_foliage=4, mat_soil=3, n_trees=18 if lod == "hero" else 9, subdiv=subdiv, ring_only=False,
        )
        if lod == "hero":
            state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_Shoulder_{int(side > 0)}", sx, sy, wh + 14.0, br * 0.36, spec.name))

    # 3. Exposed orthogonal-plus-brace exterior megaframe
    if lod in ("hero", "mid"):
        n_b = 8 if lod == "hero" else 5
        bh = (h * 0.96) / n_b
        for bi in range(n_b):
            z0, z1 = bi * bh, (bi + 1) * bh
            r0, r1 = br * _taper(z0), br * _taper(z1)
            ct = max(2.8, br * 0.056)
            for sx in (-0.98, 0.0, 0.98):
                for sy in (-0.72, 0.72):
                    _bm_strut(bm, _to_w(sx * r0, sy * r0, z0), _to_w(sx * r1, sy * r1, z1), ct, mat_idx=0)
            # Belt transfer truss every 2nd bay
            if bi % 2 == 1:
                for sy in (-0.72, 0.72):
                    _bm_strut(bm, _to_w(-0.98 * r1, sy * r1, z1), _to_w(0.98 * r1, sy * r1, z1), ct * 0.85, mat_idx=0)

    # 4. Flat / Chamfered Summit Crown Garden & Cantilevered Solar Pergola (distinctive flat-topped crown!)
    zc = h * 0.96
    rc = br * _taper(zc)
    _bm_box(bm, rc * 2.15, rc * 1.56, 4.8, spec.x, spec.y, zc + 2.4, rot_z=rot_z, mat_idx=0)
    _bm_add_forest_terrace(
        bm, spec.x, spec.y, zc + 4.8, rc * 0.94, rc * 0.68, 22.0, rot_z, rng,
        mat_foliage=4, mat_soil=3, n_trees=24 if lod == "hero" else 12, subdiv=subdiv, ring_only=False,
    )
    # Floating cantilevered open-lattice solar pergola canopy 24 m above the crown forest
    z_perg = zc + 26.0
    _bm_box(bm, rc * 2.28, rc * 1.62, 2.2, spec.x, spec.y, z_perg, rot_z=rot_z, mat_idx=0)
    if lod in ("hero", "mid"):
        for sx in (-0.94, 0.94):
            for sy in (-0.66, 0.66):
                _bm_strut(bm, _to_w(sx * rc, sy * rc, zc + 3.0), _to_w(sx * rc * 1.05, sy * rc * 1.02, z_perg), 2.4, mat_idx=0)

    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        r_p = br * _taper(spec.port_z) * 1.18
        px, py = _bm_add_slender_tower_port(bm, spec.x, spec.y, spec.port_z, r_p, ang_rad, 0, 5, 6)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.4, ang_rad, 5.5))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_stepped_arch_monolith_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Monumental twin-slab portal arch: two broad vertical/lightly-battered terraced towers joined at
    the summit by a wide chamfered sky-arch crown garden and crossed by mid-height forested wind portals."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    br = spec.base_r * 1.15
    subdiv = 1 if lod == "hero" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    # Twin broad stepped monolith piers standing parallel with a generous central wind canyon
    # rising seamlessly all the way into the underside of the 22 m summit sky-arch bridge!
    n_segs = 12 if lod != "far" else 7
    crown_h = 22.0
    z_arch0 = h - crown_h
    sh = z_arch0 / n_segs
    for side in (-1.0, 1.0):
        for si in range(n_segs):
            z0, z1 = si * sh, (si + 1) * sh
            u0, u1 = z0 / h, z1 / h
            # Slight outward-to-inward architectural batter (broad, grounded silhouette!)
            ox0 = side * br * (0.72 - 0.14 * u0)
            ox1 = side * br * (0.72 - 0.14 * u1)
            wx0 = br * (0.44 - 0.08 * u0)
            wy0 = br * (0.68 - 0.14 * u0)
            wx1 = br * (0.44 - 0.08 * u1)
            wy1 = br * (0.68 - 0.14 * u1)
            mx, my, _ = _to_w(0.5 * (ox0 + ox1), 0.0, 0.0)
            wall_m = 2 if (si % 3 == 2) else 1
            _bm_polygon_prism(bm, mx, my, z0, z1, _hex_ring(wx0, wy0), _hex_ring(wx1, wy1), rot_z, wall_m, 0)
            if lod in ("hero", "mid"):
                for sy_f in (-0.64, 0.64):
                    _bm_strut(
                        bm,
                        _to_w(ox0 + side * wx0 * 0.94, sy_f * wy0, z0),
                        _to_w(ox1 + side * wx1 * 0.94, sy_f * wy1, z1),
                        max(2.6, br * 0.052), mat_idx=0,
                    )

    # Mid-height forested cross-decks & wind turbines spanning the open central portal
    for di, z_frac in enumerate((0.28, 0.56)):
        zd = h * z_frac
        span_w = br * (1.28 - 0.24 * z_frac)
        deck_d = br * (1.16 - 0.22 * z_frac)
        _bm_box(bm, span_w, deck_d, 6.2, spec.x, spec.y, zd, rot_z=rot_z, mat_idx=0)
        _bm_add_forest_terrace(
            bm, spec.x, spec.y, zd + 3.2, span_w * 0.44, deck_d * 0.44, 21.0, rot_z, rng,
            mat_foliage=4, mat_soil=3, n_trees=20 if lod == "hero" else 10, subdiv=subdiv, ring_only=False,
        )
        if lod == "hero":
            state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_Portal_{di}", spec.x, spec.y, zd + 15.0, span_w * 0.46, spec.name))
        zt = zd + 56.0
        if lod in ("hero", "mid") and zt < z_arch0 - 30.0:
            _bm_strut(bm, _to_w(-span_w * 0.44, 0.0, zt), _to_w(span_w * 0.44, 0.0, zt), 2.0, mat_idx=0)
            rotor = _create_wind_turbine_rotor(
                f"{spec.name}_Turbine_{di}", (spec.x, spec.y, zt), radius=min(20.0, max(11.0, span_w * 0.30)),
                axis_yaw=rot_z, mats=mats, coll=coll,
            )
            state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.85), rng.uniform(0.0, 6.28)))

    # Grand slim open-framed summit sky-arch bridge & tall lush forested crown park (never a solid box!)
    crown_w = br * 1.98
    crown_d = br * 1.12
    crown_h = 22.0
    z_bridge = h - crown_h
    # Slim pale-composite lower & upper arch deck chords framing an open glazed wind-gallery
    _bm_box(bm, crown_w, crown_d, 4.5, spec.x, spec.y, z_bridge + 2.2, rot_z=rot_z, mat_idx=0)
    _bm_box(bm, crown_w * 1.04, crown_d * 1.04, 4.2, spec.x, spec.y, h - 2.1, rot_z=rot_z, mat_idx=0)
    _bm_box(bm, crown_w * 0.88, crown_d * 0.88, crown_h - 8.0, spec.x, spec.y, z_bridge + crown_h * 0.5, rot_z=rot_z, mat_idx=2)
    if lod in ("hero", "mid"):
        # Open diagonal sky-arch truss braces along the slim summit bridge
        for bi in range(-2, 3):
            ox_b = bi * (crown_w * 0.22)
            for sy_f in (-0.48, 0.48):
                _bm_strut(bm, _to_w(ox_b, sy_f * crown_d, z_bridge + 3.0), _to_w(ox_b, sy_f * crown_d, h - 2.0), 2.4, mat_idx=0)
    # Lush tall branching woodland rising 24-36 m above the flat summit terrace!
    _bm_add_forest_terrace(
        bm, spec.x, spec.y, h + 0.4, crown_w * 0.47, crown_d * 0.47, 34.0, rot_z, rng,
        mat_foliage=4, mat_soil=3, n_trees=32 if lod == "hero" else 14, subdiv=subdiv, ring_only=False,
    )

    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        r_p = br * 1.08
        px, py = _bm_add_slender_tower_port(bm, spec.x, spec.y, spec.port_z, r_p, ang_rad, 0, 5, 6)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.4, ang_rad, 5.5))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


# ---------------------------------------------------------------------------
# A2: Wide (36-54 m) Elevated Sky Parks & Sky Bridges ("The Second Ground")
# ---------------------------------------------------------------------------

def _build_tiny_sky_person_mesh(mats: MaterialPalette) -> bpy.types.Mesh:
    """Lightweight 1.72 m human silhouette (pale summer tunic + dark legs/head) for elevated sky parks."""
    bm = bmesh.new()
    # Slots: 0=supertall_mineral_pale (pale linen summer top), 1=supertall_composite_dark (legs/head)
    _bm_box(bm, 0.24, 0.16, 0.86, 0.0, 0.0, 0.43, mat_idx=1)
    _bm_box(bm, 0.42, 0.22, 0.62, 0.0, 0.0, 1.15, mat_idx=0)
    _bm_box(bm, 0.18, 0.18, 0.22, 0.0, 0.0, 1.59, mat_idx=1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_SkyParkPerson")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.supertall_mineral_pale)
    mesh.materials.append(mats.supertall_composite_dark)
    return mesh


def _build_sky_bridge(
    spec: SkyBridgeSpec,
    t_a: TowerSpec,
    t_b: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
    tiny_person_mesh: bpy.types.Mesh,
) -> bpy.types.Object | None:
    """Build a wide (36-54 m) 2300 elevated park / sky bridge ("the second ground") with:
    - Light pale-composite arched underside with visible structural arch ribs & open diagrid soffit,
    - Slim perimeter glazed/pale railings,
    - Dense mature branching trees along both edges and park groves,
    - Cascading hanging planting draping 8-18 m down over the bridge rims,
    - Tiny people strolling and standing at the railings on hero spans."""
    bm = bmesh.new()
    # Slots:
    #   0 = supertall_mineral_pale (light underside soffit, arch ribs, promenade deck & railings)
    #   1 = supertall_timber_hybrid (warm park boardwalk / structural cross-beams)
    #   2 = dark_glass (wind-screen glass railing panels & recessed promenade glazing)
    #   3 = supertall_forest_foliage (mature edge trees + hanging vines)
    #   4 = sky_tower_core (dark planter soil trough & tree trunks)
    mat_slots = [
        mats.supertall_mineral_pale,
        mats.supertall_timber_hybrid,
        mats.dark_glass,
        mats.supertall_forest_foliage,
        mats.sky_tower_core,
    ]

    p0 = Vector((t_a.x, t_a.y, spec.z))
    p1 = Vector((t_b.x, t_b.y, spec.z))
    delta = p1 - p0
    span = delta.length
    if span < 40.0:
        bm.free()
        return None
    ux, uy = delta.x / span, delta.y / span
    nx, ny = -uy, ux
    rot_z = math.atan2(uy, ux)
    mx, my = 0.5 * (t_a.x + t_b.x), 0.5 * (t_a.y + t_b.y)

    # 1. Wide sculpted pale-composite park deck slab (36-54 m wide!) + warm timber central promenade
    _bm_box(bm, span, spec.width, 2.8, mx, my, spec.z, rot_z=rot_z, mat_idx=0)
    _bm_box(bm, span * 0.94, spec.width * 0.42, 0.6, mx, my, spec.z + 1.5, rot_z=rot_z, mat_idx=1)

    # 2. Light pale-composite structural underside: parabolic arched ribs + cross-diaphragms + open diagrid!
    n_bays = max(8, min(16, int(round(span / 22.0)))) if lod != "far" else 5
    arch_drop = min(32.0, span * 0.11)
    z_top = spec.z - 1.2
    z_bot_mid = spec.z - 4.8 - spec.depth * 0.35

    # Sculpted light-coloured parabolic belly soffit (catches warm bounce light from below!)
    for bi in range(n_bays):
        u0 = bi / float(n_bays)
        u1 = (bi + 1) / float(n_bays)
        um = 0.5 * (u0 + u1)
        parab = 4.0 * (um - 0.5) * (um - 0.5)
        z_soff = z_bot_mid - arch_drop * parab * 0.52
        seg_l = span / float(n_bays)
        sx = t_a.x + ux * (span * um)
        sy = t_a.y + uy * (span * um)
        _bm_box(bm, seg_l * 1.02, spec.width * 0.86, 1.4, sx, sy, z_soff, rot_z=rot_z, mat_idx=0)

    # Visible pale structural arch chords & diagrid truss ribs across 3 longitudinal rib lines (left, center, right)
    rib_sides = (-0.48, 0.0, 0.48) if lod == "hero" else (-0.48, 0.48)
    for side in rib_sides:
        ox, oy = nx * spec.width * side, ny * spec.width * side
        prev_t = None
        prev_b = None
        for bi in range(n_bays + 1):
            u = bi / float(n_bays)
            parab = 4.0 * (u - 0.5) * (u - 0.5)
            zb = z_bot_mid - arch_drop * parab
            px = t_a.x + ux * (span * u) + ox
            py = t_a.y + uy * (span * u) + oy
            pt_t = (px, py, z_top)
            pt_b = (px, py, zb)
            if prev_t is not None:
                _bm_strut(bm, prev_t, pt_t, 1.8, mat_idx=0)
                _bm_strut(bm, prev_b, pt_b, 2.6, mat_idx=0)
                if lod in ("hero", "mid"):
                    _bm_strut(bm, prev_b, pt_t, 1.35, mat_idx=0)
                    _bm_strut(bm, prev_t, pt_b, 1.35, mat_idx=0)
            # Transverse cross-beams connecting left & right arches underneath
            if side < 0.0 and lod in ("hero", "mid") and bi % 2 == 0:
                pt_b_r = (t_a.x + ux * (span * u) + nx * spec.width * 0.48, t_a.y + uy * (span * u) + ny * spec.width * 0.48, zb)
                _bm_strut(bm, pt_b, pt_b_r, 1.4, mat_idx=1)
            prev_t, prev_b = pt_t, pt_b

    # 3. Perimeter pale railings & glazed windbreaks along both promenade edges
    for side in (-0.485, 0.485):
        rx = mx + nx * spec.width * side
        ry = my + ny * spec.width * side
        # Low carved planter/balustrade kerb + slim glass wind screen + pale top handrail
        _bm_box(bm, span * 0.94, 0.9, 1.2, rx, ry, spec.z + 1.9, rot_z=rot_z, mat_idx=0)
        _bm_box(bm, span * 0.94, 0.16, 1.8, rx, ry, spec.z + 3.2, rot_z=rot_z, mat_idx=2)
        _bm_box(bm, span * 0.94, 0.35, 0.28, rx, ry, spec.z + 4.15, rot_z=rot_z, mat_idx=0)

    # 4. Mature trees densely planted along the edges & groves + cascading hanging planting off both edges!
    if spec.is_park:
        # Continuous soil planter beds along both edges
        for side in (-0.34, 0.34):
            _bm_box(bm, span * 0.88, spec.width * 0.24, 1.8, mx + nx * spec.width * side, my + ny * spec.width * side, spec.z + 2.0, rot_z=rot_z, mat_idx=4)

        n_trees = max(32, int(span / 5.5)) if lod != "far" else max(14, int(span / 12.0))
        subdiv = 1 if lod == "hero" else 0
        for ti in range(n_trees):
            u = 0.09 + 0.82 * (ti + rng.uniform(0.12, 0.88)) / float(n_trees)
            # Concentrate mature trees along both sunlit outer edges (forming dramatic sky-park silhouettes!)
            edge_side = -1.0 if (ti % 2 == 0) else 1.0
            lat = edge_side * rng.uniform(0.24, 0.43) * spec.width
            tx = t_a.x + ux * (span * u) + nx * lat
            ty = t_a.y + uy * (span * u) + ny * lat
            _bm_tree_with_trunk(
                bm, tx, ty, spec.z + 2.4,
                crown_r=rng.uniform(4.2, 7.6),
                tree_h=rng.uniform(11.0, 21.0),
                rng=rng, mat_foliage=3, mat_trunk=4, subdiv=subdiv,
            )

        # Hanging / cascading trailing vines draping 8-18 m down over both outer deck rims!
        n_vines = max(24, int(span / 8.0)) if lod != "far" else 10
        for vi in range(n_vines):
            u = 0.10 + 0.80 * (vi + rng.uniform(0.1, 0.9)) / float(n_vines)
            for side in (-0.495, 0.495):
                if rng.random() < 0.32:
                    continue
                vx = t_a.x + ux * (span * u) + nx * spec.width * side
                vy = t_a.y + uy * (span * u) + ny * spec.width * side
                _bm_add_hanging_vine_curtain(
                    bm, vx, vy, spec.z + 1.2,
                    drop_len=rng.uniform(7.5, 18.5),
                    width=rng.uniform(2.2, 4.4),
                    rng=rng, mat_foliage=3,
                )

        if lod == "hero":
            state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_Park", mx, my, spec.z + 12.0, min(span * 0.22, 32.0), spec.name))

            # 5. Tiny people strolling & standing along the railings of the wide elevated sky parks!
            n_people = max(14, min(28, int(span / 10.0)))
            for pi in range(n_people):
                u = 0.14 + 0.72 * rng.random()
                # Cluster slightly along the sunny promenade edge and central walkway
                lat = rng.choice((-0.44, -0.14, 0.0, 0.14, 0.44)) * spec.width + rng.uniform(-1.5, 1.5)
                px = t_a.x + ux * (span * u) + nx * lat
                py = t_a.y + uy * (span * u) + ny * lat
                p_obj = bpy.data.objects.new(f"{spec.name}_Person_{pi}", tiny_person_mesh)
                p_obj.location = (px, py, spec.z + 1.75)
                p_obj.rotation_euler = (0.0, 0.0, rot_z + rng.uniform(0.0, 2.0 * math.pi))
                sc = rng.uniform(0.95, 1.12)
                p_obj.scale = (sc, sc, sc)
                link_obj(p_obj, coll)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


# ---------------------------------------------------------------------------
# Spaced Mountain-Range Masterplan (3 Ranks: 680-960 m, 1200-1700 m, 2050-2750 m)
# Strictly outside the heritage precinct & St Paul's SW protected view corridor!
# ---------------------------------------------------------------------------

def _get_tower_masterplan() -> list[TowerSpec]:
    """28 well-spaced supertalls (680 m - 1,480 m) standing well back beyond Bishopsgate,
    Liverpool Street, Moorgate, and Farringdon — 200-350 m apart in three distinct ranks fading
    through summer haze, mixing five distinct architectural families (broad flat-topped crown
    gardens, monumental stepped-arch monoliths, timber twin portals, buttressed diagrids, and
    tripod megaframes) so the skyline reads as built over decades by different architects."""
    return [
        # --- RANK 1: East & North-East (beyond Bishopsgate & Liverpool St, d ~ 720-950 m, spaced ~250 m apart!) ---
        TowerSpec("VC_CornhillTripod",     750.0, -150.0, 54.0,  710.0,  22.0, "broad_buttress_crown",  0),
        TowerSpec("VC_BishopsgateSpire",   770.0,  118.0, 56.0,  995.0,  14.0, "buttress_diagrid",      0, has_port=True, port_z=310.0, port_side_deg=258.0),
        TowerSpec("VC_LiverpoolTripod",    705.0,  390.0, 54.0,  845.0,  32.0, "stepped_arch_monolith", 1, has_port=True, port_z=270.0, port_side_deg=242.0),
        TowerSpec("VC_BroadgatePortal",    545.0,  640.0, 50.0,  790.0, -24.0, "timber_twin_portal",    1),
        TowerSpec("VC_MoorgateTripod",     230.0,  740.0, 52.0,  910.0,  18.0, "tripod_megaframe",      0, has_port=True, port_z=285.0, port_side_deg=210.0),

        # --- RANK 2: Mid East & North-East (Shoreditch / Aldgate / Spitalfields / Old St, d ~ 1,220-1,680 m) ---
        TowerSpec("VC_AldgateTripod",     1260.0,  -15.0, 60.0, 1140.0, -18.0, "stepped_arch_monolith", 3),
        TowerSpec("VC_SpitalfieldsSpire", 1290.0,  305.0, 62.0, 1320.0,  28.0, "tripod_megaframe",      0, has_port=True, port_z=370.0, port_side_deg=256.0),
        TowerSpec("VC_ShoreditchPortal",  1160.0,  685.0, 58.0, 1080.0,  12.0, "broad_buttress_crown",  1),
        TowerSpec("VC_FenchurchFarSpire", 1360.0, -340.0, 56.0, 1040.0,  34.0, "buttress_diagrid",      2),
        TowerSpec("VC_OldStSummit",        760.0, 1140.0, 60.0, 1260.0, -22.0, "timber_twin_portal",    0),
        TowerSpec("VC_FinsburyMassif",     185.0, 1280.0, 62.0, 1210.0,  30.0, "broad_buttress_crown",  3),

        # --- RANK 3: Far East & NE Horizon (Whitechapel / Bethnal Green / Mile End / Hackney, d ~ 2,050-2,750 m) ---
        TowerSpec("VC_WhitechapelPeak",   2140.0,  195.0, 66.0, 1420.0,  20.0, "broad_buttress_crown",  0),
        TowerSpec("VC_WappingHorizon",    2280.0, -220.0, 60.0, 1220.0, -16.0, "buttress_diagrid",      2),
        TowerSpec("VC_BethnalGreenPeak",  2080.0,  720.0, 62.0, 1340.0,  32.0, "stepped_arch_monolith", 1),
        TowerSpec("VC_MileEndSummit",     2680.0,  460.0, 66.0, 1480.0,  10.0, "tripod_megaframe",      0),
        TowerSpec("VC_HaggerstonPeak",    1760.0, 1420.0, 62.0, 1360.0, -26.0, "broad_buttress_crown",  3),
        TowerSpec("VC_AngelHorizon",       960.0, 1920.0, 62.0, 1390.0,  24.0, "buttress_diagrid",      0),

        # --- NORTH & WNW RANGE (Barbican-North / Clerkenwell / Farringdon / Holborn-North) ---
        TowerSpec("VC_BunhillSpire",      -125.0,  810.0, 54.0,  815.0, -16.0, "broad_buttress_crown",  1),
        TowerSpec("VC_BarbicanTripod",    -445.0,  805.0, 54.0,  920.0,  26.0, "stepped_arch_monolith", 0),
        TowerSpec("VC_ClerkenwellPortal", -790.0,  735.0, 52.0,  880.0, -20.0, "timber_twin_portal",    1, has_port=True, port_z=290.0, port_side_deg=165.0),
        TowerSpec("VC_FarringdonTripod", -1155.0,  475.0, 56.0,  990.0,  24.0, "tripod_megaframe",      0, has_port=True, port_z=305.0, port_side_deg=115.0),
        TowerSpec("VC_HolbornSpire",     -1275.0,  230.0, 54.0,  825.0, -18.0, "broad_buttress_crown",  1),

        # Rank 2 WNW & North (staggered behind the Cheapside canyon & Barbican gaps)
        TowerSpec("VC_HattonSummit",     -1690.0,  430.0, 60.0, 1210.0,  18.0, "stepped_arch_monolith", 3),
        TowerSpec("VC_ClerkenwellPeak",  -1520.0,  860.0, 60.0, 1310.0, -24.0, "buttress_diagrid",      0),
        TowerSpec("VC_GoswellMassif",     -960.0, 1320.0, 62.0, 1260.0,  22.0, "broad_buttress_crown",  2),
        TowerSpec("VC_IslingtonSpire",    -340.0, 1460.0, 58.0, 1290.0, -14.0, "tripod_megaframe",      1),

        # Rank 3 Far WNW & North Horizon (nearly merging into sky)
        TowerSpec("VC_BloomsburyHorizon",-2380.0,  560.0, 64.0, 1370.0,  20.0, "broad_buttress_crown",  0),
        TowerSpec("VC_KingsCrossHorizon",-1980.0, 1280.0, 64.0, 1440.0, -18.0, "stepped_arch_monolith", 3),
    ]


def _get_sky_bridge_masterplan() -> list[SkyBridgeSpec]:
    """Six wide (36-54 m) elevated sky parks & sky bridges ('the second ground') at ~195-405 m:
    - Two signature Eastern sky parks clearly visible from Bank (Clip A),
    - One wide Cheapside Vista sky park closing the Cheapside street canyon (Clips B & A),
    - One wide Northern sky park showcased in Clip C's NNE vertical-city look-up,
    - Two mid-rank distant elevated parks deepening the second-ground horizon."""
    return [
        # 1-2. Bank / Eastern Range Second Ground (clearly visible above Royal Exchange & in Clip A look-up!)
        SkyBridgeSpec("SB_Eastern_LowPark",     "VC_CornhillTripod",   "VC_BishopsgateSpire", 210.0, 48.0, 16.0, is_park=True),
        SkyBridgeSpec("SB_Eastern_HighPark",    "VC_BishopsgateSpire", "VC_LiverpoolTripod",  365.0, 40.0, 15.0, is_park=True),

        # 3. Cheapside Vista Second Ground (raised to 290 m so it clears the 11-14 m Cheapside canopy in BOTH approach & look-up!)
        SkyBridgeSpec("SB_Cheapside_VistaPark", "VC_FarringdonTripod", "VC_HolbornSpire",     290.0, 52.0, 16.0, is_park=True),

        # 4. Northern Range Second Ground (raised to 365 m so it soars cleanly ABOVE Paternoster rooflines in Clip C look-up!)
        SkyBridgeSpec("SB_Northern_SkyPark",    "VC_BunhillSpire",     "VC_MoorgateTripod",   365.0, 54.0, 16.0, is_park=True),

        # 5-6. Mid-rank elevated sky parks deepening the 3D horizon in haze
        SkyBridgeSpec("SB_MidEast_SkyPark",     "VC_AldgateTripod",    "VC_SpitalfieldsSpire", 395.0, 44.0, 16.0, is_park=True),
        SkyBridgeSpec("SB_Clerkenwell_SkyPark", "VC_BarbicanTripod",   "VC_ClerkenwellPortal", 315.0, 44.0, 15.0, is_park=True),
    ]


def build_vertical_city(mats: MaterialPalette, clip: str = "A") -> VerticalCityState:
    """Build London 2300's spaced tapering supertall mountain range, wide elevated sky parks,
    wind turbines, and slender cantilevered tower ports."""
    coll = get_collection("VerticalCity2300")
    state = VerticalCityState(collection=coll)
    clip_u = clip.upper()
    focus_xy = {"A": (0.0, 0.0), "B": (-310.0, 76.0), "C": (-575.0, 108.0)}.get(clip_u, (0.0, 0.0))

    specs = _get_tower_masterplan()
    by_name = {s.name: s for s in specs}
    rng = random.Random(230055)

    builders = {
        "tripod_megaframe": _build_tripod_megaframe_tower,
        "buttress_diagrid": _build_buttress_diagrid_tower,
        "timber_twin_portal": _build_timber_twin_portal_tower,
        "broad_buttress_crown": _build_broad_buttress_crown_tower,
        "stepped_arch_monolith": _build_stepped_arch_monolith_tower,
    }

    hero_r = 1600.0 if clip_u in ("B", "C") else 1450.0
    lod_counts = {"hero": 0, "mid": 0, "far": 0}
    for spec in specs:
        d = math.hypot(spec.x - focus_xy[0], spec.y - focus_xy[1])
        if d < hero_r:
            lod = "hero"
        elif d < 2250.0:
            lod = "mid"
        else:
            lod = "far"
        lod_counts[lod] += 1
        builders[spec.archetype](spec, lod, mats, coll, state, rng)

    tiny_person_mesh = _build_tiny_sky_person_mesh(mats)
    bridges = _get_sky_bridge_masterplan()
    built_bridges = 0
    for bspec in bridges:
        t_a = by_name[bspec.tower_a]
        t_b = by_name[bspec.tower_b]
        mx = 0.5 * (t_a.x + t_b.x)
        my = 0.5 * (t_a.y + t_b.y)
        d = math.hypot(mx - focus_xy[0], my - focus_xy[1])
        lod = "hero" if d < 1450.0 else ("mid" if d < 2200.0 else "far")
        obj = _build_sky_bridge(bspec, t_a, t_b, lod, mats, coll, state, rng, tiny_person_mesh)
        if obj is not None:
            built_bridges += 1

    print(
        f"Built 2300 vertical city (clip {clip_u}): {len(specs)} tapering supertall towers "
        f"(hero={lod_counts['hero']}, mid={lod_counts['mid']}, far={lod_counts['far']}), "
        f"{built_bridges} wide elevated sky parks, {len(state.turbines)} wind turbines, "
        f"{len(state.docking_ports)} slender tower ports",
        flush=True,
    )
    return state


def animate_vertical_city(
    vc_state: VerticalCityState | None,
    scene: bpy.types.Scene,
    frame: int,
    fps: int = 30,
    motion_blur: bool = True,
) -> None:
    """Smoothly spin the architectural wind turbines inside supertall wind voids."""
    if vc_state is None or not vc_state.turbines:
        return
    df_list = (-1, 0, 1) if (motion_blur and scene.render.use_motion_blur) else (0,)
    for tr in vc_state.turbines:
        obj = tr.obj
        if motion_blur and obj.animation_data:
            obj.animation_data_clear()
        obj.rotation_mode = "ZYX"
        for df in df_list:
            f = frame + df
            t = max(0.0, f / float(fps))
            spin = tr.phase0 + tr.omega_rad_s * t
            obj.rotation_euler = (0.0, spin, tr.axis_yaw)
            if motion_blur:
                obj.keyframe_insert(data_path="rotation_euler", frame=f)
