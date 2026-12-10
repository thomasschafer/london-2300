"""London 2300 Vertical City: mountain range of 600 m - 1.5 km supertall towers outside the protected
St Paul's view corridors, linked by multi-level sky bridges and elevated parks (150 - 440 m), with
exposed structural lattices, carved vertical forests, pierced wind portals with spinning wind turbines,
PV iridescent skins, adaptive shading facades, and cantilevered air-taxi docking ports.

Built with distance-adaptive LOD per clip so the entire 47-tower skyline builds in ~1-2 s, keeps total
geometry lean (~120k tris), and renders with minimal memory or ray-tracing overhead.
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
    """World-space cantilevered tower or sky-bridge vertiport pad for air-taxi/cargo docking."""
    name: str
    x: float
    y: float
    z: float
    outward_yaw: float  # radians, direction pointing outward from tower into clear air
    radius: float


@dataclass
class SkyGardenAnchor:
    """World-space terrace anchor for garden-tending drones patrolling tower forests & sky parks."""
    name: str
    x: float
    y: float
    z: float
    radius: float
    tower_name: str


@dataclass
class WindTurbineRotor:
    """Animated wind-turbine rotor mounted inside a supertall wind portal."""
    obj: bpy.types.Object
    axis_yaw: float  # horizontal heading of turbine shaft
    omega_rad_s: float  # calm majestic angular velocity (~0.5 - 0.85 rad/s)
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
    base_w: float
    base_d: float
    height: float
    rot_deg: float
    archetype: str  # "diagrid_forest" | "twin_portal" | "stepped_buttress" | "terraced_timber" | "sky_arch"
    skin_variant: int  # selects facade & exoskeleton material pairing
    has_port: bool = False
    port_z: float = 240.0
    port_side_deg: float = 240.0  # outward facing side for cantilevered vertiport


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
# Low-level fast BMesh architectural primitives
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


def _bm_tapered_prism(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    w0: float,
    d0: float,
    w1: float,
    d1: float,
    rot_z: float,
    chamfer: float = 0.16,
    wall_mat: int = 1,
    cap_mat: int = 0,
) -> None:
    """Create a chamfered rectangular / octagonal tapered architectural shaft segment from z0 to z1."""
    cr, sr = math.cos(rot_z), math.sin(rot_z)

    def _ring(w: float, d: float, z: float) -> list[bmesh.types.BMVert]:
        hw, hd = w * 0.5, d * 0.5
        if chamfer > 0.01:
            cw, cd = hw * chamfer, hd * chamfer
            pts = [
                (-hw + cw, -hd),
                (hw - cw, -hd),
                (hw, -hd + cd),
                (hw, hd - cd),
                (hw - cw, hd),
                (-hw + cw, hd),
                (-hw, hd - cd),
                (-hw, -hd + cd),
            ]
        else:
            pts = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
        return [bm.verts.new((cx + lx * cr - ly * sr, cy + lx * sr + ly * cr, z)) for lx, ly in pts]

    bot = _ring(w0, d0, z0)
    top = _ring(w1, d1, z1)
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
    if length < 0.1:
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


def _bm_canopy_cluster(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    cz: float,
    rx: float,
    ry: float,
    rz: float,
    rng: random.Random,
    mat_idx: int,
    subdiv: int = 1,
) -> None:
    """Append a crisp, craggy, multi-lobed individual tree crown (NEVER a giant smooth green balloon).
    Uses faceted high-variation botanical lobing so canopies read as real leafy woodland from 400-1500 m."""
    ret = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    ph1 = rng.uniform(0.0, 6.28)
    ph2 = rng.uniform(0.0, 6.28)
    ph3 = rng.uniform(0.0, 6.28)
    faces = set()
    for v in ret["verts"]:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        # Craggy multi-harmonic leafy lobing + per-vertex organic jitter
        lobe = (
            0.88
            + 0.24 * math.sin(nx * 4.5 + ph1) * math.cos(ny * 4.2 + ph2)
            + 0.16 * math.sin((nx - ny) * 5.8 + ph3)
            + rng.uniform(-0.14, 0.14)
        )
        # Slightly broader umbrella/irregular crown silhouette, flat/tucked underside
        lz = nz * (0.38 if nz < 0.0 else 1.05) * rz * lobe
        v.co.x = cx + nx * rx * lobe
        v.co.y = cy + ny * ry * lobe
        v.co.z = cz + lz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx
        f.smooth = False  # Faceted leafy micro-planes catch sunlit/shaded dapple instead of smooth plastic sheen!


def _bm_add_forest_terrace(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z_slab: float,
    w: float,
    d: float,
    canopy_h: float,
    rot_z: float,
    rng: random.Random,
    mat_foliage: int,
    n_trees: int,
    subdiv: int = 1,
    ring_only: bool = False,
    mat_soil: int = 3,
) -> None:
    """Populate a sky-garden or setback terrace with a grounded soil/undergrowth plinth and a dense
    multi-tiered woodland of small individual craggy tree crowns (r = 3.2 - 7.5 m, never giant blobs)."""
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    # Grounded dark undergrowth / soil planter bed so trees never sit directly on bare concrete
    _bm_box(bm, w * 0.90, d * 0.90, 2.8, cx, cy, z_slab + 1.2, rot_z=rot_z, mat_idx=mat_soil)

    # Cap individual tree radii to realistic mature London-plane / stone-pine sizes (4.0 - 8.2 m radius!)
    max_r = min(8.2, max(4.2, min(w, d) * 0.135))
    min_r = max(3.2, max_r * 0.58)
    max_th = min(canopy_h * 1.08, 28.0)
    min_th = max(8.5, max_th * 0.48)

    for i in range(n_trees):
        if ring_only:
            # Dense staggered woodland ring spilling right to the sunlit outer terrace rim!
            ang = (2.0 * math.pi * i / max(n_trees, 1)) + rng.uniform(-0.18, 0.18)
            rad_f = rng.uniform(0.38, 0.54) if (i % 2 == 0) else rng.uniform(0.28, 0.43)
            lx = math.cos(ang) * w * rad_f
            ly = math.sin(ang) * d * rad_f
        else:
            lx = rng.uniform(-0.46, 0.46) * w
            ly = rng.uniform(-0.46, 0.46) * d
        wx = cx + lx * cr - ly * sr
        wy = cy + lx * sr + ly * cr
        tr = rng.uniform(min_r, max_r)
        th = rng.uniform(min_th, max_th)
        _bm_canopy_cluster(
            bm, wx, wy, z_slab + 2.0 + th * 0.48,
            tr, tr * rng.uniform(0.84, 1.16), th * 0.58,
            rng, mat_foliage, subdiv=subdiv,
        )


def _bm_add_vertiport(
    bm: bmesh.types.BMesh,
    cx: float,
    cy: float,
    z: float,
    pad_r: float,
    rot_z: float,
    mat_frame: int,
    mat_deck: int,
    mat_beacon: int,
) -> None:
    """Add a cantilevered octagonal air-taxi docking terrace with structural underside brackets."""
    # Octagonal deck slab
    _bm_tapered_prism(
        bm, cx, cy, z - 2.6, z, pad_r * 1.85, pad_r * 1.85, pad_r * 2.0, pad_r * 2.0,
        rot_z=rot_z, chamfer=0.29, wall_mat=mat_frame, cap_mat=mat_deck,
    )
    # Subtle rim parapet + tiny perimeter approach beacons (non-neon, physical aviation markers)
    for k in range(4):
        ang = rot_z + k * math.pi * 0.5 + math.pi * 0.25
        bx = cx + math.cos(ang) * pad_r * 0.88
        by = cy + math.sin(ang) * pad_r * 0.88
        _bm_box(bm, 0.9, 0.9, 0.6, bx, by, z + 0.35, rot_z=rot_z, mat_idx=mat_beacon)


def _create_wind_turbine_rotor(
    name: str,
    loc: tuple[float, float, float],
    radius: float,
    axis_yaw: float,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a sleek 3-blade horizontal-axis architectural wind turbine rotor facing along local +Y."""
    bm = bmesh.new()
    # Hub nacelle (along local Y)
    ret_h = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=10, radius1=radius * 0.11, radius2=radius * 0.08, depth=radius * 0.34)
    for v in ret_h["verts"]:
        # Rotate cylinder Z -> Y
        v.co = Vector((v.co.x, v.co.z, -v.co.y))
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    # 3 tapered aerofoil blades in the local XZ plane
    for bi in range(3):
        ang = bi * (2.0 * math.pi / 3.0)
        ca, sa = math.cos(ang), math.sin(ang)
        segs = 4
        rings = []
        for si in range(segs + 1):
            u = si / float(segs)
            r = radius * (0.09 + 0.91 * u)
            chord = radius * (0.11 * (1.0 - 0.68 * u) + 0.025)
            thick = chord * 0.24
            pts_loc = [
                (-chord * 0.45, -thick * 0.5),
                (chord * 0.55, 0.0),
                (-chord * 0.45, thick * 0.5),
            ]
            ring = []
            for px, py in pts_loc:
                # Radial vector along (ca, 0, sa), tangential (-sa, 0, ca)
                wx = r * ca - px * sa
                wz = r * sa + px * ca
                wy = py + 0.05 * u * radius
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
# Five Distinct 2300 Supertall Architectural Archetypes
# ---------------------------------------------------------------------------

def _pick_materials(mats: MaterialPalette, variant: int) -> list[bpy.types.Material]:
    """Return consistent, cohesive per-tower material slots (no zebra-striped stacking!):
      0 = exoskeleton / primary structural lattice
      1 = primary unified facade skin across the tower body
      2 = secondary accent / crown / PV mechanical collar skin
      3 = shadowed inner core / dark louvered mechanical refuge band
      4 = elevated forest foliage
      5 = vertiport deck
      6 = subtle aviation beacon
    """
    pairings = [
        # 0: Dark carbon-composite diagrid + warm adaptive mineral facade + dark PV crown/collar
        (mats.supertall_composite_dark, mats.supertall_adaptive_warm, mats.supertall_pv_skin),
        # 1: Sleek mineral-stone exoskeleton + dark iridescent PV skin body (dramatic dark tower!)
        (mats.supertall_mineral_pale, mats.supertall_pv_skin, mats.supertall_adaptive_cool),
        # 2: Engineered timber-hybrid ribs + warm timber-composite adaptive facade
        (mats.supertall_timber_hybrid, mats.supertall_adaptive_timber, mats.supertall_pv_skin),
        # 3: Bronze-alloy exoskeleton + cool adaptive-glass facade + dark PV collar
        (mats.supertall_bronze_alloy, mats.supertall_adaptive_cool, mats.supertall_pv_skin),
        # 4: Dark bronze-composite structure + dark iridescent PV skin body
        (mats.supertall_bronze_alloy, mats.supertall_pv_skin, mats.supertall_adaptive_warm),
    ]
    frame_m, fac_m, pv_m = pairings[variant % len(pairings)]
    return [
        frame_m,
        fac_m,
        pv_m,
        mats.sky_tower_core,
        mats.supertall_forest_foliage,
        mats.vertiport_deck,
        mats.aircraft_nav_amber,
    ]


def _build_diagrid_forest_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Slender tapering octagonal/chamfered megatower with flush-integrated structural diagrid,
    cohesive primary facade identity, subtle recessed mechanical refuge bands, dense multi-tree
    carved sky-forest voids, and a generous open upper wind portal housing aligned wind turbines."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    bw, bd = spec.base_w, spec.base_d

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    def _taper(z: float) -> float:
        f = max(0.0, min(1.0, z / h))
        return 1.04 - 0.06 * min(f * 5.0, 1.0) - 0.40 * (f ** 1.24)

    # Carved sky-forest voids + wide 2-tier wind-through portal at 0.64..0.75 H
    garden_bands = [(0.23, 0.285), (0.48, 0.535)]
    if h >= 1050.0:
        garden_bands.append((0.83, 0.875))
    portal_band = (0.65, 0.74)

    n_tiers = 20 if lod == "hero" else (14 if lod == "mid" else 10)
    tier_h = h / n_tiers
    subdiv = 1 if lod == "hero" else 0
    portal_turbine_built = False

    for ti in range(n_tiers):
        z0, z1 = ti * tier_h, (ti + 1) * tier_h
        zm = 0.5 * (z0 + z1)
        f_mid = zm / h
        s0, s1 = _taper(z0), _taper(z1)
        w0, d0 = bw * s0, bd * s0
        w1, d1 = bw * s1, bd * s1
        wm, dm = 0.5 * (w0 + w1), 0.5 * (d0 + d1)

        in_portal = portal_band[0] <= f_mid <= portal_band[1]
        in_garden = any(g0 <= f_mid <= g1 for g0, g1 in garden_bands)

        if in_portal:
            # Generous open wind-through portal (56% central sky aperture!) framed by slim edge piers
            for side in (-1.0, 1.0):
                px0, py0, _ = _to_w(side * wm * 0.39, 0.0, z0)
                _bm_tapered_prism(
                    bm, px0, py0, z0, z1,
                    w0 * 0.20, d0 * 0.92, w1 * 0.20, d1 * 0.92,
                    rot_z=rot_z, chamfer=0.14, wall_mat=1, cap_mat=0,
                )
            if not portal_turbine_built:
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 4.2, w0 * 1.02, d0 * 1.02, w0 * 1.02, d0 * 1.02, rot_z, 0.16, 0, 0)
            if (ti + 1) / n_tiers > portal_band[1] or ti == n_tiers - 1:
                _bm_tapered_prism(bm, spec.x, spec.y, z1 - 4.2, z1, w1 * 1.02, d1 * 1.02, w1 * 1.02, d1 * 1.02, rot_z, 0.16, 0, 0)

            # Mount twin aligned sleek horizontal-axis wind turbines inside the wide open sky portal!
            if lod in ("hero", "mid") and not portal_turbine_built:
                portal_turbine_built = True
                zp = h * 0.5 * (portal_band[0] + portal_band[1])
                turb_r = min(h * 0.032, wm * 0.24)
                _bm_strut(bm, _to_w(-wm * 0.34, 0.0, zp), _to_w(wm * 0.34, 0.0, zp), max(1.3, wm * 0.022), mat_idx=0)
                rotor = _create_wind_turbine_rotor(
                    f"{spec.name}_Turbine",
                    (spec.x, spec.y, zp),
                    radius=turb_r,
                    axis_yaw=rot_z,
                    mats=mats,
                    coll=coll,
                )
                state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.85), rng.uniform(0.0, 6.28)))
        elif in_garden:
            # Deep carved sky forest with cantilevered sunlit garden terrace slab so direct sun hits the trees!
            _bm_tapered_prism(bm, spec.x, spec.y, z0, z1, w0 * 0.42, d0 * 0.42, w1 * 0.42, d1 * 0.42, rot_z, 0.14, 3, 3)
            _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 3.6, w0 * 1.10, d0 * 1.10, w0 * 1.10, d0 * 1.10, rot_z, 0.16, 0, 0)
            n_trees = 44 if lod == "hero" else (26 if lod == "mid" else 12)
            _bm_add_forest_terrace(
                bm, spec.x, spec.y, z0 + 3.4, wm * 1.06, dm * 1.06, tier_h * 0.85, rot_z, rng,
                mat_foliage=4, n_trees=n_trees, subdiv=subdiv, ring_only=True, mat_soil=3,
            )
            if lod == "hero":
                state.sky_gardens.append(SkyGardenAnchor(
                    f"{spec.name}_Garden_{ti}", spec.x, spec.y, z0 + tier_h * 0.55, max(wm, dm) * 0.56, spec.name,
                ))
        else:
            # Unified primary facade body (no zebra striping!) + subtle recessed dark mechanical refuge band every 4 tiers
            if ti > 0 and ti % 4 == 0 and lod != "far":
                mech_h = min(6.5, tier_h * 0.15)
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + mech_h, w0 * 0.93, d0 * 0.93, w0 * 0.93, d0 * 0.93, rot_z, 0.16, 3, 0)
                _bm_tapered_prism(bm, spec.x, spec.y, z0 + mech_h, z1, w0 * 0.97, d0 * 0.97, w1 * 0.97, d1 * 0.97, rot_z, 0.16, 1, 0)
            else:
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z1, w0 * 0.97, d0 * 0.97, w1 * 0.97, d1 * 0.97, rot_z, 0.16, 1, 0)
            # Crisp thin horizontal structural slab belt
            if lod != "far":
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 1.8, w0 * 1.008, d0 * 1.008, w0 * 1.008, d0 * 1.008, rot_z, 0.16, 0, 0)

    # Flush-integrated fine architectural diagrid & corner mega-columns (sits cleanly proud on solid
    # facade faces to catch raking sunlight, while keeping open wind-portal apertures unobstructed!)
    if lod in ("hero", "mid"):
        n_diag = 14 if lod == "hero" else 9
        dh = h / n_diag
        col_t = max(1.3, bw * 0.022)
        diag_t = max(0.85, bw * 0.013)
        cham = 0.16

        def _oct_corners(z: float, inflate: float = 0.504) -> list[tuple[float, float, float]]:
            s = _taper(z)
            hw, hd = bw * s * inflate, bd * s * inflate
            cw, cd = hw * cham, hd * cham
            pts = [
                (-hw + cw * 0.5, -hd + cd * 0.5),
                (hw - cw * 0.5, -hd + cd * 0.5),
                (hw - cw * 0.5, hd - cd * 0.5),
                (-hw + cw * 0.5, hd - cd * 0.5),
            ]
            return [_to_w(px, py, z) for px, py in pts]

        for di in range(n_diag):
            z0, z1 = di * dh, (di + 1) * dh
            fm_d = 0.5 * (z0 + z1) / h
            in_portal_d = (portal_band[0] - 0.02) <= fm_d <= (portal_band[1] + 0.02)
            c0 = _oct_corners(z0)
            c1 = _oct_corners(z1)
            for k in range(4):
                kn = (k + 1) % 4
                _bm_strut(bm, c0[k], c1[k], col_t, mat_idx=0)
                if not in_portal_d:
                    _bm_strut(bm, c0[k], c1[kn], diag_t, mat_idx=0)
                    _bm_strut(bm, c0[kn], c1[k], diag_t, mat_idx=0)

    # Calm sculpted terraced crown with dark PV acoustic/solar parapet & rooftop woodland grove
    s_top = _taper(h)
    tw, td = bw * s_top, bd * s_top
    crown_h = h * 0.052
    _bm_tapered_prism(bm, spec.x, spec.y, h, h + crown_h * 0.55, tw * 0.88, td * 0.88, tw * 0.70, td * 0.70, rot_z, 0.20, 2, 0)
    _bm_tapered_prism(bm, spec.x, spec.y, h + crown_h * 0.55, h + crown_h, tw * 0.56, td * 0.56, tw * 0.42, td * 0.42, rot_z, 0.22, 0, 0)
    _bm_add_forest_terrace(bm, spec.x, spec.y, h + 1.0, tw * 0.82, td * 0.82, crown_h * 0.38, rot_z, rng, mat_foliage=4, n_trees=14 if lod == "hero" else 7, subdiv=subdiv, ring_only=True, mat_soil=3)

    # Optional cantilevered vertiport docking terrace
    if spec.has_port and lod in ("hero", "mid"):
        s_p = _taper(spec.port_z)
        ang_rad = math.radians(spec.port_side_deg)
        offset = max(bw, bd) * s_p * 0.58 + 14.0
        px = spec.x + math.sin(ang_rad) * offset
        py = spec.y + math.cos(ang_rad) * offset
        pad_r = 13.5
        _bm_add_vertiport(bm, px, py, spec.port_z, pad_r, rot_z, mat_frame=0, mat_deck=5, mat_beacon=6)
        _bm_strut(bm, (spec.x + math.sin(ang_rad) * offset * 0.45, spec.y + math.cos(ang_rad) * offset * 0.45, spec.port_z - 16.0), (px, py, spec.port_z - 2.0), 3.0, mat_idx=0)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.5, ang_rad, pad_r))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_twin_portal_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Twin slender tapering shafts separated by a sunlit air gap, linked by multi-level
    sky-garden transfer decks and suspended wind turbines."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    bw, bd = spec.base_w, spec.base_d
    subdiv = 1 if lod != "far" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    # Two slender shafts offset along local X (one slightly taller for natural skyline asymmetry)
    shaft_specs = [
        (-bw * 0.34, bw * 0.38, bd * 0.88, h),
        (bw * 0.34, bw * 0.36, bd * 0.84, h * 0.89),
    ]
    n_segs = 12 if lod != "far" else 7

    for sx_off, sw, sd, sh in shaft_specs:
        seg_h = sh / n_segs
        for si in range(n_segs):
            z0, z1 = si * seg_h, (si + 1) * seg_h
            f0, f1 = z0 / sh, z1 / sh
            t0 = 1.0 - 0.34 * (f0 ** 1.15)
            t1 = 1.0 - 0.34 * (f1 ** 1.15)
            # Gently lean slightly inward as shafts rise
            off0 = sx_off * (1.0 - 0.14 * f0)
            off1 = sx_off * (1.0 - 0.14 * f1)
            mx, my, _ = _to_w(0.5 * (off0 + off1), 0.0, 0.0)
            # Unified facade material per shaft + subtle dark recessed mechanical refuge floor every 4th seg
            if si > 0 and si % 4 == 0 and lod != "far":
                _bm_tapered_prism(bm, mx, my, z0, z0 + 6.0, sw * t0 * 0.93, sd * t0 * 0.93, sw * t0 * 0.93, sd * t0 * 0.93, rot_z, 0.14, 3, 0)
                _bm_tapered_prism(bm, mx, my, z0 + 6.0, z1, sw * t0, sd * t0, sw * t1, sd * t1, rot_z, 0.14, 1, 0)
            else:
                _bm_tapered_prism(bm, mx, my, z0, z1, sw * t0, sd * t0, sw * t1, sd * t1, rot_z, 0.14, 1, 0)
            if lod != "far":
                _bm_tapered_prism(bm, mx, my, z0, z0 + 1.8, sw * t0 * 1.03, sd * t0 * 1.03, sw * t0 * 1.03, sd * t0 * 1.03, rot_z, 0.14, 0, 0)

        # Vertical structural edge fins on hero/mid
        if lod in ("hero", "mid"):
            for ex in (-0.50, 0.50):
                for ey in (-0.48, 0.48):
                    p0 = _to_w(sx_off + ex * sw, ey * sd, 0.0)
                    p1 = _to_w(sx_off * 0.86 + ex * sw * 0.66, ey * sd * 0.66, sh)
                    _bm_strut(bm, p0, p1, max(1.4, sw * 0.048), mat_idx=0)

    # Linking sky-garden transfer decks & wind turbines spanning the central canyon!
    link_fracs = (0.26, 0.48, 0.70, 0.84)
    for li, lf in enumerate(link_fracs):
        zl = h * lf
        if zl > h * 0.86:
            continue
        span_w = bw * 0.68 * (1.0 - 0.14 * lf)
        deck_d = bd * (0.76 - 0.22 * lf)
        _bm_box(bm, span_w, deck_d, 7.5, spec.x, spec.y, zl, rot_z=rot_z, mat_idx=0)
        _bm_add_forest_terrace(
            bm, spec.x, spec.y, zl + 3.8, span_w * 0.82, deck_d * 0.84, 18.0, rot_z, rng,
            mat_foliage=4, n_trees=24 if lod == "hero" else 12, subdiv=1 if lod == "hero" else 0, ring_only=False, mat_soil=3,
        )
        if lod == "hero" and li in (0, 1):
            state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_LinkGarden_{li}", spec.x, spec.y, zl + 16.0, span_w * 0.5, spec.name))
        # Mount a wind turbine in the upper canyon bay between decks (hero/mid)
        if lod in ("hero", "mid") and li == 2:
            zt = zl + h * 0.08
            turb_r = min(22.0, span_w * 0.34)
            _bm_strut(bm, _to_w(-span_w * 0.48, 0.0, zt), _to_w(span_w * 0.48, 0.0, zt), 1.6, mat_idx=0)
            rotor = _create_wind_turbine_rotor(
                f"{spec.name}_CanyonTurbine", (spec.x, spec.y, zt), radius=turb_r, axis_yaw=rot_z, mats=mats, coll=coll,
            )
            state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.85), rng.uniform(0.0, 6.28)))

    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        offset = max(bw, bd) * 0.56 + 14.0
        px = spec.x + math.sin(ang_rad) * offset
        py = spec.y + math.cos(ang_rad) * offset
        _bm_add_vertiport(bm, px, py, spec.port_z, 13.0, rot_z, mat_frame=0, mat_deck=5, mat_beacon=6)
        _bm_strut(bm, (spec.x + math.sin(ang_rad) * offset * 0.4, spec.y + math.cos(ang_rad) * offset * 0.4, spec.port_z - 15.0), (px, py, spec.port_z - 2.0), 3.0, mat_idx=0)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.5, ang_rad, 13.0))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_stepped_buttress_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Monumental Y-plan / cruciform buttressed megastructure (up to 1.5 km) shedding wings in
    dignified architectural setbacks, with whole forests planted on every setback shoulder."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    bw, bd = spec.base_w, spec.base_d
    subdiv = 1 if lod != "far" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    # Central tapered core spire rising to full height h (unified facade + subtle dark refuge bands)
    core_tiers = 12 if lod != "far" else 6
    ct_h = h / core_tiers
    for ci in range(core_tiers):
        z0, z1 = ci * ct_h, (ci + 1) * ct_h
        t0 = 1.0 - 0.56 * ((z0 / h) ** 1.1)
        t1 = 1.0 - 0.56 * ((z1 / h) ** 1.1)
        if ci > 0 and ci % 3 == 0 and lod != "far":
            _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 6.5, bw * 0.51 * t0, bd * 0.51 * t0, bw * 0.51 * t0, bd * 0.51 * t0, rot_z, 0.24, 3, 0)
            _bm_tapered_prism(bm, spec.x, spec.y, z0 + 6.5, z1, bw * 0.54 * t0, bd * 0.54 * t0, bw * 0.54 * t1, bd * 0.54 * t1, rot_z, 0.24, 1, 0)
        else:
            _bm_tapered_prism(bm, spec.x, spec.y, z0, z1, bw * 0.54 * t0, bd * 0.54 * t0, bw * 0.54 * t1, bd * 0.54 * t1, rot_z, 0.24, 1, 0)
        if lod != "far":
            _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 2.0, bw * 0.56 * t0, bd * 0.56 * t0, bw * 0.56 * t0, bd * 0.56 * t0, rot_z, 0.24, 0, 0)

    # 3 buttress wings radiating at 120-degree intervals, stepping down spirally!
    wing_heights = (0.34, 0.52, 0.68, 0.44, 0.60, 0.78)
    for wi in range(3):
        base_ang = rot_z + wi * (2.0 * math.pi / 3.0)
        for sub_i, (reach_f, thick_f, h_frac) in enumerate((
            (0.42, 0.30, wing_heights[wi]),
            (0.28, 0.34, wing_heights[wi + 3]),
        )):
            wh = h * h_frac
            rx = spec.x + math.cos(base_ang) * bw * reach_f
            ry = spec.y + math.sin(base_ang) * bw * reach_f
            wing_l = bw * (0.48 if sub_i == 0 else 0.38)
            wing_t = bd * thick_f
            n_ws = 6 if lod != "far" else 3
            wsh = wh / n_ws
            for si in range(n_ws):
                z0, z1 = si * wsh, (si + 1) * wsh
                t0 = 1.0 - 0.22 * (z0 / wh)
                t1 = 1.0 - 0.22 * (z1 / wh)
                _bm_tapered_prism(
                    bm, rx, ry, z0, z1, wing_l * t0, wing_t * t0, wing_l * t1, wing_t * t1,
                    rot_z=base_ang, chamfer=0.18, wall_mat=1, cap_mat=0,
                )
            if lod in ("hero", "mid"):
                p_bot = (rx + math.cos(base_ang) * wing_l * 0.51, ry + math.sin(base_ang) * wing_l * 0.51, 0.0)
                p_top = (rx + math.cos(base_ang) * wing_l * 0.40, ry + math.sin(base_ang) * wing_l * 0.40, wh)
                _bm_strut(bm, p_bot, p_top, max(1.8, bw * 0.022), mat_idx=0)
            _bm_add_forest_terrace(
                bm, rx, ry, wh + 0.5, wing_l * 0.78, wing_t * 0.82, 18.0, base_ang, rng,
                mat_foliage=4, n_trees=22 if lod == "hero" else 10, subdiv=1 if lod == "hero" else 0, ring_only=False, mat_soil=3,
            )
            if lod == "hero" and sub_i == 0:
                state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_WingGarden_{wi}", rx, ry, wh + 14.0, wing_l * 0.45, spec.name))

    # Calm sculpted lantern crown (no cartoon spire)
    crown_r = bw * 0.24
    _bm_tapered_prism(bm, spec.x, spec.y, h, h + h * 0.045, crown_r, crown_r, crown_r * 0.62, crown_r * 0.62, rot_z, 0.26, 0, 0)

    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        offset = bw * 0.62 + 14.0
        px = spec.x + math.sin(ang_rad) * offset
        py = spec.y + math.cos(ang_rad) * offset
        _bm_add_vertiport(bm, px, py, spec.port_z, 14.0, rot_z, mat_frame=0, mat_deck=5, mat_beacon=6)
        _bm_strut(bm, (spec.x + math.sin(ang_rad) * offset * 0.45, spec.y + math.cos(ang_rad) * offset * 0.45, spec.port_z - 16.0), (px, py, spec.port_z - 2.0), 3.4, mat_idx=0)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.5, ang_rad, 14.0))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_terraced_timber_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Engineered timber-hybrid & mineral-concrete supertall with spiralling asymmetrical
    carved sky-park terraces, bold horizontal solar belts, and deep external composite ribs."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    bw, bd = spec.base_w, spec.base_d
    subdiv = 1 if lod != "far" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    n_blocks = 12 if lod != "far" else 7
    bh = h / n_blocks
    for bi in range(n_blocks):
        z0, z1 = bi * bh, (bi + 1) * bh
        f0, f1 = z0 / h, z1 / h
        t0 = 1.0 - 0.34 * (f0 ** 1.15)
        t1 = 1.0 - 0.34 * (f1 ** 1.15)
        w0, d0 = bw * t0, bd * t0
        w1, d1 = bw * t1, bd * t1

        # Every 3rd block shifts slightly to carve a deep open corner sky-park terrace!
        if bi in (2, 5, 8):
            shift_ang = (bi * 1.65)
            ox = math.cos(shift_ang) * w0 * 0.16
            oy = math.sin(shift_ang) * d0 * 0.16
            sx, sy, _ = _to_w(ox, oy, 0.0)
            _bm_tapered_prism(bm, sx, sy, z0, z1, w0 * 0.72, d0 * 0.72, w1 * 0.72, d1 * 0.72, rot_z, 0.14, 1, 0)
            tx, ty, _ = _to_w(-ox * 1.35, -oy * 1.35, 0.0)
            _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 3.0, w0 * 1.02, d0 * 1.02, w0 * 1.02, d0 * 1.02, rot_z, 0.14, 0, 0)
            _bm_add_forest_terrace(
                bm, tx, ty, z0 + 3.0, w0 * 0.58, d0 * 0.58, bh * 0.58, rot_z, rng,
                mat_foliage=4, n_trees=24 if lod == "hero" else 12, subdiv=1 if lod == "hero" else 0, ring_only=False, mat_soil=3,
            )
            if lod == "hero" and bi == 2:
                state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_PocketGarden", tx, ty, z0 + bh * 0.45, w0 * 0.36, spec.name))
        else:
            _bm_tapered_prism(bm, spec.x, spec.y, z0, z1, w0 * 0.96, d0 * 0.96, w1 * 0.96, d1 * 0.96, rot_z, 0.14, 1, 0)
            if lod != "far":
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 2.0, w0 * 1.02, d0 * 1.02, w0 * 1.02, d0 * 1.02, rot_z, 0.14, 0, 0)

    # Full-height vertical composite ribs along the 4 facades (hero & mid)
    if lod in ("hero", "mid"):
        for side_y in (-0.49, 0.49):
            for u in (-0.32, 0.0, 0.32):
                p0 = _to_w(u * bw, side_y * bd, 0.0)
                p1 = _to_w(u * bw * 0.66, side_y * bd * 0.66, h)
                _bm_strut(bm, p0, p1, max(1.3, bw * 0.020), mat_idx=0)
        for side_x in (-0.49, 0.49):
            for u in (-0.28, 0.28):
                p0 = _to_w(side_x * bw, u * bd, 0.0)
                p1 = _to_w(side_x * bw * 0.66, u * bd * 0.66, h)
                _bm_strut(bm, p0, p1, max(1.3, bw * 0.020), mat_idx=0)

    s_top = 0.66
    _bm_add_forest_terrace(bm, spec.x, spec.y, h + 0.5, bw * s_top * 0.85, bd * s_top * 0.85, 16.0, rot_z, rng, mat_foliage=4, n_trees=18 if lod == "hero" else 9, subdiv=1 if lod == "hero" else 0, mat_soil=3)

    if spec.has_port and lod in ("hero", "mid"):
        ang_rad = math.radians(spec.port_side_deg)
        offset = max(bw, bd) * 0.55 + 13.0
        px = spec.x + math.sin(ang_rad) * offset
        py = spec.y + math.cos(ang_rad) * offset
        _bm_add_vertiport(bm, px, py, spec.port_z, 12.5, rot_z, mat_frame=0, mat_deck=5, mat_beacon=6)
        _bm_strut(bm, (spec.x + math.sin(ang_rad) * offset * 0.42, spec.y + math.cos(ang_rad) * offset * 0.42, spec.port_z - 14.0), (px, py, spec.port_z - 2.0), 2.8, mat_idx=0)
        state.docking_ports.append(DockingPort(f"{spec.name}_Port", px, py, spec.port_z + 0.5, ang_rad, 12.5))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(spec.name)
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_slots:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(spec.name, mesh)
    link_obj(obj, coll)
    return obj


def _build_sky_arch_tower(
    spec: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Monumental twin-leg portal megastructure merging around a huge elevated wind-portal
    and suspended sky park, then climbing in a tapering PV-and-lattice upper tower."""
    bm = bmesh.new()
    mat_slots = _pick_materials(mats, spec.skin_variant)
    rot_z = math.radians(spec.rot_deg)
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    h = spec.height
    bw, bd = spec.base_w, spec.base_d
    subdiv = 1 if lod != "far" else 0

    def _to_w(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.x + lx * cr - ly * sr, spec.y + lx * sr + ly * cr, lz)

    arch_top = h * 0.36
    # Twin sturdy legs rising from ground to arch_top (creating a dramatic open sky gateway!)
    for side in (-1.0, 1.0):
        lx0 = side * bw * 0.36
        lx1 = side * bw * 0.28
        for si in range(5):
            u0, u1 = si / 5.0, (si + 1) / 5.0
            z0, z1 = u0 * arch_top, u1 * arch_top
            lx_m = lx0 + (lx1 - lx0) * 0.5 * (u0 + u1)
            mx, my, _ = _to_w(lx_m, 0.0, 0.0)
            _bm_tapered_prism(bm, mx, my, z0, z1, bw * 0.30, bd * 0.88, bw * 0.29, bd * 0.86, rot_z, 0.14, 1, 0)

    # Suspended elevated park deck inside the arch at 0.22 H + heavy structural arch bridge at arch_top
    park_z = h * 0.22
    _bm_box(bm, bw * 0.62, bd * 0.84, 8.0, spec.x, spec.y, park_z, rot_z=rot_z, mat_idx=0)
    _bm_add_forest_terrace(bm, spec.x, spec.y, park_z + 4.0, bw * 0.56, bd * 0.78, 20.0, rot_z, rng, mat_foliage=4, n_trees=26 if lod == "hero" else 14, subdiv=1 if lod == "hero" else 0, mat_soil=3)
    if lod == "hero":
        state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_ArchPark", spec.x, spec.y, park_z + 18.0, bw * 0.42, spec.name))

    # Merging transfer bridge at arch_top
    _bm_tapered_prism(bm, spec.x, spec.y, arch_top, arch_top + 22.0, bw * 0.88, bd * 0.86, bw * 0.84, bd * 0.84, rot_z, 0.16, 0, 0)

    # Upper tapered tower rising from arch_top + 22 m to h with a clean open upper wind portal
    upper_z0 = arch_top + 22.0
    upper_h = h - upper_z0
    n_u = 10 if lod != "far" else 5
    uh = upper_h / n_u
    for ui in range(n_u):
        z0 = upper_z0 + ui * uh
        z1 = z0 + uh
        f0 = (z0 - upper_z0) / upper_h
        f1 = (z1 - upper_z0) / upper_h
        w0, d0 = bw * 0.82 * (1.0 - 0.36 * f0), bd * 0.82 * (1.0 - 0.36 * f0)
        w1, d1 = bw * 0.82 * (1.0 - 0.36 * f1), bd * 0.82 * (1.0 - 0.36 * f1)
        if ui in (int(n_u * 0.52), int(n_u * 0.52) + 1) and lod != "far":
            for side in (-1.0, 1.0):
                mx, my, _ = _to_w(side * w0 * 0.38, 0.0, 0.0)
                _bm_tapered_prism(bm, mx, my, z0, z1, w0 * 0.22, d0 * 0.90, w1 * 0.22, d1 * 0.90, rot_z, 0.14, 1, 0)
            if lod in ("hero", "mid") and ui == int(n_u * 0.52):
                zm = z1
                _bm_strut(bm, _to_w(-w0 * 0.32, 0.0, zm), _to_w(w0 * 0.32, 0.0, zm), 1.4, mat_idx=0)
                rotor = _create_wind_turbine_rotor(
                    f"{spec.name}_UpperTurbine", (spec.x, spec.y, zm), radius=min(uh * 0.72, w0 * 0.25),
                    axis_yaw=rot_z, mats=mats, coll=coll,
                )
                state.turbines.append(WindTurbineRotor(rotor, rot_z, rng.uniform(0.55, 0.82), rng.uniform(0.0, 6.28)))
        else:
            if ui > 0 and ui % 3 == 0 and lod != "far":
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 6.0, w0 * 0.94, d0 * 0.94, w0 * 0.94, d0 * 0.94, rot_z, 0.16, 3, 0)
                _bm_tapered_prism(bm, spec.x, spec.y, z0 + 6.0, z1, w0, d0, w1, d1, rot_z, 0.16, 1, 0)
            else:
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z1, w0, d0, w1, d1, rot_z, 0.16, 1, 0)
            if lod != "far":
                _bm_tapered_prism(bm, spec.x, spec.y, z0, z0 + 2.0, w0 * 1.02, d0 * 1.02, w0 * 1.02, d0 * 1.02, rot_z, 0.16, 0, 0)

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
# Multi-Level Sky Bridges & Elevated Parks ("A Second Ground" at 150 - 440 m)
# ---------------------------------------------------------------------------

def _build_sky_bridge(
    spec: SkyBridgeSpec,
    t_a: TowerSpec,
    t_b: TowerSpec,
    lod: str,
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    state: VerticalCityState,
    rng: random.Random,
) -> bpy.types.Object:
    """Build a structurally realistic multi-level sky bridge / elevated sky-park linking two towers.
    Features a shallow arched underside truss girder, deck promenade, side shading frames, and
    dense woodland tree canopies along elevated park spans."""
    bm = bmesh.new()
    # Slots: 0=composite_dark (truss/frame), 1=mineral_pale (deck/soffit), 2=dark_glass (wind screen), 3=forest_foliage
    mat_slots = [
        mats.supertall_composite_dark,
        mats.supertall_mineral_pale,
        mats.dark_glass,
        mats.supertall_forest_foliage,
    ]

    p0 = Vector((t_a.x, t_a.y, spec.z))
    p1 = Vector((t_b.x, t_b.y, spec.z))
    delta = p1 - p0
    span = delta.length
    if span < 30.0:
        bm.free()
        return None
    ux, uy = delta.x / span, delta.y / span
    nx, ny = -uy, ux
    rot_z = math.atan2(uy, ux)
    mx, my = 0.5 * (t_a.x + t_b.x), 0.5 * (t_a.y + t_b.y)

    # 1. Solid main deck slab + subtle glazed/shaded pedestrian enclosure along sides
    _bm_box(bm, span, spec.width, 3.2, mx, my, spec.z, rot_z=rot_z, mat_idx=1)
    # Recessed shaded promenade band under the elevated park deck (or main enclosed bridge body)
    prom_h = 6.2 if spec.is_park else 8.4
    _bm_box(bm, span * 0.96, spec.width * 0.84, prom_h, mx, my, spec.z - 1.6 - prom_h * 0.5, rot_z=rot_z, mat_idx=2)
    # Structural bottom chord soffit
    _bm_box(bm, span * 0.98, spec.width * 0.92, 2.2, mx, my, spec.z - 1.6 - prom_h - 1.0, rot_z=rot_z, mat_idx=0)

    # 2. Structural underside arch & Warren truss ribs (makes 150-350 m spans obey real engineering!)
    n_bays = max(6, min(14, int(round(span / 26.0)))) if lod != "far" else 4
    arch_drop = min(28.0, span * 0.095)
    z_top_truss = spec.z - 1.4
    z_bot_mid = spec.z - 2.6 - prom_h - spec.depth * 0.35

    for side in (-0.48, 0.48):
        off_x, off_y = nx * spec.width * side, ny * spec.width * side
        prev_top = None
        prev_bot = None
        for bi in range(n_bays + 1):
            u = bi / float(n_bays)
            # Parabolic arch underside: deeper at ends where bridge anchors into tower shafts!
            parab = 4.0 * (u - 0.5) * (u - 0.5)  # 1 at ends, 0 at midspan
            z_b = z_bot_mid - arch_drop * parab
            px = t_a.x + ux * (span * u) + off_x
            py = t_a.y + uy * (span * u) + off_y
            pt_t = (px, py, z_top_truss)
            pt_b = (px, py, z_b)
            if prev_top is not None:
                # Top & curved lower arch chord
                _bm_strut(bm, prev_top, pt_t, 1.5, mat_idx=0)
                _bm_strut(bm, prev_bot, pt_b, 2.2, mat_idx=0)
                if lod == "hero":
                    # Warren diagonal web struts
                    if bi % 2 == 0:
                        _bm_strut(bm, prev_bot, pt_t, 1.15, mat_idx=0)
                    else:
                        _bm_strut(bm, prev_top, pt_b, 1.15, mat_idx=0)
            prev_top, prev_bot = pt_t, pt_b

    # 3. Elevated Park Woodland Canopy along the top of the sky bridge — dense continuous irregular woodland!
    if spec.is_park:
        # Raised planter kerbs & continuous dark soil/hedgerow trough along the sky park
        for side in (-0.46, 0.46):
            _bm_box(bm, span * 0.92, 1.5, 2.2, mx + nx * spec.width * side, my + ny * spec.width * side, spec.z + 2.5, rot_z=rot_z, mat_idx=1)
        _bm_box(bm, span * 0.90, spec.width * 0.84, 2.4, mx, my, spec.z + 2.4, rot_z=rot_z, mat_idx=0)
        n_trees = max(24, int(span / 6.5)) if lod != "far" else max(12, int(span / 14.0))
        subdiv = 1 if lod == "hero" else 0
        for ti in range(n_trees):
            u = 0.08 + 0.84 * (ti + rng.uniform(0.15, 0.85)) / float(n_trees)
            lat = rng.uniform(-0.34, 0.34) * spec.width
            tx = t_a.x + ux * (span * u) + nx * lat
            ty = t_a.y + uy * (span * u) + ny * lat
            tr = rng.uniform(3.6, 6.8)
            th = rng.uniform(6.5, 14.5)
            _bm_canopy_cluster(bm, tx, ty, spec.z + 2.8 + th * 0.44, tr, tr * rng.uniform(0.85, 1.15), th * 0.56, rng, mat_idx=3, subdiv=subdiv)
        if lod == "hero":
            state.sky_gardens.append(SkyGardenAnchor(f"{spec.name}_Park", mx, my, spec.z + 12.0, min(span * 0.25, 35.0), spec.name))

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
# Masterplan of London 2300's Vertical City (Strictly Outside St Paul's Corridors)
# ---------------------------------------------------------------------------

def _get_tower_masterplan() -> list[TowerSpec]:
    """47 supertall towers (610 m - 1,490 m) forming an alpine mountain range to the East and North
    of the heritage core (Bank / Cheapside / St Paul's), stepping up with distance into deep haze."""
    return [
        # --- ZONE 1: Near Eastern Cluster (Bishopsgate / Leadenhall / Fenchurch / Threadneedle-East) ---
        # Directly dominates Clip A's eastern look-up over Royal Exchange, and eastern panorama from Clip C
        TowerSpec("VC_BishopsgateApex", 625.0, 155.0, 92.0, 82.0, 1280.0, 28.0, "diagrid_forest", 0, has_port=True, port_z=265.0, port_side_deg=252.0),
        TowerSpec("VC_LeadenhallPortal", 695.0, 32.0, 98.0, 74.0, 980.0, -24.0, "twin_portal", 1, has_port=True, port_z=230.0, port_side_deg=278.0),
        TowerSpec("VC_ThreadneedleTimber", 545.0, 265.0, 78.0, 72.0, 840.0, 34.0, "terraced_timber", 2, has_port=True, port_z=215.0, port_side_deg=235.0),
        TowerSpec("VC_CornhillArch", 585.0, -95.0, 86.0, 70.0, 760.0, 18.0, "sky_arch", 3, has_port=True, port_z=205.0, port_side_deg=288.0),
        TowerSpec("VC_StMaryAxeButtress", 815.0, 195.0, 104.0, 96.0, 1140.0, 42.0, "stepped_buttress", 4, has_port=True, port_z=310.0, port_side_deg=255.0),
        TowerSpec("VC_FenchurchLattice", 785.0, -145.0, 82.0, 74.0, 890.0, -16.0, "diagrid_forest", 1),
        TowerSpec("VC_LiverpoolStCrown", 720.0, 385.0, 96.0, 84.0, 1060.0, 22.0, "diagrid_forest", 3, has_port=True, port_z=285.0, port_side_deg=230.0),
        TowerSpec("VC_BroadgateTimber", 560.0, 440.0, 82.0, 74.0, 790.0, -30.0, "terraced_timber", 2),
        TowerSpec("VC_AldgateWestPortal", 925.0, 48.0, 94.0, 76.0, 1020.0, 15.0, "twin_portal", 0),
        TowerSpec("VC_HoundsditchArch", 940.0, 325.0, 96.0, 80.0, 940.0, -18.0, "sky_arch", 1),

        # --- ZONE 2: Mid & Far Eastern Mountain Range (Shoreditch / Aldgate / Whitechapel / Mile End) ---
        # Contains London's 1.48 km flagship peak and deep hazy alpine backdrop
        TowerSpec("VC_ShoreditchSummit", 1260.0, 340.0, 122.0, 114.0, 1485.0, 24.0, "stepped_buttress", 0, has_port=True, port_z=380.0, port_side_deg=255.0),
        TowerSpec("VC_SpitalfieldsDiagrid", 1140.0, 115.0, 102.0, 90.0, 1240.0, -28.0, "diagrid_forest", 4),
        TowerSpec("VC_AldgateEastGiant", 1210.0, -165.0, 106.0, 92.0, 1180.0, 32.0, "diagrid_forest", 1),
        TowerSpec("VC_ShoreditchNorthTwin", 1120.0, 620.0, 104.0, 84.0, 1160.0, 14.0, "twin_portal", 2),
        TowerSpec("VC_BrickLaneArch", 1460.0, 220.0, 114.0, 94.0, 1340.0, -20.0, "sky_arch", 3),
        TowerSpec("VC_WhitechapelPeak", 1620.0, -45.0, 118.0, 106.0, 1420.0, 36.0, "stepped_buttress", 0),
        TowerSpec("VC_BethnalGreenCrown", 1590.0, 640.0, 112.0, 96.0, 1360.0, 18.0, "diagrid_forest", 1),
        TowerSpec("VC_HoxtonRidge", 1320.0, 980.0, 108.0, 94.0, 1220.0, -32.0, "terraced_timber", 2),
        TowerSpec("VC_StepneySpire", 1980.0, 160.0, 120.0, 104.0, 1380.0, 26.0, "diagrid_forest", 4),
        TowerSpec("VC_MileEndMassif", 2280.0, 480.0, 128.0, 116.0, 1490.0, 12.0, "stepped_buttress", 0),
        TowerSpec("VC_WappingEast", 1840.0, -340.0, 108.0, 92.0, 1080.0, -14.0, "twin_portal", 1),
        TowerSpec("VC_HackneySouthPeak", 2150.0, 1020.0, 120.0, 106.0, 1340.0, 40.0, "diagrid_forest", 3),
        TowerSpec("VC_StratfordHorizonA", 2850.0, 280.0, 132.0, 118.0, 1440.0, 20.0, "stepped_buttress", 4),
        TowerSpec("VC_StratfordHorizonB", 2950.0, 840.0, 126.0, 110.0, 1320.0, -25.0, "diagrid_forest", 1),
        TowerSpec("VC_CanaryNorthHorizon", 2680.0, -290.0, 122.0, 104.0, 1260.0, 32.0, "diagrid_forest", 0),

        # --- ZONE 3: Northern Mountain Range — Moorgate / Finsbury / Old Street / Tech City ---
        # Rises directly behind Bank of England (Clip A) and forms the sweeping NNE/NE panorama in Clip C
        TowerSpec("VC_MoorgateDiagrid", 195.0, 565.0, 86.0, 76.0, 960.0, 20.0, "diagrid_forest", 1, has_port=True, port_z=245.0, port_side_deg=205.0),
        TowerSpec("VC_FinsburyTimber", 365.0, 620.0, 84.0, 76.0, 880.0, -22.0, "terraced_timber", 2),
        TowerSpec("VC_FinsburySqPeak", 115.0, 825.0, 108.0, 96.0, 1320.0, 32.0, "stepped_buttress", 0, has_port=True, port_z=320.0, port_side_deg=210.0),
        TowerSpec("VC_OldStPortal", 390.0, 990.0, 102.0, 84.0, 1180.0, 16.0, "twin_portal", 3),
        TowerSpec("VC_BunhillArch", -115.0, 665.0, 90.0, 76.0, 920.0, -14.0, "sky_arch", 4, has_port=True, port_z=240.0, port_side_deg=200.0),
        TowerSpec("VC_CityRoadSummit", -65.0, 1090.0, 114.0, 102.0, 1390.0, 28.0, "diagrid_forest", 0),
        TowerSpec("VC_ShoreditchWest", 710.0, 810.0, 104.0, 90.0, 1240.0, -26.0, "diagrid_forest", 1),
        TowerSpec("VC_AngelEastMassif", 240.0, 1520.0, 122.0, 108.0, 1450.0, 18.0, "stepped_buttress", 3),
        TowerSpec("VC_IslingtonHorizon", -220.0, 1860.0, 120.0, 104.0, 1340.0, -20.0, "diagrid_forest", 1),
        TowerSpec("VC_HaggerstonHorizon", 820.0, 1580.0, 118.0, 102.0, 1380.0, 30.0, "stepped_buttress", 4),

        # --- ZONE 4: Barbican-North / Clerkenwell / Farringdon / King's Cross-East ---
        # Strictly y >= +480 m (cleanly NORTH of St Paul's protected view corridor!).
        # Closes the Cheapside WNW street vista (Clip A end & Clip B look-up) and dominates Clip C's N/NW look-up!
        TowerSpec("VC_BarbicanNorthGate", -410.0, 585.0, 84.0, 74.0, 860.0, 24.0, "diagrid_forest", 2, has_port=True, port_z=235.0, port_side_deg=185.0),
        TowerSpec("VC_AldersgateTimber", -640.0, 625.0, 82.0, 72.0, 780.0, -18.0, "terraced_timber", 1, has_port=True, port_z=215.0, port_side_deg=175.0),
        TowerSpec("VC_ClerkenwellPeak", -540.0, 960.0, 108.0, 96.0, 1260.0, 30.0, "stepped_buttress", 0, has_port=True, port_z=305.0, port_side_deg=180.0),
        TowerSpec("VC_GoswellTwin", -280.0, 1040.0, 96.0, 80.0, 1080.0, -24.0, "twin_portal", 3),
        TowerSpec("VC_SmithfieldNorthArch", -920.0, 560.0, 92.0, 76.0, 880.0, 16.0, "sky_arch", 4, has_port=True, port_z=230.0, port_side_deg=140.0),
        TowerSpec("VC_FarringdonApex", -1240.0, 520.0, 98.0, 86.0, 1120.0, 28.0, "diagrid_forest", 2, has_port=True, port_z=260.0, port_side_deg=112.0),
        TowerSpec("VC_HattonGardenPortal", -1510.0, 500.0, 104.0, 86.0, 1240.0, -22.0, "twin_portal", 4),
        TowerSpec("VC_ClerkenwellWestTimber", -1140.0, 840.0, 92.0, 80.0, 1020.0, 34.0, "terraced_timber", 2),
        TowerSpec("VC_FarringdonNorthSummit", -1420.0, 940.0, 114.0, 100.0, 1360.0, 20.0, "stepped_buttress", 3),
        TowerSpec("VC_HolbornNorthSpire", -1860.0, 595.0, 112.0, 96.0, 1320.0, 26.0, "diagrid_forest", 4),
        TowerSpec("VC_KingsCrossEastPeak", -1780.0, 1180.0, 122.0, 108.0, 1440.0, -18.0, "stepped_buttress", 0),
        TowerSpec("VC_BloomsburyNorthHorizon", -2320.0, 760.0, 120.0, 104.0, 1360.0, 16.0, "diagrid_forest", 1),
        # Far-WNW Holborn / Bloomsbury / Euston towers closing the Cheapside canyon (cleanly north of St Paul's view!)
        TowerSpec("VC_HolbornWestArch", -1780.0, 355.0, 102.0, 86.0, 1180.0, 22.0, "sky_arch", 2),
        TowerSpec("VC_BloomsburyCrown", -2160.0, 415.0, 116.0, 100.0, 1340.0, -24.0, "stepped_buttress", 4),
        TowerSpec("VC_EustonSouthPeak", -2540.0, 465.0, 124.0, 108.0, 1420.0, 18.0, "diagrid_forest", 0),
        TowerSpec("VC_RussellSqPortal", -2020.0, 680.0, 106.0, 88.0, 1240.0, -14.0, "twin_portal", 3),
    ]


def _get_sky_bridge_masterplan() -> list[SkyBridgeSpec]:
    """23 multi-level sky bridges & elevated sky-parks (165 m - 440 m) linking neighboring supertalls
    into a genuinely three-dimensional vertical city."""
    return [
        # Near Eastern Cluster — clearly visible above Royal Exchange in Clip A & looking east in Clip C!
        SkyBridgeSpec("SB_Bishopsgate_Leadenhall_Low", "VC_BishopsgateApex", "VC_LeadenhallPortal", 185.0, 24.0, 12.0, is_park=True),
        SkyBridgeSpec("SB_Bishopsgate_Leadenhall_High", "VC_BishopsgateApex", "VC_LeadenhallPortal", 345.0, 18.0, 11.0, is_park=False),
        SkyBridgeSpec("SB_Bishopsgate_Threadneedle", "VC_BishopsgateApex", "VC_ThreadneedleTimber", 245.0, 26.0, 13.0, is_park=True),
        SkyBridgeSpec("SB_Leadenhall_Cornhill", "VC_LeadenhallPortal", "VC_CornhillArch", 205.0, 22.0, 12.0, is_park=True),
        SkyBridgeSpec("SB_Bishopsgate_StMaryAxe", "VC_BishopsgateApex", "VC_StMaryAxeButtress", 295.0, 28.0, 14.0, is_park=True),
        SkyBridgeSpec("SB_Bishopsgate_StMaryAxe_Hi", "VC_BishopsgateApex", "VC_StMaryAxeButtress", 445.0, 18.0, 12.0, is_park=False),
        SkyBridgeSpec("SB_Threadneedle_Liverpool", "VC_ThreadneedleTimber", "VC_LiverpoolStCrown", 220.0, 24.0, 12.0, is_park=True),
        SkyBridgeSpec("SB_Liverpool_Broadgate", "VC_LiverpoolStCrown", "VC_BroadgateTimber", 275.0, 22.0, 12.0, is_park=True),
        SkyBridgeSpec("SB_Leadenhall_AldgateW", "VC_LeadenhallPortal", "VC_AldgateWestPortal", 265.0, 24.0, 14.0, is_park=True),
        SkyBridgeSpec("SB_StMaryAxe_Houndsditch", "VC_StMaryAxeButtress", "VC_HoundsditchArch", 330.0, 24.0, 13.0, is_park=True),

        # Mid Eastern Mountain Range elevated skyways
        SkyBridgeSpec("SB_Shoreditch_Spitalfields", "VC_ShoreditchSummit", "VC_SpitalfieldsDiagrid", 315.0, 28.0, 15.0, is_park=True),
        SkyBridgeSpec("SB_Shoreditch_Spitalfields_Hi", "VC_ShoreditchSummit", "VC_SpitalfieldsDiagrid", 510.0, 20.0, 14.0, is_park=False),
        SkyBridgeSpec("SB_Spitalfields_AldgateW", "VC_SpitalfieldsDiagrid", "VC_AldgateWestPortal", 240.0, 24.0, 14.0, is_park=True),
        SkyBridgeSpec("SB_Shoreditch_BrickLane", "VC_ShoreditchSummit", "VC_BrickLaneArch", 385.0, 26.0, 15.0, is_park=True),

        # Moorgate / Finsbury / Old Street Northern Skyways
        SkyBridgeSpec("SB_Moorgate_Finsbury", "VC_MoorgateDiagrid", "VC_FinsburyTimber", 215.0, 24.0, 12.0, is_park=True),
        SkyBridgeSpec("SB_Moorgate_FinsburySq", "VC_MoorgateDiagrid", "VC_FinsburySqPeak", 310.0, 26.0, 14.0, is_park=True),
        SkyBridgeSpec("SB_Moorgate_Bunhill", "VC_MoorgateDiagrid", "VC_BunhillArch", 250.0, 24.0, 14.0, is_park=True),
        SkyBridgeSpec("SB_FinsburySq_OldSt", "VC_FinsburySqPeak", "VC_OldStPortal", 375.0, 26.0, 15.0, is_park=True),

        # Barbican-North / Clerkenwell / Farringdon Skyways (spanning across Clip B Cheapside vista & Clip C north!)
        SkyBridgeSpec("SB_Barbican_Aldersgate", "VC_BarbicanNorthGate", "VC_AldersgateTimber", 205.0, 24.0, 13.0, is_park=True),
        SkyBridgeSpec("SB_Barbican_Clerkenwell", "VC_BarbicanNorthGate", "VC_ClerkenwellPeak", 315.0, 26.0, 15.0, is_park=True),
        SkyBridgeSpec("SB_Aldersgate_SmithfieldN", "VC_AldersgateTimber", "VC_SmithfieldNorthArch", 235.0, 24.0, 14.0, is_park=True),
        SkyBridgeSpec("SB_Farringdon_Hatton", "VC_FarringdonApex", "VC_HattonGardenPortal", 255.0, 28.0, 15.0, is_park=True),
        SkyBridgeSpec("SB_Farringdon_Hatton_Hi", "VC_FarringdonApex", "VC_HattonGardenPortal", 415.0, 20.0, 13.0, is_park=False),
        SkyBridgeSpec("SB_Hatton_HolbornN", "VC_HattonGardenPortal", "VC_HolbornNorthSpire", 335.0, 26.0, 15.0, is_park=True),
        SkyBridgeSpec("SB_Hatton_HolbornW", "VC_HattonGardenPortal", "VC_HolbornWestArch", 275.0, 26.0, 14.0, is_park=True),
        SkyBridgeSpec("SB_HolbornW_Bloomsbury", "VC_HolbornWestArch", "VC_BloomsburyCrown", 360.0, 24.0, 15.0, is_park=True),
    ]


def build_vertical_city(mats: MaterialPalette, clip: str = "A") -> VerticalCityState:
    """Build London 2300's supertall vertical city, sky bridges, elevated parks, wind turbines,
    and vertiport docking pads, using clip-focused distance LOD for fast rendering."""
    coll = get_collection("VerticalCity2300")
    state = VerticalCityState(collection=coll)
    clip_u = clip.upper()
    focus_xy = {"A": (0.0, 0.0), "B": (-310.0, 76.0), "C": (-575.0, 108.0)}.get(clip_u, (0.0, 0.0))

    specs = _get_tower_masterplan()
    by_name = {s.name: s for s in specs}
    rng = random.Random(230042)

    builders = {
        "diagrid_forest": _build_diagrid_forest_tower,
        "twin_portal": _build_twin_portal_tower,
        "stepped_buttress": _build_stepped_buttress_tower,
        "terraced_timber": _build_terraced_timber_tower,
        "sky_arch": _build_sky_arch_tower,
    }

    hero_r = 1650.0 if clip_u == "B" else 1380.0
    lod_counts = {"hero": 0, "mid": 0, "far": 0}
    for spec in specs:
        d = math.hypot(spec.x - focus_xy[0], spec.y - focus_xy[1])
        if d < hero_r:
            lod = "hero"
        elif d < 2350.0:
            lod = "mid"
        else:
            lod = "far"
        lod_counts[lod] += 1
        builders[spec.archetype](spec, lod, mats, coll, state, rng)

    bridges = _get_sky_bridge_masterplan()
    built_bridges = 0
    for bspec in bridges:
        t_a = by_name[bspec.tower_a]
        t_b = by_name[bspec.tower_b]
        mx = 0.5 * (t_a.x + t_b.x)
        my = 0.5 * (t_a.y + t_b.y)
        d = math.hypot(mx - focus_xy[0], my - focus_xy[1])
        lod = "hero" if d < 1350.0 else ("mid" if d < 2300.0 else "far")
        obj = _build_sky_bridge(bspec, t_a, t_b, lod, mats, coll, state, rng)
        if obj is not None:
            built_bridges += 1

    print(
        f"Built 2300 vertical city (clip {clip_u}): {len(specs)} supertall towers "
        f"(hero={lod_counts['hero']}, mid={lod_counts['mid']}, far={lod_counts['far']}), "
        f"{built_bridges} sky bridges/parks, {len(state.turbines)} wind turbines, "
        f"{len(state.docking_ports)} docking ports",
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
    """Smoothly spin the architectural wind turbines inside supertall wind portals."""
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
            # Spin around local Y (turbine shaft axis), oriented horizontally by axis_yaw around Z
            obj.rotation_euler = (0.0, spin, tr.axis_yaw)
            if motion_blur:
                obj.keyframe_insert(data_path="rotation_euler", frame=f)
