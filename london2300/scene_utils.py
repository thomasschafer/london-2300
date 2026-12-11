"""Shared Blender (bpy) scene setup, GPU detection, and procedural mesh helpers."""

from __future__ import annotations

import math
import os
from typing import Iterable, Sequence

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
from shapely.geometry import Polygon

from .config import FPS, RES_X, RES_Y


def configure_gpu(scene: bpy.types.Scene, gpu_mode: str = "AUTO") -> str:
    """Configure Cycles compute device.

    gpu_mode:
      - 'AUTO' or '1': picks OPTIX > CUDA > METAL automatically; falls back to CPU if none exist.
      - 'OPTIX' | 'CUDA' | 'METAL': requires that specific backend (fails loudly if absent).
      - 'CPU': forces CPU rendering.
    Returns the chosen backend string.
    """
    mode = gpu_mode.strip().upper()
    if mode == "CPU":
        scene.cycles.device = "CPU"
        print("rendering on CPU", flush=True)
        return "CPU"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    candidates = ["OPTIX", "CUDA", "METAL"] if mode in ("AUTO", "1", "") else [mode]

    for kind in candidates:
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        used = []
        for dev in prefs.devices:
            dev.use = dev.type == kind
            if dev.use:
                used.append(dev.name)
        if used:
            scene.cycles.device = "GPU"
            scene.cycles.denoising_use_gpu = True
            print(f"rendering on {kind}: {used}", flush=True)
            return kind

    if mode not in ("AUTO", "1", ""):
        available = [(d.name, d.type) for d in prefs.devices]
        raise SystemExit(f"GPU={gpu_mode}: no {mode} device found in {available}")

    scene.cycles.device = "CPU"
    print("rendering on CPU (no GPU device found)", flush=True)
    return "CPU"


def reset_scene(
    res_x: int = RES_X,
    res_y: int = RES_Y,
    fps: int = FPS,
    samples: int = 64,
    scale: int = 100,
    gpu_mode: str = "AUTO",
    motion_blur: bool = True,
) -> bpy.types.Scene:
    """Reset Blender to a clean Cycles scene ready for rendering."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

    configure_gpu(sc, gpu_mode)

    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 10
    sc.cycles.diffuse_bounces = 6
    sc.cycles.glossy_bounces = 4
    sc.cycles.transmission_bounces = 6
    sc.cycles.transparent_max_bounces = 8
    sc.cycles.volume_bounces = 0
    sc.cycles.sample_clamp_indirect = 8.0

    sc.render.resolution_x = res_x
    sc.render.resolution_y = res_y
    sc.render.resolution_percentage = scale
    sc.render.fps = fps
    sc.render.image_settings.file_format = "PNG"

    # Keep the scene's render data between frames, so frame ranges only re-sync what moves rather than rebuilding
    # every static mesh and BVH each frame. L2300_PERSISTENT=0 turns it off for comparison.
    sc.render.use_persistent_data = os.environ.get("L2300_PERSISTENT", "1") != "0"

    sc.render.use_motion_blur = motion_blur
    sc.render.motion_blur_shutter = 0.025  # Default daylight short shutter (~1/1200s); driven per frame by AE
    sc.render.motion_blur_position = "CENTER"

    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        sc.view_settings.look = "None"
    sc.view_settings.exposure = -1.65

    # Enable Mist pass for subtle aerial haze in the compositor (zero volume render overhead)
    sc.view_layers[0].use_pass_mist = True
    return sc


def get_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    """Get or create a named collection linked under `parent` (or scene root)."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        target = parent or bpy.context.scene.collection
        target.children.link(coll)
    return coll


def link_obj(obj: bpy.types.Object, collection: bpy.types.Collection | None = None) -> bpy.types.Object:
    target = collection or bpy.context.scene.collection
    if obj.name not in target.objects:
        target.objects.link(obj)
    return obj


def _ring_2d(coords: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = [(float(x), float(y)) for x, y in coords]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts.pop()
    # Filter consecutive near-duplicate vertices
    cleaned: list[tuple[float, float]] = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-4:
            cleaned.append(p)
    if len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < 1e-4:
        cleaned.pop()
    return cleaned


def _signed_area(pts: Sequence[tuple[float, float]]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return 0.5 * a


def extrude_polygon(
    name: str,
    poly: Polygon,
    z0: float,
    z1: float,
    wall_mat: bpy.types.Material,
    roof_mat: bpy.types.Material | None = None,
    collection: bpy.types.Collection | None = None,
    cap_bottom: bool = False,
) -> bpy.types.Object | None:
    """Extrude a Shapely Polygon (with optional courtyard holes) from z0 to z1.

    Uses mathutils.geometry.tessellate_polygon for robust hole-aware roof caps
    and clean outward-facing vertical wall quads.
    """
    if poly.is_empty or z1 <= z0:
        return None

    outer = _ring_2d(poly.exterior.coords)
    if len(outer) < 3:
        return None
    if _signed_area(outer) < 0:
        outer.reverse()  # CCW exterior

    holes: list[list[tuple[float, float]]] = []
    for interior in poly.interiors:
        h = _ring_2d(interior.coords)
        if len(h) >= 3:
            if _signed_area(h) > 0:
                h.reverse()  # CW interior
            holes.append(h)

    rings = [outer] + holes
    bm = bmesh.new()

    all_top_verts: list[bmesh.types.BMVert] = []
    all_bot_verts: list[bmesh.types.BMVert] = []

    for ring in rings:
        n = len(ring)
        bot_v = [bm.verts.new((x, y, z0)) for x, y in ring]
        top_v = [bm.verts.new((x, y, z1)) for x, y in ring]
        all_bot_verts.extend(bot_v)
        all_top_verts.extend(top_v)
        for i in range(n):
            j = (i + 1) % n
            try:
                f = bm.faces.new((bot_v[i], bot_v[j], top_v[j], top_v[i]))
                f.material_index = 0
            except ValueError:
                pass

    # Tessellate roof cap (and optional bottom cap)
    tess_rings = [[Vector((x, y, 0.0)) for x, y in r] for r in rings]
    tris = tessellate_polygon(tess_rings)
    roof_mat_idx = 1 if roof_mat is not None else 0
    for i0, i1, i2 in tris:
        try:
            f = bm.faces.new((all_top_verts[i0], all_top_verts[i1], all_top_verts[i2]))
            f.material_index = roof_mat_idx
        except ValueError:
            pass
        if cap_bottom:
            try:
                f = bm.faces.new((all_bot_verts[i0], all_bot_verts[i2], all_bot_verts[i1]))
                f.material_index = 0
            except ValueError:
                pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(wall_mat)
    if roof_mat is not None:
        mesh.materials.append(roof_mat)

    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, collection)
    return obj


def add_polygon_surface(
    name: str,
    poly: Polygon,
    z: float,
    material: bpy.types.Material,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object | None:
    """Create a flat horizontal mesh at height z from a Shapely Polygon (supports holes)."""
    if poly.is_empty:
        return None
    outer = _ring_2d(poly.exterior.coords)
    if len(outer) < 3:
        return None
    if _signed_area(outer) < 0:
        outer.reverse()
    holes = []
    for interior in poly.interiors:
        h = _ring_2d(interior.coords)
        if len(h) >= 3:
            if _signed_area(h) > 0:
                h.reverse()
            holes.append(h)

    rings = [outer] + holes
    bm = bmesh.new()
    verts = []
    for ring in rings:
        verts.extend(bm.verts.new((x, y, z)) for x, y in ring)

    tris = tessellate_polygon([[Vector((x, y, 0.0)) for x, y in r] for r in rings])
    for i0, i1, i2 in tris:
        try:
            bm.faces.new((verts[i0], verts[i1], verts[i2]))
        except ValueError:
            pass

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, collection)
    return obj


def add_box(
    name: str,
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    material: bpy.types.Material,
    rot_z: float = 0.0,
    rot: tuple[float, float, float] | None = None,
    collection: bpy.types.Collection | None = None,
    bevel: float = 0.0,
) -> bpy.types.Object:
    """Create a box of full dimensions (sx, sy, sz) centred at `loc`."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot if rot is not None else (0.0, 0.0, rot_z)
    link_obj(obj, collection)
    return obj


def add_cylinder(
    name: str,
    radius_bottom: float,
    radius_top: float,
    height: float,
    loc: tuple[float, float, float],
    material: bpy.types.Material,
    segments: int = 20,
    collection: bpy.types.Collection | None = None,
    smooth: bool = True,
) -> bpy.types.Object:
    """Create a tapered cylinder with its base at `loc` (z from loc.z to loc.z + height)."""
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius_bottom,
        radius2=radius_top,
        depth=height,
    )
    for v in bm.verts:
        v.co.z += height * 0.5
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        mesh.shade_smooth()
        try:
            mesh.set_sharp_from_angle(angle=math.radians(35))
        except AttributeError:
            pass
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    link_obj(obj, collection)
    return obj


def add_classical_column(
    name: str,
    base_xy: tuple[float, float],
    z_base: float,
    height: float,
    radius: float,
    material: bpy.types.Material,
    collection: bpy.types.Collection | None = None,
    segments: int = 20,
    fluted: bool = True,
) -> list[bpy.types.Object]:
    """Detailed classical Corinthian column: square plinth, moulded Attic base, fluted entasis shaft,
    two-tier acanthus Corinthian capital with corner volutes, and moulded abacus.

    Built as a single clean bmesh per column so BVH & object counts stay very lean.
    """
    x, y = base_xy
    plinth_h = min(radius * 0.95, height * 0.065)
    base_mould_h = min(radius * 0.85, height * 0.055)
    cap_h = min(radius * 2.25, height * 0.145)
    shaft_z0 = plinth_h + base_mould_h
    shaft_h = max(0.5, height - shaft_z0 - cap_h)

    bm = bmesh.new()

    def _add_local_box(sx, sy, sz, lx, ly, lz, rot_z=0.0):
        ret = bmesh.ops.create_cube(bm, size=1.0)
        verts = ret["verts"]
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        for v in verts:
            vx, vy, vz = v.co.x * sx, v.co.y * sy, v.co.z * sz
            v.co.x = lx + vx * cr - vy * sr
            v.co.y = ly + vx * sr + vy * cr
            v.co.z = lz + vz

    def _add_lathe(profile: list[tuple[float, float]], segs: int, flute_amp: float = 0.0, n_flutes: int = 20):
        rings = []
        n_ring = segs * 2 if flute_amp > 0.0 else segs
        for z_val, r_val in profile:
            ring = []
            for i in range(n_ring):
                ang = 2.0 * math.pi * i / n_ring
                r_eff = r_val
                if flute_amp > 0.0:
                    # Concave flutes with sharp fillets between them
                    fl = max(0.0, math.cos(n_flutes * ang))
                    r_eff = r_val - flute_amp * (fl ** 1.4)
                ring.append(bm.verts.new((r_eff * math.cos(ang), r_eff * math.sin(ang), z_val)))
            rings.append(ring)
        for k in range(len(rings) - 1):
            r0, r1 = rings[k], rings[k + 1]
            for i in range(n_ring):
                j = (i + 1) % n_ring
                bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
        # Cap bottom and top
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    # 1. Square plinth
    _add_local_box(radius * 2.65, radius * 2.65, plinth_h, 0.0, 0.0, plinth_h * 0.5)

    # 2. Moulded Attic base (lower torus - scotia - upper torus - apophyge)
    z0 = plinth_h
    m = base_mould_h
    _add_lathe(
        [
            (z0, radius * 1.30),
            (z0 + m * 0.22, radius * 1.34),
            (z0 + m * 0.42, radius * 1.18),
            (z0 + m * 0.62, radius * 1.10),
            (z0 + m * 0.82, radius * 1.20),
            (z0 + m * 1.00, radius * 1.02),
        ],
        segs=max(16, segments),
    )

    # 3. Fluted shaft with classical entasis curve + necking astragal
    n_flutes = 20 if radius >= 0.44 else 16
    flute_depth = (radius * 0.085) if fluted else 0.0
    shaft_profile = []
    for k in range(6):
        f = k / 5.0
        # Classical entasis: slight convex swell at 1/3 height, tapering to 0.85r at neck
        entasis = 1.0 - 0.15 * (f ** 1.55) + 0.025 * math.sin(math.pi * f)
        shaft_profile.append((shaft_z0 + f * shaft_h, radius * entasis))
    _add_lathe(shaft_profile, segs=n_flutes, flute_amp=flute_depth, n_flutes=n_flutes)

    # Astragal necking collar at top of shaft
    neck_z = shaft_z0 + shaft_h
    _add_lathe(
        [
            (neck_z - 0.04, radius * 0.85),
            (neck_z + 0.04, radius * 0.98),
            (neck_z + 0.12, radius * 0.88),
        ],
        segs=16,
    )

    # 4. Corinthian bell capital + two staggered rings of carved acanthus leaves + 4 diagonal corner volutes
    bell_h = cap_h * 0.78
    _add_lathe(
        [
            (neck_z + 0.10, radius * 0.87),
            (neck_z + bell_h * 0.45, radius * 1.02),
            (neck_z + bell_h * 0.85, radius * 1.24),
            (neck_z + bell_h, radius * 1.34),
        ],
        segs=16,
    )
    # Two staggered tiers of outward-curling acanthus leaf silhouettes
    for tier, (z_frac, r_mult, lh, lw, n_leaves, ang_off) in enumerate((
        (0.24, 1.04, bell_h * 0.42, radius * 0.34, 8, 0.0),
        (0.56, 1.18, bell_h * 0.44, radius * 0.32, 8, math.pi / 8.0),
    )):
        for li in range(n_leaves):
            ang = ang_off + 2.0 * math.pi * li / n_leaves
            lx = radius * r_mult * math.cos(ang)
            ly = radius * r_mult * math.sin(ang)
            _add_local_box(radius * 0.24, lw, lh, lx, ly, neck_z + bell_h * z_frac, rot_z=ang)
    # Four corner volutes flaring under the abacus corners
    for vi in range(4):
        ang = math.radians(45.0 + vi * 90.0)
        vx = radius * 1.36 * math.cos(ang)
        vy = radius * 1.36 * math.sin(ang)
        _add_local_box(radius * 0.42, radius * 0.26, bell_h * 0.28, vx, vy, neck_z + bell_h * 0.84, rot_z=ang)

    # 5. Moulded two-step abacus slab
    ab_h = cap_h * 0.22
    _add_local_box(radius * 2.65, radius * 2.65, ab_h * 0.45, 0.0, 0.0, height - ab_h * 0.75)
    _add_local_box(radius * 2.95, radius * 2.95, ab_h * 0.55, 0.0, 0.0, height - ab_h * 0.275)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.shade_smooth()
    try:
        mesh.set_sharp_from_angle(angle=math.radians(32))
    except AttributeError:
        pass
    mesh.materials.append(material)

    obj = bpy.data.objects.new(name, mesh)
    obj.location = (x, y, z_base)
    link_obj(obj, collection)
    return [obj]


def add_entablature(
    name: str,
    width: float,
    depth: float,
    height: float,
    loc: tuple[float, float, float],
    rot_z: float,
    material: bpy.types.Material,
    collection: bpy.types.Collection | None = None,
    dentils: bool = True,
) -> list[bpy.types.Object]:
    """Classical stepped entablature: architrave + recessed frieze + dentil row + overhanging cornice.

    `loc` is the bottom-centre of the entablature; `rot_z` aligns local X along the facade width.
    """
    objs = []
    arch_h = height * 0.28
    frieze_h = height * 0.40
    corn_h = height * 0.32
    x, y, z0 = loc

    # Architrave (lower stepped band)
    objs.append(add_box(f"{name}_arch", (width, depth, arch_h), (x, y, z0 + arch_h * 0.5), material, rot_z=rot_z, collection=collection))
    # Frieze (slightly recessed middle band)
    objs.append(add_box(f"{name}_frieze", (width - 0.16, depth - 0.18, frieze_h), (x, y, z0 + arch_h + frieze_h * 0.5), material, rot_z=rot_z, collection=collection))
    # Projecting upper cornice (two tiers)
    cz = z0 + arch_h + frieze_h
    objs.append(add_box(f"{name}_cornice_low", (width + 0.55, depth + 0.65, corn_h * 0.45), (x, y, cz + corn_h * 0.225), material, rot_z=rot_z, collection=collection))
    objs.append(add_box(f"{name}_cornice_top", (width + 1.15, depth + 1.25, corn_h * 0.55), (x, y, cz + corn_h * 0.725), material, rot_z=rot_z, collection=collection))

    # Row of dentil / modillion blocks tucked right under the cornice overhang (single combined mesh)
    if dentils and width >= 4.0:
        bm = bmesh.new()
        spacing = 0.52
        n_d = max(4, int((width - 0.4) / spacing))
        cos_r, sin_r = math.cos(rot_z), math.sin(rot_z)
        for side_y in (-1.0, 1.0):
            ly = side_y * (depth * 0.5 + 0.22)
            for i in range(n_d):
                lx = -width * 0.5 + 0.3 + i * (width - 0.6) / max(1, n_d - 1)
                ret = bmesh.ops.create_cube(bm, size=1.0)
                for v in ret["verts"]:
                    vx, vy, vz = v.co.x * 0.24, v.co.y * 0.34, v.co.z * (corn_h * 0.38)
                    v.co.x = lx + vx
                    v.co.y = ly + vy
                    v.co.z = cz - corn_h * 0.08 + vz
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{name}_dentils")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(material)
        d_obj = bpy.data.objects.new(f"{name}_dentils", mesh)
        d_obj.location = (x, y, 0.0)
        d_obj.rotation_euler = (0.0, 0.0, rot_z)
        link_obj(d_obj, collection)
        objs.append(d_obj)
    return objs


def add_uv_quad(
    name: str,
    width: float,
    height: float,
    loc: tuple[float, float, float],
    normal_xy: tuple[float, float],
    material: bpy.types.Material,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create a vertical UV-mapped quad centred at `loc` facing outward along `normal_xy` (nx, ny).

    UV (0,0)=bottom-left, (1,1)=top-right when viewed straight-on from the front.
    """
    nx, ny = normal_xy
    nlen = max(math.hypot(nx, ny), 1e-6)
    nx, ny = nx / nlen, ny / nlen
    # Viewer looking at the face looks along (-nx, -ny); right vector on the face is (ny, -nx)?
    # Check: viewer forward = (-nx, -ny, 0), world up = (0, 0, 1).
    # Viewer right = fwd x up = (-ny, nx, 0)!
    rx, ry = -ny, nx
    hw, hh = width * 0.5, height * 0.5

    bm = bmesh.new()
    v0 = bm.verts.new((-hw * rx, -hw * ry, -hh))
    v1 = bm.verts.new((hw * rx, hw * ry, -hh))
    v2 = bm.verts.new((hw * rx, hw * ry, hh))
    v3 = bm.verts.new((-hw * rx, -hw * ry, hh))
    face = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    link_obj(obj, collection)
    return obj


def add_pediment(
    name: str,
    width: float,
    depth: float,
    peak_height: float,
    loc: tuple[float, float, float],
    rot_z: float,
    material: bpy.types.Material,
    trim_material: bpy.types.Material | None = None,
    collection: bpy.types.Collection | None = None,
    recess_tympanum: bool = True,
) -> list[bpy.types.Object]:
    """Create a classical triangular pediment with deeply recessed tympanum & overhanging raking cornice."""
    bm = bmesh.new()
    hw = width * 0.5
    hd = depth * 0.5
    # Inset tympanum face slightly when recess_tympanum=True so raking cornice casts crisp shadow
    inset_y = 0.55 if recess_tympanum else 0.0
    f0 = bm.verts.new((-hw, -hd + inset_y, 0.0))
    f1 = bm.verts.new((hw, -hd + inset_y, 0.0))
    f2 = bm.verts.new((0.0, -hd + inset_y, peak_height))
    b0 = bm.verts.new((-hw, hd - inset_y, 0.0))
    b1 = bm.verts.new((hw, hd - inset_y, 0.0))
    b2 = bm.verts.new((0.0, hd - inset_y, peak_height))

    bm.faces.new((f0, f1, f2))
    bm.faces.new((b1, b0, b2))
    bm.faces.new((f0, b0, b1, f1))
    bm.faces.new((f1, b1, b2, f2))
    bm.faces.new((f2, b2, b0, f0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = (0.0, 0.0, rot_z)
    link_obj(obj, collection)
    objs = [obj]

    # Overhanging two-stepped raking cornice slopes + apex acroterion block
    slope_len = math.hypot(hw + 0.65, peak_height)
    slope_ang = math.atan2(peak_height, hw)
    cmat = trim_material or material
    cos_r = math.cos(rot_z)
    sin_r = math.sin(rot_z)
    for side in (-1, 1):
        cx = side * hw * 0.5
        cz = peak_height * 0.5 + 0.25
        wx = loc[0] + cx * cos_r
        wy = loc[1] + cx * sin_r
        wz = loc[2] + cz
        rot_y = side * slope_ang
        objs.append(
            add_box(
                f"{name}_rake_{'L' if side < 0 else 'R'}",
                (slope_len, depth + 0.85, 0.48),
                (wx, wy, wz),
                cmat,
                rot=(0.0, rot_y, rot_z),
                collection=collection,
            )
        )
        # Inner moulded bed-mould under the raking cornice
        objs.append(
            add_box(
                f"{name}_rake_inner_{'L' if side < 0 else 'R'}",
                (slope_len - 0.5, depth + 0.25, 0.28),
                (wx, wy, wz - 0.34),
                material,
                rot=(0.0, rot_y, rot_z),
                collection=collection,
            )
        )
    # Apex stone acroterion plinth
    objs.append(
        add_box(
            f"{name}_acroterion",
            (1.35, 1.05, 0.85),
            (loc[0], loc[1], loc[2] + peak_height + 0.65),
            cmat,
            rot_z=rot_z,
            collection=collection,
        )
    )
    return objs


def join_objects(objs: Iterable[bpy.types.Object], name: str) -> bpy.types.Object | None:
    """Optionally join a list of mesh objects into one mesh (fast for BVH build)."""
    mesh_objs = [o for o in objs if o is not None and o.type == "MESH"]
    if not mesh_objs:
        return None
    if len(mesh_objs) == 1:
        mesh_objs[0].name = name
        return mesh_objs[0]
    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.join()
    res = bpy.context.active_object
    res.name = name
    return res
