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
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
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

    sc.render.use_motion_blur = motion_blur
    sc.render.motion_blur_shutter = 0.5  # 180-degree shutter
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
    segments: int = 18,
) -> list[bpy.types.Object]:
    """Block out a classical Corinthian/Ionic column: plinth, torus base, tapered shaft, bell capital, abacus."""
    x, y = base_xy
    plinth_h = min(radius * 1.1, height * 0.07)
    cap_h = min(radius * 2.1, height * 0.13)
    shaft_h = max(0.5, height - plinth_h - cap_h)
    objs = []

    # Square base plinth
    objs.append(
        add_box(
            f"{name}_plinth",
            (radius * 2.6, radius * 2.6, plinth_h),
            (x, y, z_base + plinth_h * 0.5),
            material,
            collection=collection,
        )
    )
    # Tapered shaft (entasis approximation)
    objs.append(
        add_cylinder(
            f"{name}_shaft",
            radius_bottom=radius,
            radius_top=radius * 0.86,
            height=shaft_h,
            loc=(x, y, z_base + plinth_h),
            material=material,
            segments=segments,
            collection=collection,
        )
    )
    # Flared Corinthian-like capital bell
    objs.append(
        add_cylinder(
            f"{name}_cap",
            radius_bottom=radius * 0.88,
            radius_top=radius * 1.32,
            height=cap_h * 0.78,
            loc=(x, y, z_base + plinth_h + shaft_h),
            material=material,
            segments=12,
            collection=collection,
        )
    )
    # Square abacus slab
    ab_h = cap_h * 0.22
    objs.append(
        add_box(
            f"{name}_abacus",
            (radius * 2.8, radius * 2.8, ab_h),
            (x, y, z_base + height - ab_h * 0.5),
            material,
            collection=collection,
        )
    )
    return objs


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
) -> list[bpy.types.Object]:
    """Create a classical triangular pediment with overhanging raking cornice.

    Local frame: width along X (-width/2 .. +width/2), depth along Y (-depth/2 .. +depth/2),
    base at Z = 0, peak at Z = peak_height. Front face points toward -Y (or +Y, symmetric).
    """
    bm = bmesh.new()
    hw = width * 0.5
    hd = depth * 0.5
    # Front and back triangles
    f0 = bm.verts.new((-hw, -hd, 0.0))
    f1 = bm.verts.new((hw, -hd, 0.0))
    f2 = bm.verts.new((0.0, -hd, peak_height))
    b0 = bm.verts.new((-hw, hd, 0.0))
    b1 = bm.verts.new((hw, hd, 0.0))
    b2 = bm.verts.new((0.0, hd, peak_height))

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

    # Overhanging raking cornice slopes for crisp silhouette shadows
    slope_len = math.hypot(hw + 0.5, peak_height)
    slope_ang = math.atan2(peak_height, hw)
    cmat = trim_material or material
    for side in (-1, 1):
        cx = side * hw * 0.5
        cz = peak_height * 0.5 + 0.22
        cos_r = math.cos(rot_z)
        sin_r = math.sin(rot_z)
        wx = loc[0] + cx * cos_r
        wy = loc[1] + cx * sin_r
        wz = loc[2] + cz
        rot_y = side * slope_ang
        cornice = add_box(
            f"{name}_rake_{'L' if side < 0 else 'R'}",
            (slope_len, depth + 0.75, 0.42),
            (wx, wy, wz),
            cmat,
            rot=(0.0, rot_y, rot_z),
            collection=collection,
        )
        objs.append(cornice)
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
