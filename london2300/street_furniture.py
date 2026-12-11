"""2300 City of London street layer (A4, A5, A7):
- Large translucent tensioned canopies 10-15 m high across Poultry and Cheapside with dappled light
- Engineered timber-and-bronze canopy masts with integrated architectural luminaires and cooling
  misting heads (subtle sunlit micro-mist wisps); zero catenary wires or hanging wire lamps
- Lighting from canopy masts, arcade brackets, and restrained 2300 plaza masts
- Long carved pale-stone benches (with flush warm timber tops and select integrated shade wings)
  replacing anti-ram bollards alongside tree pits
- Slim pneumatic waste-inlet columns replacing 2020s litter bins
- Carved pale-stone drinking fountains with patinated bronze spouts
- Bank station heritage stairwell entrances kept with restyled mature-2300 stone & bronze roundel totems
- Outdoor café seating and small realism details (flush drainage grates, covers, bike stands, puddles).
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Vector

from .materials import MaterialPalette
from .scene_utils import add_box, add_cylinder, add_uv_quad, get_collection, link_obj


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


def _bm_cyl(bm, r1, r2, depth, cx, cy, cz, segs=12, mat_idx=0, rot_x=0.0, rot_z=0.0):
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2, depth=depth)
    crz, srz = math.cos(rot_z), math.sin(rot_z)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    faces = set()
    for v in ret["verts"]:
        lx, ly, lz = v.co.x, v.co.y, v.co.z
        if rot_x != 0.0:
            ly, lz = ly * crx - lz * srx, ly * srx + lz * crx
        v.co.x = cx + lx * crz - ly * srz
        v.co.y = cy + lx * srz + ly * crz
        v.co.z = cz + lz
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx
        f.smooth = True


def _add_cable_span(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    sag: float,
    radius: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    segs: int = 8,
) -> list[Vector]:
    """Create a taut stainless/bronze canopy tie-back cable from p0 to p1."""
    v0, v1 = Vector(p0), Vector(p1)
    pts = []
    for i in range(segs + 1):
        u = i / float(segs)
        p = v0.lerp(v1, u)
        p.z -= 4.0 * sag * u * (1.0 - u)
        pts.append(p)

    bm = bmesh.new()
    rings = []
    n_sides = 6
    for i, p in enumerate(pts):
        tang = (pts[min(segs, i + 1)] - pts[max(0, i - 1)]).normalized()
        ref = Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        xa = ref.cross(tang).normalized()
        ya = tang.cross(xa).normalized()
        ring = [
            bm.verts.new(p + (xa * math.cos(2 * math.pi * k / n_sides) + ya * math.sin(2 * math.pi * k / n_sides)) * radius)
            for k in range(n_sides)
        ]
        rings.append(ring)
    for i in range(segs):
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            bm.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, coll)
    return pts


def _make_cooling_mist_mat() -> bpy.types.Material:
    """Subtle, physically feathered backlit cooling-mist wisp material for canopy-mast misting heads.
    Casts zero shadow (LightPath IsCameraRay) and softly fades radially & vertically into air."""
    m = bpy.data.materials.new("cooling_mist_plume")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Soft wispy turbulent variation
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 3.8
    n.inputs["Detail"].default_value = 5.0
    n.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Generated"], n.inputs["Vector"])

    # Fade cleanly to 0 at top nozzle rim (z=1) and bottom dissipation (z=0), peaking in upper-middle plume
    z_fade_bot = nt.nodes.new("ShaderNodeMapRange")
    z_fade_bot.interpolation_type = "SMOOTHSTEP"
    z_fade_bot.clamp = True
    z_fade_bot.inputs["From Min"].default_value = 0.0
    z_fade_bot.inputs["From Max"].default_value = 0.55
    nt.links.new(sep.outputs["Z"], z_fade_bot.inputs["Value"])

    z_fade_top = nt.nodes.new("ShaderNodeMapRange")
    z_fade_top.interpolation_type = "SMOOTHSTEP"
    z_fade_top.clamp = True
    z_fade_top.inputs["From Min"].default_value = 0.80
    z_fade_top.inputs["From Max"].default_value = 1.0
    z_fade_top.inputs["To Min"].default_value = 1.0
    z_fade_top.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Z"], z_fade_top.inputs["Value"])

    # Grazing edge fade via Layer Weight so cone edges NEVER show a hard geometric silhouette!
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.45
    edge_soft = nt.nodes.new("ShaderNodeMath")
    edge_soft.operation = "SUBTRACT"
    edge_soft.use_clamp = True
    edge_soft.inputs[0].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], edge_soft.inputs[1])

    m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = "MULTIPLY"
    nt.links.new(z_fade_bot.outputs["Result"], m1.inputs[0])
    nt.links.new(z_fade_top.outputs["Result"], m1.inputs[1])

    m2 = nt.nodes.new("ShaderNodeMath"); m2.operation = "MULTIPLY"
    nt.links.new(m1.outputs["Value"], m2.inputs[0])
    nt.links.new(edge_soft.outputs["Value"], m2.inputs[1])

    m3 = nt.nodes.new("ShaderNodeMath"); m3.operation = "MULTIPLY"
    nt.links.new(m2.outputs["Value"], m3.inputs[0])
    nt.links.new(n.outputs["Fac"], m3.inputs[1])

    # Restrained opacity (~0.24 peak) so mist wisps catch June morning sunlight gently without looking solid
    dens = nt.nodes.new("ShaderNodeMath")
    dens.operation = "MULTIPLY"
    dens.use_clamp = True
    dens.inputs[1].default_value = 0.24
    nt.links.new(m3.outputs["Value"], dens.inputs[0])

    # Zero shadow rays -> completely invisible to shadow rays
    lp = nt.nodes.new("ShaderNodeLightPath")
    cam_only = nt.nodes.new("ShaderNodeMath")
    cam_only.operation = "MULTIPLY"
    nt.links.new(dens.outputs["Value"], cam_only.inputs[0])
    nt.links.new(lp.outputs["Is Camera Ray"], cam_only.inputs[1])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    mist_sh = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mist_sh.inputs["Color"].default_value = (0.96, 0.98, 1.0, 1.0)

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(cam_only.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(mist_sh.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def _build_canopy_mast_proto(mats: MaterialPalette, mist_mat: bpy.types.Material, height: float = 12.8) -> bpy.types.Mesh:
    """Slender 2300 engineered timber-and-bronze canopy mast with:
    - Carved pale Portland-stone collar plinth grounded flush in the level paving,
    - Tapered warm bronze & timber structural mast shaft rising 11.5-14 m,
    - Integrated architectural luminaire blades (street downlight at z=5.2 m + canopy uplight at z=10.2 m),
    - Bronze misting-head nozzle ring at z=4.55 m with subtle feathered cooling-mist plume."""
    bm = bmesh.new()
    # Slots: 0=portland_clean (stone collar plinth), 1=bronze_satin (mast hardware, luminaires, mist ring),
    #        2=bench_timber (engineered timber mast core), 3=cafe_ceramic (luminaire diffuser), 4=cooling_mist
    # Carved pale stone base collar
    _bm_cyl(bm, 0.28, 0.23, 0.42, 0.0, 0.0, 0.21, segs=14, mat_idx=0)
    _bm_cyl(bm, 0.23, 0.17, 0.12, 0.0, 0.0, 0.48, segs=14, mat_idx=1)

    # Tapered engineered-timber structural mast shaft flanked by twin slim satin-bronze ribs
    _bm_cyl(bm, 0.135, 0.085, height - 0.50, 0.0, 0.0, 0.50 + (height - 0.50) * 0.5, segs=12, mat_idx=2)
    for sx in (-0.115, 0.115):
        _bm_box(bm, 0.032, 0.048, height - 0.55, sx, 0.0, 0.55 + (height - 0.55) * 0.5, mat_idx=1)

    # Top tension head / clevis spider for high canopy cables
    _bm_cyl(bm, 0.11, 0.14, 0.35, 0.0, 0.0, height - 0.15, segs=12, mat_idx=1)

    # Integrated architectural street luminaire arm at z = 5.3 m (replaces hanging lamps on wires!)
    _bm_box(bm, 0.055, 0.88, 0.045, 0.0, 0.46, 5.30, mat_idx=1)
    _bm_box(bm, 0.16, 0.54, 0.042, 0.0, 0.68, 5.28, mat_idx=1)
    _bm_box(bm, 0.12, 0.46, 0.018, 0.0, 0.68, 5.252, mat_idx=3)

    # Upper canopy-washing architectural uplight bracket at z = 9.8 m
    _bm_box(bm, 0.048, 0.55, 0.040, 0.0, 0.30, 9.80, mat_idx=1)
    _bm_box(bm, 0.14, 0.36, 0.035, 0.0, 0.46, 9.82, mat_idx=3)

    # Bronze misting-head ring manifold at z = 4.45 m + 6 micro-nozzles
    mz = 4.45
    _bm_cyl(bm, 0.22, 0.22, 0.065, 0.0, 0.0, mz, segs=16, mat_idx=1)
    for k in range(6):
        ang = k * math.pi / 3.0
        _bm_cyl(bm, 0.018, 0.012, 0.11, math.cos(ang) * 0.24, math.sin(ang) * 0.24, mz - 0.02, segs=6, mat_idx=1)

    # Subtle feathered cooling-mist plume billowing gently downward (z = 2.65..4.42 m, r = 0.22 -> 0.85 m)
    ret_m = bmesh.ops.create_cone(
        bm, cap_ends=False, cap_tris=False, segments=14,
        radius1=0.88, radius2=0.22, depth=1.75,
    )
    for v in ret_m["verts"]:
        v.co.z += mz - 0.90
        for f in v.link_faces:
            f.material_index = 4
            f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"Proto_CanopyMast_{height:.1f}")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_clean, mats.bronze_satin, mats.bench_timber, mats.cafe_ceramic, mist_mat):
        mesh.materials.append(m)
    return mesh


def _add_hypar_canopy(
    name: str,
    corners: list[tuple[float, float, float]],
    anchors: list[tuple[float, float, float]],
    sail_mat: bpy.types.Material,
    rib_mat: bpy.types.Material,
    coll: bpy.types.Collection,
    subdiv: int = 12,
) -> None:
    """Create a large sweeping 10-15 m high translucent architectural tensioned canopy with
    graceful hypar curvature, scalloped tension edges, slim structural arch ribs, and tie cables."""
    c0, c1, c2, c3 = [Vector(p) for p in corners]
    center = 0.25 * (c0 + c1 + c2 + c3)
    bm = bmesh.new()

    grid = []
    for i in range(subdiv + 1):
        u = i / float(subdiv)
        row = []
        for j in range(subdiv + 1):
            v = j / float(subdiv)
            p = (1 - u) * (1 - v) * c0 + u * (1 - v) * c1 + u * v * c2 + (1 - u) * v * c3
            edge_u = 4.0 * u * (1.0 - u)
            edge_v = 4.0 * v * (1.0 - v)
            inward = Vector((center.x - p.x, center.y - p.y, 0.0))
            if inward.length > 1e-4:
                inward.normalize()
            scallop = 0.65 * (edge_u * (1.0 - edge_v) + edge_v * (1.0 - edge_u))
            p += inward * scallop
            # Gentle upward architectural arch crown across street span + subtle cable tension waves
            p.z += 0.45 * edge_v - 0.12 * edge_u * edge_v
            row.append(bm.verts.new(p))
        grid.append(row)

    for i in range(subdiv):
        for j in range(subdiv):
            f = bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
            f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(sail_mat)
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj, coll)

    # Corner structural tie-back cables to masts & upper facade brackets
    for ci, (cp, ap) in enumerate(zip(corners, anchors)):
        _add_cable_span(f"{name}_Cable_{ci}", cp, ap, sag=0.04, radius=0.018, mat=rib_mat, coll=coll, segs=4)

    # Transverse slim bronze-steel tension ridge cable across the middle of the canopy
    mid_n = 0.5 * (c0 + c1)
    mid_s = 0.5 * (c2 + c3)
    _add_cable_span(f"{name}_RidgeRib", (mid_n.x, mid_n.y, mid_n.z + 0.08), (mid_s.x, mid_s.y, mid_s.z + 0.08), sag=-0.38, radius=0.028, mat=rib_mat, coll=coll, segs=8)


# Canopy masts (each with a misting head) along Poultry's mouth and corridor margins, facing into the street:
# (x, y, yaw_deg where local +Y points into the street)
POULTRY_MAST_SPECS: tuple[tuple[float, float, float], ...] = (
    (-54.0, 12.8, 165.0),   # North mouth of Poultry (in front of 1 Princes / Midland Bank)
    (-59.0, -0.4, -15.0),   # South mouth of Poultry (east of No 1 Poultry corner)
    (-71.5, 2.2, -15.0),    # South Poultry beside No 1 Poultry
    (-74.5, 17.8, 165.0),   # North Poultry mid
    (-95.0, 23.2, 165.0),   # North Poultry deep
    (-98.0, 10.6, -15.0),   # South Poultry deep
)


def _cheapside_walls(x: float) -> tuple[float, float]:
    """South and north building lines of Cheapside (y) at x."""
    if x >= -402.0:
        yn = 70.1 + (-0.275) * (x + 260.0)
        ys = 51.1 + (-0.266) * (x + 260.0)
    else:
        yn = 110.3 + (-0.295) * (x + 410.0)
        ys = 89.6 + (-0.298) * (x + 410.0)
    return ys, yn


def _cheapside_canopy_layout(clip: str) -> tuple[list[tuple[float, float, int]], tuple[float, ...]]:
    """Canopy spans (x0, x1, material index) and mast x positions along Cheapside for clip B or C."""
    if clip == "B":
        spans = [
            (-252.0, -268.0, 0),
            (-269.0, -286.5, 1),
            # Clear open sky window x = -287..-346 over St Mary-le-Bow's Wren steeple!
            (-346.5, -363.5, 0),
            (-364.5, -381.5, 1),
            (-382.5, -400.0, 2),
        ]
        mast_xs = (-272.0, -286.0, -348.0, -366.0, -384.0)
    else:
        spans = [
            (-468.0, -484.5, 0),
            (-485.5, -502.5, 1),
            (-503.5, -518.5, 2),
        ]
        mast_xs = (-484.0, -503.0, -517.0)
    return spans, mast_xs


def canopy_mast_positions(clip: str) -> list[tuple[float, float]]:
    """Ground positions of the clip's canopy masts; each carries a misting head 4.45 m up."""
    clip_u = clip.upper()
    if clip_u == "A":
        return [(x, y) for x, y, _ in POULTRY_MAST_SPECS]
    _, mast_xs = _cheapside_canopy_layout(clip_u)
    out = []
    for mx in mast_xs:
        ys, yn = _cheapside_walls(mx)
        out.extend(((mx, yn - 2.2), (mx, ys + 2.2)))
    return out


def _build_poultry_canopies_and_masts(
    mats: MaterialPalette,
    mist_mat: bpy.types.Material,
    coll: bpy.types.Collection,
) -> list[tuple[float, float, float]]:
    """Build large sweeping translucent canopies 10.5-14.2 m up across Poultry (Clip A),
    supported by engineered timber-and-bronze canopy masts with integrated luminaires & misting heads."""
    obstacles: list[tuple[float, float, float]] = []
    mast_mesh = _build_canopy_mast_proto(mats, mist_mat, height=13.2)

    # Canopy masts along Poultry mouth & corridor margins (facing inward toward street center!)
    # (x, y, yaw_deg where local +Y points into street)
    mast_specs = POULTRY_MAST_SPECS
    for mi, (mx, my, rdeg) in enumerate(mast_specs):
        obj = bpy.data.objects.new(f"Poultry_CanopyMast_{mi}", mast_mesh)
        obj.location = (mx, my, 0.0)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)
        obstacles.append((mx, my, 0.55))

    # 5 large sweeping translucent tensioned canopy bays at z = 10.8..13.8 m!
    # Clear of No 1 Poultry clock face (z = 16..28 m) while filling the upper street canyon with dappled light!
    canopy_specs = [
        (
            [(-54.5, 12.6, 12.8), (-66.5, 16.0, 11.2), (-70.5, 3.2, 12.6), (-58.5, 0.4, 11.0)],
            [(-54.0, 12.8, 13.1), (-67.5, 18.2, 11.6), (-71.5, 2.2, 13.0), (-59.0, -0.4, 11.4)],
            0,
        ),
        (
            [(-67.2, 16.4, 11.4), (-79.5, 19.6, 13.4), (-82.0, 7.6, 11.4), (-71.2, 3.8, 13.0)],
            [(-66.0, 17.8, 11.8), (-80.5, 21.5, 13.8), (-82.5, 6.2, 11.8), (-71.5, 2.2, 13.2)],
            1,
        ),
        (
            [(-80.0, 19.8, 13.2), (-92.5, 23.2, 11.4), (-94.5, 11.2, 13.2), (-82.5, 7.8, 11.4)],
            [(-79.0, 21.0, 13.6), (-95.0, 23.2, 11.8), (-98.0, 10.6, 13.6), (-82.0, 6.4, 11.8)],
            2,
        ),
        (
            [(-93.2, 23.4, 11.6), (-106.5, 27.0, 13.6), (-108.5, 14.8, 11.6), (-95.2, 11.4, 13.4)],
            [(-95.0, 23.2, 12.0), (-107.5, 28.4, 14.0), (-110.0, 13.8, 12.0), (-98.0, 10.6, 13.6)],
            0,
        ),
        (
            [(-107.2, 27.2, 13.4), (-121.5, 31.0, 11.6), (-123.5, 18.8, 13.4), (-109.2, 15.2, 11.6)],
            [(-106.5, 28.2, 13.8), (-122.5, 32.4, 12.0), (-125.0, 17.8, 13.8), (-110.0, 14.0, 12.0)],
            1,
        ),
    ]
    for idx, (corners, anchors, mi) in enumerate(canopy_specs):
        _add_hypar_canopy(
            f"Poultry_Canopy_{idx}",
            corners, anchors,
            mats.shade_sails[mi % len(mats.shade_sails)],
            mats.bronze_satin,
            coll,
        )
    return obstacles


def _build_cheapside_canopies_and_masts(
    mats: MaterialPalette,
    mist_mat: bpy.types.Material,
    coll: bpy.types.Collection,
    clip: str,
) -> list[tuple[float, float, float]]:
    """Build large sweeping translucent canopies 11.0-14.6 m up across Cheapside (Clips B & C),
    preserving a wide sky window over St Mary-le-Bow (x=-288..-346), with engineered canopy masts,
    integrated luminaires, and cooling misting heads."""
    obstacles: list[tuple[float, float, float]] = []
    mast_mesh = _build_canopy_mast_proto(mats, mist_mat, height=13.8)

    spans, mast_xs = _cheapside_canopy_layout(clip)

    # Place slender timber-and-bronze canopy masts alternating on north/south footway margins
    for mi, mx in enumerate(mast_xs):
        ys, yn = _cheapside_walls(mx)
        for side_i, (my, rdeg) in enumerate(((yn - 2.2, 165.0), (ys + 2.2, -15.0))):
            obj = bpy.data.objects.new(f"Cheapside_CanopyMast_{clip}_{mi}_{side_i}", mast_mesh)
            obj.location = (mx, my, 0.0)
            obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
            link_obj(obj, coll)
            obstacles.append((mx, my, 0.55))

    for idx, (x0, x1, mi) in enumerate(spans):
        ys0, yn0 = _cheapside_walls(x0)
        ys1, yn1 = _cheapside_walls(x1)
        z_hi, z_lo = (14.2, 11.4) if (idx % 2 == 0) else (11.4, 14.2)
        corners = [
            (x0, yn0 - 2.1, z_hi),
            (x1, yn1 - 2.1, z_lo),
            (x1, ys1 + 2.1, z_hi),
            (x0, ys0 + 2.1, z_lo),
        ]
        anchors = [
            (x0, yn0 - 0.1, z_hi + 0.45),
            (x1, yn1 - 0.1, z_lo + 0.45),
            (x1, ys1 + 0.1, z_hi + 0.45),
            (x0, ys0 + 0.1, z_lo + 0.45),
        ]
        _add_hypar_canopy(
            f"Cheapside_Canopy_{clip}_{idx}",
            corners, anchors,
            mats.shade_sails[mi % len(mats.shade_sails)],
            mats.bronze_satin,
            coll,
        )
    return obstacles


def _build_plaza_and_arcade_lighting(
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    clip: str = "A",
) -> list[tuple[float, float, float]]:
    """Lighting from slender 2300 plaza masts and arcade wall brackets (NO catenary wires or hanging lamps!)."""
    obstacles: list[tuple[float, float, float]] = []

    # 1. Restrained 2300 architectural bronze-and-stone plaza lighting mast (h = 6.2 m, sleek cantilevered blade)
    bm = bmesh.new()
    # Slots: 0=portland_clean, 1=bronze_satin, 2=cafe_ceramic
    _bm_cyl(bm, 0.22, 0.17, 0.48, 0.0, 0.0, 0.24, segs=12, mat_idx=0)
    _bm_cyl(bm, 0.082, 0.052, 5.75, 0.0, 0.0, 0.48 + 2.875, segs=12, mat_idx=1)
    # Sleek tapered twin linear luminaire blade at top
    _bm_box(bm, 0.16, 1.05, 0.045, 0.0, 0.28, 6.22, mat_idx=1)
    _bm_box(bm, 0.11, 0.86, 0.018, 0.0, 0.30, 6.192, mat_idx=2)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mast_mesh = bpy.data.meshes.new("Proto_PlazaLightMast")
    bm.to_mesh(mesh := mast_mesh)
    bm.free()
    for m in (mats.portland_clean, mats.bronze_satin, mats.cafe_ceramic):
        mast_mesh.materials.append(m)

    # 2. Discreet arcade / building-pier wall-bracket luminaire (mounted at z = 4.3 m along facades)
    bm_a = bmesh.new()
    _bm_box(bm_a, 0.08, 0.24, 0.34, 0.0, 0.0, 0.0, mat_idx=0)
    _bm_box(bm_a, 0.12, 0.56, 0.042, 0.0, 0.28, 0.08, mat_idx=0)
    _bm_box(bm_a, 0.09, 0.42, 0.018, 0.0, 0.30, 0.052, mat_idx=1)
    bmesh.ops.recalc_face_normals(bm_a, faces=bm_a.faces)
    arc_mesh = bpy.data.meshes.new("Proto_ArcadeLuminaire")
    bm_a.to_mesh(arc_mesh)
    bm_a.free()
    arc_mesh.materials.append(mats.bronze_satin)
    arc_mesh.materials.append(mats.cafe_ceramic)

    if clip == "A":
        # Positioned along Bank junction plaza margins without intruding on Royal Exchange or Mansion House axes!
        mast_locs = [
            (28.5, 24.5, 195.0),
            (49.5, 31.0, 195.0),
            (26.5, -2.5, 15.0),
            (46.0, -5.2, 15.0),
            (-16.5, 12.6, 172.0),
            (-36.5, 13.4, 172.0),
            (-40.5, -5.8, -10.0),
        ]
        arcade_locs = [
            (-26.0, 12.6, 4.3, 172.0),
            (-45.5, 14.2, 4.3, 168.0),
            (36.0, -4.8, 4.3, 10.0),
            (48.0, -6.4, 4.3, 10.0),
        ]
    elif clip == "B":
        # St Mary-le-Bow open sky window illuminated by quiet arcade brackets & 2 plaza masts (zero wires!)
        mast_locs = [
            (-304.0, 81.8, 165.0),
            (-334.0, 71.5, -15.0),
        ]
        arcade_locs = [
            (-295.0, 79.8, 4.3, 165.0),
            (-315.0, 85.4, 4.3, 165.0),
            (-332.0, 89.8, 4.3, 165.0),
        ]
    else:
        mast_locs = [
            (-554.0, 125.0, 170.0),
            (-580.0, 124.0, 175.0),
            (-608.0, 120.5, 175.0),
            (-538.0, 106.0, -72.0),
        ]
        arcade_locs = [
            (-568.0, 131.5, 4.3, 170.0),
            (-592.0, 129.0, 4.3, 175.0),
        ]

    for i, (mx, my, rdeg) in enumerate(mast_locs):
        obj = bpy.data.objects.new(f"PlazaLightMast_{i}", mast_mesh)
        obj.location = (mx, my, 0.0)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)
        obstacles.append((mx, my, 0.45))

    for i, (ax, ay, az, rdeg) in enumerate(arcade_locs):
        obj = bpy.data.objects.new(f"ArcadeLight_{i}", arc_mesh)
        obj.location = (ax, ay, az)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)

    return obstacles


def _build_bank_station_entrances(
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> list[tuple[float, float, float]]:
    """Keep the real OSM Bank station stairwell entrances, restyled with mature-2300 carved pale
    Portland stone & brushed bronze entrance totems carrying the restyled 2300 BANK roundel."""
    L, W = 4.6, 2.2
    rail_h = 1.05
    bm = bmesh.new()
    # Slots: 0=portland_clean, 1=bronze_satin, 2=portland_dark, 3=cast_iron_grate, 4=dark_iron
    # Carved pale Portland stone surround plinth
    _bm_box(bm, L, 0.26, 0.26, 0.0, W * 0.5, 0.13, mat_idx=0)
    _bm_box(bm, L, 0.26, 0.26, 0.0, -W * 0.5, 0.13, mat_idx=0)
    _bm_box(bm, 0.26, W + 0.26, 0.26, -L * 0.5, 0.0, 0.13, mat_idx=0)

    # Refined heritage dark-iron balusters with warm satin-bronze top handrail
    for px in (-L * 0.5, -L * 0.16, L * 0.16, L * 0.5):
        for py in (-W * 0.5, W * 0.5):
            _bm_cyl(bm, 0.042, 0.036, rail_h, px, py, 0.26 + rail_h * 0.5, segs=8, mat_idx=4)
    for py in (-W * 0.5, W * 0.5):
        _bm_box(bm, L + 0.06, 0.060, 0.048, 0.0, py, 0.26 + rail_h - 0.02, mat_idx=1)
        _bm_box(bm, L + 0.06, 0.044, 0.044, 0.0, py, 0.36, mat_idx=4)
        for bi in range(22):
            bx = -L * 0.48 + L * 0.96 * bi / 21.0
            _bm_cyl(bm, 0.012, 0.012, rail_h - 0.12, bx, py, 0.36 + (rail_h - 0.12) * 0.5, segs=6, mat_idx=4)
    _bm_box(bm, 0.060, W + 0.06, 0.048, -L * 0.5, 0.0, 0.26 + rail_h - 0.02, mat_idx=1)
    _bm_box(bm, 0.044, W + 0.06, 0.044, -L * 0.5, 0.0, 0.36, mat_idx=4)
    for bi in range(10):
        by = -W * 0.46 + W * 0.92 * bi / 9.0
        _bm_cyl(bm, 0.012, 0.012, rail_h - 0.12, -L * 0.5, by, 0.36 + (rail_h - 0.12) * 0.5, segs=6, mat_idx=4)

    # Recessed stairwell void & descending treads + bronze central handrail
    _bm_box(bm, L - 0.32, W - 0.26, 0.05, -0.04, 0.0, 0.018, mat_idx=3)
    for si in range(7):
        sx = L * 0.36 - si * 0.38
        sz = 0.035 - si * 0.004
        _bm_box(bm, 0.34, W - 0.32, 0.025, sx, 0.0, sz, mat_idx=2)
    _bm_box(bm, 1.8, 0.045, 0.045, L * 0.22, 0.0, 0.92, mat_idx=1)
    _bm_cyl(bm, 0.024, 0.024, 0.92, L * 0.48, 0.0, 0.46, segs=8, mat_idx=1)

    # A9: Sculpted carved pale Portland-stone plinth supporting a 3D cast-bronze & glossy vitreous-enamel
    # Underground roundel (replaces the 2020s grey steel totem completely!).
    tx_tot, ty_tot = L * 0.5 + 0.08, W * 0.5 + 0.08
    # Stepped carved Portland stone plinth (0..1.28 m)
    _bm_box(bm, 0.44, 0.72, 0.16, tx_tot, ty_tot, 0.08, mat_idx=2)    # recessed shadow foot
    _bm_box(bm, 0.40, 0.66, 0.96, tx_tot, ty_tot, 0.64, mat_idx=0)    # carved Portland plinth shaft
    _bm_box(bm, 0.46, 0.74, 0.09, tx_tot, ty_tot, 1.16, mat_idx=0)    # projecting stone cornice cap
    _bm_box(bm, 0.34, 0.58, 0.08, tx_tot, ty_tot, 1.24, mat_idx=1)    # cast-bronze saddle collar
    # Short cast-bronze fluted stem rising from the stone plinth to cradle the 3D sculptural roundel
    _bm_cyl(bm, 0.068, 0.058, 0.58, tx_tot, ty_tot, 1.56, segs=12, mat_idx=1)
    # 3D sculpted cast-bronze outer ring + recessed vitreous-enamel annulus (centred at z = 2.18 m, facing +/-X!)
    rz_c = 2.18
    r_out, r_in = 0.36, 0.24
    n_ring = 28
    for ri in range(n_ring):
        a0 = 2.0 * math.pi * ri / n_ring
        a1 = 2.0 * math.pi * (ri + 1) / n_ring
        am = 0.5 * (a0 + a1)
        seg_len = 2.0 * math.pi * (0.5 * (r_out + r_in)) / n_ring * 1.08
        cy_r = ty_tot + math.cos(am) * (0.5 * (r_out + r_in))
        cz_r = rz_c + math.sin(am) * (0.5 * (r_out + r_in))
        # Outer & inner cast-bronze bezel rims + deep terracotta-red vitreous enamel body
        _bm_box(bm, 0.10, seg_len, (r_out - r_in), tx_tot, cy_r, cz_r, rot_x=am + math.pi * 0.5, mat_idx=5)
        _bm_box(bm, 0.118, seg_len, 0.022, tx_tot, ty_tot + math.cos(am) * r_out, rz_c + math.sin(am) * r_out, rot_x=am + math.pi * 0.5, mat_idx=1)
        _bm_box(bm, 0.118, seg_len, 0.022, tx_tot, ty_tot + math.cos(am) * r_in, rz_c + math.sin(am) * r_in, rot_x=am + math.pi * 0.5, mat_idx=1)
    # 3D protruding bronze-framed deep-navy/slate enamel crossbar across the roundel (width 0.88 m)
    _bm_box(bm, 0.135, 0.90, 0.205, tx_tot, ty_tot, rz_c, mat_idx=1)
    _bm_box(bm, 0.146, 0.86, 0.165, tx_tot, ty_tot, rz_c, mat_idx=4)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_BankStationEntrance")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_clean, mats.bronze_satin, mats.portland_dark, mats.cast_iron_grate, mats.dark_iron, mats.terracotta_wall):
        mesh.materials.append(m)

    entrances = [
        ("BankStation_Exit2_BoE", 4.8, 21.8, 204.0),
        ("BankStation_Exit1_Princes", -13.2, 16.8, 305.0),
        ("BankStation_Exit3_RoyalExch", 54.2, 27.6, 200.0),
        ("BankStation_Exit5_Cornhill", 19.6, -5.2, 260.0),
        ("BankStation_Exit7_MansionH", -12.6, -19.8, 72.0),
    ]
    obstacles: list[tuple[float, float, float]] = []
    for ename, ex, ey, rot_deg in entrances:
        rot_z = math.radians(rot_deg)
        obj = bpy.data.objects.new(ename, mesh)
        obj.location = (ex, ey, 0.0)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        link_obj(obj, coll)
        obstacles.append((ex, ey, 2.8))

        cr, sr = math.cos(rot_z), math.sin(rot_z)
        px = ex + tx_tot * cr - ty_tot * sr
        py = ey + tx_tot * sr + ty_tot * cr
        # Crisp enamel & inlaid-brass BANK crossbar nameplate on both sides of the 3D roundel
        for side in (-1.0, 1.0):
            nx, ny = side * cr, side * sr
            add_uv_quad(
                f"{ename}_Sign_{'F' if side > 0 else 'B'}",
                width=0.82,
                height=0.16,
                loc=(px + nx * 0.078, py + ny * 0.078, rz_c),
                normal_xy=(nx, ny),
                material=mats.bank_station_sign,
                collection=coll,
            )

    return obstacles


def _build_carved_stone_bench_proto(mats: MaterialPalette, with_shade: bool = False) -> bpy.types.Mesh:
    """Long sculptural 2300 carved pale-stone bench (L = 3.0 m, seat Z = 0.45 m):
    monolithic carved Portland/granite block with recessed shadow-gap toe-kick, flush warm hardwood
    seat top inlay, subtle stone backrest bolster, slim bronze dividers, and optional integrated
    cantilevered shade wing on sunny open plazas. Doubles as quiet space-defining security furniture
    (replacing all anti-ram bollards!)."""
    bm = bmesh.new()
    # Slots: 0=portland_clean (carved pale stone monolith), 1=bench_timber (flush warm timber seat top),
    #        2=bronze_satin (subtle dividers / shade frame), 3=portland_dark (recessed shadow base), 4=shade_sail
    L = 3.05
    # Recessed dark-stone shadow-gap plinth base (gives heavy carved monolith a floating architectural line!)
    _bm_box(bm, L - 0.34, 0.56, 0.09, 0.0, 0.0, 0.045, mat_idx=3)
    # Main sculpted carved pale-stone monolith bench body (z = 0.09..0.42 m)
    _bm_box(bm, L, 0.72, 0.33, 0.0, 0.0, 0.255, mat_idx=0)
    # Chamfered top stone lip / end cheeks framing the recessed warm timber seat inlay
    for sx in (-L * 0.5 + 0.16, L * 0.5 - 0.16):
        _bm_box(bm, 0.32, 0.72, 0.045, sx, 0.0, 0.442, mat_idx=0)
    # Flush warm oiled hardwood seat top inlay (z = 0.45 m — matches MakeHuman seated height cleanly!)
    for i in range(4):
        sy = -0.18 + i * 0.12
        _bm_box(bm, L - 0.68, 0.105, 0.042, 0.0, sy, 0.442, mat_idx=1)
    # Sculpted low carved stone backrest ridge along the rear half (+Y side)
    _bm_box(bm, L * 0.68, 0.16, 0.34, 0.0, 0.28, 0.58, mat_idx=0)
    _bm_box(bm, L * 0.64, 0.04, 0.24, 0.0, 0.19, 0.60, rot_x=math.radians(-10.0), mat_idx=1)
    # Two slim bronze arm/perch dividers
    for sx in (-0.98, 0.98):
        _bm_box(bm, 0.036, 0.44, 0.028, sx, -0.02, 0.60, mat_idx=2)
        _bm_box(bm, 0.032, 0.036, 0.16, sx, -0.22, 0.52, mat_idx=2)

    if with_shade:
        # Slim cantilevered architectural timber-slatted pergola shade wing (used only on sunny side plazas!)
        for sx in (-0.86, 0.86):
            _bm_box(bm, 0.045, 0.060, 2.32, sx, 0.32, 1.20, mat_idx=2)
            _bm_box(bm, 0.042, 1.18, 0.045, sx, -0.20, 2.34, rot_x=math.radians(6.0), mat_idx=2)
        for si in range(7):
            sy = -0.70 + si * 0.165
            _bm_box(bm, 2.15, 0.085, 0.028, 0.0, sy, 2.36 + sy * 0.10, rot_x=math.radians(6.0), mat_idx=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_CarvedStoneBench_Shade" if with_shade else "Proto_CarvedStoneBench")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_clean, mats.bench_timber, mats.bronze_satin, mats.portland_dark, mats.shade_sails[0]):
        mesh.materials.append(m)
    return mesh


def _build_pneumatic_inlet_proto(mats: MaterialPalette) -> bpy.types.Mesh:
    """Slim 2300 municipal pneumatic waste-inlet column (~1.12 m tall, feeding underground vacuum tubes)
    replacing 2020s cylindrical litter bins: honed pale stone/ceramic shaft, recessed bronze deck collar,
    sculpted angled brushed-bronze hood with flush curved deposit flap."""
    bm = bmesh.new()
    # Slots: 0=portland_clean (honed pale stone-ceramic column), 1=bronze_satin (collar & curved hood),
    #        2=dark_iron (recessed curved intake flap), 3=cafe_ceramic (subtle status pip)
    # Recessed bronze floor collar flush with shared stone paving
    _bm_cyl(bm, 0.19, 0.165, 0.06, 0.0, 0.0, 0.03, segs=18, mat_idx=1)
    # Slim slightly tapered pale stone-ceramic vertical column
    _bm_cyl(bm, 0.145, 0.132, 0.86, 0.0, 0.0, 0.49, segs=18, mat_idx=0)
    # Sculpted brushed-bronze collar & angled ergonomic top intake hood
    _bm_cyl(bm, 0.138, 0.136, 0.045, 0.0, 0.0, 0.94, segs=18, mat_idx=1)
    _bm_cyl(bm, 0.136, 0.115, 0.19, 0.0, 0.0, 1.055, segs=18, mat_idx=1)
    # Flush recessed dark curved deposit hopper flap facing front (-Y)
    _bm_box(bm, 0.18, 0.045, 0.14, 0.0, -0.115, 1.01, rot_x=math.radians(-18.0), mat_idx=2)
    # Tiny brushed-bronze handle lip & understated pale status pip
    _bm_box(bm, 0.12, 0.025, 0.018, 0.0, -0.142, 0.96, mat_idx=1)
    _bm_box(bm, 0.035, 0.014, 0.014, 0.0, -0.135, 1.11, mat_idx=3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_PneumaticWasteInlet")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_clean, mats.bronze_satin, mats.dark_iron, mats.cafe_ceramic):
        mesh.materials.append(m)
    return mesh


def _build_stone_fountain_proto(mats: MaterialPalette) -> bpy.types.Mesh:
    """2300 carved pale-stone drinking fountain monolith with patinated bronze spout, recessed carved
    stone catch basin, flush bronze floor drainage grate, and bottle-fill alcove (A5 + A7)."""
    bm = bmesh.new()
    # Slots: 0=portland_clean (carved stone monolith), 1=bronze_patina (weathered bronze spout & basin trim),
    #        2=portland_dark (wet darkened interior basin & base recess), 3=cast_iron_grate (flush splash grate)
    # Grounded pale carved stone square-chamfered monolith with wet base recess
    _bm_box(bm, 0.56, 0.56, 0.03, 0.0, -0.10, 0.015, mat_idx=3)  # flush splash-catch grate in front
    _bm_box(bm, 0.44, 0.44, 0.12, 0.0, 0.0, 0.06, mat_idx=2)
    _bm_box(bm, 0.42, 0.42, 0.98, 0.0, 0.0, 0.61, mat_idx=0)
    # Carved cantilevered front stone basin bowl (-Y) with darkened wet interior
    _bm_box(bm, 0.38, 0.28, 0.14, 0.0, -0.26, 0.84, mat_idx=0)
    _bm_box(bm, 0.30, 0.20, 0.05, 0.0, -0.26, 0.90, mat_idx=2)
    # Patinated bronze arched drinking spout & bottle-filler nozzle projecting cleanly over basin!
    _bm_box(bm, 0.12, 0.04, 0.22, 0.0, -0.215, 0.98, mat_idx=1)  # bronze wall escutcheon plate
    _bm_cyl(bm, 0.020, 0.016, 0.16, 0.0, -0.27, 1.03, segs=10, rot_x=math.radians(72.0), mat_idx=1)
    _bm_cyl(bm, 0.015, 0.013, 0.06, 0.0, -0.34, 1.00, segs=8, mat_idx=1)
    # Subtle bronze top cap trim
    _bm_box(bm, 0.44, 0.44, 0.032, 0.0, 0.0, 1.115, mat_idx=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_StoneDrinkingFountain")
    bm.to_mesh(mesh)
    bm.free()
    for m in (mats.portland_clean, mats.bronze_patina, mats.portland_dark, mats.cast_iron_grate):
        mesh.materials.append(m)
    return mesh


def _build_cafe_set_protos(mats: MaterialPalette) -> list[bpy.types.Mesh]:
    """A10: Five distinct 2300 woven-timber outdoor café table & chair sets (bent-ash curved timber
    frames, woven cane/linen-cord backrests & seats, warm timber-slat / honed stone tabletops —
    zero 2020s wire bistro chairs)."""
    configs = [
        ([(-0.62, -0.06, 0.18), (0.64, 0.14, math.pi - 0.36)], "two_cups"),
        ([(-0.66, -0.14, 0.34), (0.58, 0.06, math.pi + 0.12)], "empty"),
        ([(-0.58, 0.08, -0.22), (0.62, -0.12, math.pi - 0.15), (0.04, 0.64, -math.pi * 0.52)], "jug_cup"),
        ([(-0.58, -0.02, 0.08), (0.68, 0.18, math.pi - 0.44)], "single_cup"),
        ([(-0.62, 0.12, -0.30), (0.60, -0.08, math.pi + 0.22)], "herb_pot"),
    ]
    meshes: list[bpy.types.Mesh] = []
    for vi, (chairs, items_kind) in enumerate(configs):
        bm = bmesh.new()
        # Slots: 0=cafe_table_top (honed pale stone), 1=engineered_timber (bent-ash sculpted legs & table rim),
        #        2=cafe_ceramic, 3=bench_timber (warm woven cane/timber slats), 4=terracotta_wall, 5=foliage_planter
        # Sculpted splayed 3-leg timber tripod café table
        for li in range(3):
            la = li * (2.0 * math.pi / 3.0) + 0.35
            _bm_cyl(bm, 0.026, 0.020, 0.74, math.cos(la) * 0.24, math.sin(la) * 0.24, 0.37, segs=8, rot_x=math.sin(la) * 0.14, rot_z=la, mat_idx=1)
        _bm_cyl(bm, 0.42, 0.41, 0.036, 0.0, 0.0, 0.74, segs=20, mat_idx=1)
        _bm_cyl(bm, 0.38, 0.38, 0.012, 0.0, 0.0, 0.762, segs=20, mat_idx=0)
        if items_kind == "two_cups":
            _bm_cyl(bm, 0.055, 0.055, 0.012, 0.14, 0.08, 0.774, segs=10, mat_idx=2)
            _bm_cyl(bm, 0.036, 0.042, 0.075, 0.14, 0.08, 0.814, segs=10, mat_idx=2)
            _bm_cyl(bm, 0.032, 0.038, 0.085, -0.15, -0.09, 0.812, segs=10, mat_idx=2)
        elif items_kind == "jug_cup":
            _bm_cyl(bm, 0.052, 0.036, 0.14, -0.04, 0.10, 0.838, segs=12, mat_idx=2)
            _bm_cyl(bm, 0.034, 0.038, 0.072, 0.15, -0.08, 0.808, segs=10, mat_idx=2)
            _bm_box(bm, 0.16, 0.22, 0.014, -0.16, -0.10, 0.775, rot_z=0.32, mat_idx=3)
        elif items_kind == "single_cup":
            _bm_cyl(bm, 0.052, 0.052, 0.010, -0.12, 0.06, 0.773, segs=10, mat_idx=2)
            _bm_cyl(bm, 0.032, 0.036, 0.068, -0.12, 0.06, 0.808, segs=10, mat_idx=2)
        elif items_kind == "herb_pot":
            _bm_cyl(bm, 0.056, 0.068, 0.098, 0.02, -0.02, 0.816, segs=12, mat_idx=4)
            _bm_cyl(bm, 0.086, 0.048, 0.095, 0.02, -0.02, 0.902, segs=10, mat_idx=5)

        # Woven timber armchairs: tapered solid ash legs, woven cane seat pan, curved timber armrest bow & slatted woven back
        for cx, cy, rot_z in chairs:
            cr, sr = math.cos(rot_z), math.sin(rot_z)
            for lx, ly in ((-0.21, -0.21), (0.21, -0.21), (-0.21, 0.21), (0.21, 0.21)):
                wx = cx + lx * cr - ly * sr
                wy = cy + lx * sr + ly * cr
                _bm_cyl(bm, 0.022, 0.017, 0.46, wx, wy, 0.23, segs=8, mat_idx=1)
            # Woven timber/cane seat frame & corded seat pad
            _bm_box(bm, 0.46, 0.46, 0.042, cx, cy, 0.46, rot_z=rot_z, mat_idx=1)
            _bm_box(bm, 0.39, 0.39, 0.030, cx, cy, 0.482, rot_z=rot_z, mat_idx=3)
            # Curved bent-wood arm & backrest rails
            for ly in (-0.22, 0.22):
                wx_b = cx - 0.21 * cr - ly * sr
                wy_b = cy - 0.21 * sr + ly * cr
                wx_f = cx + 0.16 * cr - ly * sr
                wy_f = cy + 0.16 * sr + ly * cr
                _bm_cyl(bm, 0.020, 0.018, 0.38, wx_b, wy_b, 0.65, segs=8, mat_idx=1)
                _bm_cyl(bm, 0.018, 0.016, 0.24, wx_f, wy_f, 0.58, segs=8, mat_idx=1)
                _bm_box(bm, 0.40, 0.042, 0.032, cx - 0.02 * cr - ly * sr, cy - 0.02 * sr + ly * cr, 0.70, rot_z=rot_z, mat_idx=1)
            # Curved upper timber crest rail + woven vertical cane slats across backrest
            _bm_box(bm, 0.045, 0.48, 0.055, cx - 0.22 * cr, cy - 0.22 * sr, 0.82, rot_z=rot_z, mat_idx=1)
            for si in range(5):
                sy_s = -0.16 + si * 0.08
                _bm_box(bm, 0.022, 0.045, 0.30, cx - 0.22 * cr - sy_s * sr, cy - 0.22 * sr + sy_s * cr, 0.64, rot_z=rot_z, mat_idx=3)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"Proto_CafeTableSet_{vi}")
        bm.to_mesh(mesh)
        bm.free()
        for m in (mats.cafe_table_top, mats.engineered_timber, mats.cafe_ceramic, mats.bench_timber, mats.terracotta_wall, mats.foliage_planter):
            mesh.materials.append(m)
        meshes.append(mesh)
    return meshes


def _build_small_details(mats: MaterialPalette, coll: bpy.types.Collection, clip: str = "A") -> None:
    """A3 & A10: Carved stone-edge integrated bike docks (zero Sheffield stands!), minimal flush
    stone-infilled brass access plates (almost no visible covers!), and subtle street puddles."""
    # Flush stone-infilled brass-rimmed micro access hatch (only 1-2 tucked near building edges!)
    bm_m = bmesh.new()
    _bm_box(bm_m, 0.46, 0.46, 0.008, 0.0, 0.0, 0.003, mat_idx=0)
    _bm_box(bm_m, 0.40, 0.40, 0.010, 0.0, 0.0, 0.004, mat_idx=1)
    bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
    manhole_mesh = bpy.data.meshes.new("Proto_StoneInfillHatch")
    bm_m.to_mesh(manhole_mesh)
    bm_m.free()
    manhole_mesh.materials.append(mats.bronze_patina)
    manhole_mesh.materials.append(mats.portland_clean)

    # A10: Bike dock integrated into a carved pale-stone edge plinth (4-bike carved stone edge with
    # flush recessed wheel slots & low curved bronze locking loops — zero freestanding Sheffield hoops!)
    bm_b = bmesh.new()
    # Slots: 0=portland_clean (carved stone edge plinth), 1=bronze_satin (integrated locking arcs & slot trim),
    #        2=portland_dark (recessed wheel cradle grooves)
    dock_len = 3.40
    _bm_box(bm_b, dock_len, 0.52, 0.34, 0.0, 0.0, 0.17, mat_idx=0)
    _bm_box(bm_b, dock_len + 0.04, 0.56, 0.05, 0.0, 0.0, 0.355, mat_idx=0)  # chamfered stone cap
    for k in range(4):
        sx = -1.20 + k * 0.80
        # Recessed wheel slot carved into the front face of the stone edge
        _bm_box(bm_b, 0.11, 0.24, 0.28, sx, -0.22, 0.14, mat_idx=2)
        # Integrated low satin-bronze locking loop emerging seamlessly from the stone top
        _bm_box(bm_b, 0.036, 0.28, 0.036, sx + 0.16, -0.02, 0.56, mat_idx=1)
        _bm_cyl(bm_b, 0.018, 0.018, 0.20, sx + 0.16, -0.14, 0.46, segs=8, mat_idx=1)
        _bm_cyl(bm_b, 0.018, 0.018, 0.20, sx + 0.16, +0.10, 0.46, segs=8, mat_idx=1)
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    stand_mesh = bpy.data.meshes.new("Proto_StoneEdgeBikeDock")
    bm_b.to_mesh(stand_mesh)
    bm_b.free()
    stand_mesh.materials.append(mats.portland_clean)
    stand_mesh.materials.append(mats.bronze_satin)
    stand_mesh.materials.append(mats.portland_dark)

    if clip == "A":
        cover_locs = [
            (11.8, 19.6, 24.0),
            (-47.5, 11.8, -12.0),
        ]
        bike_racks = (
            (34.8, 22.8, 24.0),
            (-28.8, 10.8, -8.0),
            (36.0, -3.6, -8.0),
        )
        puddle_specs = [
            (31.2, 19.0, 0.80, 0.58, 18.0),
            (-48.6, 11.7, 0.64, 0.48, 12.0),
            (13.2, 17.5, 0.90, 0.58, 32.0),
        ]
    elif clip == "B":
        cover_locs = [
            (-306.5, 82.8, -15.0),
        ]
        bike_racks = (
            (-301.0, 81.2, -15.0),
            (-336.5, 71.8, -15.0),
            (-366.0, 96.2, -15.0),
        )
        puddle_specs = [
            (-309.5, 79.8, 0.72, 0.50, -15.0),
            (-333.0, 71.2, 0.68, 0.48, -15.0),
        ]
    else:
        cover_locs = [
            (-550.0, 125.0, -28.0),
        ]
        bike_racks = (
            (-506.0, 139.0, -15.0),
            (-555.0, 127.0, -12.0),
        )
        puddle_specs = [
            (-526.0, 117.5, 0.72, 0.52, -35.0),
            (-561.0, 122.5, 0.68, 0.48, -10.0),
        ]

    for i, (mx, my, rdeg) in enumerate(cover_locs):
        obj = bpy.data.objects.new(f"StoneAccessHatch_{i}", manhole_mesh)
        obj.location = (mx, my, 0.002)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)

    for gi, (bx, by, rdeg) in enumerate(bike_racks):
        obj = bpy.data.objects.new(f"StoneEdgeBikeDock_{gi}", stand_mesh)
        obj.location = (bx, by, 0.0)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)

    rng = random.Random(9001 if clip == "A" else (9011 if clip == "B" else 9021))
    for pi, (px, py, rx, ry, rdeg) in enumerate(puddle_specs):
        bm_p = bmesh.new()
        n_v = 18
        verts = []
        for k in range(n_v):
            ang = 2.0 * math.pi * k / n_v
            wob = 0.82 + 0.34 * rng.random()
            verts.append(bm_p.verts.new((rx * wob * math.cos(ang), ry * wob * math.sin(ang), 0.0)))
        bm_p.faces.new(verts)
        mesh_p = bpy.data.meshes.new(f"StreetPuddle_{pi}")
        bm_p.to_mesh(mesh_p)
        bm_p.free()
        mesh_p.materials.append(mats.puddle_water)
        obj_p = bpy.data.objects.new(f"StreetPuddle_{pi}", mesh_p)
        obj_p.location = (px, py, 0.008)
        obj_p.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj_p, coll)


def furniture_layout(clip: str) -> tuple[list[tuple], list[tuple], list[tuple], list[tuple]]:
    """The clip's street furniture as data: benches (x, y, rot_deg, has_shade_wing), drinking fountains,
    pneumatic waste inlets and cafe sets (x, y, rot_deg each)."""
    clip_u = clip.upper()
    if clip_u == "A":
        # (x, y, rot_deg, has_shade_wing) — long carved pale-stone benches also frame plaza edges (replacing bollards!)
        bench_locs = [
            (26.5, 22.8, 24.0, False),   # Threadneedle St under Bank of England plane trees
            (33.2, 26.0, 24.0, False),
            (46.2, 27.2, 20.0, False),
            (46.8, 11.2, 172.0, False),  # Royal Exchange south plaza
            (34.2, 8.8, 174.0, False),   # Royal Exchange SE flank (keeps Wellington & portico 100% unobstructed!)
            (28.5, -1.8, 174.0, True),   # Cornhill corner (sunny open spot -> timber pergola wing!)
            (-16.5, -10.8, 158.0, False),# Mansion House south walk (clear of widened Walbrook!)
            (-39.5, -6.2, 166.0, False), # Mansion House NW walk (clear of widened Walbrook!)
            (-28.5, 10.6, -7.0, False),  # 1 Princes St / Midland Bank edge (replaces old bollard run!)
            (-42.5, 11.8, -8.0, False),
            (-65.5, 3.2, 165.0, False),  # Poultry mouth south
            (16.2, 24.2, 24.0, False),   # Bank of England SW frontage (replaces old bollard line!)
        ]
        fountain_locs = [
            (31.5, 19.5, 180.0),
            (-21.5, -9.8, 158.0),        # Mansion House plaza south of Walbrook
            (-49.0, 12.2, -10.0),
        ]
        inlet_locs = [
            (28.8, 23.8, 24.0), (48.2, 27.8, 20.0), (44.8, 11.2, 172.0), (26.2, -2.0, 174.0),
            (-14.2, -11.2, 158.0), (-36.8, -6.5, 166.0), (-31.0, 10.8, -7.0), (-45.0, 12.0, -8.0),
            (13.8, 23.6, 24.0), (-16.2, 14.5, -10.0),
        ]
        cafe_locs = [
            (-24.2, 11.1, -6.0),
            (-38.6, 12.6, -7.0),
            (-46.8, 13.4, -8.0),
            (-60.2, 14.8, -14.0),
            (-65.5, 16.2, -15.0),
            (33.8, -3.5, 173.0),
            (37.6, -4.0, 173.0),
            (43.2, -4.8, 173.0),
            (48.8, -5.6, 173.0),
            (54.2, -6.4, 173.0),
            (-82.5, 9.6, 165.0),
            (-87.2, 11.0, 165.0),
        ]
    elif clip_u == "B":
        bench_locs = [
            (-286.0, 75.5, -15.0, False),
            (-306.0, 81.2, -15.0, False),
            (-318.0, 84.5, -15.0, True),   # Sunny north side opposite St Mary-le-Bow
            (-331.5, 70.2, 165.0, False),
            (-336.0, 62.5, 105.0, False),
            (-348.0, 75.8, 165.0, False),
            (-360.0, 95.8, -15.0, False),
            (-376.0, 82.8, 165.0, False),
            (-394.0, 102.5, -15.0, False),
            (-318.5, 68.4, 165.0, False),  # Framing St Mary-le-Bow frontage (replaces old bollards!)
        ]
        fountain_locs = [
            (-310.0, 80.5, -15.0),
            (-333.2, 71.8, 165.0),
            (-372.0, 98.5, -15.0),
        ]
        inlet_locs = [
            (-283.2, 75.0, -15.0), (-308.4, 81.8, -15.0), (-320.4, 85.2, -15.0), (-329.2, 69.8, 165.0),
            (-350.6, 76.2, 165.0), (-362.6, 96.4, -15.0), (-378.6, 83.2, 165.0), (-396.6, 103.0, -15.0),
        ]
        cafe_locs = [
            (-290.0, 76.8, -15.0),
            (-296.5, 78.6, -15.0),
            (-312.5, 83.4, -15.0),
            (-327.0, 87.6, -15.0),
            (-342.0, 91.5, -15.0),
            (-356.0, 95.2, -15.0),
            (-288.0, 60.5, 165.0),
            (-299.0, 64.0, 165.0),
            (-333.0, 64.5, 150.0),
            (-355.0, 77.2, 165.0),
            (-369.0, 80.8, 165.0),
        ]
    elif clip_u == "C":
        bench_locs = [
            (-575.5, 107.6, -12.0, False),
            (-583.0, 107.8, -4.0, False),
            (-590.5, 108.4, -6.0, False),
            (-597.8, 106.8, -14.0, False),
            (-606.5, 105.6, -8.0, False),
            (-577.5, 101.6, 168.0, False),
            (-595.5, 101.2, 162.0, False),
            (-574.0, 96.8, 122.0, False),
            (-577.8, 90.2, 132.0, False),
            (-589.5, 85.2, 148.0, False),
            (-593.5, 80.2, 142.0, False),
            (-561.5, 121.8, -8.0, True),   # Sunny outer NE gate plaza (replaces old bollards!)
            (-586.0, 120.8, -6.0, True),
            (-614.0, 117.5, -5.0, False),
        ]
        fountain_locs = [
            (-566.5, 124.5, -10.0),
            (-571.2, 110.8, -15.0),
            (-602.5, 106.2, -10.0),
        ]
        inlet_locs = [
            (-574.2, 108.6, -12.0), (-585.5, 108.2, -4.0), (-600.2, 106.2, -14.0), (-575.5, 95.0, 122.0),
            (-591.5, 84.0, 148.0), (-563.8, 121.6, -8.0), (-588.5, 120.6, -6.0), (-616.5, 117.4, -5.0),
        ]
        cafe_locs = [
            (-572.0, 131.0, -18.0),
            (-578.5, 130.5, -10.0),
            (-585.5, 129.5, -8.0),
            (-608.0, 120.8, -6.0),
            (-614.5, 120.2, -6.0),
            (-621.0, 119.5, -6.0),
            (-512.0, 122.5, 165.0),
            (-524.5, 112.0, 132.0),
            (-529.0, 106.0, 112.0),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    return bench_locs, fountain_locs, inlet_locs, cafe_locs


def build_street_furniture(
    mats: MaterialPalette,
    clip: str = "A",
) -> tuple[bpy.types.Collection, list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Build 2300 canopies (10-15 m) with canopy masts & misting heads, plaza/arcade lighting
    (zero catenary wires), Bank station entrances with restyled 2300 roundels, long carved
    pale-stone benches (zero anti-ram bollards), slim pneumatic waste-inlet columns, carved
    stone drinking fountains with bronze spouts, café sets, and micro-details."""
    coll = get_collection("StreetFurniture")
    clip_u = clip.upper()
    obstacles: list[tuple[float, float, float]] = []
    seating_spots: list[tuple[float, float, float]] = []

    mist_mat = _make_cooling_mist_mat()

    # 1. High (10-15 m) translucent dappled-light canopies + timber/bronze canopy masts with misting heads & lighting
    if clip_u == "A":
        obstacles.extend(_build_poultry_canopies_and_masts(mats, mist_mat, coll))
    else:
        obstacles.extend(_build_cheapside_canopies_and_masts(mats, mist_mat, coll, clip_u))

    # 2. Restrained 2300 plaza masts & arcade bracket lighting (ZERO overhead catenary wires!)
    obstacles.extend(_build_plaza_and_arcade_lighting(mats, coll, clip=clip_u))

    # 3. Bank station entrances with restyled mature-2300 stone & bronze roundel totems (Clip A only)
    if clip_u == "A":
        obstacles.extend(_build_bank_station_entrances(mats, coll))

    # 4. Shared 2300 furniture prototypes (NO bollards, NO 2020s bins or slatted park benches!)
    bench_mesh = _build_carved_stone_bench_proto(mats, with_shade=False)
    bench_shade_mesh = _build_carved_stone_bench_proto(mats, with_shade=True)
    fountain_mesh = _build_stone_fountain_proto(mats)
    inlet_mesh = _build_pneumatic_inlet_proto(mats)
    cafe_meshes = _build_cafe_set_protos(mats)

    bench_locs, fountain_locs, inlet_locs, cafe_locs = furniture_layout(clip_u)

    for bi, (bx, by, rdeg, has_shade) in enumerate(bench_locs):
        rot_z = math.radians(rdeg)
        obj = bpy.data.objects.new(f"StoneBench_{bi}", bench_shade_mesh if has_shade else bench_mesh)
        obj.location = (bx, by, 0.0)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        link_obj(obj, coll)
        obstacles.append((bx, by, 1.6))
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        seat_off = 0.56 if bi % 2 == 0 else -0.52
        seating_spots.append((bx + seat_off * cr, by + seat_off * sr, rot_z))

    for fi, (fx, fy, rdeg) in enumerate(fountain_locs):
        obj = bpy.data.objects.new(f"StoneFountain_{fi}", fountain_mesh)
        obj.location = (fx, fy, 0.0)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)
        obstacles.append((fx, fy, 0.65))

    for i, (lx, ly, rdeg) in enumerate(inlet_locs):
        obj = bpy.data.objects.new(f"WasteInlet_{i}", inlet_mesh)
        obj.location = (lx, ly, 0.0)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)
        obstacles.append((lx, ly, 0.45))

    rng_f = random.Random(4201 if clip_u == "A" else (4202 if clip_u == "B" else 4203))
    for ci, (cx, cy, rdeg) in enumerate(cafe_locs):
        rot_z = math.radians(rdeg + rng_f.uniform(-11.0, 11.0))
        obj = bpy.data.objects.new(f"CafeSet_{ci}", cafe_meshes[ci % len(cafe_meshes)])
        obj.location = (cx + rng_f.uniform(-0.08, 0.08), cy + rng_f.uniform(-0.08, 0.08), 0.0)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        link_obj(obj, coll)
        obstacles.append((cx, cy, 1.15))
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        ch_x = cx - 0.58 * cr + 0.06 * sr
        ch_y = cy - 0.58 * sr - 0.06 * cr
        seating_spots.append((ch_x, ch_y, rot_z + math.pi * 0.5))

    _build_small_details(mats, coll, clip=clip_u)

    print(
        f"Built 2300 street furniture (clip {clip_u}): 10-15 m translucent canopies & misting masts, "
        f"zero wires/bollards, {len(bench_locs)} carved stone benches, {len(inlet_locs)} pneumatic waste inlets, "
        f"{len(fountain_locs)} stone fountains, and {len(cafe_locs)} cafe sets",
        flush=True,
    )
    return coll, obstacles, seating_spots
