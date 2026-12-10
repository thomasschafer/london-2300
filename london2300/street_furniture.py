"""2300 City of London street layer:
- Tensioned fabric shade sails strung high across Poultry
- Bank station heritage stairwell entrances (grounded at real OSM exits)
- Benches, bollards, drinking fountains, catenary street lighting, and outdoor café seating
- Small realism details: drainage grates, inspection/manhole covers, litter bins, bike stands, and puddles.

All repeated furniture uses shared instanced meshes for minimal VRAM and fast Cycles BVH builds.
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
    segs: int = 12,
) -> list[Vector]:
    """Create a realistic catenary sagging steel cable from p0 to p1 and return sampled 3D points."""
    v0, v1 = Vector(p0), Vector(p1)
    pts = []
    for i in range(segs + 1):
        u = i / float(segs)
        p = v0.lerp(v1, u)
        # Parabolic catenary sag: max at u=0.5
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


def _add_hypar_shade_sail(
    name: str,
    corners: list[tuple[float, float, float]],
    anchors: list[tuple[float, float, float]],
    sail_mat: bpy.types.Material,
    cable_mat: bpy.types.Material,
    coll: bpy.types.Collection,
    subdiv: int = 10,
) -> None:
    """Create a tensioned hyperbolic-paraboloid (saddle-curved) architectural fabric shade sail
    with scalloped catenary perimeter edges and tension anchor cables."""
    c0, c1, c2, c3 = [Vector(p) for p in corners]
    center = 0.25 * (c0 + c1 + c2 + c3)
    bm = bmesh.new()

    grid = []
    for i in range(subdiv + 1):
        u = i / float(subdiv)
        row = []
        for j in range(subdiv + 1):
            v = j / float(subdiv)
            # Bilinear hypar surface
            p = (1 - u) * (1 - v) * c0 + u * (1 - v) * c1 + u * v * c2 + (1 - u) * v * c3
            # Architectural tension edge scalloping (inward catenary pull along all 4 sides)
            edge_u = 4.0 * u * (1.0 - u)
            edge_v = 4.0 * v * (1.0 - v)
            inward = Vector((center.x - p.x, center.y - p.y, 0.0))
            if inward.length > 1e-4:
                inward.normalize()
            # Pull inward on boundary edges, tapering to 0 at interior
            scallop = 0.55 * (edge_u * (1.0 - edge_v) + edge_v * (1.0 - edge_u))
            p += inward * scallop
            # Gentle tension belly sag
            p.z -= 0.14 * edge_u * edge_v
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

    # Corner tension shackles & steel tie-back cables to facades/masts
    for ci, (cp, ap) in enumerate(zip(corners, anchors)):
        _add_cable_span(f"{name}_Cable_{ci}", cp, ap, sag=0.04, radius=0.014, mat=cable_mat, coll=coll, segs=4)


def _build_poultry_shade_sails(mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """String translucent tensioned architectural fabric shade sails high across Poultry & its mouth."""
    # Poultry corridor runs from x=-55 (mouth) down to x=-125 (Cheapside):
    # North facade (1 Princes St -> The Ned): (-52, 14.8) -> (-59, 15.8) -> (-86, 22.8) -> (-110, 29.1)
    # South facade (Walbrook corner -> No 1 Poultry): (-56, 0.5) -> (-78.5, 6.5) -> (-92, 10.9) -> (-117, 15.7)
    # Place 6 overlapping saddle-curved sails at z = 6.8..8.4 m so they catch June sunlight overhead
    # without obscuring No 1 Poultry's clock tower (which rises z = 14..28 m!).

    # Two slim architectural dark-bronze tension masts at the open south mouth of Poultry (clear of roadway)
    for mi, (mx, my, mh) in enumerate(((-58.5, -0.2, 9.1), (-71.5, 2.2, 9.1))):
        add_cylinder(f"ShadeMast_{mi}", 0.13, 0.08, mh, (mx, my, 0.0), mats.bronze_satin, segments=12, collection=coll)
        add_cylinder(f"ShadeMastBase_{mi}", 0.24, 0.18, 0.45, (mx, my, 0.0), mats.portland_dark, segments=12, collection=coll)

    sail_specs = [
        # (corners: 4x (x,y,z) with alternating high/low hypar corners, anchors: 4x (x,y,z), mat_idx)
        (
            [(-56.0, 13.0, 8.6), (-65.5, 15.6, 7.4), (-69.5, 4.2, 8.6), (-59.5, 1.8, 7.4)],
            [(-52.5, 14.8, 8.9), (-66.5, 17.8, 7.6), (-71.5, 2.2, 8.9), (-58.5, -0.2, 7.6)],
            0,
        ),
        (
            [(-66.5, 16.0, 7.6), (-77.5, 19.0, 8.7), (-79.5, 7.8, 7.5), (-70.0, 4.8, 8.7)],
            [(-65.0, 17.5, 7.8), (-78.5, 20.9, 9.0), (-78.8, 6.5, 7.7), (-71.5, 2.2, 9.0)],
            1,
        ),
        (
            [(-78.0, 19.3, 8.6), (-88.5, 22.1, 7.4), (-90.0, 11.4, 8.6), (-80.2, 8.4, 7.4)],
            [(-77.0, 20.5, 8.9), (-89.5, 23.8, 7.6), (-91.5, 10.6, 8.9), (-79.2, 6.8, 7.6)],
            2,
        ),
        (
            [(-89.0, 22.3, 7.5), (-99.5, 25.2, 8.7), (-101.0, 13.8, 7.5), (-91.2, 11.8, 8.7)],
            [(-88.0, 23.4, 7.7), (-100.5, 26.8, 9.0), (-102.0, 12.8, 7.7), (-92.2, 10.9, 9.0)],
            0,
        ),
        (
            [(-100.0, 25.4, 8.6), (-111.0, 28.4, 7.5), (-112.5, 16.2, 8.6), (-102.0, 14.0, 7.5)],
            [(-99.0, 26.4, 8.9), (-111.5, 29.6, 7.7), (-114.0, 15.2, 8.9), (-102.5, 13.0, 7.7)],
            1,
        ),
        (
            [(-112.0, 28.6, 7.6), (-123.5, 31.4, 8.7), (-125.0, 19.6, 7.6), (-114.0, 16.8, 8.7)],
            [(-111.0, 29.5, 7.8), (-124.5, 32.6, 9.0), (-126.5, 18.6, 7.8), (-115.0, 15.8, 9.0)],
            2,
        ),
    ]
    for idx, (corners, anchors, mi) in enumerate(sail_specs):
        _add_hypar_shade_sail(
            f"Poultry_ShadeSail_{idx}",
            corners,
            anchors,
            mats.shade_sails[mi % len(mats.shade_sails)],
            mats.dark_iron,
            coll,
        )


def _build_catenary_lighting(mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """Span sleek catenary street-lighting wires high across Bank junction approaches & Poultry."""
    # (p0, p1, luminaire_u_positions)
    spans = [
        # Threadneedle St (Bank of England -> Royal Exchange / piazza)
        ((15.0, 27.6, 9.2), (29.5, -4.6, 9.2), (0.32, 0.68)),
        ((42.0, 39.8, 9.4), (54.0, -7.2, 9.4), (0.34, 0.66)),
        # Mansion House Street (1 Princes St -> Mansion House)
        ((-23.5, 11.8, 8.8), (-22.0, -9.8, 8.8), (0.38, 0.65)),
        ((-39.5, 13.4, 8.8), (-37.5, -5.8, 8.8), (0.35, 0.65)),
        # Poultry mouth & corridor (above shade sails)
        ((-54.0, 15.0, 9.4), (-58.5, -0.2, 8.5), (0.48,)),
        ((-73.5, 19.4, 9.4), (-78.6, 6.2, 9.4), (0.50,)),
        ((-95.0, 25.2, 9.4), (-98.5, 12.2, 9.4), (0.50,)),
    ]
    # Shared sleek luminaire pendant prototype (minimalist dark-bronze disc housing + frosted lens)
    bm = bmesh.new()
    _bm_cyl(bm, 0.24, 0.20, 0.09, 0.0, 0.0, 0.0, segs=16, mat_idx=0)
    _bm_cyl(bm, 0.18, 0.17, 0.03, 0.0, 0.0, -0.055, segs=14, mat_idx=1)
    _bm_cyl(bm, 0.025, 0.025, 0.22, 0.0, 0.0, 0.14, segs=8, mat_idx=0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    lum_mesh = bpy.data.meshes.new("Proto_CatenaryLuminaire")
    bm.to_mesh(lum_mesh)
    bm.free()
    lum_mesh.materials.append(mats.bronze_satin)
    lum_mesh.materials.append(mats.cafe_ceramic)

    for si, (p0, p1, u_list) in enumerate(spans):
        pts = _add_cable_span(f"CatenaryWire_{si}", p0, p1, sag=0.58, radius=0.014, mat=mats.dark_iron, coll=coll, segs=14)
        for li, u in enumerate(u_list):
            idx_f = u * (len(pts) - 1)
            i0 = int(idx_f)
            i1 = min(len(pts) - 1, i0 + 1)
            pos = pts[i0].lerp(pts[i1], idx_f - i0)
            obj = bpy.data.objects.new(f"CatenaryLamp_{si}_{li}", lum_mesh)
            obj.location = (pos.x, pos.y, pos.z - 0.18)
            link_obj(obj, coll)


def _build_bank_station_entrances(
    mats: MaterialPalette,
    coll: bpy.types.Collection,
) -> list[tuple[float, float, float]]:
    """Build heritage City of London cast-iron & Portland-stone Bank station stairwell entrances
    grounded at real OSM subway_entrance corners."""
    # Single shared stairwell prototype (local X = length 4.8m, Y = width 2.2m, entry opens toward +X)
    L, W = 4.6, 2.2
    rail_h = 1.05
    bm = bmesh.new()
    # Material slots: 0=portland_clean (stone coping kerb), 1=dark_iron (heritage railings & posts),
    #                 2=portland_dark (descending granite stair treads), 3=cast_iron_grate (deep stairwell shadow)
    # U-shaped Portland stone coping plinth (west back + north/south flanks)
    _bm_box(bm, L, 0.24, 0.24, 0.0, W * 0.5, 0.12, mat_idx=0)
    _bm_box(bm, L, 0.24, 0.24, 0.0, -W * 0.5, 0.12, mat_idx=0)
    _bm_box(bm, 0.24, W + 0.24, 0.24, -L * 0.5, 0.0, 0.12, mat_idx=0)

    # Dark cast-iron corner & intermediate stanchion posts + top/bottom horizontal rails
    for px in (-L * 0.5, -L * 0.16, L * 0.16, L * 0.5):
        for py in (-W * 0.5, W * 0.5):
            _bm_cyl(bm, 0.042, 0.036, rail_h, px, py, 0.24 + rail_h * 0.5, segs=8, mat_idx=1)
            _bm_cyl(bm, 0.055, 0.02, 0.09, px, py, 0.24 + rail_h + 0.045, segs=8, mat_idx=1)
    # Top & bottom horizontal bars along both long sides & west back
    for py in (-W * 0.5, W * 0.5):
        _bm_box(bm, L + 0.06, 0.055, 0.055, 0.0, py, 0.24 + rail_h - 0.03, mat_idx=1)
        _bm_box(bm, L + 0.06, 0.045, 0.045, 0.0, py, 0.34, mat_idx=1)
        # Vertical heritage iron balusters
        for bi in range(22):
            bx = -L * 0.48 + L * 0.96 * bi / 21.0
            _bm_cyl(bm, 0.012, 0.012, rail_h - 0.12, bx, py, 0.34 + (rail_h - 0.12) * 0.5, segs=6, mat_idx=1)
    # Back railing (west end)
    _bm_box(bm, 0.055, W + 0.06, 0.055, -L * 0.5, 0.0, 0.24 + rail_h - 0.03, mat_idx=1)
    _bm_box(bm, 0.045, W + 0.06, 0.045, -L * 0.5, 0.0, 0.34, mat_idx=1)
    for bi in range(10):
        by = -W * 0.46 + W * 0.92 * bi / 9.0
        _bm_cyl(bm, 0.012, 0.012, rail_h - 0.12, -L * 0.5, by, 0.34 + (rail_h - 0.12) * 0.5, segs=6, mat_idx=1)

    # Dark recessed stairwell void + descending granite stair treads visible near ground level
    _bm_box(bm, L - 0.32, W - 0.26, 0.05, -0.04, 0.0, 0.018, mat_idx=3)
    for si in range(7):
        sx = L * 0.36 - si * 0.38
        sz = 0.035 - si * 0.004  # crisp dark/stepped illusion right at stairwell mouth
        _bm_box(bm, 0.34, W - 0.32, 0.025, sx, 0.0, sz, mat_idx=2)
    # Central bronze handrail dividing entry steps
    _bm_box(bm, 1.8, 0.045, 0.045, L * 0.22, 0.0, 0.92, mat_idx=1)
    _bm_cyl(bm, 0.022, 0.022, 0.92, L * 0.48, 0.0, 0.46, segs=8, mat_idx=1)

    # Tall heritage Underground roundel sign post at entry corner (+L/2, +W/2)
    _bm_cyl(bm, 0.048, 0.042, 3.15, L * 0.5, W * 0.5, 1.575, segs=10, mat_idx=1)
    _bm_box(bm, 0.08, 0.72, 0.72, L * 0.5, W * 0.5, 3.05, mat_idx=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_BankStationEntrance")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.portland_clean)
    mesh.materials.append(mats.dark_iron)
    mesh.materials.append(mats.portland_dark)
    mesh.materials.append(mats.cast_iron_grate)

    # Grounded at real OSM Bank station exits (oriented cleanly parallel to adjacent facades, clear of camera!)
    # (name, x, y, rot_deg)
    entrances = [
        ("BankStation_Exit2_BoE", 4.8, 21.8, 204.0),       # SW corner of Bank of England (Threadneedle/Princes)
        ("BankStation_Exit1_Princes", -13.2, 16.8, 305.0), # 1 Princes St corner
        ("BankStation_Exit3_RoyalExch", 54.2, 27.6, 200.0),# Royal Exchange NW piazza
        ("BankStation_Exit5_Cornhill", 19.6, -5.2, 260.0), # Cornhill / Lombard St corner
        ("BankStation_Exit7_MansionH", -12.6, -19.8, 72.0),# SE of Mansion House
    ]
    obstacles: list[tuple[float, float, float]] = []
    for ename, ex, ey, rot_deg in entrances:
        rot_z = math.radians(rot_deg)
        obj = bpy.data.objects.new(ename, mesh)
        obj.location = (ex, ey, 0.0)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        link_obj(obj, coll)
        obstacles.append((ex, ey, 2.8))

        # Double-sided UV-mapped heritage BANK roundel plaque on the sign post
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        px = ex + (L * 0.5) * cr - (W * 0.5) * sr
        py = ey + (L * 0.5) * sr + (W * 0.5) * cr
        for side in (-1.0, 1.0):
            nx, ny = side * cr, side * sr
            add_uv_quad(
                f"{ename}_Sign_{'F' if side > 0 else 'B'}",
                width=0.66,
                height=0.66,
                loc=(px + nx * 0.048, py + ny * 0.048, 3.05),
                normal_xy=(nx, ny),
                material=mats.bank_station_sign,
                collection=coll,
            )

    return obstacles


def _build_bench_proto(mats: MaterialPalette) -> bpy.types.Mesh:
    """Refined 2300 City of London public bench: slatted warm oak/timber seat & backrest on carved stone plinths."""
    bm = bmesh.new()
    # Slots: 0=bench_timber, 1=portland_clean (end plinths), 2=bronze_satin (frame brackets)
    L = 2.15
    # Two sculptural Portland-stone end support plinths
    for sx in (-0.82, 0.82):
        _bm_box(bm, 0.24, 0.54, 0.42, sx, 0.0, 0.21, mat_idx=1)
        _bm_box(bm, 0.05, 0.05, 0.44, sx, 0.24, 0.62, rot_x=math.radians(-14.0), mat_idx=2)
    # 5 horizontal warm timber seat slats
    for i in range(5):
        sy = -0.20 + i * 0.10
        _bm_box(bm, L, 0.075, 0.042, 0.0, sy, 0.45, mat_idx=0)
    # 3 gently reclined timber backrest slats
    for i in range(3):
        sz = 0.61 + i * 0.105
        sy = 0.22 + i * 0.028
        _bm_box(bm, L, 0.036, 0.082, 0.0, sy, sz, rot_x=math.radians(-14.0), mat_idx=0)
    # Slim bronze armrests
    for sx in (-1.02, 0.0, 1.02):
        _bm_box(bm, 0.045, 0.46, 0.035, sx, -0.02, 0.62, mat_idx=2)
        _bm_box(bm, 0.04, 0.04, 0.19, sx, -0.22, 0.53, mat_idx=2)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_CityBench")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.bench_timber)
    mesh.materials.append(mats.portland_clean)
    mesh.materials.append(mats.bronze_satin)
    return mesh


def _build_bollard_proto(mats: MaterialPalette) -> bpy.types.Mesh:
    """City of London dark-iron security bollard with satin-bronze collar and domed cap."""
    bm = bmesh.new()
    _bm_cyl(bm, 0.115, 0.105, 0.10, 0.0, 0.0, 0.05, segs=12, mat_idx=0)
    _bm_cyl(bm, 0.095, 0.082, 0.72, 0.0, 0.0, 0.46, segs=12, mat_idx=0)
    _bm_cyl(bm, 0.088, 0.088, 0.055, 0.0, 0.0, 0.84, segs=12, mat_idx=1)
    _bm_cyl(bm, 0.084, 0.045, 0.065, 0.0, 0.0, 0.90, segs=12, mat_idx=0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_CityBollard")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.dark_iron)
    mesh.materials.append(mats.bronze_satin)
    return mesh


def _build_fountain_proto(mats: MaterialPalette) -> bpy.types.Mesh:
    """2300 climate-adapted City drinking fountain & bottle-filler monolith with bronze basin & misting cap."""
    bm = bmesh.new()
    # Slots: 0=portland_dark (carved stone column), 1=bronze_satin (basin, spout, misting ring), 2=puddle_water
    _bm_cyl(bm, 0.30, 0.26, 0.16, 0.0, 0.0, 0.08, segs=14, mat_idx=0)
    _bm_cyl(bm, 0.21, 0.19, 1.05, 0.0, 0.0, 0.68, segs=14, mat_idx=0)
    # Recessed bronze drinking basin cantilevered slightly forward (-Y)
    _bm_cyl(bm, 0.24, 0.26, 0.12, 0.0, -0.14, 0.94, segs=14, mat_idx=1)
    _bm_cyl(bm, 0.022, 0.018, 0.14, 0.0, -0.05, 1.04, segs=8, mat_idx=1)
    # Upper cooling misting ring collar
    _bm_cyl(bm, 0.20, 0.16, 0.14, 0.0, 0.0, 1.26, segs=14, mat_idx=1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_DrinkingFountain")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.portland_dark)
    mesh.materials.append(mats.bronze_satin)
    return mesh


def _build_bin_proto(mats: MaterialPalette) -> bpy.types.Mesh:
    """Understated dark-bronze/iron City of London dual-stream street litter bin."""
    bm = bmesh.new()
    _bm_cyl(bm, 0.24, 0.25, 0.86, 0.0, 0.0, 0.43, segs=14, mat_idx=0)
    _bm_cyl(bm, 0.265, 0.23, 0.16, 0.0, 0.0, 0.94, segs=14, mat_idx=1)
    # Recessed posting slot band
    _bm_box(bm, 0.34, 0.49, 0.11, 0.0, 0.0, 0.80, mat_idx=2)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_LitterBin")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.dark_iron)
    mesh.materials.append(mats.bronze_satin)
    mesh.materials.append(mats.cast_iron_grate)
    return mesh


def _build_cafe_set_proto(mats: MaterialPalette) -> bpy.types.Mesh:
    """Outdoor café bistro set: round marble/stone table + 2 slim dark-green metal chairs + ceramic cups."""
    bm = bmesh.new()
    # Slots: 0=cafe_table_top, 1=cafe_chair_metal, 2=cafe_ceramic, 3=bench_timber
    # Bistro table (height 0.74 m, diameter 0.74 m)
    _bm_cyl(bm, 0.22, 0.06, 0.06, 0.0, 0.0, 0.03, segs=12, mat_idx=1)
    _bm_cyl(bm, 0.032, 0.028, 0.70, 0.0, 0.0, 0.38, segs=10, mat_idx=1)
    _bm_cyl(bm, 0.38, 0.38, 0.032, 0.0, 0.0, 0.74, segs=18, mat_idx=0)
    # Two ceramic coffee cups + saucer on the tabletop
    _bm_cyl(bm, 0.055, 0.055, 0.012, 0.14, 0.08, 0.762, segs=10, mat_idx=2)
    _bm_cyl(bm, 0.036, 0.042, 0.075, 0.14, 0.08, 0.802, segs=10, mat_idx=2)
    _bm_cyl(bm, 0.032, 0.038, 0.085, -0.15, -0.09, 0.80, segs=10, mat_idx=2)

    # Two bent-metal & slatted-timber bistro chairs placed organically around the table
    for cx, cy, rot_z in ((-0.58, -0.06, 0.18), (0.56, 0.10, math.pi - 0.24)):
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        # 4 slim legs
        for lx, ly in ((-0.17, -0.17), (0.17, -0.17), (-0.17, 0.17), (0.17, 0.17)):
            wx = cx + lx * cr - ly * sr
            wy = cy + lx * sr + ly * cr
            _bm_cyl(bm, 0.014, 0.012, 0.45, wx, wy, 0.225, segs=6, mat_idx=1)
        # Seat
        _bm_box(bm, 0.40, 0.40, 0.03, cx, cy, 0.46, rot_z=rot_z, mat_idx=3)
        # Backrest uprights & curved bar (at local -X side of chair)
        for ly in (-0.16, 0.16):
            wx = cx - 0.19 * cr - ly * sr
            wy = cy - 0.19 * sr + ly * cr
            _bm_cyl(bm, 0.014, 0.012, 0.39, wx, wy, 0.655, segs=6, mat_idx=1)
        bx = cx - 0.20 * cr
        by = cy - 0.20 * sr
        _bm_box(bm, 0.03, 0.38, 0.15, bx, by, 0.77, rot_z=rot_z, mat_idx=3)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Proto_CafeTableSet")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats.cafe_table_top)
    mesh.materials.append(mats.cafe_chair_metal)
    mesh.materials.append(mats.cafe_ceramic)
    mesh.materials.append(mats.bench_timber)
    return mesh


def _build_small_details(mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """Add flush drainage grates, cast-iron inspection/manhole covers, Sheffield bike stands,
    and glossy spilt-water street puddles — the small urban imperfections that sell realism."""
    # 1. Slotted linear drainage grate prototype (0.24 m x 1.15 m)
    bm_g = bmesh.new()
    _bm_box(bm_g, 1.15, 0.26, 0.014, 0.0, 0.0, 0.007, mat_idx=0)
    for si in range(9):
        sx = -0.46 + si * 0.115
        _bm_box(bm_g, 0.065, 0.18, 0.018, sx, 0.0, 0.009, mat_idx=1)
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    grate_mesh = bpy.data.meshes.new("Proto_DrainGrate")
    bm_g.to_mesh(grate_mesh)
    bm_g.free()
    grate_mesh.materials.append(mats.cast_iron_grate)
    grate_mesh.materials.append(mats.dark_glass)

    # 2. Cast-iron inspection / manhole cover prototype (0.64 m x 0.64 m square + circular rim)
    bm_m = bmesh.new()
    _bm_box(bm_m, 0.68, 0.68, 0.014, 0.0, 0.0, 0.007, mat_idx=0)
    _bm_box(bm_m, 0.58, 0.58, 0.018, 0.0, 0.0, 0.009, mat_idx=1)
    for rx in (-0.20, 0.0, 0.20):
        _bm_box(bm_m, 0.03, 0.52, 0.022, rx, 0.0, 0.011, mat_idx=0)
    bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
    manhole_mesh = bpy.data.meshes.new("Proto_InspectionCover")
    bm_m.to_mesh(manhole_mesh)
    bm_m.free()
    manhole_mesh.materials.append(mats.cast_iron_grate)
    manhole_mesh.materials.append(mats.dark_iron)

    # 3. Sheffield inverted-U bicycle stand prototype
    bm_b = bmesh.new()
    for sx in (-0.36, 0.36):
        _bm_cyl(bm_b, 0.026, 0.026, 0.76, sx, 0.0, 0.38, segs=8, mat_idx=0)
    _bm_box(bm_b, 0.76, 0.052, 0.052, 0.0, 0.0, 0.75, mat_idx=0)
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    stand_mesh = bpy.data.meshes.new("Proto_BikeStand")
    bm_b.to_mesh(stand_mesh)
    bm_b.free()
    stand_mesh.materials.append(mats.dark_iron)

    # Place drainage grates along Bank junction shared-space edges & Mansion House St
    grate_locs = [
        (14.5, 18.2, 24.0), (22.0, 14.5, 16.0), (31.0, 9.2, -5.0),
        (5.2, 4.2, -18.0), (-5.8, 1.8, -12.0), (-19.2, 7.6, -8.0),
        (-31.5, 7.8, -8.0), (-44.5, 9.2, -12.0), (-60.5, 11.4, -15.0),
        (-28.0, 0.6, -6.0), (14.2, 2.2, -12.0),
    ]
    for i, (gx, gy, rdeg) in enumerate(grate_locs):
        obj = bpy.data.objects.new(f"DrainGrate_{i}", grate_mesh)
        obj.location = (gx, gy, 0.008)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)

    # Place inspection covers realistically across footways & carriageway transitions
    cover_locs = [
        (11.8, 16.2, 24.0), (6.5, 14.8, 22.0), (17.5, 11.4, 8.0),
        (26.5, 12.6, 4.0), (-1.2, 6.4, -14.0), (-12.5, 6.2, -10.0),
        (-22.8, 2.8, -8.0), (-34.2, 6.2, -8.0), (-47.5, 5.4, -12.0),
        (-62.0, 7.8, -15.0), (38.0, 8.8, 2.0),
    ]
    for i, (mx, my, rdeg) in enumerate(cover_locs):
        obj = bpy.data.objects.new(f"InspectionCover_{i}", manhole_mesh)
        obj.location = (mx, my, 0.008)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)

    # Place Sheffield bike racks (cluster of 4 hoops each) near Royal Exchange & 1 Princes St
    for gi, (bx, by, rdeg, count) in enumerate((
        (33.5, 22.8, 24.0, 4),
        (-25.5, 10.6, -8.0, 4),
        (35.0, -3.6, -8.0, 3),
    )):
        rad = math.radians(rdeg)
        tx, ty = math.cos(rad), math.sin(rad)
        for k in range(count):
            obj = bpy.data.objects.new(f"BikeStand_{gi}_{k}", stand_mesh)
            obj.location = (bx + tx * k * 0.95, by + ty * k * 0.95, 0.0)
            obj.rotation_euler = (0.0, 0.0, rad + math.pi * 0.5)
            link_obj(obj, coll)

    # Explicit shallow puddles of spilt water (soft radial feathered edges right near fountains & street dips!)
    puddle_specs = [
        # (x, y, rx, ry, rot_deg)
        (31.2, 19.0, 0.80, 0.58, 18.0),    # drinking fountain splash (Royal Exchange piazza)
        (-17.6, -5.0, 0.72, 0.52, -22.0),  # drinking fountain splash (Mansion House side, clear of Walbrook!)
        (-48.6, 11.7, 0.64, 0.48, 12.0),   # drinking fountain splash (Poultry mouth)
        (13.2, 17.5, 0.90, 0.58, 32.0),    # spilled water near Bank of England pavement
        (-28.4, 5.8, 0.95, 0.54, -10.0),   # shallow damp puddle on Mansion House St
        (-39.5, 7.8, 0.82, 0.50, 8.0),     # small spilt water puddle entering Poultry
    ]
    rng = random.Random(9001)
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
        obj_p.location = (px, py, 0.013)
        obj_p.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj_p, coll)


def build_street_furniture(
    mats: MaterialPalette,
) -> tuple[bpy.types.Collection, list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Build Poultry shade sails, Bank station entrances, catenary lights, benches, bollards,
    drinking fountains, outdoor café seating, and micro-details.

    Returns `(collection, obstacles, seating_spots)` where `seating_spots` are `(x, y, heading_rad)`
    for placing seated people naturally on benches and café chairs!
    """
    coll = get_collection("StreetFurniture")
    obstacles: list[tuple[float, float, float]] = []
    seating_spots: list[tuple[float, float, float]] = []

    # 1. High tensioned fabric shade sails across Poultry
    _build_poultry_shade_sails(mats, coll)

    # 2. Catenary street lighting across Bank junction approaches & Poultry
    _build_catenary_lighting(mats, coll)

    # 3. Bank station stairwell entrances grounded on real OSM exits
    obstacles.extend(_build_bank_station_entrances(mats, coll))

    # 4. Shared furniture prototypes
    bench_mesh = _build_bench_proto(mats)
    bollard_mesh = _build_bollard_proto(mats)
    fountain_mesh = _build_fountain_proto(mats)
    bin_mesh = _build_bin_proto(mats)
    cafe_mesh = _build_cafe_set_proto(mats)

    # 5. Public benches (facing open piazzas, Royal Exchange, Walbrook rill, and Poultry!)
    # Local bench faces -Y (sitters face -Y, matching humans.py's -Y forward!)
    # (x, y, rot_deg)
    bench_locs = [
        (26.5, 22.8, 24.0),    # Threadneedle St facing Royal Exchange / Bank junction
        (33.2, 26.0, 24.0),    # Threadneedle St under plane canopy
        (46.2, 27.2, 20.0),    # Royal Exchange north piazza
        (46.8, 11.2, 172.0),   # Royal Exchange south piazza facing Wellington / piazza
        (28.5, -1.8, 174.0),   # Cornhill corner rain garden
        (-13.8, -6.2, 158.0),  # Beside Walbrook rill & Mansion House
        (-39.5, -1.8, 175.0),  # West Walbrook rill facing Mansion House St
        (-28.5, 10.6, -7.0),   # Mansion House St north flank (facing south across street)
        (-42.5, 11.8, -8.0),   # Entering Poultry (north flank)
        (-65.5, 3.2, 165.0),   # Queen Victoria St / No 1 Poultry plaza
    ]
    for bi, (bx, by, rdeg) in enumerate(bench_locs):
        rot_z = math.radians(rdeg)
        obj = bpy.data.objects.new(f"CityBench_{bi}", bench_mesh)
        obj.location = (bx, by, 0.0)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        link_obj(obj, coll)
        obstacles.append((bx, by, 1.35))
        # Record seat anchor slightly left/right of bench center (sitter faces bench -Y -> heading = rot_z)
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        seat_off = 0.48 if bi % 2 == 0 else -0.45
        seating_spots.append((bx + seat_off * cr, by + seat_off * sr, rot_z))

    # 6. Drinking fountains with cooling misting rings (cleanly clear of Walbrook coping!)
    fountain_locs = [
        (31.5, 19.5, 180.0),   # Royal Exchange piazza
        (-17.8, -5.4, 158.0),  # Mansion House side, cleanly south of Walbrook coping
        (-49.0, 12.2, -10.0),  # Poultry mouth
    ]
    for fi, (fx, fy, rdeg) in enumerate(fountain_locs):
        obj = bpy.data.objects.new(f"DrinkingFountain_{fi}", fountain_mesh)
        obj.location = (fx, fy, 0.0)
        obj.rotation_euler = (0.0, 0.0, math.radians(rdeg))
        link_obj(obj, coll)
        obstacles.append((fx, fy, 0.7))

    # 7. Litter / recycling bins paired cleanly beside benches & station entrances
    bin_locs = [
        (28.4, 23.6), (48.0, 27.8), (44.8, 11.2), (26.2, -2.0),
        (-11.8, -6.8), (-37.5, -1.6), (-30.6, 10.8), (-44.6, 12.0),
        (14.0, 24.4), (-16.2, 14.5),
    ]
    for i, (lx, ly) in enumerate(bin_locs):
        obj = bpy.data.objects.new(f"LitterBin_{i}", bin_mesh)
        obj.location = (lx, ly, 0.0)
        link_obj(obj, coll)
        obstacles.append((lx, ly, 0.55))

    # 8. City bollards defining shared-space boundaries & heritage frontages
    bollard_runs = [
        # Along Royal Exchange west plaza edge (flanking Wellington)
        ((30.2, 17.8), (30.6, 10.2), 5),
        # Along Bank of England Threadneedle St edge
        ((12.5, 22.6), (20.8, 26.2), 5),
        # Along 1 Princes St south footway edge
        ((-20.2, 9.6), (-26.5, 9.8), 4),
        # Along Cornhill south footway
        ((30.5, -3.4), (42.0, -4.8), 6),
        # Along Mansion House east flank near Walbrook (cleanly clear of central footbridge!)
        ((-14.6, -5.8), (-19.6, -4.4), 3),
        # Along Poultry mouth south corner
        ((-59.5, 1.5), (-65.0, 3.2), 4),
    ]
    b_idx = 0
    for p0, p1, count in bollard_runs:
        for k in range(count):
            f = k / max(1, count - 1)
            bx = p0[0] + (p1[0] - p0[0]) * f
            by = p0[1] + (p1[1] - p0[1]) * f
            obj = bpy.data.objects.new(f"CityBollard_{b_idx}", bollard_mesh)
            obj.location = (bx, by, 0.0)
            link_obj(obj, coll)
            b_idx += 1

    # 9. Outdoor café seating tucked outside active ground-floor shopfronts & awnings!
    # (x, y, rot_deg)
    cafe_locs = [
        # Outside 1 Princes St & Midland Bank (north side of Mansion House St / Poultry mouth!)
        (-24.2, 11.1, -6.0),
        (-38.6, 12.6, -7.0),
        (-46.8, 13.4, -8.0),
        (-60.2, 14.8, -14.0),
        (-65.5, 16.2, -15.0),
        # Outside Cornhill south cafés (visible on the right in still_royal_exchange!)
        (33.8, -3.5, 173.0),
        (37.6, -4.0, 173.0),
        (43.2, -4.8, 173.0),
        (48.8, -5.6, 173.0),
        (54.2, -6.4, 173.0),
        # Outside No 1 Poultry ground-floor arcade
        (-82.5, 9.6, 165.0),
        (-87.2, 11.0, 165.0),
    ]
    for ci, (cx, cy, rdeg) in enumerate(cafe_locs):
        rot_z = math.radians(rdeg)
        obj = bpy.data.objects.new(f"CafeSet_{ci}", cafe_mesh)
        obj.location = (cx, cy, 0.0)
        obj.rotation_euler = (0.0, 0.0, rot_z)
        link_obj(obj, coll)
        obstacles.append((cx, cy, 1.15))
        # Record one chair spot per café set for seated patrons!
        cr, sr = math.cos(rot_z), math.sin(rot_z)
        # Chair 0 in proto sits at (-0.58, -0.06) facing +X (toward table center)
        ch_x = cx - 0.58 * cr + 0.06 * sr
        ch_y = cy - 0.58 * sr - 0.06 * cr
        # Person facing -Y rotated by heading -> faces +X when heading = +pi/2
        seating_spots.append((ch_x, ch_y, rot_z + math.pi * 0.5))

    # 10. Small realism details: drainage grates, inspection covers, bike stands & puddles
    _build_small_details(mats, coll)

    print(
        f"Built Poultry shade sails, catenary lighting, 5 Bank station entrances, "
        f"{len(bench_locs)} benches, {b_idx} bollards, {len(fountain_locs)} fountains, and {len(cafe_locs)} cafe sets",
        flush=True,
    )
    return coll, obstacles, seating_spots
