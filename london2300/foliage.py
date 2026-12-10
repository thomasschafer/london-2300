"""Urban forest & 2300 climate-adapted planting: big, mature centuries-old London planes
(Platanus x acerifolia), Mediterranean species (holm oak, Italian stone pine, olive),
rain gardens, ornamental grasses, and fallen leaf scatter.

Uses 5 rich instanced botanical mesh prototypes (tens of thousands of realistically sized
opaque 3D leaves grouped into layered foliage pads with natural wind-gaps) so Cycles GPU
renders dense mature silhouettes and crisp dappled morning shade at low VRAM and frame cost.
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector
from shapely.geometry import LineString

from .materials import MaterialPalette
from .scene_utils import add_box, get_collection, link_obj


def _bm_add_branch_tube(
    bm: bmesh.types.BMesh,
    pts: list[tuple[Vector, float]],
    segs: int,
    mat_idx: int,
) -> None:
    """Sweep a tapered multi-segment botanical branch tube along `pts = [(pos, radius), ...]`."""
    if len(pts) < 2:
        return
    rings = []
    prev_x = Vector((1.0, 0.0, 0.0))
    for i, (pos, rad) in enumerate(pts):
        if i == 0:
            tangent = (pts[1][0] - pts[0][0]).normalized()
        elif i == len(pts) - 1:
            tangent = (pts[-1][0] - pts[-2][0]).normalized()
        else:
            tangent = (pts[i + 1][0] - pts[i - 1][0]).normalized()
        if tangent.length < 1e-5:
            tangent = Vector((0.0, 0.0, 1.0))
        x_ax = prev_x - tangent * prev_x.dot(tangent)
        if x_ax.length < 1e-4:
            ref = Vector((1.0, 0.0, 0.0)) if abs(tangent.x) < 0.85 else Vector((0.0, 1.0, 0.0))
            x_ax = ref.cross(tangent)
        x_ax.normalize()
        y_ax = tangent.cross(x_ax).normalized()
        prev_x = x_ax

        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            flute = 1.0 + (0.10 * math.sin(ang * 5.0) if i == 0 and rad > 0.25 else 0.0)
            v = bm.verts.new(pos + (x_ax * math.cos(ang) + y_ax * math.sin(ang)) * (rad * flute))
            ring.append(v)
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.material_index = mat_idx
                f.smooth = True
            except ValueError:
                pass
    try:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx
    except ValueError:
        pass


def _bm_add_leaf_pad(
    bm: bmesh.types.BMesh,
    center: Vector,
    radius: float,
    n_leaves: int,
    leaf_w: float,
    leaf_l: float,
    rng: random.Random,
    mat_idx: int,
    flatness: float = 0.65,
    shell_bias: float = 0.50,
) -> None:
    """Populate a dense, natural botanical foliage pad of `n_leaves` realistically sized 3D leaves.
    Leaves are 4-vertex cupped quads (1 face each -> tiny memory) distributed with slight outer-shell
    clustering so dense crowns stay crisp while sunlight dapples cleanly through inter-bough gaps."""
    cx, cy, cz = center.x, center.y, center.z
    two_pi = 2.0 * math.pi
    for _ in range(n_leaves):
        theta = rng.random() * two_pi
        u = rng.uniform(-1.0, 1.0)
        # Cluster slightly toward outer twig surface for natural leafy pad density
        r_shell = radius * (shell_bias + (1.0 - shell_bias) * (rng.random() ** 0.48))
        s = math.sqrt(max(0.0, 1.0 - u * u))
        ct, st = math.cos(theta), math.sin(theta)
        px = cx + r_shell * s * ct
        py = cy + r_shell * s * st
        pz = cz + r_shell * u * flatness

        # Fast inline Euler orientation (outward + slightly drooping sun-catching leaf attitude)
        yaw = theta + rng.uniform(-1.15, 1.15)
        pitch = rng.uniform(-0.62, 0.52)
        roll = rng.uniform(-0.75, 0.75)
        cyw, syw = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        # Basis vectors of Rz(yaw) @ Ry(pitch) @ Rx(roll)
        # X_axis (along leaf length): (cyw*cp, syw*cp, -sp)
        xx, xy, xz = cyw * cp, syw * cp, -sp
        # Y_axis (across leaf width): (cyw*sp*sr - syw*cr, syw*sp*sr + cyw*cr, cp*sr)
        yx = cyw * sp * sr - syw * cr
        yy = syw * sp * sr + cyw * cr
        yz = cp * sr
        # Z_axis (cup normal): (cyw*sp*cr + syw*sr, syw*sp*cr - cyw*sr, cp*cr)
        zx = cyw * sp * cr + syw * sr
        zy = syw * sp * cr - cyw * sr
        zz = cp * cr

        lw = leaf_w * rng.uniform(0.75, 1.25)
        ll = leaf_l * rng.uniform(0.75, 1.25)
        hlw = lw * 0.5
        mid_l = ll * 0.44
        cup = ll * 0.11

        v0 = bm.verts.new((px, py, pz))
        v1 = bm.verts.new((px + xx * mid_l - yx * hlw + zx * cup, py + xy * mid_l - yy * hlw + zy * cup, pz + xz * mid_l - yz * hlw + zz * cup))
        v2 = bm.verts.new((px + xx * ll - zx * cup * 0.5, py + xy * ll - zy * cup * 0.5, pz + xz * ll - zz * cup * 0.5))
        v3 = bm.verts.new((px + xx * mid_l + yx * hlw + zx * cup, py + xy * mid_l + yy * hlw + zy * cup, pz + xz * mid_l + yz * hlw + zz * cup))
        try:
            f = bm.faces.new((v0, v1, v2, v3))
            f.material_index = mat_idx
            f.smooth = True
        except ValueError:
            pass


def _build_london_plane_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Build a grand, mature, centuries-old London plane tree (17.5-19 m tall, 14 m wide canopy,
    massive buttressed mottled trunk, 3-level bough/limb/twig skeleton, ~25,000 realistic 12 cm leaves
    clustered in layered pads that cast authentic dappled summer shade)."""
    rng = random.Random(seed)
    bm = bmesh.new()

    trunk_r = height * 0.036   # ~0.64-0.70 m radius -> true centuries-old London plane bole!
    fork_z = height * 0.28     # ~4.9-5.3 m high clear pedestrian headroom under spreading limbs

    lean_x = rng.uniform(-0.28, 0.28)
    lean_y = rng.uniform(-0.28, 0.28)
    trunk_pts = [
        (Vector((0.0, 0.0, -0.20)), trunk_r * 1.32),
        (Vector((lean_x * 0.25, lean_y * 0.25, fork_z * 0.36)), trunk_r * 0.96),
        (Vector((lean_x * 0.65, lean_y * 0.65, fork_z * 0.74)), trunk_r * 0.85),
        (Vector((lean_x, lean_y, fork_z)), trunk_r * 0.74),
        (Vector((lean_x * 1.05, lean_y * 1.05, fork_z + 0.85)), trunk_r * 0.52),
    ]
    _bm_add_branch_tube(bm, trunk_pts, segs=12, mat_idx=0)
    fork_top = trunk_pts[-2][0]

    # 9 primary boughs (2 ascending central crown leaders + 7 wide spreading lateral boughs)
    # Build tight, overlapping leafy sub-clouds along outer & mid-crown twigs so the canopy reads
    # as dense, lush billowing foliage pads with crisp dappled light gaps between boughs (never sparse stipple!).
    n_boughs = 9
    pads: list[tuple[Vector, float, int]] = []
    for bi in range(n_boughs):
        if bi < 2:
            az = bi * math.pi + rng.uniform(-0.6, 0.6)
            elev = rng.uniform(1.10, 1.32)
            blen = height * (0.58 if bi == 0 else 0.52)
            brad = trunk_r * (0.46 if bi == 0 else 0.40)
        else:
            az = (bi - 2) * (2.0 * math.pi / (n_boughs - 2)) + rng.uniform(-0.22, 0.22)
            elev = rng.uniform(0.36, 0.94)
            blen = crown_r * rng.uniform(0.84, 1.14)
            brad = trunk_r * rng.uniform(0.34, 0.46)

        dir_v = Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)))
        p0 = fork_top + Vector((0.0, 0.0, rng.uniform(-0.15, 0.55)))
        p1 = p0 + dir_v * (blen * 0.40) + Vector((rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), 0.35))
        p2 = p0 + dir_v * (blen * 0.75) + Vector((rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45), 0.25))
        p3 = p0 + dir_v * blen + Vector((rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45), -0.05))
        _bm_add_branch_tube(bm, [(p0, brad), (p1, brad * 0.72), (p2, brad * 0.46), (p3, brad * 0.18)], segs=7, mat_idx=0)

        # Dense layered foliage pads crowning the main bough (multiple tight overlapping sub-clouds)
        for sub_off, sub_r, sub_cnt in (
            (Vector((0.0, 0.0, 0.35)), 1.45, 920),
            (Vector((0.85, 0.45, 0.10)), 1.15, 620),
            (Vector((-0.75, -0.50, 0.15)), 1.15, 620),
        ):
            pads.append((p3 + sub_off, sub_r, sub_cnt))
        pads.append((p2.lerp(p3, 0.45) + Vector((0.0, 0.0, 0.30)), 1.35, 720))

        # 4 secondary limbs per bough -> dense billowing leafy pads
        for si in range(4):
            anchor = p1.lerp(p3, (si + 0.30) / 4.0)
            s_az = az + rng.uniform(-1.15, 1.15)
            s_el = rng.uniform(0.10, 0.85)
            s_len = blen * rng.uniform(0.32, 0.52)
            s_dir = Vector((math.cos(s_az) * math.cos(s_el), math.sin(s_az) * math.cos(s_el), math.sin(s_el)))
            sp1 = anchor + s_dir * (s_len * 0.55) + Vector((0.0, 0.0, 0.20))
            sp2 = anchor + s_dir * s_len
            _bm_add_branch_tube(bm, [(anchor, brad * 0.30), (sp1, brad * 0.17), (sp2, brad * 0.07)], segs=5, mat_idx=0)
            pads.append((sp2 + Vector((0.0, 0.0, 0.20)), rng.uniform(1.15, 1.45), 760))
            pads.append((sp1.lerp(sp2, 0.45) + Vector((0.0, 0.0, 0.25)), rng.uniform(1.05, 1.30), 540))

    # Populate ~68,000 realistically sized (15x16 cm) mature London plane leaves in tight overlapping pads!
    for center, rad, count in pads:
        _bm_add_leaf_pad(
            bm,
            center=center,
            radius=rad,
            n_leaves=count,
            leaf_w=0.145,
            leaf_l=0.160,
            rng=rng,
            mat_idx=1,
            flatness=0.62,
            shell_bias=0.32,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


def _build_stone_pine_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Build a mature Italian stone pine (Pinus pinea): tall curved fissured trunk supporting a dense,
    layered Mediterranean umbrella crown of ~15,000 fine needle-tuft clusters."""
    rng = random.Random(seed)
    bm = bmesh.new()

    trunk_r = height * 0.030
    fork_z = height * 0.55
    curve_x = rng.uniform(-0.42, 0.42)
    curve_y = rng.uniform(-0.42, 0.42)
    trunk_pts = [
        (Vector((0.0, 0.0, -0.15)), trunk_r * 1.25),
        (Vector((curve_x * 0.35, curve_y * 0.35, fork_z * 0.40)), trunk_r * 0.92),
        (Vector((curve_x * 0.80, curve_y * 0.80, fork_z * 0.78)), trunk_r * 0.78),
        (Vector((curve_x, curve_y, fork_z)), trunk_r * 0.66),
        (Vector((curve_x * 1.04, curve_y * 1.04, fork_z + 0.55)), trunk_r * 0.46),
    ]
    _bm_add_branch_tube(bm, trunk_pts, segs=10, mat_idx=0)
    top = trunk_pts[-2][0]

    n_limbs = 10
    for i in range(n_limbs):
        az = i * (2.0 * math.pi / n_limbs) + rng.uniform(-0.20, 0.20)
        reach = crown_r * (0.50 if i % 3 == 0 else rng.uniform(0.80, 1.08))
        dz_top = height - fork_z + rng.uniform(-0.45, 0.45)
        p1 = top + Vector((math.cos(az) * reach * 0.48, math.sin(az) * reach * 0.48, dz_top * 0.62))
        p2 = top + Vector((math.cos(az) * reach, math.sin(az) * reach, dz_top * 0.88))
        _bm_add_branch_tube(bm, [(top, trunk_r * 0.34), (p1, trunk_r * 0.20), (p2, trunk_r * 0.09)], segs=6, mat_idx=0)

        for t_sub, cnt in ((0.55, 820), (0.85, 1050), (1.0, 1150)):
            cp = p1.lerp(p2, t_sub) + Vector((0.0, 0.0, 0.35))
            _bm_add_leaf_pad(
                bm,
                center=cp,
                radius=crown_r * 0.32,
                n_leaves=cnt,
                leaf_w=0.095,
                leaf_l=0.175,
                rng=rng,
                mat_idx=1,
                flatness=0.38,
                shell_bias=0.35,
            )

    _bm_add_leaf_pad(
        bm,
        center=top + Vector((0.0, 0.0, height - fork_z + 0.15)),
        radius=crown_r * 0.48,
        n_leaves=2200,
        leaf_w=0.10,
        leaf_l=0.18,
        rng=rng,
        mat_idx=1,
        flatness=0.36,
        shell_bias=0.32,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


def _build_holm_oak_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Build a mature Mediterranean holm oak (Quercus ilex): sturdy dark-barked trunk and dense,
    billowing evergreen crown of ~16,000 realistic 7-10 cm leaves."""
    rng = random.Random(seed)
    bm = bmesh.new()
    trunk_r = height * 0.038
    fork_z = height * 0.30
    trunk_pts = [
        (Vector((0.0, 0.0, -0.15)), trunk_r * 1.25),
        (Vector((0.06, -0.05, fork_z * 0.55)), trunk_r * 0.90),
        (Vector((0.10, -0.06, fork_z)), trunk_r * 0.76),
        (Vector((0.12, -0.06, fork_z + 0.50)), trunk_r * 0.52),
    ]
    _bm_add_branch_tube(bm, trunk_pts, segs=10, mat_idx=0)
    top = trunk_pts[-2][0]

    for i in range(10):
        az = i * (2.0 * math.pi / 10.0) + rng.uniform(-0.22, 0.22)
        el = rng.uniform(0.36, 1.18)
        blen = crown_r * rng.uniform(0.72, 1.04)
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        p1 = top + d * (blen * 0.52)
        p2 = top + d * blen
        _bm_add_branch_tube(bm, [(top, trunk_r * 0.38), (p1, trunk_r * 0.22), (p2, trunk_r * 0.10)], segs=6, mat_idx=0)
        for cp, rad, cnt in ((p2, 1.25, 1650), (p1.lerp(p2, 0.45), 1.15, 1150)):
            _bm_add_leaf_pad(
                bm,
                center=cp,
                radius=rad,
                n_leaves=cnt,
                leaf_w=0.095,
                leaf_l=0.130,
                rng=rng,
                mat_idx=1,
                flatness=0.72,
                shell_bias=0.32,
            )

    _bm_add_leaf_pad(
        bm,
        center=top + Vector((0.0, 0.0, crown_r * 0.72)),
        radius=crown_r * 0.54,
        n_leaves=2800,
        leaf_w=0.095,
        leaf_l=0.130,
        rng=rng,
        mat_idx=1,
        flatness=0.72,
        shell_bias=0.30,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


def _build_olive_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Build a gnarled multi-stem Mediterranean olive tree (Olea europaea) with a full, fine-textured
    silvery-sage crown of ~10,500 narrow 4x10 cm olive leaves."""
    rng = random.Random(seed)
    bm = bmesh.new()
    base_r = 0.24
    bole_top = Vector((0.0, 0.0, height * 0.26))
    _bm_add_branch_tube(
        bm,
        [
            (Vector((0.0, 0.0, -0.10)), base_r * 1.38),
            (Vector((0.06, 0.04, height * 0.13)), base_r),
            (bole_top, base_r * 0.82),
            (bole_top + Vector((0.0, 0.0, 0.25)), base_r * 0.56),
        ],
        segs=9,
        mat_idx=0,
    )
    for si in range(6):
        az = si * (2.0 * math.pi / 6.0) + rng.uniform(-0.28, 0.28)
        el = rng.uniform(0.52, 1.12)
        slen = crown_r * rng.uniform(0.80, 1.12)
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        p1 = bole_top + d * (slen * 0.52) + Vector((rng.uniform(-0.14, 0.14), rng.uniform(-0.14, 0.14), 0.15))
        p2 = bole_top + d * slen
        _bm_add_branch_tube(bm, [(bole_top, base_r * 0.44), (p1, base_r * 0.26), (p2, base_r * 0.11)], segs=6, mat_idx=0)
        _bm_add_leaf_pad(bm, center=p2, radius=1.02, n_leaves=1750, leaf_w=0.060, leaf_l=0.130, rng=rng, mat_idx=1, flatness=0.66, shell_bias=0.34)
        _bm_add_leaf_pad(bm, center=p1.lerp(p2, 0.48) + Vector((0.0, 0.0, 0.22)), radius=0.88, n_leaves=1150, leaf_w=0.058, leaf_l=0.125, rng=rng, mat_idx=1, flatness=0.66, shell_bias=0.32)

    _bm_add_leaf_pad(bm, center=bole_top + Vector((0.0, 0.0, crown_r * 0.78)), radius=1.02, n_leaves=1650, leaf_w=0.060, leaf_l=0.130, rng=rng, mat_idx=1, flatness=0.64, shell_bias=0.30)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


def _build_grass_tuft_mesh(
    name: str,
    seed: int,
    radius: float,
    height: float,
    leaf_mat: bpy.types.Material,
    accent_mat: bpy.types.Material | None = None,
) -> bpy.types.Mesh:
    """Build an instanced ornamental rain-garden grass / sedge / rosemary clump with arching 3D blades."""
    rng = random.Random(seed)
    bm = bmesh.new()
    n_blades = 32
    for i in range(n_blades):
        az = rng.uniform(0.0, 2.0 * math.pi)
        r0 = rng.uniform(0.0, radius * 0.35)
        bh = height * rng.uniform(0.60, 1.15)
        arch = radius * rng.uniform(0.55, 1.10)
        bw = 0.025 * rng.uniform(0.8, 1.3)
        ca, sa = math.cos(az), math.sin(az)
        rx, ry = -sa * bw, ca * bw

        base = Vector((ca * r0, sa * r0, 0.0))
        mid = Vector((ca * (r0 + arch * 0.45), sa * (r0 + arch * 0.45), bh * 0.62))
        tip = Vector((ca * (r0 + arch), sa * (r0 + arch), bh * 0.82))

        v0 = bm.verts.new(base - Vector((rx, ry, 0.0)))
        v1 = bm.verts.new(base + Vector((rx, ry, 0.0)))
        v2 = bm.verts.new(mid + Vector((rx * 0.7, ry * 0.7, 0.0)))
        v3 = bm.verts.new(mid - Vector((rx * 0.7, ry * 0.7, 0.0)))
        vt = bm.verts.new(tip)
        mi = 1 if (accent_mat is not None and i % 4 == 0) else 0
        try:
            f1 = bm.faces.new((v0, v1, v2, v3))
            f2 = bm.faces.new((v3, v2, vt))
            f1.material_index = mi
            f2.material_index = mi
            f1.smooth = True
            f2.smooth = True
        except ValueError:
            pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(leaf_mat)
    if accent_mat is not None:
        mesh.materials.append(accent_mat)
    return mesh


def _add_planting_bed(
    name: str,
    cx: float,
    cy: float,
    length: float,
    width: float,
    rot_z: float,
    mats: MaterialPalette,
    grass_meshes: list[bpy.types.Mesh],
    coll: bpy.types.Collection,
    rng: random.Random,
    curb_h: float = 0.24,
) -> None:
    """Build a dressed Portland/granite planting bed or rain garden with recessed soil mulch,
    stormwater kerb notches, and dense instanced perennial grass/herb tufts."""
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    wall_t = 0.22
    add_box(f"{name}_KerbN", (length, wall_t, curb_h), (cx - sr * (width * 0.5 - wall_t * 0.5), cy + cr * (width * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbS", (length, wall_t, curb_h), (cx + sr * (width * 0.5 - wall_t * 0.5), cy - cr * (width * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbW", (wall_t, width - wall_t * 1.8, curb_h), (cx - cr * (length * 0.5 - wall_t * 0.5), cy - sr * (length * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbE", (wall_t, width - wall_t * 1.8, curb_h), (cx + cr * (length * 0.5 - wall_t * 0.5), cy + sr * (length * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)

    soil_z = curb_h - 0.06
    add_box(f"{name}_Soil", (length - wall_t * 1.9, width - wall_t * 1.9, soil_z), (cx, cy, soil_z * 0.5), mats.soil_mulch, rot_z=rot_z, collection=coll)

    nx = max(2, int(round((length - 0.6) / 0.72)))
    ny = max(1, int(round((width - 0.5) / 0.68)))
    for ix in range(nx):
        for iy in range(ny):
            lx = -0.5 * (length - 0.75) + (length - 0.75) * (ix + 0.5) / nx + rng.uniform(-0.18, 0.18)
            ly = -0.5 * (width - 0.65) + (width - 0.65) * (iy + 0.5) / ny + rng.uniform(-0.15, 0.15)
            if math.hypot(lx, ly) < 0.52:
                continue
            wx = cx + lx * cr - ly * sr
            wy = cy + lx * sr + ly * cr
            gmesh = rng.choice(grass_meshes)
            gobj = bpy.data.objects.new(f"{name}_Tuft_{ix}_{iy}", gmesh)
            gobj.location = (wx, wy, soil_z - 0.02)
            gobj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
            sc = rng.uniform(0.75, 1.28)
            gobj.scale = (sc, sc, rng.uniform(0.75, 1.25))
            link_obj(gobj, coll)


def _add_fallen_leaves(
    spots: list[tuple[float, float]],
    mats: MaterialPalette,
    coll: bpy.types.Collection,
    rng: random.Random,
) -> None:
    """Scatter tiny clusters of dry fallen plane leaves in kerb corners and around tree pits."""
    bm = bmesh.new()
    for sx, sy in spots:
        for _ in range(16):
            lx = sx + rng.uniform(-1.8, 1.8)
            ly = sy + rng.uniform(-1.8, 1.8)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            sz = rng.uniform(0.055, 0.095)
            ca, sa = math.cos(ang), math.sin(ang)
            pts = [
                (lx, ly, 0.013),
                (lx + ca * sz - sa * sz * 0.5, ly + sa * sz + ca * sz * 0.5, 0.017),
                (lx + ca * sz * 1.4, ly + sa * sz * 1.4, 0.014),
                (lx + ca * sz + sa * sz * 0.5, ly + sa * sz - ca * sz * 0.5, 0.017),
            ]
            verts = [bm.verts.new(p) for p in pts]
            try:
                bm.faces.new(verts)
            except ValueError:
                pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("FallenPlaneLeaves")
    bm.to_mesh(mesh)
    bm.free()
    m = bpy.data.materials.new("dry_fallen_leaves")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.26, 0.19, 0.09, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    mesh.materials.append(m)
    obj = bpy.data.objects.new("FallenPlaneLeaves", mesh)
    link_obj(obj, coll)


def build_foliage(
    mats: MaterialPalette,
    walbrook_line: LineString | None = None,
    clip: str = "A",
) -> tuple[bpy.types.Collection, list[tuple[float, float, float]]]:
    """Build mature centuries-old London planes & Mediterranean trees in rain gardens and planting beds.
    Scoped to `clip` ('A', 'B', or 'C') using the same 5 rich instanced prototypes."""
    coll = get_collection("UrbanForest")
    clip_u = clip.upper()
    rng = random.Random(23003 if clip_u == "A" else (23011 if clip_u == "B" else 23017))
    obstacles: list[tuple[float, float, float]] = []

    # 1. Rich instanced botanical prototypes (realistic leaf scale & dense mature crowns)
    proto_plane_a = _build_london_plane_mesh("Proto_LondonPlane_A", 101, height=17.5, crown_r=6.8, bark_mat=mats.bark_london_plane, leaf_mat=mats.leaf_london_plane)
    proto_plane_b = _build_london_plane_mesh("Proto_LondonPlane_B", 202, height=19.0, crown_r=7.4, bark_mat=mats.bark_london_plane, leaf_mat=mats.leaf_london_plane)
    proto_pine = _build_stone_pine_mesh("Proto_StonePine", 303, height=10.8, crown_r=4.8, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_stone_pine)
    proto_holm = _build_holm_oak_mesh("Proto_HolmOak", 404, height=9.0, crown_r=4.0, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_holm_oak)
    proto_olive = _build_olive_mesh("Proto_Olive", 505, height=5.2, crown_r=2.7, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_olive)

    lav_mat = bpy.data.materials.new("lavender_accent")
    lav_mat.use_nodes = True
    lav_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.24, 0.20, 0.36, 1.0)
    lav_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.72

    grass_meshes = [
        _build_grass_tuft_mesh("Proto_Sedge_A", 601, radius=0.52, height=0.58, leaf_mat=mats.leaf_rain_garden),
        _build_grass_tuft_mesh("Proto_Sedge_B", 602, radius=0.45, height=0.46, leaf_mat=mats.leaf_olive, accent_mat=lav_mat),
        _build_grass_tuft_mesh("Proto_Sedge_C", 603, radius=0.58, height=0.68, leaf_mat=mats.leaf_rain_garden),
    ]

    if clip_u == "A":
        beds = [
            ("RainGarden_Threadneedle_W", 23.5, 25.0, 5.4, 2.4, 24.5, 0.24),
            ("RainGarden_Threadneedle_E", 48.0, 35.8, 5.8, 2.4, 24.5, 0.24),
            ("RainGarden_Cornhill_W", 23.0, -2.5, 5.8, 2.4, -8.0, 0.26),
            ("RainGarden_Cornhill_E", 51.5, 8.2, 4.6, 2.1, -6.0, 0.24),
            ("RainGarden_Walbrook_E", -9.5, -8.0, 5.4, 2.1, -22.0, 0.20),
            ("RainGarden_Walbrook_W", -45.5, -2.8, 5.6, 2.2, 12.0, 0.20),
            ("RainGarden_Princes_E", -17.5, 11.2, 4.2, 1.8, -10.0, 0.22),
            ("RainGarden_Princes_W", -34.5, 11.4, 5.2, 2.0, -7.0, 0.22),
            ("RainGarden_PoultryMouth_N", -54.0, 12.6, 4.4, 1.9, -14.0, 0.22),
            ("RainGarden_QueenVic_S", -66.5, -0.5, 5.6, 2.4, -18.0, 0.24),
            ("RainGarden_Poultry_MidN", -84.0, 19.2, 4.2, 1.7, -15.0, 0.22),
            ("RainGarden_Poultry_FarN", -104.5, 24.6, 4.4, 1.7, -15.0, 0.22),
        ]
        trees = [
            ("Tree_LondonPlane_Threadneedle_W", proto_plane_a, 24.2, 25.2, 0.96, 15.0),
            ("Tree_LondonPlane_Threadneedle_E", proto_plane_b, 48.4, 36.0, 1.02, 112.0),
            ("Tree_LondonPlane_PrincesNorth", proto_plane_a, -10.5, 28.5, 1.00, 210.0),
            ("Tree_LondonPlane_QueenVic", proto_plane_b, -66.8, -0.4, 0.95, 48.0),
            ("Tree_LondonPlane_LombardS", proto_plane_a, 14.5, -24.5, 0.98, 165.0),
            ("Tree_LondonPlane_CornhillFar", proto_plane_b, 69.5, -4.2, 0.94, 290.0),
            ("Tree_StonePine_CornhillCorner", proto_pine, 23.2, -2.5, 1.00, 25.0),
            ("Tree_StonePine_WalbrookSE", proto_pine, 4.5, -14.8, 0.94, 140.0),
            ("Tree_StonePine_PoultryMouth", proto_pine, -54.2, 12.7, 0.90, 68.0),
            ("Tree_StonePine_PoultryFar", proto_pine, -104.5, 24.6, 0.95, 200.0),
            ("Tree_HolmOak_MansionHouseSt", proto_holm, -34.5, 11.4, 0.92, 40.0),
            ("Tree_HolmOak_RoyalExchS", proto_holm, 51.6, 8.2, 0.92, 155.0),
            ("Tree_HolmOak_WalbrookW", proto_holm, -45.6, -2.8, 0.88, 260.0),
            ("Tree_HolmOak_PoultryMid", proto_holm, -84.0, 19.2, 0.86, 95.0),
            ("Tree_Olive_WalbrookE", proto_olive, -9.5, -8.0, 0.98, 18.0),
            ("Tree_Olive_PrincesE", proto_olive, -17.5, 11.2, 0.90, 132.0),
            ("Tree_Olive_No1PoultryCorner", proto_olive, -72.0, 1.8, 0.94, 240.0),
        ]
    elif clip_u == "B":
        # Cheapside & Bow Churchyard urban forest (leaves clear sky window in front of St Mary-le-Bow tower!)
        beds = [
            ("RainGarden_Cheap_E_N", -268.0, 68.0, 4.8, 1.9, -15.0, 0.22),
            ("RainGarden_Cheap_E_S", -268.0, 56.8, 4.8, 1.9, -15.0, 0.22),
            ("RainGarden_Cheap_MidN1", -294.0, 77.2, 4.6, 1.8, -15.0, 0.22),
            ("RainGarden_Cheap_MidN2", -324.0, 86.2, 4.8, 1.8, -15.0, 0.22),
            ("RainGarden_BowChyd_W1", -334.5, 67.5, 5.6, 2.4, -15.0, 0.24),
            ("RainGarden_BowChyd_W2", -338.5, 55.0, 5.0, 2.2, -15.0, 0.22),
            ("RainGarden_Cheap_W_N1", -340.5, 89.2, 4.8, 1.9, -15.0, 0.22),
            ("RainGarden_Cheap_W_S1", -364.0, 81.2, 5.0, 2.0, -15.0, 0.22),
            ("RainGarden_Cheap_W_N2", -405.0, 106.0, 5.2, 2.0, -15.0, 0.22),
            ("RainGarden_Cheap_W_S2", -409.5, 93.8, 5.0, 2.0, -15.0, 0.22),
            ("RainGarden_Cheap_FarN", -428.0, 112.0, 4.8, 1.9, -15.0, 0.22),
            ("RainGarden_Cheap_FarS", -436.0, 102.2, 4.8, 1.9, -15.0, 0.22),
        ]
        trees = [
            # Grand centuries-old London planes (placed cleanly outside shade-sail spans so canopies never pierce sails!)
            ("Tree_LondonPlane_BowChyd", proto_plane_a, -335.0, 67.2, 0.96, 35.0),
            ("Tree_LondonPlane_CheapW_S2", proto_plane_b, -409.5, 93.8, 0.95, 145.0),
            ("Tree_LondonPlane_CheapW_N2", proto_plane_a, -405.0, 106.0, 0.95, 220.0),
            ("Tree_LondonPlane_CheapFar_S", proto_plane_b, -436.0, 102.2, 0.96, 80.0),
            ("Tree_LondonPlane_CheapE_S", proto_plane_a, -268.0, 56.8, 0.92, 18.0),
            # Mediterranean Stone Pines (cleanly east/west of shade sails)
            ("Tree_StonePine_BowChydS", proto_pine, -338.5, 55.0, 0.95, 110.0),
            ("Tree_StonePine_CheapW_N1", proto_pine, -340.5, 89.2, 0.88, 260.0),
            ("Tree_StonePine_CheapFar_N", proto_pine, -428.0, 112.0, 0.94, 42.0),
            # Mature Holm Oaks
            ("Tree_HolmOak_CheapE_N", proto_holm, -268.0, 68.0, 0.88, 70.0),
            ("Tree_HolmOak_CheapMidN2", proto_holm, -324.0, 86.2, 0.82, 305.0),
            # Gnarled Mediterranean Olives (low ~5m stature fits cleanly UNDER the 8m shade sails & keeps steeple clear!)
            ("Tree_Olive_CheapMidN1", proto_olive, -294.0, 77.2, 0.92, 24.0),
            ("Tree_Olive_BowDoorE", proto_olive, -306.5, 65.5, 0.88, 138.0),
            ("Tree_Olive_BowDoorW", proto_olive, -327.0, 70.8, 0.90, 245.0),
            ("Tree_Olive_CheapUnderSailS", proto_olive, -364.0, 81.2, 0.94, 15.0),
            ("Tree_Olive_CheapUnderSailN", proto_olive, -378.0, 98.2, 0.92, 195.0),
        ]
    elif clip_u == "C":
        # West Cheapside, New Change & real OSM St Paul's Churchyard urban forest!
        # Grounded on real OSM churchyard tree coordinates so mature London planes arch over the
        # NE gate and north/east lawns, framing the cathedral approach while keeping the Dome & Drum clear.
        beds = [
            ("RainGarden_WCheap_N2", -504.0, 136.0, 4.8, 1.9, -15.0, 0.22),
            ("RainGarden_ONC_GardenW", -526.0, 114.5, 5.0, 2.2, -38.0, 0.22),
            ("RainGarden_NewChg_E", -538.4, 101.4, 5.2, 2.0, -72.0, 0.22),
            ("RainGarden_StPaulsStn_N", -534.0, 143.5, 5.2, 2.2, -16.0, 0.24),
            ("RainGarden_Pater_GateR", -568.5, 121.5, 4.8, 2.0, -10.0, 0.22),
            ("RainGarden_Chyd_GateL", -561.0, 107.2, 4.8, 2.0, -35.0, 0.20),
            ("RainGarden_Chyd_EastLawn", -556.0, 96.5, 5.2, 2.2, -20.0, 0.20),
            ("RainGarden_Chyd_North1", -576.0, 113.5, 5.0, 2.0, -6.0, 0.20),
            ("RainGarden_Chyd_North2", -592.5, 112.5, 5.0, 2.0, -6.0, 0.20),
            ("RainGarden_Chyd_North3", -617.5, 109.5, 5.0, 2.0, -5.0, 0.20),
            ("RainGarden_Chyd_SouthApse", -571.5, 76.5, 5.0, 2.2, 12.0, 0.20),
            ("RainGarden_Chyd_MidLawn", -586.5, 92.0, 4.4, 1.9, -12.0, 0.18),
        ]
        trees = [
            # Grand centuries-old London planes framing the NE Churchyard Gate & both flanks of the garden walk!
            ("Tree_LondonPlane_GateLeft", proto_plane_a, -561.2, 107.0, 0.94, 28.0),
            ("Tree_LondonPlane_EastLawn", proto_plane_b, -555.8, 96.5, 0.96, 145.0),
            ("Tree_LondonPlane_GateRight", proto_plane_a, -568.8, 121.8, 0.96, 210.0),
            ("Tree_LondonPlane_NorthLawn1", proto_plane_b, -576.2, 113.6, 0.92, 65.0),
            ("Tree_LondonPlane_NorthLawn2", proto_plane_a, -592.8, 112.6, 0.94, 185.0),
            ("Tree_LondonPlane_NorthLawn3", proto_plane_b, -617.5, 109.8, 0.96, 305.0),
            ("Tree_LondonPlane_NorthFar", proto_plane_a, -632.0, 107.5, 0.96, 40.0),
            ("Tree_LondonPlane_ApseEast", proto_plane_b, -571.5, 76.8, 0.92, 260.0),
            ("Tree_LondonPlane_StPaulsStn", proto_plane_a, -534.0, 143.5, 0.96, 12.0),
            # Mediterranean Stone Pines (framing New Change & outer churchyard corners)
            ("Tree_StonePine_NewChgE", proto_pine, -538.4, 101.4, 0.92, 165.0),
            ("Tree_StonePine_ChydWest", proto_pine, -644.0, 105.5, 0.95, 88.0),
            ("Tree_StonePine_PaterN", proto_pine, -584.0, 125.0, 0.90, 215.0),
            # Mature Holm Oaks (mid-height canopy framing lawn edges without hiding St Paul's Drum!)
            ("Tree_HolmOak_ChydLawnW", proto_holm, -634.0, 94.0, 0.88, 240.0),
            ("Tree_HolmOak_ChydApseS", proto_holm, -570.5, 60.5, 0.92, 310.0),
            ("Tree_HolmOak_WCheapN", proto_holm, -524.0, 140.5, 0.88, 115.0),
            # Gnarled Mediterranean Olives (low ~5m sculptural trees right inside the churchyard lawns — zero Dome occlusion!)
            ("Tree_Olive_ONCGarden", proto_olive, -526.0, 114.5, 0.96, 35.0),
            ("Tree_Olive_MidLawn", proto_olive, -586.5, 92.2, 0.94, 150.0),
            ("Tree_Olive_CrossLawn", proto_olive, -614.5, 86.5, 0.92, 260.0),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    for bname, cx, cy, length, width, rot_deg, curb_h in beds:
        _add_planting_bed(bname, cx, cy, length, width, math.radians(rot_deg), mats, grass_meshes, coll, rng, curb_h=curb_h)
        obstacles.append((cx, cy, max(length, width) * 0.55 + 0.4))

    fallen_spots: list[tuple[float, float]] = []
    for tname, proto, tx, ty, sc, rot_deg in trees:
        obj = bpy.data.objects.new(tname, proto)
        obj.location = (tx, ty, 0.16)
        obj.rotation_euler = (0.0, 0.0, math.radians(rot_deg))
        obj.scale = (sc, sc, sc)
        link_obj(obj, coll)
        obstacles.append((tx, ty, 1.45))
        fallen_spots.append((tx, ty))

    _add_fallen_leaves(fallen_spots[:8], mats, coll, rng)

    # Clip C: scatter instanced perennial lavender & ornamental grass tufts along the real St Paul's Churchyard flower borders!
    if clip_u == "C":
        border_runs = (
            # North border of middle lawn (1216264603) directly bordering our Clip C garden walk
            ((-575.5, 102.6), (-599.5, 100.8), 26),
            # East/north border of east lawn (1216264602) right inside the NE Gate
            ((-563.8, 108.5), (-571.8, 101.2), 14),
            ((-568.5, 98.5), (-576.0, 86.5), 14),
            # South border of north lawn (1216264605) along north edge of our walk
            ((-571.8, 109.2), (-604.0, 108.2), 28),
            # West edge of middle lawn facing St Paul's Cross
            ((-600.2, 100.0), (-595.0, 88.0), 12),
        )
        t_idx = 0
        for (x0, y0), (x1, y1), count in border_runs:
            for k in range(count):
                u = (k + 0.5) / count
                wx = x0 + (x1 - x0) * u + rng.uniform(-0.32, 0.32)
                wy = y0 + (y1 - y0) * u + rng.uniform(-0.32, 0.32)
                gmesh = grass_meshes[1] if (k % 2 == 0) else rng.choice(grass_meshes)
                gobj = bpy.data.objects.new(f"ChurchyardBorderTuft_{t_idx}", gmesh)
                gobj.location = (wx, wy, 0.14)
                gobj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
                sc = rng.uniform(0.85, 1.32)
                gobj.scale = (sc, sc, rng.uniform(0.75, 1.18))
                link_obj(gobj, coll)
                t_idx += 1

    print(f"Built {len(trees)} mature instanced 2300 trees and {len(beds)} rain gardens / planting beds (clip {clip_u})", flush=True)
    return coll, obstacles
