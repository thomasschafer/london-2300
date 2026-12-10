"""Urban forest & 2300 climate-adapted planting: centuries-old London planes (Platanus x acerifolia),
Mediterranean species (holm oak, Italian stone pine, olive), rain gardens, ornamental grasses,
and fallen leaf scatter.

Built with shared instanced botanical mesh prototypes (zero alpha-transparency leaf stacks) so
Cycles GPU renders crisp dappled morning shade at minimal memory and frame-time cost.
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector
from shapely.geometry import LineString, Point, Polygon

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
            # Gentle organic root flare / bark fluting on lower trunk
            flute = 1.0 + (0.08 * math.sin(ang * 5.0) if i == 0 and rad > 0.25 else 0.0)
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
    # Cap tip
    try:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx
    except ValueError:
        pass


def _bm_add_leaf_spray(
    bm: bmesh.types.BMesh,
    center: Vector,
    radius: float,
    n_leaves: int,
    leaf_w: float,
    leaf_l: float,
    rng: random.Random,
    mat_idx: int,
    flatness: float = 0.72,
    pointed: bool = True,
) -> None:
    """Scatter `n_leaves` angled 3D botanical leaf blades in a loose, airy twig spray around `center`.
    Real physical gaps between individual leaves produce natural dappled sunlight shadows in Cycles
    without any expensive alpha-cutout transparency bounce chains."""
    for _ in range(n_leaves):
        # Distribute on a slightly flattened organic shell/cloud
        theta = rng.uniform(0.0, 2.0 * math.pi)
        u = rng.uniform(-1.0, 1.0)
        r_shell = radius * (0.35 + 0.65 * (rng.random() ** 0.55))
        s = math.sqrt(max(0.0, 1.0 - u * u))
        off = Vector((
            r_shell * s * math.cos(theta),
            r_shell * s * math.sin(theta),
            r_shell * u * flatness,
        ))
        p = center + off

        # Leaf orientation: biased outward & slightly drooping in natural sun-catching attitude
        yaw = theta + rng.uniform(-0.9, 0.9)
        pitch = rng.uniform(-0.55, 0.45)
        roll = rng.uniform(-0.65, 0.65)
        rot = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(pitch, 3, "Y") @ Matrix.Rotation(roll, 3, "X")

        lw = leaf_w * rng.uniform(0.78, 1.24)
        ll = leaf_l * rng.uniform(0.80, 1.25)
        cup = ll * rng.uniform(0.06, 0.14)  # gentle natural V-cupping along midrib

        if pointed:
            # Diamond/ovate botanical leaf quad (base -> left lobe -> tip -> right lobe)
            local = [
                Vector((0.0, 0.0, 0.0)),
                Vector((ll * 0.42, -lw * 0.5, cup)),
                Vector((ll, 0.0, -cup * 0.6)),
                Vector((ll * 0.42, lw * 0.5, cup)),
            ]
        else:
            # Broad lobed London-plane-style 5-vert fan leaf
            local = [
                Vector((0.0, 0.0, 0.0)),
                Vector((ll * 0.35, -lw * 0.55, cup)),
                Vector((ll * 0.85, -lw * 0.28, cup * 0.3)),
                Vector((ll, 0.0, -cup * 0.5)),
                Vector((ll * 0.85, lw * 0.28, cup * 0.3)),
                Vector((ll * 0.35, lw * 0.55, cup)),
            ]
        verts = [bm.verts.new(p + rot @ lv) for lv in local]
        try:
            f = bm.faces.new(verts)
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
    """Build a grand, centuries-old London plane tree (tall clear trunk, spreading gnarled boughs,
    high airy layered canopy casting dappled summer shade)."""
    rng = random.Random(seed)
    bm = bmesh.new()

    trunk_r = height * 0.036  # ~0.48-0.56 m radius -> mature centuries-old bole!
    fork_z = height * 0.33    # high clear pedestrian clearance (~4.5-5.0 m under main limbs!)

    # Main trunk with gentle organic lean, buttress flare & tapered crown-fork collar (no flat top seam!)
    lean_x = rng.uniform(-0.30, 0.30)
    lean_y = rng.uniform(-0.30, 0.30)
    trunk_pts = [
        (Vector((0.0, 0.0, -0.15)), trunk_r * 1.28),
        (Vector((lean_x * 0.25, lean_y * 0.25, fork_z * 0.38)), trunk_r * 0.96),
        (Vector((lean_x * 0.65, lean_y * 0.65, fork_z * 0.76)), trunk_r * 0.84),
        (Vector((lean_x, lean_y, fork_z)), trunk_r * 0.72),
        (Vector((lean_x * 1.05, lean_y * 1.05, fork_z + 0.65)), trunk_r * 0.50),
    ]
    _bm_add_branch_tube(bm, trunk_pts, segs=10, mat_idx=0)
    fork_top = trunk_pts[-2][0]

    # 7 spreading primary limbs + 1 ascending central leader -> secondary twigs -> lush layered leaf sprays
    n_boughs = 8
    twig_tips: list[tuple[Vector, float, int]] = []
    for bi in range(n_boughs):
        if bi == 0:
            az = rng.uniform(0.0, 2.0 * math.pi)
            elev = rng.uniform(1.16, 1.36)
            blen = height * 0.54
            brad = trunk_r * 0.44
        else:
            az = (bi - 1) * (2.0 * math.pi / (n_boughs - 1)) + rng.uniform(-0.24, 0.24)
            elev = rng.uniform(0.48, 1.02)
            blen = crown_r * rng.uniform(0.84, 1.16)
            brad = trunk_r * rng.uniform(0.36, 0.48)

        dir_v = Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)))
        # Anchor slightly inside the tapered trunk collar so there's a seamless organic fork
        p0 = fork_top + Vector((0.0, 0.0, rng.uniform(-0.20, 0.35)))
        p1 = p0 + dir_v * (blen * 0.42) + Vector((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 0.30))
        p2 = p0 + dir_v * (blen * 0.78) + Vector((rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), 0.20))
        p3 = p0 + dir_v * blen + Vector((rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45), -0.10))
        _bm_add_branch_tube(bm, [(p0, brad), (p1, brad * 0.72), (p2, brad * 0.46), (p3, brad * 0.20)], segs=7, mat_idx=0)
        twig_tips.append((p3, 1.85, 78))
        twig_tips.append((p2, 1.65, 62))

        # 4 secondary branches off each bough
        for si in range(4):
            anchor = p1.lerp(p3, (si + 0.35) / 4.0)
            s_az = az + rng.uniform(-1.15, 1.15)
            s_el = rng.uniform(0.15, 0.88)
            s_len = blen * rng.uniform(0.34, 0.54)
            s_dir = Vector((math.cos(s_az) * math.cos(s_el), math.sin(s_az) * math.cos(s_el), math.sin(s_el)))
            sp1 = anchor + s_dir * (s_len * 0.55) + Vector((0.0, 0.0, 0.18))
            sp2 = anchor + s_dir * s_len
            _bm_add_branch_tube(bm, [(anchor, brad * 0.32), (sp1, brad * 0.19), (sp2, brad * 0.08)], segs=5, mat_idx=0)
            twig_tips.append((sp2, rng.uniform(1.45, 1.95), 74))
            twig_tips.append((sp1.lerp(sp2, 0.50), rng.uniform(1.25, 1.65), 54))

    # Populate lush, airy broad-leaved sprays (broad palmate plane leaves casting crisp dappled shade!)
    for tip, rad, count in twig_tips:
        _bm_add_leaf_spray(
            bm,
            center=tip,
            radius=rad,
            n_leaves=count,
            leaf_w=0.25,
            leaf_l=0.28,
            rng=rng,
            mat_idx=1,
            flatness=0.68,
            pointed=False,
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
    """Build an Italian stone pine (Pinus pinea): tall curved clear trunk splitting high into an
    unmistakable Mediterranean umbrella crown."""
    rng = random.Random(seed)
    bm = bmesh.new()

    trunk_r = height * 0.028
    fork_z = height * 0.58
    curve_x = rng.uniform(-0.45, 0.45)
    curve_y = rng.uniform(-0.45, 0.45)
    trunk_pts = [
        (Vector((0.0, 0.0, -0.10)), trunk_r * 1.20),
        (Vector((curve_x * 0.35, curve_y * 0.35, fork_z * 0.40)), trunk_r * 0.90),
        (Vector((curve_x * 0.80, curve_y * 0.80, fork_z * 0.78)), trunk_r * 0.76),
        (Vector((curve_x, curve_y, fork_z)), trunk_r * 0.68),
    ]
    _bm_add_branch_tube(bm, trunk_pts, segs=9, mat_idx=0)
    top = trunk_pts[-1][0]

    # Fanning upward-arching umbrella limbs supporting a broad flat-domed pine canopy
    n_limbs = 9
    for i in range(n_limbs):
        az = i * (2.0 * math.pi / n_limbs) + rng.uniform(-0.22, 0.22)
        reach = crown_r * (0.45 if i % 3 == 0 else rng.uniform(0.78, 1.05))
        dz_top = height - fork_z + rng.uniform(-0.55, 0.45)
        p1 = top + Vector((math.cos(az) * reach * 0.48, math.sin(az) * reach * 0.48, dz_top * 0.62))
        p2 = top + Vector((math.cos(az) * reach, math.sin(az) * reach, dz_top * 0.88))
        _bm_add_branch_tube(bm, [(top, trunk_r * 0.36), (p1, trunk_r * 0.22), (p2, trunk_r * 0.10)], segs=6, mat_idx=0)

        # Layered umbrella needle tufts (dense full flat-domed Mediterranean pine canopy)
        for t_sub in (0.55, 0.85, 1.0):
            cp = p1.lerp(p2, t_sub) + Vector((0.0, 0.0, 0.35))
            _bm_add_leaf_spray(
                bm,
                center=cp,
                radius=crown_r * 0.42,
                n_leaves=95,
                leaf_w=0.17,
                leaf_l=0.28,
                rng=rng,
                mat_idx=1,
                flatness=0.45,
                pointed=True,
            )

    # Crown cap centre
    _bm_add_leaf_spray(
        bm,
        center=top + Vector((0.0, 0.0, height - fork_z + 0.15)),
        radius=crown_r * 0.54,
        n_leaves=130,
        leaf_w=0.18,
        leaf_l=0.28,
        rng=rng,
        mat_idx=1,
        flatness=0.42,
        pointed=True,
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
    """Build a Mediterranean holm oak (Quercus ilex): sturdy dark-barked trunk and dense rounded evergreen crown."""
    rng = random.Random(seed)
    bm = bmesh.new()
    trunk_r = height * 0.038
    fork_z = height * 0.30
    trunk_pts = [
        (Vector((0.0, 0.0, -0.10)), trunk_r * 1.22),
        (Vector((0.06, -0.05, fork_z * 0.55)), trunk_r * 0.90),
        (Vector((0.10, -0.06, fork_z)), trunk_r * 0.78),
    ]
    _bm_add_branch_tube(bm, trunk_pts, segs=9, mat_idx=0)
    top = trunk_pts[-1][0]

    for i in range(9):
        az = i * (2.0 * math.pi / 9.0) + rng.uniform(-0.22, 0.22)
        el = rng.uniform(0.42, 1.18)
        blen = crown_r * rng.uniform(0.72, 1.02)
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        p1 = top + d * (blen * 0.52)
        p2 = top + d * blen
        _bm_add_branch_tube(bm, [(top, trunk_r * 0.40), (p1, trunk_r * 0.24), (p2, trunk_r * 0.11)], segs=6, mat_idx=0)
        for cp, rad, cnt in ((p2, 1.50, 110), (p1.lerp(p2, 0.48), 1.35, 90)):
            _bm_add_leaf_spray(
                bm,
                center=cp,
                radius=rad,
                n_leaves=cnt,
                leaf_w=0.17,
                leaf_l=0.23,
                rng=rng,
                mat_idx=1,
                flatness=0.76,
                pointed=True,
            )
    # Full inner dome core so evergreen holm oak reads rich and lush
    _bm_add_leaf_spray(bm, center=top + Vector((0.0, 0.0, crown_r * 0.72)), radius=crown_r * 0.58, n_leaves=120, leaf_w=0.18, leaf_l=0.24, rng=rng, mat_idx=1, flatness=0.75, pointed=True)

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
    """Build a gnarled multi-stem Mediterranean olive tree (Olea europaea) with silvery-sage foliage."""
    rng = random.Random(seed)
    bm = bmesh.new()
    base_r = 0.20
    # Gnarled short bole splitting low into 3 twisting stems
    bole_top = Vector((0.0, 0.0, height * 0.24))
    _bm_add_branch_tube(
        bm,
        [(Vector((0.0, 0.0, -0.08)), base_r * 1.35), (Vector((0.05, 0.04, height * 0.12)), base_r), (bole_top, base_r * 0.85)],
        segs=8,
        mat_idx=0,
    )
    for si in range(5):
        az = si * (2.0 * math.pi / 5.0) + rng.uniform(-0.30, 0.30)
        el = rng.uniform(0.58, 1.08)
        slen = crown_r * rng.uniform(0.82, 1.12)
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        p1 = bole_top + d * (slen * 0.52) + Vector((rng.uniform(-0.16, 0.16), rng.uniform(-0.16, 0.16), 0.15))
        p2 = bole_top + d * slen
        _bm_add_branch_tube(bm, [(bole_top, base_r * 0.48), (p1, base_r * 0.28), (p2, base_r * 0.12)], segs=6, mat_idx=0)
        _bm_add_leaf_spray(
            bm,
            center=p2,
            radius=1.18,
            n_leaves=125,
            leaf_w=0.12,
            leaf_l=0.24,
            rng=rng,
            mat_idx=1,
            flatness=0.70,
            pointed=True,
        )
        _bm_add_leaf_spray(
            bm,
            center=p1.lerp(p2, 0.52) + Vector((0.0, 0.0, 0.25)),
            radius=0.98,
            n_leaves=85,
            leaf_w=0.11,
            leaf_l=0.22,
            rng=rng,
            mat_idx=1,
            flatness=0.70,
            pointed=True,
        )
    _bm_add_leaf_spray(bm, center=bole_top + Vector((0.0, 0.0, crown_r * 0.78)), radius=1.10, n_leaves=95, leaf_w=0.12, leaf_l=0.24, rng=rng, mat_idx=1, flatness=0.68, pointed=True)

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
    n_blades = 28
    for i in range(n_blades):
        az = rng.uniform(0.0, 2.0 * math.pi)
        r0 = rng.uniform(0.0, radius * 0.35)
        bh = height * rng.uniform(0.60, 1.15)
        arch = radius * rng.uniform(0.55, 1.10)
        bw = 0.028 * rng.uniform(0.8, 1.3)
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
    # 4 stone kerb walls around perimeter (with slight stormwater notch gap on one long side)
    add_box(f"{name}_KerbN", (length, wall_t, curb_h), (cx - sr * (width * 0.5 - wall_t * 0.5), cy + cr * (width * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbS", (length, wall_t, curb_h), (cx + sr * (width * 0.5 - wall_t * 0.5), cy - cr * (width * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbW", (wall_t, width - wall_t * 1.8, curb_h), (cx - cr * (length * 0.5 - wall_t * 0.5), cy - sr * (length * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbE", (wall_t, width - wall_t * 1.8, curb_h), (cx + cr * (length * 0.5 - wall_t * 0.5), cy + sr * (length * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)

    # Damp soil & leaf mulch fill slightly below kerb top (rain-garden retention basin!)
    soil_z = curb_h - 0.06
    add_box(f"{name}_Soil", (length - wall_t * 1.9, width - wall_t * 1.9, soil_z), (cx, cy, soil_z * 0.5), mats.soil_mulch, rot_z=rot_z, collection=coll)

    # Scatter instanced grass / lavender / sedge tufts cleanly inside the soil area
    nx = max(2, int(round((length - 0.6) / 0.72)))
    ny = max(1, int(round((width - 0.5) / 0.68)))
    for ix in range(nx):
        for iy in range(ny):
            lx = -0.5 * (length - 0.75) + (length - 0.75) * (ix + 0.5) / nx + rng.uniform(-0.18, 0.18)
            ly = -0.5 * (width - 0.65) + (width - 0.65) * (iy + 0.5) / ny + rng.uniform(-0.15, 0.15)
            # Leave tiny clearance right at center if a tree sits in the middle
            if math.hypot(lx, ly) < 0.42:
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
        for _ in range(14):
            lx = sx + rng.uniform(-1.6, 1.6)
            ly = sy + rng.uniform(-1.6, 1.6)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            sz = rng.uniform(0.06, 0.11)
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
    # Warm dry tawny-olive fallen leaf material
    m = bpy.data.materials.new("dry_fallen_leaves")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.28, 0.21, 0.10, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    mesh.materials.append(m)
    obj = bpy.data.objects.new("FallenPlaneLeaves", mesh)
    link_obj(obj, coll)


def build_foliage(
    mats: MaterialPalette,
    walbrook_line: LineString | None = None,
) -> tuple[bpy.types.Collection, list[tuple[float, float, float]]]:
    """Build all 2300 trees (London planes + Mediterranean species), rain gardens, planting beds,
    and fallen leaf scatter. Returns `(collection, obstacle_circles)` where each circle is
    `(x, y, radius)` so crowds & furniture avoid tree trunks and planting beds."""
    coll = get_collection("UrbanForest")
    rng = random.Random(23003)
    obstacles: list[tuple[float, float, float]] = []

    # 1. Build shared botanical mesh prototypes (instanced across the City -> tiny VRAM & fast BVH!)
    proto_plane_a = _build_london_plane_mesh("Proto_LondonPlane_A", 101, height=13.5, crown_r=5.8, bark_mat=mats.bark_london_plane, leaf_mat=mats.leaf_london_plane)
    proto_plane_b = _build_london_plane_mesh("Proto_LondonPlane_B", 202, height=15.0, crown_r=6.4, bark_mat=mats.bark_london_plane, leaf_mat=mats.leaf_london_plane)
    proto_pine = _build_stone_pine_mesh("Proto_StonePine", 303, height=9.2, crown_r=4.2, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_stone_pine)
    proto_holm = _build_holm_oak_mesh("Proto_HolmOak", 404, height=7.6, crown_r=3.4, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_holm_oak)
    proto_olive = _build_olive_mesh("Proto_Olive", 505, height=4.4, crown_r=2.3, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_olive)

    # Subtle muted Mediterranean lavender/rosemary blossom accent for rain gardens
    lav_mat = bpy.data.materials.new("lavender_accent")
    lav_mat.use_nodes = True
    lav_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.24, 0.20, 0.36, 1.0)
    lav_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.72

    grass_meshes = [
        _build_grass_tuft_mesh("Proto_Sedge_A", 601, radius=0.52, height=0.58, leaf_mat=mats.leaf_rain_garden),
        _build_grass_tuft_mesh("Proto_Sedge_B", 602, radius=0.45, height=0.46, leaf_mat=mats.leaf_olive, accent_mat=lav_mat),
        _build_grass_tuft_mesh("Proto_Sedge_C", 603, radius=0.58, height=0.68, leaf_mat=mats.leaf_rain_garden),
    ]

    # 2. Planting beds & rain gardens (aligned to streets, piazzas, and the daylit Walbrook!)
    # Verified clear of all OSM building footprints, Mansion House stairs, Wellington, and walking camera!
    # (name, cx, cy, length, width, rot_deg, curb_h)
    beds = [
        # Threadneedle St / Bank of England approach rain garden (east of camera start, casts dappled shade!)
        ("RainGarden_Threadneedle_W", 23.5, 25.0, 5.2, 2.2, 24.5, 0.24),
        ("RainGarden_Threadneedle_E", 48.0, 35.8, 5.6, 2.2, 24.5, 0.24),
        # Royal Exchange piazza south flank (Cornhill side, frames Wellington & Royal Exchange!)
        ("RainGarden_Cornhill_W", 23.0, -2.5, 5.8, 2.4, -8.0, 0.26),
        ("RainGarden_Cornhill_E", 51.5, 8.2, 4.6, 2.1, -6.0, 0.24),
        # Walbrook bioswale rain gardens flanking the daylit rill near Mansion House
        ("RainGarden_Walbrook_E", -9.5, -8.0, 5.4, 2.1, -22.0, 0.20),
        ("RainGarden_Walbrook_W", -45.5, -2.8, 5.6, 2.2, 12.0, 0.20),
        # Mansion House Street north flank (1 Princes St / Midland Bank frontage -> dappled shade over walk!)
        ("RainGarden_Princes_E", -17.5, 11.2, 4.2, 1.8, -10.0, 0.22),
        ("RainGarden_Princes_W", -34.5, 11.4, 5.2, 2.0, -7.0, 0.22),
        # Poultry mouth & receding along Poultry / Queen Victoria St
        ("RainGarden_PoultryMouth_N", -54.0, 12.6, 4.4, 1.9, -14.0, 0.22),
        ("RainGarden_QueenVic_S", -66.5, -0.5, 5.6, 2.4, -18.0, 0.24),
        ("RainGarden_Poultry_MidN", -84.0, 19.2, 4.2, 1.7, -15.0, 0.22),
        ("RainGarden_Poultry_FarN", -104.5, 24.6, 4.4, 1.7, -15.0, 0.22),
    ]
    for bname, cx, cy, length, width, rot_deg, curb_h in beds:
        _add_planting_bed(bname, cx, cy, length, width, math.radians(rot_deg), mats, grass_meshes, coll, rng, curb_h=curb_h)
        obstacles.append((cx, cy, max(length, width) * 0.55 + 0.4))

    # 3. Trees placed inside planting beds & street tree pits (curated for framing + dappled morning sun!)
    # Morning sun comes from SE (azimuth 136 deg, elevation 46 deg) -> shadows fall NW (~1 m NW per 1 m height)!
    # So trees placed slightly SE of walkways cast gorgeous dappled shade directly across our walking path!
    trees = [
        # (name, prototype, x, y, scale, rot_deg)
        # Grand centuries-old London planes around Bank junction & Threadneedle St
        ("Tree_LondonPlane_Threadneedle_W", proto_plane_a, 24.2, 25.2, 0.96, 15.0),
        ("Tree_LondonPlane_Threadneedle_E", proto_plane_b, 48.4, 36.0, 1.04, 112.0),
        ("Tree_LondonPlane_PrincesNorth", proto_plane_a, -10.5, 28.5, 1.02, 210.0),
        ("Tree_LondonPlane_QueenVic", proto_plane_b, -66.8, -0.4, 0.98, 48.0),
        ("Tree_LondonPlane_LombardS", proto_plane_a, 14.5, -24.5, 1.00, 165.0),
        ("Tree_LondonPlane_CornhillFar", proto_plane_b, 69.5, -4.2, 0.95, 290.0),
        # Mediterranean Stone Pines (sculptural umbrella crowns in 2300 hotter London!)
        ("Tree_StonePine_CornhillCorner", proto_pine, 23.2, -2.5, 1.02, 25.0),
        ("Tree_StonePine_WalbrookSE", proto_pine, 4.5, -14.8, 0.94, 140.0),
        ("Tree_StonePine_PoultryMouth", proto_pine, -54.2, 12.7, 0.92, 68.0),
        ("Tree_StonePine_PoultryFar", proto_pine, -104.5, 24.6, 0.96, 200.0),
        # Holm Oaks (evergreen Mediterranean shade trees along Mansion House St & Royal Exchange flank)
        ("Tree_HolmOak_MansionHouseSt", proto_holm, -34.5, 11.4, 0.96, 40.0),
        ("Tree_HolmOak_RoyalExchS", proto_holm, 51.6, 8.2, 0.94, 155.0),
        ("Tree_HolmOak_WalbrookW", proto_holm, -45.6, -2.8, 0.90, 260.0),
        ("Tree_HolmOak_PoultryMid", proto_holm, -84.0, 19.2, 0.88, 95.0),
        # Gnarled Olive trees in compact rain gardens near Mansion House & 1 Princes St
        ("Tree_Olive_WalbrookE", proto_olive, -9.5, -8.0, 1.00, 18.0),
        ("Tree_Olive_PrincesE", proto_olive, -17.5, 11.2, 0.92, 132.0),
        ("Tree_Olive_No1PoultryCorner", proto_olive, -72.0, 1.8, 0.95, 240.0),
    ]
    fallen_spots: list[tuple[float, float]] = []
    for tname, proto, tx, ty, sc, rot_deg in trees:
        obj = bpy.data.objects.new(tname, proto)
        obj.location = (tx, ty, 0.16)
        obj.rotation_euler = (0.0, 0.0, math.radians(rot_deg))
        obj.scale = (sc, sc, sc)
        link_obj(obj, coll)
        obstacles.append((tx, ty, 1.35))
        fallen_spots.append((tx, ty))

    # 4. Subtle scatter of dry fallen London plane leaves near kerb corners & tree pits
    _add_fallen_leaves(fallen_spots[:8], mats, coll, rng)

    print(f"Built {len(trees)} instanced 2300 trees and {len(beds)} rain gardens / planting beds", flush=True)
    return coll, obstacles
