"""Photorealistic 2300 London urban forest, rain gardens, planting beds, and churchyard turf.

Built for close-up photographic scrutiny against bright June sky while keeping Cycles BVH and
VRAM lean via instanced Hero/Mid LOD botanical prototypes (zero alpha-transparency leaf stacks):
  - Mature centuries-old London planes (Platanus x acerifolia): organic root-flared buttressed
    trunks, 5-level tapering bough/limb/branch/twig skeletons with visible dark inner branching
    and sky gaps, and true 3D 5-lobed palmate cupped leaves arranged in natural twig-tip sprays.
  - Mediterranean climate-adapted trees (Italian stone pine, holm oak, gnarled olive): species-
    accurate root-flared trunks, open crooked branch structures, needle-rosette / leathery-ovate /
    silvery-lanceolate foliage with backlit translucency and realistic undersides.
  - Rain gardens & planting beds: undulating dark soil/mulch beds with 3D bark woodchips, drifted
    curled dry fallen plane leaves, and 4 layered perennial species (feathery sedge, flowering
    lavender, broad-leaved shade acanthus, rosemary/thyme mounds).
  - St Paul's Churchyard lawns (Clip C): instanced 3D multi-blade turf & clover patches softening
    kerb edges, tree bases, and sunlit lawns alongside worn dry-earth patches.
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Vector
from shapely.geometry import LineString

from .materials import MaterialPalette
from .scene_utils import add_box, get_collection, link_obj


# ---------- Organic root-flared trunk & tapering botanical branch builders ----------

def _bm_add_organic_trunk(
    bm: bmesh.types.BMesh,
    pts: list[tuple[Vector, float]],
    segs: int,
    mat_idx: int,
    rng: random.Random,
    n_roots: int = 6,
    root_flare: float = 0.55,
    gnarl: float = 0.08,
) -> None:
    """Sweep an organic root-flared tree bole with asymmetric buttress roots and subtle knots/burls."""
    if len(pts) < 2:
        return
    # Randomize angular phase & strength of each root buttress so no two trunks look symmetric
    root_phases = [i * (2.0 * math.pi / n_roots) + rng.uniform(-0.32, 0.32) for i in range(n_roots)]
    root_amps = [rng.uniform(0.70, 1.30) for _ in range(n_roots)]
    twist_rate = rng.uniform(-0.18, 0.18)
    burl_ph = rng.uniform(0.0, 2.0 * math.pi)

    rings = []
    prev_x = Vector((1.0, 0.0, 0.0))
    z_base = pts[0][0].z
    z_top = pts[-1][0].z
    h_span = max(z_top - z_base, 0.5)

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

        h_above = max(0.0, pos.z - (z_base + 0.15))
        u_h = (pos.z - z_base) / h_span
        # Exponential root-buttress flare strongest near z = 0..1.1 m
        flare_env = math.exp(-h_above / 0.55)

        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            # Sum rounded root buttress lobes
            buttress = 0.0
            for rp, ra in zip(root_phases, root_amps):
                da = math.atan2(math.sin(ang - rp - twist_rate * h_above), math.cos(ang - rp - twist_rate * h_above))
                buttress += ra * math.exp(-(da / 0.42) ** 2)
            # Subtle upper-bole fluting & organic bark knots
            kink = gnarl * (math.sin(ang * 3.0 + u_h * 5.2 + burl_ph) * 0.6 + math.cos(ang * 2.0 - u_h * 3.5) * 0.4)
            r_eff = rad * (1.0 + root_flare * flare_env * buttress + kink)
            v = bm.verts.new(pos + (x_ax * math.cos(ang) + y_ax * math.sin(ang)) * r_eff)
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

    # Add 4-5 compact exposed surface root knees arching naturally from the flare down into the soil
    # (kept compact <= 1.35 * base_r so roots stay comfortably inside urban rain-garden kerbs!)
    base_r = pts[0][1]
    for ri in range(min(n_roots, 5)):
        rp = root_phases[ri]
        ca, sa = math.cos(rp), math.sin(rp)
        r_len = base_r * rng.uniform(1.10, 1.36)
        r_pts = [
            (Vector((ca * base_r * 0.52, sa * base_r * 0.52, 0.24)), base_r * 0.26),
            (Vector((ca * r_len * 0.68, sa * r_len * 0.68, 0.06)), base_r * 0.17),
            (Vector((ca * r_len, sa * r_len, -0.14)), base_r * 0.08),
        ]
        _bm_add_branch_tube(bm, r_pts, segs=max(5, segs // 3), mat_idx=mat_idx)


def _bm_add_branch_tube(
    bm: bmesh.types.BMesh,
    pts: list[tuple[Vector, float]],
    segs: int,
    mat_idx: int,
) -> None:
    """Sweep a smooth tapered botanical branch or twig tube along `pts = [(pos, radius), ...]`."""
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
            v = bm.verts.new(pos + (x_ax * math.cos(ang) + y_ax * math.sin(ang)) * rad)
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
    if len(rings[-1]) >= 3:
        try:
            f = bm.faces.new(rings[-1])
            f.material_index = mat_idx
        except ValueError:
            pass


# ---------- Species-authentic 3D leaf geometry (zero alpha stack!) ----------

def _leaf_basis(yaw: float, pitch: float, roll: float):
    cyw, syw = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    xx, xy, xz = cyw * cp, syw * cp, -sp
    yx = cyw * sp * sr - syw * cr
    yy = syw * sp * sr + cyw * cr
    yz = cp * sr
    zx = cyw * sp * cr + syw * sr
    zy = syw * sp * cr - cyw * sr
    zz = cp * cr
    return (xx, xy, xz), (yx, yy, yz), (zx, zy, zz)


def _bm_add_palmate_plane_leaf(
    bm: bmesh.types.BMesh,
    px: float, py: float, pz: float,
    size: float,
    yaw: float, pitch: float, roll: float,
    mat_idx: int,
    cup_scale: float = 1.0,
) -> None:
    """Create a true notched 5-lobed cupped 3D London plane leaf (11 verts, 9 tris -> unmistakable
    jagged maple-like Platanus silhouette against bright sky with ZERO alpha ray-stack overhead!)."""
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = _leaf_basis(yaw, pitch, roll)

    def _pt(u: float, v: float, w: float):
        s = size
        return bm.verts.new((
            px + s * (xx * u + yx * v + zx * w * cup_scale),
            py + s * (xy * u + yy * v + zy * w * cup_scale),
            pz + s * (xz * u + yz * v + zz * w * cup_scale),
        ))

    # Central palm hub + 10 perimeter verts alternating 5 pointed lobes and 4 indented sinuses!
    vc = _pt(0.42, 0.00, 0.06)     # central cupped palm
    v0 = _pt(0.00, 0.00, -0.02)    # petiole base
    vl1 = _pt(0.24, -0.54, 0.08)   # lower-left basal lobe tip
    sl1 = _pt(0.42, -0.30, 0.04)   # lower-left sinus notch
    vl2 = _pt(0.70, -0.50, -0.02)  # upper-left main lobe tip
    sl2 = _pt(0.68, -0.20, 0.01)   # upper-left sinus notch
    vt = _pt(1.06, 0.00, -0.11)    # central apex lobe tip drooping slightly
    sr2 = _pt(0.68, 0.20, 0.01)    # upper-right sinus notch
    vr2 = _pt(0.70, 0.50, -0.02)   # upper-right main lobe tip
    sr1 = _pt(0.42, 0.30, 0.04)    # lower-right sinus notch
    vr1 = _pt(0.24, 0.54, 0.08)    # lower-right basal lobe tip

    ring = (v0, vl1, sl1, vl2, sl2, vt, sr2, vr2, sr1, vr1)
    for k in range(len(ring)):
        try:
            f = bm.faces.new((vc, ring[k], ring[(k + 1) % len(ring)]))
            f.material_index = mat_idx
            f.smooth = True
        except ValueError:
            pass


def _bm_add_ovate_leaf(
    bm: bmesh.types.BMesh,
    px: float, py: float, pz: float,
    lw: float, ll: float,
    yaw: float, pitch: float, roll: float,
    mat_idx: int,
) -> None:
    """Sculpted cupped ovate/lanceolate 3D leaf (5 verts, 2 faces -> realistic holm oak / olive leaf!)."""
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = _leaf_basis(yaw, pitch, roll)
    hlw = lw * 0.5
    m1 = ll * 0.38
    m2 = ll * 0.72
    cup = ll * 0.11
    droop = ll * 0.09

    v0 = bm.verts.new((px, py, pz))
    v1 = bm.verts.new((px + xx * m1 - yx * hlw + zx * cup, py + xy * m1 - yy * hlw + zy * cup, pz + xz * m1 - yz * hlw + zz * cup))
    v2 = bm.verts.new((px + xx * m2 - yx * (hlw * 0.62) + zx * (cup * 0.3), py + xy * m2 - yy * (hlw * 0.62) + zy * (cup * 0.3), pz + xz * m2 - yz * (hlw * 0.62) + zz * (cup * 0.3)))
    vt = bm.verts.new((px + xx * ll - zx * droop, py + xy * ll - zy * droop, pz + xz * ll - zz * droop))
    v3 = bm.verts.new((px + xx * m2 + yx * (hlw * 0.62) + zx * (cup * 0.3), py + xy * m2 + yy * (hlw * 0.62) + zy * (cup * 0.3), pz + xz * m2 + yz * (hlw * 0.62) + zz * (cup * 0.3)))
    v4 = bm.verts.new((px + xx * m1 + yx * hlw + zx * cup, py + xy * m1 + yy * hlw + zy * cup, pz + xz * m1 + yz * hlw + zz * cup))
    for poly in ((v0, v1, v2, v3, v4), (v2, vt, v3)):
        try:
            f = bm.faces.new(poly)
            f.material_index = mat_idx
            f.smooth = True
        except ValueError:
            pass


def _bm_add_pine_needle_rosette(
    bm: bmesh.types.BMesh,
    center: Vector,
    radius: float,
    rng: random.Random,
    mat_idx: int,
    n_blades: int = 5,
) -> None:
    """Build a 3D radiating Italian stone pine needle-fascicle rosette (airy Mediterranean tuft!)."""
    cx, cy, cz = center.x, center.y, center.z
    base_az = rng.random() * 2.0 * math.pi
    for k in range(n_blades):
        az = base_az + k * (2.0 * math.pi / n_blades) + rng.uniform(-0.28, 0.28)
        el = rng.uniform(0.05, 0.72)
        blen = radius * rng.uniform(0.75, 1.25)
        bw = blen * 0.16
        ca, sa = math.cos(az), math.sin(az)
        ce, se = math.cos(el), math.sin(el)
        dx, dy, dz = ca * ce, sa * ce, se
        # Transverse width vector
        tx, ty = -sa * bw, ca * bw
        mx, my, mz = cx + dx * blen * 0.55, cy + dy * blen * 0.55, cz + dz * blen * 0.55 + blen * 0.06
        v0 = bm.verts.new((cx, cy, cz))
        v1 = bm.verts.new((mx - tx, my - ty, mz))
        v2 = bm.verts.new((cx + dx * blen, cy + dy * blen, cz + dz * blen - blen * 0.05))
        v3 = bm.verts.new((mx + tx, my + ty, mz))
        try:
            f = bm.faces.new((v0, v1, v2, v3))
            f.material_index = mat_idx
            f.smooth = True
        except ValueError:
            pass


def _populate_twig_plane_spray(
    bm: bmesh.types.BMesh,
    p_start: Vector,
    p_end: Vector,
    n_leaves: int,
    rng: random.Random,
    mat_idx: int,
    leaf_scale: float = 0.22,
    spread: float = 0.24,
) -> None:
    """Attach varied 5-lobed palmate London plane leaves tightly along a branch/twig in layered
    phyllotaxis clusters (B3 FIX: strictly clamped near the twig so zero leaves float detached!)."""
    twig_vec = p_end - p_start
    twig_az = math.atan2(twig_vec.y, twig_vec.x)
    clamped_spread = min(spread, 0.26)
    for k in range(n_leaves):
        u = rng.uniform(0.04, 0.98)
        base = p_start.lerp(p_end, u)
        side_ang = twig_az + (1.10 if k % 2 == 0 else -1.10) + rng.uniform(-0.85, 0.85)
        rad_off = rng.uniform(0.02, clamped_spread) * (0.45 + 0.55 * u)
        px = base.x + math.cos(side_ang) * rad_off
        py = base.y + math.sin(side_ang) * rad_off
        pz = base.z + rng.uniform(-clamped_spread * 0.40, clamped_spread * 0.45)
        size = leaf_scale * rng.uniform(0.72, 1.32)
        pitch = rng.uniform(-0.55, 0.45)
        roll = rng.uniform(-0.68, 0.68)
        _bm_add_palmate_plane_leaf(bm, px, py, pz, size, side_ang, pitch, roll, mat_idx, cup_scale=rng.uniform(0.75, 1.35))


# ---------- 1. Mature London Plane Tree (Hero & Mid LOD prototypes) ----------

def _build_london_plane_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
    hero: bool = True,
) -> bpy.types.Mesh:
    """Build a grand centuries-old London plane (Platanus x acerifolia):
    - Realistic compact root-flared gnarled trunk fitting cleanly inside urban planting beds
    - Staggered-height sinuous primary boughs rising from a meandering central trunk (zero spoke-burst!)
    - 5-level tapering skeleton (trunk -> boughs -> secondary limbs -> tertiary branches -> dark twigs)
    - Lush layered June canopy of realistic 18-28 cm 5-lobed palmate leaves with deep inner-crown
      shade, warm backlit translucency, visible gnarled inner limbs, and natural sky gaps."""
    rng = random.Random(seed)
    bm = bmesh.new()

    trunk_r = height * 0.025  # ~0.44-0.48 m breast-height radius (flares to ~0.65 m at soil, fits 2 m kerb!)
    crown_base_z = height * 0.24
    trunk_top_z = height * 0.66

    lean_x = rng.uniform(-0.35, 0.35)
    lean_y = rng.uniform(-0.35, 0.35)
    # Continuous meandering central trunk rising up into the mid-crown so boughs fork at staggered heights
    trunk_pts: list[tuple[Vector, float]] = []
    n_tr = 12 if hero else 8
    for k in range(n_tr):
        u = k / float(n_tr - 1)
        z = -0.22 + (trunk_top_z + 0.22) * u
        sway_x = lean_x * (u ** 1.1) + 0.22 * math.sin(u * math.pi * 1.8)
        sway_y = lean_y * (u ** 1.1) + 0.18 * math.cos(u * math.pi * 1.5)
        # Smooth realistic taper with mild basal swell (root_flare adds buttresses on top)
        rad = trunk_r * (0.22 * math.exp(-u * 8.0) + (1.0 - 0.70 * (u ** 1.15)))
        trunk_pts.append((Vector((sway_x, sway_y, z)), max(0.11, rad)))

    _bm_add_organic_trunk(bm, trunk_pts, segs=20 if hero else 12, mat_idx=0, rng=rng, n_roots=6, root_flare=0.30, gnarl=0.05)

    def _trunk_at(z_target: float) -> tuple[Vector, float]:
        for idx in range(len(trunk_pts) - 1):
            p0, r0 = trunk_pts[idx]
            p1, r1 = trunk_pts[idx + 1]
            if p0.z <= z_target <= p1.z:
                f = (z_target - p0.z) / max(p1.z - p0.z, 1e-4)
                return p0.lerp(p1, f), r0 * (1.0 - f) + r1 * f
        return trunk_pts[-1]

    # 11 staggered primary boughs (lower spreading shade boughs -> mid billowing limbs -> upper crown leaders)
    n_boughs = 11 if hero else 9
    n_sec = 5 if hero else 4
    n_tert = 3 if hero else 2
    n_twigs = 3
    leaves_per_twig = 32 if hero else 28
    leaf_sz = 0.195 if hero else 0.255

    golden_ang = 2.39996323  # golden-angle phyllotaxis around the trunk for natural asymmetric distribution
    base_az = rng.uniform(0.0, 2.0 * math.pi)

    for bi in range(n_boughs):
        frac_h = bi / float(max(n_boughs - 1, 1))
        z_emerge = crown_base_z + (trunk_top_z - crown_base_z) * frac_h
        p0, r_tr = _trunk_at(z_emerge)
        az = base_az + bi * golden_ang + rng.uniform(-0.24, 0.24)

        if frac_h > 0.78:
            # Upper ascending crown dome leaders
            elev = rng.uniform(0.78, 1.18)
            blen = height * rng.uniform(0.32, 0.42)
            brad = max(0.10, r_tr * rng.uniform(0.60, 0.78))
        elif frac_h > 0.38:
            # Mid billowing spreading boughs
            elev = rng.uniform(0.38, 0.75)
            blen = crown_r * rng.uniform(0.86, 1.12)
            brad = r_tr * rng.uniform(0.52, 0.68)
        else:
            # Lower wide-arching street-shading boughs
            elev = rng.uniform(0.24, 0.56)
            blen = crown_r * rng.uniform(0.88, 1.16)
            brad = r_tr * rng.uniform(0.50, 0.64)

        dir_v = Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)))
        # 5-station gnarled arching limb curve (natural London plane elbow sweep!)
        b_pts = [(p0, brad)]
        for st in range(1, 5):
            su = st / 4.0
            # Arch upward early, droop slightly toward tips on lower boughs
            arch_z = 0.55 * math.sin(su * math.pi) - (0.35 if frac_h < 0.45 else -0.15) * (su * su)
            kink = Vector((rng.uniform(-0.34, 0.34) * su, rng.uniform(-0.34, 0.34) * su, arch_z))
            cur = p0 + dir_v * (blen * su) + kink
            b_pts.append((cur, max(0.025, brad * (1.0 - 0.78 * su))))
        _bm_add_branch_tube(bm, b_pts, segs=10 if hero else 6, mat_idx=0)

        # Mid-bough shaded inner-canopy foliage sprays (full mid-June crown body while keeping lower trunk open!)
        _populate_twig_plane_spray(bm, b_pts[2][0], b_pts[4][0], int(leaves_per_twig * 1.1), rng, mat_idx=1, leaf_scale=leaf_sz * 1.08, spread=0.72)

        # Secondary limbs branching along the bough (staggered so inner crown is shaded & layered!)
        for si in range(n_sec):
            t_b = 0.24 + 0.72 * (si / max(n_sec - 1, 1))
            seg_f = t_b * 4.0
            i0 = min(3, int(seg_f))
            anchor = b_pts[i0][0].lerp(b_pts[i0 + 1][0], seg_f - i0)
            r_anchor = b_pts[i0][1] * 0.60

            s_az = az + (0.68 if si % 2 == 0 else -0.68) + rng.uniform(-0.42, 0.42)
            s_el = rng.uniform(0.05, 0.72)
            s_len = blen * rng.uniform(0.36, 0.58)
            s_dir = Vector((math.cos(s_az) * math.cos(s_el), math.sin(s_az) * math.cos(s_el), math.sin(s_el)))
            sp1 = anchor + s_dir * (s_len * 0.48) + Vector((rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), 0.24))
            sp2 = anchor + s_dir * (s_len * 0.82) + Vector((rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), 0.14))
            sp3 = anchor + s_dir * s_len + Vector((0.0, 0.0, rng.uniform(-0.18, 0.20)))
            _bm_add_branch_tube(bm, [(anchor, r_anchor), (sp1, r_anchor * 0.62), (sp2, r_anchor * 0.35), (sp3, max(0.018, r_anchor * 0.16))], segs=6 if hero else 4, mat_idx=0)

            # Inner-crown shade foliage cluster along the mid-secondary limb (fills out deep shaded canopy core!)
            _populate_twig_plane_spray(bm, sp1, sp2, int(leaves_per_twig * 0.65), rng, mat_idx=1, leaf_scale=leaf_sz * 1.05, spread=0.52)

            # Tertiary branches & fine dark outer twigs holding sunlit palmate sprays
            for ti in range(n_tert):
                tu = 0.28 + 0.72 * (ti / max(n_tert - 1, 1))
                t_base = sp1.lerp(sp3, tu)
                t_az = s_az + rng.uniform(-1.10, 1.10)
                t_el = rng.uniform(-0.18, 0.68)
                t_len = s_len * rng.uniform(0.38, 0.65)
                t_dir = Vector((math.cos(t_az) * math.cos(t_el), math.sin(t_az) * math.cos(t_el), math.sin(t_el)))
                tp1 = t_base + t_dir * (t_len * 0.55) + Vector((0.0, 0.0, 0.12))
                tp2 = t_base + t_dir * t_len
                _bm_add_branch_tube(bm, [(t_base, 0.026), (tp1, 0.015), (tp2, 0.007)], segs=4, mat_idx=0)

                for twi in range(n_twigs):
                    tw_base = tp1.lerp(tp2, 0.20 + 0.80 * (twi / max(n_twigs - 1, 1)))
                    tw_az = t_az + rng.uniform(-1.15, 1.15)
                    tw_el = rng.uniform(-0.28, 0.58)
                    tw_len = rng.uniform(0.65, 1.25)
                    tw_end = tw_base + Vector((math.cos(tw_az) * math.cos(tw_el), math.sin(tw_az) * math.cos(tw_el), math.sin(tw_el))) * tw_len
                    _bm_add_branch_tube(bm, [(tw_base, 0.009), (tw_end, 0.004)], segs=4, mat_idx=0)
                    _populate_twig_plane_spray(bm, tw_base, tw_end, leaves_per_twig, rng, mat_idx=1, leaf_scale=leaf_sz, spread=0.44)

        # Crown tip spray at end of primary bough
        b_tip = b_pts[-1][0]
        for twi in range(4 if hero else 3):
            tw_az = az + rng.uniform(-1.05, 1.05)
            tw_el = rng.uniform(-0.12, 0.68)
            tw_end = b_tip + Vector((math.cos(tw_az) * math.cos(tw_el), math.sin(tw_az) * math.cos(tw_el), math.sin(tw_el))) * rng.uniform(0.85, 1.55)
            _bm_add_branch_tube(bm, [(b_tip, 0.018), (tw_end, 0.005)], segs=4, mat_idx=0)
            _populate_twig_plane_spray(bm, b_tip, tw_end, leaves_per_twig + 6, rng, mat_idx=1, leaf_scale=leaf_sz * 1.04, spread=0.48)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


# ---------- 2. Mature Italian Stone Pine (Pinus pinea) ----------

def _build_stone_pine_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Mature Italian stone pine: curved terracotta-fissured root-flared trunk, visible crooked upper
    umbrella ribs, and a rich domed parasol canopy of radiating 3D pine-needle fascicle rosettes."""
    rng = random.Random(seed)
    bm = bmesh.new()

    trunk_r = height * 0.029
    fork_z = height * 0.56
    curve_x = rng.uniform(-0.45, 0.45)
    curve_y = rng.uniform(-0.45, 0.45)
    trunk_pts = [
        (Vector((0.0, 0.0, -0.18)), trunk_r * 1.12),
        (Vector((curve_x * 0.16, curve_y * 0.16, fork_z * 0.22)), trunk_r * 0.96),
        (Vector((curve_x * 0.42, curve_y * 0.42, fork_z * 0.48)), trunk_r * 0.86),
        (Vector((curve_x * 0.78, curve_y * 0.78, fork_z * 0.76)), trunk_r * 0.76),
        (Vector((curve_x, curve_y, fork_z)), trunk_r * 0.65),
        (Vector((curve_x * 1.04, curve_y * 1.04, fork_z + 0.85)), trunk_r * 0.44),
    ]
    _bm_add_organic_trunk(bm, trunk_pts, segs=16, mat_idx=0, rng=rng, n_roots=5, root_flare=0.26, gnarl=0.05)
    top = trunk_pts[-2][0]

    # 10 crooked spreading umbrella limbs with staggered fork heights
    n_limbs = 10
    for i in range(n_limbs):
        az = i * (2.0 * math.pi / n_limbs) + rng.uniform(-0.22, 0.22)
        reach = crown_r * (0.52 if i % 3 == 0 else rng.uniform(0.84, 1.12))
        dz_top = height - fork_z + rng.uniform(-0.35, 0.45)
        p0 = top + Vector((0.0, 0.0, rng.uniform(-0.30, 0.55)))
        p1 = p0 + Vector((math.cos(az) * reach * 0.42 + rng.uniform(-0.25, 0.25), math.sin(az) * reach * 0.42 + rng.uniform(-0.25, 0.25), dz_top * 0.50))
        p2 = p0 + Vector((math.cos(az) * reach * 0.80, math.sin(az) * reach * 0.80, dz_top * 0.82))
        p3 = p0 + Vector((math.cos(az) * reach, math.sin(az) * reach, dz_top * 0.90))
        _bm_add_branch_tube(bm, [(p0, trunk_r * 0.34), (p1, trunk_r * 0.21), (p2, trunk_r * 0.11), (p3, 0.030)], segs=8, mat_idx=0)

        for fi in range(3):
            fa = az + (fi - 1) * 0.58 + rng.uniform(-0.20, 0.20)
            f_base = p1.lerp(p3, 0.38 + 0.30 * fi)
            f_len = crown_r * rng.uniform(0.28, 0.44)
            f_end = f_base + Vector((math.cos(fa) * f_len, math.sin(fa) * f_len, rng.uniform(0.32, 0.82)))
            _bm_add_branch_tube(bm, [(f_base, 0.042), (f_end, 0.012)], segs=5, mat_idx=0)
            for _ in range(180):
                # B3 FIX: Bounded spherical cluster strictly attached to branch tip (zero Gaussian floating cards!)
                ra = rng.uniform(0.0, 2.0 * math.pi)
                rr = (rng.random() ** 0.55) * 0.85
                off = Vector((math.cos(ra) * rr, math.sin(ra) * rr, rng.uniform(-0.22, 0.42)))
                _bm_add_pine_needle_rosette(bm, f_end + off, radius=rng.uniform(0.20, 0.30), rng=rng, mat_idx=1, n_blades=5)

    # Full thick domed parasol crown top (strictly bounded inside crown_r * 0.72 so zero outlier needles float!)
    dome_c = top + Vector((0.0, 0.0, height - fork_z + 0.14))
    for _ in range(620):
        ra = rng.uniform(0.0, 2.0 * math.pi)
        rr = (rng.random() ** 0.55) * (crown_r * 0.68)
        rz = (1.0 - (rr / max(crown_r * 0.75, 0.1)) ** 2) * 0.52 + rng.uniform(-0.22, 0.24)
        off = Vector((math.cos(ra) * rr, math.sin(ra) * rr, rz))
        _bm_add_pine_needle_rosette(bm, dome_c + off, radius=rng.uniform(0.21, 0.31), rng=rng, mat_idx=1, n_blades=5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


# ---------- 3. Mature Mediterranean Holm Oak (Quercus ilex) ----------

def _build_holm_oak_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Mature holm oak: dark cracked root-flared trunk, gnarled multi-tier limbs & dark twigs,
    and a dense billowing evergreen dome of cupped leathery dark-olive leaves with silvery undersides."""
    rng = random.Random(seed)
    bm = bmesh.new()
    trunk_r = height * 0.036
    fork_z = height * 0.27
    trunk_pts = [
        (Vector((0.0, 0.0, -0.18)), trunk_r * 1.14),
        (Vector((0.04, -0.03, fork_z * 0.38)), trunk_r * 0.94),
        (Vector((0.08, -0.05, fork_z * 0.78)), trunk_r * 0.82),
        (Vector((0.10, -0.06, fork_z + 0.65)), trunk_r * 0.64),
        (Vector((0.12, -0.05, fork_z + 1.55)), trunk_r * 0.42),
    ]
    _bm_add_organic_trunk(bm, trunk_pts, segs=16, mat_idx=0, rng=rng, n_roots=5, root_flare=0.28, gnarl=0.06)
    base_top = trunk_pts[2][0]

    # 12 multi-tier gnarled limbs forming a full, billowing dark evergreen Mediterranean dome
    for i in range(12):
        tier = i / 11.0
        az = i * 2.39996 + rng.uniform(-0.22, 0.22)
        el = 0.22 + 0.95 * tier + rng.uniform(-0.14, 0.14)
        blen = crown_r * rng.uniform(0.76, 1.06)
        p0 = base_top + Vector((0.0, 0.0, tier * 1.65))
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        p1 = p0 + d * (blen * 0.48) + Vector((rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), 0.18))
        p2 = p0 + d * blen
        _bm_add_branch_tube(bm, [(p0, trunk_r * 0.34), (p1, trunk_r * 0.20), (p2, 0.028)], segs=7, mat_idx=0)

        for si in range(4):
            s_base = p1.lerp(p2, 0.18 + 0.27 * si)
            s_az = az + rng.uniform(-1.15, 1.15)
            s_el = rng.uniform(-0.15, 0.75)
            s_len = rng.uniform(0.95, 1.65)
            s_end = s_base + Vector((math.cos(s_az) * math.cos(s_el), math.sin(s_az) * math.cos(s_el), math.sin(s_el))) * s_len
            _bm_add_branch_tube(bm, [(s_base, 0.028), (s_end, 0.008)], segs=4, mat_idx=0)

            for _ in range(245):
                u = rng.uniform(0.10, 0.98)
                bp = s_base.lerp(s_end, u)
                # B3 FIX: Tight bounded twig cluster (zero Gaussian outlier floating leaves!)
                ra = rng.uniform(0.0, 2.0 * math.pi)
                rr = (rng.random() ** 0.6) * 0.36
                off = Vector((math.cos(ra) * rr, math.sin(ra) * rr, rng.uniform(-0.24, 0.28)))
                _bm_add_ovate_leaf(
                    bm, bp.x + off.x, bp.y + off.y, bp.z + off.z,
                    lw=rng.uniform(0.085, 0.130), ll=rng.uniform(0.125, 0.185),
                    yaw=rng.uniform(0.0, 2.0 * math.pi), pitch=rng.uniform(-0.65, 0.55), roll=rng.uniform(-0.8, 0.8),
                    mat_idx=1,
                )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


# ---------- 4. Gnarled Mediterranean Olive (Olea europaea) ----------

def _build_olive_mesh(
    name: str,
    seed: int,
    height: float,
    crown_r: float,
    bark_mat: bpy.types.Material,
    leaf_mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Ancient gnarled Mediterranean olive: deeply fluted silvery-ash twisted trunk with compact roots,
    arching irregular branches, and a rich airy rounded silvery-sage evergreen crown."""
    rng = random.Random(seed)
    bm = bmesh.new()
    base_r = 0.24
    bole_top = Vector((0.08, -0.05, height * 0.27))
    trunk_pts = [
        (Vector((0.0, 0.0, -0.14)), base_r * 1.15),
        (Vector((0.05, 0.03, height * 0.10)), base_r * 0.96),
        (Vector((-0.03, -0.04, height * 0.19)), base_r * 0.86),
        (bole_top, base_r * 0.76),
        (bole_top + Vector((0.0, 0.0, 0.45)), base_r * 0.48),
    ]
    _bm_add_organic_trunk(bm, trunk_pts, segs=16, mat_idx=0, rng=rng, n_roots=6, root_flare=0.32, gnarl=0.12)

    for si in range(9):
        tier = si / 8.0
        az = si * 2.39996 + rng.uniform(-0.24, 0.24)
        el = 0.25 + 0.85 * tier + rng.uniform(-0.15, 0.15)
        slen = crown_r * rng.uniform(0.78, 1.08)
        p0 = bole_top + Vector((0.0, 0.0, tier * 0.45))
        d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        p1 = p0 + d * (slen * 0.50) + Vector((rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18), 0.16))
        p2 = p0 + d * slen
        _bm_add_branch_tube(bm, [(p0, base_r * 0.36), (p1, base_r * 0.20), (p2, 0.022)], segs=7, mat_idx=0)

        for ti in range(4):
            tb = p1.lerp(p2, 0.18 + 0.27 * ti)
            taz = az + rng.uniform(-1.25, 1.25)
            tel = rng.uniform(-0.22, 0.72)
            tlen = rng.uniform(0.62, 1.10)
            te = tb + Vector((math.cos(taz) * math.cos(tel), math.sin(taz) * math.cos(tel), math.sin(tel))) * tlen
            _bm_add_branch_tube(bm, [(tb, 0.020), (te, 0.006)], segs=4, mat_idx=0)

            for _ in range(230):
                u = rng.uniform(0.10, 0.98)
                bp = tb.lerp(te, u)
                # B3 FIX: Tight bounded twig cluster (zero Gaussian floating leaves!)
                ra = rng.uniform(0.0, 2.0 * math.pi)
                rr = (rng.random() ** 0.6) * 0.26
                off = Vector((math.cos(ra) * rr, math.sin(ra) * rr, rng.uniform(-0.18, 0.22)))
                _bm_add_ovate_leaf(
                    bm, bp.x + off.x, bp.y + off.y, bp.z + off.z,
                    lw=rng.uniform(0.044, 0.068), ll=rng.uniform(0.125, 0.185),
                    yaw=rng.uniform(0.0, 2.0 * math.pi), pitch=rng.uniform(-0.75, 0.65), roll=rng.uniform(-0.85, 0.85),
                    mat_idx=1,
                )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(bark_mat)
    mesh.materials.append(leaf_mat)
    return mesh


# ---------- 5. Multi-Species Planting Bed Perennials, 3D Lawn Turf & Fallen Leaves ----------

def _build_feathery_grass_mesh(name: str, seed: int, radius: float, height: float, leaf_mat: bpy.types.Material, straw_mat: bpy.types.Material) -> bpy.types.Mesh:
    """Fine arching ornamental sedge/fescue clump (56 slender curved 3D blades + occasional dry straw tips)."""
    rng = random.Random(seed)
    bm = bmesh.new()
    for i in range(56):
        az = rng.uniform(0.0, 2.0 * math.pi)
        r0 = rng.uniform(0.0, radius * 0.28)
        bh = height * rng.uniform(0.52, 1.18)
        arch = radius * rng.uniform(0.45, 1.15)
        bw = rng.uniform(0.008, 0.015)
        ca, sa = math.cos(az), math.sin(az)
        rx, ry = -sa * bw, ca * bw

        base = Vector((ca * r0, sa * r0, 0.0))
        mid = Vector((ca * (r0 + arch * 0.45), sa * (r0 + arch * 0.45), bh * 0.68))
        tip = Vector((ca * (r0 + arch), sa * (r0 + arch), bh * 0.58))

        v0 = bm.verts.new(base - Vector((rx, ry, 0.0)))
        v1 = bm.verts.new(base + Vector((rx, ry, 0.0)))
        v2 = bm.verts.new(mid + Vector((rx * 0.55, ry * 0.55, 0.0)))
        v3 = bm.verts.new(mid - Vector((rx * 0.55, ry * 0.55, 0.0)))
        vt = bm.verts.new(tip)
        mi = 1 if i % 7 == 0 else 0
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
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(leaf_mat)
    me.materials.append(straw_mat)
    return me


def _build_lavender_bush_mesh(name: str, seed: int, leaf_mat: bpy.types.Material, flower_mat: bpy.types.Material) -> bpy.types.Mesh:
    """Woody Mediterranean lavender mound: dense fine silvery-green foliage + broken violet floret spikes."""
    rng = random.Random(seed)
    bm = bmesh.new()
    for _ in range(110):
        az = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(0.02, 0.30)
        z = rng.uniform(0.03, 0.22)
        _bm_add_ovate_leaf(bm, math.cos(az) * r, math.sin(az) * r, z, lw=0.016, ll=0.072, yaw=az + rng.uniform(-0.6, 0.6), pitch=rng.uniform(-0.9, -0.2), roll=rng.uniform(-0.5, 0.5), mat_idx=0)
    # 22 slender arching flower stems tipped with clustered individual tiny violet florets (no solid crayon cones!)
    for _ in range(22):
        az = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(0.03, 0.26)
        h = rng.uniform(0.28, 0.44)
        ca, sa = math.cos(az), math.sin(az)
        bx, by = ca * r, sa * r
        tx, ty = ca * (r + 0.10), sa * (r + 0.10)
        _bm_add_branch_tube(bm, [(Vector((bx, by, 0.08)), 0.0035), (Vector((tx, ty, h)), 0.0022)], segs=4, mat_idx=0)
        for fk in range(7):
            fz = h - 0.09 + fk * 0.014
            fa = fk * 2.1 + rng.uniform(-0.3, 0.3)
            _bm_add_ovate_leaf(bm, tx + math.cos(fa) * 0.007, ty + math.sin(fa) * 0.007, fz, lw=0.012, ll=0.020, yaw=fa, pitch=-0.65, roll=0.2, mat_idx=1)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(leaf_mat)
    me.materials.append(flower_mat)
    return me


def _build_broadleaf_perennial_mesh(name: str, seed: int, leaf_mat: bpy.types.Material) -> bpy.types.Mesh:
    """Urban shade perennial (Acanthus/Heuchera rosette of layered notched cupped leaves for under-tree beds)."""
    rng = random.Random(seed)
    bm = bmesh.new()
    for i in range(22):
        az = i * (2.0 * math.pi / 22.0) + rng.uniform(-0.25, 0.25)
        pitch = rng.uniform(-0.72, -0.18)
        _bm_add_palmate_plane_leaf(
            bm,
            math.cos(az) * rng.uniform(0.02, 0.14),
            math.sin(az) * rng.uniform(0.02, 0.14),
            rng.uniform(0.03, 0.15),
            size=rng.uniform(0.13, 0.22),
            yaw=az, pitch=pitch, roll=rng.uniform(-0.3, 0.3),
            mat_idx=0, cup_scale=1.25,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(leaf_mat)
    return me


def _build_lawn_turf_patch_mesh(name: str, seed: int, gold_mat: bpy.types.Material, sage_mat: bpy.types.Material) -> bpy.types.Mesh:
    """Instanced 3D dry summer-gold meadow grass tuft (85 arched sun-cured golden-straw & pale
    sage-olive meadow stalks across a ~0.95 m disc, height 0.10-0.28 m) for St Paul's Churchyard."""
    rng = random.Random(seed)
    bm = bmesh.new()
    for i in range(85):
        r = math.sqrt(rng.random()) * 0.48
        ang = rng.uniform(0.0, 2.0 * math.pi)
        px, py = math.cos(ang) * r, math.sin(ang) * r
        az = rng.uniform(0.0, 2.0 * math.pi)
        bh = rng.uniform(0.095, 0.275)
        lean = rng.uniform(0.06, 0.16)
        bw = rng.uniform(0.0055, 0.011)
        ca, sa = math.cos(az), math.sin(az)
        rx, ry = -sa * bw, ca * bw
        v0 = bm.verts.new((px - rx, py - ry, -0.005))
        v1 = bm.verts.new((px + rx, py + ry, -0.005))
        v2 = bm.verts.new((px + ca * lean, py + sa * lean, bh))
        try:
            f = bm.faces.new((v0, v1, v2))
            f.material_index = 1 if i % 4 == 0 else 0
            f.smooth = True
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(gold_mat)
    me.materials.append(sage_mat)
    return me


def _build_thyme_cushion_mesh(name: str, seed: int, leaf_mat: bpy.types.Material, bloom_mat: bpy.types.Material) -> bpy.types.Mesh:
    """Low mounded Mediterranean creeping-thyme cushion (~0.75 m wide, 0.10 m tall) with silvery-sage
    foliage pads and tiny dusty-mauve summer blooms for St Paul's dry gravel/meadow gardens."""
    rng = random.Random(seed)
    bm = bmesh.new()
    for i in range(28):
        r = math.sqrt(rng.random()) * 0.36
        a = rng.uniform(0.0, 2.0 * math.pi)
        px, py = math.cos(a) * r, math.sin(a) * r
        pz = 0.02 + 0.075 * max(0.0, 1.0 - (r / 0.40) ** 2)
        cr = rng.uniform(0.06, 0.115)
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
        is_bloom = (i % 3 == 0)
        for v in ret["verts"]:
            v.co.x = px + v.co.x * cr * rng.uniform(0.85, 1.2)
            v.co.y = py + v.co.y * cr * rng.uniform(0.85, 1.2)
            v.co.z = pz + v.co.z * cr * 0.48
        for v in ret["verts"]:
            for f in v.link_faces:
                f.material_index = 1 if is_bloom else 0
                f.smooth = False
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(leaf_mat)
    me.materials.append(bloom_mat)
    return me


def _add_planting_bed(
    name: str,
    cx: float,
    cy: float,
    length: float,
    width: float,
    rot_z: float,
    mats: MaterialPalette,
    perennial_meshes: list[bpy.types.Mesh],
    mulch_chip_mat: bpy.types.Material,
    dry_leaf_mat: bpy.types.Material,
    coll: bpy.types.Collection,
    rng: random.Random,
    curb_h: float = 0.24,
) -> None:
    """Dressed Portland/granite rain garden with undulating mounded soil/mulch, scattered 3D bark
    woodchips & curled fallen plane leaves, and layered multi-species perennials."""
    cr, sr = math.cos(rot_z), math.sin(rot_z)
    wall_t = 0.22
    add_box(f"{name}_KerbN", (length, wall_t, curb_h), (cx - sr * (width * 0.5 - wall_t * 0.5), cy + cr * (width * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbS", (length, wall_t, curb_h), (cx + sr * (width * 0.5 - wall_t * 0.5), cy - cr * (width * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbW", (wall_t, width - wall_t * 1.8, curb_h), (cx - cr * (length * 0.5 - wall_t * 0.5), cy - sr * (length * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)
    add_box(f"{name}_KerbE", (wall_t, width - wall_t * 1.8, curb_h), (cx + cr * (length * 0.5 - wall_t * 0.5), cy + sr * (length * 0.5 - wall_t * 0.5), curb_h * 0.5), mats.portland_clean, rot_z=rot_z, bevel=0.015, collection=coll)

    # Undulating mounded soil/mulch surface + 3D woodchips + fallen dry leaves inside the bed!
    soil_z = curb_h - 0.05
    in_l = length - wall_t * 1.85
    in_w = width - wall_t * 1.85
    bm_soil = bmesh.new()
    gx, gy = 10, 5
    grid = []
    for ix in range(gx + 1):
        row = []
        u = ix / float(gx) - 0.5
        for iy in range(gy + 1):
            v = iy / float(gy) - 0.5
            lx, ly = u * in_l, v * in_w
            # Gentle mound toward center + organic soil lumpiness
            mound = 0.045 * max(0.0, 1.0 - (2.0 * u) ** 2 - (2.0 * v) ** 2)
            lump = rng.uniform(-0.016, 0.018)
            wx = cx + lx * cr - ly * sr
            wy = cy + lx * sr + ly * cr
            row.append(bm_soil.verts.new((wx, wy, soil_z + mound + lump)))
        grid.append(row)
    for ix in range(gx):
        for iy in range(gy):
            f = bm_soil.faces.new((grid[ix][iy], grid[ix + 1][iy], grid[ix + 1][iy + 1], grid[ix][iy + 1]))
            f.material_index = 0
            f.smooth = True

    # Scatter 3D bark woodchips & curled dry fallen plane leaves right across the mulch!
    for _ in range(42):
        lx = rng.uniform(-0.46 * in_l, 0.46 * in_l)
        ly = rng.uniform(-0.46 * in_w, 0.46 * in_w)
        wx = cx + lx * cr - ly * sr
        wy = cy + lx * sr + ly * cr
        ang = rng.uniform(0.0, 2.0 * math.pi)
        ret = bmesh.ops.create_cube(bm_soil, size=1.0)
        sx, sy, sz = rng.uniform(0.03, 0.075), rng.uniform(0.015, 0.035), rng.uniform(0.008, 0.018)
        ca, sa = math.cos(ang), math.sin(ang)
        for v in ret["verts"]:
            x0, y0, z0 = v.co.x * sx, v.co.y * sy, v.co.z * sz
            v.co = Vector((wx + x0 * ca - y0 * sa, wy + x0 * sa + y0 * ca, soil_z + 0.015 + z0))
            for f in v.link_faces:
                f.material_index = 1

    for _ in range(28):
        lx = rng.uniform(-0.46 * in_l, 0.46 * in_l)
        ly = rng.uniform(-0.46 * in_w, 0.46 * in_w)
        wx = cx + lx * cr - ly * sr
        wy = cy + lx * sr + ly * cr
        _bm_add_palmate_plane_leaf(
            bm_soil, wx, wy, soil_z + 0.022,
            size=rng.uniform(0.08, 0.14),
            yaw=rng.uniform(0.0, 2.0 * math.pi),
            pitch=rng.uniform(-0.18, 0.18),
            roll=rng.uniform(-0.22, 0.22),
            mat_idx=2, cup_scale=1.6,
        )

    bmesh.ops.recalc_face_normals(bm_soil, faces=bm_soil.faces)
    me_soil = bpy.data.meshes.new(f"{name}_Soil")
    bm_soil.to_mesh(me_soil)
    bm_soil.free()
    me_soil.materials.append(mats.soil_mulch)
    me_soil.materials.append(mulch_chip_mat)
    me_soil.materials.append(dry_leaf_mat)
    o_soil = bpy.data.objects.new(f"{name}_Soil", me_soil)
    link_obj(o_soil, coll)

    # Dense layered perennial clusters around tree pit (keeping central trunk root flare visible!)
    nx = max(3, int(round((length - 0.5) / 0.65)))
    ny = max(2, int(round((width - 0.4) / 0.62)))
    for ix in range(nx):
        for iy in range(ny):
            lx = -0.5 * (length - 0.70) + (length - 0.70) * (ix + 0.5) / nx + rng.uniform(-0.16, 0.16)
            ly = -0.5 * (width - 0.58) + (width - 0.58) * (iy + 0.5) / ny + rng.uniform(-0.14, 0.14)
            if math.hypot(lx, ly) < 0.78:
                continue
            wx = cx + lx * cr - ly * sr
            wy = cy + lx * sr + ly * cr
            gmesh = rng.choice(perennial_meshes)
            gobj = bpy.data.objects.new(f"{name}_Plant_{ix}_{iy}", gmesh)
            gobj.location = (wx, wy, soil_z - 0.01)
            gobj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
            sc = rng.uniform(0.78, 1.24)
            gobj.scale = (sc, sc, rng.uniform(0.76, 1.22))
            link_obj(gobj, coll)


def _add_fallen_leaves(
    spots: list[tuple[float, float]],
    dry_leaf_mat: bpy.types.Material,
    coll: bpy.types.Collection,
    rng: random.Random,
) -> None:
    """Scatter drifted clusters of curled 3D palmate fallen dry plane leaves around kerbs and tree pits."""
    bm = bmesh.new()
    for sx, sy in spots:
        for _ in range(24):
            r = rng.uniform(1.1, 3.2)
            a = rng.uniform(0.0, 2.0 * math.pi)
            lx = sx + math.cos(a) * r
            ly = sy + math.sin(a) * r
            _bm_add_palmate_plane_leaf(
                bm, lx, ly, 0.010,
                size=rng.uniform(0.075, 0.135),
                yaw=rng.uniform(0.0, 2.0 * math.pi),
                pitch=rng.uniform(-0.12, 0.14),
                roll=rng.uniform(-0.16, 0.16),
                mat_idx=0, cup_scale=1.5,
            )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("FallenPlaneLeaves")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(dry_leaf_mat)
    obj = bpy.data.objects.new("FallenPlaneLeaves", mesh)
    link_obj(obj, coll)


def _make_dry_leaf_mat(name: str = "dry_fallen_leaves") -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 6.5
    nt.links.new(geom.outputs["Position"], n.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (0.14, 0.095, 0.042, 1.0)  # weathered dark brown fallen leaf
    mix.inputs["B"].default_value = (0.32, 0.215, 0.085, 1.0)  # sun-bleached golden-tan plane leaf
    nt.links.new(n.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.80
    return m


def _make_simple_mat(name: str, rgb: tuple[float, float, float], rough: float = 0.82) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    return m


# ---------- Main Urban Forest Builder ----------

def build_foliage(
    mats: MaterialPalette,
    walbrook_line: LineString | None = None,
    clip: str = "A",
) -> tuple[bpy.types.Collection, list[tuple[float, float, float]]]:
    """Build photorealistic instanced London planes & Mediterranean trees (with Hero/Mid LOD),
    mounded mulched planting beds with 4 perennial species, fallen leaf drift, and Clip C 3D turf."""
    coll = get_collection("UrbanForest")
    clip_u = clip.upper()
    rng = random.Random(23003 if clip_u == "A" else (23011 if clip_u == "B" else 23017))
    obstacles: list[tuple[float, float, float]] = []

    # 1. Hero & Mid LOD instanced botanical tree prototypes (multi-seed variants per species so no two trees silhouette-match!)
    proto_plane_hero_a = _build_london_plane_mesh("Proto_LondonPlane_HeroA", 101, height=17.8, crown_r=6.9, bark_mat=mats.bark_london_plane, leaf_mat=mats.leaf_london_plane, hero=True)
    proto_plane_hero_b = _build_london_plane_mesh("Proto_LondonPlane_HeroB", 202, height=19.2, crown_r=7.5, bark_mat=mats.bark_london_plane, leaf_mat=mats.leaf_london_plane, hero=True)
    proto_plane_mid = _build_london_plane_mesh("Proto_LondonPlane_Mid", 255, height=18.2, crown_r=7.0, bark_mat=mats.bark_london_plane, leaf_mat=mats.leaf_london_plane, hero=False)

    proto_pine_a = _build_stone_pine_mesh("Proto_StonePineA", 303, height=10.8, crown_r=4.8, bark_mat=mats.bark_stone_pine, leaf_mat=mats.leaf_stone_pine)
    proto_pine_b = _build_stone_pine_mesh("Proto_StonePineB", 349, height=11.6, crown_r=5.2, bark_mat=mats.bark_stone_pine, leaf_mat=mats.leaf_stone_pine)
    proto_holm_a = _build_holm_oak_mesh("Proto_HolmOakA", 404, height=9.0, crown_r=4.1, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_holm_oak)
    proto_holm_b = _build_holm_oak_mesh("Proto_HolmOakB", 457, height=8.4, crown_r=3.8, bark_mat=mats.bark_mediterranean, leaf_mat=mats.leaf_holm_oak)
    proto_olive_a = _build_olive_mesh("Proto_OliveA", 505, height=5.2, crown_r=2.8, bark_mat=mats.bark_olive, leaf_mat=mats.leaf_olive)
    proto_olive_b = _build_olive_mesh("Proto_OliveB", 563, height=4.8, crown_r=2.6, bark_mat=mats.bark_olive, leaf_mat=mats.leaf_olive)
    proto_pine = proto_pine_a
    proto_holm = proto_holm_a
    proto_olive = proto_olive_a

    # Perennial & mulch materials
    dry_leaf_mat = _make_dry_leaf_mat("dry_fallen_leaves")
    mulch_chip_mat = _make_simple_mat("bark_woodchips", (0.095, 0.068, 0.044), rough=0.90)
    straw_mat = _make_simple_mat("dry_grass_straw", (0.24, 0.21, 0.095), rough=0.84)
    lav_mat = _make_simple_mat("lavender_bloom", (0.20, 0.16, 0.34), rough=0.76)

    perennial_meshes = [
        _build_feathery_grass_mesh("Proto_Sedge_A", 601, radius=0.50, height=0.52, leaf_mat=mats.leaf_rain_garden, straw_mat=straw_mat),
        _build_lavender_bush_mesh("Proto_Lavender", 602, leaf_mat=mats.leaf_olive, flower_mat=lav_mat),
        _build_broadleaf_perennial_mesh("Proto_Acanthus", 603, leaf_mat=mats.leaf_london_plane),
        _build_feathery_grass_mesh("Proto_Sedge_B", 604, radius=0.44, height=0.42, leaf_mat=mats.leaf_olive, straw_mat=straw_mat),
    ]

    # Reference clip camera anchor for Hero vs Mid LOD selection on London planes
    focus_xy = (0.0, 10.0) if clip_u == "A" else ((-310.0, 76.0) if clip_u == "B" else (-580.0, 106.0))

    def _plane_lod(tx: float, ty: float, variant: int) -> bpy.types.Mesh:
        if math.hypot(tx - focus_xy[0], ty - focus_xy[1]) < 68.0:
            return proto_plane_hero_a if variant == 0 else proto_plane_hero_b
        return proto_plane_mid

    if clip_u == "A":
        beds = [
            ("RainGarden_Threadneedle_W", 23.5, 25.0, 5.4, 2.4, 24.5, 0.24),
            ("RainGarden_Threadneedle_E", 48.0, 35.8, 5.8, 2.4, 24.5, 0.24),
            ("RainGarden_Cornhill_W", 23.0, -2.5, 5.8, 2.4, -8.0, 0.26),
            ("RainGarden_Cornhill_E", 51.5, 8.2, 4.6, 2.1, -6.0, 0.24),
            ("RainGarden_Walbrook_E", -9.5, -11.4, 5.0, 2.0, -22.0, 0.20),
            ("RainGarden_Walbrook_W", -46.5, -5.8, 5.0, 2.0, 12.0, 0.20),
            ("RainGarden_Princes_E", -17.5, 11.2, 4.2, 1.8, -10.0, 0.22),
            ("RainGarden_Princes_W", -34.5, 11.4, 5.2, 2.0, -7.0, 0.22),
            ("RainGarden_PoultryMouth_N", -54.0, 12.6, 4.4, 1.9, -14.0, 0.22),
            ("RainGarden_QueenVic_S", -66.5, -0.5, 5.6, 2.4, -18.0, 0.24),
            ("RainGarden_Poultry_MidN", -84.0, 19.2, 4.2, 1.7, -15.0, 0.22),
            ("RainGarden_Poultry_FarN", -104.5, 24.6, 4.4, 1.7, -15.0, 0.22),
        ]
        trees = [
            ("Tree_LondonPlane_Threadneedle_W", _plane_lod(24.2, 25.2, 0), 24.2, 25.2, 0.96, 15.0),
            ("Tree_LondonPlane_Threadneedle_E", _plane_lod(48.4, 36.0, 1), 48.4, 36.0, 1.02, 112.0),
            ("Tree_LondonPlane_PrincesNorth", _plane_lod(-10.5, 28.5, 0), -10.5, 28.5, 1.00, 210.0),
            ("Tree_LondonPlane_QueenVic", _plane_lod(-66.8, -0.4, 1), -66.8, -0.4, 0.95, 48.0),
            ("Tree_LondonPlane_LombardS", _plane_lod(14.5, -24.5, 0), 14.5, -24.5, 0.98, 165.0),
            ("Tree_LondonPlane_CornhillFar", _plane_lod(69.5, -4.2, 1), 69.5, -4.2, 0.94, 290.0),
            ("Tree_StonePine_CornhillCorner", proto_pine, 22.8, -0.4, 0.86, 25.0),
            ("Tree_StonePine_WalbrookSE", proto_pine, 4.5, -14.8, 0.94, 140.0),
            ("Tree_StonePine_PoultryMouth", proto_pine, -54.2, 12.7, 0.90, 68.0),
            ("Tree_StonePine_PoultryFar", proto_pine, -104.5, 24.6, 0.95, 200.0),
            ("Tree_HolmOak_MansionHouseSt", proto_holm, -34.5, 11.4, 0.92, 40.0),
            ("Tree_HolmOak_RoyalExchS", proto_holm, 51.6, 8.2, 0.92, 155.0),
            ("Tree_HolmOak_WalbrookW", proto_holm, -46.5, -5.8, 0.88, 260.0),
            ("Tree_HolmOak_PoultryMid", proto_holm, -84.0, 19.2, 0.86, 95.0),
            ("Tree_Olive_WalbrookE", proto_olive, -9.5, -11.4, 0.98, 18.0),
            ("Tree_Olive_PrincesE", proto_olive, -17.5, 11.2, 0.90, 132.0),
            ("Tree_Olive_No1PoultryCorner", proto_olive, -72.0, 1.8, 0.94, 240.0),
        ]
    elif clip_u == "B":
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
            ("Tree_LondonPlane_BowChyd", _plane_lod(-335.0, 67.2, 0), -335.0, 67.2, 0.96, 35.0),
            ("Tree_LondonPlane_CheapW_S2", _plane_lod(-409.5, 93.8, 1), -409.5, 93.8, 0.95, 145.0),
            ("Tree_LondonPlane_CheapW_N2", _plane_lod(-405.0, 106.0, 0), -405.0, 106.0, 0.95, 220.0),
            ("Tree_LondonPlane_CheapFar_S", _plane_lod(-436.0, 102.2, 1), -436.0, 102.2, 0.96, 80.0),
            ("Tree_LondonPlane_CheapE_S", _plane_lod(-268.0, 56.8, 0), -268.0, 56.8, 0.92, 18.0),
            ("Tree_StonePine_BowChydS", proto_pine, -338.5, 55.0, 0.95, 110.0),
            ("Tree_StonePine_CheapW_N1", proto_pine, -340.5, 89.2, 0.88, 260.0),
            ("Tree_StonePine_CheapFar_N", proto_pine, -428.0, 112.0, 0.94, 42.0),
            ("Tree_HolmOak_CheapE_N", proto_holm, -268.0, 68.0, 0.88, 70.0),
            ("Tree_HolmOak_CheapMidN2", proto_holm, -324.0, 86.2, 0.82, 305.0),
            ("Tree_Olive_CheapMidN1", proto_olive, -294.0, 77.2, 0.92, 24.0),
            ("Tree_Olive_BowDoorE", proto_olive, -306.5, 65.5, 0.88, 138.0),
            ("Tree_Olive_BowDoorW", proto_olive, -327.0, 70.8, 0.90, 245.0),
            ("Tree_Olive_CheapUnderSailS", proto_olive, -364.0, 81.2, 0.94, 15.0),
            ("Tree_Olive_CheapUnderSailN", proto_olive, -378.0, 98.2, 0.92, 195.0),
        ]
    elif clip_u == "C":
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
            ("Tree_LondonPlane_GateLeft", _plane_lod(-561.2, 107.0, 0), -561.2, 107.0, 0.94, 28.0),
            ("Tree_LondonPlane_EastLawn", _plane_lod(-555.8, 96.5, 1), -555.8, 96.5, 0.96, 145.0),
            ("Tree_LondonPlane_GateRight", _plane_lod(-568.8, 121.8, 0), -568.8, 121.8, 0.96, 210.0),
            ("Tree_LondonPlane_NorthLawn1", _plane_lod(-576.2, 113.6, 1), -576.2, 113.6, 0.92, 65.0),
            ("Tree_LondonPlane_NorthLawn2", _plane_lod(-592.8, 112.6, 0), -592.8, 112.6, 0.94, 185.0),
            ("Tree_LondonPlane_NorthLawn3", _plane_lod(-617.5, 109.8, 1), -617.5, 109.8, 0.96, 305.0),
            ("Tree_LondonPlane_NorthFar", _plane_lod(-632.0, 107.5, 0), -632.0, 107.5, 0.96, 40.0),
            ("Tree_LondonPlane_ApseEast", _plane_lod(-571.5, 76.8, 1), -571.5, 76.8, 0.92, 260.0),
            ("Tree_LondonPlane_StPaulsStn", _plane_lod(-534.0, 143.5, 0), -534.0, 143.5, 0.96, 12.0),
            ("Tree_StonePine_NewChgE", proto_pine, -538.4, 101.4, 0.92, 165.0),
            ("Tree_StonePine_ChydWest", proto_pine, -644.0, 105.5, 0.95, 88.0),
            ("Tree_StonePine_PaterN", proto_pine, -584.0, 125.0, 0.90, 215.0),
            ("Tree_HolmOak_ChydLawnW", proto_holm, -634.0, 94.0, 0.88, 240.0),
            ("Tree_HolmOak_ChydApseS", proto_holm, -570.5, 60.5, 0.92, 310.0),
            ("Tree_HolmOak_WCheapN", proto_holm, -524.0, 140.5, 0.88, 115.0),
            ("Tree_Olive_ONCGarden", proto_olive, -526.0, 114.5, 0.96, 35.0),
            ("Tree_Olive_MidLawn", proto_olive, -586.5, 92.2, 0.94, 150.0),
            ("Tree_Olive_CrossLawn", proto_olive, -614.5, 86.5, 0.92, 260.0),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    for bname, cx, cy, length, width, rot_deg, curb_h in beds:
        _add_planting_bed(
            bname, cx, cy, length, width, math.radians(rot_deg), mats,
            perennial_meshes, mulch_chip_mat, dry_leaf_mat, coll, rng, curb_h=curb_h,
        )
        obstacles.append((cx, cy, max(length, width) * 0.55 + 0.4))

    fallen_spots: list[tuple[float, float]] = []
    for ti, (tname, proto, tx, ty, sc, rot_deg) in enumerate(trees):
        if proto is proto_pine_a and (ti % 2 == 1):
            proto = proto_pine_b
        elif proto is proto_holm_a and (ti % 2 == 1):
            proto = proto_holm_b
        elif proto is proto_olive_a and (ti % 2 == 1):
            proto = proto_olive_b
        obj = bpy.data.objects.new(tname, proto)
        obj.location = (tx, ty, 0.16)
        # Subtle organic trunk lean + non-uniform crown aspect ratio per tree instance
        lean_x = math.radians(rng.uniform(-2.2, 2.2))
        lean_y = math.radians(rng.uniform(-2.2, 2.2))
        obj.rotation_euler = (lean_x, lean_y, math.radians(rot_deg + rng.uniform(-14.0, 14.0)))
        sx = sc * rng.uniform(0.90, 1.12)
        sy = sc * rng.uniform(0.90, 1.12)
        sz = sc * rng.uniform(0.92, 1.10)
        obj.scale = (sx, sy, sz)
        link_obj(obj, coll)
        obstacles.append((tx, ty, 1.45))
        fallen_spots.append((tx, ty))

    _add_fallen_leaves(fallen_spots[:10], dry_leaf_mat, coll, rng)

    # Clip C: dry summer-gold meadow, creeping thyme cushions & lavender gravel borders at St Paul's!
    if clip_u == "C":
        meadow_gold_mat = _make_simple_mat("meadow_summer_gold", (0.36, 0.28, 0.125), rough=0.84)
        meadow_wheat_mat = _make_simple_mat("meadow_pale_wheat", (0.44, 0.36, 0.185), rough=0.86)
        thyme_leaf_mat = _make_simple_mat("creeping_thyme_leaf", (0.115, 0.14, 0.088), rough=0.82)
        thyme_bloom_mat = _make_simple_mat("creeping_thyme_bloom", (0.24, 0.14, 0.23), rough=0.78)
        dry_sedge_mesh = _build_feathery_grass_mesh("Proto_DryMeadowSedge", 611, radius=0.46, height=0.46, leaf_mat=meadow_gold_mat, straw_mat=meadow_wheat_mat)
        thyme_mesh = _build_thyme_cushion_mesh("Proto_CreepingThyme", 612, leaf_mat=thyme_leaf_mat, bloom_mat=thyme_bloom_mat)

        border_runs = (
            ((-575.5, 102.4), (-599.5, 100.6), 34),
            ((-563.8, 108.5), (-571.8, 101.2), 18),
            ((-568.5, 98.5), (-576.0, 86.5), 18),
            ((-571.8, 109.2), (-604.0, 108.2), 34),
            ((-600.2, 100.0), (-595.0, 88.0), 16),
        )
        t_idx = 0
        for (x0, y0), (x1, y1), count in border_runs:
            for k in range(count):
                u = (k + 0.5) / count
                wx = x0 + (x1 - x0) * u + rng.uniform(-0.34, 0.34)
                wy = y0 + (y1 - y0) * u + rng.uniform(-0.34, 0.34)
                gmesh = perennial_meshes[1] if (k % 3 == 0) else (thyme_mesh if k % 3 == 1 else dry_sedge_mesh)
                gobj = bpy.data.objects.new(f"ChurchyardBorderPlant_{t_idx}", gmesh)
                gobj.location = (wx, wy, 0.13)
                gobj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
                sc = rng.uniform(0.75, 1.25)
                gobj.scale = (sc, sc, rng.uniform(0.75, 1.18))
                link_obj(gobj, coll)
                t_idx += 1

        # Instanced 3D dry summer-gold meadow grass tufts & creeping-thyme cushions across St Paul's lawns!
        turf_a = _build_lawn_turf_patch_mesh("Proto_MeadowPatch_A", 701, meadow_gold_mat, meadow_wheat_mat)
        turf_b = _build_lawn_turf_patch_mesh("Proto_MeadowPatch_B", 702, meadow_wheat_mat, thyme_leaf_mat)
        lawn_zones = (
            (-599.0, -576.0, 88.5, 101.8, 460),
            (-572.0, -560.5, 90.0, 103.0, 200),
            (-614.0, -601.5, 85.0, 96.0, 160),
            (-605.0, -572.0, 108.5, 114.5, 220),
        )
        blankets = ((-589.5, 95.8), (-566.5, 95.0), (-608.5, 89.5), (-583.5, 112.2))
        ti = 0
        for x0, x1, y0, y1, count in lawn_zones:
            for _ in range(count):
                gx = rng.uniform(x0, x1)
                gy = rng.uniform(y0, y1)
                if any(math.hypot(gx - bx, gy - by) < 1.20 for bx, by in blankets):
                    continue
                # Leave natural pale gravel pockets clear of tall meadow grass!
                if math.sin(gx * 0.42) * math.cos(gy * 0.42) > 0.56:
                    continue
                if ti % 9 == 0:
                    tobj = bpy.data.objects.new(f"MeadowThyme_{ti}", thyme_mesh)
                    sc = rng.uniform(0.80, 1.35)
                else:
                    tobj = bpy.data.objects.new(f"LawnMeadow_{ti}", turf_a if ti % 2 == 0 else turf_b)
                    sc = rng.uniform(0.85, 1.40)
                tobj.location = (gx, gy, 0.115)
                tobj.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
                tobj.scale = (sc, sc, rng.uniform(0.75, 1.30))
                link_obj(tobj, coll)
                ti += 1

    print(f"Built {len(trees)} mature instanced 2300 trees (Hero/Mid LOD) and {len(beds)} mulched planting beds (clip {clip_u})", flush=True)
    return coll, obstacles
