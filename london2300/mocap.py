"""Pure-NumPy CMU Motion Capture BVH loader and seamless cyclic gait extractor.

Parses unrestricted CMU Graphics Lab Motion Capture BVH files (MotionBuilder conversion by
Bruce Hahne), runs forward kinematics to compute real 3D world joint positions & orientations,
automatically isolates a clean 2-step (left+right) walking stride cycle, aligns travel heading
to character-local `-Y` forward (`+X` left, `+Z` up), normalizes scale by leg length, and
exposes fast phase-interpolated gait samples for MakeHuman characters of any height or build.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from .human_assets import CMU_BVH_CLIPS, ensure_human_assets


def _rot_x(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((*a.shape, 3, 3), dtype=np.float64)
    r[..., 0, 0] = 1.0
    r[..., 1, 1] = c
    r[..., 1, 2] = -s
    r[..., 2, 1] = s
    r[..., 2, 2] = c
    return r


def _rot_y(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((*a.shape, 3, 3), dtype=np.float64)
    r[..., 0, 0] = c
    r[..., 0, 2] = s
    r[..., 1, 1] = 1.0
    r[..., 2, 0] = -s
    r[..., 2, 2] = c
    return r


def _rot_z(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((*a.shape, 3, 3), dtype=np.float64)
    r[..., 0, 0] = c
    r[..., 0, 1] = -s
    r[..., 1, 0] = s
    r[..., 1, 1] = c
    r[..., 2, 2] = 1.0
    return r


def _euler_to_mat(vals_deg: np.ndarray, order: list[str]) -> np.ndarray:
    """Compose intrinsic BVH channel rotations in listed order: R = R0 @ R1 @ R2."""
    r = np.broadcast_to(np.eye(3, dtype=np.float64), (len(vals_deg), 3, 3)).copy()
    for ch_idx, ch in enumerate(order):
        ang = np.deg2rad(vals_deg[:, ch_idx])
        if ch == "Xrotation":
            r = r @ _rot_x(ang)
        elif ch == "Yrotation":
            r = r @ _rot_y(ang)
        elif ch == "Zrotation":
            r = r @ _rot_z(ang)
    return r


@dataclass
class WalkCycle:
    """Normalized cyclic 2-step walking gait extracted from a real CMU BVH recording.

    All positions are normalized by the subject's leg length (hip-to-ankle = 1.0) in character
    local coordinates (`+X` left, `-Y` forward, `+Z` up) so any MakeHuman character scales the
    motion to its own morphed leg length without foot sliding or joint popping.
    """

    name: str
    n_samples: int
    stride_per_leg_len: float  # Full 2-step cycle distance divided by subject leg length
    # Shapes (n_samples, 3): normalized local displacements relative to neutral standing
    hips_delta: np.ndarray     # (dx_sway, dy_surge, dz_bob)
    foot_l: np.ndarray         # left ankle position relative to neutral left ankle
    foot_r: np.ndarray         # right ankle position relative to neutral right ankle
    foot_l_pitch: np.ndarray   # (n_samples,) foot sagittal pitch (rad, + = toe up / heel strike)
    foot_r_pitch: np.ndarray
    hand_l: np.ndarray         # left wrist position relative to left shoulder (normalized by arm len)
    hand_r: np.ndarray         # right wrist position relative to right shoulder (normalized by arm len)
    elbow_l: np.ndarray        # left elbow direction hint relative to left shoulder
    elbow_r: np.ndarray
    # Spine / pelvis / head Euler angles (n_samples, 3) in radians: (pitch_X, roll_Y, yaw_Z)
    pelvis_euler: np.ndarray
    chest_euler: np.ndarray
    head_euler: np.ndarray

    def sample(self, u: float) -> dict:
        """Linearly interpolate the cyclic gait at normalized phase `u` in [0, 1)."""
        uf = (u % 1.0) * self.n_samples
        i0 = int(math.floor(uf)) % self.n_samples
        i1 = (i0 + 1) % self.n_samples
        w1 = uf - math.floor(uf)
        w0 = 1.0 - w1
        return {
            "hips_delta": self.hips_delta[i0] * w0 + self.hips_delta[i1] * w1,
            "foot_l": self.foot_l[i0] * w0 + self.foot_l[i1] * w1,
            "foot_r": self.foot_r[i0] * w0 + self.foot_r[i1] * w1,
            "foot_l_pitch": float(self.foot_l_pitch[i0] * w0 + self.foot_l_pitch[i1] * w1),
            "foot_r_pitch": float(self.foot_r_pitch[i0] * w0 + self.foot_r_pitch[i1] * w1),
            "hand_l": self.hand_l[i0] * w0 + self.hand_l[i1] * w1,
            "hand_r": self.hand_r[i0] * w0 + self.hand_r[i1] * w1,
            "elbow_l": self.elbow_l[i0] * w0 + self.elbow_l[i1] * w1,
            "elbow_r": self.elbow_r[i0] * w0 + self.elbow_r[i1] * w1,
            "pelvis_euler": self.pelvis_euler[i0] * w0 + self.pelvis_euler[i1] * w1,
            "chest_euler": self.chest_euler[i0] * w0 + self.chest_euler[i1] * w1,
            "head_euler": self.head_euler[i0] * w0 + self.head_euler[i1] * w1,
        }


def _parse_bvh(path: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """Parse a BVH file and run full forward kinematics.
    Returns `(positions, rotations, frame_time)` where `positions[name]` has shape `(F, 3)` and
    `rotations[name]` has shape `(F, 3, 3)` in Blender-aligned axes (`+X` left, `-Y` forward, `+Z` up)."""
    with open(path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    joints: list[dict] = []
    stack: list[int] = []
    ch_cursor = 0
    in_end_site = False
    motion_idx = 0

    for i, ln in enumerate(lines):
        if ln == "MOTION":
            motion_idx = i
            break
        if ln.startswith(("ROOT ", "JOINT ")):
            name = ln.split()[1]
            parent = stack[-1] if stack else -1
            idx = len(joints)
            joints.append({
                "name": name,
                "parent": parent,
                "offset": np.zeros(3, dtype=np.float64),
                "pos_ch": [],
                "rot_ch": [],
                "ch_start": ch_cursor,
                "n_ch": 0,
            })
            stack.append(idx)
            in_end_site = False
        elif ln.startswith("End Site"):
            in_end_site = True
        elif ln.startswith("OFFSET ") and not in_end_site and stack:
            joints[stack[-1]]["offset"] = np.array([float(x) for x in ln.split()[1:4]], dtype=np.float64)
        elif ln.startswith("CHANNELS ") and not in_end_site and stack:
            toks = ln.split()
            n_ch = int(toks[1])
            chs = toks[2 : 2 + n_ch]
            j = joints[stack[-1]]
            j["ch_start"] = ch_cursor
            j["n_ch"] = n_ch
            for k, c in enumerate(chs):
                if c.endswith("position"):
                    j["pos_ch"].append((k, c))
                elif c.endswith("rotation"):
                    j["rot_ch"].append((k, c))
            ch_cursor += n_ch
        elif ln == "}":
            if in_end_site:
                in_end_site = False
            elif stack:
                stack.pop()

    frame_time = 1.0 / 120.0
    data_start = motion_idx + 1
    for i in range(motion_idx + 1, min(motion_idx + 6, len(lines))):
        if lines[i].startswith("Frame Time:"):
            frame_time = float(lines[i].split(":")[1].strip())
            data_start = i + 1
            break

    data = np.array([[float(x) for x in ln.split()] for ln in lines[data_start:]], dtype=np.float64)
    n_frames = len(data)

    # Basis conversion from BVH (+X left, +Y up, +Z forward) to Blender (+X left, -Y forward, +Z up)
    r_conv = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)

    world_pos: list[np.ndarray] = []
    world_rot: list[np.ndarray] = []
    pos_map: dict[str, np.ndarray] = {}
    rot_map: dict[str, np.ndarray] = {}

    for j in joints:
        s = j["ch_start"]
        if j["rot_ch"]:
            idxs = [s + k for k, _ in j["rot_ch"]]
            names = [c for _, c in j["rot_ch"]]
            r_loc = _euler_to_mat(data[:, idxs], names)
        else:
            r_loc = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, 3, 3)).copy()

        off = np.broadcast_to(j["offset"], (n_frames, 3)).copy()
        if j["pos_ch"]:
            for k, c in j["pos_ch"]:
                ax = 0 if c == "Xposition" else (1 if c == "Yposition" else 2)
                off[:, ax] += data[:, s + k]

        p_idx = j["parent"]
        if p_idx < 0:
            wp = off
            wr = r_loc
        else:
            wp = world_pos[p_idx] + np.einsum("fij,fj->fi", world_rot[p_idx], off)
            wr = world_rot[p_idx] @ r_loc

        world_pos.append(wp)
        world_rot.append(wr)

        # Convert to Blender space
        pos_map[j["name"]] = (r_conv @ wp.T).T
        rot_map[j["name"]] = np.einsum("ij,fjk,lk->fil", r_conv, wr, r_conv)

    return pos_map, rot_map, frame_time


def _rot_to_small_euler(r_rel: np.ndarray) -> np.ndarray:
    """Extract small-angle (pitch_X, roll_Y, yaw_Z) in radians from `(F, 3, 3)` rotation matrices."""
    pitch = np.arctan2(r_rel[:, 2, 1], r_rel[:, 2, 2])
    roll = np.arcsin(np.clip(-r_rel[:, 2, 0], -1.0, 1.0))
    yaw = np.arctan2(r_rel[:, 1, 0], r_rel[:, 0, 0])
    return np.column_stack([pitch, roll, yaw])


def _extract_walk_cycle(name: str, bvh_path: str, n_out: int = 96) -> WalkCycle:
    pos, rot, _ = _parse_bvh(bvh_path)

    hips = pos["Hips"]
    lf = pos["LeftFoot"]
    rf = pos["RightFoot"]
    lt = pos["LeftToeBase"]
    rt = pos["RightToeBase"]
    lu = pos["LeftUpLeg"]
    ll = pos["LeftLeg"]
    ru = pos["RightUpLeg"]
    rl = pos["RightLeg"]
    ls = pos["LeftArm"]
    le = pos["LeftForeArm"]
    lh = pos["LeftHand"]
    rs = pos["RightArm"]
    re_ = pos["RightForeArm"]
    rh = pos["RightHand"]

    # Skip frame 0-1 (T-pose in Bruce Hahne 2010 CMU BVH) and trim margins
    n_tot = len(hips)
    f_lo = min(20, n_tot // 6)
    f_hi = max(f_lo + 40, n_tot - 15)

    # Compute average horizontal travel direction across [f_lo, f_hi] and rotate into -Y forward
    disp = hips[f_hi - 1, :2] - hips[f_lo, :2]
    travel_len = float(np.hypot(disp[0], disp[1]))
    if travel_len > 1e-3:
        # We want disp to align with (0, -1): current heading angle from -Y is atan2(dx, -dy)
        yaw_align = math.atan2(disp[0], -disp[1])
    else:
        yaw_align = 0.0
    r_align = _rot_z(np.array([-yaw_align]))[0]

    def _align_p(arr: np.ndarray) -> np.ndarray:
        return (r_align @ arr.T).T

    def _align_r(arr: np.ndarray) -> np.ndarray:
        return np.einsum("ij,fjk->fik", r_align, arr)

    hips = _align_p(hips)
    lf, rf = _align_p(lf), _align_p(rf)
    lt, rt = _align_p(lt), _align_p(rt)
    lu, ll = _align_p(lu), _align_p(ll)
    ru, rl = _align_p(ru), _align_p(rl)
    ls, le, lh = _align_p(ls), _align_p(le), _align_p(lh)
    rs, re_, rh = _align_p(rs), _align_p(re_), _align_p(rh)

    # Measure subject leg length & arm length in BVH units (exact scale invariant!)
    leg_len = float(
        0.5 * (
            np.median(np.linalg.norm(ll - lu, axis=1) + np.linalg.norm(lf - ll, axis=1))
            + np.median(np.linalg.norm(rl - ru, axis=1) + np.linalg.norm(rf - rl, axis=1))
        )
    )
    arm_len = float(
        0.5 * (
            np.median(np.linalg.norm(le - ls, axis=1) + np.linalg.norm(lh - le, axis=1))
            + np.median(np.linalg.norm(re_ - rs, axis=1) + np.linalg.norm(rh - re_, axis=1))
        )
    )
    leg_len = max(leg_len, 1e-4)
    arm_len = max(arm_len, 1e-4)

    # Detect two consecutive left-foot forward swing peaks (heel strikes) where -(lf_y - hips_y) is maximal
    lf_fwd = -(lf[:, 1] - hips[:, 1])
    # Smooth lightly to find robust stride peaks
    kernel = np.ones(7) / 7.0
    lf_s = np.convolve(lf_fwd, kernel, mode="same")
    peaks: list[int] = []
    for k in range(f_lo + 8, f_hi - 8):
        if lf_s[k] > 0.10 * leg_len and lf_s[k] >= lf_s[k - 1] and lf_s[k] > lf_s[k + 1]:
            if not peaks or (k - peaks[-1]) > 55:
                peaks.append(k)
            elif lf_s[k] > lf_s[peaks[-1]]:
                peaks[-1] = k

    if len(peaks) >= 2:
        # Pick the cleanest consecutive pair in the middle of the clip
        mid = len(peaks) // 2
        i0 = peaks[max(0, mid - 1)]
        i1 = peaks[max(1, mid)]
    else:
        i0 = f_lo
        i1 = min(f_hi - 1, f_lo + 120)

    # Resample [i0..i1] into `n_out` cyclic frames
    t_src = np.linspace(i0, i1, n_out, endpoint=False)
    idx0 = np.floor(t_src).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_tot - 1)
    frac = (t_src - idx0)[:, None]

    def _resamp(arr: np.ndarray) -> np.ndarray:
        return arr[idx0] * (1.0 - frac) + arr[idx1] * frac

    hips_c = _resamp(hips)
    # Remove constant-velocity forward progression along -Y so gait is in-place treadmill space
    stride_vec = hips[i1, :2] - hips[i0, :2]
    stride_dist = float(np.hypot(stride_vec[0], stride_vec[1]))
    u_lin = np.linspace(0.0, 1.0, n_out, endpoint=False)[:, None]
    root_trend = hips[i0, :2][None, :] + u_lin * stride_vec[None, :]

    # Subtract horizontal root trend from hips and feet
    def _treadmill(arr: np.ndarray) -> np.ndarray:
        a = _resamp(arr)
        a[:, :2] -= root_trend
        return a

    hips_t = _treadmill(hips)
    lf_t = _treadmill(lf)
    rf_t = _treadmill(rf)
    lt_t = _treadmill(lt)
    rt_t = _treadmill(rt)

    # Ground floor from lowest ankle height during stance
    z_ankle_floor = float(min(np.percentile(lf_t[:, 2], 8), np.percentile(rf_t[:, 2], 8)))
    z_hips_mean = float(np.mean(hips_t[:, 2]))
    x_hips_mean = float(np.mean(hips_t[:, 0]))
    y_hips_mean = float(np.mean(hips_t[:, 1]))

    hips_delta = np.column_stack([
        (hips_t[:, 0] - x_hips_mean) / leg_len,
        (hips_t[:, 1] - y_hips_mean) / leg_len,
        (hips_t[:, 2] - z_hips_mean) / leg_len,
    ])
    # Feet positions relative to neutral ankle stance (x centred at neutral hip width, y centred at 0, z >= 0)
    lf_x_mean = float(np.mean(lf_t[:, 0]))
    rf_x_mean = float(np.mean(rf_t[:, 0]))
    foot_l = np.column_stack([
        (lf_t[:, 0] - lf_x_mean) / leg_len,
        (lf_t[:, 1] - y_hips_mean) / leg_len,
        np.maximum(0.0, (lf_t[:, 2] - z_ankle_floor) / leg_len),
    ])
    foot_r = np.column_stack([
        (rf_t[:, 0] - rf_x_mean) / leg_len,
        (rf_t[:, 1] - y_hips_mean) / leg_len,
        np.maximum(0.0, (rf_t[:, 2] - z_ankle_floor) / leg_len),
    ])

    # Foot sagittal pitch (toe height - ankle height along forward -Y): + = toe up (heel strike), - = toe down (push-off)
    vec_l = lt_t - lf_t
    vec_r = rt_t - rf_t
    fl_pitch_raw = np.arctan2(vec_l[:, 2], np.maximum(-vec_l[:, 1], 1e-3))
    fr_pitch_raw = np.arctan2(vec_r[:, 2], np.maximum(-vec_r[:, 1], 1e-3))
    # Baseline pitch during mid-stance (flat foot -> 0 rad)
    fl_pitch = np.clip(fl_pitch_raw - float(np.median(fl_pitch_raw)), -0.45, 0.40)
    fr_pitch = np.clip(fr_pitch_raw - float(np.median(fr_pitch_raw)), -0.45, 0.40)

    # Hands & elbows relative to shoulders, normalized by arm length
    ls_c, le_c, lh_c = _resamp(ls), _resamp(le), _resamp(lh)
    rs_c, re_c, rh_c = _resamp(rs), _resamp(re_), _resamp(rh)
    hand_l = (lh_c - ls_c) / arm_len
    hand_r = (rh_c - rs_c) / arm_len
    elbow_l = (le_c - ls_c) / arm_len
    elbow_r = (re_c - rs_c) / arm_len

    # Pelvis, chest, head relative rotations (mean-centered around upright walk posture)
    r_hips = _align_r(rot["Hips"])[idx0]
    r_spine = _align_r(rot.get("Spine1", rot.get("Spine", rot["Hips"])))[idx0]
    r_head = _align_r(rot.get("Head", rot["Hips"]))[idx0]

    def _mean_centered_euler(rmats: np.ndarray, clamp_rad: float = 0.35) -> np.ndarray:
        # Use frame mean orientation as neutral reference so T-pose offsets cancel cleanly
        r_mean = np.mean(rmats, axis=0)
        u_m, _, vt_m = np.linalg.svd(r_mean)
        r0 = u_m @ vt_m
        if np.linalg.det(r0) < 0:
            u_m[:, -1] *= -1
            r0 = u_m @ vt_m
        r_rel = np.einsum("fij,kj->fik", rmats, r0)
        eul = _rot_to_small_euler(r_rel)
        return np.clip(eul, -clamp_rad, clamp_rad)

    pelvis_eul = _mean_centered_euler(r_hips, clamp_rad=0.25)
    chest_eul = _mean_centered_euler(r_spine, clamp_rad=0.25) - pelvis_eul * 0.85
    head_eul = _mean_centered_euler(r_head, clamp_rad=0.20) - (pelvis_eul + chest_eul) * 0.75

    # Smooth cyclic boundary blend across last/first 8 samples so the loop is 100% seamless
    def _make_periodic(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        diff = out[-1] - out[0]
        w = np.linspace(0.0, 1.0, n_out, endpoint=False)
        if out.ndim == 2:
            out -= w[:, None] * diff[None, :]
        else:
            out -= w * diff
        return out

    hips_delta = _make_periodic(hips_delta)
    foot_l = _make_periodic(foot_l)
    foot_r = _make_periodic(foot_r)
    foot_l[:, 2] = np.maximum(0.0, foot_l[:, 2])
    foot_r[:, 2] = np.maximum(0.0, foot_r[:, 2])
    fl_pitch = _make_periodic(fl_pitch)
    fr_pitch = _make_periodic(fr_pitch)
    hand_l = _make_periodic(hand_l)
    hand_r = _make_periodic(hand_r)
    elbow_l = _make_periodic(elbow_l)
    elbow_r = _make_periodic(elbow_r)
    pelvis_eul = _make_periodic(pelvis_eul)
    chest_eul = _make_periodic(chest_eul)
    head_eul = _make_periodic(head_eul)

    return WalkCycle(
        name=name,
        n_samples=n_out,
        stride_per_leg_len=max(1.25, min(2.15, stride_dist / leg_len)),
        hips_delta=hips_delta,
        foot_l=foot_l,
        foot_r=foot_r,
        foot_l_pitch=fl_pitch,
        foot_r_pitch=fr_pitch,
        hand_l=hand_l,
        hand_r=hand_r,
        elbow_l=elbow_l,
        elbow_r=elbow_r,
        pelvis_euler=pelvis_eul,
        chest_euler=chest_eul,
        head_euler=head_eul,
    )


_WALK_CYCLES_CACHE: list[WalkCycle] | None = None


def get_walk_cycles() -> list[WalkCycle]:
    """Return cached list of real CMU mocap walking cycles (auto-downloading BVH files on first use)."""
    global _WALK_CYCLES_CACHE
    if _WALK_CYCLES_CACHE is not None:
        return _WALK_CYCLES_CACHE
    _, cmu_dir = ensure_human_assets()
    cycles: list[WalkCycle] = []
    for name in sorted(CMU_BVH_CLIPS.keys()):
        p = os.path.join(cmu_dir, f"{name}.bvh")
        if os.path.exists(p):
            cycles.append(_extract_walk_cycle(name, p))
    if not cycles:
        raise RuntimeError(f"No CMU BVH walk cycles found in {cmu_dir}")
    _WALK_CYCLES_CACHE = cycles
    return cycles
