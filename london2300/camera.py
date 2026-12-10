"""First-person walking camera with step-driven head-cam motion, independent head turns, and light EIS.

Route (first cut, 26 s at 30 fps):
  - Starts on the pavement/shared space in front of the Bank of England south front (Threadneedle St side).
  - Takes in Soane's windowless curtain wall and Baker's upper block.
  - Pauses briefly and turns east across Bank junction toward the Wellington statue, War Memorial,
    Royal Exchange portico, and the tall 2300 eastern skyline towers.
  - Turns southwest past Mansion House's 6-column portico and walks west along Mansion House Street
    into the mouth of Poultry, ending on a composed view of No 1 Poultry and Cheapside beyond.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Euler, Vector
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from .config import CLIP_DURATION, FPS

EYE_HEIGHT = 1.65  # metres (DESIGN.md)
LENS_MM = 24.0     # 24 mm full-frame equivalent
SENSOR_W_MM = 36.0

# Key timestamps for the 4 core trajectory stills
KEY_MOMENTS = {
    "bank_of_england": 1.2,
    "royal_exchange": 6.4,
    "mansion_house": 11.6,
    "poultry": 27.2,
}

# Extra static inspection viewpoints (x, y, z, yaw_deg, pitch_deg) to showcase architectural & street detail
EXTRA_VIEWS = {
    "midland_bank_poultry": (-50.0, 6.2, 1.65, 292.0, 10.5),
    "royal_exchange_detail": (36.0, 18.5, 1.65, 84.0, 11.5),
    "walbrook_detail": (-14.5, 2.2, 1.65, 224.0, -7.5),
    "poultry_canopies": (-52.0, 6.8, 1.65, 286.0, 6.5),
}


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _minimum_jerk_with_overshoot(u: np.ndarray, overshoot: float = 0.055) -> np.ndarray:
    """Smooth human head-turn curve 0->1 with subtle realistic overshoot and settle."""
    u = np.clip(u, 0.0, 1.0)
    base = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    # Slight overshoot peaking around u ~ 0.78 and decaying to 0 at u = 1
    bump = overshoot * np.sin(np.pi * u) * np.exp(-3.2 * (1.0 - u)) * (u**2) * (1.0 - u) * 16.0
    return base + bump


def _unwrap_deg_schedule(keyframes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Ensure yaw angle keyframes take the intended turn direction without 360-degree jumps."""
    out = [keyframes[0]]
    for t, ang in keyframes[1:]:
        prev = out[-1][1]
        while ang - prev > 180.0:
            ang -= 360.0
        while ang - prev < -180.0:
            ang += 360.0
        out.append((t, ang))
    return out


def _eval_gaze_channel(t: np.ndarray, keyframes: list[tuple[float, float]], overshoot: float = 0.045) -> np.ndarray:
    """Evaluate piecewise hold/transition gaze channel with human easing + slight overshoot."""
    val = np.full_like(t, keyframes[0][1], dtype=np.float64)
    for i in range(len(keyframes) - 1):
        t0, v0 = keyframes[i]
        t1, v1 = keyframes[i + 1]
        mask = (t >= t0) & (t <= t1)
        if np.any(mask):
            u = (t[mask] - t0) / max(t1 - t0, 1e-6)
            w = _minimum_jerk_with_overshoot(u, overshoot=overshoot if abs(v1 - v0) > 6.0 else 0.0)
            val[mask] = v0 + (v1 - v0) * w
    val[t > keyframes[-1][0]] = keyframes[-1][1]
    return val


@dataclass
class WalkingTrajectory:
    """Precomputed high-rate (120 Hz) head-cam pose trajectory with light electronic stabilisation."""
    dt: float
    duration: float
    pos: np.ndarray       # shape (N, 3): world (x, y, z)
    yaw_rad: np.ndarray   # shape (N,): compass heading in radians (0 = +Y North, clockwise positive)
    pitch_rad: np.ndarray # shape (N,): elevation angle in radians (+ = look up)
    roll_rad: np.ndarray  # shape (N,): camera bank in radians (+ = tilt right)
    speed: np.ndarray     # shape (N,): walking speed m/s

    def sample(self, t: float) -> tuple[Vector, Euler]:
        """Interpolate exact camera world position and Blender XYZ Euler rotation at time t."""
        tc = max(0.0, min(self.duration, float(t)))
        idx_f = tc / self.dt
        i0 = int(math.floor(idx_f))
        i1 = min(i0 + 1, len(self.pos) - 1)
        frac = idx_f - i0

        p = self.pos[i0] * (1.0 - frac) + self.pos[i1] * frac
        yaw = float(self.yaw_rad[i0] * (1.0 - frac) + self.yaw_rad[i1] * frac)
        pitch = float(self.pitch_rad[i0] * (1.0 - frac) + self.pitch_rad[i1] * frac)
        roll = float(self.roll_rad[i0] * (1.0 - frac) + self.roll_rad[i1] * frac)

        # Convert compass yaw (0=+Y North, +CW toward +X East), pitch (+up), roll (+right)
        # to Blender camera forward/up vectors -> Euler.
        # Forward vector in world (+X East, +Y North, +Z Up):
        cp = math.cos(pitch)
        fwd = Vector((math.sin(yaw) * cp, math.cos(yaw) * cp, math.sin(pitch))).normalized()
        world_up = Vector((0.0, 0.0, 1.0))
        right = fwd.cross(world_up).normalized()
        up = right.cross(fwd).normalized()

        # Apply head roll around forward axis
        if abs(roll) > 1e-6:
            cr, sr = math.cos(roll), math.sin(roll)
            new_right = right * cr - up * sr
            new_up = right * sr + up * cr
            right, up = new_right, new_up

        # Blender camera looks along -Z, with +X right and +Y up
        from mathutils import Matrix
        rot_mat = Matrix((
            (right.x, up.x, -fwd.x),
            (right.y, up.y, -fwd.y),
            (right.z, up.z, -fwd.z),
        ))
        return Vector((float(p[0]), float(p[1]), float(p[2]))), rot_mat.to_euler("XYZ")


def build_walking_trajectory(duration: float = CLIP_DURATION, seed: int = 2300) -> WalkingTrajectory:
    """Build the 26s first-cut walking route through Bank junction into Poultry."""
    rng = np.random.default_rng(seed)
    hz = 120.0
    dt = 1.0 / hz
    n = int(round(duration * hz)) + 1
    t = np.linspace(0.0, duration, n)

    # 1. Spatial path spline (real local metres around Bank junction -> Mansion House St -> Poultry mouth)
    # Verified clear of all OSM building footprints and monuments (~36m total length):
    #   (9.5, 13.0)   : broad Threadneedle St approach facing Bank of England south front & Baker upper block
    #   (5.5, 11.8)   : open view east across Bank junction to Wellington, War Memorial, Royal Exchange & skyline
    #   (-3.0, 8.2)   : crossing Bank junction, Mansion House portico prominent to SSW
    #   (-14.5, 4.6)  : entering Mansion House Street between Mansion House & 1 Princes St
    #   (-26.5, 4.2)  : looking straight west into Poultry with No 1 Poultry prow & clock tower dead ahead
    #   (-36.0, 5.2)  : advancing into the mouth of Poultry
    waypoints = np.array([
        [9.5, 13.0],
        [5.5, 11.8],
        [-3.0, 8.2],
        [-14.5, 4.6],
        [-26.5, 4.2],
        [-36.0, 5.2],
    ], dtype=np.float64)

    seg_lens = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])
    spline_x = CubicSpline(cum_s, waypoints[:, 0], bc_type="natural")
    spline_y = CubicSpline(cum_s, waypoints[:, 1], bc_type="natural")

    # 2. Natural human walking speed profile (1.35-1.40 m/s steady pace, with opening stand & east-look pause):
    #   0.0 - 2.0s : standing in front of Bank of England south front (~0.0 m/s)
    #   2.0 - 4.8s : easy stroll (~1.05 m/s) moving slightly out into the junction
    #   4.8 - 7.5s : slowing to a natural pause (~0.0 m/s) to take in the Royal Exchange & eastern skyline
    #   7.5 - 9.8s : accelerating smoothly to ~1.38 m/s across Bank junction
    #   9.8 - 26.2s: steady ~1.38 m/s walk across Mansion House St into the mouth of Poultry
    #   26.2 - 28.0s: easing to a gentle slow stroll (~0.55 m/s) on the closing composition
    speed = np.zeros_like(t)
    speed += 1.05 * _smoothstep(1.8, 2.8, t) * (1.0 - _smoothstep(4.5, 5.4, t))
    speed += 1.38 * _smoothstep(7.3, 9.2, t) * (1.0 - 0.60 * _smoothstep(26.0, duration, t))
    # Subtle natural walking-speed fluctuation when moving (stays within ~1.32-1.42 m/s)
    speed *= 1.0 + 0.03 * np.sin(2.0 * np.pi * 0.23 * t + 0.7) * (speed > 0.3)

    # Integrate true physical distance along spline (no artificial speed inflation)
    dist = np.clip(np.cumsum(speed) * dt, 0.0, total_len)

    base_x = spline_x(dist)
    base_y = spline_y(dist)
    dx_ds = spline_x(dist, 1)
    dy_ds = spline_y(dist, 1)
    norm_t = np.maximum(np.hypot(dx_ds, dy_ds), 1e-6)
    tx, ty = dx_ds / norm_t, dy_ds / norm_t
    # Right-hand perpendicular vector relative to path direction
    rx, ry = ty, -tx

    # 3. Step-driven biomechanics (step frequency ~1.88-1.95 steps/s at 1.38 m/s)
    # Step cadence scales with speed^(0.85) so slow steps have shorter strides too
    step_freq = np.where(speed > 0.08, 1.92 * np.power(speed / 1.38, 0.78), 0.0)
    phi = np.cumsum(step_freq) * dt  # continuous step count
    step_idx = np.floor(phi).astype(np.int64)
    u = phi - step_idx  # phase within current step [0, 1)

    max_steps = int(step_idx[-1]) + 4
    amp_jitter = rng.uniform(0.82, 1.18, size=max_steps)
    jolt_jitter = rng.uniform(0.70, 1.30, size=max_steps)
    lat_jitter = rng.uniform(0.85, 1.15, size=max_steps)
    # Slight left/right asymmetry (real gait isn't perfectly symmetric)
    lr_asym = np.where(np.arange(max_steps) % 2 == 0, 1.04, 0.96)

    walk_env = _smoothstep(0.15, 0.75, speed)  # bob settles cleanly to 0 during pauses

    # Non-sinusoidal vertical bob:
    # sharper dip after heel strike (u ~ 0.12), broader vault through mid-stance (u ~ 0.58)
    vault = -np.cos(2.0 * np.pi * u) - 0.24 * np.sin(4.0 * np.pi * u)
    # Heel-strike impact impulse (damped sharp dip at u ~ 0.08)
    heel_jolt = -0.34 * np.exp(-((u - 0.09) / 0.055) ** 2) * jolt_jitter[step_idx]
    dz_raw = walk_env * (0.023 * vault * amp_jitter[step_idx] * lr_asym[step_idx] + 0.014 * heel_jolt)

    # Lateral sway at HALF the step frequency (shifts weight over stance foot)
    d_lat_raw = walk_env * 0.022 * np.sin(np.pi * phi) * lat_jitter[step_idx]

    # Subtle breathing / standing weight-shift when paused
    idle_z = (1.0 - walk_env) * 0.004 * np.sin(2.0 * np.pi * 0.26 * t)
    idle_lat = (1.0 - walk_env) * 0.008 * np.sin(2.0 * np.pi * 0.14 * t + 1.1)

    pos_raw = np.column_stack([
        base_x + rx * (d_lat_raw + idle_lat),
        base_y + ry * (d_lat_raw + idle_lat),
        EYE_HEIGHT + dz_raw + idle_z,
    ])

    # 4. Independent human head turns (compass yaw deg: 0=N, 90=E, 180=S, 270=W)
    # Check key sightlines from real OSM positions:
    #   From (9.5, 13.0) to Bank of England south front & Baker portico (46, 48): dx=36.5, dy=35 -> yaw ~ 46 deg,
    #     looking slightly more squarely NNE (~32 deg) captures Soane curtain wall + Baker pediment + both domes!
    #   From (6.8, 12.1) to Royal Exchange portico (79, 24): dx=72, dy=12 -> yaw ~ 80.5 deg
    #   From (1.5, 10.1) to Mansion House portico (-28, -9): dx=-29.5, dy=-19 -> yaw ~ 237 deg
    #   From (-20.0, 4.2) to No 1 Poultry prow (-78.4, 3.6): dx=-58.4, dy=-0.6 -> yaw ~ 269 deg
    yaw_keys = _unwrap_deg_schedule([
        (0.0, 26.0),   # Opening on Bank of England Soane windowless curtain wall & Baker upper block
        (1.6, 36.0),   # Slow admiring pan along Soane's south front toward the central Corinthian portico
        (3.6, 48.0),   # Sweeping east along Threadneedle St curtain wall
        (5.4, 79.0),   # Turn right (east) across Bank junction -> Wellington, War Memorial, Royal Exchange & towers
        (7.2, 83.0),   # Hold across Royal Exchange portico & eastern 2300 skyline
        (8.8, 154.0),  # Slower, natural 140-deg turn sweeping past Cornhill / Lombard St
        (10.5, 226.0), # Settle across the open junction onto Mansion House portico
        (12.2, 236.0), # Take in Mansion House's 6-column portico & balustraded stairs
        (14.6, 267.0), # Turn forward (west) down Mansion House Street toward Poultry
        (17.8, 279.0), # Brief natural glance slightly right toward 1 Princes St / Lutyens' Midland Bank
        (20.6, 268.0), # Return gaze straight down Poultry toward No 1 Poultry's striped prow
        (24.5, 270.0), # Walking toward Poultry mouth, framing No 1 Poultry & Cheapside
        (28.0, 269.0), # Strong closing composition straight into Poultry
    ])
    pitch_keys = [
        (0.0, 12.5),   # Framing both Soane's curtain wall and Baker's upper portico + domes
        (2.4, 15.0),   # Natural slight upward glance at Baker's pediment & copper cupolas
        (4.2, 7.0),    # Settling back toward eye level as head turns east
        (5.6, 5.5),    # Framing Wellington statue, War Memorial, and Royal Exchange 8-column portico
        (6.8, 11.5),   # Subtle glance up at the slender hazy 2300 eastern lattice towers
        (9.0, 4.0),    # Eye level sweeping across Lombard St toward Mansion House
        (11.6, 7.5),   # Looking slightly up at Mansion House's elevated 6-column portico & pediment
        (14.4, 2.5),   # Natural walking horizon down Mansion House Street
        (19.0, 4.5),   # Slight lift as No 1 Poultry approaches
        (24.5, 9.0),   # Taking in No 1 Poultry's full striped clock tower & prow
        (28.0, 8.0),   # Closing view framing No 1 Poultry cleanly and Poultry stretching west
    ]

    yaw_deg = _eval_gaze_channel(t, yaw_keys, overshoot=0.048)
    pitch_deg = _eval_gaze_channel(t, pitch_keys, overshoot=0.03)

    # Organic low-frequency idle head drift (incommensurate smooth harmonics)
    drift_yaw = 0.85 * np.sin(2.0 * np.pi * 0.17 * t + 0.4) + 0.45 * np.sin(2.0 * np.pi * 0.41 * t + 2.1)
    drift_pitch = 0.45 * np.sin(2.0 * np.pi * 0.21 * t + 1.3) + 0.25 * np.sin(2.0 * np.pi * 0.53 * t + 0.2)
    drift_roll = 0.35 * np.sin(2.0 * np.pi * 0.19 * t + 0.8)

    # Step-coupled micro pitch nod and roll tilt
    step_pitch_deg = walk_env * (-0.52 * np.exp(-((u - 0.10) / 0.07) ** 2) * jolt_jitter[step_idx] - 0.22 * np.cos(2.0 * np.pi * u))
    step_roll_deg = walk_env * 0.72 * np.sin(np.pi * phi) * lat_jitter[step_idx]

    yaw_raw = np.deg2rad(yaw_deg + drift_yaw)
    pitch_raw = np.deg2rad(pitch_deg + drift_pitch + step_pitch_deg)
    roll_raw = np.deg2rad(drift_roll + step_roll_deg)

    # 5. Light Electronic Image Stabilisation (damps harsh jolt spikes while preserving real walking feel)
    # Blend 45% raw + 55% softly low-pass filtered
    sigma_pos = 0.045 * hz
    sigma_rot = 0.065 * hz
    pos_eis = np.column_stack([
        0.50 * pos_raw[:, k] + 0.50 * gaussian_filter1d(pos_raw[:, k], sigma=sigma_pos, mode="nearest")
        for k in range(3)
    ])
    yaw_eis = 0.45 * yaw_raw + 0.55 * gaussian_filter1d(yaw_raw, sigma=sigma_rot, mode="nearest")
    pitch_eis = 0.45 * pitch_raw + 0.55 * gaussian_filter1d(pitch_raw, sigma=sigma_rot, mode="nearest")
    roll_eis = 0.40 * roll_raw + 0.60 * gaussian_filter1d(roll_raw, sigma=sigma_rot * 1.2, mode="nearest")

    return WalkingTrajectory(
        dt=dt,
        duration=duration,
        pos=pos_eis,
        yaw_rad=yaw_eis,
        pitch_rad=pitch_eis,
        roll_rad=roll_eis,
        speed=speed,
    )


def create_walking_camera(scene: bpy.types.Scene) -> bpy.types.Object:
    """Create the 24mm full-frame head-mounted camera and set it active."""
    cam_data = bpy.data.cameras.new("HeadCam")
    cam_data.lens = LENS_MM
    cam_data.sensor_width = SENSOR_W_MM
    cam_data.clip_start = 0.1
    cam_data.clip_end = 2500.0
    # Deep focus (smart glasses / wide-angle small sensor feel)
    cam_data.dof.use_dof = False

    cam_obj = bpy.data.objects.new("HeadCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def pose_camera_static(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float = 0.0,
) -> None:
    """Pose the camera at an arbitrary static world viewpoint (compass yaw CW from +Y North)."""
    if cam_obj.animation_data:
        cam_obj.animation_data_clear()
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)
    cp = math.cos(pitch)
    fwd = Vector((math.sin(yaw) * cp, math.cos(yaw) * cp, math.sin(pitch))).normalized()
    right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(fwd).normalized()
    if abs(roll) > 1e-6:
        cr, sr = math.cos(roll), math.sin(roll)
        right, up = right * cr - up * sr, right * sr + up * cr
    from mathutils import Matrix
    rot_mat = Matrix((
        (right.x, up.x, -fwd.x),
        (right.y, up.y, -fwd.y),
        (right.z, up.z, -fwd.z),
    ))
    cam_obj.location = Vector((x, y, z))
    cam_obj.rotation_euler = rot_mat.to_euler("XYZ")


def pose_camera_at_frame(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    traj: WalkingTrajectory,
    frame: int,
    fps: int = FPS,
    keyframe_motion_blur: bool = True,
) -> None:
    """Pose camera at `frame` and optionally keyframe f-1, f, f+1 for Cycles 180-deg shutter motion blur."""
    if keyframe_motion_blur and scene.render.use_motion_blur:
        # Clear previous animation data cleanly so single-frame renders don't accumulate stale keys
        if cam_obj.animation_data:
            cam_obj.animation_data_clear()
        for df in (-1, 0, 1):
            f = frame + df
            t = max(0.0, min(traj.duration, f / float(fps)))
            loc, rot = traj.sample(t)
            cam_obj.location = loc
            cam_obj.rotation_euler = rot
            cam_obj.keyframe_insert(data_path="location", frame=f)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        scene.frame_set(frame)
    else:
        t = max(0.0, min(traj.duration, frame / float(fps)))
        loc, rot = traj.sample(t)
        scene.frame_set(frame)
        cam_obj.location = loc
        cam_obj.rotation_euler = rot
