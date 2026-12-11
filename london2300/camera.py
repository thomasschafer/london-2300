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

from .config import CLIP_DURATION, CLIP_DURATIONS, FPS

EYE_HEIGHT = 1.65  # metres (DESIGN.md)
LENS_MM = 24.0     # 24 mm full-frame equivalent
SENSOR_W_MM = 36.0

# Key timestamps per clip (Clip A preserved verbatim as KEY_MOMENTS for backward compatibility)
KEY_MOMENTS_BY_CLIP: dict[str, dict[str, float]] = {
    "A": {
        "bank_of_england": 1.2,
        "royal_exchange": 5.5,
        "eastern_skyline_lookup": 7.9,
        "mansion_house": 12.8,
        "poultry": 27.2,
    },
    "B": {
        "cheapside_approach": 1.2,
        "st_mary_le_bow_steeple": 8.8,
        "st_mary_le_bow_pass": 14.4,
        "cheapside_skyline_lookup": 19.4,
        "cheapside_west": 24.2,
    },
    "C": {
        "churchyard_gate": 1.0,
        "vertical_city_lookup": 8.8,
        "churchyard_gardens": 15.8,
        "st_pauls_close_approach": 21.5,
        "st_pauls_climax": 27.2,
    },
}
KEY_MOMENTS = KEY_MOMENTS_BY_CLIP["A"]

# Extra static inspection viewpoints per clip: (x, y, z, yaw_deg, pitch_deg)
EXTRA_VIEWS_BY_CLIP: dict[str, dict[str, tuple[float, float, float, float, float]]] = {
    "A": {
        "midland_bank_poultry": (-50.0, 6.2, 1.65, 292.0, 10.5),
        "royal_exchange_detail": (36.0, 18.5, 1.65, 84.0, 11.5),
        "walbrook_detail": (-10.5, 4.4, 1.65, 204.0, -11.5),
        "poultry_canopies": (-50.5, 6.8, 1.65, 286.0, 12.0),
        "robot_work_closeup": (21.7, 7.6, 1.35, 302.5, -6.0),
        "conservation_rig_closeup": (61.5, 22.5, 20.2, 79.5, 11.5),
        "pod_closeup": (19.4, 5.8, 1.48, 118.5, -5.0),
        "shopfront_closeup": (29.5, 4.5, 1.65, 152.0, 4.0),
    },
    "B": {
        "st_mary_le_bow_detail": (-290.0, 73.0, 1.65, 244.0, 44.0),
        "shopfront_closeup": (-322.0, 81.5, 1.65, 342.0, 4.0),
    },
    "C": {
        "st_pauls_close": (-596.0, 101.0, 1.65, 224.0, 26.0),
        "st_pauls_rig_closeup": (-615.0, 84.5, 19.5, 194.0, 18.0),
        "st_pauls_west_front": (-795.0, 35.0, 1.65, 84.0, 18.0),
    },
}
EXTRA_VIEWS = EXTRA_VIEWS_BY_CLIP["A"]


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


def _synthesize_headcam_trajectory(
    waypoints: np.ndarray,
    t: np.ndarray,
    speed: np.ndarray,
    yaw_keys: list[tuple[float, float]],
    pitch_keys: list[tuple[float, float]],
    duration: float,
    hz: float = 120.0,
    seed: int = 2300,
) -> WalkingTrajectory:
    """Shared head-cam biomechanical synthesis: cubic-spline path integration, non-sinusoidal
    step-driven vertical bob & heel-strike jolts, half-frequency lateral sway, independent
    head-gaze turns with subtle overshoot, organic idle drift, and light EIS damping."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / hz

    seg_lens = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])
    spline_x = CubicSpline(cum_s, waypoints[:, 0], bc_type="natural")
    spline_y = CubicSpline(cum_s, waypoints[:, 1], bc_type="natural")

    dist = np.clip(np.cumsum(speed) * dt, 0.0, total_len)

    base_x = spline_x(dist)
    base_y = spline_y(dist)
    dx_ds = spline_x(dist, 1)
    dy_ds = spline_y(dist, 1)
    norm_t = np.maximum(np.hypot(dx_ds, dy_ds), 1e-6)
    tx, ty = dx_ds / norm_t, dy_ds / norm_t
    rx, ry = ty, -tx

    step_freq = np.where(speed > 0.08, 1.92 * np.power(speed / 1.38, 0.78), 0.0)
    phi = np.cumsum(step_freq) * dt
    step_idx = np.floor(phi).astype(np.int64)
    u = phi - step_idx

    max_steps = int(step_idx[-1]) + 4
    amp_jitter = rng.uniform(0.82, 1.18, size=max_steps)
    jolt_jitter = rng.uniform(0.70, 1.30, size=max_steps)
    lat_jitter = rng.uniform(0.85, 1.15, size=max_steps)
    lr_asym = np.where(np.arange(max_steps) % 2 == 0, 1.04, 0.96)

    walk_env = _smoothstep(0.15, 0.75, speed)

    vault = -np.cos(2.0 * np.pi * u) - 0.24 * np.sin(4.0 * np.pi * u)
    heel_jolt = -0.34 * np.exp(-((u - 0.09) / 0.055) ** 2) * jolt_jitter[step_idx]
    dz_raw = walk_env * (0.023 * vault * amp_jitter[step_idx] * lr_asym[step_idx] + 0.014 * heel_jolt)
    d_lat_raw = walk_env * 0.022 * np.sin(np.pi * phi) * lat_jitter[step_idx]

    idle_z = (1.0 - walk_env) * 0.004 * np.sin(2.0 * np.pi * 0.26 * t)
    idle_lat = (1.0 - walk_env) * 0.008 * np.sin(2.0 * np.pi * 0.14 * t + 1.1)

    pos_raw = np.column_stack([
        base_x + rx * (d_lat_raw + idle_lat),
        base_y + ry * (d_lat_raw + idle_lat),
        EYE_HEIGHT + dz_raw + idle_z,
    ])

    yaw_deg = _eval_gaze_channel(t, _unwrap_deg_schedule(yaw_keys), overshoot=0.048)
    pitch_deg = _eval_gaze_channel(t, pitch_keys, overshoot=0.03)

    drift_yaw = 0.85 * np.sin(2.0 * np.pi * 0.17 * t + 0.4) + 0.45 * np.sin(2.0 * np.pi * 0.41 * t + 2.1)
    drift_pitch = 0.45 * np.sin(2.0 * np.pi * 0.21 * t + 1.3) + 0.25 * np.sin(2.0 * np.pi * 0.53 * t + 0.2)
    drift_roll = 0.35 * np.sin(2.0 * np.pi * 0.19 * t + 0.8)

    step_pitch_deg = walk_env * (-0.52 * np.exp(-((u - 0.10) / 0.07) ** 2) * jolt_jitter[step_idx] - 0.22 * np.cos(2.0 * np.pi * u))
    step_roll_deg = walk_env * 0.72 * np.sin(np.pi * phi) * lat_jitter[step_idx]

    yaw_raw = np.deg2rad(yaw_deg + drift_yaw)
    pitch_raw = np.deg2rad(pitch_deg + drift_pitch + step_pitch_deg)
    roll_raw = np.deg2rad(drift_roll + step_roll_deg)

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


def build_walking_trajectory(
    duration: float | None = None,
    seed: int = 2300,
    clip: str = "A",
) -> WalkingTrajectory:
    """Build the first-person walking trajectory for Clip A (Bank junction -> Poultry),
    Clip B (Cheapside past St Mary-le-Bow), or Clip C (west Cheapside -> St Paul's Cathedral)."""
    clip_u = clip.upper()
    if duration is None:
        duration = CLIP_DURATIONS.get(clip_u, CLIP_DURATION)

    hz = 120.0
    n = int(round(duration * hz)) + 1
    t = np.linspace(0.0, duration, n)

    if clip_u == "A":
        waypoints = np.array([
            [9.5, 13.0],
            [5.5, 11.8],
            [-3.0, 8.2],
            [-14.5, 4.6],
            [-26.5, 4.2],
            [-36.0, 5.2],
        ], dtype=np.float64)
        speed = np.zeros_like(t)
        speed += 1.05 * _smoothstep(1.8, 2.8, t) * (1.0 - _smoothstep(4.5, 5.4, t))
        # Pause slightly longer at Bank junction while looking up at the 1.5 km eastern vertical city,
        # then walk at ~1.50 m/s into Poultry so the ending arrival spot matches cleanly.
        speed += 1.50 * _smoothstep(9.0, 10.6, t) * (1.0 - 0.60 * _smoothstep(26.0, duration, t))
        speed *= 1.0 + 0.03 * np.sin(2.0 * np.pi * 0.23 * t + 0.7) * (speed > 0.3)

        yaw_keys = [
            (0.0, 26.0),
            (1.6, 36.0),
            (3.6, 48.0),
            (5.4, 79.0),    # Royal Exchange portico across Bank junction
            (6.8, 78.0),    # Tilting up across Bishopsgate / Liverpool St spaced supertalls
            (8.6, 84.0),    # Sweeping across the 3-rank eastern mountain range, wide elevated sky parks & air streams
            (10.2, 152.0),  # Turning past Cornhill / Mansion House
            (11.8, 224.0),
            (13.4, 234.0),
            (15.6, 267.0),
            (18.6, 279.0),
            (21.4, 269.0),
            (24.8, 273.0),
            (28.0, 272.0),
        ]
        pitch_keys = [
            (0.0, 12.5),
            (2.2, 16.5),    # Catching Soane wall + Moorgate supertalls rising behind Bank of England
            (4.0, 7.5),
            (5.5, 7.2),     # Street-level Royal Exchange portico, Wellington statue & high eastern sky park above
            (7.4, 29.5),    # Unhurried tilt UP framing the full tapering spires, sky gaps, elevated parks & 400-800 m air streams
            (8.6, 29.0),    # Holding high across 3 ranks fading into summer haze & air taxi docking at Bishopsgate port
            (10.2, 5.5),    # Returning to eye level as we turn southwest
            (12.8, 1.8),    # Mansion House portico AND sunlit 1.8 m stepped Walbrook channel with seated visitors
            (15.4, 2.5),
            (19.6, 5.5),
            (24.5, 11.5),   # Poultry, 11-14 m dappled translucent canopies, No 1 Poultry & distant WNW spire
            (28.0, 10.5),
        ]
        return _synthesize_headcam_trajectory(waypoints, t, speed, yaw_keys, pitch_keys, duration, hz=hz, seed=seed)

    if clip_u == "B":
        # Clip B (25 s): walking west along Cheapside (~33 m), approaching and passing St Mary-le-Bow
        # on the left (tower at (-320.6, 61.0), steeple top z = 68.4 m), glancing up at Wren's full steeple,
        # then looking up along the Cheapside canyon at the northern/north-western vertical city & air corridors.
        waypoints = np.array([
            [-284.0, 70.0],
            [-296.0, 73.3],
            [-309.0, 77.0],
            [-322.0, 80.6],
        ], dtype=np.float64)
        # Already walking smoothly as recording restarts, slowing gently while looking up at steeple & vertical city
        speed = np.full_like(t, 1.40)
        speed *= 1.0 - 0.30 * _smoothstep(6.2, 8.2, t) * (1.0 - _smoothstep(10.8, 13.0, t))
        speed *= 1.0 - 0.22 * _smoothstep(17.5, 19.0, t) * (1.0 - _smoothstep(20.6, 22.4, t))
        speed *= 1.0 - 0.14 * _smoothstep(23.0, duration, t)
        speed *= 1.0 + 0.03 * np.sin(2.0 * np.pi * 0.25 * t + 0.4)

        yaw_keys = [
            (0.0, 279.0),   # Walking west down Cheapside, Bow Clock ahead-left & vertical city closing vista
            (3.2, 272.0),   # Taking in Cheapside's 2300 street life & approaching Bow tower
            (5.8, 254.0),   # Turning left toward St Mary-le-Bow & projecting Bow Clock
            (8.6, 244.0),   # Glancing UP at Wren's full Baroque steeple, peristyle, scrolls & gilded dragon
            (11.0, 236.0),  # Holding admire on the steeple as we draw closer
            (14.4, 225.0),  # Lowering gaze past the arched Renaissance doorway & Bow Churchyard
            (17.2, 278.0),  # Turning forward again along Cheapside past Bow Churchyard
            (19.0, 286.5),  # Looking up down Cheapside canyon at Farringdon/Holborn tapering spires & wide sky park
            (20.8, 285.5),  # Holding on the wide Cheapside Vista elevated park, docking port & 435-530 m air streams
            (23.2, 284.5),  # Settling back toward street level under high 11-14 m dappled shade canopies
            (25.0, 283.5),  # Clean composed closing view west down Cheapside
        ]
        pitch_keys = [
            (0.0, 10.5),    # Natural walking horizon framing street, upper tower & distant wide sky park
            (3.4, 12.5),    # Slight lift as St Mary-le-Bow approaches
            (6.2, 38.0),    # Looking up past Bow Clock & belfry pilasters
            (8.6, 48.0),    # Full upward glance capturing peristyle, scrolls, obelisk & gilded dragon
            (11.0, 44.0),   # Lingering on upper steeple
            (14.4, 9.5),    # Returning to street level past doorway & Bow Churchyard
            (17.2, 10.5),   # Transitioning forward down Cheapside
            (19.2, 24.5),   # Upward look above high dappled canopies at tapering spires, wide sky park & air streams
            (20.8, 24.0),   # Brief hold watching high air streams cross the Cheapside corridor
            (23.2, 10.5),   # Settling back to balanced streetscape & distant skyline
            (25.0, 10.0),
        ]
        return _synthesize_headcam_trajectory(waypoints, t, speed, yaw_keys, pitch_keys, duration, hz=hz, seed=seed + 101)

    if clip_u == "C":
        # Clip C (28 s): approaches St Paul's Churchyard from west Cheapside / New Change outside the NE gate
        # piers, pauses briefly by the open threshold to glance right & UP across the sweeping Northern &
        # Eastern 1.5 km vertical city panorama, then steps along the sunlit churchyard garden walk and ends
        # on an unhurried slow upward tilt filling the upper frame with Wren's Dome against clean protected sky.
        waypoints = np.array([
            [-557.5, 118.2],
            [-562.2, 116.0],
            [-566.4, 114.2],
            [-569.6, 109.6],
            [-573.2, 105.4],
            [-583.8, 105.2],
            [-594.8, 104.7],
        ], dtype=np.float64)
        # Natural walk (~1.72 m/s), slowing smoothly during the NE vertical-city look-up (t=5.6..10.2s)
        # and coming to a peaceful stop at t=24.4..26.8s right in front of St Paul's Dome.
        speed = np.full_like(t, 1.78)
        speed *= 1.0 - 0.68 * _smoothstep(4.8, 6.4, t) * (1.0 - _smoothstep(9.6, 11.4, t))
        speed *= 1.0 - _smoothstep(24.4, 26.8, t)
        speed *= 1.0 + 0.03 * np.sin(2.0 * np.pi * 0.22 * t + 1.2) * (speed > 0.3)

        yaw_keys = [
            (0.0, 233.0),   # Approaching the NE Churchyard Gate & railings from west Cheapside / New Change
            (3.8, 235.0),   # Framing the rusticated gate piers & St Paul's Dome ahead
            (5.8, 326.0),   # Turning right past Paternoster Square as the open sky reveals the northern towers
            (7.8, 41.0),    # Looking NNE/NE across low heritage roofs toward Bunhill / Moorgate spires & wide sky park
            (9.8, 49.0),    # Sweeping east across the 3-rank hazy skyline, wide elevated park & 400-800 m air streams
            (12.2, 326.0),  # Turning smoothly back toward the churchyard gardens
            (14.6, 234.0),  # Walking west along the garden walk between dry summer-gold meadows, thyme & plane trees
            (19.5, 228.5),  # St Paul's growing monumental ahead between the arching canopies
            (23.5, 225.5),  # Drawing close to the carved Choir/Bastion walls with St Paul's Cross right
            (26.5, 224.5),  # Coming to a gentle halt centred squarely on the massive Drum & Dome
            (28.0, 224.0),  # Peaceful climactic hold
        ]
        pitch_keys = [
            (0.0, 21.8),    # Framing New Change threshold, railings, NE gate piers & full Dome to Golden Cross
            (3.8, 19.5),    # Stepping toward the gate piers
            (6.0, 21.5),    # Lifting gaze as we turn toward the northern skyline
            (8.2, 26.5),    # Sweeping upward look across the spaced tapering northern range & wide elevated sky park
            (9.8, 26.0),    # Holding across the 3 hazy ranks, tower-port docking & high air streams
            (12.4, 15.5),   # Lowering back toward the dry summer-gold meadow gardens as we turn left
            (15.8, 15.5),   # Enjoying the summer-gold meadow, creeping thyme, stone benches & carved cathedral walls
            (21.0, 23.0),   # Close carved Portland masonry, aedicules & huge 32-column Drum looming above
            (24.8, 31.5),   # Beginning slow, unhurried awe-struck tilt up the Drum & Ribbed Lead Dome
            (27.2, 35.8),   # Final slow look up: Drum, Dome, Golden Gallery & Lantern filling the upper frame
            (28.0, 35.8),   # Steady climactic hold
        ]
        return _synthesize_headcam_trajectory(waypoints, t, speed, yaw_keys, pitch_keys, duration, hz=hz, seed=seed + 202)

    raise ValueError(f"Unknown clip '{clip}' (expected 'A', 'B', or 'C')")


def create_walking_camera(scene: bpy.types.Scene) -> bpy.types.Object:
    """Create the 24mm full-frame head-mounted camera and set it active."""
    cam_data = bpy.data.cameras.new("HeadCam")
    cam_data.lens = LENS_MM
    cam_data.sensor_width = SENSOR_W_MM
    cam_data.clip_start = 0.1
    cam_data.clip_end = 8500.0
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
        prev_rot = None
        for df in (-1, 0, 1):
            f = frame + df
            t = max(0.0, min(traj.duration, f / float(fps)))
            loc, rot = traj.sample(t)
            # to_euler() can return a different but equivalent Euler solution between neighbouring keys (angles
            # wrapped across +-180 degrees, or the flipped X/Y/Z solution), and Cycles would then blur the camera
            # through the long way round within the shutter; converting against the previous key picks the closest
            if prev_rot is not None:
                rot = rot.to_matrix().to_euler("XYZ", prev_rot)
            prev_rot = rot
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
