"""First-person head-mounted camera (smart glasses / head-cam) with saccadic turns, crisp fixations,
irregular broadband gait with 10-15 Hz heel-strike ringing, low-frequency-only EIS, and 15 mm equivalent lens.

Design notes:
- Renders at 13.2 mm (36 mm full-frame sensor -> 107.5 deg raw horizontal FOV) so after the ~10% EIS crop
  margin and wide-angle barrel/rectilinear lens warp in postprocess.py, the final image has ~99 deg
  horizontal FOV (~15.3 mm full-frame equivalent) with ample headroom for 17 ms rolling-shutter readout.
- Trajectory is synthesized at 240 Hz (4.17 ms step) so fast saccadic turns (150-300 deg/s), damped
  10-15 Hz heel-strike ringing, and per-row rolling-shutter angular deltas are resolved accurately and
  deterministically for distributed GPU rendering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from .config import CLIP_DURATION, CLIP_DURATIONS, FPS

EYE_HEIGHT = 1.65       # metres (DESIGN.md)
SENSOR_W_MM = 36.0
# Raw capture focal length before ~10% EIS crop + distortion -> ~15.3 mm effective (~99 deg horiz FOV)
LENS_MM = 13.2
INSPECTION_LENS_MM = 24.0  # Static architectural/robot inspection closeups (EXTRA_VIEWS)

# Smart-glasses lens sits slightly right of eye centre (temple offset) & forward of the neck rotation pivot
TEMPLE_RIGHT_M = 0.075
TEMPLE_FWD_M = 0.055
NECK_PIVOT_DROP_M = 0.085

# Key timestamps per clip (aligned to crisp fixation holds after saccades)
KEY_MOMENTS_BY_CLIP: dict[str, dict[str, float]] = {
    "A": {
        "bank_of_england": 1.2,
        "royal_exchange": 5.5,
        "eastern_skyline_lookup": 7.9,
        "mansion_house": 12.8,
        "poultry": 27.0,
    },
    "B": {
        "cheapside_approach": 1.2,
        "st_mary_le_bow_steeple": 8.4,
        "st_mary_le_bow_pass": 13.8,
        "cheapside_skyline_lookup": 19.3,
        "cheapside_west": 24.0,
    },
    "C": {
        "churchyard_gate": 1.0,
        "vertical_city_lookup": 7.8,
        "churchyard_gardens": 15.6,
        "st_pauls_close_approach": 21.2,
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


def _saccade_profile(u: np.ndarray, overshoot: float = 0.065) -> np.ndarray:
    """Human head-saccade curve 0->1: brisk acceleration, peak velocity ~1.95x mean rate,
    subtle realistic overshoot around u ~ 0.78 and crisp settle onto fixation."""
    u = np.clip(u, 0.0, 1.0)
    # Slightly asymmetric fast-attack human head turn
    uw = np.power(u, 0.86)
    base = 10.0 * uw**3 - 15.0 * uw**4 + 6.0 * uw**5
    bump = overshoot * np.sin(np.pi * u) * np.exp(-3.4 * (1.0 - u)) * (u**2) * (1.0 - u) * 18.0
    return base + bump


def _unwrap_angle_deg(prev_deg: float, target_deg: float) -> float:
    ang = float(target_deg)
    while ang - prev_deg > 180.0:
        ang -= 360.0
    while ang - prev_deg < -180.0:
        ang += 360.0
    return ang


def _build_saccade_gaze(
    t: np.ndarray,
    fixations: list[tuple[float, float, float, float, float]],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build piecewise-constant fixation gaze with fast saccadic turns (150-300 deg/s over 0.22-0.50 s).

    Each item in `fixations` is:
      (t_turn_start, turn_dur, yaw_deg, pitch_deg, roll_bias_deg)
    The first item's yaw/pitch/roll holds from t = 0 until the second item's `t_turn_start`.
    Between turns, the gaze locks onto the fixation target with near-zero deterministic drift.
    Also injects subtle transient head bank (roll) during fast yaw turns.
    """
    rng = np.random.default_rng(seed + 77)
    y0 = float(fixations[0][2])
    p0 = float(fixations[0][3])
    r0 = float(fixations[0][4])

    yaw = np.full_like(t, y0, dtype=np.float64)
    pitch = np.full_like(t, p0, dtype=np.float64)
    roll = np.full_like(t, r0, dtype=np.float64)

    cur_y, cur_p, cur_r = y0, p0, r0
    for idx in range(1, len(fixations)):
        t_start, dur, tgt_y_raw, tgt_p, tgt_r = fixations[idx]
        tgt_y = _unwrap_angle_deg(cur_y, tgt_y_raw)
        dy = tgt_y - cur_y
        dp = tgt_p - cur_p
        dr = tgt_r - cur_r

        # Enforce realistic human head-saccade peak angular velocity (~150-290 deg/s over 0.24-0.54 s)
        ang_mag = math.hypot(dy, dp)
        min_dur_for_rate = ang_mag / 138.0  # peak rate ~ 1.98 * mean -> caps peak <= ~275 deg/s
        dur_eff = max(0.22, float(dur), min_dur_for_rate)
        t_end = t_start + dur_eff

        os_y = rng.uniform(0.045, 0.075) if abs(dy) > 10.0 else 0.0
        os_p = rng.uniform(0.035, 0.060) if abs(dp) > 8.0 else 0.0

        m_turn = (t >= t_start) & (t < t_end)
        if np.any(m_turn):
            u = (t[m_turn] - t_start) / dur_eff
            wy = _saccade_profile(u, overshoot=os_y)
            wp = _saccade_profile(u, overshoot=os_p)
            wr = _saccade_profile(u, overshoot=0.02)
            yaw[m_turn] = cur_y + dy * wy
            pitch[m_turn] = cur_p + dp * wp
            # Humans subtly bank their head into fast yaw turns (~1.5-3.0 deg)
            turn_bank = np.clip(dy / 45.0, -1.0, 1.0) * 2.1 * np.sin(np.pi * u) if ang_mag > 18.0 else 0.0
            roll[m_turn] = cur_r + dr * wr + turn_bank

        m_after = t >= t_end
        yaw[m_after] = tgt_y
        pitch[m_after] = tgt_p
        roll[m_after] = tgt_r

        cur_y, cur_p, cur_r = tgt_y, tgt_p, tgt_r

    return yaw, pitch, roll


def _bandlimited_pink_noise(
    n: int,
    hz: float,
    f_lo: float,
    f_hi: float,
    rms: float,
    rng: np.random.Generator,
    alpha: float = 0.75,
) -> np.ndarray:
    """Generate broadband 1/f^alpha band-limited noise with exact target RMS."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / hz)
    # Smooth bandpass with 1/f^alpha spectral tilt
    lo_env = np.clip((freqs - f_lo * 0.5) / max(f_lo * 0.5, 1e-4), 0.0, 1.0)
    hi_env = np.clip((f_hi * 1.15 - freqs) / max(f_hi * 0.25, 1e-4), 0.0, 1.0)
    mask = lo_env * hi_env
    weight = np.where(freqs > 1e-4, mask / np.power(np.maximum(freqs, f_lo), alpha), 0.0)
    sig = np.fft.irfft(spec * weight, n=n)
    cur_rms = float(np.sqrt(np.mean(sig * sig)))
    if cur_rms > 1e-9:
        sig *= rms / cur_rms
    return sig


def _angles_to_axes_np(yaw: float, pitch: float, roll: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert compass yaw (rad CW from +Y North), pitch (+up), roll (+right) to (fwd, right, up) unit vectors."""
    cp = math.cos(pitch)
    fwd = np.array([math.sin(yaw) * cp, math.cos(yaw) * cp, math.sin(pitch)], dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    rn = float(np.linalg.norm(right))
    right = right / max(rn, 1e-12)
    up = np.cross(right, fwd)
    if abs(roll) > 1e-7:
        cr, sr = math.cos(roll), math.sin(roll)
        right, up = right * cr - up * sr, right * sr + up * cr
    return fwd, right, up


@dataclass
class WalkingTrajectory:
    """Precomputed high-rate (240 Hz) head-cam pose trajectory with low-frequency-only EIS
    and exact rolling-shutter angular readout deltas."""
    dt: float
    duration: float
    pos: np.ndarray        # shape (N, 3): world (x, y, z) including temple offset
    yaw_rad: np.ndarray    # shape (N,): compass heading in radians (0 = +Y North, clockwise positive)
    pitch_rad: np.ndarray  # shape (N,): elevation angle in radians (+ = look up)
    roll_rad: np.ndarray   # shape (N,): camera bank in radians (+ = tilt right)
    speed: np.ndarray      # shape (N,): walking speed m/s
    step_times: np.ndarray # shape (M,): exact heel-strike timestamps (for telemetry/diagnostics)

    def sample_angles(self, t: float) -> tuple[float, float, float]:
        """Interpolate exact (yaw_rad, pitch_rad, roll_rad) at time t."""
        tc = max(0.0, min(self.duration, float(t)))
        idx_f = tc / self.dt
        i0 = int(math.floor(idx_f))
        i1 = min(i0 + 1, len(self.pos) - 1)
        frac = idx_f - i0
        yaw = float(self.yaw_rad[i0] * (1.0 - frac) + self.yaw_rad[i1] * frac)
        pitch = float(self.pitch_rad[i0] * (1.0 - frac) + self.pitch_rad[i1] * frac)
        roll = float(self.roll_rad[i0] * (1.0 - frac) + self.roll_rad[i1] * frac)
        return yaw, pitch, roll

    def camera_axes(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return world (fwd, right, up) unit vectors at time t (pure NumPy, no bpy dependency)."""
        yaw, pitch, roll = self.sample_angles(t)
        return _angles_to_axes_np(yaw, pitch, roll)

    def rolling_shutter_deltas(
        self,
        t_center: float,
        n_rows: int,
        readout_sec: float = 0.0175,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-row (dyaw_rad, dpitch_rad, droll_rad) across a top-to-bottom rolling-shutter readout.

        Row 0 (top) is exposed at `t_center - 0.5 * readout_sec`, row `n_rows-1` (bottom) at
        `t_center + 0.5 * readout_sec`. Because `yaw_rad`/`pitch_rad`/`roll_rad` preserve both fast
        saccadic turns and uncorrected 10-15 Hz heel-strike ringing, this captures both diagonal
        vertical-line skew on pans and high-frequency jello on heel strikes.
        """
        t_grid = np.arange(len(self.yaw_rad), dtype=np.float64) * self.dt
        t_rows = np.clip(
            t_center + np.linspace(-0.5, 0.5, n_rows, dtype=np.float64) * readout_sec,
            0.0,
            self.duration,
        )
        y0, p0, r0 = self.sample_angles(t_center)
        dyaw = np.interp(t_rows, t_grid, self.yaw_rad) - y0
        dpitch = np.interp(t_rows, t_grid, self.pitch_rad) - p0
        droll = np.interp(t_rows, t_grid, self.roll_rad) - r0
        return dyaw.astype(np.float32), dpitch.astype(np.float32), droll.astype(np.float32)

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

        fwd_np, right_np, up_np = _angles_to_axes_np(yaw, pitch, roll)
        # Blender camera looks along -Z, with +X right and +Y up
        rot_mat = Matrix((
            (float(right_np[0]), float(up_np[0]), float(-fwd_np[0])),
            (float(right_np[1]), float(up_np[1]), float(-fwd_np[1])),
            (float(right_np[2]), float(up_np[2]), float(-fwd_np[2])),
        ))
        return Vector((float(p[0]), float(p[1]), float(p[2]))), rot_mat.to_euler("XYZ")


def _synthesize_headcam_trajectory(
    waypoints: np.ndarray,
    t: np.ndarray,
    speed: np.ndarray,
    fixations: list[tuple[float, float, float, float, float]],
    duration: float,
    sidesteps: list[tuple[float, float, float]] | None = None,
    step_downs: list[tuple[float, float]] | None = None,
    hz: float = 240.0,
    seed: int = 2300,
) -> WalkingTrajectory:
    """Head-cam biomechanical synthesis:
    - Saccadic turns (150-300 deg/s over 0.22-0.50 s) + near-zero-drift fixations
    - Irregular step timing (per-step cadence jitter + left/right asymmetry)
    - Damped 10.8-13.8 Hz heel-strike ringing (~80 ms decay) + broadband 1/f micro-motion
    - Explicit gait events: slowing (in `speed`), lateral sidesteps, kerb/threshold step-downs
    - Temple camera offset rotated around the neck pivot
    - Low-frequency-only EIS: damps ~55-60% of low-freq gait bob/sway/roll while leaving
      fast saccades, high-freq heel-strike ringing (>6 Hz), and broadband tremor uncorrected.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / hz
    n = len(t)

    # 1. Path integration along cubic spline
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
    rx, ry = ty, -tx  # right-hand lateral vector perpendicular to walking path

    # Explicit lateral sidesteps: list of (t_center, duration_sec, offset_m)
    sidestep_lat = np.zeros(n, dtype=np.float64)
    sidestep_roll_deg = np.zeros(n, dtype=np.float64)
    if sidesteps:
        for t_mid, sd_dur, amp_m in sidesteps:
            t0 = t_mid - 0.5 * sd_dur
            t1 = t_mid + 0.5 * sd_dur
            # Smooth bell bump (shift out around obstacle, then drift back)
            env = _smoothstep(t0, t_mid - 0.10 * sd_dur, t) * (1.0 - _smoothstep(t_mid + 0.12 * sd_dur, t1, t))
            sidestep_lat += amp_m * env
            # Leaning subtly into/out of the sidestep
            d_env = np.gradient(env, dt)
            sidestep_roll_deg += np.clip(amp_m * d_env * 1.8, -2.5, 2.5)

    # Explicit step-down / kerb / sett-dip events: list of (t_event, drop_m)
    stepdown_z = np.zeros(n, dtype=np.float64)
    stepdown_pitch_deg = np.zeros(n, dtype=np.float64)
    extra_ring_events: list[tuple[float, float, int]] = []
    if step_downs:
        for t_ev, drop_m in step_downs:
            # Crisp downward drop over ~0.18 s followed by natural recovery over ~0.45 s
            dip = _smoothstep(t_ev - 0.08, t_ev + 0.08, t) * (1.0 - _smoothstep(t_ev + 0.14, t_ev + 0.62, t))
            stepdown_z -= drop_m * dip
            # Brief pitch dip on step-down impact
            stepdown_pitch_deg -= (drop_m / 0.10) * 1.45 * np.exp(-((t - (t_ev + 0.05)) / 0.085) ** 2)
            extra_ring_events.append((t_ev + 0.04, 1.95, 1))

    # 2. Irregular step phase with per-step timing jitter & left/right cadence asymmetry
    max_steps = int(duration * 3.0) + 16
    # Per-step cadence variation (+/- 10%) + subtle L/R stride asymmetry (+3.5% / -3.5%)
    lr_cadence = np.where(np.arange(max_steps) % 2 == 0, 1.035, 0.965)
    step_cadence_mult = rng.uniform(0.90, 1.11, size=max_steps) * lr_cadence
    amp_jitter = rng.uniform(0.78, 1.24, size=max_steps)
    jolt_jitter = rng.uniform(0.68, 1.38, size=max_steps)
    lat_jitter = rng.uniform(0.80, 1.22, size=max_steps)
    lr_amp_asym = np.where(np.arange(max_steps) % 2 == 0, 1.09, 0.91)

    phi = np.zeros(n, dtype=np.float64)
    step_idx = np.zeros(n, dtype=np.int64)
    step_times_list: list[float] = []
    cur_phi = 0.0
    cur_step = 0
    for i in range(1, n):
        spd = speed[i]
        if spd > 0.08:
            base_f = 1.90 * ((spd / 1.38) ** 0.78)
            f_inst = base_f * step_cadence_mult[min(cur_step, max_steps - 1)]
            cur_phi += f_inst * dt
            new_step = int(math.floor(cur_phi))
            if new_step > cur_step:
                cur_step = new_step
                step_times_list.append(float(t[i]))
        phi[i] = cur_phi
        step_idx[i] = min(cur_step, max_steps - 1)

    u = phi - np.floor(phi)
    walk_env = _smoothstep(0.14, 0.72, speed)

    # Low-frequency gait vault & sway (1.6-4.5 Hz, partially damped by low-freq EIS)
    vault = -np.cos(2.0 * np.pi * u) - 0.28 * np.sin(4.0 * np.pi * u)
    dz_gait_low = walk_env * 0.026 * vault * amp_jitter[step_idx] * lr_amp_asym[step_idx]
    d_lat_gait_low = walk_env * 0.025 * np.sin(np.pi * phi) * lat_jitter[step_idx]

    # Subtle breathing / standing postural sway when paused
    idle_z = (1.0 - walk_env) * 0.0035 * np.sin(2.0 * np.pi * 0.27 * t + 0.3)
    idle_lat = (1.0 - walk_env) * 0.006 * np.sin(2.0 * np.pi * 0.16 * t + 1.2)

    # Low-freq step pitch & roll (partially damped by EIS)
    step_pitch_low_deg = walk_env * (-0.36 * np.cos(2.0 * np.pi * u) * amp_jitter[step_idx])
    step_roll_low_deg = walk_env * (1.05 * np.sin(np.pi * phi) * lat_jitter[step_idx])

    # 3. High-frequency heel-strike ringing (10.8-13.8 Hz, ~80 ms decay) — UNCORRECTED by EIS!
    dz_hf = np.zeros(n, dtype=np.float64)
    pitch_hf_deg = np.zeros(n, dtype=np.float64)
    roll_hf_deg = np.zeros(n, dtype=np.float64)
    yaw_hf_deg = np.zeros(n, dtype=np.float64)

    all_strikes: list[tuple[float, float, int]] = []
    for k, ts in enumerate(step_times_list):
        i_hit = min(int(round(ts * hz)), n - 1)
        w_env = float(walk_env[i_hit])
        if w_env > 0.22:
            strength = w_env * float(jolt_jitter[min(k, max_steps - 1)]) * (1.08 if k % 2 == 0 else 0.92)
            sign_lr = 1 if k % 2 == 0 else -1
            all_strikes.append((ts, strength, sign_lr))
    all_strikes.extend(extra_ring_events)

    for ts, strength, sign_lr in all_strikes:
        i0 = max(0, int(math.floor(ts * hz)))
        i1 = min(n, i0 + int(math.ceil(0.18 * hz)))  # 180 ms window covers full decay
        if i1 <= i0:
            continue
        dt_hit = t[i0:i1] - ts
        mask = dt_hit >= 0.0
        dt_pos = dt_hit[mask]
        f_ring = rng.uniform(10.8, 13.8)    # 10-15 Hz damped skull/glasses resonance (inside 15 Hz Nyquist!)
        tau_dec = rng.uniform(0.030, 0.044) # decays to ~15% in ~70-85 ms
        # Sharp heel-impact onset + damped ringing oscillation
        attack = 1.0 - np.exp(-dt_pos / 0.0045)
        ring = np.exp(-dt_pos / tau_dec) * np.sin(2.0 * np.pi * f_ring * dt_pos + 0.15) * attack
        thump = -np.exp(-((dt_pos - 0.014) / 0.011) ** 2)

        idx_slice = np.arange(i0, i1)[mask]
        dz_hf[idx_slice] += strength * (0.0085 * thump - 0.0048 * ring)
        pitch_hf_deg[idx_slice] += strength * (0.68 * thump - 0.88 * ring)
        roll_hf_deg[idx_slice] += strength * sign_lr * (0.28 * thump + 0.46 * ring)
        # Heel-strike impact acts mostly in the sagittal plane (pitch/z) and lightly in roll; yaw stays steadier
        yaw_hf_deg[idx_slice] += strength * sign_lr * (0.06 * ring)

    # 4. Broadband 1/f micro-motion (0.6-14 Hz) so spectrum has a realistic floor between harmonics
    active_env = 0.20 + 0.80 * walk_env
    pitch_hf_deg += active_env * _bandlimited_pink_noise(n, hz, 1.2, 13.8, rms=0.16, rng=rng, alpha=0.65)
    yaw_hf_deg += active_env * _bandlimited_pink_noise(n, hz, 1.2, 13.5, rms=0.045, rng=rng, alpha=0.75)
    roll_hf_deg += active_env * _bandlimited_pink_noise(n, hz, 1.2, 13.8, rms=0.17, rng=rng, alpha=0.65)
    dz_hf += active_env * _bandlimited_pink_noise(n, hz, 1.5, 13.8, rms=0.0022, rng=rng, alpha=0.70)
    dlat_hf = active_env * _bandlimited_pink_noise(n, hz, 1.5, 13.5, rms=0.0024, rng=rng, alpha=0.75)

    # Very subtle fixation VOR micro-motion (near-zero drift during holds: < 0.08 deg RMS!)
    vor_yaw_deg = _bandlimited_pink_noise(n, hz, 0.22, 1.8, rms=0.055, rng=rng, alpha=0.90)
    vor_pitch_deg = _bandlimited_pink_noise(n, hz, 0.22, 1.8, rms=0.065, rng=rng, alpha=0.90)
    vor_roll_deg = _bandlimited_pink_noise(n, hz, 0.20, 1.6, rms=0.14, rng=rng, alpha=0.90)

    # 5. Voluntary saccadic gaze schedule
    yaw_gaze_deg, pitch_gaze_deg, roll_bias_deg = _build_saccade_gaze(t, fixations, seed=seed)

    # 6. Low-frequency-only EIS (smart glasses / action-cam style):
    #    - Voluntary saccades pass cleanly (only tiny 15 ms smoothing to avoid mathematical corner kink)
    #    - Low-frequency gait bob/sway/pitch/roll (< 4 Hz) are damped ~55-60% by EIS
    #    - High-frequency heel-strike ringing (10-14 Hz) & broadband micro-vibration pass UNCORRECTED!
    sigma_sacc = 0.014 * hz
    sigma_eis = 0.095 * hz

    yaw_vol = gaussian_filter1d(yaw_gaze_deg, sigma=sigma_sacc, mode="nearest")
    pitch_vol = gaussian_filter1d(pitch_gaze_deg, sigma=sigma_sacc, mode="nearest")
    roll_vol = gaussian_filter1d(roll_bias_deg + sidestep_roll_deg, sigma=0.04 * hz, mode="nearest")

    # Damped low-freq gait components (residual ~40-48% of low-freq gait survives EIS)
    dz_gait_eis = 0.44 * dz_gait_low + 0.56 * gaussian_filter1d(dz_gait_low, sigma=sigma_eis, mode="nearest")
    dlat_gait_eis = 0.46 * d_lat_gait_low + 0.54 * gaussian_filter1d(d_lat_gait_low, sigma=sigma_eis, mode="nearest")
    pitch_gait_eis = 0.42 * step_pitch_low_deg + 0.58 * gaussian_filter1d(step_pitch_low_deg, sigma=sigma_eis, mode="nearest")
    roll_gait_eis = 0.48 * step_roll_low_deg + 0.52 * gaussian_filter1d(step_roll_low_deg, sigma=sigma_eis, mode="nearest")

    # Combine low-freq EIS output with UNCORRECTED high-frequency heel-strike ringing & broadband tremor
    yaw_rad = np.deg2rad(yaw_vol + vor_yaw_deg + yaw_hf_deg)
    pitch_rad = np.deg2rad(pitch_vol + vor_pitch_deg + pitch_gait_eis + stepdown_pitch_deg + pitch_hf_deg)
    roll_rad = np.deg2rad(roll_vol + vor_roll_deg + roll_gait_eis + roll_hf_deg)

    # Neck-pivot position in world space
    lat_total = sidestep_lat + dlat_gait_eis + idle_lat + dlat_hf
    pivot_x = base_x + rx * lat_total
    pivot_y = base_y + ry * lat_total
    pivot_z = (EYE_HEIGHT - NECK_PIVOT_DROP_M) + dz_gait_eis + idle_z + stepdown_z + dz_hf

    # Rigid-body smart-glasses temple offset around the neck pivot
    cp = np.cos(pitch_rad)
    sp = np.sin(pitch_rad)
    sy = np.sin(yaw_rad)
    cy = np.cos(yaw_rad)
    fwd_x = sy * cp
    fwd_y = cy * cp
    fwd_z = sp
    # Right vector before roll (horizontal cross product fwd x +Z = (cy, -sy, 0))
    r_x = cy
    r_y = -sy
    r_z = np.zeros_like(cy)
    # Up vector before roll = right x fwd
    u_x = -sy * sp
    u_y = -cy * sp
    u_z = cp
    cr = np.cos(roll_rad)
    sr = np.sin(roll_rad)
    right_x = r_x * cr - u_x * sr
    right_y = r_y * cr - u_y * sr
    right_z = r_z * cr - u_z * sr
    up_x = r_x * sr + u_x * cr
    up_y = r_y * sr + u_y * cr
    up_z = r_z * sr + u_z * cr

    cam_x = pivot_x + TEMPLE_RIGHT_M * right_x + TEMPLE_FWD_M * fwd_x + NECK_PIVOT_DROP_M * up_x
    cam_y = pivot_y + TEMPLE_RIGHT_M * right_y + TEMPLE_FWD_M * fwd_y + NECK_PIVOT_DROP_M * up_y
    cam_z = pivot_z + TEMPLE_RIGHT_M * right_z + TEMPLE_FWD_M * fwd_z + NECK_PIVOT_DROP_M * up_z

    pos = np.column_stack([cam_x, cam_y, cam_z])

    return WalkingTrajectory(
        dt=dt,
        duration=duration,
        pos=pos,
        yaw_rad=yaw_rad,
        pitch_rad=pitch_rad,
        roll_rad=roll_rad,
        speed=speed,
        step_times=np.array(step_times_list, dtype=np.float64),
    )


def build_walking_trajectory(
    duration: float | None = None,
    seed: int = 2300,
    clip: str = "A",
) -> WalkingTrajectory:
    """Build the head-mounted walking trajectory for Clip A (Bank junction -> Poultry),
    Clip B (Cheapside past St Mary-le-Bow), or Clip C (west Cheapside -> St Paul's Cathedral)."""
    clip_u = clip.upper()
    if duration is None:
        duration = CLIP_DURATIONS.get(clip_u, CLIP_DURATION)

    hz = 240.0
    n = int(round(duration * hz)) + 1
    t = np.linspace(0.0, duration, n)

    if clip_u == "A":
        # Clip A (28 s): Bank of England -> Bank junction -> Royal Exchange & Eastern Skyline ->
        # Mansion House & Walbrook -> Poultry & No 1 Poultry.
        waypoints = np.array([
            [9.5, 13.0],
            [5.5, 11.8],
            [-3.0, 8.2],
            [-14.5, 4.6],
            [-26.5, 4.2],
            [-36.0, 5.2],
        ], dtype=np.float64)

        # Irregular walking speed with brief pause at Bank junction, slight check before crossing,
        # brief hesitation during sidestep (~17.5 s), and slight slowing into Poultry.
        speed = np.zeros_like(t)
        speed += 1.12 * _smoothstep(1.9, 2.7, t) * (1.0 - _smoothstep(4.4, 5.1, t))
        speed += 1.68 * _smoothstep(9.3, 10.5, t) * (1.0 - 0.58 * _smoothstep(26.2, duration, t))
        # Gait event: brief slowing while checking kerb & crossing Bank junction (10.5..11.6 s)
        speed *= 1.0 - 0.24 * _smoothstep(10.4, 10.9, t) * (1.0 - _smoothstep(11.3, 12.0, t))
        # Gait event: slight slowing during lateral sidestep around oncoming pedestrian/pod (~17.5 s)
        speed *= 1.0 - 0.20 * _smoothstep(16.8, 17.4, t) * (1.0 - _smoothstep(18.0, 18.8, t))
        speed *= 1.0 + 0.035 * np.sin(2.0 * np.pi * 0.29 * t + 0.7) * (speed > 0.3)

        # Saccadic head fixations: (t_turn_start, turn_dur, yaw_deg, pitch_deg, roll_bias_deg)
        # Note: with ~15.3 mm lens (~99 deg horiz / ~66 deg vert FOV), slight downward walking pitch
        # (-3 to +4 deg) frames street + full classical facades; look-ups at +20..+24 deg capture full spires!
        fixations = [
            (0.00, 0.00,  31.0,   6.5, -0.9),   # Bank of England Soane wall + Baker upper block (hold 0..2.6s)
            (2.65, 0.26,  42.0, -16.5, -0.4),   # Quick glance down at paving as we step forward
            (3.35, 0.28,  46.0,   2.5,  0.6),   # Look up ahead toward Bank junction
            (4.70, 0.34,  79.0,   3.0,  1.2),   # Crisp saccade east -> Royal Exchange portico & Wellington (hold 5.0..6.7s)
            (6.75, 0.34,  82.5,  23.5,  0.8),   # Quick tilt UP -> Eastern Skyline supertalls, sky parks & air streams
            (8.85, 0.30,  85.0,   1.0,  0.2),   # Quick tilt back down to street level
            (9.45, 0.36, 152.0,  -1.5,  1.6),   # Quick sideways check toward Cornhill before crossing
            (10.35, 0.25, 196.0, -19.5, 0.5),   # Glance down at kerb/drainage rill before step-down at 11.4s
            (11.15, 0.34, 229.0,  1.5, -1.3),   # Crisp turn SW -> Mansion House portico & sunlit Walbrook (hold 11.5..14.6s)
            (14.65, 0.32, 268.0, -2.5, -0.6),   # Turn west along Mansion House St into Poultry mouth
            (16.85, 0.26, 286.0, -13.5, 1.4),   # Quick glance right-down during sidestep around pedestrian/pod
            (17.75, 0.28, 273.0, -2.0, -0.8),   # Lock back forward down Mansion House St
            (21.40, 0.24, 267.0, -18.5, -0.3),  # Natural glance down at setts/paving
            (22.15, 0.28, 274.0,  1.5,  0.9),   # Back up toward Poultry canopies & shops
            (25.20, 0.30, 272.5,  5.5,  0.5),   # Crisp settling hold on No 1 Poultry, canopies & Cheapside beyond
        ]
        sidesteps = [(17.6, 1.7, 0.46)]         # Sidestep ~46 cm right around oncoming pedestrian/pod
        step_downs = [(11.35, 0.11)]            # Step down off kerb / Walbrook drainage rill

        return _synthesize_headcam_trajectory(
            waypoints, t, speed, fixations, duration,
            sidesteps=sidesteps, step_downs=step_downs, hz=hz, seed=seed,
        )

    if clip_u == "B":
        # Clip B (25 s): walking west along Cheapside (~33 m), approaching and passing St Mary-le-Bow,
        # brief look-up at Wren's full steeple, side check, sidestep, brief skyline look-up, closing view.
        waypoints = np.array([
            [-284.0, 70.0],
            [-296.0, 73.3],
            [-309.0, 77.0],
            [-322.0, 80.6],
        ], dtype=np.float64)

        speed = np.full_like(t, 1.44)
        # Slowing gently while glancing up at St Mary-le-Bow steeple
        speed *= 1.0 - 0.34 * _smoothstep(6.6, 7.6, t) * (1.0 - _smoothstep(9.8, 11.0, t))
        # Slight hesitation during sidestep near Bow Churchyard
        speed *= 1.0 - 0.18 * _smoothstep(14.8, 15.4, t) * (1.0 - _smoothstep(16.2, 17.0, t))
        # Slight slowing during Cheapside skyline look-up
        speed *= 1.0 - 0.24 * _smoothstep(18.0, 18.8, t) * (1.0 - _smoothstep(20.4, 21.4, t))
        speed *= 1.0 - 0.16 * _smoothstep(23.0, duration, t)
        speed *= 1.0 + 0.035 * np.sin(2.0 * np.pi * 0.27 * t + 0.4)

        fixations = [
            (0.00, 0.00, 278.5,   3.5,  0.8),   # Walking west down Cheapside, Bow Clock ahead-left (hold 0..3.6s)
            (3.65, 0.24, 274.0, -17.5,  0.2),   # Glance down at Cheapside paving
            (4.35, 0.26, 266.0,   4.0, -0.7),   # Look back up approaching St Mary-le-Bow
            (6.55, 0.36, 244.0,  37.5, -1.6),   # Crisp turn left + quick tilt UP -> full Baroque steeple & gilded dragon
            (9.85, 0.32, 240.0,   1.5, -0.5),   # Quick tilt back down to street level
            (10.85, 0.32, 304.0, -1.5,  1.5),   # Quick side check right across Cheapside
            (11.75, 0.34, 232.0,  2.5, -1.1),   # Crisp turn back left -> St Mary-le-Bow doorway & Bow Churchyard (hold 12.1..14.7s)
            (14.80, 0.26, 268.0, -16.5, 1.3),   # Glance down-right during sidestep around pedestrian
            (15.65, 0.28, 281.0, -1.5,  0.6),   # Turn forward west down Cheapside
            (18.10, 0.32, 286.0, 19.5,  0.9),   # Brief quick look-up -> Farringdon/Holborn spires, wide sky park & air streams
            (20.30, 0.28, 283.0, -15.5, -0.4),  # Quick tilt down + glance at uneven sett dip (step-down at 21.3s)
            (21.45, 0.28, 283.5,  3.5, -0.8),   # Crisp settle onto closing view west down Cheapside (hold 21.8..25s)
        ]
        sidesteps = [(15.6, 1.6, 0.44)]         # Sidestep right near Bow Churchyard
        step_downs = [(21.25, 0.095)]           # Uneven sett/drainage channel dip

        return _synthesize_headcam_trajectory(
            waypoints, t, speed, fixations, duration,
            sidesteps=sidesteps, step_downs=step_downs, hz=hz, seed=seed + 101,
        )

    if clip_u == "C":
        # Clip C (28 s): West Cheapside / New Change -> NE Churchyard Gate -> quick right look-up across
        # Northern/Eastern vertical city -> churchyard gardens -> climactic look-up at St Paul's Dome.
        waypoints = np.array([
            [-557.5, 118.2],
            [-562.2, 116.0],
            [-566.4, 114.2],
            [-569.6, 109.6],
            [-573.2, 105.4],
            [-583.8, 105.2],
            [-594.8, 104.7],
        ], dtype=np.float64)

        speed = np.full_like(t, 1.72)
        # Slowing / brief pause at the NE gate threshold while checking & admiring the northern vertical city
        speed *= 1.0 - 0.60 * _smoothstep(5.1, 6.1, t) * (1.0 - _smoothstep(9.5, 10.8, t))
        # Slight hesitation during garden sidestep
        speed *= 1.0 - 0.18 * _smoothstep(17.2, 17.8, t) * (1.0 - _smoothstep(18.6, 19.4, t))
        # Coming to a peaceful halt right in front of St Paul's Dome
        speed *= 1.0 - _smoothstep(24.8, 26.6, t)
        speed *= 1.0 + 0.035 * np.sin(2.0 * np.pi * 0.24 * t + 1.2) * (speed > 0.3)

        fixations = [
            (0.00, 0.00, 234.0,  12.5, -0.7),   # Approaching NE Churchyard Gate & St Paul's Dome ahead (hold 0..3.1s)
            (3.15, 0.28, 198.0, -13.5, -1.2),   # Quick side check left + glance at footing before gate
            (3.95, 0.28, 236.0,   7.5,  0.4),   # Back to gate piers
            (5.45, 0.38, 336.0,   9.0,  1.8),   # Crisp turn right past Paternoster Square as skyline opens
            (6.45, 0.36,  42.0,  20.5,  1.2),   # Fast saccade NNE + tilt UP -> Northern/Eastern 3-rank vertical city & sky park
            (8.35, 0.28,  54.0,  21.5,  0.6),   # Secondary saccade across eastern towers & high air streams
            (9.85, 0.36, 326.0,   5.5, -1.6),   # Turning back toward the churchyard
            (10.85, 0.36, 234.0, -17.5, -0.5),  # Turning onto garden walk + glance down at gate threshold (step-down 12.0s)
            (12.25, 0.30, 233.0,  6.5,  0.9),   # Stepping into sunlit churchyard gardens (hold 12.6..17.2s)
            (17.25, 0.26, 248.0, -16.5, 1.3),   # Quick glance down-right during sidestep around garden visitor
            (18.10, 0.28, 227.5,  8.5, -0.6),   # Looking back ahead toward St Paul's Choir & Bastion
            (20.15, 0.32, 226.0, 15.0, -0.9),   # Close approach: carved Portland walls & 32-column Drum looming above
            (24.45, 0.36, 225.0, 23.5, -0.5),   # First beat of awe-struck look-up as we slow to a stop
            (25.85, 0.38, 224.5, 31.0,  0.4),   # Final crisp tilt UP -> Drum, Ribbed Lead Dome, Golden Gallery & Lantern
        ]
        sidesteps = [(17.9, 1.7, -0.45)]        # Sidestep slightly left along the garden path
        step_downs = [(11.95, 0.11)]            # Step down at the NE churchyard gate threshold

        return _synthesize_headcam_trajectory(
            waypoints, t, speed, fixations, duration,
            sidesteps=sidesteps, step_downs=step_downs, hz=hz, seed=seed + 202,
        )

    raise ValueError(f"Unknown clip '{clip}' (expected 'A', 'B', or 'C')")


def create_walking_camera(scene: bpy.types.Scene) -> bpy.types.Object:
    """Create the wide-angle head-mounted camera (13.2 mm raw -> ~15.3 mm effective after EIS crop)."""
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
    lens_mm: float = INSPECTION_LENS_MM,
) -> None:
    """Pose the camera at an arbitrary static world viewpoint (compass yaw CW from +Y North)."""
    if cam_obj.animation_data:
        cam_obj.animation_data_clear()
    cam_obj.data.lens = lens_mm
    fwd_np, right_np, up_np = _angles_to_axes_np(
        math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)
    )
    rot_mat = Matrix((
        (float(right_np[0]), float(up_np[0]), float(-fwd_np[0])),
        (float(right_np[1]), float(up_np[1]), float(-fwd_np[1])),
        (float(right_np[2]), float(up_np[2]), float(-fwd_np[2])),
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
    """Pose camera at `frame` and optionally keyframe sub-frame samples for crisp exposure-driven
    short-shutter motion blur (1/500-1/2000 s)."""
    cam_obj.data.lens = LENS_MM
    if keyframe_motion_blur and scene.render.use_motion_blur:
        if cam_obj.animation_data:
            cam_obj.animation_data_clear()
        prev_rot = None
        # Sub-frame samples around `frame` accurately capture fast saccade velocities & 10-15 Hz heel-strike
        # bursts within short daylight shutters without Bezier overshoot between integer frames.
        sub_offsets = (-0.25, 0.0, 0.25)
        for df in sub_offsets:
            f = frame + df
            t = max(0.0, min(traj.duration, f / float(fps)))
            loc, rot = traj.sample(t)
            if prev_rot is not None:
                rot = rot.to_matrix().to_euler("XYZ", prev_rot)
            prev_rot = rot
            cam_obj.location = loc
            cam_obj.rotation_euler = rot
            cam_obj.keyframe_insert(data_path="location", frame=f)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        # Set LINEAR interpolation so short shutter velocity matches exact finite difference around frame
        if cam_obj.animation_data and cam_obj.animation_data.action:
            act = cam_obj.animation_data.action
            fcurves = getattr(act, "fcurves", None)
            if fcurves is None and hasattr(act, "layers"):
                fcurves = []
                for layer in act.layers:
                    for strip in layer.strips:
                        for cb in strip.channelbags:
                            fcurves.extend(cb.fcurves)
            for fc in (fcurves or ()):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        scene.frame_set(frame)
    else:
        t = max(0.0, min(traj.duration, frame / float(fps)))
        loc, rot = traj.sample(t)
        scene.frame_set(frame)
        cam_obj.location = loc
        cam_obj.rotation_euler = rot
