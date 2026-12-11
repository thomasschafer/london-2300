"""First-person head-mounted camera: a walking head, measured against human data, seen through gyro EIS.

The trajectory is built in two layers, as a real device produces it:

1. The head. Gaze shifts follow the head's main sequence (duration ~0.30 + 0.005 * amplitude s, bell-shaped
   velocity peaking at 60-175 deg/s, a slow tail and occasional small corrective follow-ups), spaced seconds
   apart. Between them the head is never still: 1/f wander (0.05-0.6 Hz), yaw and roll at stride frequency,
   a pitch counter-rotation at step frequency, and only small high-frequency rotation. The gait is regular
   (2-3% step-time variability) with irregularity coming from explicit events (sidesteps, step-downs, slowing).
   Heel strikes jolt mostly in translation (a ~7 mm thump), barely in rotation.
2. Gyro EIS. The delivered rotation is the head rotation through a near-critically-damped ~1 Hz low-pass with
   5 frames of look-ahead, the correction clamped to the crop margin and dragged along when it runs out. It
   applies to all rotational frequencies and never to translation. Motion blur within an exposure and the
   residual ~15% rolling shutter come from the raw head motion, which EIS can't undo.

The lens renders at 13.2 mm (107.5 deg raw horizontal FOV); postprocess.py crops the EIS margin and adds barrel
distortion for a ~99 deg delivered FOV (~15.3 mm full-frame equivalent). Everything is synthesised at 240 Hz from
fixed seeds, so every render worker rebuilds the identical trajectory.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Matrix, Vector
from scipy.interpolate import CubicSpline
from scipy.special import betainc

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

TRAJECTORY_HZ = 240.0

# Gyro EIS: near-critically-damped 2nd-order low-pass on head rotation, with look-ahead (frames of latency the
# device buffers before output), and a correction limit set by the crop margin (yaw, pitch, roll in degrees).
EIS_CUTOFF_HZ = 1.0
EIS_ZETA = 0.95
EIS_LOOKAHEAD_FRAMES = 5
EIS_MARGIN_DEG = (5.0, 4.0, 3.5)
# Fraction of the rolling-shutter skew left after EIS's per-row correction (~2.6 ms equivalent of 17.5 ms readout)
EIS_RS_RESIDUAL = 0.15

# Head main sequence: bell-shaped velocity (Beta(2, 3) profile, peak at a third of the movement), a slow tail
# carrying TAIL_FRAC of the amplitude, and a peak-velocity cap that lengthens big head-and-body turns.
_PROFILE_A, _PROFILE_B = 2.0, 3.0
_PROFILE_PEAK = 1.7778  # max of the Beta(2, 3) density: peak velocity = _PROFILE_PEAK * amplitude / duration
TAIL_FRAC = 0.07
TAIL_EXTRA_SEC = 0.55
PEAK_SPEED_CAP_DEG_S = 160.0
CORRECTIVE_PROB = 0.30

# Key timestamps per clip (inside the holds of the key looks)
KEY_MOMENTS_BY_CLIP: dict[str, dict[str, float]] = {
    "A": {
        "bank_of_england": 1.2,
        "royal_exchange": 4.0,
        "eastern_skyline_lookup": 6.2,
        "mansion_house": 13.0,
        "poultry": 27.0,
    },
    "B": {
        "cheapside_approach": 0.6,
        "st_mary_le_bow_steeple": 6.8,
        "st_mary_le_bow_pass": 12.0,
        "cheapside_mid": 17.5,
        "cheapside_west": 24.0,
    },
    "C": {
        "churchyard_gate": 1.0,
        "vertical_city_lookup": 8.2,
        "churchyard_gardens": 14.5,
        "st_pauls_close_approach": 22.4,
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


@dataclass(frozen=True)
class Gaze:
    """A gaze target: the head starts moving towards (yaw, pitch, roll) at time t (seconds).
    Yaw is a compass heading in degrees (0 = north, clockwise), pitch is + up, roll is + tilt right."""
    t: float
    yaw: float
    pitch: float
    roll: float = 0.0


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bell(u: np.ndarray) -> np.ndarray:
    """Head-movement position profile 0 -> 1 with a bell-shaped, slightly late-skewed velocity."""
    return betainc(_PROFILE_A, _PROFILE_B, np.clip(u, 0.0, 1.0))


def head_movement_duration(amp_deg: float) -> float:
    """Head main sequence duration for a gaze shift of `amp_deg`, lengthened so the peak stays under the cap
    (big shifts become combined head-and-body turns)."""
    main_seq = 0.30 + 0.005 * amp_deg
    for_cap = _PROFILE_PEAK * (1.0 - TAIL_FRAC) * amp_deg / PEAK_SPEED_CAP_DEG_S
    return max(main_seq, for_cap)


def _unwrap_angle_deg(prev_deg: float, target_deg: float) -> float:
    ang = float(target_deg)
    while ang - prev_deg > 180.0:
        ang -= 360.0
    while ang - prev_deg < -180.0:
        ang += 360.0
    return ang


def _build_head_gaze(
    t: np.ndarray,
    gazes: list[Gaze],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voluntary head orientation (yaw, pitch, roll in degrees) from a gaze schedule on the head main sequence."""
    if len(gazes) < 1:
        raise ValueError("Gaze schedule needs at least one entry")
    for a, b in zip(gazes, gazes[1:]):
        if b.t <= a.t:
            raise ValueError(f"Gaze schedule out of order at t={b.t}")
    g0 = gazes[0]
    yaw = np.full_like(t, g0.yaw, dtype=np.float64)
    pitch = np.full_like(t, g0.pitch, dtype=np.float64)
    roll = np.full_like(t, g0.roll, dtype=np.float64)

    cur_y, cur_p, cur_r = g0.yaw, g0.pitch, g0.roll
    for g in gazes[1:]:
        tgt_y = _unwrap_angle_deg(cur_y, g.yaw)
        dy, dp, dr = tgt_y - cur_y, g.pitch - cur_p, g.roll - cur_r
        amp = math.hypot(dy * math.cos(math.radians(0.5 * (cur_p + g.pitch))), dp)

        # Head movements usually undershoot slightly; ~30% of the time a small follow-up finishes the shift.
        corrective = amp > 8.0 and rng.random() < CORRECTIVE_PROB
        frac_c = float(rng.uniform(0.06, 0.12)) if corrective else 0.0
        dur = head_movement_duration(amp * (1.0 - frac_c))

        u = (t - g.t) / dur
        main = (1.0 - TAIL_FRAC) * _bell(u) + TAIL_FRAC * _bell((t - g.t) / (dur + TAIL_EXTRA_SEC))
        yaw += (1.0 - frac_c) * dy * main
        pitch += (1.0 - frac_c) * dp * main
        roll += dr * main
        # A slight bank into large yaw turns
        if abs(dy) > 15.0:
            bank = np.where((u > 0.0) & (u < 1.0), np.sin(np.pi * np.clip(u, 0.0, 1.0)), 0.0)
            roll += 0.6 * float(np.clip(dy / 45.0, -1.0, 1.0)) * bank

        if corrective:
            # The follow-up mostly continues the shift, deviating a little in direction
            dev = math.radians(float(rng.uniform(-25.0, 25.0)))
            cy_, cp_ = frac_c * dy, frac_c * dp
            cy2 = cy_ * math.cos(dev) - cp_ * math.sin(dev)
            cp2 = cy_ * math.sin(dev) + cp_ * math.cos(dev)
            t_c = g.t + dur + float(rng.uniform(0.08, 0.25))
            d_c = head_movement_duration(math.hypot(cy2, cp2))
            prof = _bell((t - t_c) / d_c)
            yaw += cy2 * prof
            pitch += cp2 * prof
            tgt_y = cur_y + (1.0 - frac_c) * dy + cy2
            g_pitch = cur_p + (1.0 - frac_c) * dp + cp2
        else:
            g_pitch = g.pitch
        cur_y, cur_p, cur_r = tgt_y, g_pitch, g.roll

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
    lo_env = np.clip((freqs - f_lo * 0.5) / max(f_lo * 0.5, 1e-4), 0.0, 1.0)
    hi_env = np.clip((f_hi * 1.15 - freqs) / max(f_hi * 0.25, 1e-4), 0.0, 1.0)
    mask = lo_env * hi_env
    weight = np.where(freqs > 1e-4, mask / np.power(np.maximum(freqs, f_lo), alpha), 0.0)
    sig = np.fft.irfft(spec * weight, n=n)
    cur_rms = float(np.sqrt(np.mean(sig * sig)))
    if cur_rms > 1e-9:
        sig *= rms / cur_rms
    return sig


def _per_step_smooth(values: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Interpolate per-step values smoothly across the continuous step phase."""
    k = np.arange(len(values), dtype=np.float64)
    return np.interp(phi, k, values)


def _soft_limit(c: np.ndarray, knee: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """Identity up to `knee`, then compress smoothly so |output| never exceeds `limit`."""
    a = np.abs(c)
    over = a > knee
    out = c.copy()
    span = limit - knee
    out[over] = np.sign(c[over]) * (knee[over] + span[over] * np.tanh((a[over] - knee[over]) / span[over]))
    return out


def gyro_eis(head_deg: np.ndarray, hz: float) -> np.ndarray:
    """Stabilised output rotation (N, 3: yaw, pitch, roll degrees) from raw head rotation.

    A near-critically-damped 2nd-order low-pass (cut-off EIS_CUTOFF_HZ) follows the head rotation
    EIS_LOOKAHEAD_FRAMES ahead, cancelling most of its group delay. The correction (output minus head) is the
    rotation the crop window applies; it is soft-limited to the margin, and when the filter falls further behind
    than the margin allows its state is dragged along with the head. Like real pan detection, the cut-off rises
    as the correction grows, so deliberate turns are followed closely while small jitter is still removed.
    """
    n = head_deg.shape[0]
    dt = 1.0 / hz
    # -3 dB point of a critically damped 2nd-order low-pass is 0.6436 * wn
    wn = 2.0 * math.pi * EIS_CUTOFF_HZ / 0.6436
    look = int(round(EIS_LOOKAHEAD_FRAMES / float(FPS) * hz))
    tgt = np.concatenate([head_deg[look:], np.repeat(head_deg[-1:], look, axis=0)], axis=0)
    head_vel = np.gradient(head_deg, dt, axis=0)

    margin = np.array(EIS_MARGIN_DEG, dtype=np.float64)
    state_limit = 1.3 * margin
    knee = 0.6 * margin

    x = tgt[0].copy()
    v = head_vel[0].copy()
    out = np.empty_like(head_deg)
    for i in range(n):
        w = wn * (1.0 + 4.0 * np.square((x - head_deg[i]) / margin))
        acc = w * w * (tgt[i] - x) - 2.0 * EIS_ZETA * w * v
        v = v + acc * dt
        x = x + v * dt
        c = x - head_deg[i]
        over = np.abs(c) > state_limit
        if over.any():
            x = np.where(over, head_deg[i] + np.sign(c) * state_limit, x)
            v = np.where(over, head_vel[i], v)
            c = x - head_deg[i]
        out[i] = head_deg[i] + _soft_limit(c, knee, margin)
    return out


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


def _axes_to_matrix(yaw: float, pitch: float, roll: float) -> Matrix:
    fwd_np, right_np, up_np = _angles_to_axes_np(yaw, pitch, roll)
    # Blender camera looks along -Z, with +X right and +Y up
    return Matrix((
        (float(right_np[0]), float(up_np[0]), float(-fwd_np[0])),
        (float(right_np[1]), float(up_np[1]), float(-fwd_np[1])),
        (float(right_np[2]), float(up_np[2]), float(-fwd_np[2])),
    ))


@dataclass
class WalkingTrajectory:
    """Head-cam trajectory at 240 Hz: camera position, raw head rotation and EIS-stabilised output rotation."""
    dt: float
    duration: float
    pos: np.ndarray            # (N, 3) world position of the lens (temple offset around the neck pivot)
    yaw_rad: np.ndarray        # (N,) stabilised output: compass heading (0 = +Y north, clockwise positive)
    pitch_rad: np.ndarray      # (N,) stabilised output: elevation (+ = up)
    roll_rad: np.ndarray       # (N,) stabilised output: bank (+ = tilt right)
    head_yaw_rad: np.ndarray   # (N,) raw head (sensor) rotation, same conventions
    head_pitch_rad: np.ndarray
    head_roll_rad: np.ndarray
    speed: np.ndarray          # (N,) walking speed m/s
    step_times: np.ndarray     # (M,) heel-strike times

    def _interp(self, arr: np.ndarray, t: float) -> float:
        tc = max(0.0, min(self.duration, float(t)))
        idx_f = tc / self.dt
        i0 = min(int(math.floor(idx_f)), len(arr) - 1)
        i1 = min(i0 + 1, len(arr) - 1)
        frac = idx_f - i0
        return float(arr[i0] * (1.0 - frac) + arr[i1] * frac)

    def sample_angles(self, t: float) -> tuple[float, float, float]:
        """Stabilised output (yaw, pitch, roll) in radians at time t."""
        return self._interp(self.yaw_rad, t), self._interp(self.pitch_rad, t), self._interp(self.roll_rad, t)

    def sample_head_angles(self, t: float) -> tuple[float, float, float]:
        """Raw head (yaw, pitch, roll) in radians at time t."""
        return (self._interp(self.head_yaw_rad, t), self._interp(self.head_pitch_rad, t),
                self._interp(self.head_roll_rad, t))

    def sample_position(self, t: float) -> np.ndarray:
        return np.array([self._interp(self.pos[:, k], t) for k in range(3)], dtype=np.float64)

    def camera_axes(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World (fwd, right, up) unit vectors of the delivered (stabilised) view at time t."""
        return _angles_to_axes_np(*self.sample_angles(t))

    def rolling_shutter_deltas(
        self,
        t_center: float,
        n_rows: int,
        readout_sec: float = 0.0175,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-row (dyaw, dpitch, droll) in radians left after EIS's rolling-shutter correction.

        Row 0 (top) is read at t_center - readout/2 and the last row at t_center + readout/2. The skew comes from
        the raw head rotation during readout, of which EIS corrects all but EIS_RS_RESIDUAL.
        """
        t_grid = np.arange(len(self.head_yaw_rad), dtype=np.float64) * self.dt
        t_rows = np.clip(t_center + np.linspace(-0.5, 0.5, n_rows) * readout_sec, 0.0, self.duration)
        out = []
        for arr in (self.head_yaw_rad, self.head_pitch_rad, self.head_roll_rad):
            d = (np.interp(t_rows, t_grid, arr) - self._interp(arr, t_center)) * EIS_RS_RESIDUAL
            out.append(d.astype(np.float32))
        return out[0], out[1], out[2]

    def sample_exposure(self, t_center: float, t: float) -> tuple[Vector, Matrix]:
        """Camera pose at time t within the exposure centred on t_center: the stabilised orientation of the frame
        plus the raw head rotation since t_center (EIS can't remove blur within an exposure), and the raw
        position (EIS never corrects translation)."""
        yo, po, ro = self.sample_angles(t_center)
        yh0, ph0, rh0 = self.sample_head_angles(t_center)
        yh, ph, rh = self.sample_head_angles(t)
        rot = _axes_to_matrix(yo + (yh - yh0), po + (ph - ph0), ro + (rh - rh0))
        p = self.sample_position(t)
        return Vector((float(p[0]), float(p[1]), float(p[2]))), rot

    def fingerprint(self, fps: int = FPS) -> str:
        """Short hash of the per-frame stabilised pose, to tie stored exposure metering to this trajectory."""
        tf = np.arange(0.0, self.duration + 1e-9, 1.0 / fps)
        idx = np.clip(np.round(tf / self.dt).astype(int), 0, len(self.yaw_rad) - 1)
        data = np.concatenate([
            np.round(self.pos[idx], 3).ravel(),
            np.round(np.degrees(self.yaw_rad[idx]), 2),
            np.round(np.degrees(self.pitch_rad[idx]), 2),
        ])
        return hashlib.sha1(data.astype(np.float64).tobytes()).hexdigest()[:16]


@dataclass(frozen=True)
class WalkPath:
    """Walking route: a spline through `waypoints`, optionally preceded by a straight lead-in leg from
    `lead_in_from` to the first waypoint (walked before turning onto the spline, e.g. stroll, stop, turn back)."""
    waypoints: tuple[tuple[float, float], ...]
    lead_in_from: tuple[float, float] | None = None


def _path_positions(path: WalkPath, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(x, y, tangent_x, tangent_y) at distance `dist` along the route."""
    wp = np.array(path.waypoints, dtype=np.float64)
    seg_lens = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum_s[-1])
    sx = CubicSpline(cum_s, wp[:, 0], bc_type="natural")
    sy = CubicSpline(cum_s, wp[:, 1], bc_type="natural")

    lead = 0.0
    if path.lead_in_from is not None:
        p0 = np.array(path.lead_in_from, dtype=np.float64)
        lead = float(np.linalg.norm(wp[0] - p0))
    if float(dist[-1]) > lead + total + 0.05:
        raise ValueError(f"Walk covers {dist[-1]:.1f} m but the route is only {lead + total:.1f} m long")

    s_main = np.clip(dist - lead, 0.0, total)
    x = sx(s_main)
    y = sy(s_main)
    dx = sx(s_main, 1)
    dy = sy(s_main, 1)
    nrm = np.maximum(np.hypot(dx, dy), 1e-6)
    tx, ty = dx / nrm, dy / nrm
    if lead > 0.0:
        p0 = np.array(path.lead_in_from, dtype=np.float64)
        d_in = (wp[0] - p0) / lead
        on_lead = dist < lead
        x = np.where(on_lead, p0[0] + d_in[0] * dist, x)
        y = np.where(on_lead, p0[1] + d_in[1] * dist, y)
        tx = np.where(on_lead, d_in[0], tx)
        ty = np.where(on_lead, d_in[1], ty)
    return x, y, tx, ty


def _synthesize_headcam_trajectory(
    path: WalkPath,
    t: np.ndarray,
    speed: np.ndarray,
    gazes: list[Gaze],
    duration: float,
    sidesteps: list[tuple[float, float, float]] | None = None,
    step_downs: list[tuple[float, float]] | None = None,
    hz: float = TRAJECTORY_HZ,
    seed: int = 2300,
) -> WalkingTrajectory:
    """Build the head trajectory and its EIS-stabilised output.

    `sidesteps` are (t_centre, duration_s, lateral_offset_m); `step_downs` are (t_event, drop_m).
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / hz
    n = len(t)

    # 1. Route
    dist = np.concatenate([[0.0], np.cumsum(speed[1:]) * dt])
    base_x, base_y, tx, ty = _path_positions(path, dist)
    rx, ry = ty, -tx  # right-hand lateral vector

    walk_env = _smoothstep(0.14, 0.72, speed)

    sidestep_lat = np.zeros(n)
    sidestep_roll = np.zeros(n)
    for t_mid, sd_dur, amp_m in sidesteps or []:
        t0, t1 = t_mid - 0.5 * sd_dur, t_mid + 0.5 * sd_dur
        env = _smoothstep(t0, t_mid - 0.10 * sd_dur, t) * (1.0 - _smoothstep(t_mid + 0.12 * sd_dur, t1, t))
        sidestep_lat += amp_m * env
        sidestep_roll += np.clip(amp_m * np.gradient(env, dt) * 1.5, -2.0, 2.0)

    stepdown_z = np.zeros(n)
    stepdown_pitch = np.zeros(n)
    stepdown_events: list[tuple[float, float]] = []
    for t_ev, drop_m in step_downs or []:
        dip = _smoothstep(t_ev - 0.08, t_ev + 0.08, t) * (1.0 - _smoothstep(t_ev + 0.14, t_ev + 0.62, t))
        stepdown_z -= drop_m * dip
        # The head nods a little on the landing, then recovers
        stepdown_pitch -= (drop_m / 0.10) * 0.9 * np.exp(-((t - (t_ev + 0.09)) / 0.10) ** 2)
        stepdown_events.append((t_ev + 0.04, 1.6))

    # 2. Regular gait: step-to-step cadence variation (white + slowly wandering), 1-1.5% left/right asymmetry
    max_steps = int(duration * 3.0) + 16
    slow = np.zeros(max_steps)
    for k in range(1, max_steps):
        slow[k] = 0.85 * slow[k - 1] + math.sqrt(1.0 - 0.85 ** 2) * rng.standard_normal()
    lr = np.where(np.arange(max_steps) % 2 == 0, 1.0 + 0.006, 1.0 - 0.006)
    cadence_mult = (1.0 + 0.017 * rng.standard_normal(max_steps) + 0.011 * slow) * lr
    amp_jit = rng.uniform(0.90, 1.10, size=max_steps)
    lat_jit = rng.uniform(0.90, 1.10, size=max_steps)
    jolt_jit = rng.uniform(0.85, 1.15, size=max_steps)
    stride_yaw_amp = np.exp(0.30 * rng.standard_normal(max_steps))
    stride_roll_amp = np.exp(0.40 * rng.standard_normal(max_steps))
    pitch_ctr_amp = rng.uniform(0.80, 1.20, size=max_steps)

    phi = np.zeros(n)
    step_times: list[float] = []
    cur_phi, cur_step = 0.0, 0
    for i in range(1, n):
        spd = speed[i]
        if spd > 0.08:
            # ~1.88 steps/s at 1.40 m/s, slower cadence at strolling speeds
            f_inst = 1.88 * (spd / 1.40) ** 0.45 * cadence_mult[min(cur_step, max_steps - 1)]
            cur_phi += f_inst * dt
            new_step = int(math.floor(cur_phi))
            if new_step > cur_step:
                cur_step = new_step
                step_times.append(float(t[i]))
        phi[i] = cur_phi
    u = phi - np.floor(phi)
    step_k = np.minimum(np.floor(phi).astype(int), max_steps - 1)

    # Vertical bob (~4 cm peak to peak, lowest at heel strike) and lateral sway at stride frequency
    vault = -np.cos(2.0 * np.pi * u) - 0.22 * np.sin(4.0 * np.pi * u)
    dz_gait = walk_env * 0.020 * vault * _per_step_smooth(amp_jit, phi)
    dlat_gait = walk_env * 0.022 * np.sin(np.pi * phi) * _per_step_smooth(lat_jit, phi)

    # Standing postural sway (weight shifts, breathing)
    still = 1.0 - walk_env
    idle_z = still * _bandlimited_pink_noise(n, hz, 0.08, 1.0, 0.0030, rng, alpha=1.0)
    idle_lat = still * _bandlimited_pink_noise(n, hz, 0.05, 0.8, 0.0065, rng, alpha=1.0)
    idle_fwd = still * _bandlimited_pink_noise(n, hz, 0.05, 0.8, 0.0045, rng, alpha=1.0)

    # 3. Head rotation (degrees)
    gaze_y, gaze_p, gaze_r = _build_head_gaze(t, gazes, rng)

    # 1/f wander of the fixation (never tripod-locked), slightly calmer when standing
    wander_gain = 0.80 + 0.20 * walk_env
    wander_y = wander_gain * _bandlimited_pink_noise(n, hz, 0.05, 0.6, 3.0, rng, alpha=1.0)
    wander_p = wander_gain * _bandlimited_pink_noise(n, hz, 0.05, 0.6, 1.5, rng, alpha=1.0)
    wander_r = _bandlimited_pink_noise(n, hz, 0.05, 0.6, 0.55, rng, alpha=1.0)

    # Stride-frequency yaw and roll, varying stride to stride in amplitude and phase
    phase_y = _bandlimited_pink_noise(n, hz, 0.05, 0.6, 0.40, rng, alpha=1.0)
    phase_r = _bandlimited_pink_noise(n, hz, 0.05, 0.6, 0.60, rng, alpha=1.0)
    stride_y = walk_env * 1.35 * _per_step_smooth(stride_yaw_amp, phi) * np.sin(np.pi * phi + phase_y)
    stride_r = walk_env * 1.25 * _per_step_smooth(stride_roll_amp, phi) * np.sin(np.pi * phi + 0.5 + phase_r)

    # Pitch counter-rotation at step frequency: the head pitches up as it drops, holding gaze on the path ahead
    pitch_ctr = -walk_env * 0.75 * _per_step_smooth(pitch_ctr_amp, phi) * np.cos(2.0 * np.pi * u - 0.35)

    # Mid-frequency head jitter (1-6 Hz) and a small high-frequency floor (6-14 Hz)
    active = 0.35 + 0.65 * walk_env
    mid_y = active * _bandlimited_pink_noise(n, hz, 1.0, 6.0, 0.14, rng, alpha=1.0)
    mid_p = active * _bandlimited_pink_noise(n, hz, 1.0, 6.0, 0.14, rng, alpha=1.0)
    mid_r = active * _bandlimited_pink_noise(n, hz, 1.0, 6.0, 0.12, rng, alpha=1.0)
    hf_y = active * _bandlimited_pink_noise(n, hz, 6.0, 14.0, 0.012, rng, alpha=0.7)
    hf_p = active * _bandlimited_pink_noise(n, hz, 6.0, 14.0, 0.022, rng, alpha=0.7)
    hf_r = active * _bandlimited_pink_noise(n, hz, 6.0, 14.0, 0.018, rng, alpha=0.7)

    # 4. Heel strikes: a ~7 mm downward thump in translation, only a slight rotational ring
    dz_hf = np.zeros(n)
    dfwd_hf = np.zeros(n)
    strikes: list[tuple[float, float, int]] = []
    for k, ts in enumerate(step_times):
        w_env = float(walk_env[min(int(round(ts * hz)), n - 1)])
        if w_env > 0.22:
            strikes.append((ts, w_env * float(jolt_jit[min(k, max_steps - 1)]), 1 if k % 2 == 0 else -1))
    strikes.extend((ts, s, 1) for ts, s in stepdown_events)
    for ts, strength, sign_lr in strikes:
        i0 = max(0, int(math.floor(ts * hz)))
        i1 = min(n, i0 + int(math.ceil(0.20 * hz)))
        if i1 <= i0:
            continue
        dtp = t[i0:i1] - ts
        m = dtp >= 0.0
        dtp = dtp[m]
        idx = np.arange(i0, i1)[m]
        f_ring = rng.uniform(9.0, 13.0)
        tau = rng.uniform(0.030, 0.042)
        attack = 1.0 - np.exp(-dtp / 0.005)
        ring = np.exp(-dtp / tau) * np.sin(2.0 * np.pi * f_ring * dtp) * attack
        thump = -np.exp(-((dtp - 0.016) / 0.013) ** 2)
        dz_hf[idx] += strength * (0.0058 * thump - 0.0011 * ring)
        dfwd_hf[idx] += strength * 0.0015 * thump
        hf_p[idx] += strength * (0.05 * thump - 0.05 * ring)
        hf_r[idx] += strength * sign_lr * 0.035 * ring
        hf_y[idx] += strength * sign_lr * 0.012 * ring

    head_y = gaze_y + wander_y + stride_y + mid_y + hf_y
    head_p = gaze_p + wander_p + pitch_ctr + mid_p + hf_p + stepdown_pitch
    head_r = gaze_r + wander_r + stride_r + mid_r + hf_r + sidestep_roll

    # 5. Gyro EIS on rotation only
    out = gyro_eis(np.column_stack([head_y, head_p, head_r]), hz)

    hy, hp, hr = np.deg2rad(head_y), np.deg2rad(head_p), np.deg2rad(head_r)

    # 6. Lens position: neck pivot (route + gait translation) plus the temple offset carried by the head rotation
    lat_total = sidestep_lat + dlat_gait + idle_lat
    pivot_x = base_x + rx * lat_total + tx * (idle_fwd + dfwd_hf)
    pivot_y = base_y + ry * lat_total + ty * (idle_fwd + dfwd_hf)
    pivot_z = (EYE_HEIGHT - NECK_PIVOT_DROP_M) + dz_gait + idle_z + stepdown_z + dz_hf

    cp, sp = np.cos(hp), np.sin(hp)
    sy, cy = np.sin(hy), np.cos(hy)
    fwd = np.stack([sy * cp, cy * cp, sp])
    r0 = np.stack([cy, -sy, np.zeros_like(cy)])
    u0 = np.stack([-sy * sp, -cy * sp, cp])
    cr, sr = np.cos(hr), np.sin(hr)
    right = r0 * cr - u0 * sr
    up = r0 * sr + u0 * cr
    pivot = np.stack([pivot_x, pivot_y, pivot_z])
    pos = (pivot + TEMPLE_RIGHT_M * right + TEMPLE_FWD_M * fwd + NECK_PIVOT_DROP_M * up).T

    return WalkingTrajectory(
        dt=dt,
        duration=duration,
        pos=np.ascontiguousarray(pos),
        yaw_rad=np.deg2rad(out[:, 0]),
        pitch_rad=np.deg2rad(out[:, 1]),
        roll_rad=np.deg2rad(out[:, 2]),
        head_yaw_rad=hy,
        head_pitch_rad=hp,
        head_roll_rad=hr,
        speed=speed,
        step_times=np.array(step_times, dtype=np.float64),
    )


def build_walking_trajectory(
    duration: float | None = None,
    seed: int = 2300,
    clip: str = "A",
) -> WalkingTrajectory:
    """Build the head-mounted walking trajectory for Clip A (Bank junction -> Poultry),
    Clip B (Cheapside past St Mary-le-Bow), or Clip C (west Cheapside -> St Paul's Cathedral).

    Gaze schedules: while walking the head pitches ~6-10 deg down and changes target every 3-6 s; look-ups are
    rare and reached at head speed; looking down at the path is mostly done with the eyes, so the head only dips.
    """
    clip_u = clip.upper()
    if duration is None:
        duration = CLIP_DURATIONS.get(clip_u, CLIP_DURATION)

    hz = TRAJECTORY_HZ
    n = int(round(duration * hz)) + 1
    t = np.linspace(0.0, duration, n)

    if clip_u == "A":
        # Strolling north-east along the Bank of England's Threadneedle Street front, stop, turn to the Royal
        # Exchange and the towers beyond, then turn back and walk west across the junction into Poultry.
        path = WalkPath(
            waypoints=((9.5, 13.0), (5.5, 11.8), (-3.0, 8.2), (-14.5, 4.6), (-26.5, 4.2), (-36.0, 5.2)),
            lead_in_from=(8.25, 11.45),
        )
        speed = 1.02 * (1.0 - _smoothstep(1.0, 2.6, t))
        speed += 1.40 * _smoothstep(7.5, 8.7, t) * (1.0 - 0.30 * _smoothstep(25.5, duration, t))
        # Checking footing at the rill before the step-down
        speed *= 1.0 - 0.18 * _smoothstep(10.3, 10.8, t) * (1.0 - _smoothstep(11.4, 12.0, t))
        # Slowing a little for the sidestep around an oncoming pedestrian
        speed *= 1.0 - 0.15 * _smoothstep(16.8, 17.4, t) * (1.0 - _smoothstep(18.0, 18.8, t))
        speed *= 1.0 + 0.015 * np.sin(2.0 * np.pi * 0.23 * t + 0.7) * (speed > 0.3)

        gazes = [
            Gaze(0.00, 30.0, 1.5, -0.6),    # Bank of England's Soane wall while strolling along it
            Gaze(2.50, 79.0, 0.0, 0.4),     # Stop; Royal Exchange portico and Wellington across Threadneedle St
            Gaze(4.80, 83.5, 20.0, 0.6),    # Look up: the tower range rising beyond the Royal Exchange
            Gaze(7.15, 222.0, -6.0, -0.5),  # Turn back towards the junction and Mansion House, start walking
            Gaze(10.45, 236.0, -13.0, 0.3), # Head dips to the rill before stepping down at 11.35 s
            Gaze(11.75, 226.0, -4.0, -0.8), # Mansion House portico and the Walbrook
            Gaze(14.70, 262.0, -9.0, 0.2),  # Ahead along Mansion House Street towards Poultry
            Gaze(18.30, 268.0, -9.0, -0.4), # Ahead into Poultry, past the sidestep around a pedestrian
            Gaze(21.60, 244.0, -5.0, -0.6), # Shopfronts and No 1 Poultry on the left
            Gaze(24.60, 271.0, -6.5, 0.3),  # Settle on the view down Poultry and Cheapside beyond
        ]
        sidesteps = [(17.6, 1.7, 0.46)]
        step_downs = [(11.35, 0.11)]
        return _synthesize_headcam_trajectory(
            path, t, speed, gazes, duration, sidesteps=sidesteps, step_downs=step_downs, hz=hz, seed=seed,
        )

    if clip_u == "B":
        # Walking west along Cheapside: slow down near St Mary-le-Bow and look up at the steeple from about 30 m,
        # the nearest point where the whole tower clears the infill in front of it; pass the doorway and Bow
        # Churchyard, sidestep, and settle on the view west.
        path = WalkPath(waypoints=((-284.0, 70.0), (-296.0, 73.3), (-309.0, 77.0), (-322.0, 80.6)))
        speed = np.full_like(t, 1.40)
        speed *= 1.0 - 0.38 * _smoothstep(4.2, 5.2, t) * (1.0 - _smoothstep(8.2, 9.3, t))
        speed *= 1.0 - 0.12 * _smoothstep(14.8, 15.4, t) * (1.0 - _smoothstep(16.2, 17.0, t))
        speed *= 1.0 - 0.15 * _smoothstep(23.0, duration, t)
        speed *= 1.0 + 0.015 * np.sin(2.0 * np.pi * 0.21 * t + 0.4)

        gazes = [
            Gaze(0.00, 279.0, -6.0, 0.6),   # Walking west down Cheapside, Bow steeple ahead-left
            Gaze(1.60, 284.0, -9.0, 0.2),   # Ahead along Cheapside
            Gaze(5.00, 250.0, 34.0, -1.0),  # Slow down and look up at Wren's steeple and the dragon vane
            Gaze(8.30, 280.0, -8.5, 0.2),   # Back down, ahead along Cheapside
            Gaze(10.60, 229.0, -4.0, -0.9), # St Mary-le-Bow's doorway and Bow Churchyard as we pass
            Gaze(13.60, 286.0, -9.5, 0.5),  # Ahead again; sidestep around a pedestrian at 15.6 s
            Gaze(18.70, 284.0, -14.0, -0.3),# Head dips to the uneven setts before the step at 19.5 s
            Gaze(20.00, 283.5, -7.0, -0.6), # Settle on the closing view west down Cheapside
        ]
        sidesteps = [(15.6, 1.6, 0.44)]
        step_downs = [(19.5, 0.095)]
        return _synthesize_headcam_trajectory(
            path, t, speed, gazes, duration, sidesteps=sidesteps, step_downs=step_downs, hz=hz, seed=seed + 101,
        )

    if clip_u == "C":
        # West Cheapside to the churchyard's NE gate, stopping to turn and look up at the towers to the north,
        # into the gardens, slowing to a stop with a final look up at the dome.
        path = WalkPath(waypoints=(
            (-557.5, 118.2), (-562.2, 116.0), (-566.4, 114.2), (-569.6, 109.6),
            (-573.2, 105.4), (-583.8, 105.2), (-594.8, 104.7),
        ))
        speed = np.full_like(t, 1.42)
        speed *= 1.0 - _smoothstep(4.9, 5.9, t) * (1.0 - _smoothstep(9.4, 10.4, t))
        speed *= 1.0 - 0.15 * _smoothstep(17.2, 17.8, t) * (1.0 - _smoothstep(18.6, 19.4, t))
        speed *= 1.0 - _smoothstep(23.6, 26.0, t)
        speed *= 1.0 + 0.015 * np.sin(2.0 * np.pi * 0.19 * t + 1.2) * (speed > 0.3)

        gazes = [
            Gaze(0.00, 237.0, 1.0, -0.6),   # Approaching the churchyard gate, the dome ahead
            Gaze(2.90, 241.0, -9.0, 0.3),   # Ahead to the gate piers and the footing, slowing to a stop
            Gaze(5.55, 28.0, 3.0, 1.0),     # Stop and turn round: Paternoster and the north
            Gaze(7.10, 37.0, 19.0, 0.7),    # Look up at the tower range to the north and east
            Gaze(9.20, 238.0, -8.0, -0.6),  # Turn back to the gate and walk on
            Gaze(11.25, 236.0, -14.0, -0.3),# Head dips to the gate threshold (step down at 11.95 s)
            Gaze(12.55, 233.0, -7.0, 0.6),  # Into the sunlit churchyard gardens
            Gaze(15.70, 219.0, -10.0, -0.8),# Glance at the garden visitor before sidestepping left
            Gaze(18.40, 230.0, -6.0, 0.2),  # Ahead towards the choir and the drum
            Gaze(20.70, 228.0, 9.5, -0.7),  # The carved walls and the drum looming as we slow
            Gaze(24.20, 226.0, 23.5, -0.3), # Final look up at the dome, lantern and cross
        ]
        sidesteps = [(17.9, 1.7, -0.45)]
        step_downs = [(11.95, 0.11)]
        return _synthesize_headcam_trajectory(
            path, t, speed, gazes, duration, sidesteps=sidesteps, step_downs=step_downs, hz=hz, seed=seed + 202,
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
    # 2 -> Cycles samples the camera transform at 5 times across the exposure
    cam_obj.cycles.motion_steps = 2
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
    rot_mat = _axes_to_matrix(math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg))
    cam_obj.location = Vector((x, y, z))
    cam_obj.rotation_euler = rot_mat.to_euler("XYZ")


# Exposure sample positions, as fractions of the shutter interval centred on the frame
_EXPOSURE_FRACTIONS = (-0.5, -0.25, 0.0, 0.25, 0.5)


def pose_camera_at_frame(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    traj: WalkingTrajectory,
    frame: int,
    fps: int = FPS,
    shutter_sec: float | None = None,
) -> None:
    """Pose the camera at `frame`. With motion blur on, keys the pose at 5 times across the exposure
    (`shutter_sec`, centred on the frame) so the blur follows the raw head motion during the exposure."""
    cam_obj.data.lens = LENS_MM
    t_c = max(0.0, min(traj.duration, frame / float(fps)))
    if scene.render.use_motion_blur:
        if shutter_sec is None:
            raise ValueError("pose_camera_at_frame: motion blur is on, so the exposure time is needed")
        if cam_obj.animation_data:
            cam_obj.animation_data_clear()
        prev_rot = None
        shutter_frames = shutter_sec * fps
        for frac in _EXPOSURE_FRACTIONS:
            df = frac * shutter_frames
            t = max(0.0, min(traj.duration, (frame + df) / float(fps)))
            loc, rot_m = traj.sample_exposure(t_c, t)
            rot = rot_m.to_euler("XYZ") if prev_rot is None else rot_m.to_euler("XYZ", prev_rot)
            prev_rot = rot
            cam_obj.location = loc
            cam_obj.rotation_euler = rot
            cam_obj.keyframe_insert(data_path="location", frame=frame + df)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame + df)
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
        loc, rot_m = traj.sample_exposure(t_c, t_c)
        scene.frame_set(frame)
        cam_obj.location = loc
        cam_obj.rotation_euler = rot_m.to_euler("XYZ")
