"""The soundtrack: what the head-mounted device's microphones record on the walk.

Everything is driven by the same scene code as the picture, so sound and image agree by construction:

- The wearer's footsteps fall on the camera trajectory's heel strikes (camera.py), on the surface under the foot
  (York slabs, granite setts and the rill's sett ribbon from streets.py, the churchyard's bound-stone paths from
  st_pauls.py), with the step-downs, the pivot steps of turns made while standing, and a closing step when the
  wearer stops. A small body-conducted thump comes with each heel strike, as it does through a head-worn frame.
- Positioned sources take their positions from the scene modules' plain-data plans: passers-by, cyclists, pods,
  robots and the quadruped porter (crowd.street_plan), swifts, parakeets and pigeons (wildlife.wildlife_plan),
  the Walbrook (streets.WALBROOK_POINTS), drinking fountains, cafes and misting masts (street_furniture), the Bow
  bells (st_mary_le_bow.tower_frame) and the tower under construction (vertical_city). Each is rendered at the
  microphone through a per-sample propagation delay (so moving sources get their Doppler shift), 1/r spreading,
  air absorption, and the interaural time and level differences and head shadow of two temple microphones that
  turn with the raw head rotation, plus a send to a per-clip street-canyon reverb.
- The device: a MEMS microphone's response (steep low cut, slight presence lift), wind buffeting driven by the
  relative airflow (walking speed, head turns and gusts), a little handling noise, self-noise, a slow automatic
  gain control, a compressor and a peak limiter, at a level typical of phone and glasses recordings.

Each clip is rendered as a separate recording (the device's AGC starts afresh) and the three are joined with hard
cuts that carry a 4 ms fade so the joins don't click. Sources are the CC0 recordings in audio_sources.py plus
synthesis; all randomness is seeded, so the output is identical on every run.

    .venv/bin/python -m london2300.soundtrack            # writes audio/london-2300.wav (48 kHz, 24-bit stereo)
"""

from __future__ import annotations

import argparse
import math
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt, sosfiltfilt

# camera imports bpy, which must be loaded before crowd's bmesh import
from .camera import WalkingTrajectory, _angles_to_axes_np, build_walking_trajectory
from . import crowd, robots, streets, street_furniture, vertical_city, wildlife
from .audio_sources import SR, load
from .config import CLIP_DURATIONS
from .landmarks import st_mary_le_bow, st_pauls

C_SOUND = 343.0
CTRL_HZ = 100.0
CLIPS = ("A", "B", "C")
OUT_PATH = Path(__file__).resolve().parent.parent / "audio" / "london-2300.wav"
JOIN_FADE_SEC = 0.004
# Each clip is rendered from PREROLL_SEC before its first frame (and that part dropped) so the reverb, filters and
# the device's AGC are already settled when the recording starts
PREROLL_SEC = 1.5

# Wall-clock time at the start of each clip (from the landmark clocks in shot: 10:27-10:28 in A, Bow's 10:31 in B,
# St Paul's 10:33 in C). The bell recording is read at matching offsets, so the ringing continues across the cuts.
CLIP_CLOCK_SEC = {"A": 0.0, "B": 230.0, "C": 350.0}
BELLS_OFFSET_SEC = 60.0
# Level of the peal 1 m from the belfry (RMS). It puts the bells ~8 dB above the street's murmur under the tower in
# clip B (32-40 m away) and a faint background from Bank and the churchyard (~250-310 m, behind buildings). A real
# peal heard from Cheapside would likely be louder still; this keeps the street audible under it.
BOW_BELLS_SPL_1M = 95.0


# --------------------------------------------------------------------------------------------------------------
# DSP helpers
# --------------------------------------------------------------------------------------------------------------

def _sos(kind: str, freq, order: int = 2):
    return butter(order, freq, btype=kind, fs=SR, output="sos")


def lowpass(x: np.ndarray, f: float, order: int = 2) -> np.ndarray:
    return sosfilt(_sos("lowpass", f, order), x, axis=0)


def highpass(x: np.ndarray, f: float, order: int = 2) -> np.ndarray:
    return sosfilt(_sos("highpass", f, order), x, axis=0)


def bandpass(x: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    return sosfilt(_sos("bandpass", (lo, hi), order), x, axis=0)


def db(g_db: float) -> float:
    return float(10.0 ** (g_db / 20.0))


# Acoustic calibration before the device: a signal of RMS 1.0 at the microphones is 85 dB SPL.
FS_SPL = 85.0


def spl(level_db: float) -> float:
    """Amplitude for a sound pressure level: a unit-RMS (or, for one-shots, unit-peak) signal scaled by spl(L)
    is L dB SPL; as a `place` gain it is the level at 1 m."""
    return db(level_db - FS_SPL)


def fades(x: np.ndarray, fade_in: float, fade_out: float) -> np.ndarray:
    """Raised-cosine fades (seconds) on a copy of x."""
    y = np.array(x, dtype=np.float64, copy=True)
    for n, sl in ((int(fade_in * SR), slice(None, None)), (int(fade_out * SR), slice(None, None, -1))):
        n = min(n, len(y))
        if n > 0:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))
            view = y[sl]
            view[:n] *= ramp if y.ndim == 1 else ramp[:, None]
    return y


def rng_for(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(":".join(str(k) for k in keys).encode()))


def mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-20))


def pink_noise(n: int, rng: np.random.Generator, alpha: float = 1.0) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec[1:] /= np.power(f[1:], alpha / 2.0)
    spec[0] = 0.0
    y = np.fft.irfft(spec, n)
    return y / rms(y)


def smooth_noise(n: int, rate_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Slowly varying unit-RMS random signal (cubic-ish interpolation of random knots at rate_hz)."""
    k = int(n / SR * rate_hz) + 4
    knots = rng.standard_normal(k)
    t = np.arange(n) / SR * rate_hz
    y = np.interp(t, np.arange(k), knots)
    y = lowpass(y, max(rate_hz, 0.05) * 1.2, 2) if rate_hz * 1.2 < SR / 2 else y
    return y / max(rms(y), 1e-9)


def segment(x: np.ndarray, start_sec: float, dur_sec: float, xfade_sec: float = 0.25) -> np.ndarray:
    """dur_sec of a recording from start_sec; a recording that is too short is looped with an equal-power crossfade
    at each wrap, so the loop points don't click."""
    n = int(round(dur_sec * SR))
    s0 = int(round(start_sec * SR)) % len(x)
    if s0 + n <= len(x):
        return x[s0: s0 + n]
    xf = int(xfade_sec * SR)
    if len(x) <= 2 * xf:
        raise ValueError("recording too short to loop")
    w = np.sin(np.linspace(0.0, 0.5 * np.pi, xf))
    w = w if x.ndim == 1 else w[:, None]
    # one loop period: the recording with its tail crossfaded into its head
    body = np.array(x[: len(x) - xf], dtype=np.float64, copy=True)
    body[:xf] = x[:xf] * w + x[len(x) - xf:] * np.sqrt(1.0 - w ** 2)
    idx = (s0 + np.arange(n)) % len(body)
    return body[idx]


def onsets(x: np.ndarray, min_gap: float, rise_db: float = 18.0, hp: float = 300.0) -> np.ndarray:
    """Sample indices of transients: the high-passed 5 ms envelope crossing its noise floor by rise_db."""
    h = sosfiltfilt(_sos("highpass", hp, 4), mono(x))
    hop = int(0.005 * SR)
    n = len(h) // hop
    env = 20.0 * np.log10(np.sqrt(np.mean(h[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    thr = np.percentile(env, 15) + rise_db
    out: list[int] = []
    last = -10**9
    for i in range(3, n):
        # a sharp rise (9 dB within 15 ms) to above the threshold, also when the previous sound is still decaying
        if env[i] > thr and env[i] - env[i - 3: i].min() > 9.0 and (i - last) * hop >= min_gap * SR:
            # refine to the sharpest rise within the frame pair
            j0 = (i - 1) * hop
            seg = np.abs(h[j0: j0 + 2 * hop])
            out.append(j0 + int(np.argmax(np.diff(seg)) if len(seg) > 1 else 0))
            last = i
    return np.array(out, dtype=np.int64)


# --------------------------------------------------------------------------------------------------------------
# The listener: the device's microphones, carried by the raw head motion
# --------------------------------------------------------------------------------------------------------------

@dataclass
class Listener:
    duration: float
    t: np.ndarray          # (K,) control times
    pos: np.ndarray        # (K, 3) microphone (lens) position
    right: np.ndarray      # (K, 3) head axes from the raw head rotation (the device turns with the head)
    fwd: np.ndarray
    up: np.ndarray
    speed: np.ndarray      # (K,) walking speed
    yaw_rate: np.ndarray   # (K,) raw head yaw rate, deg/s
    traj: WalkingTrajectory

    @classmethod
    def from_trajectory(cls, traj: WalkingTrajectory) -> "Listener":
        k = int(math.floor(traj.duration * CTRL_HZ)) + 1
        t = np.arange(k) / CTRL_HZ
        tg = np.arange(len(traj.pos)) * traj.dt
        pos = np.stack([np.interp(t, tg, traj.pos[:, i]) for i in range(3)], axis=1)
        yaw = np.interp(t, tg, traj.head_yaw_rad)
        pitch = np.interp(t, tg, traj.head_pitch_rad)
        roll = np.interp(t, tg, traj.head_roll_rad)
        axes = [_angles_to_axes_np(float(a), float(b), float(c)) for a, b, c in zip(yaw, pitch, roll)]
        fwd = np.array([a[0] for a in axes])
        right = np.array([a[1] for a in axes])
        up = np.array([a[2] for a in axes])
        speed = np.interp(t, tg, traj.speed)
        yaw_rate = np.gradient(np.degrees(np.unwrap(yaw)), 1.0 / CTRL_HZ)
        return cls(traj.duration, t, pos, right, fwd, up, speed, yaw_rate, traj)

    def at(self, arr: np.ndarray, t: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            return np.interp(t, self.t, arr)
        return np.stack([np.interp(t, self.t, arr[:, i]) for i in range(arr.shape[1])], axis=1)


# Scales every source's `rev` send: with rev = 0.3 a source 10 m away is heard ~15 dB above its reverberation,
# as in an open street, falling to ~9 dB at 40 m
REVERB_SEND = 0.25

PositionFn = Callable[[np.ndarray], np.ndarray]   # times (M,) -> positions (M, 3)


def static(p) -> PositionFn:
    p = np.asarray(p, dtype=np.float64)
    return lambda t: np.broadcast_to(p, (len(t), 3))


def polyline_mover(waypoints, speed: float, ping_pong: bool, z: float, t_offset: float = 0.0) -> PositionFn:
    """Position along a waypoint polyline as the scene animates it (robots._sample_polyline)."""
    wps = [tuple(map(float, w[:2])) for w in waypoints]
    segs = [math.hypot(wps[i + 1][0] - wps[i][0], wps[i + 1][1] - wps[i][1]) for i in range(len(wps) - 1)]
    total = max(sum(segs), 1e-4)

    def f(t: np.ndarray) -> np.ndarray:
        out = np.empty((len(t), 3))
        for i, ti in enumerate(t):
            x, y, _ = robots._sample_polyline(wps, segs, total, speed * max(0.0, float(ti) + t_offset), ping_pong=ping_pong)
            out[i] = (x, y, z)
        return out
    return f


# --------------------------------------------------------------------------------------------------------------
# The mixer: positioned rendering at the microphones, stems per layer, street reverb
# --------------------------------------------------------------------------------------------------------------

@dataclass
class Mixer:
    clip: str
    listener: Listener
    n: int = 0
    stems: dict[str, np.ndarray] = field(default_factory=dict)
    rev: np.ndarray | None = None
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.pre = int(round(PREROLL_SEC * SR))
        self.n = int(round(self.listener.duration * SR)) + self.pre
        self.rev = np.zeros(self.n, dtype=np.float64)

    @property
    def t0(self) -> float:
        """Start of the rendered timeline (seconds, negative: the pre-roll)."""
        return -PREROLL_SEC

    @property
    def span(self) -> float:
        """Length of the rendered timeline in seconds; continuous sources cover it from t0."""
        return self.n / SR

    def stem(self, name: str) -> np.ndarray:
        if name not in self.stems:
            self.stems[name] = np.zeros((self.n, 2), dtype=np.float32)
        return self.stems[name]

    def add(self, name: str, x: np.ndarray, t0: float, gain: float = 1.0) -> None:
        """Add a device-local (unpositioned) signal, mono or stereo, at time t0."""
        s0 = int(round(t0 * SR)) + self.pre
        x = x if x.ndim == 2 else np.repeat(x[:, None], 2, axis=1)
        a, b = max(0, s0), min(self.n, s0 + len(x))
        if b > a:
            self.stem(name)[a:b] += (gain * x[a - s0: b - s0]).astype(np.float32)

    def place(
        self,
        name: str,
        sig: np.ndarray,
        t0: float,
        where: PositionFn,
        gain: float = 1.0,
        rev: float = 0.3,
        min_d: float = 0.5,
        occlusion: float = 0.0,
        label: str | None = None,
    ) -> None:
        """Render mono `sig`, emitted from t0 onwards at positions where(t), at the two temple microphones.

        Level is gain / distance (gain is the level at 1 m). `occlusion` (0-1) is the extra muffling of a source
        hidden behind buildings. A jump in the source position (a looping path) is faded through.
        """
        sig = mono(sig).astype(np.float64)
        lis = self.listener
        t_end_emit = t0 + len(sig) / SR
        tc = np.arange(max(self.t0, math.floor(t0 * CTRL_HZ) / CTRL_HZ - 0.02),
                       min(lis.duration + 0.02, t_end_emit + 4.0) + 1.0 / CTRL_HZ, 1.0 / CTRL_HZ)
        if len(tc) < 2:
            return
        src = np.asarray(where(tc), dtype=np.float64)
        vec = src - lis.at(lis.pos, tc)
        d = np.maximum(np.linalg.norm(vec, axis=1), 1e-3)
        max_delay = float(d.max()) / C_SOUND + 0.002
        s0 = max(0, int(math.floor(t0 * SR)) + self.pre)
        s1 = min(self.n, int(math.ceil((t_end_emit + max_delay) * SR)) + 1 + self.pre)
        if s1 <= s0:
            return
        ts = (np.arange(s0, s1) - self.pre) / SR
        unit = vec / d[:, None]
        side = np.einsum("ij,ij->i", unit, lis.at(lis.right, tc))
        front = np.einsum("ij,ij->i", unit, lis.at(lis.fwd, tc))
        jump = np.concatenate([[0.0], np.linalg.norm(np.diff(src, axis=0), axis=1)]) > 3.0

        d_s = np.interp(ts, tc, d)
        side_s = np.interp(ts, tc, side)
        back_s = np.interp(ts, tc, np.maximum(0.0, -front))
        env = np.ones_like(ts)
        for tj in tc[jump]:
            env *= np.clip(np.abs(ts - tj) / 0.02, 0.0, 1.0)

        v0 = sig
        v1 = lowpass(sig, 4200.0, 2)
        v2 = lowpass(sig, 1500.0, 2)
        air1 = np.clip((d_s - 20.0) / 160.0, 0.0, 1.0) + 0.6 * occlusion
        air2 = 0.85 * np.clip((d_s - 180.0) / 500.0, 0.0, 1.0) + 0.5 * occlusion
        base_gain = gain * env / np.maximum(d_s, min_d) * db(-10.0 * occlusion)
        idx_axis = np.arange(len(sig), dtype=np.float64)
        stem = self.stem(name)
        k_c = int(np.argmin(d))
        win = np.abs(ts - tc[k_c]) < 0.25
        own = []
        for ch, sgn in ((0, -1.0), (1, 1.0)):
            toward = sgn * side_s                       # +1: source on this microphone's side
            dull = 0.55 * np.maximum(0.0, -toward) + 0.35 * back_s
            a = np.clip(air1 + 0.5 * dull, 0.0, 1.0)
            b = np.clip(air2 + 0.45 * dull, 0.0, 1.0 - a)
            delay = d_s / C_SOUND - sgn * 0.000175 * side_s
            idx = (ts - delay - t0) * SR
            r0 = np.interp(idx, idx_axis, v0, left=0.0, right=0.0)
            r1 = np.interp(idx, idx_axis, v1, left=0.0, right=0.0)
            r2 = np.interp(idx, idx_axis, v2, left=0.0, right=0.0)
            y = ((1.0 - a - b) * r0 + a * r1 + b * r2) * base_gain * (1.0 + 0.16 * toward)
            stem[s0:s1, ch] += y.astype(np.float32)
            own.append(rms(y[win]) if win.any() else 0.0)
            if ch == 1 and rev > 0.0:
                # the street's reverberant field falls off more slowly than the direct sound, up to ~20 m
                dd = np.maximum(d_s, 2.0)
                self.rev[s0:s1] += REVERB_SEND * rev * gain * env * r1 / dd * np.sqrt(np.minimum(dd / 2.0, 10.0)) \
                    * db(-6.0 * occlusion)
        if label:
            self.events.append(dict(label=label, layer=name, t_closest=float(tc[k_c]), d_min=float(d[k_c]),
                                    side_at_closest=float(side[k_c]), front_at_closest=float(front[k_c]),
                                    ild_db=float(20 * np.log10((own[1] + 1e-12) / (own[0] + 1e-12)))))

    def mix(self, ir: np.ndarray) -> np.ndarray:
        wet = np.stack([fftconvolve(self.rev, ir[:, c])[: self.n] for c in range(2)], axis=1)
        self.stems["reverb"] = wet.astype(np.float32)
        return np.sum([s.astype(np.float64) for s in self.stems.values()], axis=0)


def street_ir(clip: str) -> np.ndarray:
    """Stereo impulse response of the clip's street: discrete facade reflections over a decorrelated diffuse tail
    whose highs decay faster. A: the open Bank junction; B: the Cheapside canyon; C: the open churchyard with the
    cathedral's long north wall."""
    rt60, width_ms, n_refl = {"A": (1.05, (18.0, 95.0), 9), "B": (1.35, (12.0, 60.0), 12),
                              "C": (1.15, (25.0, 140.0), 7)}[clip]
    rng = rng_for("ir", clip)
    n = int((rt60 * 1.3) * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for c in range(2):
        noise = rng.standard_normal(n)
        lo = lowpass(noise, 1800.0, 2) * np.exp(-6.9 * t / rt60)
        hi = (noise - lowpass(noise, 1800.0, 2)) * np.exp(-6.9 * t / (0.55 * rt60))
        tail = (lo + 0.7 * hi) * np.clip((t - 0.012) / 0.03, 0.0, 1.0)
        ir[:, c] = 0.06 * tail
        for _ in range(n_refl):
            k = int(rng.uniform(*width_ms) * 1e-3 * SR)
            ir[k, c] += rng.uniform(0.25, 0.6) * (1.0 if rng.random() < 0.8 else -1.0)
    ir = highpass(ir, 150.0, 2)
    return ir / np.sqrt(np.sum(ir ** 2) / 2.0)


# --------------------------------------------------------------------------------------------------------------
# Sample banks cut from the recordings
# --------------------------------------------------------------------------------------------------------------

_BANKS: dict[str, list[np.ndarray]] = {}


def _cut_hits(x: np.ndarray, min_gap: float, length: float, pre: float = 0.006, rise_db: float = 18.0,
              t_range: tuple[float, float] | None = None, keep_db: float = 16.0, hp: float = 300.0) -> list[np.ndarray]:
    m = mono(x)
    if t_range is not None:
        m = m[int(t_range[0] * SR): int(t_range[1] * SR)]
    on = onsets(m, min_gap, rise_db, hp)
    hits = []
    for i, o in enumerate(on):
        a = max(0, o - int(pre * SR))
        b = min(len(m), o + int(length * SR))
        if i + 1 < len(on):
            b = min(b, on[i + 1] - int(0.02 * SR))
        if b - a < int(0.08 * SR):
            continue
        hits.append(fades(m[a:b], 0.002, min(0.06, 0.4 * (b - a) / SR)))
    if not hits:
        raise RuntimeError("no hits found")
    peaks = np.array([np.max(np.abs(h)) for h in hits])
    hits = [h / p for h, p in zip(hits, peaks) if p > peaks.max() * db(-keep_db)]
    return hits


def bank(name: str) -> list[np.ndarray]:
    """Peak-normalised one-shot samples; each starts ~6 ms before its transient."""
    if name in _BANKS:
        return _BANKS[name]
    if name == "stone":
        hits = (_cut_hits(load("steps_stone"), 0.3, 0.42, t_range=(0.0, 5.8))
                + _cut_hits(load("steps_stone"), 0.18, 0.26, t_range=(5.9, 9.4))
                + _cut_hits(load("steps_slabs"), 0.4, 0.5))
    elif name == "gravel":
        hits = _cut_hits(load("steps_gravel2"), 0.35, 0.45) + _cut_hits(load("steps_gravel"), 0.35, 0.45, keep_db=12.0)
    elif name == "swift":
        hits = _cut_hits(load("swift_calls"), 0.5, 1.4, rise_db=20.0, hp=2000.0, keep_db=14.0)
    elif name == "parakeet":
        hits = (_cut_hits(load("parakeets_london"), 0.25, 0.9, rise_db=14.0, hp=1200.0, keep_db=14.0)
                + _cut_hits(load("parakeets_bcn"), 0.25, 0.9, rise_db=14.0, hp=1200.0, keep_db=12.0))
    elif name == "coo":
        hits = _cut_hits(load("pigeon_close"), 1.2, 2.0, rise_db=16.0, hp=200.0, keep_db=18.0)
    elif name == "bike_bell":
        hits = (_cut_hits(load("bike_bells"), 0.5, 1.2, rise_db=24.0, hp=1500.0, keep_db=8.0)
                + _cut_hits(load("bike_bell2"), 0.6, 1.4, rise_db=24.0, hp=1500.0, keep_db=8.0))
    else:
        raise KeyError(name)
    _BANKS[name] = hits
    return hits


def pick(bank_name: str, rng: np.random.Generator, state: dict) -> np.ndarray:
    """Pick a sample from a bank, never the same one twice running, with a small random pitch change."""
    b = bank(bank_name)
    last = state.get(bank_name, -1)
    i = int(rng.integers(len(b)))
    if len(b) > 1 and i == last:
        i = (i + 1 + int(rng.integers(len(b) - 1))) % len(b)
    state[bank_name] = i
    x = b[i]
    ratio = 1.0 + rng.uniform(-0.035, 0.035)
    up = 1000
    down = int(round(1000 * ratio))
    return resample_poly(x, up, down)


def suppress_footfalls(x: np.ndarray) -> np.ndarray:
    """Duck the short broadband clicks of a recordist's own footsteps out of a field recording: where the >4 kHz
    envelope jumps well above its running median for a few tens of milliseconds, the whole signal is turned down
    by the excess. Speech sibilants are longer and survive."""
    hf = highpass(x, 4000.0, 4)
    hop = int(0.003 * SR)
    n = len(x) // hop
    env = np.sqrt(np.mean(hf[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9
    from scipy.ndimage import median_filter, minimum_filter1d
    base = median_filter(env, size=int(0.4 / 0.003))
    excess = np.maximum(1.0, env / (base * db(6.0)))
    g = 1.0 / excess
    g = minimum_filter1d(g, size=int(0.03 / 0.003))      # hold through the step
    g = np.convolve(g, np.ones(5) / 5.0, mode="same")
    gain = np.repeat(g, hop)
    gain = np.concatenate([gain, np.full(len(x) - len(gain), gain[-1] if len(gain) else 1.0)])
    return x * gain


def voicing(x: np.ndarray) -> np.ndarray:
    """Per 40 ms frame, how strongly periodic the 100-1000 Hz band is at a speaking pitch (80-300 Hz): ~1 for a
    clear nearby voice, low for crowd babble, noise and clicks."""
    b = bandpass(x, 100.0, 1000.0, 2)
    hop = int(0.04 * SR)
    n = len(b) // hop
    frames = b[: n * hop].reshape(n, hop)
    spec = np.fft.rfft(frames, n=2 * hop, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :hop]
    lags = np.arange(int(SR / 300), int(SR / 80))
    return np.max(ac[:, lags], axis=1) / np.maximum(ac[:, 0], 1e-12)


def speech_snippets() -> list[np.ndarray]:
    """1.5-3 s stretches of the recordings in which one nearby voice dominates (strongly voiced and loud), for the
    conversations of passers-by and people standing together."""
    if "speech" in _BANKS:
        return _BANKS["speech"]
    out = []
    for key, n_take in (("park_passers", 14), ("greenwich_market", 8), ("main_street", 10), ("cafe_terrace", 6)):
        x = mono(load(key))
        if key == "park_passers":
            x = suppress_footfalls(x)
        v = voicing(x)
        hop = int(0.04 * SR)
        sp = bandpass(x, 250.0, 3500.0, 2)
        n = min(len(v), len(sp) // hop)
        e_db = 20.0 * np.log10(np.sqrt(np.mean(sp[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
        loud = e_db - np.median(e_db)
        win = 60  # 2.4 s
        cands = []
        for i in range(0, n - win, 5):
            vw = v[i: i + win]
            score = float(np.mean(vw > 0.55)) + 0.04 * float(np.percentile(loud[i: i + win], 80))
            cands.append((score, i))
        cands.sort(reverse=True)
        taken: list[int] = []
        for score, i in cands:
            if all(abs(i - j) >= win for j in taken):
                taken.append(i)
            if len(taken) >= n_take:
                break
        for i in taken:
            seg_ = highpass(x[i * hop: (i + win) * hop], 200.0, 2)
            out.append(fades(seg_ / max(rms(seg_), 1e-6) * 0.1, 0.2, 0.3))
    _BANKS["speech"] = out
    return out


def quiet_segment(key: str, dur: float, clip: str) -> np.ndarray:
    """A stereo stretch of a long ambience with the least low-frequency (engine) energy relative to its mids. Each
    clip draws from its own third of the recording, so the clips never share material; a recording too short for
    that is looped from a different offset per clip."""
    x = load(key)
    third = len(x) // 3
    part = CLIPS.index(clip)
    n = int(dur * SR)
    if third < n + SR:
        return segment(x, part * len(x) / SR / 3.0, dur)
    m = mono(x[part * third: (part + 1) * third])
    lo = sosfilt(_sos("bandpass", (50.0, 220.0), 2), m)
    mid = sosfilt(_sos("bandpass", (400.0, 3000.0), 2), m)
    hop = SR
    k = len(m) // hop
    r = 10 * np.log10((lo[: k * hop].reshape(k, hop) ** 2).mean(1) + 1e-12) \
        - 10 * np.log10((mid[: k * hop].reshape(k, hop) ** 2).mean(1) + 1e-12)
    w = int(math.ceil(dur))
    i = min(range(0, k - w + 1), key=lambda j: float(np.max(r[j: j + w])))
    s0 = part * third + i * hop
    return x[s0: s0 + n]


# --------------------------------------------------------------------------------------------------------------
# The wearer's footsteps
# --------------------------------------------------------------------------------------------------------------

@dataclass
class Step:
    t: float
    kind: str        # "walk", "stepdown", "pivot", "close", "trail"
    strength: float
    foot: int        # +1 right, -1 left
    surface: str = ""


def surface_at(clip: str, x: float, y: float) -> str:
    """The paving under a foot: "slabs" (York stone), "setts" (granite setts and the rill) or "path" (the
    churchyard's bound-stone walks)."""
    from shapely.geometry import Point, Polygon
    p = Point(x, y)
    if clip == "C" and Polygon(st_pauls.GARDEN_WALK_OUTLINE).contains(p):
        return "path"
    rills, bands = streets.rill_and_sett_layout(clip)
    for line in rills:
        dist = line.distance(p)
        if dist < 0.9:
            # the sett ribbon lies 0.15-0.73 m to the left of the rill; the rill itself is 0.22 m of granite
            s = line.project(p)
            a = line.interpolate(max(0.0, s - 0.5))
            b = line.interpolate(min(line.length, s + 0.5))
            left = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x) > 0.0
            if dist < 0.11 or (left and dist < 0.73):
                return "setts"
    for cx, cy, length, width, rot in bands:
        r = math.radians(rot)
        dx, dy = x - cx, y - cy
        u = dx * math.cos(r) + dy * math.sin(r)
        v = -dx * math.sin(r) + dy * math.cos(r)
        if abs(u) <= 0.5 * length and abs(v) <= 0.5 * width:
            return "setts"
    return "slabs"


def wearer_steps(clip: str, traj: WalkingTrajectory, lis: Listener, step_downs: list[float]) -> list[Step]:
    """Footfalls from the trajectory: every heel strike, the step-down landings, the pivot steps of turns made while
    standing, and the closing step when the wearer comes to a stop."""
    rng = rng_for("steps", clip)
    tg = np.arange(len(traj.speed)) * traj.dt
    spd = lambda t: float(np.interp(t, tg, traj.speed))
    walk_env = lambda t: float(np.clip((spd(t) - 0.14) / (0.72 - 0.14), 0.0, 1.0))
    steps: list[Step] = []
    strikes = list(traj.step_times)
    if spd(0.0) > 0.72:
        strikes.insert(0, 0.0)   # the clip opens mid-walk on a heel strike (the gait phase starts at zero)
    for k, ts in enumerate(strikes):
        we = walk_env(ts)
        steps.append(Step(ts, "walk", (0.45 + 0.55 * we) * rng.uniform(0.85, 1.12), 1 if k % 2 == 0 else -1))
    for t_ev in step_downs:
        t_land = t_ev + 0.04   # camera.py's landing jolt
        near = min(steps, key=lambda s: abs(s.t - t_land))
        if abs(near.t - t_land) < 0.15:
            # one footfall: the landing replaces the heel strike
            near.t, near.kind, near.strength = t_land, "stepdown", 1.6
        else:
            steps.append(Step(t_land, "stepdown", 1.6, -near.foot))
            # the regular strike right after/before the landing becomes the trailing foot catching up
            if abs(near.t - t_land) < 0.3:
                near.kind, near.strength = "trail", 0.5 * near.strength
    steps.sort(key=lambda s: s.t)

    # Pivot steps: big head-and-body turns made while (nearly) standing need the feet to turn too
    slow = lis.speed < 0.3
    fast_turn = np.abs(lis.yaw_rate) > 45.0
    active = slow & fast_turn
    i = 0
    while i < len(active):
        if active[i]:
            j = i
            while j < len(active) and active[j]:
                j += 1
            t_a = lis.t[i]
            turn = abs(float(np.sum(lis.yaw_rate[i:j]) / CTRL_HZ))
            n_piv = int(np.clip(round(turn / 55.0), 1, 4)) if turn > 30.0 else 0
            for p in range(n_piv):
                tp = t_a + 0.12 + p * 0.42 + rng.uniform(-0.04, 0.04)
                if all(abs(tp - s.t) > 0.3 for s in steps) and tp < lis.duration - 0.1:
                    steps.append(Step(tp, "pivot", rng.uniform(0.35, 0.55), 1 if p % 2 == 0 else -1))
            i = j
        else:
            i += 1
    steps.sort(key=lambda s: s.t)

    # Coming to a stop: the trailing foot is brought alongside ~0.5 s after the last strike
    walks = [s for s in steps if s.kind in ("walk", "stepdown", "trail")]
    for a, b in zip(walks, walks[1:] + [None]):
        gap_end = b.t if b is not None else lis.duration
        if gap_end - a.t > 1.4 and spd(a.t + 0.9) < 0.12:
            tc = a.t + rng.uniform(0.45, 0.6)
            if tc < lis.duration - 0.05 and all(abs(tc - s.t) > 0.3 for s in steps if s is not a):
                steps.append(Step(tc, "close", 0.4, -a.foot))
    steps.sort(key=lambda s: s.t)

    for s in steps:
        p = traj.sample_position(s.t)
        yaw = traj.sample_head_angles(s.t)[0]
        # the foot lands ~0.3 m ahead of the body and ~0.1 m to its side; the lens is 7.5 cm right of centre
        fx, fy = math.sin(yaw), math.cos(yaw)
        rx, ry = fy, -fx
        lat = 0.10 * s.foot - 0.075
        s.surface = surface_at(clip, p[0] + 0.3 * fx + lat * rx, p[1] + 0.3 * fy + lat * ry)
    return steps


def _step_sound(surface: str, kind: str, rng: np.random.Generator, state: dict) -> np.ndarray:
    if surface == "path":
        crunch = pick("gravel", rng, state)
        stone = pick("stone", rng, state)
        n = max(len(crunch), len(stone))
        x = np.zeros(n)
        x[: len(crunch)] += 0.55 * highpass(crunch, 400.0)
        x[: len(stone)] += 0.35 * lowpass(stone, 3000.0)
    else:
        x = pick("stone", rng, state)
        if surface == "setts":
            grit = pick("gravel", rng, state)
            n = max(len(x), len(grit))
            y = np.zeros(n)
            y[: len(x)] += x
            y[: len(grit)] += 0.22 * highpass(grit, 1500.0)
            x = y
    # soft summer soles: take a little edge off the heel click, more for the softer foot movements
    x = lowpass(x, {"walk": 7000.0, "stepdown": 6000.0, "trail": 4500.0, "pivot": 3500.0, "close": 4500.0}[kind], 1)
    if kind == "pivot":
        # a turning foot scuffs rather than strikes
        x = fades(x, 0.035, 0.08)
    return x


def body_thump(strength: float, rng: np.random.Generator) -> np.ndarray:
    """The heel strike conducted through the body into the head-worn frame: a short low thud."""
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    f = rng.uniform(70.0, 95.0)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.018) * (1.0 - np.exp(-t / 0.002))
    x += 0.3 * lowpass(rng.standard_normal(n), 400.0) * np.exp(-t / 0.012)
    return strength * x / np.max(np.abs(x))


def add_wearer(mx: Mixer, steps: list[Step]) -> None:
    lis = mx.listener
    traj = lis.traj
    rng = rng_for("wearer", mx.clip)
    state: dict = {}
    level = {"slabs": spl(75.0), "setts": spl(76.0), "path": spl(78.0)}
    for s in steps:
        x = _step_sound(s.surface, s.kind, rng, state)
        g = level[s.surface] * s.strength * db(rng.uniform(-1.5, 1.5))
        p = traj.sample_position(s.t)
        yaw = traj.sample_head_angles(s.t)[0]
        fx, fy = math.sin(yaw), math.cos(yaw)
        lat = 0.10 * s.foot - 0.075
        foot = np.array([p[0] + 0.3 * fx + lat * fy, p[1] + 0.3 * fy - lat * fx, 0.02])
        pre = 0.006
        mx.place("footsteps", x, s.t - pre - float(np.linalg.norm(foot - p)) / C_SOUND, static(foot), gain=g, rev=0.12,
                 min_d=0.5)
        if s.kind in ("walk", "stepdown", "trail"):
            mx.add("body", body_thump(spl(58.0) * s.strength ** 1.5, rng), s.t)
    # Clothing: a soft swish of fabric against fabric as the arms swing, once a stride
    walks = [s for s in steps if s.kind == "walk"]
    for a in walks[::2]:
        n = int(rng.uniform(0.18, 0.3) * SR)
        sw = bandpass(rng.standard_normal(n), 900.0, 5000.0) * np.hanning(n) ** 1.5
        mx.add("clothing", sw / max(rms(sw), 1e-9) * spl(36.0 + rng.uniform(-3.0, 2.0)), a.t + rng.uniform(0.15, 0.3))


# --------------------------------------------------------------------------------------------------------------
# The street: people, bikes, pods, robots
# --------------------------------------------------------------------------------------------------------------

def _walker_mover(wps, speed: float) -> PositionFn:
    w = crowd.MovingWalker(human=None, waypoints=list(wps), speed=speed, phase_offset=0.0)

    def f(t: np.ndarray) -> np.ndarray:
        return np.array([(*w.sample(max(0.0, float(ti)))[:2], 0.0) for ti in t])
    return f


def _closest(lis: Listener, where: PositionFn) -> tuple[float, float]:
    tc = lis.t
    d = np.linalg.norm(where(tc) - lis.pos, axis=1)
    k = int(np.argmin(d))
    return float(tc[k]), float(d[k])


def _is_pair(i: int, walkers: list[tuple]) -> bool:
    """Walkers built as companions share a speed and walk ~0.7-1.5 m apart."""
    for j, other in enumerate(walkers):
        if j == i or abs(other[1] - walkers[i][1]) > 1e-6:
            continue
        a = np.array(walkers[i][0][0])
        b = np.array(other[0][0])
        if 0.5 < np.linalg.norm(a - b) < 1.6:
            return True
    return False


def add_people(mx: Mixer, plan: crowd.StreetPlan) -> None:
    lis = mx.listener
    rng = rng_for("people", mx.clip)
    state: dict = {}
    snippets = speech_snippets()
    dur = lis.duration
    for i, spec in enumerate(plan.walkers):
        wps, spd, sex, age, race, parasol, exo, carry = spec
        f = _walker_mover(wps, spd)
        t_c, d_c = _closest(lis, f)
        if d_c > 16.0:
            continue
        # Their footsteps (stride ~0.7 m; softer than the wearer's, heard from a distance)
        step_len = 0.70 * (0.86 if age == "old" else (0.62 if age == "child" else 1.0))
        t = rng.uniform(0.0, step_len / spd)
        t_lo, t_hi = max(0.0, t_c - 9.0), min(dur, t_c + 9.0)
        while t < dur:
            if t_lo <= t <= t_hi:
                x = pick("stone", rng, state)
                x = lowpass(x, 5000.0, 1)
                near = abs(t - t_c) <= 0.5 * step_len / spd
                mx.place("others_steps", x, t - 0.006, f, gain=spl(69.0 + rng.uniform(-2.5, 1.5)) * (0.7 if age == "child" else 1.0),
                         rev=0.35, label=f"walker {i} ({sex}, {age}{', ' + exo + ' exo' if exo else ''}) step" if near else None)
                if exo is not None:
                    # a soft actuator whirr with each step of the assist
                    n = int(0.16 * SR)
                    tt = np.arange(n) / SR
                    whirr = np.sin(2 * np.pi * (950 + 600 * tt / tt[-1]) * tt) * np.hanning(n)
                    mx.place("robots", whirr / rms(whirr), t, lambda tt, f=f: f(tt) + np.array([0, 0, 0.9]), gain=spl(40.0), rev=0.1)
            t += step_len / spd * rng.uniform(0.96, 1.04)
        talks = carry == "phone_r" or _is_pair(i, plan.walkers) or rng.random() < 0.2
        if talks and d_c < 12.0:
            # conversation while they are near, alternating voices with natural gaps
            t = max(0.0, t_c - rng.uniform(4.0, 7.0))
            while t < min(dur, t_c + 6.0):
                sn = snippets[int(rng.integers(len(snippets)))]
                # raised voices, as people speak outdoors over a street's murmur
                g = spl(63.0 + rng.uniform(-3.0, 2.0)) / 0.1
                mx.place("voices", sn[: int(rng.uniform(1.2, 2.5) * SR)] if rng.random() < 0.5 else sn, t,
                         lambda tt, f=f: f(tt) + np.array([0.0, 0.0, 1.55]), gain=g, rev=0.4,
                         label=f"walker {i} talking" if t <= t_c < t + len(sn) / SR else None)
                t += len(sn) / SR + rng.uniform(0.3, 1.6)

    # People standing together talk; their voices come from where they stand
    groups: list[list[tuple]] = []
    for s in plan.standing + [(b[0], b[1], b[3], *b[4:]) for b in plan.balconies]:
        for g in groups:
            if math.hypot(g[0][0] - s[0], g[0][1] - s[1]) < 2.0:
                g.append(s)
                break
        else:
            groups.append([s])
    for gi, g in enumerate(groups):
        cx = float(np.mean([s[0] for s in g]))
        cy = float(np.mean([s[1] for s in g]))
        cz = 1.55
        for b in plan.balconies:
            if math.hypot(b[0] - cx, b[1] - cy) < 1.0:
                cz = b[2] + 1.5
        t_c, d_c = _closest(lis, static((cx, cy, cz)))
        if d_c > 20.0:
            continue
        t = mx.t0 + rng.uniform(0.0, 2.0)
        while t < dur:
            sn = snippets[int(rng.integers(len(snippets)))]
            mx.place("voices", sn, t, static((cx + rng.uniform(-0.5, 0.5), cy + rng.uniform(-0.5, 0.5), cz)),
                     gain=spl(61.0 + rng.uniform(-3.0, 2.0)) / 0.1 * (0.5 if len(g) == 1 else 1.0), rev=0.45)
            t += len(sn) / SR + rng.uniform(0.4, 2.5 if len(g) > 1 else 6.0)
        mx.events.append(dict(label=f"group of {len(g)} talking", layer="voices", t_closest=t_c, d_min=d_c,
                              **_side_front(lis, static((cx, cy, cz)), t_c)))


def _side_front(lis: Listener, where: PositionFn, t: float) -> dict:
    tc = np.array([t])
    v = where(tc)[0] - lis.at(lis.pos, tc)[0]
    u = v / max(np.linalg.norm(v), 1e-6)
    return dict(side_at_closest=float(u @ lis.at(lis.right, tc)[0]), front_at_closest=float(u @ lis.at(lis.fwd, tc)[0]))


def tyre_on_setts(n: int, speed: float, rng: np.random.Generator, coasting: np.ndarray) -> np.ndarray:
    """A bicycle rolling over granite setts: a rattle at the sett pitch (0.145 m) on top of tyre hiss, plus the
    freewheel's ticking while coasting and a faint chain whirr while pedalling."""
    t = np.arange(n) / SR
    f_sett = speed / 0.145
    jitter = np.cumsum(1.0 + 0.25 * rng.standard_normal(n) / np.sqrt(SR / f_sett)) / SR
    phase = (f_sett * jitter) % 1.0
    impulses = (np.diff(phase, prepend=phase[0]) < 0).astype(float) * rng.uniform(0.4, 1.0, n)
    knock = np.zeros(int(0.03 * SR))
    tk = np.arange(len(knock)) / SR
    knock = np.sin(2 * np.pi * 380 * tk) * np.exp(-tk / 0.006) + 0.5 * rng.standard_normal(len(knock)) * np.exp(-tk / 0.003)
    rattle = fftconvolve(impulses, knock)[:n]
    rattle = bandpass(rattle, 150.0, 4000.0)
    hiss = bandpass(rng.standard_normal(n), 300.0, 2500.0) * 0.25
    tick_rate = 14.0 * speed / 3.2
    tick_phase = (tick_rate * t) % 1.0
    ticks = (np.diff(tick_phase, prepend=tick_phase[0]) < 0).astype(float)
    tick = np.exp(-np.arange(int(0.004 * SR)) / SR / 0.0008) * np.sin(2 * np.pi * 5200 * np.arange(int(0.004 * SR)) / SR)
    freewheel = fftconvolve(ticks, tick)[:n] * 0.5 * coasting
    chain = bandpass(rng.standard_normal(n), 1500.0, 6000.0) * 0.05 * (1.0 - coasting)
    rec = mono(segment(load("bike_setts"), rng.uniform(0.0, 20.0), n / SR))
    rec = highpass(rec, 250.0, 2) / max(rms(highpass(rec, 250.0, 2)), 1e-6)
    return 0.5 * rattle / max(rms(rattle), 1e-6) + hiss + freewheel + chain + 0.35 * rec


def add_bikes(mx: Mixer, plan: crowd.StreetPlan) -> None:
    lis = mx.listener
    rng = rng_for("bikes", mx.clip)
    for i, (proto, wps, spd, sex) in enumerate(plan.moving_bikes):
        f = polyline_mover(wps, spd, ping_pong=False, z=0.3)
        t_c, d_c = _closest(lis, f)
        if d_c > 40.0:
            continue
        n = int(mx.span * SR)
        coast = (smooth_noise(n, 0.4, rng) > 0.3).astype(float)
        coast = lowpass(coast, 3.0, 1)
        sig = tyre_on_setts(n, spd, rng, coast)
        sig = sig / max(rms(sig), 1e-9)
        mx.place("bikes", sig, mx.t0, f, gain=spl(68.0 if proto == 3 else 66.0), rev=0.3,
                 label=f"bike {i}{' (cargo trike)' if proto == 3 else ''}")
        # A rider coming up behind the wearer rings once or twice before overtaking
        p_before = f(np.array([max(0.0, t_c - 2.0)]))[0]
        t_idx = int(round(max(0.0, t_c - 2.0) * CTRL_HZ))
        rel = p_before - lis.pos[min(t_idx, len(lis.pos) - 1)]
        behind = float(rel[:2] @ lis.fwd[min(t_idx, len(lis.fwd) - 1)][:2]) < 0.0
        if d_c < 4.0 and behind and t_c > 2.5:
            for r in range(int(rng.integers(1, 3))):
                tb = t_c - rng.uniform(2.2, 2.8) + 0.45 * r
                mx.place("bikes", pick("bike_bell", rng, {}), tb, lambda tt, f=f: f(tt) + np.array([0, 0, 0.8]),
                         gain=spl(82.0), rev=0.4)
                mx.events.append(dict(label=f"bike {i} bell rung at {tb:.2f} s", layer="bikes", t_closest=tb,
                                      d_min=float(np.linalg.norm(f(np.array([tb]))[0] - lis.at(lis.pos, np.array([tb]))[0])),
                                      **_side_front(lis, f, tb)))


def pod_drive(n: int, speed: float, rng: np.random.Generator) -> np.ndarray:
    """A walking-pace electric passenger pod: the drive's soft whine (motor and inverter partials that waver a
    little), the soft-tyred wheels rolling on stone, and the canopy's faint creaks."""
    wob = 1.0 + 0.01 * smooth_noise(n, 0.7, rng)
    f0 = 340.0 * speed / 1.65
    whine = np.zeros(n)
    for k, a in ((1.0, 1.0), (2.0, 0.35), (3.0, 0.2), (7.0, 0.08)):
        whine += a * np.sin(2 * np.pi * np.cumsum(f0 * k * wob) / SR + rng.uniform(0, 6.28))
    inverter = 0.05 * np.sin(2 * np.pi * np.cumsum(3900.0 * wob) / SR)
    roll = bandpass(rng.standard_normal(n), 120.0, 900.0) * (1.0 + 0.3 * smooth_noise(n, 3.0, rng))
    return 0.25 * whine + inverter + 0.9 * roll


def robot_servo(n: int, rng: np.random.Generator, f_lo: float = 1100.0, f_hi: float = 1700.0) -> np.ndarray:
    t = np.arange(n) / SR
    f = f_lo + (f_hi - f_lo) * np.sin(np.pi * t / t[-1])
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.hanning(n) + 0.15 * bandpass(rng.standard_normal(n), 2000, 6000) * np.hanning(n)


def add_machines(mx: Mixer, plan: crowd.StreetPlan) -> None:
    lis = mx.listener
    rng = rng_for("machines", mx.clip)
    state: dict = {}
    dur = lis.duration
    n_all = int(mx.span * SR)
    for ps in plan.pods:
        f = polyline_mover(ps.waypoints, ps.speed, ping_pong=False, z=0.5)
        t_c, d_c = _closest(lis, f)
        sig = pod_drive(n_all, ps.speed, rng)
        mx.place("pods", sig / rms(sig), mx.t0, f, gain=spl(56.0), rev=0.25, label=f"pod {ps.name}")
    for qs in plan.quadrupeds:
        f = polyline_mover(qs.waypoints, qs.speed, ping_pong=True, z=0.1)
        t_c, d_c = _closest(lis, f)
        # diagonal trot (robots.animate_robotics): a leg pair lands each time the gait phase passes a multiple of pi
        ph0 = qs.phase
        k = math.ceil(ph0 / math.pi)
        while True:
            t = (k * math.pi - ph0) / math.pi * 0.72 / qs.speed
            k += 1
            if t >= dur:
                break
            if t < 0 or abs(t - t_c) > 12.0:
                continue
            for dt_foot in (0.0, rng.uniform(0.012, 0.03)):
                x = lowpass(pick("stone", rng, state), 1800.0, 2)
                near = dt_foot == 0.0 and abs(t - t_c) <= 0.5 * 0.72 / qs.speed
                mx.place("robots", x, t + dt_foot, f, gain=spl(70.0 + rng.uniform(-2, 1)), rev=0.3,
                         label=f"quadruped {qs.name} step" if near else None)
            if rng.random() < 0.5:
                sv = robot_servo(int(0.22 * SR), rng, 700.0, 1100.0)
                mx.place("robots", sv / rms(sv), t, lambda tt, f=f: f(tt) + np.array([0, 0, 0.9]), gain=spl(46.0), rev=0.1)
            if rng.random() < 0.12:
                # the strapped crates creak
                n = int(0.25 * SR)
                cr = bandpass(rng.standard_normal(n), 300.0, 1400.0) * np.hanning(n) * (np.sin(2 * np.pi * 37 * np.arange(n) / SR) > 0.6)
                mx.place("robots", cr / max(rms(cr), 1e-9), t + 0.1, lambda tt, f=f: f(tt) + np.array([0, 0, 1.1]),
                         gain=spl(52.0), rev=0.2)
    for hs in plan.humanoids:
        if hs.waypoints and len(hs.waypoints) >= 2 and hs.role in ("walk_parcel", "cafe_crate", "walk_companion"):
            f = polyline_mover(hs.waypoints, hs.speed, ping_pong=True, z=0.05)
            t_c, d_c = _closest(lis, f)
            ph0 = hs.phase
            k = math.ceil(ph0 / math.pi)
            while True:
                t = (k * math.pi - ph0) / math.pi * 0.62 / hs.speed
                k += 1
                if t >= dur:
                    break
                if t < 0 or abs(t - t_c) > 10.0:
                    continue
                x = lowpass(pick("stone", rng, state), 2500.0, 2)
                near = abs(t - t_c) <= 0.5 * 0.62 / hs.speed
                mx.place("robots", x, t, f, gain=spl(64.0), rev=0.3, label=f"robot {hs.name} step" if near else None)
                if rng.random() < 0.35:
                    sv = robot_servo(int(0.18 * SR), rng)
                    mx.place("robots", sv / rms(sv), t + 0.05, lambda tt, f=f: f(tt) + np.array([0, 0, 1.0]),
                             gain=spl(44.0), rev=0.1)
            continue
        where = static((hs.loc[0], hs.loc[1], 0.4))
        t_c, d_c = _closest(lis, where)
        mx.events.append(dict(label=f"robot {hs.name} ({hs.role})", layer="robots", t_closest=t_c, d_min=d_c,
                              **_side_front(lis, where, t_c)))
        if d_c > 25.0:
            continue
        if hs.role == "sweep":
            # broom strokes follow the animated sweep, sin(1.40 t + phase): bristles scrape on the push
            t = np.arange(n_all) / SR + mx.t0
            push = np.maximum(0.0, np.cos(1.40 * t + hs.phase)) ** 2
            bristle = bandpass(rng.standard_normal(n_all), 1800.0, 9000.0)
            grit = (rng.random(n_all) < 0.004) * rng.standard_normal(n_all)
            grit = bandpass(grit, 2500.0, 9000.0) * 3.0
            sig = (bristle + grit) * push * (1.0 + 0.3 * smooth_noise(n_all, 6.0, rng))
            sig = sig / rms(sig)
            mx.place("robots", sig, mx.t0, static((hs.loc[0], hs.loc[1], 0.05)), gain=spl(60.0), rev=0.3,
                     label=f"robot {hs.name} sweeping")
        elif hs.role in ("water_bed", "tend_planter"):
            water = lowpass(fountain_water(mx.span, rng), 5000.0)
            mx.place("robots", water / max(rms(water), 1e-6), mx.t0, static((hs.loc[0], hs.loc[1], 0.3)), gain=spl(52.0),
                     rev=0.2,
                     label=f"robot {hs.name} watering")
        elif hs.role == "serve_table":
            t = rng.uniform(0.5, 3.0)
            while t < dur:
                n = int(0.5 * SR)
                tt = np.arange(n) / SR
                clink = sum(np.sin(2 * np.pi * f * tt + rng.uniform(0, 6)) * np.exp(-tt / rng.uniform(0.04, 0.12))
                            for f in rng.uniform(1800, 6500, 4))
                mx.place("robots", clink / np.max(np.abs(clink)), t, static((hs.loc[0], hs.loc[1], 0.8)),
                         gain=spl(70.0), rev=0.3)
                sv = robot_servo(int(0.3 * SR), rng)
                mx.place("robots", sv / rms(sv), t - 0.3, static((hs.loc[0], hs.loc[1], 1.2)), gain=spl(44.0), rev=0.1)
                t += rng.uniform(2.5, 7.0)


# --------------------------------------------------------------------------------------------------------------
# Water, cafes, birds, bells, the sky
# --------------------------------------------------------------------------------------------------------------

def tame_spikes(x: np.ndarray, ratio: float = 4.0) -> np.ndarray:
    """Softly limit isolated spikes to `ratio` times the running 50 ms RMS (splashes close to a recorder)."""
    from scipy.ndimage import uniform_filter1d
    env = np.sqrt(uniform_filter1d(x ** 2, size=int(0.05 * SR))) + 1e-9
    lim = ratio * env
    return lim * np.tanh(x / lim)


def fountain_water(dur: float, rng: np.random.Generator) -> np.ndarray:
    """Water running steadily from a fountain's bronze spout: the running stretch (17-51 s) of the drinking-fountain
    recording, with its close splashes tamed, looped seamlessly."""
    x = mono(load("drinking_fountain"))[17 * SR: 51 * SR]
    x = tame_spikes(highpass(x, 400.0))
    y = segment(x, rng.uniform(0.0, 30.0), dur)
    return y / max(rms(y), 1e-9)


def add_water(mx: Mixer) -> None:
    lis = mx.listener
    rng = rng_for("water", mx.clip)
    if mx.clip == "A":
        # The Walbrook: water over the carved granite channel and its bronze weirs, heard from several points along it
        from shapely.geometry import LineString
        line = LineString(streets.WALBROOK_POINTS)
        rec = load("granite_channel")
        for k in range(7):
            p = line.interpolate((k + 0.5) / 7.0 * line.length)
            seg_ = mono(segment(rec, rng.uniform(0.0, 850.0), mx.span))
            seg_ = highpass(seg_, 180.0)
            seg_ = seg_ / max(rms(seg_), 1e-6)
            mx.place("water", seg_, mx.t0, static((p.x, p.y, -0.1)), gain=spl(60.0), rev=0.25,
                     label="the Walbrook" if k == 3 else None)
    # Drinking fountains run a gentle continuous bubbler
    _, fountains, _, _ = street_furniture.furniture_layout(mx.clip)
    for i, (fx, fy, _) in enumerate(fountains):
        where = static((fx, fy, 0.9))
        t_c, d_c = _closest(lis, where)
        if d_c > 15.0:
            continue
        w = fountain_water(mx.span, rng)
        mx.place("water", w, mx.t0, where, gain=spl(52.0), rev=0.2, label=f"drinking fountain {i}")
    # Misting heads on the canopy masts hiss softly
    for i, (x, y) in enumerate(street_furniture.canopy_mast_positions(mx.clip)):
        where = static((x, y, 4.45))
        t_c, d_c = _closest(lis, where)
        if d_c > 30.0:
            continue
        n = int(mx.span * SR)
        hiss = bandpass(rng.standard_normal(n), 5000.0, 14000.0) * (1.0 + 0.25 * smooth_noise(n, 2.0, rng))
        mx.place("water", hiss / rms(hiss), mx.t0, where, gain=spl(54.0), rev=0.2, label=f"misting mast {i}")


def add_cafes(mx: Mixer) -> None:
    lis = mx.listener
    rng = rng_for("cafes", mx.clip)
    _, _, _, cafes = street_furniture.furniture_layout(mx.clip)
    # neighbouring sets form one terrace
    terraces: list[list[tuple]] = []
    for c in cafes:
        for g in terraces:
            if math.hypot(g[-1][0] - c[0], g[-1][1] - c[1]) < 9.0:
                g.append(c)
                break
        else:
            terraces.append([c])
    rec = load("cafe_terrace")
    for i, g in enumerate(terraces):
        cx = float(np.mean([c[0] for c in g]))
        cy = float(np.mean([c[1] for c in g]))
        where = static((cx, cy, 1.0))
        t_c, d_c = _closest(lis, where)
        if d_c > 35.0:
            continue
        x = mono(segment(rec, rng.uniform(0.0, 270.0), mx.span))
        x = highpass(x, 200.0)
        mx.place("cafes", x / max(rms(x), 1e-6), mx.t0, where, gain=spl(62.0) * math.sqrt(len(g)), rev=0.4,
                 label=f"cafe terrace {i} ({len(g)} tables)")


def add_birds(mx: Mixer) -> None:
    lis = mx.listener
    rng = rng_for("birds", mx.clip)
    state: dict = {}
    dur = lis.duration
    plan = wildlife.wildlife_plan(mx.clip)
    # Swifts scream in bursts as they race round, from wherever each bird is on its orbit
    for i, o in enumerate(plan.swifts):
        where = lambda tt, o=o: np.array([o.position(float(x)) for x in tt])
        t = mx.t0 + rng.uniform(0.0, 6.0)
        while t < dur:
            mx.place("birds", pick("swift", rng, state), t, where, gain=spl(90.0 + rng.uniform(-4, 2)), rev=0.35)
            t += rng.exponential(5.5) + 0.8
        if i == 0:
            t_c, d_c = _closest(lis, where)
            mx.events.append(dict(label=f"swifts ({len(plan.swifts)}) e.g. swift 0", layer="birds", t_closest=t_c,
                                  d_min=d_c, **_side_front(lis, where, t_c)))
    # Parakeets: the flying flock chatters continuously; perched birds squawk now and then
    for i, o in enumerate(plan.parakeets_flying):
        where = lambda tt, o=o: np.array([o.position(float(x)) for x in tt])
        t = mx.t0 + rng.uniform(0.0, 1.0)
        while t < dur:
            mx.place("birds", pick("parakeet", rng, state), t, where, gain=spl(86.0 + rng.uniform(-6, 0)), rev=0.3)
            t += rng.exponential(1.3) + 0.2
        if i == 0:
            t_c, d_c = _closest(lis, where)
            mx.events.append(dict(label="parakeet flock", layer="birds", t_closest=t_c, d_min=d_c,
                                  **_side_front(lis, where, t_c)))
    for px, py, pz, _, _ in plan.parakeet_perches[::2]:
        t = mx.t0 + rng.uniform(0.0, 8.0)
        while t < dur:
            mx.place("birds", pick("parakeet", rng, state), t, static((px, py, pz)), gain=spl(84.0 + rng.uniform(-6, 0)),
                     rev=0.3)
            t += rng.exponential(6.0) + 0.5
    # Pigeons coo from their spots
    for px, py, pz, _, _ in plan.pigeons[::2]:
        t = mx.t0 + rng.uniform(0.0, 10.0)
        while t < dur:
            mx.place("birds", lowpass(pick("coo", rng, state), 3000.0), t, static((px, py, pz + 0.2)),
                     gain=spl(66.0 + rng.uniform(-4, 2)), rev=0.3)
            t += rng.exponential(9.0) + 2.0
    t_c, d_c = _closest(lis, static(plan.pigeons[0][:3]))
    mx.events.append(dict(label="pigeons e.g. pigeon 0", layer="birds", t_closest=t_c, d_min=d_c,
                          **_side_front(lis, static(plan.pigeons[0][:3]), t_c)))


def add_bells(mx: Mixer) -> None:
    """St Mary-le-Bow's twelve bells, ringing changes from the belfry (recorded inside the spire, so here they get
    the louvres' muffling and the distance and the buildings in between)."""
    x, y, _ = st_mary_le_bow.tower_frame()
    z = 0.5 * sum(st_mary_le_bow.BELFRY_Z_RANGE)
    where = static((x, y, z))
    rec = load("bow_bells")
    seg_ = mono(segment(rec, BELLS_OFFSET_SEC + CLIP_CLOCK_SEC[mx.clip] + mx.t0, mx.span))
    seg_ = lowpass(highpass(seg_, 220.0, 2), 5500.0, 2)
    seg_ = seg_ / max(rms(seg_), 1e-6)
    # from Bank and the churchyard the tower is ~250-310 m away behind several blocks of buildings
    occlusion = 0.0 if mx.clip == "B" else 1.0
    mx.place("bells", seg_, mx.t0, where, gain=spl(BOW_BELLS_SPL_1M), rev=0.5, occlusion=occlusion, label="Bow bells (belfry)")


def add_sky(mx: Mixer) -> None:
    """The air traffic's faint high hum and the distant robotic construction on the tower going up to the east."""
    lis = mx.listener
    rng = rng_for("sky", mx.clip)
    dur = lis.duration
    n = int(mx.span * SR)
    # Several quiet eVTOLs at 400-800 m along the corridors: soft rotor whoosh and blade tones, swelling as they pass
    hum = np.zeros((n, 2))
    for k in range(5):
        t_pass = rng.uniform(-10.0, dur + 10.0)
        width = rng.uniform(6.0, 14.0)
        t = np.arange(n) / SR + mx.t0
        env = np.exp(-0.5 * ((t - t_pass) / width) ** 2) * 0.8 + 0.2
        f_b = rng.uniform(140.0, 220.0) * (1.0 + 0.01 * smooth_noise(n, 0.3, rng))
        tone = sum(np.sin(2 * np.pi * np.cumsum(f_b * h) / SR) / h for h in (1, 2, 3, 5))
        whoosh = bandpass(rng.standard_normal(n), 300.0, 1600.0)
        sig = (0.3 * tone + whoosh / max(rms(whoosh), 1e-6)) * env
        pan = rng.uniform(-0.6, 0.6)
        hum[:, 0] += sig * (1.0 - 0.3 * pan)
        hum[:, 1] += sig * (1.0 + 0.3 * pan)
    hum = lowpass(hum, 2500.0)
    mx.add("sky", hum / rms(hum), mx.t0, gain=spl(40.0))
    # Construction: metal-on-metal knocks and rattles from the robotic cranes at the top of the rising tower
    spec = next(s for s in vertical_city._get_tower_masterplan() if s.archetype == "under_construction")
    where = static((spec.x, spec.y, 0.85 * spec.height))
    t = mx.t0 + rng.uniform(0.0, 3.0)
    while t < dur:
        m = int(1.4 * SR)
        tt = np.arange(m) / SR
        clank = sum(rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * tt) * np.exp(-tt / rng.uniform(0.15, 0.6))
                    for f in rng.uniform(220.0, 1900.0, 6))
        clank *= 1.0 - np.exp(-tt / 0.002)
        if rng.random() < 0.3:
            clank = clank + 0.6 * np.roll(clank, int(rng.uniform(0.08, 0.2) * SR))
        mx.place("construction", clank / np.max(np.abs(clank)), t, where, gain=spl(112.0 + rng.uniform(-6, 0)), rev=1.0,
                 occlusion=0.3)
        t += rng.uniform(2.5, 9.0)
    t_c, d_c = _closest(lis, where)
    mx.events.append(dict(label="tower construction", layer="construction", t_closest=t_c, d_min=d_c,
                          **_side_front(lis, where, t_c)))


def add_beds(mx: Mixer) -> None:
    """The general murmur of the city: long recordings of pedestrian streets and outdoor crowds, chosen for the
    least engine rumble, with their low end cut."""
    layers = {
        "A": [("main_street", 0.85), ("walla_outdoor", 0.35), ("greenwich_market", 0.25)],
        "B": [("main_street", 0.8), ("greenwich_market", 0.35), ("walla_exterior", 0.25), ("quiet_street", 0.3)],
        "C": [("quiet_street", 0.75), ("main_street", 0.4), ("walla_outdoor", 0.2)],
    }[mx.clip]
    for key, g in layers:
        x = quiet_segment(key, mx.span, mx.clip)
        x = highpass(x, 160.0, 2)
        x = x / max(rms(x), 1e-6)
        mx.add("bed", x, mx.t0, gain=spl(57.0) * g)


# --------------------------------------------------------------------------------------------------------------
# The device
# --------------------------------------------------------------------------------------------------------------

def wind_buffet(lis: Listener, gusts: list[tuple[float, float, float]], rng: np.random.Generator) -> np.ndarray:
    """Wind noise at the frame's microphone ports: low, lumpy turbulence that grows steeply with the relative air
    speed (walking into a light breeze, a head turn sweeping the ports across it, a gust)."""
    n = int((lis.duration + PREROLL_SEC) * SR)
    t = np.arange(n) / SR - PREROLL_SEC
    v_walk = np.interp(t, lis.t, lis.speed)
    turn = np.abs(np.interp(t, lis.t, lis.yaw_rate)) / 90.0
    v = 1.2 + 0.5 * smooth_noise(n, 0.15, rng) + 0.6 * v_walk + 1.4 * turn
    for t_g, dur_g, peak in gusts:
        v += peak * np.exp(-0.5 * ((t - t_g) / (0.35 * dur_g)) ** 2)
    drive = np.clip(v - 2.0, 0.0, None) ** 2
    out = np.zeros((n, 2))
    for c in range(2):
        turb = lowpass(rng.standard_normal(n), 120.0, 2) * (1.0 + 0.8 * np.abs(smooth_noise(n, 9.0, rng)))
        turb += 0.25 * lowpass(rng.standard_normal(n), 600.0, 1) * np.abs(smooth_noise(n, 4.0, rng))
        out[:, c] = turb / max(rms(turb), 1e-6) * drive * (1.0 if c == 1 else 0.55)   # the ports are on the right arm
    return out * spl(52.0)


def handling(lis: Listener, steps: list[Step], rng: np.random.Generator) -> list[tuple[float, np.ndarray]]:
    """Small knocks and rubs of the frame: the hinge creaking on the strongest head turns and the frame settling
    on the step-downs."""
    events = []
    acc = np.gradient(lis.yaw_rate, 1.0 / CTRL_HZ)
    peaks = [i for i in range(1, len(acc) - 1) if abs(acc[i]) > 900.0 and abs(acc[i]) >= abs(acc[i - 1])
             and abs(acc[i]) >= abs(acc[i + 1])]
    last = -10.0
    for i in peaks:
        if lis.t[i] - last < 1.5 or rng.random() > 0.6:
            continue
        last = lis.t[i]
        m = int(0.06 * SR)
        tt = np.arange(m) / SR
        x = bandpass(rng.standard_normal(m), 200.0, 3000.0) * np.exp(-tt / 0.012)
        events.append((float(lis.t[i]), x / np.max(np.abs(x)) * spl(62.0)))
    for s in steps:
        if s.kind == "stepdown":
            m = int(0.05 * SR)
            tt = np.arange(m) / SR
            k = lowpass(rng.standard_normal(m), 900.0) * np.exp(-tt / 0.01)
            events.append((s.t + 0.015, k / np.max(np.abs(k)) * spl(64.0)))
    return events


# Gusts (time, duration, peak extra air speed m/s): crossing the open junction at Bank, a breath along Cheapside,
# and the open churchyard while the wearer stands turning round and looking up
GUSTS = {"A": [(9.6, 2.5, 2.0), (21.0, 1.8, 1.3)], "B": [(16.5, 1.6, 1.2)], "C": [(7.6, 2.8, 2.2), (19.5, 2.0, 1.6)]}


def mems_response(x: np.ndarray) -> np.ndarray:
    """A small MEMS capsule behind a mesh port: little below ~120 Hz, a slight presence lift, no top above ~17 kHz."""
    y = highpass(x, 120.0, 3)
    y = y + 0.18 * bandpass(y, 5000.0, 11000.0, 1)
    return lowpass(y, 17000.0, 4)


def device_dynamics(x: np.ndarray, target_db: float = -17.0) -> np.ndarray:
    """The device's slow AGC (moves the 5 s level 40% of the way to target_db; attack ~1 s, release ~3 s), a fast
    compressor and a look-ahead peak limiter at -1.5 dBFS. A walk comes out at about -19 LUFS, typical of phone and
    smart-glasses video."""
    n = len(x)
    hop = int(0.01 * SR)
    k = n // hop + 1
    pad = np.pad(x, ((0, k * hop - n), (0, 0)))
    frame = np.sqrt(np.mean(pad.reshape(k, hop, 2) ** 2, axis=(1, 2)) + 1e-12)
    win = 500
    lvl = 20 * np.log10(np.sqrt(np.convolve(frame ** 2, np.ones(win) / win, mode="same")) + 1e-9)
    # it corrects only part of the difference, so loud scenes still sound louder
    want = np.clip(0.4 * (target_db - lvl), -12.0, 9.0)
    g = np.empty(k)
    g[0] = float(np.median(want[: min(k, 100)]))   # a new recording starts with the gain it settles on
    for i in range(1, k):
        tau = 1.0 if want[i] < g[i - 1] else 3.0
        g[i] = g[i - 1] + (want[i] - g[i - 1]) * (0.01 / tau)
    gain = np.repeat(10 ** (g / 20.0), hop)[:n]
    y = x * gain[:, None]
    # compressor: 3:1 above -12 dBFS (peak), 5 ms attack, 120 ms release
    env = np.max(np.abs(y), axis=1)
    e = np.empty(n)
    a_att, a_rel = math.exp(-1.0 / (0.005 * SR)), math.exp(-1.0 / (0.12 * SR))
    # vectorised one-pole envelope via blocks would be faster; a plain loop over 1-ms peaks is adequate
    blk = int(0.001 * SR)
    kb = n // blk + 1
    peaks = np.pad(env, (0, kb * blk - n)).reshape(kb, blk).max(axis=1)
    eb = np.empty(kb)
    cur = 0.0
    a_att_b, a_rel_b = a_att ** blk, a_rel ** blk
    for i in range(kb):
        p = peaks[i]
        cur = p + (cur - p) * (a_att_b if p > cur else a_rel_b)
        eb[i] = cur
    e = np.repeat(eb, blk)[:n]
    thr = db(-12.0)
    over = np.maximum(e / thr, 1.0)
    y = y * (over ** (1.0 / 3.0 - 1.0))[:, None]
    # limiter: 2 ms look-ahead, instant attack on the window peak, 50 ms release
    ceiling = db(-1.5)
    la = int(0.002 * SR)
    pk = np.max(np.abs(y), axis=1)
    from scipy.ndimage import maximum_filter1d
    win_pk = maximum_filter1d(pk, size=2 * la + 1)
    need = np.minimum(1.0, ceiling / np.maximum(win_pk, 1e-9))
    gl = np.empty(kb)
    nb = np.pad(need, (0, kb * blk - n), constant_values=1.0).reshape(kb, blk).min(axis=1)
    cur = 1.0
    a_l = math.exp(-1.0 / (0.05 * SR)) ** blk
    for i in range(kb):
        cur = nb[i] if nb[i] < cur else nb[i] + (cur - nb[i]) * a_l
        gl[i] = cur
    glim = np.repeat(gl, blk)[:n]
    glim = np.minimum(glim, need)
    return y * glim[:, None]


# --------------------------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------------------------

STEP_DOWNS = {"A": [11.35], "B": [19.5], "C": [11.95]}


@dataclass
class ClipRender:
    clip: str
    audio: np.ndarray
    stems: dict[str, np.ndarray]
    steps: list[Step]
    events: list[dict]
    listener: Listener


def render_clip(clip: str) -> ClipRender:
    traj = build_walking_trajectory(clip=clip)
    lis = Listener.from_trajectory(traj)
    mx = Mixer(clip, lis)
    steps = wearer_steps(clip, traj, lis, STEP_DOWNS[clip])
    plan = crowd.street_plan(clip)

    add_wearer(mx, steps)
    add_beds(mx)
    add_people(mx, plan)
    add_bikes(mx, plan)
    add_machines(mx, plan)
    add_water(mx)
    add_cafes(mx)
    add_birds(mx)
    add_bells(mx)
    add_sky(mx)

    rng = rng_for("device", clip)
    mx.add("wind", wind_buffet(lis, GUSTS[clip], rng), mx.t0)
    for t, x in handling(lis, steps, rng):
        mx.add("handling", x, t)
    acoustic = mx.mix(street_ir(clip))
    y = mems_response(acoustic)
    y += spl(30.0) * np.stack([pink_noise(len(y), rng, 0.6) for _ in range(2)], axis=1)
    y = device_dynamics(y)[mx.pre:]
    stems = {k: v[mx.pre:] for k, v in mx.stems.items()}
    return ClipRender(clip, y, stems, steps, mx.events, lis)


def join(renders: list[ClipRender]) -> np.ndarray:
    parts = [fades(r.audio, JOIN_FADE_SEC, JOIN_FADE_SEC) for r in renders]
    out = np.concatenate(parts, axis=0)
    expected = int(round(sum(CLIP_DURATIONS[r.clip] for r in renders) * SR))
    if len(out) != expected:
        raise RuntimeError(f"soundtrack is {len(out)} samples, expected {expected}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--stems", type=Path, default=None, help="also write each clip's layers (pre-device) here")
    args = ap.parse_args()
    renders = []
    for clip in CLIPS:
        r = render_clip(clip)
        print(f"clip {clip}: {len(r.steps)} footfalls, {len(r.events)} placed sources", flush=True)
        renders.append(r)
        if args.stems:
            args.stems.mkdir(parents=True, exist_ok=True)
            for name, s in r.stems.items():
                sf.write(args.stems / f"{clip}_{name}.wav", s, SR, subtype="FLOAT")
    audio = join(renders)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, audio, SR, subtype="PCM_24")
    print(f"wrote {args.out} ({len(audio) / SR:.3f} s)")


if __name__ == "__main__":
    main()
