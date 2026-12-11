"""Image-driven auto-exposure, auto white balance and black level, as a head-cam's 3A loop runs them.

Every frame is metered from the rendered linear HDR image (centre-weighted log-average with highlight
protection for exposure, partial grey-world for white balance, the darkest 0.5% for flare/black level). The
device applies what it metered on the previous frame:
  - AE: a near-critically-damped loop (zeta 0.95) that darkens fast (~0.25 s to 90%) and brightens slowly
    (~0.6 s), quantised to 1/32 EV. Once converged it locks; small drifts are fixed by occasional 1/32-1/16 EV
    steps, and only a real change of scene unlocks it again. No hunting oscillation.
  - AWB: a slow first-order follow (tau 2 s).
  - Black level: the ISP's flare compensation follows the metered dark floor (tau 0.5 s).

Frames are rendered independently on many machines, so the metering of a whole clip is stored in
`london2300/metering/clip<X>.json`. `render.py preview` (every frame, low resolution) and `render.py meter`
(tiny, fast) write it; `render.py frames` reads it and replays the same loop from frame 0, so every worker gets
identical exposure. The file records the trajectory fingerprint and is refused if the camera has changed since.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from .config import FPS

METERING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metering")

# Linear exposure calibration applied before AE (scene radiance -> sensor signal for the AE offset 0)
BASE_EV = -1.02
# Mid-grey the meter aims for, after BASE_EV, in linear units
AE_TARGET_MID = 0.24
AE_EV_MIN, AE_EV_MAX = -1.0, 1.9

AE_LATENCY_FRAMES = 1
AE_DARKEN_SEC = 0.25
AE_BRIGHTEN_SEC = 0.60
AE_ZETA = 0.95
AE_STEP_EV = 1.0 / 32.0
AE_LOCK_ERR_EV = 0.04
AE_UNLOCK_ERR_EV = 0.20
AE_NUDGE_ERR_EV = 0.07
AE_NUDGE_MIN_SEC = 0.5

AWB_TAU_SEC = 2.0
BLACK_TAU_SEC = 0.5


def meter_frame(hdr: np.ndarray) -> dict[str, float]:
    """Meter one linear HDR frame (H, W, 3): AE target offset (EV), AWB gains (r, b; g = 1) and dark floor."""
    sub = np.maximum(hdr[::8, ::8, :3].astype(np.float64), 0.0)
    lum = np.maximum(0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2], 1e-5)
    lum_b = lum * (2.0 ** BASE_EV)

    sh, sw = lum.shape
    yy, xx = np.mgrid[0:sh, 0:sw]
    ny = (yy / max(sh - 1, 1) - 0.56) * 2.0
    nx = (xx / max(sw - 1, 1) - 0.50) * 2.0
    wt = np.exp(-1.1 * (nx * nx + ny * ny))
    wt /= np.sum(wt)
    log_mean = float(np.exp(np.sum(wt * np.log(np.maximum(lum_b, 1e-4)))))
    p95 = float(np.percentile(lum_b, 95))
    eff = 0.84 * log_mean + 0.16 * min(p95 * 0.24, 0.55)
    ev = 0.90 * math.log2(AE_TARGET_MID / max(eff, 1e-4))
    ev = max(AE_EV_MIN, min(AE_EV_MAX, ev))

    # Partial grey-world white balance on midtones (cameras keep most of the warm/cool daylight mood)
    p15, p85 = np.percentile(lum, [15, 85])
    mask = (lum >= max(p15, 0.01)) & (lum <= max(p85, 0.05))
    if np.count_nonzero(mask) >= 16:
        mr, mg, mb = (float(np.mean(sub[:, :, c][mask])) for c in range(3))
        rg = float(np.clip(1.0 + 0.28 * ((mg * 1.04) / max(mr, 1e-4) - 1.0), 0.94, 1.07))
        bg = float(np.clip(1.0 + 0.28 * ((mg * 0.96) / max(mb, 1e-4) - 1.0), 0.91, 1.06))
    else:
        rg, bg = 1.0, 1.0

    black = float(np.percentile(lum_b, 0.5))
    return {"ev": ev, "awb_r": rg, "awb_b": bg, "black": black}


class AutoExposure:
    """The AE loop. `step(metered_ev)` takes the metering of the frame just captured and returns the exposure
    offset (EV) used for the next frame."""

    def __init__(self, ev0: float, fps: float = FPS):
        self.fps = float(fps)
        self.x = float(ev0)
        self.v = 0.0
        self.applied = self._quant(ev0)
        self.locked = True
        self.frame = 0
        self.last_nudge = -10**9
        self.wn_dark = 3.89 / AE_DARKEN_SEC   # critically damped step reaches 90% at ~3.89 / wn
        self.wn_bright = 3.89 / AE_BRIGHTEN_SEC

    @staticmethod
    def _quant(ev: float) -> float:
        return round(ev / AE_STEP_EV) * AE_STEP_EV

    def step(self, metered: float) -> float:
        err = metered - self.applied
        if self.locked:
            if abs(err) > AE_UNLOCK_ERR_EV:
                self.locked = False
                self.x = self.applied
                self.v = 0.0
            elif abs(err) > AE_NUDGE_ERR_EV and self.frame - self.last_nudge >= AE_NUDGE_MIN_SEC * self.fps:
                self.applied += math.copysign(2 * AE_STEP_EV if abs(err) > 0.12 else AE_STEP_EV, err)
                self.x = self.applied
                self.last_nudge = self.frame
        if not self.locked:
            sub = 8
            h = 1.0 / (self.fps * sub)
            for _ in range(sub):
                wn = self.wn_dark if metered < self.x else self.wn_bright
                acc = wn * wn * (metered - self.x) - 2.0 * AE_ZETA * wn * self.v
                self.v += acc * h
                self.x += self.v * h
            self.applied = self._quant(self.x)
            if abs(metered - self.x) < AE_LOCK_ERR_EV and abs(self.v) < 0.15:
                self.locked = True
                self.last_nudge = self.frame
        self.frame += 1
        return self.applied


@dataclass
class DeviceState:
    ae_ev: float
    awb_gains: tuple[float, float, float]
    black: float


def replay_3a(meter: list[dict[str, float]], fps: float = FPS) -> list[DeviceState]:
    """Per-frame device state for a whole clip from its per-frame metering (frame k uses metering up to k-1)."""
    if not meter:
        return []
    ae = AutoExposure(meter[0]["ev"], fps)
    a_awb = 1.0 - math.exp(-1.0 / (fps * AWB_TAU_SEC))
    a_blk = 1.0 - math.exp(-1.0 / (fps * BLACK_TAU_SEC))
    r, b, blk = meter[0]["awb_r"], meter[0]["awb_b"], meter[0]["black"]
    out = []
    ev = ae.applied
    for k in range(len(meter)):
        if k >= AE_LATENCY_FRAMES:
            m = meter[k - AE_LATENCY_FRAMES]
            ev = ae.step(m["ev"])
            r += (m["awb_r"] - r) * a_awb
            b += (m["awb_b"] - b) * a_awb
            blk += (m["black"] - blk) * a_blk
        norm = 0.2126 * r + 0.7152 + 0.0722 * b
        out.append(DeviceState(ae_ev=ev, awb_gains=(r / norm, 1.0 / norm, b / norm), black=blk))
    return out


def shutter_for_ev(ae_ev: float) -> float:
    """Exposure time (s) the device picks for an AE offset: ~1/3000 s in sun, ~1/500 s in open shade, with gain
    making up the rest."""
    shutter = (1.0 / 3500.0) * (2.0 ** (1.5 * (float(ae_ev) + 0.25)))
    return float(np.clip(shutter, 1.0 / 8000.0, 1.0 / 120.0))


def metering_path(clip: str) -> str:
    return os.path.join(METERING_DIR, f"clip{clip.upper()}.json")


def save_metering(clip: str, fingerprint: str, meter: list[dict[str, float]], source: str) -> str:
    os.makedirs(METERING_DIR, exist_ok=True)
    path = metering_path(clip)
    data = {
        "clip": clip.upper(),
        "fps": FPS,
        "trajectory_fingerprint": fingerprint,
        "source": source,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frames": len(meter),
        "meter": [{k: round(float(v), 5) for k, v in m.items()} for m in meter],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=0)
    return path


class MeteringMissing(RuntimeError):
    pass


def load_device_states(clip: str, fingerprint: str, n_frames: int) -> list[DeviceState]:
    """Device 3A state for every frame of `clip`, from its stored metering. Raises MeteringMissing if there is no
    metering, it was made for a different camera trajectory, or it doesn't cover the clip."""
    path = metering_path(clip)
    if not os.path.exists(path):
        raise MeteringMissing(f"No exposure metering for clip {clip} ({path}); run `render.py meter --clip {clip}`")
    with open(path) as f:
        data = json.load(f)
    if data.get("trajectory_fingerprint") != fingerprint:
        raise MeteringMissing(
            f"Exposure metering {path} was made for a different camera trajectory "
            f"({data.get('trajectory_fingerprint')} != {fingerprint}); run `render.py meter --clip {clip}`"
        )
    if int(data["frames"]) < n_frames:
        raise MeteringMissing(f"Exposure metering {path} covers {data['frames']} frames, clip needs {n_frames}")
    return replay_3a(data["meter"], float(data.get("fps", FPS)))
