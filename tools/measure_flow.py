"""Measure camera motion from a delivered video, as an engineer with only the footage would: global frame-to-frame
image shift by phase correlation on the central region, converted to degrees (99 deg horizontal FOV).

Reports per-frame yaw/pitch rate percentiles, the high-frequency (>6 Hz) vertical motion, the largest one-frame
vertical jolt in 1080p-equivalent pixels, and the fraction of nearly static frames.

  .venv/bin/python tools/measure_flow.py renders/r9c_previews/preview_clipA.mp4
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt


def frames(path: str):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    w, h = (int(v) for v in p.stdout.strip().split(","))
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                            stdout=subprocess.PIPE)
    assert proc.stdout is not None
    while True:
        b = proc.stdout.read(w * h)
        if len(b) < w * h:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w).astype(np.float32)


def shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    r = fa * np.conj(fb)
    r /= np.maximum(np.abs(r), 1e-9)
    c = np.fft.ifft2(r).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    # Sub-pixel refinement by parabola fit
    def par(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d
    h, w = c.shape
    dy = iy + par(c[(iy - 1) % h, ix], c[iy, ix], c[(iy + 1) % h, ix])
    dx = ix + par(c[iy, (ix - 1) % w], c[iy, ix], c[iy, (ix + 1) % w])
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dx), float(dy)


def main() -> None:
    for path in sys.argv[1:]:
        prev = None
        sh = []
        w = None
        for f in frames(path):
            w = f.shape[1]
            hh, ww = f.shape
            crop = f[hh // 4: 3 * hh // 4, ww // 4: 3 * ww // 4]
            if prev is not None:
                sh.append(shift(prev, crop))
            prev = crop
        s = np.array(sh)
        deg_per_px = 99.0 / w * 0.86  # centre of a barrel-distorted 99 deg frame
        dx, dy = s[:, 0] * deg_per_px, s[:, 1] * deg_per_px
        fps = 30.0
        sos = butter(4, 6.0, btype="highpass", fs=fps, output="sos")
        hp = sosfiltfilt(sos, dy)
        pp = [np.ptp(np.cumsum(hp)[i:i + 30]) for i in range(0, len(hp) - 30, 15)]
        px1080 = 1920.0 / 99.0 / 0.86
        print(f"{path}: frames {len(s) + 1}")
        print(f"  yaw rate deg/s p50 {np.percentile(np.abs(dx) * fps, 50):.1f} p95 {np.percentile(np.abs(dx) * fps, 95):.1f} max {np.max(np.abs(dx) * fps):.1f}")
        print(f"  pitch rate deg/s p50 {np.percentile(np.abs(dy) * fps, 50):.1f} p95 {np.percentile(np.abs(dy) * fps, 95):.1f} max {np.max(np.abs(dy) * fps):.1f}")
        print(f"  >6 Hz vertical: p-p per 1 s median {np.median(pp):.3f} deg, rate p99 {np.percentile(np.abs(hp) * fps, 99):.1f} deg/s")
        print(f"  largest one-frame vertical jolt (>6 Hz part) {np.max(np.abs(hp)) * px1080:.1f} px @1080p")
        print(f"  near-static frames (<0.02 deg/frame) {np.mean(np.hypot(dx, dy) < 0.02) * 100:.1f}%")
        print(f"  median motion deg/frame {np.median(np.hypot(dx, dy)):.3f}")


if __name__ == "__main__":
    main()
