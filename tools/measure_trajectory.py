"""Measure the head-cam trajectories the way a camera engineer would (judge_r2.md section C).

Rebuilds each clip's trajectory from london2300/camera.py and reports, for the stabilised output rotation (what
the footage shows) and, where the trajectory exposes it, the raw head rotation:
  - high-frequency pitch (>6 Hz): peak-to-peak per 1 s window and rate, and the largest one-frame jolt in pixels;
  - voluntary turns: amplitude, duration, peak speed, against the head main sequence (0.30 + 0.005 * A s);
  - gaze-change spacing while walking;
  - fixation stability: per-frame drift, wander rms, stride-frequency yaw and roll;
  - gait: step-time variability (raw and detrended), opening stillness;
  - framing: median pitch, look-ups.

  .venv/bin/python tools/measure_trajectory.py [A B C]
"""

from __future__ import annotations

import os
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from london2300.camera import build_walking_trajectory  # noqa: E402
from london2300.config import FPS  # noqa: E402

# Pixels per degree at the image centre of the delivered 1920 px wide, ~99 deg horizontal frame
PX_PER_DEG = (960.0 / np.tan(np.radians(49.5))) * np.pi / 180.0


def _filt(x: np.ndarray, hz: float, lo: float | None, hi: float | None, order: int = 4) -> np.ndarray:
    if lo and hi:
        sos = butter(order, [lo, hi], btype="bandpass", fs=hz, output="sos")
    elif lo:
        sos = butter(order, lo, btype="highpass", fs=hz, output="sos")
    else:
        sos = butter(order, hi, btype="lowpass", fs=hz, output="sos")
    return sosfiltfilt(sos, x)


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    segs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1
    return segs


def _find_turns(yaw: np.ndarray, pitch: np.ndarray, hz: float) -> list[dict]:
    """Voluntary gaze shifts: angular speed (low-passed at 4 Hz) peaking above 30 deg/s."""
    yl = _filt(yaw, hz, None, 4.0)
    pl = _filt(pitch, hz, None, 4.0)
    w = np.hypot(np.gradient(yl) * np.cos(np.radians(pl)), np.gradient(pl)) * hz
    turns = []
    for a, b in _segments(w > 30.0):
        pk_i = a + int(np.argmax(w[a:b]))
        pk = float(w[pk_i])
        thr = max(0.12 * pk, 9.0)
        s = pk_i
        while s > 0 and w[s] > thr:
            s -= 1
        e = pk_i
        while e < len(w) - 1 and w[e] > thr:
            e += 1
        dy = yl[e] - yl[s]
        dp = pl[e] - pl[s]
        amp = float(np.hypot(dy * np.cos(np.radians(0.5 * (pl[e] + pl[s]))), dp))
        turns.append({"t0": s / hz, "t1": e / hz, "amp": amp, "dur": (e - s) / hz, "peak": pk, "pk_t": pk_i / hz})
    # Merge duplicates found from the same movement
    merged: list[dict] = []
    for tr in sorted(turns, key=lambda d: d["t0"]):
        if merged and tr["t0"] < merged[-1]["t1"]:
            if tr["peak"] > merged[-1]["peak"]:
                merged[-1] = tr
            continue
        merged.append(tr)
    return merged


def measure(clip: str) -> dict:
    tr = build_walking_trajectory(clip=clip)
    hz = 1.0 / tr.dt
    n = len(tr.yaw_rad)
    t = np.arange(n) * tr.dt
    out = {}
    walking = tr.speed > 0.6

    sources = [("out", tr.yaw_rad, tr.pitch_rad, tr.roll_rad)]
    if getattr(tr, "head_yaw_rad", None) is not None:
        sources.append(("head", tr.head_yaw_rad, tr.head_pitch_rad, tr.head_roll_rad))

    # Fixations are judged between the gaze shifts the head makes (EIS can hide small slow shifts from detection)
    ref = sources[-1]
    ref_turns = _find_turns(np.degrees(np.unwrap(ref[1])), np.degrees(ref[2]), hz)
    ref_in_turn = np.zeros(n, dtype=bool)
    for d in ref_turns:
        ref_in_turn[int(max(0, (d["t0"] - 0.15) * hz)):int(min(n, (d["t1"] + 0.15) * hz))] = True

    for name, yr, pr, rr in sources:
        yaw = np.degrees(np.unwrap(yr))
        pitch = np.degrees(pr)
        roll = np.degrees(rr)

        # High-frequency pitch (>6 Hz)
        hp = _filt(pitch, hz, 6.0, None)
        win = int(hz)
        pps = [np.ptp(hp[i:i + win]) for i in range(0, n - win, win // 2) if walking[i:i + win].mean() > 0.9]
        rate_hf = np.abs(np.gradient(hp)) * hz
        out[f"{name}_hf_pitch_pp_med"] = float(np.median(pps)) if pps else 0.0
        out[f"{name}_hf_pitch_pp_max"] = float(np.max(pps)) if pps else 0.0
        out[f"{name}_hf_pitch_rate_p99"] = float(np.percentile(rate_hf[walking], 99)) if walking.any() else 0.0
        out[f"{name}_rate_pitch_p99"] = float(np.percentile(np.abs(np.gradient(pitch)) * hz, 99))
        out[f"{name}_rate_yaw_max"] = float(np.max(np.abs(np.gradient(yaw)) * hz))

        # Largest one-frame pitch jolt at 30 fps, excluding voluntary turns
        fi = np.round(np.arange(0, t[-1], 1.0 / FPS) * hz).astype(int)
        turns = _find_turns(yaw, pitch, hz)
        in_turn = np.zeros(n, dtype=bool)
        for d in turns:
            in_turn[int(max(0, (d["t0"] - 0.15) * hz)):int(min(n, (d["t1"] + 0.15) * hz))] = True
        jolt = np.abs(np.diff(pitch[fi]))
        ok = ~in_turn[fi[1:]] & walking[fi[1:]]
        # Remove the smooth part (bob counter-rotation, wander) to isolate the frame-to-frame jolt
        jolt_hf = np.abs(np.diff(hp[fi]))
        out[f"{name}_frame_jolt_px_p99"] = float(np.percentile(jolt_hf[ok], 99) * PX_PER_DEG) if ok.any() else 0.0
        out[f"{name}_frame_dpitch_px_p99"] = float(np.percentile(jolt[ok], 99) * PX_PER_DEG) if ok.any() else 0.0

        # Turns
        big = [d for d in turns if d["amp"] >= 5.0]
        out[f"{name}_turns"] = big
        if big:
            ratio = [d["dur"] / (0.30 + 0.005 * d["amp"]) for d in big]
            out[f"{name}_turn_dur_vs_mainseq_med"] = float(np.median(ratio))
            out[f"{name}_turn_peak_max"] = float(max(d["peak"] for d in big))
            out[f"{name}_turn_peak_med"] = float(np.median([d["peak"] for d in big]))
            out[f"{name}_turn_dur_range"] = (float(min(d["dur"] for d in big)), float(max(d["dur"] for d in big)))
        onsets = [d["t0"] for d in big if d["amp"] >= 8.0]
        gaps = np.diff(onsets) if len(onsets) > 1 else np.array([])
        # Spacing of gaze changes while walking (both ends of the gap during walking)
        w_on = [o for o in onsets if walking[int(o * hz)]]
        w_gaps = [b - a for a, b in zip(w_on, w_on[1:]) if walking[int(a * hz):int(b * hz)].mean() > 0.95]
        out[f"{name}_gaze_change_gap_walking_med"] = float(np.median(w_gaps)) if w_gaps else float("nan")
        out[f"{name}_gaze_change_gap_med"] = float(np.median(gaps)) if len(gaps) else float("nan")
        out[f"{name}_n_gaze_changes"] = len(onsets)

        # Fixations: outside turns (with margin), segments >= 1.2 s
        fix_mask = ~ref_in_turn
        drift_frames = []
        wander_y, wander_p = [], []
        for a, b in _segments(fix_mask):
            # Skip the slow tail of the preceding gaze shift
            a += int(0.5 * hz)
            if (b - a) / hz < 2.0:
                continue
            seg_f = fi[(fi >= a) & (fi < b)]
            if len(seg_f) > 2:
                dyaw = np.diff(yaw[seg_f]) * np.cos(np.radians(pitch[seg_f[1:]]))
                drift_frames.extend(np.hypot(dyaw, np.diff(pitch[seg_f])).tolist())
            ys = _filt(yaw[a:b], hz, None, 0.6) if (b - a) > 60 else yaw[a:b]
            ps = _filt(pitch[a:b], hz, None, 0.6) if (b - a) > 60 else pitch[a:b]
            wander_y.extend((ys - ys.mean()).tolist())
            wander_p.extend((ps - ps.mean()).tolist())
        out[f"{name}_fix_drift_deg_per_frame_med"] = float(np.median(drift_frames)) if drift_frames else 0.0
        out[f"{name}_fix_wander_yaw_rms"] = float(np.sqrt(np.mean(np.square(wander_y)))) if wander_y else 0.0
        out[f"{name}_fix_wander_pitch_rms"] = float(np.sqrt(np.mean(np.square(wander_p)))) if wander_p else 0.0

        # Stride-frequency yaw and roll (0.6-1.3 Hz), band-passed within each walking fixation segment so turns
        # don't leak into the band; 0.4 s trimmed from each end against filter edge effects.
        sy_all, sr_all, cyc = [], [], []
        trim = int(0.4 * hz)
        for a, b in _segments(fix_mask & walking):
            if (b - a) / hz < 2.0:
                continue
            sy = _filt(yaw[a:b], hz, 0.6, 1.3, order=2)[trim:-trim]
            sr = _filt(roll[a:b], hz, 0.6, 1.3, order=2)[trim:-trim]
            sy_all.extend(sy.tolist())
            sr_all.extend(sr.tolist())
            st_seg = [s for s in tr.step_times if (a + trim) / hz <= s < (b - trim) / hz]
            for k in range(0, len(st_seg) - 2, 2):
                i0, i1 = int(st_seg[k] * hz) - a - trim, int(st_seg[k + 2] * hz) - a - trim
                cyc.append(np.ptp(sr[i0:i1]))
        out[f"{name}_stride_yaw_amp"] = float(np.sqrt(2.0) * np.std(sy_all)) if sy_all else 0.0
        out[f"{name}_stride_roll_amp"] = float(np.sqrt(2.0) * np.std(sr_all)) if sr_all else 0.0
        out[f"{name}_stride_roll_cycle_cv"] = float(np.std(cyc) / np.mean(cyc)) if len(cyc) > 3 else float("nan")

        # Framing
        out[f"{name}_pitch_median_all"] = float(np.median(pitch))
        out[f"{name}_pitch_median_walking"] = float(np.median(pitch[walking])) if walking.any() else float("nan")
        out[f"{name}_pitch_max"] = float(np.max(pitch))
        out[f"{name}_sec_above_15"] = float(np.sum(pitch > 15.0) / hz)
        out[f"{name}_n_lookups"] = len([s for s in _segments(pitch > 12.0) if (s[1] - s[0]) / hz > 0.4])
        out[f"{name}_n_lookdowns"] = len([s for s in _segments(pitch < -14.0) if (s[1] - s[0]) / hz > 0.2])

    # Gait
    st = tr.step_times
    iv = np.diff(st)
    spd_at = np.interp(st[1:], t, tr.speed)
    spd_prev = np.interp(st[:-1], t, tr.speed)
    steady = (np.abs(spd_at - spd_prev) / np.maximum(spd_at, 1e-3) < 0.03) & (spd_at > 1.25)
    out["step_cv_steady"] = float(np.std(iv[steady]) / np.mean(iv[steady])) if steady.sum() > 3 else float("nan")
    # Detrended: interval relative to the median of its +-3 neighbours
    rel = []
    for k in range(len(iv)):
        nb = iv[max(0, k - 3):k + 4]
        if steady[k]:
            rel.append(iv[k] / np.median(nb))
    out["step_cv_detrended"] = float(np.std(rel)) if len(rel) > 3 else float("nan")
    out["n_steps"] = int(len(st))
    out["first_step_t"] = float(st[0]) if len(st) else float("nan")
    out["speed_t0"] = float(tr.speed[0])
    # Opening stillness: total camera translation and rotation in the first 2 s
    i2 = int(2.0 * hz)
    out["open2s_translation_m"] = float(np.linalg.norm(tr.pos[i2] - tr.pos[0]))
    out["open2s_pitch_ptp"] = float(np.ptp(np.degrees(tr.pitch_rad[:i2])))
    out["open2s_yaw_ptp"] = float(np.ptp(np.degrees(tr.yaw_rad[:i2])))

    # Translation thump at heel strike (vertical, >4 Hz)
    zh = _filt(tr.pos[:, 2], hz, 4.0, None)
    out["z_hf_pp_mm_med"] = float(np.median([np.ptp(zh[int(s * hz):int(s * hz + 0.25 * hz)]) for s in st if s < t[-1] - 0.3]) * 1000.0)
    return out


def main() -> None:
    clips = [c.upper() for c in sys.argv[1:]] or ["A", "B", "C"]
    for c in clips:
        r = measure(c)
        print(f"===== clip {c} =====")
        for k, v in r.items():
            if k.endswith("_turns"):
                print(f"{k}:")
                for d in v:
                    ms = 0.30 + 0.005 * d["amp"]
                    print(
                        f"   t={d['t0']:5.2f}-{d['t1']:5.2f}s amp={d['amp']:5.1f}deg dur={d['dur']:.2f}s "
                        f"(main seq {ms:.2f}s) peak={d['peak']:5.1f}deg/s"
                    )
            elif isinstance(v, float):
                print(f"{k}: {v:.3f}")
            else:
                print(f"{k}: {v}")


if __name__ == "__main__":
    main()
