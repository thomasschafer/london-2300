"""Measure the soundtrack against the scene: footfall sync, placement of sources, loudness, spectrum and clicks.

    .venv/bin/python tools/measure_soundtrack.py [--wav audio/london-2300.wav] [--out renders/sound_dev]

Re-renders each clip (deterministic, so it also checks the wav is reproducible) and reports:
- footfalls: onsets detected in the wearer's footstep layer against the trajectory's heel strikes, and a plot of
  the head height with both marked;
- placed sources: when each is closest, how far, which side, and the measured left/right level difference of
  its layer around that moment (positive = louder on the right) against the side the scene puts it;
- loudness (ffmpeg's EBU R128: integrated LUFS, loudness range, true peak) for the whole file and each clip;
- the long-term spectrum in octave bands;
- clicks: the largest sample-to-sample jumps relative to the local signal, at the clip joins and anywhere;
- a spectrogram image of the whole soundtrack with the joins marked.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from london2300 import soundtrack as st  # noqa: E402
from london2300.config import CLIP_DURATIONS  # noqa: E402

SR = st.SR


def ebur128(path: Path, start: float | None = None, dur: float | None = None) -> dict:
    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if start is not None:
        cmd += ["-ss", f"{start}", "-t", f"{dur}"]
    cmd += ["-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True).stderr
    summary = err[err.rfind("Summary:"):]
    get = lambda key: float(re.search(rf"{key}:\s+(-?[\d.]+|-inf)", summary).group(1))
    return dict(I=get("I"), LRA=get("LRA"), TP=get("Peak"))


def footfall_sync(r: st.ClipRender, ax) -> dict:
    stem = r.stems["footsteps"].astype(np.float64).mean(axis=1)
    on = st.onsets(stem, 0.12, rise_db=20.0, hp=300.0) / SR
    expected = np.array([s.t for s in r.steps])
    offs = []
    for t in expected:
        k = np.argmin(np.abs(on - t)) if len(on) else None
        offs.append(on[k] - t if k is not None else np.nan)
    offs = np.array(offs)
    lis = r.listener
    ax.plot(lis.t, lis.pos[:, 2], lw=0.7, color="0.3", label="lens height")
    heel = r.listener.traj.step_times
    ax.vlines(heel, lis.pos[:, 2].min() - 0.02, lis.pos[:, 2].min() - 0.005, color="tab:blue", label="trajectory heel strikes")
    kinds = {"walk": "tab:green", "stepdown": "tab:red", "pivot": "tab:orange", "close": "tab:purple", "trail": "tab:brown"}
    for s in r.steps:
        ax.plot([s.t], [lis.pos[:, 2].max() + 0.005], "v", color=kinds[s.kind], ms=4)
    ax.vlines(on, lis.pos[:, 2].max() + 0.01, lis.pos[:, 2].max() + 0.025, color="k", lw=0.8, label="onsets in audio")
    ax.set_title(f"clip {r.clip}: footfalls (triangles: green walk, red step-down, orange pivot, purple close, brown trail)")
    ax.legend(loc="lower right", fontsize=7)
    ax.set_xlim(0, lis.duration)
    surf = {}
    for s in r.steps:
        surf[s.surface] = surf.get(s.surface, 0) + 1
    good = np.abs(offs) < 0.02
    return dict(footfalls=len(expected), heel_strikes=len(heel), detected_onsets=len(on), matched_within_20ms=int(good.sum()),
                median_abs_offset_ms=float(np.nanmedian(np.abs(offs)) * 1000), max_abs_offset_ms=float(np.nanmax(np.abs(offs[good])) * 1000) if good.any() else None,
                unmatched=[(round(float(t), 2), round(float(o) * 1000, 1)) for t, o in zip(expected, offs) if not abs(o) < 0.02],
                kinds={k: sum(1 for s in r.steps if s.kind == k) for k in kinds}, surfaces=surf,
                steps=[(round(s.t, 3), s.kind, s.surface) for s in r.steps if s.kind != "walk" or s.surface != "slabs"])


def placement(r: st.ClipRender) -> list[dict]:
    """Each labelled source at its closest approach, with its own left/right level difference there (sources
    rendered with a label) or, failing that, its whole layer's."""
    out = []
    for e in sorted(r.events, key=lambda e: e["t_closest"]):
        if e["d_min"] > 25.0 and "bells" not in e["label"] and "construction" not in e["label"]:
            continue
        ild = e.get("ild_db")
        src = "own"
        if ild is None and e["layer"] in r.stems:
            src = "layer"
            stem = r.stems[e["layer"]]
            a = int(max(0.0, e["t_closest"] - 0.25) * SR)
            b = int(min(r.listener.duration, e["t_closest"] + 0.25) * SR)
            seg = stem[a:b].astype(np.float64)
            if len(seg):
                l, rr = np.sqrt(np.mean(seg[:, 0] ** 2) + 1e-20), np.sqrt(np.mean(seg[:, 1] ** 2) + 1e-20)
                ild = 20 * np.log10(rr / l)
        side = "right" if e["side_at_closest"] > 0.2 else "left" if e["side_at_closest"] < -0.2 else "centre"
        agree = None
        if ild is not None and side != "centre" and abs(ild) > 0.5:
            agree = bool((ild > 0) == (side == "right"))
        out.append(dict(label=e["label"], t=round(e["t_closest"], 2), d=round(e["d_min"], 1), side=side,
                        behind=e["front_at_closest"] < -0.3, ild_db=None if ild is None else round(float(ild), 1),
                        ild_from=src, pan_agrees=agree))
    return out


def clicks(x: np.ndarray, joins: list[int]) -> dict:
    m = x.mean(axis=1)
    d = np.abs(np.diff(m))
    hop = 480
    k = len(d) // hop
    local = np.sqrt(np.mean(np.diff(m)[: k * hop].reshape(k, hop) ** 2, axis=1))
    local = np.repeat(np.maximum(local, 1e-5), hop)
    ratio = d[: len(local)] / local
    worst = np.argsort(ratio)[-5:][::-1]
    at_joins = {}
    for j in joins:
        a, b = max(0, j - 480), min(len(ratio), j + 480)
        at_joins[f"{j / SR:.3f}s"] = dict(max_jump=float(d[a:b].max()), max_ratio_to_local=float(ratio[a:b].max()))
    return dict(worst_anywhere=[(round(int(i) / SR, 3), round(float(ratio[i]), 1), float(d[i])) for i in worst],
                joins=at_joins)


def octave_spectrum(x: np.ndarray) -> dict:
    m = x.mean(axis=1)
    f = np.fft.rfftfreq(len(m), 1 / SR)
    p = np.abs(np.fft.rfft(m)) ** 2
    out = {}
    for fc in (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000):
        band = (f >= fc / np.sqrt(2)) & (f < fc * np.sqrt(2))
        out[str(fc)] = round(float(10 * np.log10(p[band].sum() + 1e-20)), 1)
    ref = out["1000"]
    return {k: round(v - ref, 1) for k, v in out.items()}


def spectrogram(x: np.ndarray, joins: list[float], path: Path) -> None:
    m = x.mean(axis=1)
    fig, ax = plt.subplots(2, 1, figsize=(22, 9), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    ax[0].specgram(m, NFFT=2048, Fs=SR, noverlap=1536, cmap="magma", vmin=-140, vmax=-30)
    ax[0].set_yscale("symlog", linthresh=500)
    ax[0].set_ylim(30, 20000)
    ax[0].set_ylabel("Hz")
    t = np.arange(len(m)) / SR
    hop = 4800
    k = len(m) // hop
    lvl = 20 * np.log10(np.sqrt(np.mean(x[: k * hop].reshape(k, hop, 2) ** 2, axis=(1, 2))) + 1e-9)
    ax[1].plot(np.arange(k) * hop / SR, lvl, lw=0.8)
    ax[1].set_ylabel("dBFS (100 ms)")
    ax[1].set_xlabel("s")
    for a in ax:
        for j in joins:
            a.axvline(j, color="cyan", lw=1.0)
    ax[1].set_xlim(0, t[-1])
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=60)


def layers_timeline(renders: list, path: Path) -> None:
    """Each layer's level (250 ms RMS, through the microphone's response, before the AGC) over each clip."""
    fig, axs = plt.subplots(3, 1, figsize=(24, 15))
    for ax, r in zip(axs, renders):
        hop = SR // 4
        for name, stem in r.stems.items():
            y = st.mems_response(stem.astype(np.float64))
            k = len(y) // hop
            lvl = 20 * np.log10(np.sqrt(np.mean(y[: k * hop].reshape(k, hop, 2) ** 2, axis=(1, 2))) + 1e-9)
            ax.plot(np.arange(k) * hop / SR, lvl, lw=1.2 if name in ("bed", "footsteps", "bells") else 0.8, label=name)
        ax.set_ylim(-75, -5)
        ax.set_xlim(0, r.listener.duration)
        ax.grid(alpha=0.3)
        ax.set_title(f"clip {r.clip}: layer levels (dBFS, 250 ms, pre-AGC)")
        ax.legend(ncol=9, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=55)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", type=Path, default=st.OUT_PATH)
    ap.add_argument("--out", type=Path, default=Path("renders/sound_dev"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    x, sr = sf.read(args.wav, always_2d=True)
    assert sr == SR, sr
    report: dict = dict(file=str(args.wav), samples=len(x), seconds=len(x) / SR, channels=x.shape[1])

    renders = []
    fig, axs = plt.subplots(3, 1, figsize=(24, 10))
    for ax, clip in zip(axs, st.CLIPS):
        r = st.render_clip(clip)
        renders.append(r)
        report[f"clip_{clip}"] = dict(footfalls=footfall_sync(r, ax), placement=placement(r))
    fig.tight_layout()
    fig.savefig(args.out / "footfalls.png", dpi=60)
    layers_timeline(renders, args.out / "layers.png")
    joined = st.join(renders)
    # the wav is 24-bit PCM: identical up to its quantisation step
    report["reproducible"] = bool(np.max(np.abs(joined - x)) < 2.0 ** -22)

    starts = np.cumsum([0.0] + [CLIP_DURATIONS[c] for c in st.CLIPS])
    report["loudness_whole"] = ebur128(args.wav)
    for c, a in zip(st.CLIPS, starts):
        report[f"loudness_{c}"] = ebur128(args.wav, a, CLIP_DURATIONS[c])
    report["sample_peak_dbfs"] = round(float(20 * np.log10(np.max(np.abs(x)))), 2)
    report["octave_spectrum_db_re_1k"] = octave_spectrum(x)
    joins = [int(round(a * SR)) for a in starts[1:-1]]
    report["clicks"] = clicks(x, joins)
    spectrogram(x, list(starts[1:-1]), args.out / "spectrogram.png")
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
