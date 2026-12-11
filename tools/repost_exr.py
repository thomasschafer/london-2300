"""Re-run the head-cam device post on EXRs kept by `render.py still --keep-exr`, without re-rendering.

The clip and time come from the file name (still_<preset>.exr, still_t<sec>s.exr, still_clip<X>_...). The 3A state
comes from the clip's stored metering when it matches the current trajectory, else from metering the EXR alone.

  .venv/bin/python tools/repost_exr.py renders/r9c_1080p/*.exr [--out DIR] [--set white_point=1.5 ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from london2300.auto_exposure import DeviceState, MeteringMissing, load_device_states, meter_frame  # noqa: E402
from london2300.camera import KEY_MOMENTS_BY_CLIP, build_walking_trajectory  # noqa: E402
from london2300.config import CLIP_DURATIONS, FPS  # noqa: E402
from london2300.postprocess import DEFAULT_POST_CONFIG, load_exr_rgb_alpha, process_hdr_frame, save_rgb_png  # noqa: E402


def parse_name(path: str) -> tuple[str, float]:
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"still_(?:clip([ABC])_)?(.+)$", stem)
    if not m:
        raise ValueError(f"Can't parse clip/time from {path}")
    clip = m.group(1) or "A"
    rest = m.group(2)
    tm = re.match(r"t(\d+\.\d+)s$", rest)
    if tm:
        return clip, float(tm.group(1))
    if rest in KEY_MOMENTS_BY_CLIP[clip]:
        return clip, KEY_MOMENTS_BY_CLIP[clip][rest]
    raise ValueError(f"{path}: '{rest}' is neither a time nor a key moment of clip {clip}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exrs", nargs="+")
    ap.add_argument("--out", default=None, help="Output directory (default: next to the EXR)")
    ap.add_argument("--set", nargs="*", default=[], help="Override CameraPostConfig fields, e.g. contrast=0.05")
    args = ap.parse_args()

    cfg = DEFAULT_POST_CONFIG
    if args.set:
        kw = {}
        for item in args.set:
            k, v = item.split("=", 1)
            kw[k] = float(v)
        cfg = dataclasses.replace(cfg, **kw)

    trajs = {}
    states = {}
    for exr in args.exrs:
        clip, t_sec = parse_name(exr)
        if clip not in trajs:
            trajs[clip] = build_walking_trajectory(clip=clip)
            try:
                states[clip] = load_device_states(clip, trajs[clip].fingerprint(), int(round(CLIP_DURATIONS[clip] * FPS)))
            except MeteringMissing as exc:
                print(f"WARNING: {exc}; metering each EXR on its own", flush=True)
                states[clip] = None
        traj = trajs[clip]
        frame = int(round(t_sec * FPS))
        hdr, alpha = load_exr_rgb_alpha(exr)
        if states[clip] is not None:
            dev = states[clip][frame]
        else:
            m = meter_frame(hdr)
            norm = 0.2126 * m["awb_r"] + 0.7152 + 0.0722 * m["awb_b"]
            dev = DeviceState(m["ev"], (m["awb_r"] / norm, 1.0 / norm, m["awb_b"] / norm), m["black"])
        rgb = process_hdr_frame(
            hdr,
            frame_seed=frame,
            ae_ev_offset=dev.ae_ev,
            awb_gains=dev.awb_gains,
            black=dev.black,
            rolling_shutter_deltas=traj.rolling_shutter_deltas(t_sec, hdr.shape[0], cfg.rolling_shutter_sec),
            camera_axes=traj.camera_axes(t_sec),
            cfg=cfg,
            alpha=alpha,
        )
        out_dir = args.out or os.path.dirname(exr)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(exr))[0] + ".png")
        save_rgb_png(rgb, out)
        print(f"{exr} (clip {clip}, t={t_sec:.2f}s, AE {dev.ae_ev:+.3f} EV, black {dev.black:.4f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
