#!/usr/bin/env python3
"""Render entry point for London 2300.

Supports:
  1. Key stills or arbitrary timestamps (local or remote):
       .venv/bin/python render.py still --presets --samples 48 --scale 75
       .venv/bin/python render.py still 1.2 6.4 25.2 --samples 64 --scale 100
  2. Low-res local preview clip (encodes to H.264 MP4 via ffmpeg):
       .venv/bin/python render.py preview --step 3 --samples 12 --scale 35
  3. Full-quality headless frame ranges (designed for Runpod NVIDIA OptiX/CUDA or multi-worker):
       .venv/bin/python render.py frames 0 780 --samples 96 --scale 100 --gpu AUTO
       .venv/bin/python render.py frames --t0 0 --t1 26 --gpu OPTIX --out frames/cut1

Environment variable overrides (compatible with pipeline3d conventions):
  GPU (AUTO|OPTIX|CUDA|METAL|CPU|1), SAMPLES, SCALE, STEP, WORKER, WORKERS.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

import bpy

from london2300.build import build_scene
from london2300.camera import EXTRA_VIEWS, KEY_MOMENTS, pose_camera_at_frame, pose_camera_static
from london2300.config import CLIP_DURATION, FPS, FRAMES_DIR, RENDERS_DIR
from london2300.crowd import animate_street_life
from london2300.streets import animate_walbrook


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val is not None and val != "" else default


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    return val if val is not None and val != "" else default


def _render_frame(state, frame: int, filepath: str, motion_blur: bool = True) -> float:
    animate_street_life(state.street_life, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_walbrook(state.materials, frame / float(FPS))
    pose_camera_at_frame(state.scene, state.camera, state.trajectory, frame, fps=FPS, keyframe_motion_blur=motion_blur)
    state.scene.render.filepath = filepath
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t0


def cmd_still(args: argparse.Namespace) -> None:
    os.makedirs(args.out, exist_ok=True)
    targets: list[tuple[str, float | tuple]] = []
    if args.presets:
        for name, sec in KEY_MOMENTS.items():
            targets.append((f"still_{name}.png", sec))
    if args.extras:
        for name, spec in EXTRA_VIEWS.items():
            targets.append((f"still_{name}.png", spec))
    for item in args.times:
        if item in KEY_MOMENTS:
            targets.append((f"still_{item}.png", KEY_MOMENTS[item]))
        elif item in EXTRA_VIEWS:
            targets.append((f"still_{item}.png", EXTRA_VIEWS[item]))
        else:
            sec = float(item)
            targets.append((f"still_t{sec:05.2f}s.png", sec))
    if not targets:
        raise SystemExit("still: pass --presets, --extras, or one or more timestamps/moment names")

    state = build_scene(
        samples=args.samples,
        scale=args.scale,
        gpu_mode=args.gpu,
        motion_blur=not args.no_motion_blur,
    )
    for filename, target in targets:
        out_path = os.path.join(args.out, filename)
        if isinstance(target, tuple):
            # Pose street life at a lively mid-clip timestamp (t=12s) for static detail views
            animate_street_life(state.street_life, state.scene, int(round(12.0 * FPS)), fps=FPS, motion_blur=False)
            animate_walbrook(state.materials, 12.0)
            pose_camera_static(state.scene, state.camera, *target)
            state.scene.render.filepath = out_path
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            dt = time.time() - t0
            print(f"still {filename} (static view): {dt:.1f}s -> {out_path}", flush=True)
        else:
            frame = int(round(target * FPS))
            dt = _render_frame(state, frame, out_path, motion_blur=not args.no_motion_blur)
            print(f"still {filename} (t={target:.2f}s, f={frame}): {dt:.1f}s -> {out_path}", flush=True)


def cmd_frames(args: argparse.Namespace) -> None:
    os.makedirs(args.out, exist_ok=True)
    if args.t0 is not None or args.t1 is not None:
        t0 = 0.0 if args.t0 is None else args.t0
        t1 = CLIP_DURATION if args.t1 is None else args.t1
        f0 = int(round(t0 * FPS))
        f1 = int(round(t1 * FPS))
    elif args.f0 is not None and args.f1 is not None:
        f0, f1 = args.f0, args.f1
    else:
        raise SystemExit("frames: specify <f0> <f1> or --t0 <sec> --t1 <sec>")

    state = build_scene(
        samples=args.samples,
        scale=args.scale,
        gpu_mode=args.gpu,
        motion_blur=not args.no_motion_blur,
    )
    step = max(1, args.step)
    worker = args.worker
    workers = max(1, args.workers)

    total = 0
    t_start = time.time()
    for f in range(f0 + worker * step, f1, step * workers):
        out_path = os.path.join(args.out, f"{f:05d}.png")
        if args.resume and os.path.exists(out_path):
            continue
        dt = _render_frame(state, f, out_path, motion_blur=not args.no_motion_blur)
        total += 1
        print(f"frame {f:05d} (t={f / FPS:.2f}s): {dt:.2f}s", flush=True)

    elapsed = time.time() - t_start
    avg = elapsed / max(total, 1)
    print(f"Rendered {total} frames in {elapsed:.1f}s ({avg:.2f}s/frame) -> {args.out}", flush=True)


def cmd_preview(args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp_dir = os.path.join(RENDERS_DIR, "_preview_frames")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    f0 = int(round(args.t0 * FPS))
    f1 = int(round(args.t1 * FPS))
    step = max(1, args.step)

    state = build_scene(
        samples=args.samples,
        scale=args.scale,
        gpu_mode=args.gpu,
        motion_blur=not args.no_motion_blur,
    )

    frames_list = list(range(f0, f1, step))
    t_start = time.time()
    for idx, f in enumerate(frames_list):
        out_path = os.path.join(tmp_dir, f"{idx:05d}.png")
        dt = _render_frame(state, f, out_path, motion_blur=not args.no_motion_blur)
        if idx % 10 == 0 or idx == len(frames_list) - 1:
            print(f"preview {idx + 1}/{len(frames_list)} (f={f:04d}, t={f / FPS:.2f}s): {dt:.2f}s", flush=True)

    in_fps = FPS / float(step)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-framerate", f"{in_fps:.6f}",
        "-i", os.path.join(tmp_dir, "%05d.png"),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-r", str(FPS),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-movflags", "+faststart",
        args.out,
    ]
    subprocess.run(ffmpeg_cmd, check=True)
    if not args.keep_frames:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Preview clip ({len(frames_list)} rendered frames, {time.time() - t_start:.1f}s) -> {args.out}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="London 2300 headless Cycles renderer")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser, default_samples: int, default_scale: int):
        sp.add_argument("--samples", type=int, default=_env_int("SAMPLES", default_samples))
        sp.add_argument("--scale", type=int, default=_env_int("SCALE", default_scale))
        sp.add_argument("--gpu", default=_env_str("GPU", "AUTO"), help="AUTO|OPTIX|CUDA|METAL|CPU")
        sp.add_argument("--no-motion-blur", action="store_true")

    sp_still = sub.add_parser("still", help="Render one or more stills at chosen moments")
    sp_still.add_argument("times", nargs="*", help="Timestamps in seconds or preset names (bank_of_england, royal_exchange, mansion_house, poultry, midland_bank_poultry, royal_exchange_detail)")
    sp_still.add_argument("--presets", action="store_true", help="Render all 4 key trajectory preset stills")
    sp_still.add_argument("--extras", action="store_true", help="Render extra architectural detail stills (Midland Bank/Poultry & Royal Exchange closeup)")
    sp_still.add_argument("--out", default=RENDERS_DIR)
    add_common(sp_still, default_samples=48, default_scale=75)
    sp_still.set_defaults(func=cmd_still)

    sp_frames = sub.add_parser("frames", help="Render a headless frame range (PNG sequence)")
    sp_frames.add_argument("f0", nargs="?", type=int)
    sp_frames.add_argument("f1", nargs="?", type=int)
    sp_frames.add_argument("--t0", type=float, default=None)
    sp_frames.add_argument("--t1", type=float, default=None)
    sp_frames.add_argument("--step", type=int, default=_env_int("STEP", 1))
    sp_frames.add_argument("--worker", type=int, default=_env_int("WORKER", 0))
    sp_frames.add_argument("--workers", type=int, default=_env_int("WORKERS", 1))
    sp_frames.add_argument("--resume", action="store_true", help="Skip already-rendered PNG frames")
    sp_frames.add_argument("--out", default=os.path.join(FRAMES_DIR, "cut1"))
    add_common(sp_frames, default_samples=96, default_scale=100)
    sp_frames.set_defaults(func=cmd_frames)

    sp_prev = sub.add_parser("preview", help="Render a low-res local preview clip as H.264 MP4")
    sp_prev.add_argument("--t0", type=float, default=0.0)
    sp_prev.add_argument("--t1", type=float, default=CLIP_DURATION)
    sp_prev.add_argument("--step", type=int, default=_env_int("STEP", 3))
    sp_prev.add_argument("--out", default=os.path.join(RENDERS_DIR, "preview_chunk1.mp4"))
    sp_prev.add_argument("--keep-frames", action="store_true")
    add_common(sp_prev, default_samples=12, default_scale=35)
    sp_prev.set_defaults(func=cmd_preview)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
