#!/usr/bin/env python3
"""Render entry point for London 2300.

Supports:
  1. Key stills or arbitrary timestamps (local or remote):
       .venv/bin/python render.py still --presets --samples 48 --scale 75
       .venv/bin/python render.py still 1.2 6.4 25.2 --samples 64 --scale 100
  2. Low-res local preview clip with true image-measured lagging auto-exposure & camera post:
       .venv/bin/python render.py preview --step 3 --samples 6 --scale 30 --out renders/preview_chunk4.mp4
  3. Full-quality headless frame ranges (designed for Runpod NVIDIA OptiX/CUDA or multi-worker):
       .venv/bin/python render.py frames 0 840 --samples 96 --scale 100 --gpu AUTO
       .venv/bin/python render.py frames --t0 0 --t1 28 --gpu OPTIX --out frames/cut1

Environment variable overrides (compatible with pipeline3d conventions):
  GPU (AUTO|OPTIX|CUDA|METAL|CPU|1), SAMPLES, SCALE, STEP, WORKER, WORKERS.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time

import bpy

from london2300.air_traffic import animate_air_traffic
from london2300.build import build_scene
from london2300.camera import (
    EXTRA_VIEWS_BY_CLIP,
    KEY_MOMENTS_BY_CLIP,
    _angles_to_axes_np,
    pose_camera_at_frame,
    pose_camera_static,
)
from london2300.config import CLIP_DURATIONS, DEFAULT_CLIP, FPS, FRAMES_DIR, RENDERS_DIR
from london2300.crowd import animate_street_life
from london2300.postprocess import (
    DEFAULT_POST_CONFIG,
    _measure_scene_awb_target,
    _measure_scene_ev_target,
    compute_lagged_ae_sequence,
    compute_lagged_awb_sequence,
    compute_shutter_sec,
    compute_trajectory_ae_ev,
    compute_trajectory_awb_gains,
    load_exr_via_bpy,
    process_hdr_frame,
    save_rgb_png,
)
from london2300.streets import animate_walbrook
from london2300.vertical_city import animate_vertical_city
from london2300.video_post import encode_sequence_with_device_post
from london2300.wildlife import animate_wildlife


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    return int(val) if val is not None and val != "" else default


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    return val if val is not None and val != "" else default


def _set_output_format(scene: bpy.types.Scene, use_exr: bool) -> None:
    if use_exr:
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.exr_codec = "ZIP"
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"


def _render_raw_frame(
    state,
    frame: int,
    filepath: str,
    motion_blur: bool = True,
    shutter_sec: float | None = None,
) -> float:
    t_sec = frame / float(FPS)
    if motion_blur:
        if shutter_sec is None:
            ae_ev = compute_trajectory_ae_ev(t_sec, clip=state.clip)
            shutter_sec = compute_shutter_sec(ae_ev)
        state.scene.render.motion_blur_shutter = float(shutter_sec * FPS)
    animate_street_life(state.street_life, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_vertical_city(state.vertical_city, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_air_traffic(state.air_traffic, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_wildlife(state.wildlife, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_walbrook(state.materials, t_sec)
    pose_camera_at_frame(state.scene, state.camera, state.trajectory, frame, fps=FPS, keyframe_motion_blur=motion_blur)
    state.scene.render.filepath = filepath
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t0


def _render_frame_with_post(
    state,
    frame: int,
    out_png_path: str,
    motion_blur: bool = True,
    apply_post: bool = True,
    keep_exr: bool = False,
) -> tuple[float, float]:
    """Render `frame` with exposure-driven short shutter and apply the head-cam optical/ISP pipeline.
    100% deterministic per frame for distributed multi-worker Runpod rendering.
    Returns `(render_sec, post_sec)`."""
    t_sec = frame / float(FPS)
    ae_ev = compute_trajectory_ae_ev(t_sec, clip=state.clip)
    shutter_sec = compute_shutter_sec(ae_ev)

    if not apply_post:
        _set_output_format(state.scene, use_exr=False)
        return _render_raw_frame(state, frame, out_png_path, motion_blur=motion_blur, shutter_sec=shutter_sec), 0.0

    _set_output_format(state.scene, use_exr=True)
    exr_path = os.path.splitext(out_png_path)[0] + ".exr"
    dt_ren = _render_raw_frame(state, frame, exr_path, motion_blur=motion_blur, shutter_sec=shutter_sec)

    t_p0 = time.time()
    hdr = load_exr_via_bpy(exr_path)
    awb_gains = compute_trajectory_awb_gains(t_sec, clip=state.clip)
    rs_deltas = (
        state.trajectory.rolling_shutter_deltas(t_sec, hdr.shape[0], DEFAULT_POST_CONFIG.rolling_shutter_sec)
        if motion_blur
        else None
    )
    cam_axes = state.trajectory.camera_axes(t_sec)
    rgb_u8 = process_hdr_frame(
        hdr,
        frame_seed=frame,
        ae_ev_offset=ae_ev,
        awb_gains=awb_gains,
        rolling_shutter_deltas=rs_deltas,
        camera_axes=cam_axes,
        cfg=DEFAULT_POST_CONFIG,
    )
    save_rgb_png(rgb_u8, out_png_path)
    if not keep_exr and os.path.exists(exr_path):
        os.remove(exr_path)
    dt_post = time.time() - t_p0
    return dt_ren, dt_post


def cmd_still(args: argparse.Namespace) -> None:
    clip = args.clip.upper()
    key_moments = KEY_MOMENTS_BY_CLIP[clip]
    extra_views = EXTRA_VIEWS_BY_CLIP[clip]
    prefix = "still_" if clip == "A" else f"still_clip{clip}_"

    os.makedirs(args.out, exist_ok=True)
    targets: list[tuple[str, float | tuple]] = []
    if args.presets:
        for name, sec in key_moments.items():
            targets.append((f"{prefix}{name}.png", sec))
    if args.extras:
        for name, spec in extra_views.items():
            targets.append((f"{prefix}{name}.png", spec))
    for item in args.times:
        if item in key_moments:
            targets.append((f"{prefix}{item}.png", key_moments[item]))
        elif item in extra_views:
            targets.append((f"{prefix}{item}.png", extra_views[item]))
        else:
            sec = float(item)
            targets.append((f"{prefix}t{sec:05.2f}s.png", sec))
    if not targets:
        raise SystemExit(
            f"still (clip {clip}): pass --presets, --extras, or timestamps/names "
            f"({list(key_moments)} / {list(extra_views)})"
        )

    state = build_scene(
        samples=args.samples,
        scale=args.scale,
        gpu_mode=args.gpu,
        motion_blur=not args.no_motion_blur,
        clip=clip,
    )
    apply_post = not args.no_post

    for idx, (filename, target) in enumerate(targets):
        out_path = os.path.join(args.out, filename)
        if isinstance(target, tuple):
            animate_street_life(state.street_life, state.scene, int(round(12.0 * FPS)), fps=FPS, motion_blur=False)
            animate_vertical_city(state.vertical_city, state.scene, int(round(12.0 * FPS)), fps=FPS, motion_blur=False)
            animate_air_traffic(state.air_traffic, state.scene, int(round(12.0 * FPS)), fps=FPS, motion_blur=False)
            animate_wildlife(state.wildlife, state.scene, int(round(12.0 * FPS)), fps=FPS, motion_blur=False)
            animate_walbrook(state.materials, 12.0)
            pose_camera_static(state.scene, state.camera, *target)
            if apply_post:
                _set_output_format(state.scene, use_exr=True)
                exr_path = os.path.splitext(out_path)[0] + ".exr"
                state.scene.render.filepath = exr_path
                t0 = time.time()
                bpy.ops.render.render(write_still=True)
                dt_ren = time.time() - t0
                tp0 = time.time()
                hdr = load_exr_via_bpy(exr_path)
                ae_ev = _measure_scene_ev_target(hdr, DEFAULT_POST_CONFIG.base_ev)
                awb_gains = _measure_scene_awb_target(hdr)
                import math as _math
                cam_axes = _angles_to_axes_np(_math.radians(target[3]), _math.radians(target[4]), 0.0)
                rgb_u8 = process_hdr_frame(
                    hdr,
                    frame_seed=1000 + idx,
                    ae_ev_offset=ae_ev,
                    awb_gains=awb_gains,
                    rolling_shutter_deltas=None,
                    camera_axes=cam_axes,
                    cfg=DEFAULT_POST_CONFIG,
                )
                save_rgb_png(rgb_u8, out_path)
                if not args.keep_exr and os.path.exists(exr_path):
                    os.remove(exr_path)
                dt_post = time.time() - tp0
                print(
                    f"still {filename} (clip {clip}, static view, AE={ae_ev:+.2f}EV): {dt_ren:.1f}s render + {dt_post:.2f}s post -> {out_path}",
                    flush=True,
                )
            else:
                _set_output_format(state.scene, use_exr=False)
                state.scene.render.filepath = out_path
                t0 = time.time()
                bpy.ops.render.render(write_still=True)
                print(f"still {filename} (clip {clip}, static view, raw): {time.time() - t0:.1f}s -> {out_path}", flush=True)
        else:
            frame = int(round(target * FPS))
            dt_ren, dt_post = _render_frame_with_post(
                state,
                frame,
                out_path,
                motion_blur=not args.no_motion_blur,
                apply_post=apply_post,
                keep_exr=args.keep_exr,
            )
            ae_ev = compute_trajectory_ae_ev(target, clip=clip) if apply_post else 0.0
            shutter_inv = int(round(1.0 / compute_shutter_sec(ae_ev)))
            print(
                f"still {filename} (clip {clip}, t={target:.2f}s, f={frame}, AE={ae_ev:+.2f}EV, 1/{shutter_inv}s): "
                f"{dt_ren:.1f}s render + {dt_post:.2f}s post -> {out_path}",
                flush=True,
            )


def cmd_frames(args: argparse.Namespace) -> None:
    clip = args.clip.upper()
    clip_dur = CLIP_DURATIONS[clip]
    out_dir = args.out or os.path.join(FRAMES_DIR, "cut1" if clip == "A" else f"clip{clip}")
    os.makedirs(out_dir, exist_ok=True)
    if args.t0 is not None or args.t1 is not None:
        t0 = 0.0 if args.t0 is None else args.t0
        t1 = clip_dur if args.t1 is None else args.t1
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
        clip=clip,
    )
    step = max(1, args.step)
    worker = args.worker
    workers = max(1, args.workers)
    apply_post = not args.no_post

    total = 0
    t_start = time.time()
    for f in range(f0 + worker * step, f1, step * workers):
        out_path = os.path.join(out_dir, f"{f:05d}.png")
        if args.resume and os.path.exists(out_path):
            continue
        dt_ren, dt_post = _render_frame_with_post(
            state,
            f,
            out_path,
            motion_blur=not args.no_motion_blur,
            apply_post=apply_post,
            keep_exr=args.keep_exr,
        )
        total += 1
        print(f"clip {clip} frame {f:05d} (t={f / FPS:.2f}s): {dt_ren:.2f}s render + {dt_post:.2f}s post", flush=True)

    elapsed = time.time() - t_start
    avg = elapsed / max(total, 1)
    print(f"Rendered {total} frames (clip {clip}) in {elapsed:.1f}s ({avg:.2f}s/frame) -> {out_dir}", flush=True)


def cmd_preview(args: argparse.Namespace) -> None:
    clip = args.clip.upper()
    clip_dur = CLIP_DURATIONS[clip]
    out_mp4 = args.out or os.path.join(RENDERS_DIR, f"preview_clip{clip}.mp4")
    t1 = clip_dur if args.t1 is None else args.t1

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    tmp_dir = os.path.join(RENDERS_DIR, f"_preview_frames_{clip}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    f0 = int(round(args.t0 * FPS))
    f1 = int(round(t1 * FPS))
    step = max(1, args.step)
    apply_post = not args.no_post

    state = build_scene(
        samples=args.samples,
        scale=args.scale,
        gpu_mode=args.gpu,
        motion_blur=not args.no_motion_blur,
        clip=clip,
    )

    frames_list = list(range(f0, f1, step))
    t_start = time.time()

    if apply_post:
        _set_output_format(state.scene, use_exr=True)
        ev_targets: list[float] = []
        awb_targets: list[tuple[float, float, float]] = []
        exr_paths: list[str] = []
        for idx, f in enumerate(frames_list):
            exr_path = os.path.join(tmp_dir, f"{idx:05d}.exr")
            dt = _render_raw_frame(state, f, exr_path, motion_blur=not args.no_motion_blur)
            hdr = load_exr_via_bpy(exr_path)
            ev_targets.append(_measure_scene_ev_target(hdr, DEFAULT_POST_CONFIG.base_ev))
            awb_targets.append(_measure_scene_awb_target(hdr))
            exr_paths.append(exr_path)
            if idx % 20 == 0 or idx == len(frames_list) - 1:
                sh_inv = int(round(1.0 / compute_shutter_sec(compute_trajectory_ae_ev(f / float(FPS), clip=clip))))
                print(
                    f"preview clip {clip} render {idx + 1}/{len(frames_list)} (f={f:04d}, t={f / FPS:.2f}s, 1/{sh_inv}s): "
                    f"{dt:.2f}s, target_AE={ev_targets[-1]:+.2f}EV",
                    flush=True,
                )

        dt_step = step / float(FPS)
        ev_lagged = compute_lagged_ae_sequence(ev_targets, dt=dt_step, wn=3.0, zeta=0.60)
        awb_lagged = compute_lagged_awb_sequence(awb_targets, dt=dt_step, tau_sec=2.0)
        t_post0 = time.time()
        use_mb = not args.no_motion_blur
        for idx, (f, exr_path, ae_ev, awb_g) in enumerate(zip(frames_list, exr_paths, ev_lagged, awb_lagged)):
            t_sec = f / float(FPS)
            hdr = load_exr_via_bpy(exr_path)
            rs_deltas = (
                state.trajectory.rolling_shutter_deltas(t_sec, hdr.shape[0], DEFAULT_POST_CONFIG.rolling_shutter_sec)
                if use_mb
                else None
            )
            cam_axes = state.trajectory.camera_axes(t_sec)
            rgb_u8 = process_hdr_frame(
                hdr,
                frame_seed=f,
                ae_ev_offset=ae_ev,
                awb_gains=awb_g,
                rolling_shutter_deltas=rs_deltas,
                camera_axes=cam_axes,
                cfg=DEFAULT_POST_CONFIG,
            )
            save_rgb_png(rgb_u8, os.path.join(tmp_dir, f"{idx:05d}.png"))
            os.remove(exr_path)
        print(
            f"Camera post-processed {len(frames_list)} preview frames (clip {clip}) in {time.time() - t_post0:.1f}s "
            f"(AE range {min(ev_lagged):+.2f}..{max(ev_lagged):+.2f} EV, "
            f"AWB R {min(a[0] for a in awb_lagged):.3f}..{max(a[0] for a in awb_lagged):.3f})",
            flush=True,
        )
        # Emit compact 1.5 s AE/AWB calibration profile for matching distributed trajectory curves
        stride = max(1, int(round(1.5 / max(dt_step, 1e-3))))
        cal_pts = [
            f"({frames_list[i] / FPS:.1f}s:EV={ev_targets[i]:+.2f},R={awb_targets[i][0]:.3f},B={awb_targets[i][2]:.3f})"
            for i in range(0, len(frames_list), stride)
        ]
        print(f"AE/AWB profile clip {clip}: " + " ".join(cal_pts), flush=True)
    else:
        _set_output_format(state.scene, use_exr=False)
        for idx, f in enumerate(frames_list):
            out_path = os.path.join(tmp_dir, f"{idx:05d}.png")
            dt = _render_raw_frame(state, f, out_path, motion_blur=not args.no_motion_blur)
            if idx % 20 == 0 or idx == len(frames_list) - 1:
                print(f"preview clip {clip} {idx + 1}/{len(frames_list)} (f={f:04d}, t={f / FPS:.2f}s): {dt:.2f}s", flush=True)

    in_fps = FPS / float(step)
    if apply_post:
        encode_sequence_with_device_post(
            clip_specs=[(clip, tmp_dir)],
            out_mp4=out_mp4,
            in_fps=in_fps,
            out_fps=FPS,
            bitrate_1080p_mbps=args.bitrate,
            gop=30,
            codec=args.codec,
            temporal_nr_strength=0.28,
            enable_glitches=not args.no_glitches,
            check_gaps=False,
        )
    else:
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-framerate", f"{in_fps:.6f}",
            "-i", os.path.join(tmp_dir, "%05d.png"),
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-r", str(FPS),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "21",
            "-movflags", "+faststart",
            out_mp4,
        ]
        subprocess.run(ffmpeg_cmd, check=True)
    if not args.keep_frames:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Preview clip {clip} ({len(frames_list)} rendered frames, {time.time() - t_start:.1f}s) -> {out_mp4}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="London 2300 headless Cycles renderer + head-cam post pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser, default_samples: int, default_scale: int):
        sp.add_argument("--clip", default=_env_str("CLIP", DEFAULT_CLIP), choices=["A", "B", "C", "a", "b", "c"], help="Walk clip: A (Bank/Poultry), B (Cheapside/St Mary-le-Bow), C (St Paul's)")
        sp.add_argument("--samples", type=int, default=_env_int("SAMPLES", default_samples))
        sp.add_argument("--scale", type=int, default=_env_int("SCALE", default_scale))
        sp.add_argument("--gpu", default=_env_str("GPU", "AUTO"), help="AUTO|OPTIX|CUDA|METAL|CPU")
        sp.add_argument("--no-motion-blur", action="store_true")
        sp.add_argument("--no-post", action="store_true", help="Skip head-cam optical/sensor post-processing")
        sp.add_argument("--keep-exr", action="store_true", help="Keep intermediate linear float32 EXR files")

    sp_still = sub.add_parser("still", help="Render one or more stills at chosen moments")
    sp_still.add_argument("times", nargs="*", help="Timestamps in seconds or preset/extra names")
    sp_still.add_argument("--presets", action="store_true", help="Render all key trajectory preset stills for the clip")
    sp_still.add_argument("--extras", action="store_true", help="Render extra architectural & street detail stills for the clip")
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
    sp_frames.add_argument("--out", default=None)
    add_common(sp_frames, default_samples=96, default_scale=100)
    sp_frames.set_defaults(func=cmd_frames)

    sp_prev = sub.add_parser("preview", help="Render a low-res local preview clip through the full device pipeline")
    sp_prev.add_argument("--t0", type=float, default=0.0)
    sp_prev.add_argument("--t1", type=float, default=None)
    sp_prev.add_argument("--step", type=int, default=_env_int("STEP", 2))
    sp_prev.add_argument("--out", default=None)
    sp_prev.add_argument("--keep-frames", action="store_true")
    sp_prev.add_argument("--bitrate", type=float, default=12.0, help="Equivalent 1080p device bitrate in Mbps (default 12)")
    sp_prev.add_argument("--codec", default="h264", choices=["h264", "hevc"])
    sp_prev.add_argument("--no-glitches", action="store_true")
    add_common(sp_prev, default_samples=6, default_scale=30)
    sp_prev.set_defaults(func=cmd_preview)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
