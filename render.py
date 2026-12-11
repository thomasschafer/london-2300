#!/usr/bin/env python3
"""Render entry point for London 2300.

Supports:
  1. Key stills or arbitrary timestamps (local or remote):
       .venv/bin/python render.py still --presets --samples 48 --scale 75
       .venv/bin/python render.py still 1.2 6.4 25.2 --samples 64 --scale 100
  2. Low-res local preview clip at 30 fps through the whole device pipeline (also stores the clip's exposure
     metering, see london2300/auto_exposure.py):
       .venv/bin/python render.py preview --clip B --samples 6 --scale 30 --out renders/previews/clipB.mp4
  3. Exposure metering only (tiny, fast), needed by `frames` whenever the camera trajectory changes:
       .venv/bin/python render.py meter --clip B
  4. Full-quality headless frame ranges (designed for Runpod NVIDIA OptiX/CUDA or multi-worker):
       .venv/bin/python render.py frames 0 840 --samples 96 --scale 100 --gpu AUTO
       .venv/bin/python render.py frames --t0 0 --t1 28 --gpu OPTIX --out frames/cut1

Environment variable overrides (compatible with pipeline3d conventions):
  GPU (AUTO|OPTIX|CUDA|METAL|CPU|1), SAMPLES, SCALE, STEP, WORKER, WORKERS.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from types import SimpleNamespace

import bpy

from london2300.air_traffic import animate_air_traffic
from london2300.build import build_scene
from london2300.auto_exposure import (
    DeviceState,
    MeteringMissing,
    load_device_states,
    meter_frame,
    replay_3a,
    save_metering,
    shutter_for_ev,
)
from london2300.camera import (
    EXTRA_VIEWS_BY_CLIP,
    KEY_MOMENTS_BY_CLIP,
    _angles_to_axes_np,
    build_walking_trajectory,
    pose_camera_at_frame,
    pose_camera_static,
)
from london2300.config import CLIP_DURATIONS, DEFAULT_CLIP, FPS, FRAMES_DIR, RENDERS_DIR
from london2300.crowd import animate_street_life
from london2300.postprocess import (
    DEFAULT_POST_CONFIG,
    load_exr_rgb_alpha,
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
        # RGBA: the alpha is the render's geometry coverage, which the camera post uses as its sky mask
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "32"
        scene.render.image_settings.exr_codec = "ZIP"
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"


# Exposure state used to render a frame when no metering exists yet (the first frame of a fresh preview)
_FALLBACK_STATE = DeviceState(ae_ev=0.4, awb_gains=(1.0, 1.0, 1.0), black=0.0)


def _clip_frame_count(clip: str) -> int:
    """Frames in a clip: 0 .. duration * FPS - 1 (a 28 s clip is frames 0-839)."""
    return int(round(CLIP_DURATIONS[clip] * FPS))


def _stored_device_states(state) -> list[DeviceState]:
    """The clip's per-frame 3A state from its stored metering (cached on the scene state)."""
    cached = getattr(state, "_device_states", None)
    if cached is None:
        cached = load_device_states(state.clip, state.trajectory.fingerprint(), _clip_frame_count(state.clip))
        state._device_states = cached
    return cached


def _render_raw_frame(
    state,
    frame: int,
    filepath: str,
    motion_blur: bool,
    shutter_sec: float,
) -> float:
    t_sec = frame / float(FPS)
    if motion_blur:
        state.scene.render.motion_blur_shutter = float(shutter_sec * FPS)
    animate_street_life(state.street_life, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_vertical_city(state.vertical_city, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_air_traffic(state.air_traffic, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_wildlife(state.wildlife, state.scene, frame, fps=FPS, motion_blur=motion_blur)
    animate_walbrook(state.materials, t_sec)
    pose_camera_at_frame(state.scene, state.camera, state.trajectory, frame, fps=FPS, shutter_sec=shutter_sec)
    state.scene.render.filepath = filepath
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t0


def _post_frame(state, frame: int, hdr, dev: DeviceState, motion_blur: bool, alpha=None):
    t_sec = frame / float(FPS)
    rs_deltas = (
        state.trajectory.rolling_shutter_deltas(t_sec, hdr.shape[0], DEFAULT_POST_CONFIG.rolling_shutter_sec)
        if motion_blur
        else None
    )
    return process_hdr_frame(
        hdr,
        frame_seed=frame,
        ae_ev_offset=dev.ae_ev,
        awb_gains=dev.awb_gains,
        black=dev.black,
        rolling_shutter_deltas=rs_deltas,
        camera_axes=state.trajectory.camera_axes(t_sec),
        cfg=DEFAULT_POST_CONFIG,
        alpha=alpha,
    )


def _render_frame_with_post(
    state,
    frame: int,
    out_png_path: str,
    dev: DeviceState,
    motion_blur: bool = True,
    apply_post: bool = True,
    keep_exr: bool = False,
) -> tuple[float, float]:
    """Render `frame` with the device's exposure time and apply the head-cam optical/ISP pipeline.
    Deterministic per frame for distributed rendering. Returns `(render_sec, post_sec)`."""
    shutter_sec = shutter_for_ev(dev.ae_ev)
    if not apply_post:
        _set_output_format(state.scene, use_exr=False)
        return _render_raw_frame(state, frame, out_png_path, motion_blur, shutter_sec), 0.0

    _set_output_format(state.scene, use_exr=True)
    exr_path = os.path.splitext(out_png_path)[0] + ".exr"
    dt_ren = _render_raw_frame(state, frame, exr_path, motion_blur, shutter_sec)

    t_p0 = time.time()
    hdr, alpha = load_exr_rgb_alpha(exr_path)
    save_rgb_png(_post_frame(state, frame, hdr, dev, motion_blur, alpha), out_png_path)
    if not keep_exr and os.path.exists(exr_path):
        os.remove(exr_path)
    return dt_ren, time.time() - t_p0


def _still_device_state(state, frame: int, out_path: str, args: argparse.Namespace) -> DeviceState:
    """3A state for a still on the walk: from the clip's stored metering, or, if there is none for this
    trajectory, metered from a quick unblurred render of this frame alone (no lag, so only for looks)."""
    try:
        return _stored_device_states(state)[frame]
    except MeteringMissing as exc:
        print(f"WARNING: {exc}. Metering this still on its own.", flush=True)
    _set_output_format(state.scene, use_exr=True)
    probe = os.path.splitext(out_path)[0] + "_meter.exr"
    rd, cy = state.scene.render, state.scene.cycles
    saved = (rd.use_motion_blur, rd.resolution_percentage, cy.samples)
    rd.use_motion_blur, rd.resolution_percentage, cy.samples = False, 25, 4
    _render_raw_frame(state, frame, probe, False, shutter_for_ev(_FALLBACK_STATE.ae_ev))
    rd.use_motion_blur, rd.resolution_percentage, cy.samples = saved
    m = meter_frame(load_exr_via_bpy(probe))
    os.remove(probe)
    norm = 0.2126 * m["awb_r"] + 0.7152 + 0.0722 * m["awb_b"]
    return DeviceState(ae_ev=m["ev"], awb_gains=(m["awb_r"] / norm, 1.0 / norm, m["awb_b"] / norm), black=m["black"])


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
                hdr, alpha = load_exr_rgb_alpha(exr_path)
                m = meter_frame(hdr)
                ae_ev = m["ev"]
                cam_axes = _angles_to_axes_np(math.radians(target[3]), math.radians(target[4]), 0.0)
                rgb_u8 = process_hdr_frame(
                    hdr,
                    frame_seed=1000 + idx,
                    ae_ev_offset=ae_ev,
                    awb_gains=(m["awb_r"], 1.0, m["awb_b"]),
                    black=m["black"],
                    rolling_shutter_deltas=None,
                    camera_axes=cam_axes,
                    cfg=DEFAULT_POST_CONFIG,
                    alpha=alpha,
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
            dev = _still_device_state(state, frame, out_path, args)
            dt_ren, dt_post = _render_frame_with_post(
                state,
                frame,
                out_path,
                dev,
                motion_blur=not args.no_motion_blur,
                apply_post=apply_post,
                keep_exr=args.keep_exr,
            )
            ae_ev = dev.ae_ev
            shutter_inv = int(round(1.0 / shutter_for_ev(ae_ev)))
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
    try:
        dev_states = _stored_device_states(state)
    except MeteringMissing as exc:
        raise SystemExit(f"frames: {exc}") from exc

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
            dev_states[f],
            motion_blur=not args.no_motion_blur,
            apply_post=apply_post,
            keep_exr=args.keep_exr,
        )
        total += 1
        print(f"clip {clip} frame {f:05d} (t={f / FPS:.2f}s): {dt_ren:.2f}s render + {dt_post:.2f}s post", flush=True)

    elapsed = time.time() - t_start
    avg = elapsed / max(total, 1)
    print(f"Rendered {total} frames (clip {clip}) in {elapsed:.1f}s ({avg:.2f}s/frame) -> {out_dir}", flush=True)


def _render_metering_pass(state, frames_list: list[int], exr_dir: str, step: int, motion_blur: bool,
                          label: str) -> list[dict[str, float]]:
    """Render `frames_list` to EXRs in `exr_dir` and meter each. Each frame's exposure time comes from the 3A loop
    run online over the metering so far, as the device sets it from the frames it has just seen."""
    meter: list[dict[str, float]] = []
    for idx, f in enumerate(frames_list):
        if idx == 0:
            try:
                dev = _stored_device_states(state)[f]
            except MeteringMissing:
                dev = _FALLBACK_STATE
        else:
            dev = replay_3a(meter + [meter[-1]], FPS / float(step))[-1]
        exr_path = os.path.join(exr_dir, f"{idx:05d}.exr")
        dt = _render_raw_frame(state, f, exr_path, motion_blur, shutter_for_ev(dev.ae_ev))
        meter.append(meter_frame(load_exr_via_bpy(exr_path)))
        if idx % 30 == 0 or idx == len(frames_list) - 1:
            print(
                f"{label} clip {state.clip} {idx + 1}/{len(frames_list)} (f={f:04d}, t={f / FPS:.2f}s, "
                f"1/{1.0 / shutter_for_ev(dev.ae_ev):.0f}s, AE={dev.ae_ev:+.2f}EV): {dt:.2f}s, "
                f"metered {meter[-1]['ev']:+.2f}EV",
                flush=True,
            )
    return meter


def _maybe_store_metering(state, frames_list: list[int], meter: list[dict[str, float]], source: str) -> None:
    n_needed = _clip_frame_count(state.clip)
    if frames_list == list(range(n_needed)):
        path = save_metering(state.clip, state.trajectory.fingerprint(), meter, source)
        state._device_states = None
        print(f"Stored exposure metering for clip {state.clip} ({len(meter)} frames) -> {path}", flush=True)
    else:
        print("Partial or stepped run: clip exposure metering not stored", flush=True)


def cmd_meter(args: argparse.Namespace) -> None:
    """Render every frame of the clip tiny and unblurred, meter it, and store the clip's exposure metering."""
    clip = args.clip.upper()
    state = build_scene(samples=args.samples, scale=args.scale, gpu_mode=args.gpu, motion_blur=False, clip=clip)
    tmp_dir = os.path.join(RENDERS_DIR, f"_meter_{clip}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    _set_output_format(state.scene, use_exr=True)
    frames_list = list(range(_clip_frame_count(clip)))
    t0 = time.time()
    meter = _render_metering_pass(state, frames_list, tmp_dir, 1, False, "meter")
    res = f"{state.scene.render.resolution_x * args.scale // 100}x{state.scene.render.resolution_y * args.scale // 100}"
    _maybe_store_metering(state, frames_list, meter, f"meter {res} {args.samples} spp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Metered clip {clip}: {len(frames_list)} frames in {time.time() - t0:.1f}s", flush=True)


def cmd_preview(args: argparse.Namespace) -> None:
    clip = args.clip.upper()
    clip_dur = CLIP_DURATIONS[clip]
    out_mp4 = args.out or os.path.join(RENDERS_DIR, f"preview_clip{clip}.mp4")
    t1 = clip_dur if args.t1 is None else args.t1
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    tmp_dir = os.path.join(RENDERS_DIR, f"_preview_frames_{clip}")
    meter_json = os.path.join(tmp_dir, "meter.json")

    f0 = int(round(args.t0 * FPS))
    f1 = int(round(t1 * FPS))
    step = max(1, args.step)
    frames_list = list(range(f0, f1, step))
    use_mb = not args.no_motion_blur
    t_start = time.time()

    if args.post_only:
        # Post and encode only need the trajectory, not the scene
        state = SimpleNamespace(clip=clip, trajectory=build_walking_trajectory(clip=clip))
    else:
        state = build_scene(samples=args.samples, scale=args.scale, gpu_mode=args.gpu, motion_blur=use_mb, clip=clip)

    if args.no_post:
        if args.post_only:
            raise SystemExit("--post-only and --no-post contradict each other")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)
        _set_output_format(state.scene, use_exr=False)
        for idx, f in enumerate(frames_list):
            _render_raw_frame(state, f, os.path.join(tmp_dir, f"{idx:05d}.png"), use_mb, shutter_for_ev(0.4))
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-framerate", f"{FPS / float(step):.6f}",
            "-i", os.path.join(tmp_dir, "%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", out_mp4,
        ], check=True)
    else:
        if args.post_only:
            # Re-run the post and encode on the EXRs kept by an earlier `preview --keep-exr`
            with open(meter_json) as fh:
                saved = json.load(fh)
            if saved["frames_list"] != frames_list:
                raise SystemExit(f"--post-only: {tmp_dir} holds a different frame range")
            meter = saved["meter"]
            for p in os.listdir(tmp_dir):
                if p.endswith(".png"):
                    os.remove(os.path.join(tmp_dir, p))
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            os.makedirs(tmp_dir, exist_ok=True)
            _set_output_format(state.scene, use_exr=True)
            meter = _render_metering_pass(state, frames_list, tmp_dir, step, use_mb, "preview")
            with open(meter_json, "w") as fh:
                json.dump({"frames_list": frames_list, "meter": meter}, fh)
            res = (f"{state.scene.render.resolution_x * args.scale // 100}x"
                   f"{state.scene.render.resolution_y * args.scale // 100}")
            if step == 1:
                _maybe_store_metering(state, frames_list, meter, f"preview {res} {args.samples} spp")

        devs = replay_3a(meter, FPS / float(step))
        t_post0 = time.time()
        for idx, (f, dev) in enumerate(zip(frames_list, devs)):
            exr_path = os.path.join(tmp_dir, f"{idx:05d}.exr")
            hdr, alpha = load_exr_rgb_alpha(exr_path)
            save_rgb_png(_post_frame(state, f, hdr, dev, use_mb, alpha), os.path.join(tmp_dir, f"{idx:05d}.png"))
            if not args.keep_exr:
                os.remove(exr_path)
        evs = [d.ae_ev for d in devs]
        print(
            f"Camera post-processed {len(frames_list)} preview frames (clip {clip}) in {time.time() - t_post0:.1f}s "
            f"(AE {min(evs):+.2f}..{max(evs):+.2f} EV, shutter 1/{1.0 / shutter_for_ev(max(evs)):.0f}"
            f"..1/{1.0 / shutter_for_ev(min(evs)):.0f} s)",
            flush=True,
        )
        encode_sequence_with_device_post(
            clip_specs=[(clip, tmp_dir)],
            out_mp4=out_mp4,
            in_fps=FPS / float(step),
            bitrate_1080p_mbps=args.bitrate,
            temporal_nr_strength=0.28,
            check_gaps=False,
        )
    if not args.keep_frames and not args.keep_exr:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Preview clip {clip} ({len(frames_list)} frames, {time.time() - t_start:.1f}s) -> {out_mp4}", flush=True)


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
    sp_prev.add_argument(
        "--step", type=int, default=_env_int("STEP", 1),
        help="Render every Nth frame (default 1; anything else gives judder and doesn't store metering)",
    )
    sp_prev.add_argument("--out", default=None)
    sp_prev.add_argument("--keep-frames", action="store_true")
    sp_prev.add_argument("--post-only", action="store_true",
                         help="Re-run post and encode on EXRs kept by an earlier --keep-exr preview of the same range")
    sp_prev.add_argument("--bitrate", type=float, default=16.0, help="Equivalent 1080p device bitrate in Mbps")
    add_common(sp_prev, default_samples=6, default_scale=30)
    sp_prev.set_defaults(func=cmd_preview)

    sp_meter = sub.add_parser("meter", help="Store the clip's exposure metering from a tiny unblurred render")
    add_common(sp_meter, default_samples=4, default_scale=10)
    sp_meter.set_defaults(func=cmd_meter)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
