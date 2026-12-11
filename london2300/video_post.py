"""Whole-sequence head-cam video finishing pass:
  1. Motion-aware temporal noise reduction (3-frame sliding window, zero clip-boundary bleed)
  2. Rare deterministic capture glitches (occasional dropped/duplicated frame like real head-cams)
  3. Device codec pass (H.264 or HEVC at ~12 Mbps @ 1080p, strict GOP 30, realistic macroblocking on
     foliage & setts in motion — bitrate scales automatically with resolution for previews).

Streams raw RGB24 frames directly into ffmpeg stdin so zero extra intermediate PNGs are written,
and joins independently rendered Runpod frame ranges seamlessly.

CLI usage (called by assemble.sh and render.py preview):
  .venv/bin/python -m london2300.video_post --clips A:frames/clipA B:frames/clipB C:frames/clipC --out renders/final/london-2300.mp4
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import time
from typing import Sequence

import numpy as np
from PIL import Image

from .config import FPS

# Rare deterministic capture glitch timestamps (seconds from clip start) — placed during casual walk
# moments rather than key architectural holds or climaxes (~1 dropped/duplicated frame per ~25-28 s clip).
GLITCH_TIMES_BY_CLIP: dict[str, list[float]] = {
    "A": [16.10],
    "B": [12.55],
    "C": [14.25],
}


def _list_sorted_pngs(frame_dir: str) -> list[str]:
    paths = sorted(glob.glob(os.path.join(frame_dir, "*.png")))
    if not paths:
        raise FileNotFoundError(f"No PNG frames found in {frame_dir}")
    return paths


def _check_contiguous(paths: list[str], frame_dir: str) -> None:
    """Verify numbered frame sequences have no missing frames (gaps)."""
    nums = []
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.isdigit():
            nums.append(int(stem))
    if len(nums) == len(paths) and len(nums) > 1:
        expected = nums[-1] - nums[0] + 1
        if expected != len(nums):
            raise ValueError(f"{frame_dir} has gaps: {len(nums)} frames from {nums[0]:05d} to {nums[-1]:05d}")


def _pad_even(arr: np.ndarray) -> np.ndarray:
    """Pad bottom/right by 1 px if height or width is odd (required for yuv420p)."""
    h, w, _ = arr.shape
    ph = h % 2
    pw = w % 2
    if ph or pw:
        arr = np.pad(arr, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return arr


def _load_frame_f32(path: str) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    return _pad_even(arr)


def _temporal_nr_frame(
    prev_f: np.ndarray | None,
    curr_f: np.ndarray,
    next_f: np.ndarray | None,
    strength: float = 0.28,
    diff_thresh: float = 13.5,
) -> np.ndarray:
    """Motion-aware 3-frame temporal NR: softly smears low-contrast static/slowly-moving texture
    (stone, foliage, shadows) while gating cleanly to 0 on fast motion/pans to avoid ghosting."""
    if strength <= 0.0 or (prev_f is None and next_f is None):
        return curr_f

    num = curr_f.copy()
    den = np.ones(curr_f.shape[:2], dtype=np.float32)
    inv_t2 = np.float32(1.0 / (diff_thresh * diff_thresh))

    if prev_f is not None:
        d_prev = np.mean(np.abs(curr_f - prev_f), axis=-1)
        w_p = np.float32(strength) * np.exp(-(d_prev * d_prev) * inv_t2)
        num += prev_f * w_p[:, :, None]
        den += w_p

    if next_f is not None:
        d_next = np.mean(np.abs(curr_f - next_f), axis=-1)
        w_n = np.float32(strength) * np.exp(-(d_next * d_next) * inv_t2)
        num += next_f * w_n[:, :, None]
        den += w_n

    return num / den[:, :, None]


def encode_sequence_with_device_post(
    clip_specs: Sequence[tuple[str, str]],
    out_mp4: str,
    in_fps: float = float(FPS),
    out_fps: int = FPS,
    bitrate_1080p_mbps: float = 12.0,
    gop: int = 30,
    codec: str = "h264",
    temporal_nr_strength: float = 0.28,
    enable_glitches: bool = True,
    check_gaps: bool = True,
) -> dict[str, float | int | str]:
    """Run whole-sequence temporal NR, rare capture glitches, and a device-realistic codec pass.

    `clip_specs` is an ordered list of `(clip_id, frames_dir)` pairs (e.g. `[("A", "frames/clipA"), ...]`).
    Returns encoding telemetry (frames, bitrate_mbps, glitches, elapsed_sec).
    """
    clip_lists: list[tuple[str, list[str]]] = []
    for clip_id, fdir in clip_specs:
        paths = _list_sorted_pngs(fdir)
        if check_gaps:
            _check_contiguous(paths, fdir)
        clip_lists.append((clip_id.upper(), paths))

    # Inspect resolution from first frame
    first_arr = _load_frame_f32(clip_lists[0][1][0])
    h, w, _ = first_arr.shape

    # Scale bitrate proportionally to pixel area (slightly sublinear for low-res codec header overhead)
    # so low-res previews exhibit the same macroblocking density as 12 Mbps at 1080p!
    area_ratio = (w * h) / float(1920 * 1080)
    eff_mbps = max(0.65, bitrate_1080p_mbps * (area_ratio ** 0.85))
    maxrate_mbps = eff_mbps * 1.28
    bufsize_mbps = eff_mbps * 1.50

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    if codec.lower() in ("hevc", "h265", "x265"):
        vcodec = "libx265"
        codec_args = [
            "-c:v", vcodec,
            "-preset", "medium",
            "-b:v", f"{eff_mbps:.2f}M",
            "-maxrate", f"{maxrate_mbps:.2f}M",
            "-bufsize", f"{bufsize_mbps:.2f}M",
            "-x265-params", f"keyint={gop}:min-keyint={gop}:scenecut=0",
            "-tag:v", "hvc1",
        ]
    else:
        vcodec = "libx264"
        codec_args = [
            "-c:v", vcodec,
            "-profile:v", "high",
            "-preset", "medium",
            "-b:v", f"{eff_mbps:.2f}M",
            "-maxrate", f"{maxrate_mbps:.2f}M",
            "-bufsize", f"{bufsize_mbps:.2f}M",
            "-g", str(gop),
            "-keyint_min", str(gop),
            "-sc_threshold", "0",
            "-bf", "1",
        ]

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-framerate", f"{in_fps:.6f}",
        "-i", "pipe:0",
        "-r", str(out_fps),
        *codec_args,
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_mp4,
    ]

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = 0
    total_glitches = 0
    try:
        for clip_id, paths in clip_lists:
            n = len(paths)
            glitch_indices: set[int] = set()
            if enable_glitches and n >= 12:
                for t_g in GLITCH_TIMES_BY_CLIP.get(clip_id, []):
                    idx_g = int(round(t_g * in_fps))
                    if 2 <= idx_g < n - 2:
                        glitch_indices.add(idx_g)

            # Sliding 3-frame window (prev, curr, next) within each clip so cuts stay crisp
            prev_f: np.ndarray | None = None
            curr_f: np.ndarray = _load_frame_f32(paths[0])
            next_f: np.ndarray | None = _load_frame_f32(paths[1]) if n > 1 else None
            last_written_u8: np.ndarray | None = None

            for idx in range(n):
                if idx in glitch_indices and last_written_u8 is not None:
                    # Rare capture glitch: dropped frame replaced by duplicating previous frame
                    out_u8 = last_written_u8
                    total_glitches += 1
                else:
                    nr_f = _temporal_nr_frame(prev_f, curr_f, next_f, strength=temporal_nr_strength)
                    out_u8 = np.clip(np.rint(nr_f), 0.0, 255.0).astype(np.uint8)
                    last_written_u8 = out_u8

                proc.stdin.write(out_u8.tobytes())
                total_frames += 1

                # Advance sliding window
                prev_f = curr_f
                curr_f = next_f if next_f is not None else curr_f
                next_f = _load_frame_f32(paths[idx + 2]) if (idx + 2) < n else None

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
    except Exception:
        proc.kill()
        proc.wait()
        raise

    elapsed = time.time() - t0
    size_mb = os.path.getsize(out_mp4) / (1024.0 * 1024.0)
    print(
        f"Device video post: {total_frames} frames ({w}x{h}) -> {out_mp4} "
        f"({size_mb:.1f} MB, {vcodec} @ {eff_mbps:.2f} Mbps, GOP {gop}, "
        f"temporal_nr={temporal_nr_strength:.2f}, glitches={total_glitches}, {elapsed:.1f}s)",
        flush=True,
    )
    return {
        "frames": total_frames,
        "width": w,
        "height": h,
        "bitrate_mbps": eff_mbps,
        "glitches": total_glitches,
        "elapsed_sec": elapsed,
        "out": out_mp4,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Whole-sequence head-cam temporal NR, glitches & device codec encode")
    ap.add_argument(
        "--clips",
        nargs="+",
        required=True,
        help="Ordered clip specs as ID:DIR (e.g. A:frames/clipA B:frames/clipB C:frames/clipC)",
    )
    ap.add_argument("--out", required=True, help="Output MP4 path")
    ap.add_argument("--in-fps", type=float, default=float(FPS))
    ap.add_argument("--out-fps", type=int, default=FPS)
    ap.add_argument("--bitrate", type=float, default=12.0, help="Target bitrate in Mbps at 1080p (default 12.0)")
    ap.add_argument("--gop", type=int, default=30, help="Keyint / GOP size (default 30)")
    ap.add_argument("--codec", default="h264", choices=["h264", "hevc"])
    ap.add_argument("--temporal-nr", type=float, default=0.28, help="Temporal NR blend strength (0 disables)")
    ap.add_argument("--no-glitches", action="store_true", help="Disable rare dropped/duplicated frame glitches")
    ap.add_argument("--allow-gaps", action="store_true", help="Skip contiguous frame-number check")
    args = ap.parse_args()

    specs: list[tuple[str, str]] = []
    for item in args.clips:
        if ":" in item:
            cid, fdir = item.split(":", 1)
        else:
            cid, fdir = "A", item
        specs.append((cid, fdir))

    encode_sequence_with_device_post(
        clip_specs=specs,
        out_mp4=args.out,
        in_fps=args.in_fps,
        out_fps=args.out_fps,
        bitrate_1080p_mbps=args.bitrate,
        gop=args.gop,
        codec=args.codec,
        temporal_nr_strength=args.temporal_nr,
        enable_glitches=not args.no_glitches,
        check_gaps=not args.allow_gaps,
    )


if __name__ == "__main__":
    main()
