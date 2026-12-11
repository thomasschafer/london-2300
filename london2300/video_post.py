"""Whole-sequence head-cam finishing pass, run once over every clip's frames in order:
  1. Motion-aware temporal noise reduction (3-frame window, reset at each clip's jump cut).
  2. One encode, as the device's hardware encoder makes it: H.264 High, constant 16 Mbps at 1080p30 (scaled by
     area for previews), a keyframe every 30 frames, no B-frames, no scene-cut keyframes, no adaptive
     quantisation, psy tuning or macroblock-tree, BT.709 colour. The 720p phone copy is encoded from the same
     raw frames in the same pass, so nothing is ever encoded twice.
  3. The soundtrack (AAC 48 kHz stereo) is muxed in the same pass when `--audio` gives one.

Frames stream into ffmpeg's stdin as raw RGB, so no intermediate files are written, and independently rendered
frame ranges join seamlessly.

  .venv/bin/python -m london2300.video_post --clips A:frames/clipA B:frames/clipB C:frames/clipC \
      --out renders/final/london-2300.mp4 --phone-out renders/final/london-2300-720p.mp4 [--audio mix.wav]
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

BITRATE_1080P_MBPS = 16.0
GOP = 30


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


def _h264_args(mbps: float, gop: int) -> list[str]:
    """Encoder settings of a phone/action-cam hardware H.264 encoder: CBR, fixed GOP, P-frames only, no
    perceptual tuning (x264's AQ, psy-RD and macroblock-tree are software-encoder features)."""
    rate = f"{mbps:.3f}M"
    return [
        "-c:v", "libx264",
        "-profile:v", "high",
        "-preset", "medium",
        "-b:v", rate, "-minrate", rate, "-maxrate", rate, "-bufsize", f"{mbps:.3f}M",
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0",
        "-x264-params",
        f"nal-hrd=cbr:keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:aq-mode=0:psy=0:mbtree=0:"
        "rc-lookahead=0:weightp=0",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart",
    ]


def _mbps_for(w: int, h: int, mbps_1080p: float) -> float:
    """Bitrate for a frame size, scaled from the 1080p rate by area (slightly sublinear, as small frames carry
    relatively more header overhead) so previews show the same compression character."""
    return max(0.5, mbps_1080p * ((w * h) / float(1920 * 1080)) ** 0.85)


def encode_sequence_with_device_post(
    clip_specs: Sequence[tuple[str, str]],
    out_mp4: str,
    phone_mp4: str | None = None,
    in_fps: float = float(FPS),
    bitrate_1080p_mbps: float = BITRATE_1080P_MBPS,
    gop: int = GOP,
    temporal_nr_strength: float = 0.28,
    check_gaps: bool = True,
    audio_path: str | None = None,
) -> dict[str, float | int | str]:
    """Temporal NR over the whole sequence, then a single device-style encode (plus a 720p copy if
    `phone_mp4` is given, and the soundtrack if `audio_path` is given).

    `clip_specs` is an ordered list of `(clip_id, frames_dir)` pairs (e.g. `[("A", "frames/clipA"), ...]`).
    """
    clip_lists: list[tuple[str, list[str]]] = []
    for clip_id, fdir in clip_specs:
        paths = _list_sorted_pngs(fdir)
        if check_gaps:
            _check_contiguous(paths, fdir)
        clip_lists.append((clip_id.upper(), paths))
    if audio_path is not None and not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio track {audio_path} not found")

    first_arr = _load_frame_f32(clip_lists[0][1][0])
    h, w, _ = first_arr.shape
    main_mbps = _mbps_for(w, h, bitrate_1080p_mbps)

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    # RGB -> Y'CbCr with the BT.709 matrix into limited range (ffmpeg would otherwise use BT.601)
    tags = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    to_709 = f"scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p,{tags}"
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", f"{in_fps:.6f}", "-i", "pipe:0",
    ]
    if audio_path is not None:
        cmd += ["-i", audio_path]
    audio_args = ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-shortest"] \
        if audio_path is not None else []
    if phone_mp4 is not None:
        ph = 720 if h > 720 else h - (h % 2)
        pw = int(round(w * ph / h / 2.0)) * 2
        phone_mbps = _mbps_for(pw, ph, bitrate_1080p_mbps)
        cmd += [
            "-filter_complex",
            f"[0:v]split=2[a][b];[a]{to_709}[main];"
            f"[b]scale={pw}:{ph}:out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd,format=yuv420p,{tags}[phone]",
            "-map", "[main]", *_h264_args(main_mbps, gop), *audio_args, out_mp4,
            "-map", "[phone]", *_h264_args(phone_mbps, gop), *audio_args, phone_mp4,
        ]
    else:
        cmd += ["-vf", to_709, "-map", "0:v:0", *_h264_args(main_mbps, gop), *audio_args, out_mp4]

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = 0
    try:
        for _clip_id, paths in clip_lists:
            n = len(paths)
            # Sliding 3-frame window (prev, curr, next) within each clip so the cuts stay hard
            prev_f: np.ndarray | None = None
            curr_f: np.ndarray = _load_frame_f32(paths[0])
            next_f: np.ndarray | None = _load_frame_f32(paths[1]) if n > 1 else None
            for idx in range(n):
                if curr_f.shape != first_arr.shape:
                    raise ValueError(f"{paths[idx]} is {curr_f.shape}, expected {first_arr.shape}")
                nr_f = _temporal_nr_frame(prev_f, curr_f, next_f, strength=temporal_nr_strength)
                proc.stdin.write(np.clip(np.rint(nr_f), 0.0, 255.0).astype(np.uint8).tobytes())
                total_frames += 1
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
        f"Device video post: {total_frames} frames ({w}x{h}) -> {out_mp4} ({size_mb:.1f} MB, H.264 CBR "
        f"{main_mbps:.2f} Mbps, GOP {gop}, temporal_nr={temporal_nr_strength:.2f}, "
        f"audio={'yes' if audio_path else 'none'}, {elapsed:.1f}s)"
        + (f"; phone copy -> {phone_mp4}" if phone_mp4 else ""),
        flush=True,
    )
    return {
        "frames": total_frames,
        "width": w,
        "height": h,
        "bitrate_mbps": main_mbps,
        "elapsed_sec": elapsed,
        "out": out_mp4,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Whole-sequence head-cam temporal NR and single device-style encode")
    ap.add_argument(
        "--clips",
        nargs="+",
        required=True,
        help="Ordered clip specs as ID:DIR (e.g. A:frames/clipA B:frames/clipB C:frames/clipC)",
    )
    ap.add_argument("--out", required=True, help="Output MP4 path")
    ap.add_argument("--phone-out", default=None, help="Also write a 720p copy, encoded from the same frames")
    ap.add_argument("--audio", default=None, help="Soundtrack to mux as AAC 48 kHz stereo")
    ap.add_argument("--in-fps", type=float, default=float(FPS))
    ap.add_argument("--bitrate", type=float, default=BITRATE_1080P_MBPS, help="Constant bitrate in Mbps at 1080p")
    ap.add_argument("--gop", type=int, default=GOP, help="Keyframe interval (frames)")
    ap.add_argument("--temporal-nr", type=float, default=0.28, help="Temporal NR blend strength (0 disables)")
    ap.add_argument("--allow-gaps", action="store_true", help="Skip contiguous frame-number check")
    args = ap.parse_args()

    specs: list[tuple[str, str]] = []
    for item in args.clips:
        if ":" not in item:
            raise SystemExit(f"Clip spec '{item}' must be ID:DIR")
        cid, fdir = item.split(":", 1)
        specs.append((cid, fdir))

    encode_sequence_with_device_post(
        clip_specs=specs,
        out_mp4=args.out,
        phone_mp4=args.phone_out,
        in_fps=args.in_fps,
        bitrate_1080p_mbps=args.bitrate,
        gop=args.gop,
        temporal_nr_strength=args.temporal_nr,
        check_gaps=not args.allow_gaps,
        audio_path=args.audio,
    )


if __name__ == "__main__":
    main()
