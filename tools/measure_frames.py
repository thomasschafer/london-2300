"""Measure the device/ISP signature of delivered frames (judge_r2.md C9, C10 and B8).

For each PNG (or every Nth frame of an mp4) reports:
  - luma percentiles (0.5th, 1st, 50th, 99th) in 8-bit DN (Rec.709 Y');
  - mean HSV saturation, and median sky saturation (bright, bluish, smooth pixels in the upper half);
  - sharpening: median overshoot above the bright side and undershoot (dark rim) below the dark side of
    straight-ish edges with a step of 100+ DN;
  - residual noise: std of the high-passed luma (minus a sigma 6 px blur) in the flattest sky and shadow blocks,
    its spatial correlation (lag-1 autocorrelation), and chroma noise in the same sky blocks.

  .venv/bin/python tools/measure_frames.py renders/x/*.png
  .venv/bin/python tools/measure_frames.py renders/x/preview.mp4 --every 30
"""

from __future__ import annotations

import argparse
import subprocess

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, sobel, uniform_filter


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _hsv_sat(rgb: np.ndarray) -> np.ndarray:
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    return np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0.0)


def edge_overshoot(y: np.ndarray, max_edges: int = 4000) -> tuple[float, float, int]:
    ys = gaussian_filter(y, 1.0)
    gx = sobel(ys, axis=1) / 8.0
    gy = sobel(ys, axis=0) / 8.0
    mag = np.hypot(gx, gy)
    h, w = y.shape
    cand = np.argwhere((mag > 18.0))
    cand = cand[(cand[:, 0] > 10) & (cand[:, 0] < h - 10) & (cand[:, 1] > 10) & (cand[:, 1] < w - 10)]
    if len(cand) == 0:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(0)
    if len(cand) > 60000:
        cand = cand[rng.choice(len(cand), 60000, replace=False)]
    # Non-maximum suppression along the gradient direction
    nx = gx[cand[:, 0], cand[:, 1]] / mag[cand[:, 0], cand[:, 1]]
    ny = gy[cand[:, 0], cand[:, 1]] / mag[cand[:, 0], cand[:, 1]]
    m0 = mag[cand[:, 0], cand[:, 1]]
    m_f = map_coordinates(mag, [cand[:, 0] + ny, cand[:, 1] + nx], order=1)
    m_b = map_coordinates(mag, [cand[:, 0] - ny, cand[:, 1] - nx], order=1)
    keep = (m0 >= m_f) & (m0 >= m_b)
    cand, nx, ny = cand[keep], nx[keep], ny[keep]
    offs = np.arange(-7, 8, dtype=np.float64)
    py = cand[:, 0:1] + ny[:, None] * offs[None, :]
    px = cand[:, 1:2] + nx[:, None] * offs[None, :]
    prof = map_coordinates(y, [py.ravel(), px.ravel()], order=1).reshape(len(cand), len(offs))
    dark = prof[:, 0:3]   # offsets -7..-5 (gradient points dark -> bright)
    bright = prof[:, 12:15]
    dk, bk = dark.mean(1), bright.mean(1)
    step = bk - dk
    flat = (dark.std(1) < 3.0) & (bright.std(1) < 3.0) & (step >= 100.0) & (bk < 250.0) & (dk > 3.0)
    if flat.sum() == 0:
        return float("nan"), float("nan"), 0
    p = prof[flat]
    over = p[:, 8:12].max(1) - bk[flat]
    under = dk[flat] - p[:, 3:7].min(1)
    sel = slice(0, max_edges)
    return float(np.median(over[sel])), float(np.median(under[sel])), int(flat.sum())


def block_noise(y: np.ndarray, cb: np.ndarray, cr: np.ndarray, mask: np.ndarray, bs: int = 24) -> dict:
    hp = y - gaussian_filter(y, 6.0)
    grad = np.hypot(sobel(gaussian_filter(y, 3.0), 0), sobel(gaussian_filter(y, 3.0), 1)) / 8.0
    h, w = y.shape
    res = []
    for i in range(0, h - bs, bs):
        for j in range(0, w - bs, bs):
            if mask[i:i + bs, j:j + bs].mean() < 0.98 or grad[i:i + bs, j:j + bs].max() > 1.2:
                continue
            blk = hp[i:i + bs, j:j + bs]
            sd = blk.std()
            a = blk - blk.mean()
            ac = float((a[:, 1:] * a[:, :-1]).mean() / max(a.var(), 1e-6))
            cbh = cb[i:i + bs, j:j + bs]
            crh = cr[i:i + bs, j:j + bs]
            res.append((sd, ac, float(np.hypot(cbh.std(), crh.std()))))
    if not res:
        return {"n": 0}
    arr = np.array(res)
    order = np.argsort(arr[:, 0])
    best = arr[order[: max(3, len(order) // 4)]]
    return {"n": len(res), "std": float(np.median(best[:, 0])), "ac1": float(np.median(best[:, 1])),
            "chroma": float(np.median(best[:, 2]))}


def measure_rgb(rgb_u8: np.ndarray) -> dict:
    rgb = rgb_u8.astype(np.float64)
    y = _luma(rgb)
    cb = (rgb[..., 2] - y) / 1.8556
    cr = (rgb[..., 0] - y) / 1.5748
    h, w = y.shape
    sat = _hsv_sat(rgb / 255.0)
    out = {
        "p0.5": float(np.percentile(y, 0.5)),
        "p1": float(np.percentile(y, 1)),
        "p50": float(np.percentile(y, 50)),
        "p99": float(np.percentile(y, 99)),
        "clip%": float(np.mean(rgb.max(-1) >= 254.5) * 100.0),
        "sat_mean": float(sat.mean()),
    }
    upper = np.zeros_like(y, dtype=bool)
    upper[: h // 2] = True
    smooth = uniform_filter(np.abs(y - gaussian_filter(y, 2.0)), 9) < 2.0
    sky = upper & (y > 140) & (rgb[..., 2] > rgb[..., 0] + 4) & smooth
    out["sky_frac"] = float(sky.mean())
    out["sky_sat_med"] = float(np.median(sat[sky])) if sky.sum() > 500 else float("nan")
    ov, un, ne = edge_overshoot(y)
    out["edge_over"] = ov
    out["edge_under"] = un
    out["edges_n"] = ne
    nz_sky = block_noise(y, cb, cr, sky)
    nz_sh = block_noise(y, cb, cr, y < 70)
    out["noise_sky"] = nz_sky.get("std", float("nan"))
    out["noise_sky_ac1"] = nz_sky.get("ac1", float("nan"))
    out["chroma_sky"] = nz_sky.get("chroma", float("nan"))
    out["noise_shadow"] = nz_sh.get("std", float("nan"))
    out["noise_shadow_ac1"] = nz_sh.get("ac1", float("nan"))
    return out


def _iter_mp4(path: str, every: int):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_space",
         "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    fields = probe.stdout.strip().split(",")
    w, h = int(fields[0]), int(fields[1])
    # Decode with the matrix the file is tagged with (untagged files were made with ffmpeg's BT.601 default)
    matrix = "bt709" if len(fields) > 2 and fields[2] == "bt709" else "bt601"
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale=in_color_matrix={matrix}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    i = 0
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        if i % every == 0:
            yield f"{path}#{i}", np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        i += 1
    proc.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--every", type=int, default=30, help="mp4 inputs: measure every Nth frame")
    ap.add_argument("--summary", action="store_true", help="Only print the per-input median")
    args = ap.parse_args()
    keys = ["p0.5", "p1", "p50", "p99", "clip%", "sat_mean", "sky_sat_med", "edge_over", "edge_under", "edges_n",
            "noise_sky", "noise_sky_ac1", "chroma_sky", "noise_shadow", "noise_shadow_ac1"]
    print("name," + ",".join(keys))
    for p in args.paths:
        items = _iter_mp4(p, args.every) if p.endswith(".mp4") else [(p, np.asarray(Image.open(p).convert("RGB")))]
        rows = []
        for name, rgb in items:
            r = measure_rgb(rgb)
            rows.append(r)
            if not args.summary:
                print(name.split("/")[-1] + "," + ",".join(f"{r[k]:.3g}" for k in keys))
        if len(rows) > 1:
            med = {k: float(np.nanmedian([r[k] for r in rows])) for k in keys}
            print(f"MEDIAN {p.split('/')[-1]}," + ",".join(f"{med[k]:.3g}" for k in keys))


if __name__ == "__main__":
    main()
