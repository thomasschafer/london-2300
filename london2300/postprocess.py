"""Real-footage head-cam / smart-glasses optical & sensor post-processing pipeline.

Operates on linear scene-referred HDR float32 frames (straight from Cycles via OpenEXR) to close
the gap between clean CG rendering and authentic small-sensor head-mounted footage (DESIGN.md):
  1. 24 mm wide-angle barrel distortion + lateral radial edge chromatic aberration
  2. Natural cos^4 optical lens vignetting + subtle lens MTF softness
  3. Lagging Auto-Exposure (causal 1st-order low-pass lag between shaded & bright views, both
     trajectory-deterministic for distributed renders and image-measured for sequences)
  4. Signal-dependent CMOS photon shot noise + shadow read noise (temporal per-frame seed)
  5. Small-sensor camera colour response, mild local shadow lift, highlight roll-off & mild sky clipping
  6. Phone/glasses ISP mild luma sharpening + subtle 4:2:0 chroma softness.

Pure NumPy + SciPy + Pillow: fast (~0.25s/frame at 1080p) and identical on macOS and Linux GPU hosts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

# Cache per-(H, W) optical distortion, CA coordinate maps, and vignette masks for fast batch rendering
_OPTICS_CACHE: dict[tuple[int, int], dict[str, np.ndarray]] = {}


@dataclass
class CameraPostConfig:
    # 24 mm wide-angle barrel distortion (negative k1 = barrel)
    k1: float = -0.026
    k2: float = -0.004
    zoom_crop: float = 0.985
    # Lateral chromatic aberration radial scale delta (R outward, B inward at corners)
    ca_strength: float = 0.0013
    # Subtle natural optical corner falloff
    vignette_k1: float = 0.18
    vignette_k2: float = 0.07
    # Base linear exposure calibration before AE offset (calibrated for unified MULTIPLE_SCATTERING June sky + 3:1 sun/sky)
    base_ev: float = -1.02
    # Sensor noise (linear HDR photon shot + shadow read noise)
    shot_noise: float = 0.0046
    read_noise_luma: float = 0.0019
    read_noise_chroma: float = 0.0012
    # Subtle post-tone fine CMOS grain (prevents 8-bit sky banding)
    post_grain: float = 0.0042
    # Mild small-sensor optical MTF softness + phone/glasses ISP luma sharpening + chroma 4:2:0 softness
    mtf_sigma: float = 0.38
    isp_sharpen_amount: float = 0.22
    isp_sharpen_sigma: float = 1.05
    chroma_soft_sigma: float = 0.72
    # Small-sensor highlight clipping knee (higher = more headroom; lower = earlier mild sky clip)
    white_point: float = 2.45


DEFAULT_POST_CONFIG = CameraPostConfig()


def _get_optics_maps(h: int, w: int, cfg: CameraPostConfig) -> dict[str, np.ndarray]:
    key = (h, w)
    cached = _OPTICS_CACHE.get(key)
    if cached is not None:
        return cached

    # Normalised sensor coordinates with diagonal/half-width scale so corners sit at r ~ 1.0
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    rad_norm = math.hypot(cx, cy)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - cx) / rad_norm
    ny = (yy - cy) / rad_norm
    r2 = nx * nx + ny * ny
    r4 = r2 * r2

    # Barrel distortion factor (sampling source coords inward -> outputs outward barrel curve)
    dist = cfg.zoom_crop * (1.0 + cfg.k1 * r2 + cfg.k2 * r4)

    # Subtle radial lateral CA: Red samples slightly inward (shifts R outward), Blue slightly outward
    ca_r = dist * (1.0 - cfg.ca_strength * r2)
    ca_g = dist
    ca_b = dist * (1.0 + cfg.ca_strength * r2)

    def _to_px(scale_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sx = cx + nx * rad_norm * scale_map
        sy = cy + ny * rad_norm * scale_map
        return sy.astype(np.float32), sx.astype(np.float32)

    ry, rx = _to_px(ca_r)
    gy, gx = _to_px(ca_g)
    by, bx = _to_px(ca_b)

    # Smooth natural optical cos^4-like corner vignette
    vig = np.clip(1.0 - cfg.vignette_k1 * r2 - cfg.vignette_k2 * r4, 0.55, 1.0).astype(np.float32)

    maps = {"ry": ry, "rx": rx, "gy": gy, "gx": gx, "by": by, "bx": bx, "vig": vig}
    _OPTICS_CACHE[key] = maps
    return maps


def _measure_scene_ev_target(hdr: np.ndarray, base_ev: float, target_mid: float = 0.26) -> float:
    """Estimate the auto-exposure EV offset a smart-glasses/phone camera wants for linear HDR frame `hdr`.
    Uses centre-weighted log-average luminance + bright-sky highlight protection so shaded streets
    retain readable midtones (~95-125/255) without blowing out sunlit plazas."""
    h, w, _ = hdr.shape
    # Subsample 8x for speed (<1 ms)
    sub = hdr[::8, ::8, :]
    lum = np.maximum(0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2], 1e-4)
    lum = lum * (2.0 ** base_ev)

    # Centre-weighted metering mask (favours eye-level street & architecture, gently dampens zenith sky)
    sh, sw = lum.shape
    yy, xx = np.mgrid[0:sh, 0:sw]
    ny = (yy / max(sh - 1, 1) - 0.56) * 2.0  # slight lower-frame bias toward street/facades
    nx = (xx / max(sw - 1, 1) - 0.50) * 2.0
    wt = np.exp(-1.1 * (nx * nx + ny * ny))
    wt /= np.sum(wt)

    # Geometric mean luminance (standard camera metering) + gentle highlight protection
    log_mean = float(np.exp(np.sum(wt * np.log(lum))))
    p95 = float(np.percentile(lum, 95))
    # Meter primarily on midtones so bright sky strips never crush shaded street canyons
    eff_lum = 0.84 * log_mean + 0.16 * min(p95 * 0.24, 0.55)
    ev = math.log2(target_mid / max(eff_lum, 1e-4))
    # Realistic camera AE adjustment authority (-0.75 to +1.65 EV around nominal so deep shaded streets stay readable)
    return max(-0.75, min(1.65, ev * 0.90))


def compute_lagged_ae_sequence(
    ev_targets: list[float],
    dt: float,
    tau_sec: float = 0.65,
) -> list[float]:
    """Apply a realistic causal 1st-order auto-exposure lag filter across a sequence of target EVs."""
    if not ev_targets:
        return []
    alpha = 1.0 - math.exp(-dt / max(tau_sec, 1e-3))
    out = [ev_targets[0]]
    cur = ev_targets[0]
    for tgt in ev_targets[1:]:
        cur = cur + (tgt - cur) * alpha
        out.append(cur)
    return out


def compute_trajectory_ae_ev(t_sec: float, clip: str = "A") -> float:
    """Deterministic causal lagged auto-exposure curve (EV offset) calibrated to each clip's
    linear HDR scene brightness transitions so distributed Runpod renders match the preview AE lag."""
    clip_u = clip.upper()
    if clip_u == "A":
        # Calibrated directly against Clip A linear HDR EXRs under unified MULTIPLE_SCATTERING June daylight
        keys = [
            (0.0, 0.25),
            (1.5, 0.35),
            (3.0, 0.42),
            (4.5, 0.50),
            (5.5, 0.57),
            (7.5, 0.38),
            (9.0, 0.46),
            (10.5, 0.72),
            (12.0, 0.50),
            (13.5, 0.45),
            (15.0, 0.42),
            (16.5, 0.42),
            (18.0, 0.44),
            (19.5, 0.46),
            (21.0, 0.48),
            (22.5, 0.44),
            (24.0, 0.40),
            (25.5, 0.38),
            (27.2, 0.37),
            (28.0, 0.38),
        ]
    elif clip_u == "B":
        # Calibrated against Clip B linear HDR EXRs (keeps shaded Cheapside & St Mary-le-Bow pass readable!)
        keys = [
            (0.0, 0.96),
            (1.5, 0.96),
            (3.0, 0.92),
            (4.5, 0.84),
            (6.0, 0.52),
            (7.5, 0.22),
            (8.8, 0.14),
            (10.5, 0.65),
            (12.0, 1.15),
            (14.4, 1.52),
            (16.5, 1.25),
            (18.0, 0.96),
            (19.5, 0.78),
            (21.0, 0.92),
            (22.5, 1.06),
            (24.2, 1.10),
            (25.0, 1.10),
        ]
    elif clip_u == "C":
        # Calibrated against Clip C linear HDR EXRs (NE vertical-city look-up + St Paul's gardens & dome climax)
        keys = [
            (0.0, 0.85),
            (1.5, 0.82),
            (3.0, 0.78),
            (4.5, 0.74),
            (6.0, 0.64),
            (7.5, 0.48),
            (8.8, 0.46),
            (10.5, 0.56),
            (12.0, 0.68),
            (13.5, 0.68),
            (15.8, 0.70),
            (18.0, 0.68),
            (19.5, 0.64),
            (21.5, 0.58),
            (23.5, 0.42),
            (25.5, 0.34),
            (27.2, 0.30),
            (28.0, 0.30),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    def _interp_target(tt: float) -> float:
        if tt <= keys[0][0]:
            return keys[0][1]
        for i in range(len(keys) - 1):
            t0, v0 = keys[i]
            t1, v1 = keys[i + 1]
            if tt <= t1:
                u = (tt - t0) / max(t1 - t0, 1e-6)
                return v0 + (v1 - v0) * u
        return keys[-1][1]

    # Integrate causal 1st-order lag from t=0 to t_sec with tau = 0.72 s (10 ms step -> exact & <0.1 ms)
    t_clamped = max(0.0, float(t_sec))
    dt = 0.02
    tau = 0.72
    alpha = 1.0 - math.exp(-dt / tau)
    cur = keys[0][1]
    n_steps = int(round(t_clamped / dt))
    for k in range(1, n_steps + 1):
        cur += (_interp_target(k * dt) - cur) * alpha
    return float(cur)


def _small_sensor_tonemap(linear_rgb: np.ndarray, white_point: float) -> np.ndarray:
    """Small-sensor smartphone / smart-glasses colour response & highlight roll-off:
    - Slight warm-summer consumer camera colour matrix (natural stone/foliage/skin separation)
    - Mild shadow lift (computational small-sensor HDR feel without flat fake-HDR look)
    - Crisp midtone micro-contrast + smooth highlight shoulder that genuinely clips & desaturates
      the brightest sky peaks (> white_point) into milky bright white."""
    # 1. Subtle consumer-camera colour matrix (slightly warmer sunlit stone, cleaner sky/foliage)
    r = linear_rgb[:, :, 0]
    g = linear_rgb[:, :, 1]
    b = linear_rgb[:, :, 2]
    cm_r = 1.035 * r - 0.020 * g - 0.010 * b
    cm_g = -0.010 * r + 1.015 * g - 0.005 * b
    cm_b = -0.015 * r - 0.010 * g + 1.010 * b
    rgb = np.stack([cm_r, cm_g, cm_b], axis=-1)
    rgb = np.maximum(rgb, 0.0)

    # 2. Highlight desaturation before clipping (bright sky peaks wash cleanly toward milky white,
    #    avoiding ugly cyan/yellow single-channel clipping artifacts!)
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    desat = np.clip((lum - 0.85) / max(white_point - 0.75, 0.5), 0.0, 1.0)
    desat = desat * desat * 0.78
    rgb = rgb * (1.0 - desat[:, :, None]) + lum[:, :, None] * desat[:, :, None]

    # 3. Preserve true deep shadow blacks (avoid washed-out grey shadow lift)
    rgb = rgb + 0.0008

    # 4. Extended Reinhard / consumer camera tone curve with real mild clipping at `white_point`
    #    f(x) = (x * (1 + x / W^2)) / (1 + x) -> reaches 1.0 at x = W, softly clipping peaks above W!
    inv_w2 = 1.0 / (white_point * white_point)
    mapped = (rgb * (1.0 + rgb * inv_w2)) / (1.0 + rgb)
    mapped = np.clip(mapped, 0.0, 1.0)

    # 5. Subtle sRGB gamma encoding with gentle S-curve micro-contrast (phone/glasses camera punch)
    srgb = np.where(
        mapped <= 0.0031308,
        mapped * 12.92,
        1.055 * np.power(np.maximum(mapped, 1e-7), 1.0 / 2.4) - 0.055,
    )
    # Gentle toe/shoulder S-curve (keeps shadows natural and highlights snappy)
    srgb = np.clip(srgb, 0.0, 1.0)
    srgb = srgb + 0.045 * np.sin(2.0 * math.pi * (srgb - 0.5)) * (srgb * (1.0 - srgb) * 4.0)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def _apply_isp_sharpen_and_chroma(srgb: np.ndarray, cfg: CameraPostConfig) -> np.ndarray:
    """Apply subtle phone/glasses ISP luma micro-sharpening and 4:2:0-style chroma softening."""
    # Convert sRGB -> YCbCr (BT.709)
    r, g, b = srgb[:, :, 0], srgb[:, :, 1], srgb[:, :, 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748

    # Mild halo-clamped luma unsharp mask (phone/glasses crispness without ugly ringing)
    if cfg.isp_sharpen_amount > 0.0:
        y_blur = gaussian_filter(y, sigma=cfg.isp_sharpen_sigma)
        detail = np.clip(y - y_blur, -0.06, 0.06)
        y = np.clip(y + cfg.isp_sharpen_amount * detail, 0.0, 1.0)

    # Subtle 4:2:0 video camera chroma softness
    if cfg.chroma_soft_sigma > 0.0:
        cb = gaussian_filter(cb, sigma=cfg.chroma_soft_sigma)
        cr = gaussian_filter(cr, sigma=cfg.chroma_soft_sigma)

    # Convert back to sRGB
    out_r = y + 1.5748 * cr
    out_b = y + 1.8556 * cb
    out_g = (y - 0.2126 * out_r - 0.0722 * out_b) / 0.7152
    return np.clip(np.stack([out_r, out_g, out_b], axis=-1), 0.0, 1.0).astype(np.float32)


def process_hdr_frame(
    hdr_rgb: np.ndarray,
    frame_seed: int = 0,
    ae_ev_offset: float = 0.0,
    cfg: CameraPostConfig = DEFAULT_POST_CONFIG,
) -> np.ndarray:
    """Transform a linear float32 HDR image (H, W, 3) into a realistic 8-bit sRGB camera frame (H, W, 3 uint8)."""
    h, w, _ = hdr_rgb.shape
    hdr = np.maximum(hdr_rgb.astype(np.float32, copy=False), 0.0)

    # 1. Optical lens distortion + lateral radial chromatic aberration + natural vignetting (in linear light!)
    maps = _get_optics_maps(h, w, cfg)
    warped = np.empty_like(hdr)
    warped[:, :, 0] = map_coordinates(hdr[:, :, 0], [maps["ry"], maps["rx"]], order=1, mode="nearest")
    warped[:, :, 1] = map_coordinates(hdr[:, :, 1], [maps["gy"], maps["gx"]], order=1, mode="nearest")
    warped[:, :, 2] = map_coordinates(hdr[:, :, 2], [maps["by"], maps["bx"]], order=1, mode="nearest")
    warped *= maps["vig"][:, :, None]

    # Subtle optical lens MTF anti-aliasing micro-softness
    if cfg.mtf_sigma > 0.0:
        for c in range(3):
            warped[:, :, c] = gaussian_filter(warped[:, :, c], sigma=cfg.mtf_sigma)

    # 2. Lagging auto-exposure gain
    ev_total = cfg.base_ev + ae_ev_offset
    exposed = warped * float(2.0 ** ev_total)

    # 3. Signal-dependent CMOS photon shot noise + shadow read noise (deterministic per frame)
    rng = np.random.default_rng(100003 + frame_seed * 7919)
    luma_noise = rng.standard_normal((h, w), dtype=np.float32)
    chroma_noise = rng.standard_normal((h, w, 3), dtype=np.float32)
    # Shot noise proportional to sqrt(signal), read noise constant floor (most visible in shadows!)
    lum_est = np.maximum(0.2126 * exposed[:, :, 0] + 0.7152 * exposed[:, :, 1] + 0.0722 * exposed[:, :, 2], 0.0)
    sigma_luma = cfg.read_noise_luma + cfg.shot_noise * np.sqrt(lum_est)
    exposed = np.maximum(
        exposed + luma_noise[:, :, None] * sigma_luma[:, :, None] + chroma_noise * cfg.read_noise_chroma,
        0.0,
    )

    # 4. Small-sensor camera colour response, shadow lift, highlight roll-off & mild sky clipping
    srgb = _small_sensor_tonemap(exposed, white_point=cfg.white_point)

    # 5. Mild phone/glasses ISP luma sharpening + 4:2:0 chroma softness
    srgb = _apply_isp_sharpen_and_chroma(srgb, cfg)

    # 6. Subtle post-tone CMOS micro-grain (eliminates flat sky banding)
    if cfg.post_grain > 0.0:
        fine = rng.standard_normal((h, w), dtype=np.float32) * cfg.post_grain
        srgb = np.clip(srgb + fine[:, :, None], 0.0, 1.0)

    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def load_exr_via_bpy(exr_path: str) -> np.ndarray:
    """Load a linear float32 OpenEXR image via Blender's native bpy.data.images into (H, W, 3) top-down RGB."""
    import bpy

    img = bpy.data.images.load(exr_path, check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))[:, :, :3]
        # Blender stores images bottom-up; flip vertically to standard top-down image orientation
        return np.ascontiguousarray(arr[::-1, :, :])
    finally:
        bpy.data.images.remove(img)


def save_rgb_png(rgb_u8: np.ndarray, out_path: str) -> None:
    Image.fromarray(rgb_u8, mode="RGB").save(out_path, format="PNG")
