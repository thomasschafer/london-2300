"""Head-mounted device (phone-class small sensor) optical, sensor and ISP post-processing.

Operates on linear scene-referred HDR float32 frames (straight from Cycles via OpenEXR):
  1. Optics: ~10.5% EIS crop margin + mild barrel distortion (13.2 mm raw -> ~15.3 mm / 99 deg delivered), with the
     ~15% of rolling-shutter skew EIS leaves (per-row rotation from the raw head motion, camera.py).
  2. Corner softness, cos^4 vignetting and asymmetric chief-ray-angle colour shading.
  3. Axial purple fringing on dark detail against bright sky.
  4. Sun-direction veiling glare and faint ghosts, gated by visible sky.
  5. Exposure, white balance and black level from the device's 3A loop (auto_exposure.py), then raw sensor noise.
  6. Clipped speculars bloomed into soft 3-6 px discs.
  7. Consumer Rec.709-like tone and colour: flare/black compensation that follows the metered dark floor, mild local
     tone mapping, a per-channel shoulder clipping at 1.6, highlight desaturation only near clipping, Rec.709 OETF
     with a gentle S-curve, and phone-style chroma (stronger on sky blue).
  8. ISP: edge-preserving NR, unsharp-mask sharpening with visible halos and dark rims on strong edges, the
     correlated luma grain and chroma blotches NR leaves behind, and 4:2:0 chroma softness.

Pure NumPy + SciPy + Pillow, deterministic per frame (noise is seeded by frame number) for distributed rendering.
Whole-sequence temporal NR and the single device-style encode live in video_post.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

from .auto_exposure import BASE_EV
from .config import SUN_AZIMUTH_DEG, SUN_ELEVATION_DEG

# Cache per-(H, W) base optical distortion, corner masks, vignette and CRA shading maps
_OPTICS_CACHE: dict[tuple[int, int], dict[str, np.ndarray]] = {}

# World unit vector pointing TOWARD the June morning sun (matching lighting.py & config.py)
_SUN_AZ_RAD = math.radians(SUN_AZIMUTH_DEG)
_SUN_EL_RAD = math.radians(SUN_ELEVATION_DEG)
SUN_DIR_WORLD = np.array([
    math.sin(_SUN_AZ_RAD) * math.cos(_SUN_EL_RAD),
    math.cos(_SUN_AZ_RAD) * math.cos(_SUN_EL_RAD),
    math.sin(_SUN_EL_RAD),
], dtype=np.float64)


@dataclass
class CameraPostConfig:
    # 13.2 mm raw capture -> ~10.5% EIS crop margin + mild barrel distortion => ~15.3 mm effective (~99 deg horiz FOV)
    lens_mm: float = 13.2
    sensor_w_mm: float = 36.0
    k1: float = -0.044
    k2: float = -0.009
    zoom_crop: float = 0.895
    # Rolling shutter top-to-bottom sensor readout time (15-20 ms typical of small CMOS head-cams)
    rolling_shutter_sec: float = 0.0175
    # Very mild residual lateral CA only in extreme corners (main chromatic artifact is axial purple fringing)
    ca_strength: float = 0.00035
    # Optical corner softness (corners drop to ~60% of centre sharpness)
    mtf_center_sigma: float = 0.22
    mtf_corner_sigma: float = 1.25
    corner_soft_weight: float = 0.65
    # Optical vignette + subtle asymmetric corner colour shading (chief-ray-angle mismatch)
    vignette_k1: float = 0.20
    vignette_k2: float = 0.08
    color_shading_r: float = -0.032
    color_shading_g: float = 0.008
    color_shading_b: float = 0.026
    # Axial purple fringing on dark edges adjacent to bright/clipped sky
    purple_fringe_strength: float = 0.56
    # Sun-direction veiling glare & faint optical ghosts
    veiling_glare_strength: float = 0.036
    lens_ghost_strength: float = 0.024
    # Linear exposure calibration before the AE offset (shared with the meter in auto_exposure.py)
    base_ev: float = BASE_EV
    # Raw sensor noise before the ISP's NR
    shot_noise: float = 0.0045
    read_noise_luma: float = 0.0016
    read_noise_chroma: float = 0.0012
    # Flare / black-level compensation: fraction of the metered dark floor removed, and a fixed minimum
    black_comp: float = 0.85
    black_floor: float = 0.0008
    # Clipped speculars bloom into soft 3-6 px discs
    bloom_strength: float = 0.30
    bloom_sigma_px: float = 1.1
    # Consumer tone and colour
    local_tm_strength: float = 0.08
    white_point: float = 1.6
    highlight_desat_start: float = 0.95
    highlight_desat_strength: float = 0.4
    hue_preserve: float = 0.5
    toe_gamma: float = 1.02
    black_lift: float = 0.037
    contrast: float = 0.045
    chroma_gain: float = 1.45
    sky_chroma_gain: float = 2.5
    # ISP edge-preserving spatial NR
    isp_nr_strength: float = 0.60
    isp_nr_sigma: float = 1.15
    isp_nr_edge_thresh: float = 0.044
    # ISP luma sharpening
    isp_sharpen_amount: float = 1.1
    isp_sharpen_sigma: float = 1.8
    isp_sharpen_threshold: float = 0.003
    isp_sharpen_clamp: float = 0.16
    # Noise left after NR (8-bit DN at 1080p), sized so the delivered 16 Mbps file keeps ~1.2 DN in sky and ~2.8 DN
    # in shadows: correlated luma grain and chroma blotches
    residual_noise_shadow_dn: float = 4.6
    residual_noise_bright_dn: float = 3.0
    residual_noise_sigma_px: float = 1.2
    chroma_blotch_dn: float = 1.6
    chroma_blotch_sigma_px: float = 6.0
    # 4:2:0 video chroma softness
    chroma_soft_sigma: float = 0.85


DEFAULT_POST_CONFIG = CameraPostConfig()


def _get_optics_maps(h: int, w: int, cfg: CameraPostConfig) -> dict[str, np.ndarray]:
    key = (h, w)
    cached = _OPTICS_CACHE.get(key)
    if cached is not None:
        return cached

    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    rad_norm = math.hypot(cx, cy)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - cx) / rad_norm
    ny = (yy - cy) / rad_norm
    r2 = nx * nx + ny * ny
    r4 = r2 * r2

    # Base EIS crop + barrel distortion factor
    dist = cfg.zoom_crop * (1.0 + cfg.k1 * r2 + cfg.k2 * r4)

    # Tiny residual lateral CA in extreme corners (R outward, B inward)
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

    # Natural optical cos^4 corner vignette
    vig = np.clip(1.0 - cfg.vignette_k1 * r2 - cfg.vignette_k2 * r4, 0.52, 1.0).astype(np.float32)

    # Subtle asymmetric CRA colour shading (slight decentering realistic of small glasses lens modules)
    nx_s = nx - 0.055
    ny_s = ny + 0.040
    r2_s = np.clip(nx_s * nx_s + ny_s * ny_s, 0.0, 1.35)
    shading = np.stack([
        1.0 + cfg.color_shading_r * r2_s,
        1.0 + cfg.color_shading_g * r2_s,
        1.0 + cfg.color_shading_b * r2_s,
    ], axis=-1).astype(np.float32)

    # Radial corner-softness weight (0 in centre, rising smoothly to cfg.corner_soft_weight in corners)
    corner_w = (np.clip((r2 - 0.10) / 0.90, 0.0, 1.0) ** 1.35 * cfg.corner_soft_weight).astype(np.float32)

    # Radial purple-fringing weight (stronger off-centre)
    fringe_r = (0.35 + 0.65 * np.clip(r2, 0.0, 1.0)).astype(np.float32)

    maps = {
        "xx": xx,
        "yy": yy,
        "cx": np.float32(cx),
        "cy": np.float32(cy),
        "r2": r2.astype(np.float32),
        "ry": ry,
        "rx": rx,
        "gy": gy,
        "gx": gx,
        "by": by,
        "bx": bx,
        "vig": vig,
        "shading": shading,
        "corner_w": corner_w,
        "fringe_r": fringe_r,
    }
    _OPTICS_CACHE[key] = maps
    return maps


def _apply_purple_fringing(hdr: np.ndarray, fringe_r: np.ndarray, res_scale: float, strength: float) -> np.ndarray:
    """Axial longitudinal purple fringing on dark high-contrast edges next to bright/clipped sky."""
    if strength <= 0.0:
        return hdr
    lum = 0.2126 * hdr[:, :, 0] + 0.7152 * hdr[:, :, 1] + 0.0722 * hdr[:, :, 2]
    # Bright sky / highlight sources above ~0.78 linear
    bright = np.clip((lum - 0.78) / 1.30, 0.0, 1.0)
    if float(np.max(bright)) < 0.05:
        return hdr
    sigma_px = max(0.8, 2.2 * res_scale)
    halo = gaussian_filter(bright, sigma=sigma_px)
    # Dark foliage/rooflines/stone adjacent to bright sky
    dark = np.clip((0.50 - lum) / 0.46, 0.0, 1.0)
    mask = np.clip(halo * dark * fringe_r * strength, 0.0, 0.42)
    out = hdr.copy()
    out[:, :, 0] = out[:, :, 0] + mask * 0.36
    out[:, :, 1] = np.maximum(out[:, :, 1] - mask * 0.05, 0.0)
    out[:, :, 2] = out[:, :, 2] + mask * 0.56
    return out


def _apply_sun_veiling_glare(
    hdr: np.ndarray,
    camera_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    maps: dict[str, np.ndarray],
    cfg: CameraPostConfig,
) -> np.ndarray:
    """Physically positioned veiling glare & faint internal lens ghosts when facing toward the sun.
    Gated by actual visible bright sky in the upper/sunward frame so occluded canyons never get fake flare."""
    fwd, right, up = camera_axes
    cos_sun = float(np.dot(fwd, SUN_DIR_WORLD))
    if cos_sun <= 0.22:
        return hdr

    h, w, _ = hdr.shape
    lum = 0.2126 * hdr[:, :, 0] + 0.7152 * hdr[:, :, 1] + 0.0722 * hdr[:, :, 2]
    # Gate by actual bright sky visibility in the upper 55% of the frame (so solid buildings block flare!)
    upper_sky_frac = float(np.mean(lum[: max(1, int(h * 0.55)), :] > 0.72))
    sky_vis = min(1.0, upper_sky_frac * 3.8)
    if sky_vis < 0.06:
        return hdr

    # Project sun vector onto the post-EIS effective image plane
    fx_eff = (cfg.lens_mm / cfg.sensor_w_mm) * (w / cfg.zoom_crop)
    cx = float(maps["cx"])
    cy = float(maps["cy"])
    u_sun = cx + fx_eff * float(np.dot(SUN_DIR_WORLD, right)) / max(cos_sun, 0.15)
    v_sun = cy - fx_eff * float(np.dot(SUN_DIR_WORLD, up)) / max(cos_sun, 0.15)

    diag = math.hypot(w, h)
    ang_factor = ((cos_sun - 0.22) / 0.78) ** 1.85
    glare_gain = cfg.veiling_glare_strength * ang_factor * sky_vis

    dx = (maps["xx"] - np.float32(u_sun)) / np.float32(diag)
    dy = (maps["yy"] - np.float32(v_sun)) / np.float32(diag)
    d2 = dx * dx + dy * dy

    # Broad warm-white optical veiling scatter concentrated toward sunward half (doesn't wash out opposite blacks)
    veil = glare_gain * (0.72 * np.exp(-d2 / 0.085) + 0.28 * np.exp(-d2 / 0.36))
    out = hdr.copy()
    out[:, :, 0] += veil * 1.08
    out[:, :, 1] += veil * 1.00
    out[:, :, 2] += veil * 0.91

    # Faint internal multi-element lens ghosts opposite the sun across optical centre
    if cos_sun > 0.48 and sky_vis > 0.25 and cfg.lens_ghost_strength > 0.0:
        ghost_gain = cfg.lens_ghost_strength * ((cos_sun - 0.48) / 0.52) ** 1.5 * sky_vis
        du_s = u_sun - cx
        dv_s = v_sun - cy
        ghost_specs = [
            (-0.36, 0.042, (0.72, 1.05, 0.98)),  # Soft teal-green AR-coating ghost
            (-0.74, 0.068, (1.12, 0.92, 0.74)),  # Faint warm-amber outer ghost
            ( 0.44, 0.028, (0.86, 0.96, 1.15)),  # Tiny blue-violet inner ghost
        ]
        for pos_t, rad_frac, tint in ghost_specs:
            gx = cx + pos_t * du_s
            gy = cy + pos_t * dv_s
            if -0.2 * w <= gx <= 1.2 * w and -0.2 * h <= gy <= 1.2 * h:
                r_px = rad_frac * diag
                gd = np.hypot(maps["xx"] - np.float32(gx), maps["yy"] - np.float32(gy)) / np.float32(r_px)
                # Soft disc with subtle bright rim
                disc = np.clip(1.0 - gd * gd, 0.0, 1.0) ** 1.4
                ring = np.exp(-((gd - 0.84) / 0.16) ** 2) * 0.45
                g_val = ghost_gain * (0.65 * disc + ring)
                out[:, :, 0] += g_val * tint[0]
                out[:, :, 1] += g_val * tint[1]
                out[:, :, 2] += g_val * tint[2]
    return out


def _gauss_noise_field(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Unit-variance spatially correlated Gaussian noise (white noise low-passed with a Gaussian of `sigma` px)."""
    white = rng.standard_normal(shape).astype(np.float32)
    if sigma <= 0.05:
        return white
    field = gaussian_filter(white, sigma=sigma)
    # Std of 2D white noise after a unit-gain Gaussian blur is 1 / (2 sqrt(pi) sigma)
    return field * np.float32(2.0 * math.sqrt(math.pi) * sigma)


def _apply_specular_bloom(rgb: np.ndarray, cfg: CameraPostConfig, res_scale: float) -> np.ndarray:
    """Clipped speculars spread into soft small discs (sensor blooming and lens scatter around tiny hot spots)."""
    if cfg.bloom_strength <= 0.0:
        return rgb
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    excess = np.maximum(lum - cfg.white_point, 0.0)
    if float(excess.max()) <= 0.0:
        return rgb
    excess = np.minimum(excess, 12.0)
    s1 = max(0.6, cfg.bloom_sigma_px * res_scale)
    halo = 0.55 * gaussian_filter(excess, s1) + 0.45 * gaussian_filter(excess, 2.2 * s1)
    halo *= np.float32(cfg.bloom_strength)
    return rgb + halo[:, :, None] * np.array([1.0, 0.99, 0.96], dtype=np.float32)


def _rec709_oetf(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v < 0.018, 4.5 * v, 1.099 * np.power(np.maximum(v, 0.018), 0.45) - 0.099)


def _consumer_tone(
    linear_rgb: np.ndarray, black: float, cfg: CameraPostConfig, sky_mask: np.ndarray | None = None
) -> np.ndarray:
    """Consumer camera tone and colour: flare/black compensation, mild local tone mapping, a per-channel shoulder
    reaching white at `white_point`, highlight desaturation only near clipping, Rec.709 OETF with a gentle S-curve,
    and the chroma boost phones give skies and foliage. Returns display-referred R'G'B' in [0, 1].
    `sky_mask` (1 where only sky is visible) restricts the sky handling to real sky; without it, it goes by hue."""
    h, w, _ = linear_rgb.shape
    r, g, b = linear_rgb[:, :, 0], linear_rgb[:, :, 1], linear_rgb[:, :, 2]
    # Camera colour matrix (rows sum to 1, so neutrals stay neutral)
    rgb = np.stack([
        1.10 * r - 0.07 * g - 0.03 * b,
        -0.04 * r + 1.08 * g - 0.04 * b,
        -0.02 * r - 0.08 * g + 1.10 * b,
    ], axis=-1)
    rgb = np.maximum(rgb, 0.0)

    # Flare / black-level compensation: softly remove the metered dark floor (veiling haze and lens flare lift)
    bk = np.float32(max(cfg.black_comp * black, cfg.black_floor))
    if bk > 0.0:
        rgb = rgb - bk * (1.0 - np.exp(-rgb / bk))

    lum = np.maximum(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2], 1e-5)
    if cfg.local_tm_strength > 0.0 and min(h, w) >= 64:
        ds = 4
        log_ds = np.log(np.maximum(lum[::ds, ::ds], 1e-4))
        log_base_ds = gaussian_filter(log_ds, sigma=max(3.0, 0.045 * min(h, w) / ds))
        log_base = zoom(log_base_ds, (h / log_base_ds.shape[0], w / log_base_ds.shape[1]), order=1)[:h, :w]
        gain = np.exp(-cfg.local_tm_strength * (log_base - float(np.median(log_base_ds))))
        rgb = rgb * np.clip(gain, 0.85, 1.18).astype(np.float32)[:, :, None]

    # Extended Reinhard shoulder reaching 1.0 at the white point: half per channel (bright colours drift towards
    # white, as on film and most phones), half on luminance (keeps hue and saturation, e.g. a bright blue sky),
    # with out-of-gamut colours pulled towards their own luma rather than clipped channel by channel
    inv_w2 = 1.0 / (cfg.white_point * cfg.white_point)
    per_ch = rgb * (1.0 + rgb * inv_w2) / (1.0 + rgb)
    lum_t = np.maximum(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2], 1e-6)
    by_lum = rgb * ((1.0 + lum_t * inv_w2) / (1.0 + lum_t))[:, :, None]
    mapped = (1.0 - cfg.hue_preserve) * per_ch + cfg.hue_preserve * by_lum
    mapped = _gamut_compress(mapped)

    # Highlight desaturation only as a channel approaches clipping
    mx = mapped.max(axis=-1)
    y_m = 0.2126 * mapped[:, :, 0] + 0.7152 * mapped[:, :, 1] + 0.0722 * mapped[:, :, 2]
    t = np.clip((mx - cfg.highlight_desat_start) / max(1.0 - cfg.highlight_desat_start, 1e-3), 0.0, 1.0)
    k = (cfg.highlight_desat_strength * t * t)[:, :, None]
    mapped = mapped * (1.0 - k) + y_m[:, :, None] * k

    v = _rec709_oetf(mapped)
    # Gentle S-curve: deeper toe and a touch of midtone contrast
    v = np.power(np.clip(v, 0.0, 1.0), cfg.toe_gamma)
    v = v + cfg.contrast * np.sin(2.0 * math.pi * (v - 0.5)) * (v * (1.0 - v) * 4.0)
    # Output black pedestal: the device never encodes true zero (residual flare, black clamp at the pedestal)
    v = cfg.black_lift + (1.0 - cfg.black_lift) * np.clip(v, 0.0, 1.0)

    # Chroma boost in Y'CbCr, extra on sky blues, easing off near white and black
    y = 0.2126 * v[:, :, 0] + 0.7152 * v[:, :, 1] + 0.0722 * v[:, :, 2]
    cb = (v[:, :, 2] - y) / 1.8556
    cr = (v[:, :, 0] - y) / 1.5748
    hue = np.arctan2(cr, cb)  # daylight sky blue sits near -0.8 rad (Cb > 0, Cr < 0)
    sky_w = np.exp(-((hue + 0.8) / 0.5) ** 2) * np.clip((y - 0.35) / 0.25, 0.0, 1.0)
    if sky_mask is not None:
        sky_w = sky_w * np.clip(sky_mask, 0.0, 1.0)
    ease = np.clip((1.0 - y) / 0.12, 0.25, 1.0) * np.clip(y / 0.08, 0.3, 1.0)
    gain_c = 1.0 + ((cfg.chroma_gain - 1.0) + (cfg.sky_chroma_gain - 1.0) * sky_w) * ease
    out = _ycc_to_rgb(y, cb * gain_c, cr * gain_c)
    # Out-of-gamut sky keeps its saturation and gives up a little brightness instead (phones' sky handling);
    # everything else is desaturated back into gamut
    mx = np.maximum(out.max(axis=-1, keepdims=True), 1.0)
    sky_dim = out / mx
    out = _gamut_compress(out)
    sw = sky_w[:, :, None]
    out = out * (1.0 - sw) + sky_dim * sw
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _ycc_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + 1.5748 * cr
    b = y + 1.8556 * cb
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    return np.stack([r, g, b], axis=-1)


def _gamut_compress(rgb: np.ndarray) -> np.ndarray:
    """Bring colours with a channel outside [0, 1] back by reducing chroma at constant luma (no hue shift)."""
    y = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2])[:, :, None]
    yc = np.clip(y, 0.0, 1.0)
    d = rgb - y
    mx = rgb.max(axis=-1, keepdims=True)
    mn = rgb.min(axis=-1, keepdims=True)
    k_hi = np.where(mx > 1.0, (1.0 - yc) / np.maximum(mx - y, 1e-6), 1.0)
    k_lo = np.where(mn < 0.0, yc / np.maximum(y - mn, 1e-6), 1.0)
    k = np.clip(np.minimum(k_hi, k_lo), 0.0, 1.0)
    return yc + d * k


def _apply_isp(srgb: np.ndarray, cfg: CameraPostConfig, res_scale: float, rng: np.random.Generator) -> np.ndarray:
    """Small-sensor ISP signature on display-referred R'G'B':
    1. Edge-preserving spatial NR that smears fine low-contrast texture while keeping strong edges.
    2. Luma unsharp masking (sigma ~1.8 px, amount ~0.9, cored at a low threshold): visible bright halos and a dark
       rim on strong edges.
    3. The noise the NR leaves behind: low-frequency, spatially correlated luma grain (stronger in shadows) and
       soft chroma blotches, then 4:2:0-style chroma softness."""
    if cfg.isp_nr_strength > 0.0:
        nr_sig = max(0.55, cfg.isp_nr_sigma * res_scale)
        s_blur = np.empty_like(srgb)
        for c in range(3):
            s_blur[:, :, c] = gaussian_filter(srgb[:, :, c], sigma=nr_sig)
        diff_sq = np.mean((srgb - s_blur) ** 2, axis=-1)
        edge = np.sqrt(np.maximum(gaussian_filter(diff_sq, sigma=max(0.45, 0.75 * res_scale)), 0.0))
        y_est = 0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]
        shadow_boost = np.clip(1.18 - 0.45 * y_est, 0.72, 1.18)
        w_nr = np.clip(cfg.isp_nr_strength * shadow_boost * np.exp(-((edge / cfg.isp_nr_edge_thresh) ** 2)), 0.0, 0.88)
        srgb = srgb * (1.0 - w_nr[:, :, None]) + s_blur * w_nr[:, :, None]

    r, g, b = srgb[:, :, 0], srgb[:, :, 1], srgb[:, :, 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748

    if cfg.isp_sharpen_amount > 0.0:
        sh_sig = max(0.6, cfg.isp_sharpen_sigma * res_scale)
        detail = y - gaussian_filter(y, sigma=sh_sig)
        th = cfg.isp_sharpen_threshold
        # Soft coring: flat noise below the threshold is left alone, edges get the full boost
        a = np.abs(detail)
        gate = np.clip((a - th) / (2.0 * th), 0.0, 1.0)
        detail = np.clip(detail * gate, -cfg.isp_sharpen_clamp, cfg.isp_sharpen_clamp)
        y = y + cfg.isp_sharpen_amount * detail

    # Residual noise after NR: correlated luma grain, stronger in shadows, and soft chroma blotches
    n_sig = max(0.4, cfg.residual_noise_sigma_px * res_scale)
    dn = np.float32(1.0 / 255.0)
    shade = np.clip((y - 0.12) / 0.55, 0.0, 1.0)
    luma_dn = cfg.residual_noise_shadow_dn + (cfg.residual_noise_bright_dn - cfg.residual_noise_shadow_dn) * shade
    y = y + _gauss_noise_field(rng, y.shape, n_sig) * luma_dn * dn
    c_sig = max(1.0, cfg.chroma_blotch_sigma_px * res_scale)
    cb = cb + _gauss_noise_field(rng, y.shape, c_sig) * np.float32(cfg.chroma_blotch_dn) * dn
    cr = cr + _gauss_noise_field(rng, y.shape, c_sig) * np.float32(cfg.chroma_blotch_dn) * dn

    if cfg.chroma_soft_sigma > 0.0:
        cs = max(0.45, cfg.chroma_soft_sigma * res_scale)
        cb = gaussian_filter(cb, sigma=cs)
        cr = gaussian_filter(cr, sigma=cs)

    out_r = y + 1.5748 * cr
    out_b = y + 1.8556 * cb
    out_g = (y - 0.2126 * out_r - 0.0722 * out_b) / 0.7152
    return np.clip(np.stack([out_r, out_g, out_b], axis=-1), 0.0, 1.0).astype(np.float32)


def process_hdr_frame(
    hdr_rgb: np.ndarray,
    frame_seed: int = 0,
    ae_ev_offset: float = 0.0,
    awb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
    black: float = 0.0,
    rolling_shutter_deltas: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    camera_axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    cfg: CameraPostConfig = DEFAULT_POST_CONFIG,
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Transform a linear float32 HDR image (H, W, 3) into an 8-bit head-cam frame.
    `ae_ev_offset`, `awb_gains` and `black` are the device's 3A state for this frame (auto_exposure.py).
    `alpha` is the render's geometry coverage (H, W); where given, only pixels that are actually sky get the sky
    colour handling, so hazy blue towers and walls never do."""
    h, w, _ = hdr_rgb.shape
    res_scale = w / 1920.0
    hdr = np.maximum(hdr_rgb.astype(np.float32, copy=False), 0.0)

    maps = _get_optics_maps(h, w, cfg)

    # 1. EIS crop + barrel distortion + the rolling-shutter skew EIS leaves uncorrected
    if rolling_shutter_deltas is not None:
        dyaw_r, dpitch_r, droll_r = rolling_shutter_deltas
        fx_px = np.float32((cfg.lens_mm / cfg.sensor_w_mm) * w)
        dx_c = maps["xx"] - maps["cx"]
        dy_c = maps["yy"] - maps["cy"]
        rs_x = (fx_px + (dx_c * dx_c) / fx_px) * dyaw_r[:, None] - dy_c * droll_r[:, None]
        rs_y = -(fx_px + (dy_c * dy_c) / fx_px) * dpitch_r[:, None] + dx_c * droll_r[:, None]
        max_shift = np.float32(0.085 * w)
        rs_x = np.clip(rs_x, -max_shift, max_shift)
        rs_y = np.clip(rs_y, -max_shift, max_shift)
        ry, rx = maps["ry"] + rs_y, maps["rx"] + rs_x
        gy, gx = maps["gy"] + rs_y, maps["gx"] + rs_x
        by, bx = maps["by"] + rs_y, maps["bx"] + rs_x
    else:
        ry, rx = maps["ry"], maps["rx"]
        gy, gx = maps["gy"], maps["gx"]
        by, bx = maps["by"], maps["bx"]

    warped = np.empty_like(hdr)
    warped[:, :, 0] = map_coordinates(hdr[:, :, 0], [ry, rx], order=1, mode="nearest")
    warped[:, :, 1] = map_coordinates(hdr[:, :, 1], [gy, gx], order=1, mode="nearest")
    warped[:, :, 2] = map_coordinates(hdr[:, :, 2], [by, bx], order=1, mode="nearest")
    sky_mask = None
    if alpha is not None and float(alpha.min()) < 0.999:
        a_w = map_coordinates(np.clip(alpha.astype(np.float32), 0.0, 1.0), [gy, gx], order=1, mode="nearest")
        sky_mask = gaussian_filter(1.0 - a_w, sigma=max(0.6, 1.2 * res_scale))

    # 2. Spatially varying optical softness (crisp centre, softer corners)
    c_sig = cfg.mtf_center_sigma * res_scale
    if c_sig >= 0.18:
        for c in range(3):
            warped[:, :, c] = gaussian_filter(warped[:, :, c], sigma=c_sig)
    if cfg.corner_soft_weight > 0.0:
        s_sig = max(0.55, cfg.mtf_corner_sigma * res_scale)
        soft = np.empty_like(warped)
        for c in range(3):
            soft[:, :, c] = gaussian_filter(warped[:, :, c], sigma=s_sig)
        cw = maps["corner_w"][:, :, None]
        warped = warped * (1.0 - cw) + soft * cw

    # 3. Axial purple fringing on dark detail against bright sky
    warped = _apply_purple_fringing(warped, maps["fringe_r"], res_scale, cfg.purple_fringe_strength)

    # 4. Vignetting + asymmetric corner colour shading
    warped *= maps["vig"][:, :, None] * maps["shading"]

    # 5. Sun-direction veiling glare & faint ghosts
    if camera_axes is not None:
        warped = _apply_sun_veiling_glare(warped, camera_axes, maps, cfg)

    # 6. Exposure and white balance from the 3A loop
    gain_ev = float(2.0 ** (cfg.base_ev + ae_ev_offset))
    awb = np.array(awb_gains, dtype=np.float32)
    exposed = warped * (gain_ev * awb[None, None, :])

    # 7. Raw sensor shot & read noise (mostly removed again by the ISP NR)
    rng = np.random.default_rng(100003 + frame_seed * 7919)
    lum_est = np.maximum(0.2126 * exposed[:, :, 0] + 0.7152 * exposed[:, :, 1] + 0.0722 * exposed[:, :, 2], 0.0)
    sigma_luma = cfg.read_noise_luma + cfg.shot_noise * np.sqrt(lum_est)
    exposed = np.maximum(
        exposed
        + rng.standard_normal((h, w), dtype=np.float32)[:, :, None] * sigma_luma[:, :, None]
        + rng.standard_normal((h, w, 3), dtype=np.float32) * cfg.read_noise_chroma,
        0.0,
    )

    # 8. Clipped speculars bloom into soft discs
    exposed = _apply_specular_bloom(exposed, cfg, res_scale)

    # 9. Tone and colour (black level follows the metered floor, scaled by the same exposure gain)
    srgb = _consumer_tone(exposed, black * float(2.0 ** ae_ev_offset), cfg, sky_mask)

    # 10. ISP NR, sharpening, residual noise and chroma
    srgb = _apply_isp(srgb, cfg, res_scale, rng)

    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def load_exr_rgb_alpha(exr_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a linear float32 OpenEXR image via Blender's native bpy.data.images into top-down (H, W, 3) RGB and
    (H, W) alpha. The render's alpha is geometry coverage (0 where only sky is visible); frames written before alpha
    was kept read as 1 everywhere."""
    import bpy

    img = bpy.data.images.load(exr_path, check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))[::-1, :, :]
        return np.ascontiguousarray(arr[:, :, :3]), np.ascontiguousarray(arr[:, :, 3])
    finally:
        bpy.data.images.remove(img)


def load_exr_via_bpy(exr_path: str) -> np.ndarray:
    """Load a linear float32 OpenEXR image into (H, W, 3) top-down RGB."""
    return load_exr_rgb_alpha(exr_path)[0]


def save_rgb_png(rgb_u8: np.ndarray, out_path: str) -> None:
    Image.fromarray(rgb_u8, mode="RGB").save(out_path, format="PNG")
