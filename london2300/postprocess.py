"""Authentic head-mounted device (smart glasses / head-cam) optical, sensor & ISP post-processing pipeline.

Operates on linear scene-referred HDR float32 frames (straight from Cycles via OpenEXR):
  1. 15 mm equivalent wide-angle optics (13.2 mm raw capture -> ~10.5% EIS crop margin + mild barrel
     distortion + per-row 17.5 ms rolling-shutter rotational homography)
  2. Spatially varying optical corner softness (~60% of centre sharpness), natural cos^4 vignetting,
     and subtle asymmetric chief-ray-angle (CRA) corner colour shading
  3. Axial purple fringing on dark high-contrast detail adjacent to bright sky (replacing simple radial CA)
  4. Sun-direction-aware veiling glare & faint internal lens ghosts (gated by actual visible sky)
  5. 2nd-order slightly underdamped Auto-Exposure (realistic overshoot & micro-hunting) + lagging Auto
     White Balance (AWB) — both deterministic from trajectory for distributed GPU workers and
     image-measured for full-sequence previews
  6. Small-sensor CMOS photon shot & read noise -> local computational tone mapping -> true black point
     near 0 -> punchier consumer camera saturation (cyan-blue sky, yellow-green foliage)
  7. Small-sensor ISP edge-preserving spatial noise reduction (smearing fine low-contrast texture while
     preserving high-contrast edges) + strong ISP luma sharpening with visible subtle halos + 4:2:0 chroma softness.

Pure NumPy + SciPy + Pillow: ~0.6-0.9 s/frame at 1080p, 100% deterministic per frame for distributed
Runpod workers. Whole-sequence temporal NR, rare capture glitches, and the 12 Mbps GOP-30 device codec
pass live in `london2300/video_post.py` (called by both `assemble.sh` and `render.py preview`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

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
    # Base linear exposure calibration before AE offset (unified MULTIPLE_SCATTERING June sky + 3:1 sun/sky)
    base_ev: float = -1.02
    # Pre-ISP raw CMOS sensor noise (fed into edge-preserving ISP NR, NOT stamped raw on top of output!)
    shot_noise: float = 0.0062
    read_noise_luma: float = 0.0024
    read_noise_chroma: float = 0.0018
    # Local tone mapping & consumer colour punch
    local_tm_strength: float = 0.19
    black_point_cut: float = 0.0015
    white_point: float = 2.40
    saturation_boost: float = 1.15
    # Small-sensor ISP edge-preserving spatial NR (smears fine low-contrast texture, preserves edges)
    isp_nr_strength: float = 0.70
    isp_nr_sigma: float = 1.15
    isp_nr_edge_thresh: float = 0.044
    # Strong small-sensor ISP luma sharpening with visible subtle halos on high-contrast edges
    isp_sharpen_amount: float = 0.66
    isp_sharpen_sigma: float = 1.25
    isp_sharpen_clamp: float = 0.20
    # 4:2:0 video chroma softness + faint spatially correlated residual micro-texture (prevents 8-bit banding)
    chroma_soft_sigma: float = 0.85
    correlated_dither: float = 0.0022


DEFAULT_POST_CONFIG = CameraPostConfig()


def compute_shutter_sec(ae_ev_offset: float) -> float:
    """Drive shutter speed directly from auto-exposure EV (~1/500-1/2000 s in June daylight).

    Bright sunlit views (ae_ev ~ 0.0-0.4) expose at ~1/1250-1/1800 s (virtually zero motion blur,
    staccato pans); shaded streets (ae_ev ~ 1.0-1.5) drop to ~1/500-1/750 s.
    """
    shutter = (1.0 / 1800.0) * (2.0 ** (float(ae_ev_offset) * 1.20))
    return float(np.clip(shutter, 1.0 / 2400.0, 1.0 / 250.0))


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


def _measure_scene_ev_target(hdr: np.ndarray, base_ev: float, target_mid: float = 0.26) -> float:
    """Estimate the auto-exposure EV offset a smart-glasses camera wants for linear HDR frame `hdr`.
    Uses centre-weighted log-average luminance + highlight protection so shaded streets retain
    readable midtones (~95-125/255) without blowing out sunlit plazas."""
    sub = hdr[::8, ::8, :]
    lum = np.maximum(0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2], 1e-4)
    lum = lum * (2.0 ** base_ev)

    sh, sw = lum.shape
    yy, xx = np.mgrid[0:sh, 0:sw]
    ny = (yy / max(sh - 1, 1) - 0.56) * 2.0
    nx = (xx / max(sw - 1, 1) - 0.50) * 2.0
    wt = np.exp(-1.1 * (nx * nx + ny * ny))
    wt /= np.sum(wt)

    log_mean = float(np.exp(np.sum(wt * np.log(lum))))
    p95 = float(np.percentile(lum, 95))
    eff_lum = 0.84 * log_mean + 0.16 * min(p95 * 0.24, 0.55)
    ev = math.log2(target_mid / max(eff_lum, 1e-4))
    return max(-0.75, min(1.65, ev * 0.90))


def _measure_scene_awb_target(hdr: np.ndarray) -> tuple[float, float, float]:
    """Estimate target Auto White Balance RGB gains (relative to nominal June sun/sky balance).

    Real small-sensor AWB subtly warms cool blue-lit shaded streets and cools warm sunlit stone,
    clamped to conservative hardware authority so open shade stays authentically cool while
    transitions between shade, sunlit stone and blue sky exhibit real AWB shift & lag.
    """
    sub = hdr[::8, ::8, :]
    # Focus on mid-tones (ignore clipped sky and near-black crevices)
    lum = 0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2]
    p15 = float(np.percentile(lum, 15))
    p85 = float(np.percentile(lum, 85))
    mask = (lum >= max(p15, 0.01)) & (lum <= max(p85, 0.05))
    if np.count_nonzero(mask) < 16:
        return (1.0, 1.0, 1.0)

    mr = float(np.mean(sub[:, :, 0][mask]))
    mg = float(np.mean(sub[:, :, 1][mask]))
    mb = float(np.mean(sub[:, :, 2][mask]))
    # Partial grey-world correction (~28% strength — real cameras preserve warm/cool daylight mood!)
    # Nominal daylight neutral ratio for our unified sky/stone scene is roughly (1.06, 1.00, 0.96)
    r_err = (mg * 1.04) / max(mr, 1e-4)
    b_err = (mg * 0.96) / max(mb, 1e-4)
    rg = float(np.clip(1.0 + 0.28 * (r_err - 1.0), 0.94, 1.07))
    bg = float(np.clip(1.0 + 0.28 * (b_err - 1.0), 0.91, 1.06))
    # Normalise luminance gain to 1.0 so AWB never fights AE
    norm = 0.2126 * rg + 0.7152 * 1.0 + 0.0722 * bg
    return (rg / norm, 1.0 / norm, bg / norm)


def compute_lagged_ae_sequence(
    ev_targets: list[float],
    dt: float,
    wn: float = 3.0,
    zeta: float = 0.60,
    hunt_amp: float = 0.022,
) -> list[float]:
    """2nd-order slightly underdamped AE control loop with realistic overshoot (~9%) and subtle hunting."""
    if not ev_targets:
        return []
    # Integrate with small internal substeps for numerical stability even at --step 3 (dt = 0.1 s)
    sub = max(1, int(math.ceil(dt / 0.01)))
    h = dt / sub
    cur = float(ev_targets[0])
    vel = 0.0
    out = [cur]
    t_acc = 0.0
    for i in range(1, len(ev_targets)):
        tgt_prev = float(ev_targets[i - 1])
        tgt_curr = float(ev_targets[i])
        for s in range(sub):
            frac = (s + 1) / sub
            tgt = tgt_prev + (tgt_curr - tgt_prev) * frac
            acc = (wn * wn) * (tgt - cur) - 2.0 * zeta * wn * vel
            vel += acc * h
            cur += vel * h
            t_acc += h
        # Tiny consumer AE step-quantisation / hunting ripple when exposure is adjusting
        activity = min(1.0, abs(vel) * 1.8 + abs(tgt_curr - cur) * 2.5)
        hunt = hunt_amp * (0.35 + 0.65 * activity) * math.sin(2.0 * math.pi * 1.35 * t_acc + 0.4)
        out.append(float(np.clip(cur + hunt, -0.85, 1.75)))
    return out


def compute_lagged_awb_sequence(
    awb_targets: list[tuple[float, float, float]],
    dt: float,
    tau_sec: float = 2.0,
) -> list[tuple[float, float, float]]:
    """Causal 1st-order lagging Auto White Balance filter (tau ~ 2.0 s)."""
    if not awb_targets:
        return []
    alpha = 1.0 - math.exp(-dt / max(tau_sec, 1e-3))
    cur = list(awb_targets[0])
    out = [tuple(cur)]
    for tgt in awb_targets[1:]:
        for c in range(3):
            cur[c] += (tgt[c] - cur[c]) * alpha
        out.append((cur[0], cur[1], cur[2]))
    return out


def _interp_keys(keys: list[tuple[float, float]], tt: float) -> float:
    if tt <= keys[0][0]:
        return keys[0][1]
    for i in range(len(keys) - 1):
        t0, v0 = keys[i]
        t1, v1 = keys[i + 1]
        if tt <= t1:
            u = (tt - t0) / max(t1 - t0, 1e-6)
            return v0 + (v1 - v0) * u
    return keys[-1][1]


def compute_trajectory_ae_ev(t_sec: float, clip: str = "A") -> float:
    """Deterministic 2nd-order lagging AE curve (with overshoot & subtle hunting) calibrated to each clip's
    15 mm linear HDR scene brightness transitions so distributed Runpod renders match sequence AE."""
    clip_u = clip.upper()
    if clip_u == "A":
        # Calibrated directly against Clip A 15 mm linear HDR EXRs (preview pass)
        keys = [
            (0.0, -0.23),
            (1.5, -0.22),
            (2.9, -0.49),  # Glance down at bright sunlit paving
            (4.4, -0.19),
            (5.9, +0.19),  # Royal Exchange across Bank junction
            (7.3, +0.03),  # Eastern Skyline look-up
            (8.8, +0.03),
            (10.3, +0.27), # Sideways check past Cornhill
            (11.7, +0.05),
            (13.2, +0.09), # Mansion House portico
            (14.7, +0.11),
            (16.1, -0.25),
            (17.6, -0.47), # Sidestep & glance down on sunlit street
            (19.1, -0.16),
            (20.5, -0.10),
            (22.0, -0.12),
            (23.5, +0.10),
            (24.9, +0.13),
            (26.4, +0.37), # Poultry closing view
            (28.0, +0.33),
        ]
    elif clip_u == "B":
        # Calibrated directly against Clip B 15 mm linear HDR EXRs (preview pass)
        keys = [
            (0.0, +0.96),  # Shaded Cheapside east
            (1.5, +0.98),
            (2.9, +0.93),
            (4.4, +0.63),
            (5.9, +0.86),
            (7.3, +0.56),  # St Mary-le-Bow steeple look-up
            (8.8, +0.56),
            (10.3, +1.17), # Back down into Cheapside canyon
            (11.7, +0.23), # Side check across sunlit north facade
            (13.2, +1.27), # St Mary-le-Bow doorway & Bow Churchyard shade
            (14.7, +1.27),
            (16.1, +0.38),
            (17.6, +0.47),
            (19.1, +0.65), # Cheapside skyline look-up
            (20.5, +0.25),
            (22.0, +0.71),
            (23.5, +0.78),
            (25.0, +0.86), # Closing view west down Cheapside
        ]
    elif clip_u == "C":
        # Calibrated directly against Clip C 15 mm linear HDR EXRs (preview pass)
        keys = [
            (0.0, +1.10),  # Dappled shade approaching NE Churchyard Gate
            (1.5, +1.16),
            (2.9, +1.01),
            (4.4, +0.52),
            (5.9, +0.94),
            (7.3, +0.48),  # Northern/Eastern vertical city look-up
            (8.8, +0.69),
            (10.3, +1.14),
            (11.7, +0.05), # Stepping into sunlit churchyard
            (13.2, +0.01),
            (14.7, -0.08),
            (16.1, +0.13), # Sunlit churchyard gardens
            (17.6, -0.44), # Sidestep & glance down on bright path
            (19.1, +0.17),
            (20.5, +0.19),
            (22.0, +0.27), # St Paul's close approach
            (23.5, +0.36),
            (24.9, +0.29),
            (26.4, +0.08), # Final St Paul's Dome climax
            (28.0, +0.08),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    t_clamped = max(0.0, float(t_sec))
    dt = 0.01
    wn = 3.0
    zeta = 0.60
    cur = keys[0][1]
    vel = 0.0
    n_steps = int(round(t_clamped / dt))
    for k in range(1, n_steps + 1):
        tgt = _interp_keys(keys, k * dt)
        acc = (wn * wn) * (tgt - cur) - 2.0 * zeta * wn * vel
        vel += acc * dt
        cur += vel * dt
    activity = min(1.0, abs(vel) * 1.8 + abs(_interp_keys(keys, t_clamped) - cur) * 2.5)
    hunt = 0.022 * (0.35 + 0.65 * activity) * math.sin(2.0 * math.pi * 1.35 * t_clamped + 0.4)
    return float(np.clip(cur + hunt, -0.85, 1.75))


def compute_trajectory_awb_gains(t_sec: float, clip: str = "A") -> tuple[float, float, float]:
    """Deterministic lagging Auto White Balance RGB gains (tau ~ 2.0 s) calibrated directly against
    each clip's 15 mm EXR AWB profile so distributed Runpod renders match sequence AWB lag seamlessly."""
    clip_u = clip.upper()
    if clip_u == "A":
        # Measured (t, r_gain, b_gain) targets from Clip A 15 mm EXRs
        rb_keys = [
            (0.0, 0.983, 1.057),
            (4.4, 0.985, 1.050),
            (5.9, 0.989, 1.044),
            (7.3, 1.022, 0.974),  # Sky-heavy eastern look-up -> AWB warms R / cools B with lag
            (8.8, 1.022, 0.976),
            (10.3, 0.986, 1.028),
            (13.2, 0.982, 1.034),
            (16.1, 0.979, 1.051),
            (23.5, 0.977, 1.061),
            (28.0, 0.975, 1.056),
        ]
    elif clip_u == "B":
        rb_keys = [
            (0.0, 0.960, 1.066),
            (5.9, 0.962, 1.065),
            (7.3, 1.015, 0.952),  # St Mary-le-Bow steeple against blue sky
            (8.8, 1.013, 0.953),
            (10.3, 0.972, 1.043),
            (11.7, 0.963, 1.065),
            (13.2, 0.971, 1.042),
            (16.1, 0.960, 1.066),
            (19.1, 0.949, 1.069),
            (25.0, 0.964, 1.064),
        ]
    elif clip_u == "C":
        rb_keys = [
            (0.0, 1.022, 1.048),
            (2.9, 1.011, 1.051),
            (5.9, 0.990, 1.057),
            (8.8, 1.002, 1.054),
            (11.7, 0.997, 1.047),
            (14.7, 1.002, 1.016),
            (17.6, 0.977, 1.061),
            (20.5, 1.017, 0.992),
            (23.5, 0.991, 1.057),
            (24.9, 1.022, 0.987),
            (26.4, 1.040, 0.956),  # Dome against bright blue sky
            (28.0, 1.039, 0.958),
        ]
    else:
        raise ValueError(f"Unknown clip '{clip}'")

    r_keys = [(k[0], k[1]) for k in rb_keys]
    b_keys = [(k[0], k[2]) for k in rb_keys]

    t_clamped = max(0.0, float(t_sec))
    dt = 0.02
    tau = 2.0
    alpha = 1.0 - math.exp(-dt / tau)
    cur_r = r_keys[0][1]
    cur_b = b_keys[0][1]
    n_steps = int(round(t_clamped / dt))
    for k in range(1, n_steps + 1):
        tt = k * dt
        cur_r += (_interp_keys(r_keys, tt) - cur_r) * alpha
        cur_b += (_interp_keys(b_keys, tt) - cur_b) * alpha

    norm = 0.2126 * cur_r + 0.7152 * 1.0 + 0.0722 * cur_b
    return (cur_r / norm, 1.0 / norm, cur_b / norm)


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


def _small_sensor_tonemap(linear_rgb: np.ndarray, cfg: CameraPostConfig) -> np.ndarray:
    """Small-sensor computational tone mapping:
    - Local tone mapping (fast downsampled log-luminance adaptation keeping shadows open & local contrast crisp)
    - True black point near 0 (no lifted grey shadow floor!)
    - Consumer camera colour matrix + richer saturation (cyan-blue sky, yellow-green foliage)
    - Extended Reinhard highlight roll-off with clean sky desaturation near white_point."""
    h, w, _ = linear_rgb.shape

    # 1. Consumer small-sensor colour matrix (clean separation of warm stone, cyan-blue sky & summer foliage)
    r = linear_rgb[:, :, 0]
    g = linear_rgb[:, :, 1]
    b = linear_rgb[:, :, 2]
    cm_r = 1.065 * r - 0.045 * g - 0.015 * b
    cm_g = -0.025 * r + 1.050 * g - 0.020 * b
    cm_b = -0.028 * r - 0.022 * g + 1.065 * b
    rgb = np.maximum(np.stack([cm_r, cm_g, cm_b], axis=-1), 0.0)

    # 2. Local tone mapping (computational HDR feel: gently compresses global contrast, preserves local punch)
    lum = np.maximum(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2], 1e-4)
    if cfg.local_tm_strength > 0.0 and min(h, w) >= 64:
        # Compute broad low-frequency luminance field at 4x downsample for speed (<6 ms at 1080p)
        ds = 4
        lum_ds = lum[::ds, ::ds]
        log_ds = np.log(np.maximum(lum_ds, 1e-4))
        sig_ds = max(3.0, 0.045 * min(h, w) / ds)
        log_base_ds = gaussian_filter(log_ds, sigma=sig_ds)
        # Upsample cleanly back to (h, w)
        zy = h / log_base_ds.shape[0]
        zx = w / log_base_ds.shape[1]
        log_base = zoom(log_base_ds, (zy, zx), order=1)[:h, :w]
        med_log = float(np.median(log_base_ds))
        # Pull extreme large-scale dark/bright regions slightly toward local midtone while leaving fine detail intact
        local_gain = np.exp(-cfg.local_tm_strength * (log_base - med_log))
        local_gain = np.clip(local_gain, 0.76, 1.34).astype(np.float32)
        rgb = rgb * local_gain[:, :, None]
        lum = lum * local_gain

    # 3. Highlight desaturation before clipping (bright sky peaks wash cleanly toward white)
    desat = np.clip((lum - 0.90) / max(cfg.white_point - 0.80, 0.5), 0.0, 1.0)
    desat = (desat * desat * 0.76).astype(np.float32)
    rgb = rgb * (1.0 - desat[:, :, None]) + lum[:, :, None] * desat[:, :, None]

    # 4. True black point near 0 (removes haze/veiling DC floor from deepest crevices)
    if cfg.black_point_cut > 0.0:
        rgb = np.maximum(rgb - cfg.black_point_cut, 0.0)

    # 5. Extended Reinhard tone curve reaching 1.0 cleanly at white_point
    inv_w2 = 1.0 / (cfg.white_point * cfg.white_point)
    mapped = (rgb * (1.0 + rgb * inv_w2)) / (1.0 + rgb)
    mapped = np.clip(mapped, 0.0, 1.0)

    # 6. sRGB transfer + snappy consumer-camera contrast S-curve (crisp dark toe, punchy midtones)
    srgb = np.where(
        mapped <= 0.0031308,
        mapped * 12.92,
        1.055 * np.power(np.maximum(mapped, 1e-7), 1.0 / 2.4) - 0.055,
    )
    srgb = np.clip(srgb, 0.0, 1.0)
    # Crisp dark-toe roll + midtone punch (keeps black point genuinely near 0)
    srgb = np.power(srgb, 1.035)
    srgb = srgb + 0.055 * np.sin(2.0 * math.pi * (srgb - 0.5)) * (srgb * (1.0 - srgb) * 4.0)
    srgb = np.clip(srgb, 0.0, 1.0)

    # 7. Richer consumer saturation (cyan-blue sky, yellow-green foliage), rolling off cleanly in near-white
    if abs(cfg.saturation_boost - 1.0) > 1e-3:
        y = 0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]
        sat_w = 1.0 + (cfg.saturation_boost - 1.0) * np.clip(1.0 - np.maximum(y - 0.75, 0.0) * 3.0, 0.25, 1.0)
        srgb = y[:, :, None] + (srgb - y[:, :, None]) * sat_w[:, :, None]

    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def _apply_isp_nr_sharpen_and_chroma(
    srgb: np.ndarray,
    cfg: CameraPostConfig,
    res_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Small-sensor smartphone / smart-glasses ISP post-stage:
    1. Edge-preserving spatial NR: smears fine low-contrast stone/foliage/shadow texture while keeping
       high-contrast edges sharp (authentic small-sensor denoiser signature instead of flat white grain).
    2. Strong ISP luma unsharp-mask sharpening with visible subtle overshoot halos on high-contrast edges.
    3. 4:2:0-style chroma softening + tiny spatially correlated micro-dither (eliminates 8-bit sky banding)."""
    # 1. Edge-preserving spatial NR
    if cfg.isp_nr_strength > 0.0:
        nr_sig = max(0.55, cfg.isp_nr_sigma * res_scale)
        s_blur = np.empty_like(srgb)
        for c in range(3):
            s_blur[:, :, c] = gaussian_filter(srgb[:, :, c], sigma=nr_sig)
        diff_sq = np.mean((srgb - s_blur) ** 2, axis=-1)
        # Smooth the edge map slightly so isolated noise peaks don't defeat NR
        edge = np.sqrt(np.maximum(gaussian_filter(diff_sq, sigma=max(0.45, 0.75 * res_scale)), 0.0))
        y_est = 0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]
        # Stronger NR in shadows/midtones (higher ISO noise), slightly gentler in bright highlights
        shadow_boost = np.clip(1.18 - 0.45 * y_est, 0.72, 1.18)
        w_nr = np.clip(cfg.isp_nr_strength * shadow_boost * np.exp(-((edge / cfg.isp_nr_edge_thresh) ** 2)), 0.0, 0.88)
        srgb = srgb * (1.0 - w_nr[:, :, None]) + s_blur * w_nr[:, :, None]

    # 2. BT.709 YCbCr strong ISP sharpening (with authentic subtle halos) + 4:2:0 chroma softness
    r, g, b = srgb[:, :, 0], srgb[:, :, 1], srgb[:, :, 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748

    if cfg.isp_sharpen_amount > 0.0:
        sh_sig = max(0.65, cfg.isp_sharpen_sigma * res_scale)
        y_blur = gaussian_filter(y, sigma=sh_sig)
        detail = y - y_blur
        # Gentle soft-thresholding suppresses sharpening of flat noise while giving crisp edges + subtle halos!
        edge_gate = np.clip((np.abs(detail) - 0.008) / 0.016, 0.0, 1.0)
        detail_clamped = np.clip(detail * edge_gate, -cfg.isp_sharpen_clamp, cfg.isp_sharpen_clamp)
        y = np.clip(y + cfg.isp_sharpen_amount * detail_clamped, 0.0, 1.0)

    if cfg.chroma_soft_sigma > 0.0:
        c_sig = max(0.45, cfg.chroma_soft_sigma * res_scale)
        cb = gaussian_filter(cb, sigma=c_sig)
        cr = gaussian_filter(cr, sigma=c_sig)

    # Very faint spatially correlated residual dither (avoids flat 8-bit sky banding without white-noise signature)
    if cfg.correlated_dither > 0.0:
        dith = gaussian_filter(rng.standard_normal(y.shape).astype(np.float32), sigma=0.75) * cfg.correlated_dither
        y = np.clip(y + dith, 0.0, 1.0)

    out_r = y + 1.5748 * cr
    out_b = y + 1.8556 * cb
    out_g = (y - 0.2126 * out_r - 0.0722 * out_b) / 0.7152
    return np.clip(np.stack([out_r, out_g, out_b], axis=-1), 0.0, 1.0).astype(np.float32)


def process_hdr_frame(
    hdr_rgb: np.ndarray,
    frame_seed: int = 0,
    ae_ev_offset: float = 0.0,
    awb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rolling_shutter_deltas: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    camera_axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    cfg: CameraPostConfig = DEFAULT_POST_CONFIG,
) -> np.ndarray:
    """Transform a linear float32 HDR image (H, W, 3) into a realistic 8-bit sRGB head-cam frame."""
    h, w, _ = hdr_rgb.shape
    res_scale = w / 1920.0
    hdr = np.maximum(hdr_rgb.astype(np.float32, copy=False), 0.0)

    maps = _get_optics_maps(h, w, cfg)

    # 1. 15 mm wide-angle barrel distortion + EIS crop + 17.5 ms per-row rolling-shutter rotational warp
    if rolling_shutter_deltas is not None:
        dyaw_r, dpitch_r, droll_r = rolling_shutter_deltas
        # Projective focal length in raw sensor pixels
        fx_px = np.float32((cfg.lens_mm / cfg.sensor_w_mm) * w)
        dx_c = maps["xx"] - maps["cx"]
        dy_c = maps["yy"] - maps["cy"]

        # Exact wide-angle rotational displacement per scanline (yaw skew, pitch stretch, roll twist)
        rs_x = (
            (fx_px + (dx_c * dx_c) / fx_px) * dyaw_r[:, None]
            - dy_c * droll_r[:, None]
        )
        rs_y = (
            -(fx_px + (dy_c * dy_c) / fx_px) * dpitch_r[:, None]
            + dx_c * droll_r[:, None]
        )
        # Keep within safe sensor bounds (our ~10.5% EIS crop margin covers normal pans & heel strikes)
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

    # 2. Spatially varying optical softness (crisp centre, corners ~60% sharpness)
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

    # 3. Axial purple fringing on dark detail against bright sky (in linear optical space!)
    warped = _apply_purple_fringing(warped, maps["fringe_r"], res_scale, cfg.purple_fringe_strength)

    # 4. Optical vignetting + subtle asymmetric corner colour shading (CRA falloff)
    warped *= maps["vig"][:, :, None] * maps["shading"]

    # 5. Sun-direction-aware veiling glare & faint internal ghosts
    if camera_axes is not None:
        warped = _apply_sun_veiling_glare(warped, camera_axes, maps, cfg)

    # 6. Lagging Auto-Exposure + Lagging Auto White Balance
    ev_total = cfg.base_ev + ae_ev_offset
    gain_ev = float(2.0 ** ev_total)
    awb = np.array(awb_gains, dtype=np.float32)
    exposed = warped * (gain_ev * awb[None, None, :])

    # 7. Raw CMOS signal-dependent shot & read noise (BEFORE ISP edge-preserving NR!)
    rng = np.random.default_rng(100003 + frame_seed * 7919)
    luma_noise = rng.standard_normal((h, w), dtype=np.float32)
    chroma_noise = rng.standard_normal((h, w, 3), dtype=np.float32)
    lum_est = np.maximum(0.2126 * exposed[:, :, 0] + 0.7152 * exposed[:, :, 1] + 0.0722 * exposed[:, :, 2], 0.0)
    sigma_luma = cfg.read_noise_luma + cfg.shot_noise * np.sqrt(lum_est)
    exposed = np.maximum(
        exposed + luma_noise[:, :, None] * sigma_luma[:, :, None] + chroma_noise * cfg.read_noise_chroma,
        0.0,
    )

    # 8. Local tone mapping, true black point near 0, highlight roll-off & consumer saturation
    srgb = _small_sensor_tonemap(exposed, cfg)

    # 9. Small-sensor ISP edge-preserving NR + strong sharpening with subtle halos + 4:2:0 chroma
    srgb = _apply_isp_nr_sharpen_and_chroma(srgb, cfg, res_scale, rng)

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
        return np.ascontiguousarray(arr[::-1, :, :])
    finally:
        bpy.data.images.remove(img)


def save_rgb_png(rgb_u8: np.ndarray, out_path: str) -> None:
    Image.fromarray(rgb_u8, mode="RGB").save(out_path, format="PNG")
