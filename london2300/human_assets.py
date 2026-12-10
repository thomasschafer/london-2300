"""Auto-downloader and cache manager for CC0 MakeHuman / MPFB2 human assets and unrestricted
CMU Motion Capture Database BVH walking/idle clips.

All downloaded assets live under `assets/makehuman/` and `assets/cmu_mocap/` (gitignored) and are
fetched automatically on first use so the code runs identically on macOS and fresh Linux GPU hosts.

Licences:
- MakeHuman base mesh, morph targets, rigs, skin weights, and official system/community asset packs:
  CC0 1.0 Universal (Public Domain) — https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.ASSETS.md
- CMU Graphics Lab Motion Capture Database (MotionBuilder BVH conversion by Bruce Hahne, hosted at
  https://github.com/una-dinosauria/cmu-mocap): free for research and commercial use with no restrictions.
"""

from __future__ import annotations

import io
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import requests

from .config import ASSETS_DIR

MH_DIR = os.path.join(ASSETS_DIR, "makehuman")
CMU_DIR = os.path.join(ASSETS_DIR, "cmu_mocap")

MPFB_TAG = "v2.0.18"
MPFB_RAW_BASE = f"https://raw.githubusercontent.com/makehumancommunity/mpfb2/{MPFB_TAG}/src/mpfb/data"

# Core CC0 base mesh, metadata, rig, weights, and macrodetail morph targets from MPFB2
MPFB_CORE_FILES: list[str] = [
    "3dobjs/base.obj",
    "mesh_metadata/basemesh_vertex_groups.json",
    "rigs/standard/rig.game_engine.json",
    "rigs/standard/weights.game_engine.json",
    "targets/macrodetails/macro.json",
]

# Ethnicity x Sex x Age morph targets (all CC0)
for _race in ("african", "asian", "caucasian"):
    for _sex in ("female", "male"):
        for _age in ("young", "old", "child"):
            MPFB_CORE_FILES.append(f"targets/macrodetails/{_race}-{_sex}-{_age}.target.gz")

# Universal build (weight x muscle) morph targets for varied body shapes (slim, average, stocky, athletic)
for _sex in ("female", "male"):
    for _age in ("young", "old"):
        for _musc in ("minmuscle", "averagemuscle", "maxmuscle"):
            for _wt in ("minweight", "averageweight", "maxweight"):
                MPFB_CORE_FILES.append(f"targets/macrodetails/universal-{_sex}-{_age}-{_musc}-{_wt}.target.gz")
    MPFB_CORE_FILES.append(f"targets/macrodetails/universal-{_sex}-child-averagemuscle-averageweight.target.gz")
    for _age in ("young", "old"):
        for _ht in ("minheight", "maxheight"):
            MPFB_CORE_FILES.append(
                f"targets/macrodetails/height/{_sex}-{_age}-averagemuscle-averageweight-{_ht}.target.gz"
            )

# Official MakeHuman 100% CC0 asset packs (primary + mirror)
MH_PACKS: dict[str, list[str]] = {
    "makehuman_system_assets": [
        "https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
        "https://files2.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
    ],
    "shirts01": [
        "https://files.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip",
        "https://files2.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip",
    ],
    "pants01": [
        "https://files.makehumancommunity.org/asset_packs/pants01/pants01_cc0.zip",
        "https://files2.makehumancommunity.org/asset_packs/pants01/pants01_cc0.zip",
    ],
    "dress01": [
        "https://files.makehumancommunity.org/asset_packs/dress01/dress01_cc0.zip",
        "https://files2.makehumancommunity.org/asset_packs/dress01/dress01_cc0.zip",
    ],
    "glasses01": [
        "https://files.makehumancommunity.org/asset_packs/glasses01/glasses01_cc0.zip",
        "https://files2.makehumancommunity.org/asset_packs/glasses01/glasses01_cc0.zip",
    ],
}

# Only extract useful folders/assets from each pack (skip unrelated fantasy/costume files to keep cache lean)
MH_PACK_KEEP: dict[str, tuple[str, ...] | None] = {
    "makehuman_system_assets": (
        "skins/",
        "hair/",
        "eyebrows/",
        "eyelashes/",
        "eyes/",
        "clothes/female_casualsuit",
        "clothes/female_elegantsuit",
        "clothes/female_sportsuit",
        "clothes/male_casualsuit",
        "clothes/male_elegantsuit",
        "clothes/male_worksuit",
        "clothes/shoes",
        "clothes/fedora",
    ),
    "shirts01": (
        "clothes/namuhekam_male_polo_shirt/",
        "clothes/toigo_basic_tucked_t-shirt/",
        "clothes/toigo_camisole_top/",
        "clothes/toigo_bodice-style_top/",
        "clothes/elvs_crude_t-shirt_male/",
        "clothes/joepal_crude_t-shirt_female/",
    ),
    "pants01": (
        "clothes/cortu_cargo_pants/",
        "clothes/toigo_harem_pants/",
        "clothes/toigo_wool_pants/",
        "clothes/cortu_jeans_shorts/",
    ),
    "dress01": (
        "clothes/mindfront_kimono/",
        "clothes/toigo_shift_dress/",
        "clothes/toigo_halter_dress_midi/",
        "clothes/toigo_halter_dress_knee_length/",
        "clothes/toigo_dress_with_tiered_skirt/",
        "clothes/wdg_mycenaean_tunic/",
    ),
    "glasses01": (
        "clothes/kwnet_at_optical_glasses/",
        "clothes/frankyaye_glasses_library_male/",
        "clothes/spamrakuen_tbm_glasses_frames_01/",
    ),
}

# Unrestricted CMU Motion Capture Database walking & natural gait BVH clips (different subjects/styles)
CMU_BVH_CLIPS: dict[str, str] = {
    "walk_normal_07_01": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/007/07_01.bvh",
    "walk_normal_07_02": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/007/07_02.bvh",
    "walk_brisk_07_03": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/007/07_03.bvh",
    "walk_casual_08_01": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/008/08_01.bvh",
    "walk_casual_08_02": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/008/08_02.bvh",
    "walk_steady_35_01": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/035/35_01.bvh",
    "walk_relaxed_39_01": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/039/39_01.bvh",
    "walk_relaxed_39_02": "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/039/39_02.bvh",
}

_HEADERS = {"User-Agent": "london-2300-scene-builder/1.0"}


def _download_file(url: str, dst: str, timeout: int = 60) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = requests.get(url, headers=_HEADERS, timeout=timeout)
    r.raise_for_status()
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(r.content)
    os.replace(tmp, dst)


def _download_and_extract_pack(pack_name: str, urls: list[str], keep_prefixes: tuple[str, ...] | None) -> None:
    marker = os.path.join(MH_DIR, "packs", f".done_{pack_name}")
    if os.path.exists(marker):
        return
    os.makedirs(os.path.join(MH_DIR, "packs"), exist_ok=True)
    last_err: Exception | None = None
    data: bytes | None = None
    for u in urls:
        try:
            print(f"Downloading CC0 MakeHuman pack '{pack_name}' from {u}...", flush=True)
            r = requests.get(u, headers=_HEADERS, timeout=180)
            r.raise_for_status()
            data = r.content
            break
        except Exception as exc:
            last_err = exc
    if data is None:
        raise RuntimeError(f"Failed to download MakeHuman pack {pack_name}: {last_err}")

    out_root = os.path.join(MH_DIR, "packs")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = []
        for m in zf.namelist():
            if m.endswith("/"):
                continue
            # Normalize leading folder if any
            if keep_prefixes is None or any(m.startswith(p) or f"/{p}" in m for p in keep_prefixes):
                members.append(m)
        zf.extractall(out_root, members)
    with open(marker, "w") as f:
        f.write("ok\n")


def ensure_human_assets() -> tuple[str, str]:
    """Ensure all CC0 MakeHuman base/morph/pack assets and CMU BVH mocap clips are cached locally.
    Returns `(mh_dir, cmu_dir)`."""
    # 1. Core MPFB2 CC0 data files (parallel download for speed on fresh Runpod hosts)
    missing_core = [
        (f"{MPFB_RAW_BASE}/{rel}", os.path.join(MH_DIR, "core", rel))
        for rel in MPFB_CORE_FILES
        if not os.path.exists(os.path.join(MH_DIR, "core", rel))
    ]
    if missing_core:
        print(f"Downloading {len(missing_core)} CC0 MakeHuman core/morph files...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_download_file, u, dst) for u, dst in missing_core]
            for fut in futs:
                fut.result()

    # 2. Official MakeHuman CC0 asset packs
    for pack_name, urls in MH_PACKS.items():
        _download_and_extract_pack(pack_name, urls, MH_PACK_KEEP.get(pack_name))

    # 3. Unrestricted CMU BVH motion-capture walk clips
    missing_cmu = [
        (url, os.path.join(CMU_DIR, f"{name}.bvh"))
        for name, url in CMU_BVH_CLIPS.items()
        if not os.path.exists(os.path.join(CMU_DIR, f"{name}.bvh"))
    ]
    if missing_cmu:
        print(f"Downloading {len(missing_cmu)} CMU Motion Capture BVH walk clips...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_download_file, u, dst) for u, dst in missing_cmu]
            for fut in futs:
                fut.result()

    return MH_DIR, CMU_DIR
