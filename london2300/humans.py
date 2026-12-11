"""Photorealistic 2300 London pedestrians built from CC0 MakeHuman / MPFB2 assets + CMU mocap.

Replaces low-poly stylized game characters with anatomically real MakeHuman meshes morphed across
varied ages (children, 20s-30s, 40s-50s, 60s-70s), ethnicities (African, Asian, Caucasian, mixed),
sexes, builds (slim, average, stocky/heavier, athletic), and heights (1.22-1.90 m):
- 18 photographic MakeHuman skin textures paired with Cycles Random Walk subsurface scattering,
  micro-pore/wrinkle bump, and natural satin roughness (zero plastic shine)
- Real textured eyeballs (cornea clearcoat + iris), eyebrows, and alpha-card hair meshes
  (10 styles, re-tinted across natural shades including silver/salt-and-pepper for older people)
- Real 3D folded MakeHuman garments (.mhclo barycentrically fitted to each morphed body) re-dyed
  in breathable 2300 summer technical-linen tones with cloth Sheen, baked fold normals/AO, and
  woven micro-texture
- Varied carried props & wearables: slim AR eyewear, wrist wearables, commuter backpacks,
  crossbody satchels, canvas totes, coffee cups, handheld phones/slates, rare multi-ribbed
  translucent summer parasols, and powered hip/knee gait-assist & back/shoulder carry exoskeletons
- Real CMU Motion Capture Database walking gaits retargeted via FK + analytical 2-bone IK with
  exact stance-foot Z=0 grounding for crisp contact shadows, plus living idle/talking/seated motion.

Local axes: figure faces -Y, left is +X, shoe soles sit at Z=0.
"""

from __future__ import annotations

import glob
import gzip
import json
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from .human_assets import ensure_human_assets
from .mocap import WalkCycle, get_walk_cycles
from .scene_utils import get_collection, link_obj

X_AXIS = Vector((1.0, 0.0, 0.0))
Y_AXIS = Vector((0.0, 1.0, 0.0))
Z_AXIS = Vector((0.0, 0.0, 1.0))

# Pure-Python parsed asset caches (independent of Blender scene resets)
_CORE_CACHE: dict | None = None
_TARGET_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_MHCLO_CACHE: dict[str, dict] = {}
_OBJ_CACHE: dict[str, dict] = {}

# Blender datablock cache (cleared by reset_library() on every scene reset)
_BL_IMG_CACHE: dict[str, bpy.types.Image] = {}

# 2300 hot-climate London summer clothing palette (linear RGB: pale linen, ecru, undyed oat,
# bone, pale sage, muted terracotta & washed technical weaves — adapted to 28-32 C London summers!)
SUMMER_TOP_COLOURS: tuple[tuple[float, float, float], ...] = (
    (0.72, 0.68, 0.60),  # pale ecru linen
    (0.66, 0.61, 0.50),  # warm undyed oat
    (0.76, 0.74, 0.69),  # sunlit bone white
    (0.46, 0.54, 0.45),  # pale sage linen
    (0.56, 0.48, 0.36),  # light sandstone flax
    (0.58, 0.32, 0.24),  # sun-washed terracotta
    (0.62, 0.48, 0.26),  # pale warm ochre
    (0.38, 0.48, 0.56),  # faded sky-linen blue
    (0.56, 0.44, 0.42),  # muted dusty clay-rose
    (0.46, 0.48, 0.46),  # pale limestone grey
    (0.34, 0.46, 0.47),  # soft celadon teal
    (0.64, 0.59, 0.49),  # raw hemp cream
)

SUMMER_BOTTOM_COLOURS: tuple[tuple[float, float, float], ...] = (
    (0.54, 0.49, 0.40),  # pale stone linen
    (0.62, 0.58, 0.49),  # light oatmeal linen
    (0.32, 0.38, 0.32),  # muted sage-olive weave
    (0.26, 0.32, 0.40),  # washed indigo-linen (NOT denim!)
    (0.44, 0.38, 0.31),  # warm taupe flax
    (0.38, 0.40, 0.41),  # cool ash-linen grey
    (0.50, 0.34, 0.26),  # faded sienna linen
    (0.24, 0.26, 0.28),  # soft slate technical weave
)

SHOE_COLOURS: tuple[tuple[float, float, float], ...] = (
    (0.58, 0.55, 0.50),  # worn off-white trainers
    (0.16, 0.11, 0.08),  # brown leather loafers
    (0.08, 0.085, 0.095), # matte charcoal trainers
    (0.32, 0.26, 0.20),  # tan suede
    (0.20, 0.24, 0.22),  # sage canvas
)

HAIR_COLOURS_YOUNG: tuple[tuple[float, float, float], ...] = (
    (0.025, 0.020, 0.018),  # jet black
    (0.065, 0.038, 0.022),  # dark espresso brown
    (0.14, 0.075, 0.038),   # warm chestnut
    (0.32, 0.21, 0.10),     # honey / dark blonde
    (0.20, 0.075, 0.032),   # natural auburn
    (0.10, 0.055, 0.030),   # medium brown
)

HAIR_COLOURS_OLD: tuple[tuple[float, float, float], ...] = (
    (0.46, 0.45, 0.43),     # soft silver-grey
    (0.62, 0.61, 0.59),     # silver-white
    (0.24, 0.22, 0.20),     # salt-and-pepper
    (0.32, 0.29, 0.26),     # warm iron-grey
)

HAIR_STYLES_F = ("bob01", "bob02", "long01", "ponytail01", "braid01", "afro01", "short01")
HAIR_STYLES_M = ("short01", "short02", "short03", "short04", "afro01")
EYE_MATERIALS = ("brown", "brownlight", "blue", "bluegreen", "green", "grey")

# A4 2300 hot-climate wardrobe (DESIGN.md): loose, layered, draped linen & technical-weave garments
# (kimono wraps, long tunics, wide cropped harem trousers, tiered linen dresses) — ZERO polo shirts,
# T-shirts, shorts, jeans, or 2020s sundresses!
OUTFITS_FEMALE: list[tuple[list[str], str]] = [
    (["mindfront_kimono", "toigo_harem_pants"], "wrap_set"),
    (["mindfront_kimono", "toigo_harem_pants"], "wrap_set"),
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
    (["toigo_dress_with_tiered_skirt"], "dress"),
    (["toigo_dress_with_tiered_skirt"], "dress"),
    (["mindfront_kimono", "toigo_wool_pants"], "wrap_set"),
]

OUTFITS_MALE: list[tuple[list[str], str]] = [
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
    (["mindfront_kimono", "toigo_harem_pants"], "wrap_set"),
    (["mindfront_kimono", "toigo_wool_pants"], "wrap_set"),
    (["wdg_mycenaean_tunic", "toigo_wool_pants"], "tunic_set"),
]

OUTFITS_WORKER: list[tuple[list[str], str]] = [
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
    (["mindfront_kimono", "toigo_wool_pants"], "wrap_set"),
]

OUTFITS_CHILD_M: list[tuple[list[str], str]] = [
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
]
OUTFITS_CHILD_F: list[tuple[list[str], str]] = [
    (["toigo_dress_with_tiered_skirt"], "dress"),
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
]
OUTFITS_FEMALE_TROUSERS: list[tuple[list[str], str]] = [
    (["wdg_mycenaean_tunic", "toigo_harem_pants"], "tunic_set"),
    (["mindfront_kimono", "toigo_harem_pants"], "wrap_set"),
    (["wdg_mycenaean_tunic", "toigo_wool_pants"], "tunic_set"),
]

GLASSES_CATALOG = (
    "kwnet_at_optical_glasses",
    "frankyaye_glasses_library_male",
    "spamrakuen_tbm_glasses_frames_01",
)
SHOES_CATALOG_M = ("shoes01", "shoes02", "shoes03", "shoes04", "shoes06")
SHOES_CATALOG_F = ("shoes01", "shoes02", "shoes04", "shoes05", "shoes06")


def reset_library() -> None:
    """Clear Blender image datablock pointers after a scene reset."""
    _BL_IMG_CACHE.clear()


# ---------- Pure-Python MakeHuman OBJ / Target / MHCLO / Rig loaders ----------

def _parse_obj(path: str) -> dict:
    cached = _OBJ_CACHE.get(path)
    if cached is not None:
        return cached
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    faces_v: list[list[int]] = []
    faces_uv: list[list[int]] = []
    with open(path, "r", errors="ignore") as f:
        for raw in f:
            if raw.startswith("v "):
                toks = raw.split()
                verts.append([float(toks[1]), float(toks[2]), float(toks[3])])
            elif raw.startswith("vt "):
                toks = raw.split()
                uvs.append([float(toks[1]), float(toks[2])])
            elif raw.startswith("f "):
                toks = raw.split()[1:]
                fv: list[int] = []
                fuv: list[int] = []
                for tok in toks:
                    parts = tok.split("/")
                    vi = int(parts[0])
                    fv.append(vi - 1 if vi > 0 else len(verts) + vi)
                    if len(parts) >= 2 and parts[1]:
                        ti = int(parts[1])
                        fuv.append(ti - 1 if ti > 0 else len(uvs) + ti)
                    else:
                        fuv.append(-1)
                if len(fv) >= 3:
                    faces_v.append(fv)
                    faces_uv.append(fuv)
    res = {
        "verts": np.array(verts, dtype=np.float64),
        "uvs": np.array(uvs, dtype=np.float64) if uvs else np.zeros((0, 2), dtype=np.float64),
        "faces_v": faces_v,
        "faces_uv": faces_uv,
    }
    _OBJ_CACHE[path] = res
    return res


def _load_core() -> dict:
    global _CORE_CACHE
    if _CORE_CACHE is not None:
        return _CORE_CACHE
    mh_dir, _ = ensure_human_assets()
    core_dir = os.path.join(mh_dir, "core")
    packs_dir = os.path.join(mh_dir, "packs")

    base_obj = _parse_obj(os.path.join(core_dir, "3dobjs", "base.obj"))
    with open(os.path.join(core_dir, "mesh_metadata", "basemesh_vertex_groups.json")) as f:
        vgroups = json.load(f)
    with open(os.path.join(core_dir, "rigs", "standard", "rig.game_engine.json")) as f:
        rig = json.load(f)
    with open(os.path.join(core_dir, "rigs", "standard", "weights.game_engine.json")) as f:
        weights_raw = json.load(f)["weights"]

    # Build dense per-vertex weight list: vert_weights[v_idx] = list of (bone_name, weight)
    n_v = len(base_obj["verts"])
    vert_weights: list[list[tuple[str, float]]] = [[] for _ in range(n_v)]
    for bname, pairs in weights_raw.items():
        for vi, wt in pairs:
            if 0 <= vi < n_v and wt > 1e-4:
                vert_weights[vi].append((bname, float(wt)))

    # Keep only actual body faces (vertices < 13380; vertices >= 13380 are helper/joint cubes)
    body_max_v = 13380
    body_faces_v = []
    body_faces_uv = []
    for fv, fuv in zip(base_obj["faces_v"], base_obj["faces_uv"]):
        if all(vi < body_max_v for vi in fv):
            body_faces_v.append(fv)
            body_faces_uv.append(fuv)

    # Pre-expand joint cube vertex index arrays for instant morphed bone positioning
    joint_indices: dict[str, np.ndarray] = {}
    for k, ranges in vgroups.items():
        if k.startswith("joint-") or k == "body":
            idxs = [i for a, b in ranges for i in range(a, b + 1)]
            joint_indices[k] = np.array(idxs, dtype=np.int64)

    _CORE_CACHE = {
        "mh_dir": mh_dir,
        "core_dir": core_dir,
        "packs_dir": packs_dir,
        "base_verts": base_obj["verts"],
        "base_uvs": base_obj["uvs"],
        "body_faces_v": body_faces_v,
        "body_faces_uv": body_faces_uv,
        "body_max_v": body_max_v,
        "rig": rig,
        "bone_names": list(rig.keys()),
        "vert_weights": vert_weights,
        "joint_indices": joint_indices,
    }
    return _CORE_CACHE


def _load_target(rel_path: str) -> tuple[np.ndarray, np.ndarray] | None:
    if rel_path in _TARGET_CACHE:
        return _TARGET_CACHE[rel_path]
    core = _load_core()
    full = os.path.join(core["core_dir"], "targets", rel_path)
    if not os.path.exists(full):
        return None
    idxs: list[int] = []
    deltas: list[list[float]] = []
    opener = gzip.open if full.endswith(".gz") else open
    with opener(full, "rt") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) >= 4:
                idxs.append(int(toks[0]))
                deltas.append([float(toks[1]), float(toks[2]), float(toks[3])])
    if not idxs:
        res = (np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64))
    else:
        res = (np.array(idxs, dtype=np.int64), np.array(deltas, dtype=np.float64))
    _TARGET_CACHE[rel_path] = res
    return res


def _apply_morphs(
    base_verts: np.ndarray,
    race: str,
    sex: str,
    age_group: str,
    weight: float,
    muscle: float,
    height_delta: float,
) -> np.ndarray:
    """Apply CC0 MakeHuman macrodetail morph targets to produce a unique anatomical body."""
    v = base_verts.copy()
    sex_w = "male" if sex == "m" else "female"

    def _add(rel: str, amt: float) -> None:
        if abs(amt) < 1e-4:
            return
        t = _load_target(rel)
        if t is not None:
            v[t[0]] += amt * t[1]

    # Age weights (interpolating young -> old for middle-aged gives natural 45-55 anatomy!)
    if age_group == "child":
        age_weights = [("child", 1.0)]
    elif age_group == "young":
        age_weights = [("young", 1.0)]
    elif age_group == "middle":
        age_weights = [("young", 0.55), ("old", 0.45)]
    else:  # "old"
        age_weights = [("young", 0.12), ("old", 0.88)]

    # Ethnicity weights (supports single or blended London heritage)
    if race == "mixed_ac":
        race_weights = [("african", 0.55), ("caucasian", 0.45)]
    elif race == "mixed_sc":
        race_weights = [("asian", 0.55), ("caucasian", 0.45)]
    else:
        race_weights = [(race, 1.0)]

    for r_name, rw in race_weights:
        for a_name, aw in age_weights:
            _add(f"macrodetails/{r_name}-{sex_w}-{a_name}.target.gz", rw * aw)

    # Weight & muscle bilinear morph blend (weight in [-1, 1], muscle in [-1, 1])
    if age_group == "child":
        _add(f"macrodetails/universal-{sex_w}-child-averagemuscle-averageweight.target.gz", 1.0)
    else:
        wt_pairs = (
            [("minweight", -weight), ("averageweight", 1.0 + weight)]
            if weight < 0.0
            else [("averageweight", 1.0 - weight), ("maxweight", weight)]
        )
        mu_pairs = (
            [("minmuscle", -muscle), ("averagemuscle", 1.0 + muscle)]
            if muscle < 0.0
            else [("averagemuscle", 1.0 - muscle), ("maxmuscle", muscle)]
        )
        for a_name, aw in age_weights:
            for m_name, mw in mu_pairs:
                for w_name, ww in wt_pairs:
                    _add(f"macrodetails/universal-{sex_w}-{a_name}-{m_name}-{w_name}.target.gz", aw * mw * ww)

        # Height variation (height_delta in [-1, 1])
        if abs(height_delta) > 1e-3:
            h_name = "maxheight" if height_delta > 0.0 else "minheight"
            for a_name, aw in age_weights:
                _add(
                    f"macrodetails/height/{sex_w}-{a_name}-averagemuscle-averageweight-{h_name}.target.gz",
                    aw * abs(height_delta),
                )

    return v


def _parse_mhmat(path: str) -> dict:
    info: dict = {"dir": os.path.dirname(path), "diffuse": None, "normal": None, "ao": None, "bump": None}
    if not os.path.exists(path):
        return info
    with open(path, "r", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split(None, 1)
            if len(toks) < 2:
                continue
            k, val = toks[0], toks[1].strip()
            if k == "diffuseTexture":
                info["diffuse"] = os.path.join(info["dir"], val)
            elif k == "normalmapTexture":
                info["normal"] = os.path.join(info["dir"], val)
            elif k == "aomapTexture":
                info["ao"] = os.path.join(info["dir"], val)
            elif k == "bumpTexture":
                info["bump"] = os.path.join(info["dir"], val)
    # Also auto-discover sibling *_ao.png / *_normal.png if not explicitly listed in .mhmat
    for fn in os.listdir(info["dir"]):
        low = fn.lower()
        fp = os.path.join(info["dir"], fn)
        if not low.endswith(".png"):
            continue
        if info["ao"] is None and ("_ao." in low or "aomap" in low):
            info["ao"] = fp
        if info["normal"] is None and ("_normal" in low or "_norm" in low or "_nrm" in low):
            info["normal"] = fp
    return info


def _load_mhclo(asset_dir: str) -> dict:
    cached = _MHCLO_CACHE.get(asset_dir)
    if cached is not None:
        return cached
    mhclos = glob.glob(os.path.join(asset_dir, "*.mhclo"))
    if not mhclos:
        raise FileNotFoundError(f"No .mhclo found in {asset_dir}")
    mhclo_path = mhclos[0]

    obj_file = None
    mat_file = None
    scales: dict[str, tuple[int, int, float]] = {}
    verts_map: list[tuple[int, int, int, float, float, float, float, float, float]] = []
    delete_verts: set[int] = set()
    in_verts = False
    in_del = False

    with open(mhclo_path, "r", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("obj_file "):
                obj_file = os.path.join(asset_dir, s.split(None, 1)[1].strip())
            elif s.startswith("material "):
                mat_file = os.path.join(asset_dir, s.split(None, 1)[1].strip())
            elif s.startswith(("x_scale ", "y_scale ", "z_scale ")):
                toks = s.split()
                scales[toks[0][0]] = (int(toks[1]), int(toks[2]), float(toks[3]))
            elif s.startswith("verts "):
                in_verts = True
                in_del = False
            elif s.startswith("delete_verts"):
                in_verts = False
                in_del = True
            elif in_verts:
                toks = s.split()
                if len(toks) == 9 and toks[0].lstrip("-").isdigit():
                    verts_map.append((
                        int(toks[0]), int(toks[1]), int(toks[2]),
                        float(toks[3]), float(toks[4]), float(toks[5]),
                        float(toks[6]), float(toks[7]), float(toks[8]),
                    ))
                elif len(toks) == 1 and toks[0].isdigit():
                    i0 = int(toks[0])
                    verts_map.append((i0, i0, i0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            elif in_del:
                toks = s.replace("-", " - ").split()
                i = 0
                while i < len(toks):
                    if i + 2 < len(toks) and toks[i + 1] == "-" and toks[i].isdigit() and toks[i + 2].isdigit():
                        a, b = int(toks[i]), int(toks[i + 2])
                        for k in range(a, b + 1):
                            delete_verts.add(k)
                        i += 3
                    elif toks[i].isdigit():
                        delete_verts.add(int(toks[i]))
                        i += 1
                    else:
                        i += 1

    if obj_file is None or not os.path.exists(obj_file):
        objs = glob.glob(os.path.join(asset_dir, "*.obj"))
        if not objs:
            raise FileNotFoundError(f"No .obj found in {asset_dir}")
        obj_file = objs[0]
    obj = _parse_obj(obj_file)

    if mat_file is None or not os.path.exists(mat_file):
        mats = glob.glob(os.path.join(asset_dir, "*.mhmat"))
        mat_file = mats[0] if mats else ""
    mat_info = _parse_mhmat(mat_file) if mat_file else {"dir": asset_dir, "diffuse": None, "normal": None, "ao": None, "bump": None}

    arr = np.array(verts_map, dtype=np.float64)
    res = {
        "idx": arr[:, :3].astype(np.int64),
        "w": arr[:, 3:6],
        "off": arr[:, 6:9],
        "scales": scales,
        "delete_verts": delete_verts,
        "obj": obj,
        "mat_info": mat_info,
    }
    _MHCLO_CACHE[asset_dir] = res
    return res


def _fit_mhclo_verts(mhclo: dict, v_morphed_mh: np.ndarray) -> np.ndarray:
    """Barycentrically fit `.mhclo` asset vertices onto `v_morphed_mh` (in MakeHuman dm coords)."""
    axis_map = {"x": 0, "y": 1, "z": 2}
    sc = np.ones(3, dtype=np.float64)
    for ax, (a, b, d) in mhclo["scales"].items():
        k = axis_map[ax]
        sc[k] = abs(v_morphed_mh[a, k] - v_morphed_mh[b, k]) / max(d, 1e-6)
    idx = mhclo["idx"]
    w = mhclo["w"]
    off = mhclo["off"]
    return (
        v_morphed_mh[idx[:, 0]] * w[:, 0:1]
        + v_morphed_mh[idx[:, 1]] * w[:, 1:2]
        + v_morphed_mh[idx[:, 2]] * w[:, 2:3]
        + off * sc[None, :]
    )


def _mh_to_blender(v_mh: np.ndarray, z_shift: float = 0.0) -> np.ndarray:
    """Convert MakeHuman Y-up +Z-forward decimetres -> Blender Z-up -Y-forward metres."""
    out = np.empty_like(v_mh)
    out[:, 0] = v_mh[:, 0] * 0.1
    out[:, 1] = -v_mh[:, 2] * 0.1
    out[:, 2] = v_mh[:, 1] * 0.1 - z_shift
    return out


# ---------- Blender mesh, armature & photorealistic shader builders ----------

def _load_image(path: str | None, is_color: bool = True) -> bpy.types.Image | None:
    if not path or not os.path.exists(path):
        return None
    key = f"{path}|{'sRGB' if is_color else 'Non-Color'}"
    img = _BL_IMG_CACHE.get(key)
    if img is not None:
        try:
            _ = img.name
            return img
        except ReferenceError:
            pass
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    _BL_IMG_CACHE[key] = img
    return img


def _make_skin_material(
    name: str,
    race: str,
    sex: str,
    age_group: str,
    rnd: random.Random,
) -> bpy.types.Material:
    """Photorealistic Cycles human skin shader: MakeHuman 2K photographic diffuse + subtle individual
    tone variation + Random Walk subsurface scattering + fine micro-pore/wrinkle bump + natural satin roughness."""
    core = _load_core()
    sex_w = "male" if sex == "m" else "female"
    skin_race = "african" if race == "mixed_ac" else ("asian" if race == "mixed_sc" else race)
    skin_age = "young" if age_group in ("young", "child") else ("middleage" if age_group == "middle" else "old")
    skin_dir = os.path.join(core["packs_dir"], "skins", f"{skin_age}_{skin_race}_{sex_w}")
    pngs = glob.glob(os.path.join(skin_dir, "*_diffuse.png"))
    diff_path = pngs[0] if pngs else None

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    # Individual complexion variation (slight warmth/tan/melanin shift so no two faces match)
    if race == "mixed_ac":
        tint = (rnd.uniform(1.12, 1.24), rnd.uniform(1.06, 1.18), rnd.uniform(1.00, 1.12), 1.0)
        sss_w = 0.50
    elif race == "african":
        tint = (rnd.uniform(0.84, 1.08), rnd.uniform(0.82, 1.05), rnd.uniform(0.80, 1.04), 1.0)
        sss_w = 0.40
    elif race == "asian" or race == "mixed_sc":
        tint = (rnd.uniform(0.92, 1.04), rnd.uniform(0.90, 1.02), rnd.uniform(0.86, 0.98), 1.0)
        sss_w = 0.56
    else:
        tint = (rnd.uniform(0.90, 1.04), rnd.uniform(0.87, 1.01), rnd.uniform(0.83, 0.98), 1.0)
        sss_w = 0.64

    img = _load_image(diff_path, is_color=True)
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = tint
        nt.links.new(tex.outputs["Color"], mix.inputs["A"])
        skin_col_out = mix.outputs["Result"]
    else:
        skin_col_out = None
        bsdf.inputs["Base Color"].default_value = (0.45, 0.30, 0.22, 1.0)

    # Subtle warm blood-toned crevice occlusion (nostrils, eyelids, under chin, fingers)
    if skin_col_out is not None:
        ao_s = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_s.samples = 2
        ao_s.inputs["Distance"].default_value = 0.08
        ao_warm = nt.nodes.new("ShaderNodeMix")
        ao_warm.data_type = "RGBA"
        ao_warm.inputs["A"].default_value = (0.68, 0.44, 0.36, 1.0)
        ao_warm.inputs["B"].default_value = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(ao_s.outputs["AO"], ao_warm.inputs["Factor"])
        skin_ao = nt.nodes.new("ShaderNodeMix")
        skin_ao.data_type = "RGBA"
        skin_ao.blend_type = "MULTIPLY"
        skin_ao.inputs["Factor"].default_value = 0.55
        nt.links.new(skin_col_out, skin_ao.inputs["A"])
        nt.links.new(ao_warm.outputs["Result"], skin_ao.inputs["B"])
        nt.links.new(skin_ao.outputs["Result"], bsdf.inputs["Base Color"])

    # Natural satin skin roughness (0.36..0.54 with spatial oil-sheen variation -> warm organic skin, zero plastic!)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_rough = nt.nodes.new("ShaderNodeTexNoise")
    n_rough.inputs["Scale"].default_value = 18.0
    n_rough.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], n_rough.inputs["Vector"])
    mr_rough = nt.nodes.new("ShaderNodeMapRange")
    mr_rough.inputs["To Min"].default_value = 0.36
    mr_rough.inputs["To Max"].default_value = 0.54
    nt.links.new(n_rough.outputs["Fac"], mr_rough.inputs["Value"])
    nt.links.new(mr_rough.outputs["Result"], bsdf.inputs["Roughness"])

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.44
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.06
        bsdf.inputs["Coat Roughness"].default_value = 0.28

    # Random Walk Skin Subsurface Scattering (authentic warm sunlit translucency on ears, cheeks, nose & hands!)
    try:
        bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    except (AttributeError, TypeError):
        pass
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss_w
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.014
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.36, 0.20)

    # Fine micro-pore / age texture bump
    n_pore = nt.nodes.new("ShaderNodeTexNoise")
    n_pore.inputs["Scale"].default_value = 260.0 if age_group != "old" else 160.0
    n_pore.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], n_pore.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14 if age_group == "old" else 0.08
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(n_pore.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _make_eye_material(name: str, eye_name: str) -> bpy.types.Material:
    core = _load_core()
    tex_path = os.path.join(core["packs_dir"], "eyes", "materials", f"{eye_name}_eye.png")
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    img = _load_image(tex_path, is_color=True)
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.05
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    return m


def _make_hair_material(
    name: str,
    mat_info: dict,
    hair_rgb: tuple[float, float, float],
    is_eyebrow: bool = False,
) -> bpy.types.Material:
    """Photorealistic anisotropic multi-strand hair/eyebrow material:
    - Fine longitudinal UV strand streaks breaking both colour and feathered alpha edges (zero solid helmets!)
    - Dual-lobe anisotropic specular highlight + soft warm sheen + subtle backlit strand translucency
    - Longitudinal hair-fibre normal bump & root/inner-layer AO depth."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]

    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Moderate longitudinal strand texture (avoids B4 noisy sparkly specular fireflies on alpha cards!)
    mp_str = nt.nodes.new("ShaderNodeMapping")
    mp_str.inputs["Scale"].default_value = (36.0, 3.0, 1.0)
    nt.links.new(tc.outputs["UV"], mp_str.inputs["Vector"])

    strand_n = nt.nodes.new("ShaderNodeTexNoise")
    strand_n.inputs["Scale"].default_value = 1.6
    strand_n.inputs["Detail"].default_value = 6.0
    strand_n.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp_str.outputs["Vector"], strand_n.inputs["Vector"])

    strand_var = nt.nodes.new("ShaderNodeMapRange")
    strand_var.clamp = True
    strand_var.inputs["From Min"].default_value = 0.25
    strand_var.inputs["From Max"].default_value = 0.78
    strand_var.inputs["To Min"].default_value = 0.62
    strand_var.inputs["To Max"].default_value = 1.42
    nt.links.new(strand_n.outputs["Fac"], strand_var.inputs["Value"])

    # Soft inner-hair AO depth so hair has realistic layered volume
    ao_h = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_h.samples = 2
    ao_h.inputs["Distance"].default_value = 0.09
    ao_rng = nt.nodes.new("ShaderNodeMapRange")
    ao_rng.clamp = True
    ao_rng.inputs["From Min"].default_value = 0.15
    ao_rng.inputs["From Max"].default_value = 0.90
    ao_rng.inputs["To Min"].default_value = 0.45
    ao_rng.inputs["To Max"].default_value = 1.05
    nt.links.new(ao_h.outputs["AO"], ao_rng.inputs["Value"])

    img = _load_image(mat_info.get("diffuse"), is_color=True)
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img

        # Extract fine strand variation from MakeHuman dark hair texture + blend procedural strand detail
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(tex.outputs["Color"], bw.inputs["Color"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.002
        mr.inputs["From Max"].default_value = 0.060
        mr.inputs["To Min"].default_value = 0.48
        mr.inputs["To Max"].default_value = 1.42
        nt.links.new(bw.outputs["Val"], mr.inputs["Value"])

        str_mul = nt.nodes.new("ShaderNodeMath")
        str_mul.operation = "MULTIPLY"
        nt.links.new(mr.outputs["Result"], str_mul.inputs[0])
        nt.links.new(strand_var.outputs["Result"], str_mul.inputs[1])

        str_ao = nt.nodes.new("ShaderNodeMath")
        str_ao.operation = "MULTIPLY"
        nt.links.new(str_mul.outputs["Value"], str_ao.inputs[0])
        nt.links.new(ao_rng.outputs["Result"], str_ao.inputs[1])

        col_mix = nt.nodes.new("ShaderNodeMix")
        col_mix.data_type = "RGBA"
        col_mix.blend_type = "MULTIPLY"
        col_mix.inputs["Factor"].default_value = 1.0
        col_mix.inputs["A"].default_value = (*hair_rgb, 1.0)
        nt.links.new(str_ao.outputs["Value"], col_mix.inputs["B"])
        nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])

        # Feathered wispy strand alpha cutout (breaks hard card borders into fine individual strands!)
        alpha_mod = nt.nodes.new("ShaderNodeMath")
        alpha_mod.operation = "MULTIPLY"
        alpha_mod.use_clamp = True
        nt.links.new(tex.outputs["Alpha"], alpha_mod.inputs[0])
        a_str = nt.nodes.new("ShaderNodeMapRange")
        a_str.clamp = True
        a_str.inputs["From Min"].default_value = 0.20
        a_str.inputs["From Max"].default_value = 0.72
        a_str.inputs["To Min"].default_value = 0.55 if not is_eyebrow else 0.75
        a_str.inputs["To Max"].default_value = 1.35
        nt.links.new(strand_n.outputs["Fac"], a_str.inputs["Value"])
        nt.links.new(a_str.outputs["Result"], alpha_mod.inputs[1])

        alpha_ramp = nt.nodes.new("ShaderNodeMapRange")
        alpha_ramp.clamp = True
        alpha_ramp.inputs["From Min"].default_value = 0.14 if is_eyebrow else 0.09
        alpha_ramp.inputs["From Max"].default_value = 0.56 if is_eyebrow else 0.48
        alpha_ramp.inputs["To Min"].default_value = 0.0
        alpha_ramp.inputs["To Max"].default_value = 1.0
        nt.links.new(alpha_mod.outputs["Value"], alpha_ramp.inputs["Value"])

        # Subtle backlit warm translucent hair rim glow when sunlit from behind/side
        hair_core_out = bsdf.outputs["BSDF"]
        if not is_eyebrow:
            trans_h = nt.nodes.new("ShaderNodeBsdfTranslucent")
            t_col = (min(1.0, hair_rgb[0] * 1.45 + 0.04), min(1.0, hair_rgb[1] * 1.35 + 0.03), min(1.0, hair_rgb[2] * 1.20 + 0.015), 1.0)
            trans_h.inputs["Color"].default_value = t_col
            mix_back = nt.nodes.new("ShaderNodeMixShader")
            mix_back.inputs["Fac"].default_value = 0.16
            nt.links.new(bsdf.outputs["BSDF"], mix_back.inputs[1])
            nt.links.new(trans_h.outputs["BSDF"], mix_back.inputs[2])
            hair_core_out = mix_back.outputs["Shader"]

        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(alpha_ramp.outputs["Result"], mix_sh.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(hair_core_out, mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    else:
        col_mix = nt.nodes.new("ShaderNodeMix")
        col_mix.data_type = "RGBA"
        col_mix.blend_type = "MULTIPLY"
        col_mix.inputs["Factor"].default_value = 1.0
        col_mix.inputs["A"].default_value = (*hair_rgb, 1.0)
        nt.links.new(strand_var.outputs["Result"], col_mix.inputs["B"])
        nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])

    # B4 FIX: Soft matte-satin natural hair highlight (zero pinpoint anisotropic sparkle fireflies!)
    r_hair = nt.nodes.new("ShaderNodeMapRange")
    r_hair.clamp = True
    r_hair.inputs["From Min"].default_value = 0.25
    r_hair.inputs["From Max"].default_value = 0.78
    r_hair.inputs["To Min"].default_value = 0.50 if not is_eyebrow else 0.62
    r_hair.inputs["To Max"].default_value = 0.68 if not is_eyebrow else 0.78
    nt.links.new(strand_n.outputs["Fac"], r_hair.inputs["Value"])
    nt.links.new(r_hair.outputs["Result"], bsdf.inputs["Roughness"])

    if "Anisotropic" in bsdf.inputs and not is_eyebrow:
        bsdf.inputs["Anisotropic"].default_value = 0.22
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.20 if not is_eyebrow else 0.18
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.22 if not is_eyebrow else 0.10
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.52

    bump_h = nt.nodes.new("ShaderNodeBump")
    bump_h.inputs["Strength"].default_value = 0.10 if not is_eyebrow else 0.08
    bump_h.inputs["Distance"].default_value = 0.002
    nt.links.new(strand_n.outputs["Fac"], bump_h.inputs["Height"])
    nt.links.new(bump_h.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _make_cloth_material(
    name: str,
    mat_info: dict,
    dye_rgb: tuple[float, float, float],
    is_shoe: bool = False,
    is_glasses: bool = False,
    keep_original_color_mix: float = 0.20,
) -> bpy.types.Material:
    """Realistic woven-fabric / shoe / AR-eyewear shader preserving MakeHuman's baked folds,
    normal maps, and AO creases while re-dyeing into tasteful 2300 summer London tones."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    if is_glasses:
        # 2300 slim AR eyewear: dark anodized titanium / graphite frame + subtly reflective lens tint
        bsdf.inputs["Base Color"].default_value = (0.04, 0.045, 0.055, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.45
        bsdf.inputs["Roughness"].default_value = 0.16
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.85
            bsdf.inputs["Coat Roughness"].default_value = 0.04
        return m

    diff_img = _load_image(mat_info.get("diffuse"), is_color=True)
    ao_img = _load_image(mat_info.get("ao"), is_color=False)
    norm_img = _load_image(mat_info.get("normal"), is_color=False)
    bump_img = _load_image(mat_info.get("bump"), is_color=False)

    if diff_img is not None:
        tex_d = nt.nodes.new("ShaderNodeTexImage")
        tex_d.image = diff_img
        # Extract luminance/stitching detail from baked diffuse so re-dyeing keeps every seam & fold!
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(tex_d.outputs["Color"], bw.inputs["Color"])
        mr_l = nt.nodes.new("ShaderNodeMapRange")
        mr_l.clamp = True
        mr_l.inputs["From Min"].default_value = 0.04
        mr_l.inputs["From Max"].default_value = 0.88
        mr_l.inputs["To Min"].default_value = 0.44
        mr_l.inputs["To Max"].default_value = 1.08
        nt.links.new(bw.outputs["Val"], mr_l.inputs["Value"])

        dyed = nt.nodes.new("ShaderNodeMix")
        dyed.data_type = "RGBA"
        dyed.blend_type = "MULTIPLY"
        dyed.inputs["Factor"].default_value = 1.0
        dyed.inputs["A"].default_value = (*dye_rgb, 1.0)
        nt.links.new(mr_l.outputs["Result"], dyed.inputs["B"])

        # Optionally blend a hint of original garment colour accents (collars, cuffs, shoelaces)
        if keep_original_color_mix > 0.0:
            blend = nt.nodes.new("ShaderNodeMix")
            blend.data_type = "RGBA"
            blend.inputs["Factor"].default_value = keep_original_color_mix
            nt.links.new(dyed.outputs["Result"], blend.inputs["A"])
            nt.links.new(tex_d.outputs["Color"], blend.inputs["B"])
            col_out = blend.outputs["Result"]
        else:
            col_out = dyed.outputs["Result"]
    else:
        col_out = None
        bsdf.inputs["Base Color"].default_value = (*dye_rgb, 1.0)

    # Strong baked garment fold AO + geometric Cycles Ambient Occlusion in drape creases & seams!
    ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_node.samples = 2
    ao_node.inputs["Distance"].default_value = 0.22
    ao_pow = nt.nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 1.15
    nt.links.new(ao_node.outputs["AO"], ao_pow.inputs[0])

    if col_out is not None:
        if ao_img is not None:
            tex_ao = nt.nodes.new("ShaderNodeTexImage")
            tex_ao.image = ao_img
            ao_comb = nt.nodes.new("ShaderNodeMix")
            ao_comb.data_type = "RGBA"
            ao_comb.blend_type = "MULTIPLY"
            ao_comb.inputs["Factor"].default_value = 0.84
            nt.links.new(col_out, ao_comb.inputs["A"])
            nt.links.new(tex_ao.outputs["Color"], ao_comb.inputs["B"])
            col_out = ao_comb.outputs["Result"]

        ao_mul = nt.nodes.new("ShaderNodeMix")
        ao_mul.data_type = "RGBA"
        ao_mul.blend_type = "MULTIPLY"
        ao_mul.inputs["Factor"].default_value = 0.72
        nt.links.new(col_out, ao_mul.inputs["A"])
        nt.links.new(ao_pow.outputs["Value"], ao_mul.inputs["B"])
        nt.links.new(ao_mul.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        ao_mul = nt.nodes.new("ShaderNodeMix")
        ao_mul.data_type = "RGBA"
        ao_mul.blend_type = "MULTIPLY"
        ao_mul.inputs["Factor"].default_value = 0.72
        ao_mul.inputs["A"].default_value = (*dye_rgb, 1.0)
        nt.links.new(ao_pow.outputs["Value"], ao_mul.inputs["B"])
        nt.links.new(ao_mul.outputs["Result"], bsdf.inputs["Base Color"])

    if is_shoe:
        bsdf.inputs["Roughness"].default_value = 0.56
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.05
    else:
        bsdf.inputs["Roughness"].default_value = 0.88
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.16
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.86
        if "Sheen Roughness" in bsdf.inputs:
            bsdf.inputs["Sheen Roughness"].default_value = 0.36
        if "Sheen Tint" in bsdf.inputs:
            bsdf.inputs["Sheen Tint"].default_value = (
                min(1.0, dye_rgb[0] * 0.45 + 0.55),
                min(1.0, dye_rgb[1] * 0.45 + 0.55),
                min(1.0, dye_rgb[2] * 0.45 + 0.55),
                1.0,
            )

    # Combined normal/bump: baked garment fold normal map + orthogonal woven linen micro-weave + drape wrinkles
    tc = nt.nodes.new("ShaderNodeTexCoord")
    weave_x = nt.nodes.new("ShaderNodeTexWave")
    weave_x.wave_type = "BANDS"
    weave_x.bands_direction = "X"
    weave_x.inputs["Scale"].default_value = 145.0 if not is_shoe else 60.0
    weave_x.inputs["Distortion"].default_value = 0.8
    nt.links.new(tc.outputs["Object"], weave_x.inputs["Vector"])

    weave_y = nt.nodes.new("ShaderNodeTexWave")
    weave_y.wave_type = "BANDS"
    weave_y.bands_direction = "Z"
    weave_y.inputs["Scale"].default_value = 145.0 if not is_shoe else 60.0
    weave_y.inputs["Distortion"].default_value = 0.8
    nt.links.new(tc.outputs["Object"], weave_y.inputs["Vector"])

    weave_comb = nt.nodes.new("ShaderNodeMix")
    weave_comb.data_type = "FLOAT"
    weave_comb.inputs["Factor"].default_value = 0.5
    nt.links.new(weave_x.outputs["Fac"], weave_comb.inputs["A"])
    nt.links.new(weave_y.outputs["Fac"], weave_comb.inputs["B"])

    fold_n = nt.nodes.new("ShaderNodeTexNoise")
    fold_n.inputs["Scale"].default_value = 9.5
    fold_n.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], fold_n.inputs["Vector"])

    bump_w = nt.nodes.new("ShaderNodeBump")
    bump_w.inputs["Strength"].default_value = 0.22 if norm_img is not None else 0.30
    bump_w.inputs["Distance"].default_value = 0.0025 if norm_img is not None else 0.006
    nt.links.new(weave_comb.outputs["Result"] if norm_img is not None else fold_n.outputs["Fac"], bump_w.inputs["Height"])

    if norm_img is not None:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = norm_img
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.15
        nt.links.new(tex_n.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bump_w.inputs["Normal"])
    elif bump_img is not None:
        tex_b = nt.nodes.new("ShaderNodeTexImage")
        tex_b.image = bump_img
        b2 = nt.nodes.new("ShaderNodeBump")
        b2.inputs["Strength"].default_value = 0.35
        b2.inputs["Distance"].default_value = 0.004
        nt.links.new(tex_b.outputs["Color"], b2.inputs["Height"])
        nt.links.new(b2.outputs["Normal"], bump_w.inputs["Normal"])

    nt.links.new(bump_w.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _simple_pbr(name: str, rgb: tuple[float, float, float], rough: float = 0.55, metallic: float = 0.0, sheen: float = 0.0) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    if sheen and "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    return m


def _create_mesh_object(
    name: str,
    verts: np.ndarray,
    faces_v: list[list[int]],
    uvs: np.ndarray,
    faces_uv: list[list[int]],
    material: bpy.types.Material,
    arm_obj: bpy.types.Object,
    coll: bpy.types.Collection,
    vert_weights: list[list[tuple[str, float]]],
) -> bpy.types.Object:
    """Create a smooth-shaded, UV-mapped, armature-skinned Blender mesh object from NumPy arrays."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces_v)

    if len(uvs) > 0 and faces_uv:
        uv_layer = me.uv_layers.new(name="UVMap")
        uv_data = uv_layer.data
        loop_idx = 0
        n_uv = len(uvs)
        for fuv in faces_uv:
            for ti in fuv:
                if 0 <= ti < n_uv:
                    uv_data[loop_idx].uv = (float(uvs[ti, 0]), float(uvs[ti, 1]))
                loop_idx += 1

    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(material)

    obj = bpy.data.objects.new(name, me)
    link_obj(obj, coll)

    # Batch-assign bone vertex groups (group by bone -> single vg.add per weight bucket is fast)
    by_bone: dict[str, list[tuple[int, float]]] = {}
    for vi, wlist in enumerate(vert_weights):
        for bname, wt in wlist:
            by_bone.setdefault(bname, []).append((vi, wt))
    for bname, items in by_bone.items():
        vg = obj.vertex_groups.new(name=bname)
        for vi, wt in items:
            vg.add([vi], wt, "REPLACE")

    obj.parent = arm_obj
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    return obj


def _build_armature(
    name: str,
    v_bl: np.ndarray,
    coll: bpy.types.Collection,
) -> tuple[bpy.types.Object, dict[str, Quaternion], dict[str, Vector], dict[str, Vector]]:
    """Build a MakeHuman `rig.game_engine` Blender armature fitted exactly to morphed `v_bl`."""
    core = _load_core()
    rig = core["rig"]
    j_idx = core["joint_indices"]

    def _joint_pos(spec: dict) -> Vector:
        strat = spec.get("strategy", "")
        if strat == "CUBE":
            cn = spec.get("cube_name", "")
            if cn in j_idx:
                p = v_bl[j_idx[cn]].mean(axis=0)
                return Vector((float(p[0]), float(p[1]), float(p[2])))
        elif strat == "MEAN" and spec.get("vertex_indices"):
            idxs = [int(i) for i in spec["vertex_indices"] if int(i) < len(v_bl)]
            if idxs:
                p = v_bl[idxs].mean(axis=0)
                return Vector((float(p[0]), float(p[1]), float(p[2])))
        dp = spec.get("default_position", [0.0, 0.0, 0.0])
        return Vector((float(dp[0]), float(dp[1]), float(dp[2])))

    arm_data = bpy.data.armatures.new(f"{name}_arm")
    arm_obj = bpy.data.objects.new(f"{name}_rig", arm_data)
    link_obj(arm_obj, coll)

    # Enter edit mode to create bones (works headless in bpy 5.0 when object is active)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = arm_data.edit_bones

    created: dict[str, bpy.types.EditBone] = {}
    for bname, bspec in rig.items():
        eb = ebones.new(bname)
        h = _joint_pos(bspec["head"])
        t = _joint_pos(bspec["tail"])
        if bname == "Root":
            h = Vector((0.0, 0.0, 0.0))
            t = Vector((0.0, 0.0, 0.12))
        if (t - h).length < 0.008:
            t = h + Vector((0.0, 0.0, 0.04))
        eb.head = h
        eb.tail = t
        eb.roll = float(bspec.get("roll", 0.0))
        eb.use_connect = False
        created[bname] = eb

    for bname, bspec in rig.items():
        par = bspec.get("parent", "")
        if par and par in created:
            created[bname].parent = created[par]

    bpy.ops.object.mode_set(mode="OBJECT")

    rest_q = {b.name: b.matrix_local.to_quaternion() for b in arm_data.bones}
    head_pos = {b.name: b.head_local.copy() for b in arm_data.bones}
    tail_pos = {b.name: b.tail_local.copy() for b in arm_data.bones}
    return arm_obj, rest_q, head_pos, tail_pos


def _transfer_mhclo_weights(mhclo: dict, base_vw: list[list[tuple[str, float]]]) -> list[list[tuple[str, float]]]:
    """Transfer bone weights from the 3 MakeHuman base vertices to each fitted garment/hair vertex."""
    idx = mhclo["idx"]
    w = mhclo["w"]
    out: list[list[tuple[str, float]]] = []
    n_base = len(base_vw)
    for k in range(len(idx)):
        acc: dict[str, float] = {}
        for j in range(3):
            vi = int(idx[k, j])
            wj = float(w[k, j])
            if wj <= 1e-5 or vi >= n_base:
                continue
            for bname, bwt in base_vw[vi]:
                acc[bname] = acc.get(bname, 0.0) + wj * bwt
        if acc:
            # Keep top 4 influences normalized
            top = sorted(acc.items(), key=lambda x: -x[1])[:4]
            s = sum(v for _, v in top)
            out.append([(b, v / s) for b, v in top] if s > 1e-6 else [("pelvis", 1.0)])
        else:
            out.append([("pelvis", 1.0)])
    return out


# ---------- Carried props, realistic parasols, hats, wearables & powered exoskeletons ----------
# All props are built directly in clean character-local metres (+X left, -Y forward, +Z up)
# anchored to exact morphed bone head/tail coordinates and skinned 100% to their target bone via
# ARMATURE modifier — zero bone-local Euler rotation quirks!

def _rigid_skinned_prop(
    name: str,
    bm: bmesh.types.BMesh,
    materials: list[bpy.types.Material],
    arm_obj: bpy.types.Object,
    bone_name: str,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    for m in materials:
        me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    link_obj(o, coll)
    vg = o.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    o.parent = arm_obj
    mod = o.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    return o


def _bm_add_box(bm, sx, sy, sz, cx, cy, cz, mat_idx=0, bevel=0.0):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    for v in verts:
        v.co.x = cx + v.co.x * sx
        v.co.y = cy + v.co.y * sy
        v.co.z = cz + v.co.z * sz
    edges = list({e for v in verts for e in v.link_edges})
    if bevel > 0.0:
        res = bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
        for f in res.get("faces", []):
            if f.is_valid:
                f.material_index = mat_idx
    for v in verts:
        if v.is_valid:
            for f in v.link_faces:
                if f.is_valid:
                    f.material_index = mat_idx


def _bm_add_cyl(bm, r1, r2, depth, cx, cy, cz, segs=12, mat_idx=0, rot_x=0.0, rot_y=0.0):
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r1, radius2=r2, depth=depth)
    crx, srx = math.cos(rot_x), math.sin(rot_x)
    cry, sry = math.cos(rot_y), math.sin(rot_y)
    faces = set()
    for v in ret["verts"]:
        x, y, z = v.co.x, v.co.y, v.co.z
        if rot_x:
            y, z = y * crx - z * srx, y * srx + z * crx
        if rot_y:
            x, z = x * cry + z * sry, -x * sry + z * cry
        v.co.x = cx + x
        v.co.y = cy + y
        v.co.z = cz + z
        for f in v.link_faces:
            faces.add(f)
    for f in faces:
        f.material_index = mat_idx


def _bm_add_strut(bm, p0: Vector, p1: Vector, r1: float, r2: float, segs: int = 8, mat_idx: int = 0):
    d = p1 - p0
    if d.length < 1e-5:
        return
    mid = 0.5 * (p0 + p1)
    q = Vector((0.0, 0.0, 1.0)).rotation_difference(d.normalized())
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r1, radius2=r2, depth=d.length)
    for v in ret["verts"]:
        v.co = mid + q @ v.co
        for f in v.link_faces:
            f.material_index = mat_idx


def _attach_real_parasol(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """Build a realistic multi-ribbed translucent summer parasol anchored to `hand_r` in rest space."""
    bm = bmesh.new()
    # Build parasol upright along +Z, then transform so its grip sits at hand_r and shaft rises cleanly overhead
    # (compensating for the hand_r holding pose orientation!)
    _bm_add_cyl(bm, 0.007, 0.0055, 0.86, 0.0, 0.0, 0.42, segs=10, mat_idx=0)
    _bm_add_cyl(bm, 0.013, 0.012, 0.11, 0.0, 0.0, 0.02, segs=10, mat_idx=0)
    _bm_add_cyl(bm, 0.014, 0.014, 0.030, 0.0, 0.0, 0.60, segs=10, mat_idx=2)
    _bm_add_cyl(bm, 0.009, 0.003, 0.055, 0.0, 0.0, 0.89, segs=8, mat_idx=0)

    n_ribs = 12
    r_max = 0.46
    z_apex = 0.86
    rings_r = (0.13, 0.28, 0.40, r_max)
    rings_z = (z_apex - 0.025, z_apex - 0.075, z_apex - 0.145, z_apex - 0.205)

    n_circ = n_ribs * 2
    v_top = bm.verts.new((0.0, 0.0, z_apex))
    rings: list[list[bmesh.types.BMVert]] = []
    for ri, (rr, zz) in enumerate(zip(rings_r, rings_z)):
        ring = []
        for k in range(n_circ):
            a = 2.0 * math.pi * k / n_circ
            is_mid = (k % 2 == 1)
            r_eff = rr * (0.945 if (is_mid and ri == 3) else (0.975 if is_mid else 1.0))
            z_eff = zz + (0.018 if (is_mid and ri == 3) else (0.006 if is_mid else 0.0))
            ring.append(bm.verts.new((r_eff * math.cos(a), r_eff * math.sin(a), z_eff)))
        rings.append(ring)

    for k in range(n_circ):
        kn = (k + 1) % n_circ
        f0 = bm.faces.new((v_top, rings[0][k], rings[0][kn]))
        f0.material_index = 1
        for ri in range(3):
            f = bm.faces.new((rings[ri][k], rings[ri + 1][k], rings[ri + 1][kn], rings[ri][kn]))
            f.material_index = 1

    for i in range(n_ribs):
        a = 2.0 * math.pi * i / n_ribs
        ca, sa = math.cos(a), math.sin(a)
        _bm_add_strut(bm, Vector((0.0, 0.0, 0.60)), Vector((0.25 * ca, 0.25 * sa, z_apex - 0.085)), 0.0025, 0.0025, segs=4, mat_idx=2)

    # Skin to spine_03 positioned naturally over right shoulder/hand so the canopy ALWAYS stays
    # gracefully upright overhead regardless of wrist twist!
    sp = head_pos["spine_03"]
    anchor = Vector((sp.x - 0.18, sp.y - 0.22, sp.z - 0.02))
    q_tilt = Quaternion(Y_AXIS, math.radians(-10.0)) @ Quaternion(X_AXIS, math.radians(6.0))
    for v in bm.verts:
        v.co = anchor + q_tilt @ v.co

    can_rgb = rnd.choice(((0.28, 0.38, 0.28), (0.54, 0.24, 0.18), (0.72, 0.66, 0.54), (0.20, 0.28, 0.36)))
    m_can = bpy.data.materials.new(f"{name}_parasol_cloth")
    m_can.use_nodes = True
    nt = m_can.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*can_rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.82
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.45
    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    transl.inputs["Color"].default_value = (min(1.0, can_rgb[0] * 1.15), min(1.0, can_rgb[1] * 1.15), min(1.0, can_rgb[2] * 1.10), 1.0)
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    mix_s.inputs["Fac"].default_value = 0.34
    nt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(transl.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])

    m_wood = _simple_pbr(f"{name}_parasol_wood", (0.26, 0.18, 0.10), rough=0.48)
    m_rib = _simple_pbr(f"{name}_parasol_rib", (0.12, 0.11, 0.10), rough=0.45, metallic=0.4)
    _rigid_skinned_prop(f"{name}_parasol", bm, [m_wood, m_can, m_rib], arm_obj, "spine_03", coll)


def _attach_backpack(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """Attach a structured technical-canvas commuter backpack cleanly on the back of `spine_03`."""
    sp = head_pos["spine_03"]
    bm = bmesh.new()
    # +Y is BACK of character; z centred along upper-mid back
    _bm_add_box(bm, 0.27, 0.13, 0.38, sp.x, sp.y + 0.18, sp.z - 0.04, mat_idx=0, bevel=0.032)
    _bm_add_box(bm, 0.22, 0.04, 0.15, sp.x, sp.y + 0.25, sp.z - 0.10, mat_idx=1, bevel=0.010)
    for sx in (-0.10, 0.10):
        _bm_add_box(bm, 0.038, 0.22, 0.015, sp.x + sx, sp.y + 0.04, sp.z + 0.13, mat_idx=1)
        _bm_add_box(bm, 0.038, 0.018, 0.28, sp.x + sx, sp.y - 0.08, sp.z - 0.02, mat_idx=1)
    rgb = rnd.choice(((0.12, 0.15, 0.18), (0.18, 0.23, 0.18), (0.28, 0.22, 0.17), (0.09, 0.11, 0.15)))
    m_main = _simple_pbr(f"{name}_pack", rgb, rough=0.84, sheen=0.35)
    m_trim = _simple_pbr(f"{name}_pack_trim", (0.05, 0.055, 0.06), rough=0.72)
    _rigid_skinned_prop(f"{name}_backpack", bm, [m_main, m_trim], arm_obj, "spine_03", coll)


def _attach_satchel(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """Attach a crossbody leather/canvas messenger satchel resting cleanly at the left hip."""
    pv = head_pos["pelvis"]
    bm = bmesh.new()
    _bm_add_box(bm, 0.09, 0.28, 0.23, pv.x + 0.21, pv.y + 0.02, pv.z - 0.08, mat_idx=0, bevel=0.018)
    _bm_add_box(bm, 0.098, 0.27, 0.11, pv.x + 0.215, pv.y + 0.02, pv.z + 0.01, mat_idx=1, bevel=0.010)
    rgb = rnd.choice(((0.22, 0.12, 0.07), (0.28, 0.24, 0.18), (0.14, 0.17, 0.20)))
    m0 = _simple_pbr(f"{name}_satch", rgb, rough=0.66, sheen=0.22)
    m1 = _simple_pbr(f"{name}_satch_flap", (rgb[0] * 0.85, rgb[1] * 0.85, rgb[2] * 0.85), rough=0.58)
    _rigid_skinned_prop(f"{name}_satchel", bm, [m0, m1], arm_obj, "pelvis", coll)


def _attach_tote(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], side: str, coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """Attach a soft woven canvas tote bag hanging vertically beside the leg/hand."""
    pv = head_pos["pelvis"]
    sx = 1.0 if side == "l" else -1.0
    # Skin to pelvis so the tote hangs naturally straight down beside the hip/hand while walking
    bm = bmesh.new()
    cx, cy, cz = pv.x + sx * 0.25, pv.y - 0.03, pv.z - 0.30
    _bm_add_box(bm, 0.095, 0.30, 0.32, cx, cy, cz, mat_idx=0, bevel=0.020)
    for sy in (-0.075, 0.075):
        _bm_add_box(bm, 0.015, 0.016, 0.18, cx, cy + sy, cz + 0.22, mat_idx=1)
    rgb = rnd.choice(((0.62, 0.56, 0.46), (0.28, 0.36, 0.30), (0.48, 0.24, 0.17), (0.16, 0.20, 0.26)))
    m0 = _simple_pbr(f"{name}_tote", rgb, rough=0.88, sheen=0.45)
    m1 = _simple_pbr(f"{name}_tote_h", (rgb[0] * 0.72, rgb[1] * 0.72, rgb[2] * 0.72), rough=0.85)
    _rigid_skinned_prop(f"{name}_tote", bm, [m0, m1], arm_obj, "pelvis", coll)


def _attach_coffee_cup(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], side: str, coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """Attach a reusable 2300 ceramic/steel takeaway coffee cup held in front of the torso/hand."""
    hp = head_pos[f"hand_{side}"]
    bm = bmesh.new()
    _bm_add_cyl(bm, 0.029, 0.038, 0.125, hp.x, hp.y - 0.02, hp.z, segs=12, mat_idx=0)
    _bm_add_cyl(bm, 0.040, 0.039, 0.018, hp.x, hp.y - 0.02, hp.z + 0.068, segs=12, mat_idx=1)
    _bm_add_cyl(bm, 0.035, 0.036, 0.042, hp.x, hp.y - 0.02, hp.z + 0.005, segs=12, mat_idx=1)
    m0 = _simple_pbr(f"{name}_cup", rnd.choice(((0.72, 0.69, 0.64), (0.24, 0.32, 0.28), (0.48, 0.26, 0.20))), rough=0.42)
    m1 = _simple_pbr(f"{name}_cup_lid", (0.10, 0.10, 0.11), rough=0.58)
    _rigid_skinned_prop(f"{name}_coffee", bm, [m0, m1], arm_obj, f"hand_{side}", coll)


def _attach_phone_slate(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], side: str, coll: bpy.types.Collection
) -> None:
    """Attach a slim dark-glass handheld phone/slate held in hand."""
    hp = head_pos[f"hand_{side}"]
    bm = bmesh.new()
    _bm_add_box(bm, 0.072, 0.142, 0.008, hp.x, hp.y - 0.03, hp.z + 0.02, mat_idx=0, bevel=0.003)
    m0 = _simple_pbr(f"{name}_slate", (0.04, 0.045, 0.055), rough=0.14, metallic=0.65)
    _rigid_skinned_prop(f"{name}_phone", bm, [m0], arm_obj, f"hand_{side}", coll)


def _attach_wide_brim_hat(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], tail_pos: dict[str, Vector], coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """Attach a 2300 hot-climate woven wide-brimmed summer sun hat skinned cleanly to the `head` bone."""
    hp = head_pos["head"]
    tp = tail_pos["head"]
    # Seat hat crown around the upper cranium (~70% up from head base to head tip)
    center = hp.lerp(tp, 0.68) + Vector((0.0, 0.008, 0.0))
    bm = bmesh.new()
    segs = 28
    r_head = 0.098
    r_brim = rnd.uniform(0.225, 0.275)
    crown_h = rnd.uniform(0.088, 0.106)

    # Smooth gently undulating wide sun brim (3 radial rings) + rounded woven crown
    radii_z = [
        (r_brim, -0.022, 0),
        (r_head + (r_brim - r_head) * 0.55, -0.004, 0),
        (r_head * 1.03, 0.004, 1),          # woven ribbon band base
        (r_head * 1.01, 0.028, 1),          # ribbon band top
        (r_head * 0.96, crown_h * 0.68, 0),
        (r_head * 0.72, crown_h * 0.96, 0),
        (0.012, crown_h, 0),
    ]
    rings = []
    wave_ph = rnd.uniform(0.0, 6.28)
    for ri, (rad, dz, _) in enumerate(radii_z):
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            # Soft natural organic brim wave on outer rings (never rigid flying-saucer disc!)
            wob = (0.012 * math.sin(2.0 * ang + wave_ph)) if ri == 0 else ((0.005 * math.sin(2.0 * ang + wave_ph)) if ri == 1 else 0.0)
            vx = center.x + math.cos(ang) * rad * 0.96
            vy = center.y + math.sin(ang) * rad * 1.04
            vz = center.z + dz + wob
            ring.append(bm.verts.new((vx, vy, vz)))
        rings.append(ring)
    for ri in range(len(rings) - 1):
        mi = radii_z[ri][2]
        for s in range(segs):
            sn = (s + 1) % segs
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            f.material_index = mi
            f.smooth = True

    hat_rgb = rnd.choice(((0.68, 0.60, 0.46), (0.74, 0.68, 0.55), (0.58, 0.52, 0.42), (0.50, 0.54, 0.46)))
    band_rgb = rnd.choice(((0.22, 0.28, 0.24), (0.44, 0.24, 0.18), (0.18, 0.22, 0.28), (0.36, 0.30, 0.22)))
    m_hat = _simple_pbr(f"{name}_sunhat", hat_rgb, rough=0.88, sheen=0.45)
    m_band = _simple_pbr(f"{name}_sunhat_band", band_rgb, rough=0.84, sheen=0.35)
    _rigid_skinned_prop(f"{name}_widehat", bm, [m_hat, m_band], arm_obj, "head", coll)


def _attach_wraparound_eyewear(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], tail_pos: dict[str, Vector], coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """A4: Sleek 2300 slim wraparound smart eyewear skinned cleanly to `head` — clearly visible
    continuous curved low-profile smoked-amber/graphite wraparound lens band + slender titanium temples."""
    hp = head_pos["head"]
    tp = tail_pos["head"]
    eye_c = hp.lerp(tp, 0.48) + Vector((0.0, -0.098, 0.004))
    bm = bmesh.new()
    # Curved wraparound continuous lens ribbon across the brow/eyes (-72 deg .. +72 deg)
    n_seg = 14
    rx, ry = 0.080, 0.044
    lens_h = 0.042
    top_v = []
    bot_v = []
    for k in range(n_seg + 1):
        u = -1.0 + 2.0 * (k / n_seg)
        ang = u * math.radians(76.0)
        vx = eye_c.x + math.sin(ang) * rx
        vy = eye_c.y + (1.0 - math.cos(ang)) * ry
        # Slight aerodynamic taper toward temples
        hh = lens_h * (0.54 - 0.14 * u * u)
        top_v.append(bm.verts.new((vx, vy, eye_c.z + hh)))
        bot_v.append(bm.verts.new((vx, vy, eye_c.z - hh)))
    for k in range(n_seg):
        f = bm.faces.new((bot_v[k], bot_v[k + 1], top_v[k + 1], top_v[k]))
        f.material_index = 0
        f.smooth = True
    # Slim brushed-titanium upper brow frame & temple arms sweeping back to ears
    for k in range(n_seg):
        p0 = top_v[k].co + Vector((0.0, 0.003, 0.003))
        p1 = top_v[k + 1].co + Vector((0.0, 0.003, 0.003))
        _bm_add_strut(bm, p0, p1, 0.0065, 0.0065, segs=6, mat_idx=1)
    for side_idx, sx in ((0, -1.0), (n_seg, 1.0)):
        p_t0 = top_v[side_idx].co + Vector((0.0, 0.002, -0.004))
        p_t1 = Vector((eye_c.x + sx * 0.078, eye_c.y + 0.115, eye_c.z + 0.004))
        _bm_add_strut(bm, p_t0, p_t1, 0.0055, 0.0050, segs=6, mat_idx=1)

    lens_rgb = rnd.choice(((0.014, 0.018, 0.028), (0.032, 0.020, 0.012), (0.014, 0.028, 0.026)))
    m_lens = _simple_pbr(f"{name}_eyewear_lens", lens_rgb, rough=0.06, metallic=0.22)
    if "Coat Weight" in m_lens.node_tree.nodes["Principled BSDF"].inputs:
        m_lens.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.90
    m_frame = _simple_pbr(f"{name}_eyewear_frame", (0.58, 0.56, 0.50), rough=0.26, metallic=0.86)
    _rigid_skinned_prop(f"{name}_wrap_eyewear", bm, [m_lens, m_frame], arm_obj, "head", coll)


def _attach_uv_hood(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], tail_pos: dict[str, Vector], coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """A4: Close-fitted airy pale-linen 2300 UV sun hood / head-wrap hugging the crown and nape
    cleanly without any rigid neck-cone protrusion."""
    hp = head_pos["head"]
    tp = tail_pos["head"]
    c_mid = hp.lerp(tp, 0.54)
    bm = bmesh.new()
    segs = 20
    # Close-contoured soft linen head-hood wrapping smoothly over the crown and upper nape
    rings_spec = [
        (hp.z - 0.025, 0.104, 0.108, +0.016),  # soft collar/nape hem
        (c_mid.z - 0.02, 0.108, 0.116, +0.012), # ears & cheeks shade drape
        (c_mid.z + 0.04, 0.105, 0.118, +0.008), # upper temple arch
        (tp.z - 0.005, 0.092, 0.106, +0.010),  # crown curve
        (tp.z + 0.020, 0.056, 0.072, +0.014),  # soft draped crown top
    ]
    rings = []
    for zl, rx, ry, y_off in rings_spec:
        ring = []
        for s in range(segs):
            u = s / float(segs - 1)
            # Wrap cleanly around back & sides leaving the face open (-14 deg .. +194 deg; +Y is back)
            ang = math.radians(-14.0 + u * 208.0)
            vx = c_mid.x + math.cos(ang) * rx
            vy = c_mid.y + math.sin(ang) * ry + y_off
            ring.append(bm.verts.new((vx, vy, zl)))
        rings.append(ring)
    for ri in range(len(rings) - 1):
        for s in range(segs - 1):
            f = bm.faces.new((rings[ri][s], rings[ri][s + 1], rings[ri + 1][s + 1], rings[ri + 1][s]))
            f.material_index = 0
            f.smooth = True
    top_center = bm.verts.new((c_mid.x, c_mid.y + 0.018, tp.z + 0.024))
    for s in range(segs - 1):
        f = bm.faces.new((rings[-1][s], rings[-1][s + 1], top_center))
        f.material_index = 0
        f.smooth = True

    hood_rgb = rnd.choice(((0.76, 0.72, 0.64), (0.64, 0.60, 0.52), (0.50, 0.56, 0.48), (0.62, 0.46, 0.38)))
    m_hood = _simple_pbr(f"{name}_uv_hood_mat", hood_rgb, rough=0.88, sheen=0.62)
    _rigid_skinned_prop(f"{name}_uv_hood", bm, [m_hood], arm_obj, "head", coll)


def _attach_draped_wrap(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], coll: bpy.types.Collection, rnd: random.Random
) -> None:
    """A4: Close-fitting 2300 draped linen shoulder stole / wrap hugging the collarbones, shoulders,
    and upper back (zero bulky floating shell)."""
    sp = head_pos["spine_03"]
    nk = head_pos["neck_01"]
    bm = bmesh.new()
    segs = 22
    # Fitted linen shoulder stole draping closely over shoulders & upper torso
    layers = [
        (nk.z + 0.020, 0.090, 0.084, 0.004),
        (sp.z + 0.068, 0.196, 0.126, 0.012),
        (sp.z - 0.025, 0.210, 0.132, 0.018),
        (sp.z - 0.135, 0.194, 0.124, 0.022),
    ]
    rings = []
    asym = rnd.choice((-1.0, 1.0))
    for li, (z_l, rx, ry, back_off) in enumerate(layers):
        ring = []
        for s in range(segs):
            u = s / float(segs - 1)
            ang = math.radians(-35.0 + u * 250.0)
            pleat = 1.0 + 0.032 * math.sin(7.0 * ang) * (li / 3.0)
            vx = sp.x + math.cos(ang) * rx * pleat
            vy = sp.y + math.sin(ang) * ry * pleat + back_off * max(0.0, math.sin(ang))
            vz = z_l - 0.035 * max(0.0, math.sin(ang)) + asym * 0.028 * math.cos(ang) * (li / 3.0)
            ring.append(bm.verts.new((vx, vy, vz)))
        rings.append(ring)
    for ri in range(len(rings) - 1):
        for s in range(segs - 1):
            f = bm.faces.new((rings[ri][s], rings[ri][s + 1], rings[ri + 1][s + 1], rings[ri + 1][s]))
            f.material_index = 0
            f.smooth = True

    wrap_rgb = rnd.choice(((0.76, 0.72, 0.64), (0.62, 0.54, 0.42), (0.46, 0.54, 0.46), (0.60, 0.38, 0.28), (0.44, 0.52, 0.60)))
    m_wrap = _simple_pbr(f"{name}_wrap_mat", wrap_rgb, rough=0.88, sheen=0.64)
    _rigid_skinned_prop(f"{name}_uv_wrap", bm, [m_wrap], arm_obj, "spine_03", coll)


def _attach_wrist_wearable(
    name: str, arm_obj: bpy.types.Object, head_pos: dict[str, Vector], coll: bpy.types.Collection
) -> None:
    """Attach a slim 2300 matte-titanium wrist wearable band on the left wrist."""
    hp = head_pos["hand_l"]
    bm = bmesh.new()
    _bm_add_cyl(bm, 0.034, 0.034, 0.026, hp.x, hp.y, hp.z, segs=12, mat_idx=0, rot_y=math.radians(40.0))
    m0 = _simple_pbr(f"{name}_wearable", (0.14, 0.15, 0.16), rough=0.32, metallic=0.72)
    _rigid_skinned_prop(f"{name}_wrist", bm, [m0], arm_obj, "lowerarm_l", coll)


def _attach_exoskeleton(
    name: str,
    arm_obj: bpy.types.Object,
    head_pos: dict[str, Vector],
    tail_pos: dict[str, Vector],
    exo_kind: str,
    coll: bpy.types.Collection,
) -> None:
    """Attach a believable 2300 powered exoskeleton assist built in exact character-local coordinates
    and rigidly skinned to pelvis, thighs, calves, and spine so every joint articulates cleanly."""
    m_shell = _simple_pbr(f"{name}_exo_shell", (0.76, 0.72, 0.64), rough=0.38, metallic=0.14)
    m_carbon = _simple_pbr(f"{name}_exo_carbon", (0.10, 0.11, 0.13), rough=0.34, metallic=0.68)
    m_cuff = _simple_pbr(f"{name}_exo_cuff", (0.14, 0.16, 0.18), rough=0.78, sheen=0.3)
    m_led = bpy.data.materials.new(f"{name}_exo_led")
    m_led.use_nodes = True
    bsdf_l = m_led.node_tree.nodes["Principled BSDF"]
    bsdf_l.inputs["Base Color"].default_value = (0.15, 0.62, 0.48, 1.0)
    if "Emission Color" in bsdf_l.inputs:
        bsdf_l.inputs["Emission Color"].default_value = (0.20, 0.85, 0.60, 1.0)
        bsdf_l.inputs["Emission Strength"].default_value = 2.6

    mats = [m_shell, m_carbon, m_cuff, m_led]
    pv = head_pos["pelvis"]

    # Clearly readable sculpted hip-actuator belt & pale-ceramic dorsal power pack (+Y is BACK!)
    bm_pelv = bmesh.new()
    _bm_add_box(bm_pelv, 0.28, 0.088, 0.13, pv.x, pv.y + 0.165, pv.z + 0.04, mat_idx=0, bevel=0.018)
    _bm_add_box(bm_pelv, 0.042, 0.012, 0.014, pv.x, pv.y + 0.212, pv.z + 0.05, mat_idx=3)
    for side, sx in (("l", 1.0), ("r", -1.0)):
        th = head_pos[f"thigh_{side}"]
        _bm_add_box(bm_pelv, 0.036, 0.24, 0.082, th.x + sx * 0.105, pv.y + 0.01, pv.z + 0.02, mat_idx=2, bevel=0.008)
        _bm_add_cyl(bm_pelv, 0.054, 0.054, 0.042, th.x + sx * 0.130, th.y, th.z, segs=16, mat_idx=1, rot_y=math.pi * 0.5)
        _bm_add_cyl(bm_pelv, 0.034, 0.034, 0.052, th.x + sx * 0.135, th.y, th.z, segs=14, mat_idx=0, rot_y=math.pi * 0.5)
    _rigid_skinned_prop(f"{name}_exo_pelvis", bm_pelv, mats, arm_obj, "pelvis", coll)

    if exo_kind == "gait":
        for side, sx in (("l", 1.0), ("r", -1.0)):
            th = head_pos[f"thigh_{side}"]
            kn = head_pos[f"calf_{side}"]
            an = head_pos[f"foot_{side}"]
            # Bold lateral pale-ceramic/carbon thigh strut + sculpted knee actuator pod + cuff (readable at 12-20 m!)
            bm_t = bmesh.new()
            p_hip = th + Vector((sx * 0.128, 0.0, 0.0))
            p_kn = kn + Vector((sx * 0.104, 0.0, 0.0))
            _bm_add_strut(bm_t, p_hip, p_kn, 0.022, 0.019, segs=10, mat_idx=0)
            _bm_add_strut(bm_t, p_hip + Vector((0.0, 0.022, 0.0)), p_kn + Vector((0.0, 0.022, 0.0)), 0.014, 0.012, segs=8, mat_idx=1)
            mid_t = th.lerp(kn, 0.52)
            _bm_add_cyl(bm_t, 0.098, 0.090, 0.082, mid_t.x, mid_t.y, mid_t.z, segs=16, mat_idx=2)
            _bm_add_cyl(bm_t, 0.048, 0.048, 0.040, p_kn.x, p_kn.y, p_kn.z, segs=16, mat_idx=1, rot_y=math.pi * 0.5)
            _bm_add_cyl(bm_t, 0.028, 0.028, 0.048, p_kn.x + sx * 0.004, p_kn.y, p_kn.z, segs=12, mat_idx=0, rot_y=math.pi * 0.5)
            _rigid_skinned_prop(f"{name}_exo_thigh_{side}", bm_t, mats, arm_obj, f"thigh_{side}", coll)

            bm_c = bmesh.new()
            p_an = an + Vector((sx * 0.082, 0.0, 0.045))
            _bm_add_strut(bm_c, p_kn, p_an, 0.020, 0.016, segs=10, mat_idx=0)
            mid_c = kn.lerp(an, 0.45)
            _bm_add_cyl(bm_c, 0.074, 0.066, 0.072, mid_c.x, mid_c.y, mid_c.z, segs=16, mat_idx=2)
            _rigid_skinned_prop(f"{name}_exo_calf_{side}", bm_c, mats, arm_obj, f"calf_{side}", coll)

    elif exo_kind == "carry":
        sp = head_pos["spine_03"]
        bm_sp = bmesh.new()
        _bm_add_box(bm_sp, 0.22, 0.095, 0.42, sp.x, sp.y + 0.175, sp.z - 0.01, mat_idx=0, bevel=0.020)
        for side, sx in (("l", 1.0), ("r", -1.0)):
            sh = head_pos[f"upperarm_{side}"]
            _bm_add_strut(bm_sp, Vector((sp.x + sx * 0.09, sp.y + 0.15, sp.z + 0.16)), Vector((sh.x + sx * 0.04, sh.y, sh.z + 0.10)), 0.024, 0.020, segs=10, mat_idx=1)
            _bm_add_cyl(bm_sp, 0.048, 0.048, 0.040, sh.x + sx * 0.070, sh.y, sh.z + 0.02, segs=16, mat_idx=0, rot_y=math.pi * 0.5)
        _rigid_skinned_prop(f"{name}_exo_spine", bm_sp, mats, arm_obj, "spine_03", coll)

        # Modular industrial carry crate + articulated lower support arms cleanly in front of chest!
        sp2 = head_pos["spine_02"]
        bm_cr = bmesh.new()
        _bm_add_box(bm_cr, 0.44, 0.30, 0.26, sp2.x, sp2.y - 0.31, sp2.z + 0.02, mat_idx=0, bevel=0.014)
        _bm_add_box(bm_cr, 0.46, 0.32, 0.036, sp2.x, sp2.y - 0.31, sp2.z + 0.145, mat_idx=1, bevel=0.005)
        _bm_add_box(bm_cr, 0.34, 0.012, 0.060, sp2.x, sp2.y - 0.465, sp2.z + 0.02, mat_idx=1)
        m_crate = _simple_pbr(f"{name}_crate", (0.28, 0.38, 0.32), rough=0.60)
        _rigid_skinned_prop(f"{name}_exo_crate", bm_cr, [m_crate, m_carbon], arm_obj, "spine_02", coll)


# ---------- Main Human Builder ----------

def build_human(
    name: str,
    seed: int = 0,
    loc: tuple[float, float, float] = (0.0, 0.0, 0.0),
    heading: float = 0.0,
    sex: str | None = None,
    age_group: str | None = None,
    race: str | None = None,
    weight: float | None = None,
    muscle: float | None = None,
    height: float = 1.0,
    allow_hat: bool = True,
    with_parasol: bool = False,
    exo_kind: str | None = None,
    carry: str | None = None,
    eyewear: bool | None = None,
    is_elderly: bool = False,
    is_cyclist: bool = False,
    collection: bpy.types.Collection | None = None,
) -> dict:
    """Build a unique, morphed, clothed, rigged MakeHuman 2300 pedestrian at `loc` facing `heading`."""
    coll = collection or get_collection("Crowd")
    rnd = random.Random(seed)
    core = _load_core()
    packs_dir = core["packs_dir"]

    sex = sex or rnd.choice(("m", "f"))
    if is_elderly:
        age_group = "old"
    elif age_group is None:
        age_group = rnd.choices(("young", "middle", "old"), weights=(0.45, 0.35, 0.20))[0]
    if race is None:
        race = rnd.choices(("caucasian", "african", "asian", "mixed_ac", "mixed_sc"), weights=(0.46, 0.22, 0.18, 0.08, 0.06))[0]
    if weight is None:
        weight = rnd.uniform(-0.55, 0.72) if age_group != "child" else 0.0
    if muscle is None:
        muscle = rnd.uniform(-0.35, 0.45) if age_group != "old" else rnd.uniform(-0.55, -0.10)
    height_delta = max(-0.85, min(0.85, (height - 1.0) * 6.0 + rnd.uniform(-0.35, 0.35)))

    # 1. Morph MakeHuman base.obj in decimetres
    v_mh = _apply_morphs(core["base_verts"], race, sex, age_group, weight, muscle, height_delta)

    # 2. Pick outfit, shoes, hair, eyewear, hat, and carried props
    if age_group == "child":
        cloth_folders, outfit_kind = rnd.choice(OUTFITS_CHILD_M if sex == "m" else OUTFITS_CHILD_F)
    elif is_cyclist:
        # Cyclists wear flowing draped kimono wrap + wide trousers (never short-sleeve T-shirt + 2020s backpack!)
        cloth_folders, outfit_kind = (["mindfront_kimono", "toigo_harem_pants"], "wrap_set")
    elif exo_kind == "carry":
        cloth_folders, outfit_kind = rnd.choice(OUTFITS_WORKER)
    elif exo_kind == "gait" and sex == "f":
        cloth_folders, outfit_kind = rnd.choice(OUTFITS_FEMALE_TROUSERS)
    elif sex == "f":
        cloth_folders, outfit_kind = rnd.choice(OUTFITS_FEMALE)
    else:
        cloth_folders, outfit_kind = rnd.choice(OUTFITS_MALE)

    shoe_folder = rnd.choice(SHOES_CATALOG_M if sex == "m" else SHOES_CATALOG_F)
    all_garment_specs: list[tuple[str, str]] = [(f, "cloth") for f in cloth_folders]
    all_garment_specs.append((shoe_folder, "shoe"))

    # A4: ~84% of adults (and 100% of cyclists) wear clearly visible 2300 slim wraparound smart eyewear
    if eyewear is None:
        eyewear = is_cyclist or ((age_group != "child") and (rnd.random() < 0.84))

    # A4: Wide-brimmed woven summer sun hats (~38% of adults) OR close-fitted linen UV sun hoods (~34% of non-hat)
    has_wide_hat = allow_hat and (not with_parasol) and (age_group != "child") and (is_cyclist or rnd.random() < 0.38)
    has_uv_hood = allow_hat and (not has_wide_hat) and (not with_parasol) and (age_group != "child") and (rnd.random() < 0.34)
    has_wrap = (age_group != "child") and (exo_kind != "carry") and (not is_cyclist) and (rnd.random() < 0.65)

    # Load and fit shoes first so we know exact shoe-sole Z floor!
    fitted_garments: list[tuple[str, str, dict, np.ndarray]] = []
    delete_verts: set[int] = set()
    z_floor_mh = float(v_mh[: core["body_max_v"], 1].min())

    for folder, kind in all_garment_specs:
        adir = os.path.join(packs_dir, "clothes", folder)
        if not os.path.isdir(adir):
            continue
        mhclo = _load_mhclo(adir)
        v_fit_mh = _fit_mhclo_verts(mhclo, v_mh)
        if kind == "shoe":
            z_floor_mh = min(z_floor_mh, float(v_fit_mh[:, 1].min()))
        delete_verts.update(mhclo["delete_verts"])
        fitted_garments.append((folder, kind, mhclo, v_fit_mh))

    z_shift = z_floor_mh * 0.1
    v_bl = _mh_to_blender(v_mh, z_shift=z_shift)

    # 3. Build fitted MakeHuman `rig.game_engine` armature
    arm_obj, rest_q, head_pos, tail_pos = _build_armature(name, v_bl, coll)
    arm_obj.location = loc
    arm_obj.rotation_euler = (0.0, 0.0, heading)

    # 4. Build body mesh (deleting vertices covered by garments so nothing pokes through & triangles stay lean!)
    body_faces_v = []
    body_faces_uv = []
    for fv, fuv in zip(core["body_faces_v"], core["body_faces_uv"]):
        if not all(vi in delete_verts for vi in fv):
            body_faces_v.append(fv)
            body_faces_uv.append(fuv)

    skin_mat = _make_skin_material(f"{name}_skin", race, sex, age_group, rnd)
    _create_mesh_object(
        f"{name}_body",
        v_bl[: core["body_max_v"]],
        body_faces_v,
        core["base_uvs"],
        body_faces_uv,
        skin_mat,
        arm_obj,
        coll,
        core["vert_weights"][: core["body_max_v"]],
    )

    # 5. Build real textured eyeballs
    eye_dir = os.path.join(packs_dir, "eyes", "low-poly")
    if os.path.isdir(eye_dir):
        eye_mhclo = _load_mhclo(eye_dir)
        eye_v_bl = _mh_to_blender(_fit_mhclo_verts(eye_mhclo, v_mh), z_shift=z_shift)
        eye_choice = "brown" if race in ("african", "asian") else rnd.choice(EYE_MATERIALS)
        eye_mat = _make_eye_material(f"{name}_eye", eye_choice)
        _create_mesh_object(
            f"{name}_eyes",
            eye_v_bl,
            eye_mhclo["obj"]["faces_v"],
            eye_mhclo["obj"]["uvs"],
            eye_mhclo["obj"]["faces_uv"],
            eye_mat,
            arm_obj,
            coll,
            _transfer_mhclo_weights(eye_mhclo, core["vert_weights"]),
        )

    # 6. Build alpha-card hair & eyebrows
    if age_group == "old":
        hair_rgb = rnd.choice(HAIR_COLOURS_OLD)
    elif race in ("african", "asian"):
        hair_rgb = rnd.choice(HAIR_COLOURS_YOUNG[:2])
    else:
        hair_rgb = rnd.choice(HAIR_COLOURS_YOUNG)

    if race == "african" and rnd.random() < 0.45:
        hair_style = "afro01" if sex == "m" else rnd.choice(("afro01", "braid01", "short01", "ponytail01"))
    else:
        hair_style = rnd.choice(HAIR_STYLES_F if sex == "f" else HAIR_STYLES_M)

    hair_dir = os.path.join(packs_dir, "hair", hair_style)
    if os.path.isdir(hair_dir):
        h_mhclo = _load_mhclo(hair_dir)
        h_v_bl = _mh_to_blender(_fit_mhclo_verts(h_mhclo, v_mh), z_shift=z_shift)
        h_mat = _make_hair_material(f"{name}_hair_mat", h_mhclo["mat_info"], hair_rgb, is_eyebrow=False)
        _create_mesh_object(
            f"{name}_hair",
            h_v_bl,
            h_mhclo["obj"]["faces_v"],
            h_mhclo["obj"]["uvs"],
            h_mhclo["obj"]["faces_uv"],
            h_mat,
            arm_obj,
            coll,
            _transfer_mhclo_weights(h_mhclo, core["vert_weights"]),
        )

    brow_dir = os.path.join(packs_dir, "eyebrows", f"eyebrow{rnd.randint(1, 10):03d}")
    if os.path.isdir(brow_dir):
        b_mhclo = _load_mhclo(brow_dir)
        b_v_bl = _mh_to_blender(_fit_mhclo_verts(b_mhclo, v_mh), z_shift=z_shift)
        b_mat = _make_hair_material(f"{name}_brow_mat", b_mhclo["mat_info"], hair_rgb, is_eyebrow=True)
        _create_mesh_object(
            f"{name}_brows",
            b_v_bl,
            b_mhclo["obj"]["faces_v"],
            b_mhclo["obj"]["uvs"],
            b_mhclo["obj"]["faces_uv"],
            b_mat,
            arm_obj,
            coll,
            _transfer_mhclo_weights(b_mhclo, core["vert_weights"]),
        )

    # 7. Build fitted clothing, shoes, eyewear & hats
    top_col = rnd.choice(SUMMER_TOP_COLOURS)
    bot_col = rnd.choice(SUMMER_BOTTOM_COLOURS)
    shoe_col = rnd.choice(SHOE_COLOURS)
    for gi, (folder, kind, mhclo, v_fit_mh) in enumerate(fitted_garments):
        gv_bl = _mh_to_blender(v_fit_mh, z_shift=z_shift)
        if kind == "glasses":
            gmat = _make_cloth_material(f"{name}_glasses_mat", mhclo["mat_info"], (0.04, 0.045, 0.055), is_glasses=True)
        elif kind == "shoe":
            gmat = _make_cloth_material(f"{name}_shoe_mat", mhclo["mat_info"], shoe_col, is_shoe=True, keep_original_color_mix=0.25)
        elif kind == "hat":
            hat_col = rnd.choice(((0.62, 0.56, 0.44), (0.48, 0.43, 0.36), (0.20, 0.22, 0.25)))
            gmat = _make_cloth_material(f"{name}_hat_mat", mhclo["mat_info"], hat_col, keep_original_color_mix=0.15)
        else:
            is_bottom = any(k in folder for k in ("pants", "shorts", "jeans"))
            dye = bot_col if is_bottom else top_col
            # Full suits keep slightly more original multi-piece contrast (jacket vs shirt vs trouser)
            keep_orig = 0.32 if ("suit" in folder) else 0.14
            gmat = _make_cloth_material(f"{name}_cloth_{gi}", mhclo["mat_info"], dye, keep_original_color_mix=keep_orig)

        _create_mesh_object(
            f"{name}_{folder}",
            gv_bl,
            mhclo["obj"]["faces_v"],
            mhclo["obj"]["uvs"],
            mhclo["obj"]["faces_uv"],
            gmat,
            arm_obj,
            coll,
            _transfer_mhclo_weights(mhclo, core["vert_weights"]),
        )

    # 8. Carried props, wearables, parasols & powered exoskeleton assists
    if exo_kind is not None:
        _attach_exoskeleton(name, arm_obj, head_pos, tail_pos, exo_kind, coll)
        if exo_kind == "carry":
            carry = "exo_crate"

    if carry is None and exo_kind != "carry" and age_group != "child":
        if with_parasol:
            carry = "parasol"
        else:
            carry = rnd.choices(
                ("none", "backpack", "satchel", "tote_l", "coffee_r", "phone_r", "backpack_coffee"),
                weights=(0.24, 0.22, 0.16, 0.14, 0.10, 0.08, 0.06),
            )[0]

    if with_parasol:
        _attach_real_parasol(name, arm_obj, head_pos, coll, rnd)
    if eyewear:
        _attach_wraparound_eyewear(name, arm_obj, head_pos, tail_pos, coll, rnd)
    if has_wide_hat:
        _attach_wide_brim_hat(name, arm_obj, head_pos, tail_pos, coll, rnd)
    elif has_uv_hood:
        _attach_uv_hood(name, arm_obj, head_pos, tail_pos, coll, rnd)
    if has_wrap:
        _attach_draped_wrap(name, arm_obj, head_pos, coll, rnd)
    if carry in ("backpack", "backpack_coffee"):
        _attach_backpack(name, arm_obj, head_pos, coll, rnd)
    if carry == "satchel":
        _attach_satchel(name, arm_obj, head_pos, coll, rnd)
    if carry == "tote_l":
        _attach_tote(name, arm_obj, head_pos, "l", coll, rnd)
    if carry in ("coffee_r", "backpack_coffee"):
        _attach_coffee_cup(name, arm_obj, head_pos, "r", coll, rnd)
    if carry == "phone_r":
        _attach_phone_slate(name, arm_obj, head_pos, "r", coll)
    if age_group != "child" and rnd.random() < 0.30:
        _attach_wrist_wearable(name, arm_obj, head_pos, coll)

    # Measure exact morphed leg & arm lengths for mocap retargeting & analytical IK
    leg_l1 = (head_pos["calf_l"] - head_pos["thigh_l"]).length
    leg_l2 = (head_pos["foot_l"] - head_pos["calf_l"]).length
    leg_len = leg_l1 + leg_l2
    arm_l1 = (head_pos["lowerarm_l"] - head_pos["upperarm_l"]).length
    arm_l2 = (head_pos["hand_l"] - head_pos["lowerarm_l"]).length
    arm_len = arm_l1 + arm_l2

    cycles = get_walk_cycles()
    walk_cycle = cycles[seed % len(cycles)]

    return {
        "arm": arm_obj,
        "sex": sex,
        "age_group": age_group,
        "race": race,
        "rest": rest_q,
        "head": head_pos,
        "tail": tail_pos,
        "leg_len": leg_len,
        "arm_len": arm_len,
        "heading": heading,
        "has_parasol": with_parasol,
        "exo_kind": exo_kind,
        "carry": carry or "none",
        "walk_cycle": walk_cycle,
        "seed": seed,
    }


# ---------- Anatomical IK & CMU Mocap Retargeting ----------

def rot(X: float = 0.0, Y: float = 0.0, Z: float = 0.0) -> Quaternion:
    return Quaternion(Z_AXIS, Z) @ Quaternion(Y_AXIS, Y) @ Quaternion(X_AXIS, X)


def _solve_2bone_ik(
    root_pos: Vector,
    l1: float,
    l2: float,
    target_pos: Vector,
    pole_dir: Vector,
    u1_rest: Vector,
    u2_rest: Vector,
) -> tuple[Quaternion, Quaternion]:
    """Analytical 2-bone IK returning world-space delta rotations `(q1, q2)` from rest vectors."""
    d = target_pos - root_pos
    dist = max(0.08, min(d.length, (l1 + l2) * 0.996))
    dn = d.normalized()
    cos_a = (l1 * l1 + dist * dist - l2 * l2) / max(2.0 * l1 * dist, 1e-6)
    a = math.acos(max(-1.0, min(1.0, cos_a)))
    pole = pole_dir - dn * pole_dir.dot(dn)
    if pole.length < 1e-5:
        pole = Vector((0.0, -1.0, 0.0))
    pole.normalize()
    mid = root_pos + l1 * (math.cos(a) * dn + math.sin(a) * pole)
    end = root_pos + dn * dist
    q1 = u1_rest.rotation_difference((mid - root_pos).normalized())
    q2 = (q1 @ u2_rest).rotation_difference((end - mid).normalized()) @ q1
    return q1, q2


def _leg_ik(
    h: dict,
    side: str,
    acc_pelvis: Quaternion,
    hips_v: Vector,
    foot_target: Vector,
    foot_yaw: float,
    foot_pitch: float = 0.0,
) -> dict[str, Quaternion]:
    hp = h["head"]
    hip = hp["pelvis"] + hips_v + acc_pelvis @ (hp[f"thigh_{side}"] - hp["pelvis"])
    l1 = (hp[f"calf_{side}"] - hp[f"thigh_{side}"]).length
    l2 = (hp[f"foot_{side}"] - hp[f"calf_{side}"]).length
    u1 = (hp[f"calf_{side}"] - hp[f"thigh_{side}"]).normalized()
    u2 = (hp[f"foot_{side}"] - hp[f"calf_{side}"]).normalized()
    pole = Quaternion(Z_AXIS, foot_yaw) @ Vector((0.0, -1.0, 0.0))
    q_thigh, q_calf = _solve_2bone_ik(hip, l1, l2, foot_target, pole, u1, u2)
    q_foot = Quaternion(Z_AXIS, foot_yaw) @ Quaternion(X_AXIS, foot_pitch)
    return {
        f"thigh_{side}": acc_pelvis.inverted() @ q_thigh,
        f"calf_{side}": q_thigh.inverted() @ q_calf,
        f"foot_{side}": q_calf.inverted() @ q_foot,
    }


def _arm_ik(
    h: dict,
    side: str,
    acc_chest: Quaternion,
    chest_origin: Vector,
    hand_target_rel_shoulder: Vector,
    elbow_pole_rel: Vector | None = None,
    wrist_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, Quaternion]:
    """Analytical 2-bone Arm IK from morphed MakeHuman A-pose rest vectors (works for both mocap & props!)."""
    hp = h["head"]
    shoulder_rest = hp[f"upperarm_{side}"]
    shoulder = chest_origin + acc_chest @ (shoulder_rest - hp["spine_03"])
    l1 = (hp[f"lowerarm_{side}"] - shoulder_rest).length
    l2 = (hp[f"hand_{side}"] - hp[f"lowerarm_{side}"]).length
    u1 = (hp[f"lowerarm_{side}"] - shoulder_rest).normalized()
    u2 = (hp[f"hand_{side}"] - hp[f"lowerarm_{side}"]).normalized()

    target = shoulder + hand_target_rel_shoulder
    if elbow_pole_rel is not None and elbow_pole_rel.length > 1e-4:
        pole = elbow_pole_rel.normalized()
    else:
        sx = 1.0 if side == "l" else -1.0
        pole = Vector((sx * 0.35, 0.85, -0.35)).normalized()

    q_up, q_lo = _solve_2bone_ik(shoulder, l1, l2, target, pole, u1, u2)
    q_w = rot(X=wrist_euler[0], Y=wrist_euler[1], Z=wrist_euler[2])
    return {
        f"upperarm_{side}": acc_chest.inverted() @ q_up,
        f"lowerarm_{side}": q_up.inverted() @ q_lo,
        f"hand_{side}": q_w,
    }


def _apply_pose(
    h: dict,
    rotations: dict[str, Quaternion],
    hips: tuple[float, float, float] = (0.0, 0.0, 0.0),
    feet: dict[str, tuple[tuple[float, float, float], float, float]] | None = None,
    arms_ik: dict[str, tuple[Vector, Vector | None]] | None = None,
) -> None:
    """Apply spine/pelvis/head rotations, exact Leg IK, and Arm IK to MakeHuman `rig.game_engine`."""
    rest = h["rest"]
    hp = h["head"]
    pb = h["arm"].pose.bones
    rots = dict(rotations)
    hips_v = Vector(hips)

    acc_pelvis = rots.get("pelvis", Quaternion())
    # Accumulate spine rotation up to spine_03 for shoulder world position
    acc_chest = acc_pelvis.copy()
    p_cur = hp["pelvis"] + hips_v
    prev_b = "pelvis"
    for b in ("spine_01", "spine_02", "spine_03"):
        p_cur = p_cur + acc_chest @ (hp[b] - hp[prev_b])
        acc_chest = acc_chest @ rots.get(b, Quaternion())
        prev_b = b

    for side in ("l", "r"):
        if feet and side in feet:
            off, yaw, pitch = feet[side]
        else:
            off, yaw, pitch = ((0.0, 0.0, 0.0), 0.0, 0.0)
        rots.update(_leg_ik(h, side, acc_pelvis, hips_v, hp[f"foot_{side}"] + Vector(off), yaw, pitch))

    if arms_ik:
        for side, (hand_rel, pole_rel) in arms_ik.items():
            rots.update(_arm_ik(h, side, acc_chest, p_cur, hand_rel, pole_rel))

    for bname, rq in rest.items():
        if bname not in pb:
            continue
        b = pb[bname]
        b.rotation_mode = "QUATERNION"
        q = rots.get(bname)
        b.rotation_quaternion = rq.inverted() @ q @ rq if q is not None else Quaternion()

    # Pelvis location offset in pelvis bone-local space
    pb["pelvis"].location = rest["pelvis"].inverted() @ hips_v


def pose_walking(h: dict, dist_traveled: float, t_sec: float = 0.0, phase_offset: float = 0.0) -> None:
    """Retarget real CMU Motion Capture walking gait onto MakeHuman character `h` with exact
    ground contact (Z=0 stance foot) and natural per-arm prop overrides."""
    wc: WalkCycle = h["walk_cycle"]
    leg_len = h["leg_len"]
    arm_len = h["arm_len"]
    stride_m = wc.stride_per_leg_len * leg_len
    # Older pedestrians take slightly gentler strides
    age_scale = 0.84 if h["age_group"] == "old" else 1.0
    u = (phase_offset / (2.0 * math.pi) + dist_traveled / max(stride_m * age_scale, 0.6)) % 1.0
    s = wc.sample(u)

    # Pelvis & spine rotations from CMU mocap (+ gentle elderly stoop if age == 'old')
    stoop = 0.055 if h["age_group"] == "old" else 0.0
    pe = s["pelvis_euler"]
    ce = s["chest_euler"]
    he = s["head_euler"]

    # Natural subtle head glance variation while walking
    seed = h["seed"]
    glance_yaw = 0.10 * math.sin(0.55 * t_sec + seed * 1.7) + 0.04 * math.sin(1.3 * t_sec + seed)
    glance_pitch = -0.14 if h["carry"] == "phone_r" else (0.04 * math.sin(0.38 * t_sec + seed * 0.9))

    rots = {
        "pelvis": rot(X=float(pe[0]) * 0.65 + stoop * 0.4, Y=float(pe[1]) * 0.75, Z=float(pe[2]) * 0.85),
        "spine_01": rot(X=float(ce[0]) * 0.25 + stoop * 0.3, Y=float(ce[1]) * 0.30, Z=float(ce[2]) * 0.30),
        "spine_02": rot(X=float(ce[0]) * 0.35 + stoop * 0.3, Y=float(ce[1]) * 0.35, Z=float(ce[2]) * 0.35),
        "spine_03": rot(X=float(ce[0]) * 0.40, Y=float(ce[1]) * 0.35, Z=float(ce[2]) * 0.40),
        "neck_01": rot(X=float(he[0]) * 0.4 + glance_pitch * 0.4, Z=float(he[2]) * 0.4 + glance_yaw * 0.4),
        "head": rot(X=float(he[0]) * 0.6 + glance_pitch * 0.6, Z=float(he[2]) * 0.6 + glance_yaw * 0.6),
    }

    # Exact mocap foot offsets scaled to this character's leg_len (keep stance Z cleanly >= 0!)
    # Override MakeHuman's splayed A-pose rest ankle X (~+/-0.21 m) to natural narrow human walking stance (~+/-0.088 m)!
    fl = s["foot_l"] * leg_len * age_scale
    fr = s["foot_r"] * leg_len * age_scale
    min_fz = min(float(fl[2]), float(fr[2]))
    fl_z = max(0.0, float(fl[2]) - min_fz)
    fr_z = max(0.0, float(fr[2]) - min_fz)
    narrow_l = 0.088 - h["head"]["foot_l"].x
    narrow_r = -0.088 - h["head"]["foot_r"].x

    # Slight pelvis drop so knee never hyperextends at max stride reach
    hd = s["hips_delta"] * leg_len
    hips_off = (float(hd[0]) * 0.85, float(hd[1]) * 0.5, float(hd[2]) * 0.90 - 0.022)

    # Real mocap arm swing trajectories, with clean single-arm overrides for held props!
    hl = Vector((float(s["hand_l"][0]), float(s["hand_l"][1]), float(s["hand_l"][2]))) * arm_len
    hr = Vector((float(s["hand_r"][0]), float(s["hand_r"][1]), float(s["hand_r"][2]))) * arm_len
    el = Vector((float(s["elbow_l"][0]), float(s["elbow_l"][1]), float(s["elbow_l"][2]))) * arm_len
    er = Vector((float(s["elbow_r"][0]), float(s["elbow_r"][1]), float(s["elbow_r"][2]))) * arm_len

    # Keep mocap arms gently outside hips (avoid grazing wider coats/hips)
    hl.x = max(hl.x, 0.055)
    hr.x = min(hr.x, -0.055)

    carry = h["carry"]
    arms_ik: dict[str, tuple[Vector, Vector | None]] = {
        "l": (hl, el),
        "r": (hr, er),
    }
    if carry == "tote_l":
        arms_ik["l"] = (Vector((0.08, -0.04 + 0.03 * math.sin(u * 2.0 * math.pi), -arm_len * 0.86)), Vector((0.18, 0.22, -0.35)))
    if carry == "parasol" or h.get("has_parasol"):
        # Right hand holds parasol handle naturally near chest/shoulder height
        arms_ik["r"] = (Vector((-0.07, -0.26, -arm_len * 0.22)), Vector((-0.24, 0.15, -0.45)))
    elif carry in ("coffee_r", "backpack_coffee"):
        arms_ik["r"] = (Vector((-0.05, -0.27, -arm_len * 0.34)), Vector((-0.22, 0.25, -0.45)))
    elif carry == "phone_r":
        arms_ik["r"] = (Vector((0.02, -0.28, -arm_len * 0.30)), Vector((-0.22, 0.18, -0.48)))
    elif carry == "exo_crate":
        # Both hands securely gripping the modular crate carried by the exoskeleton
        arms_ik["l"] = (Vector((-0.01, -0.30, -arm_len * 0.42)), Vector((0.25, 0.18, -0.42)))
        arms_ik["r"] = (Vector((0.01, -0.30, -arm_len * 0.42)), Vector((-0.25, 0.18, -0.42)))

    _apply_pose(
        h,
        rots,
        hips=hips_off,
        feet={
            "l": ((narrow_l + float(fl[0]) * 0.55, float(fl[1]), fl_z), 0.04, float(s["foot_l_pitch"]) * 0.65),
            "r": ((narrow_r + float(fr[0]) * 0.55, float(fr[1]), fr_z), -0.04, float(s["foot_r_pitch"]) * 0.65),
        },
        arms_ik=arms_ik,
    )


def pose_standing(h: dict, variant: int = 0, t_sec: float = 0.0) -> None:
    """Living standing / chatting pose with contrapposto weight shift, breathing, head nods, and gestures."""
    seed = h["seed"]
    arm_len = h["arm_len"]
    sign = 1.0 if variant % 2 == 0 else -1.0
    breath = 0.008 * math.sin(1.4 * t_sec + seed)
    sway = 0.010 * math.sin(0.45 * t_sec + seed * 1.3)
    head_yaw = (0.20 if variant % 3 == 0 else (-0.18 if variant % 3 == 1 else 0.05)) + 0.09 * math.sin(0.65 * t_sec + seed)
    head_pitch = 0.04 * math.sin(1.1 * t_sec + seed * 0.7)

    rots = {
        "pelvis": rot(Y=sign * 0.035, Z=sign * 0.06),
        "spine_01": rot(X=0.01 + breath, Y=-sign * 0.02),
        "spine_02": rot(X=0.015 + breath, Y=-sign * 0.015, Z=-sign * 0.03),
        "spine_03": rot(X=0.01),
        "neck_01": rot(Z=head_yaw * 0.4, X=head_pitch * 0.4),
        "head": rot(Z=head_yaw * 0.6, X=head_pitch * 0.6),
    }

    # Natural conversational arm positions (varied across people, animated gently!)
    gest = 0.045 * math.sin(1.6 * t_sec + seed * 2.1)
    arms_ik: dict[str, tuple[Vector, Vector | None]] = {
        "l": (Vector((0.08, -0.05, -arm_len * 0.85)), Vector((0.25, 0.25, -0.35))),
        "r": (Vector((-0.08, -0.05, -arm_len * 0.85)), Vector((-0.25, 0.25, -0.35))),
    }
    if variant % 3 == 0:
        # Conversing gesture with right hand raised slightly
        arms_ik["r"] = (Vector((-0.04, -0.26, -arm_len * 0.40 + gest)), Vector((-0.25, 0.20, -0.45)))
    elif variant % 3 == 1:
        # Relaxed arms folded/lightly held in front
        arms_ik["l"] = (Vector((-0.05, -0.22, -arm_len * 0.52)), Vector((0.26, 0.16, -0.45)))
        arms_ik["r"] = (Vector((0.02, -0.24, -arm_len * 0.50)), Vector((-0.26, 0.16, -0.45)))

    carry = h["carry"]
    if carry == "parasol" or h.get("has_parasol"):
        arms_ik["r"] = (Vector((-0.07, -0.26, -arm_len * 0.22)), Vector((-0.24, 0.15, -0.45)))
    elif carry in ("coffee_r", "backpack_coffee"):
        arms_ik["r"] = (Vector((-0.05, -0.27, -arm_len * 0.34)), Vector((-0.22, 0.25, -0.45)))
    elif carry == "phone_r":
        arms_ik["r"] = (Vector((0.02, -0.28, -arm_len * 0.30)), Vector((-0.22, 0.18, -0.48)))
        rots["head"] = rot(X=-0.22, Z=0.04)

    narrow_l = 0.108 - h["head"]["foot_l"].x
    narrow_r = -0.108 - h["head"]["foot_r"].x
    _apply_pose(
        h,
        rots,
        hips=(sign * 0.022 + sway, 0.0, -0.016),
        feet={
            "l": ((narrow_l + 0.015, -0.04 * sign, 0.0), 0.14, 0.0),
            "r": ((narrow_r - 0.015, 0.04 * sign, 0.0), -0.16, 0.0),
        },
        arms_ik=arms_ik,
    )


def pose_sitting(h: dict, variant: int = 0, t_sec: float = 0.0, seat_height: float = 0.45) -> None:
    """Natural, varied seated postures (6 distinct asymmetric templates) for benches, café chairs,
    Walbrook stone steps, and open-sided passenger pods (feet firmly planted at Z=0)."""
    seed = h["seed"]
    arm_len = h["arm_len"]
    leg_len = h["leg_len"]
    hip_stand_z = h["head"]["pelvis"].z
    hip_drop = (seat_height + 0.07) - hip_stand_z

    v = abs(int(variant)) % 6
    breathe = 0.025 * math.sin(0.95 * t_sec + seed * 1.4)
    sway = 0.07 * math.sin(0.55 * t_sec + seed)
    gest = 0.03 * math.sin(1.25 * t_sec + seed)

    # Six genuinely distinct seated upper-body, arm & foot configurations (eliminates B8 cloned poses!)
    if v == 0:
        # Relaxed lean-back, right foot extended, left hand on knee, looking left
        lean, twist = -0.10, -0.06
        head_yaw, head_pitch = 0.28 + sway, 0.04 + breathe
        arms_ik = {
            "l": (Vector((-0.02, -0.26, -arm_len * 0.54)), Vector((0.26, 0.14, -0.45))),
            "r": (Vector((-0.10, -0.18, -arm_len * 0.58)), Vector((-0.30, 0.16, -0.45))),
        }
        fl_x, fr_x = 0.11, -0.12
        fl_y, fr_y = -leg_len * 0.34, -leg_len * 0.48
        fl_yaw, fr_yaw = 0.10, -0.14
    elif v == 1:
        # Leaning forward engaged in conversation, elbows near knees, gesturing gently
        lean, twist = 0.16, 0.08
        head_yaw, head_pitch = -0.26 + sway, -0.04 + breathe
        arms_ik = {
            "l": (Vector((-0.05, -0.34, -arm_len * 0.46 + gest)), Vector((0.28, 0.08, -0.42))),
            "r": (Vector((0.06, -0.35, -arm_len * 0.42 - gest)), Vector((-0.26, 0.08, -0.42))),
        }
        fl_x, fr_x = 0.13, -0.11
        fl_y, fr_y = -leg_len * 0.30, -leg_len * 0.26
        fl_yaw, fr_yaw = 0.16, -0.12
    elif v == 2:
        # Casual side-turn on bench: left arm draped back along seat rail, right hand in lap
        lean, twist = -0.05, 0.15
        head_yaw, head_pitch = -0.32 + sway, 0.05 + breathe
        arms_ik = {
            "l": (Vector((0.28, 0.12, -arm_len * 0.32)), Vector((0.35, 0.45, -0.20))),
            "r": (Vector((0.04, -0.25, -arm_len * 0.52)), Vector((-0.22, 0.16, -0.45))),
        }
        fl_x, fr_x = 0.15, -0.08
        fl_y, fr_y = -leg_len * 0.44, -leg_len * 0.36
        fl_yaw, fr_yaw = 0.20, 0.04
    elif v == 3:
        # Contemplative upright gaze toward landmarks, ankles tucked asymmetrically, hands clasped low
        lean, twist = 0.02, -0.12
        head_yaw, head_pitch = 0.18 + sway, 0.12 + breathe
        arms_ik = {
            "l": (Vector((-0.09, -0.26, -arm_len * 0.56)), Vector((0.24, 0.15, -0.45))),
            "r": (Vector((0.09, -0.26, -arm_len * 0.56)), Vector((-0.24, 0.15, -0.45))),
        }
        fl_x, fr_x = 0.07, -0.14
        fl_y, fr_y = -leg_len * 0.46, -leg_len * 0.25
        fl_yaw, fr_yaw = -0.04, -0.18
    elif v == 4:
        # Relaxed reverse side-turn: right arm draped along backrest, left hand resting on thigh
        lean, twist = -0.07, -0.15
        head_yaw, head_pitch = 0.30 + sway, 0.02 + breathe
        arms_ik = {
            "l": (Vector((-0.03, -0.27, -arm_len * 0.50)), Vector((0.24, 0.15, -0.45))),
            "r": (Vector((-0.28, 0.12, -arm_len * 0.34)), Vector((-0.35, 0.45, -0.20))),
        }
        fl_x, fr_x = 0.08, -0.15
        fl_y, fr_y = -leg_len * 0.36, -leg_len * 0.45
        fl_yaw, fr_yaw = -0.02, -0.22
    else:
        # Reading/relaxing forward tilt with relaxed knees apart and hand raised gently
        lean, twist = 0.11, 0.04
        head_yaw, head_pitch = -0.10 + sway, -0.18 + breathe
        arms_ik = {
            "l": (Vector((-0.06, -0.32, -arm_len * 0.44)), Vector((0.24, 0.14, -0.45))),
            "r": (Vector((0.04, -0.31, -arm_len * 0.40)), Vector((-0.24, 0.14, -0.45))),
        }
        fl_x, fr_x = 0.14, -0.13
        fl_y, fr_y = -leg_len * 0.38, -leg_len * 0.32
        fl_yaw, fr_yaw = 0.14, -0.14

    rots = {
        "pelvis": rot(X=-0.12 + lean * 0.25, Z=twist * 0.35),
        "spine_01": rot(X=0.06 + lean * 0.40, Z=twist * 0.35),
        "spine_02": rot(X=0.05 + lean * 0.45, Z=twist * 0.30),
        "spine_03": rot(X=0.02),
        "neck_01": rot(Z=head_yaw * 0.4, X=head_pitch * 0.4),
        "head": rot(Z=head_yaw * 0.6, X=head_pitch * 0.6),
    }

    if h["carry"] in ("coffee_r", "backpack_coffee"):
        arms_ik["r"] = (Vector((-0.03, -0.30, -arm_len * 0.34)), Vector((-0.24, 0.16, -0.45)))
    elif h["carry"] == "phone_r":
        arms_ik["r"] = (Vector((0.02, -0.29, -arm_len * 0.34)), Vector((-0.24, 0.16, -0.45)))
        rots["head"] = rot(X=-0.22, Z=0.06)

    narrow_l = fl_x - h["head"]["foot_l"].x
    narrow_r = fr_x - h["head"]["foot_r"].x
    _apply_pose(
        h,
        rots,
        hips=(0.0, 0.06, hip_drop),
        feet={
            "l": ((narrow_l, fl_y, 0.0), fl_yaw, 0.0),
            "r": ((narrow_r, fr_y, 0.0), fr_yaw, 0.0),
        },
        arms_ik=arms_ik,
    )


def pose_sitting_lawn(h: dict, variant: int = 0, t_sec: float = 0.0) -> None:
    """Five varied, relaxed seated-on-blanket postures for St Paul's churchyard meadow."""
    seed = h["seed"]
    arm_len = h["arm_len"]
    leg_len = h["leg_len"]
    hip_drop = 0.10 - h["head"]["pelvis"].z
    v = abs(int(variant)) % 5
    sway = 0.06 * math.sin(0.5 * t_sec + seed)

    if v == 0:
        # Leaning back on right hand, left arm resting on bent knee, gazing up slightly
        rots = {"pelvis": rot(X=-0.18), "spine_01": rot(X=0.04, Z=-0.08), "spine_02": rot(X=0.04), "head": rot(X=0.10, Z=0.28 + sway)}
        arms_ik = {
            "l": (Vector((-0.02, -0.26, -arm_len * 0.44)), Vector((0.26, 0.15, -0.45))),
            "r": (Vector((-0.16, 0.18, -arm_len * 0.72)), Vector((-0.20, 0.42, -0.20))),
        }
        feet = {
            "l": ((0.14, -leg_len * 0.54, 0.01), 0.24, 0.15),
            "r": ((-0.12, -leg_len * 0.42, 0.01), -0.28, 0.12),
        }
    elif v == 1:
        # Leaning back on BOTH hands enjoying the June morning sun & St Paul's view
        rots = {"pelvis": rot(X=-0.24), "spine_01": rot(X=-0.06), "spine_02": rot(X=-0.04), "head": rot(X=0.16, Z=-0.12 + sway)}
        arms_ik = {
            "l": (Vector((0.15, 0.20, -arm_len * 0.72)), Vector((0.22, 0.45, -0.18))),
            "r": (Vector((-0.15, 0.20, -arm_len * 0.72)), Vector((-0.22, 0.45, -0.18))),
        }
        feet = {
            "l": ((0.18, -leg_len * 0.68, 0.01), 0.18, 0.18),
            "r": ((-0.16, -leg_len * 0.62, 0.01), -0.22, 0.14),
        }
    elif v == 2:
        # Upright leaning slightly forward chatting, knees drawn comfortably close
        rots = {"pelvis": rot(X=-0.08), "spine_01": rot(X=0.12, Z=0.10), "spine_02": rot(X=0.12), "head": rot(X=-0.04, Z=-0.26 + sway)}
        arms_ik = {
            "l": (Vector((-0.06, -0.32, -arm_len * 0.44)), Vector((0.28, 0.12, -0.42))),
            "r": (Vector((0.06, -0.30, -arm_len * 0.46)), Vector((-0.28, 0.12, -0.42))),
        }
        feet = {
            "l": ((0.08, -leg_len * 0.36, 0.01), 0.32, 0.08),
            "r": ((-0.08, -leg_len * 0.38, 0.01), -0.34, 0.08),
        }
    elif v == 3:
        # Propped on left hand, right leg stretched long, reading/holding cup
        rots = {"pelvis": rot(X=-0.15), "spine_01": rot(X=0.05, Z=0.08), "spine_02": rot(X=0.06), "head": rot(X=-0.14, Z=0.14 + sway)}
        arms_ik = {
            "l": (Vector((0.16, 0.16, -arm_len * 0.70)), Vector((0.20, 0.40, -0.20))),
            "r": (Vector((0.02, -0.28, -arm_len * 0.40)), Vector((-0.26, 0.15, -0.45))),
        }
        feet = {
            "l": ((0.12, -leg_len * 0.42, 0.01), 0.22, 0.10),
            "r": ((-0.18, -leg_len * 0.72, 0.01), -0.18, 0.18),
        }
    else:
        # Relaxed cross-legged upright meditation/conversation pose
        rots = {"pelvis": rot(X=-0.06), "spine_01": rot(X=0.06, Z=-0.06), "spine_02": rot(X=0.06), "head": rot(X=0.04, Z=0.22 + sway)}
        arms_ik = {
            "l": (Vector((0.04, -0.22, -arm_len * 0.56)), Vector((0.28, 0.14, -0.45))),
            "r": (Vector((-0.04, -0.22, -arm_len * 0.56)), Vector((-0.28, 0.14, -0.45))),
        }
        feet = {
            "l": ((-0.04, -leg_len * 0.34, 0.02), -0.45, 0.12),
            "r": ((0.04, -leg_len * 0.36, 0.02), 0.45, 0.12),
        }
    _apply_pose(h, rots, hips=(0.0, 0.10, hip_drop), feet=feet, arms_ik=arms_ik)


def arm(
    side: str,
    lift: float = 0.08,
    plane: float = 0.4,
    rotate: float = 0.0,
    elbow: float = 0.15,
    forearm: float = 0.0,
    wrist: float = 0.0,
    deviation: float = 0.0,
    clavicle: float = 0.0,
    curl: float = 0.35,
    fist: bool = False,
) -> dict[str, tuple[Vector, Vector | None]]:
    """Return an Arm IK target spec compatible with `pose_custom(...)` for classical sculptures/poses."""
    sx = 1.0 if side == "l" else -1.0
    lift = max(0.0, min(2.8, lift))
    plane = max(-0.55, min(2.2, plane))
    # Direction from shoulder: lift=0 is straight down (-Z), lift=pi/2 is horizontal at azimuth `plane`
    d_up = Vector((sx * math.sin(lift) * math.cos(plane), -math.sin(lift) * math.sin(plane), -math.cos(lift))).normalized()
    # Fold forearm forward/inward by `elbow`
    bend_dir = Vector((-sx * 0.25, -0.85, 0.45)).normalized()
    d_lo = (d_up * math.cos(elbow) + bend_dir * math.sin(elbow)).normalized()
    hand_rel = (d_up * 0.26 + d_lo * 0.25)
    elbow_pole = Vector((sx * 0.45, 0.70, -0.35)).normalized()
    return {f"_arm_ik_{side}": (hand_rel, elbow_pole)}


def pose_custom(
    h: dict,
    rotations: dict,
    hips: tuple[float, float, float] = (0.0, 0.0, 0.0),
    feet: dict | None = None,
) -> None:
    """Apply an arbitrary custom anatomical pose (used by classical pediment relief baking)."""
    rots: dict[str, Quaternion] = {}
    arms_ik: dict[str, tuple[Vector, Vector | None]] = {}
    for k, v in rotations.items():
        if k == "_arm_ik_l":
            arms_ik["l"] = v
        elif k == "_arm_ik_r":
            arms_ik["r"] = v
        elif k == "Head":
            rots["head"] = v
        else:
            rots[k] = v
    feet_norm: dict[str, tuple[tuple[float, float, float], float, float]] = {}
    if feet:
        for side, spec in feet.items():
            if len(spec) == 2:
                feet_norm[side] = (spec[0], spec[1], 0.0)
            else:
                feet_norm[side] = spec
    _apply_pose(h, rots, hips=hips, feet=feet_norm, arms_ik=arms_ik if arms_ik else None)


def pose_cycling(h: dict, pedal_phase: float, is_cargo: bool = False) -> None:
    """B8-fixed city-commuter / cargo cyclist pose: pelvis seated squarely on the saddle, both
    ankles/feet locked onto the exact external pedal coordinates (x = +/-0.175 m, clearing frame &
    cargo box completely), and hands resting cleanly on the handlebar grips."""
    hp = h["head"]
    arm_len = h["arm_len"]
    # Exact bike-to-rider coordinates matching `_build_bicycle_mesh` in crowd.py:
    # Rider armature origin sits at bike-local (0.0, 0.44, 0.0) for cargo or (0.0, 0.30, 0.0) for commuter.
    # Bottom bracket sits at bike-local (0.0, +0.08, 0.31) for cargo or (0.0, -0.02, 0.31) for commuter.
    # => Crank center relative to rider origin:
    bb_y = -0.36 if is_cargo else -0.32
    bb_z = 0.31
    crank_r = 0.155
    pedal_x = 0.175  # cleanly outside chainstay/frame tubes!

    s, c = math.sin(pedal_phase), math.cos(pedal_phase)
    # Exact pedal positions in rider local space + ankle height offset (+0.075 m above pedal top)
    fl_target = Vector((pedal_x, bb_y - crank_r * c, bb_z + crank_r * s + 0.075))
    fr_target = Vector((-pedal_x, bb_y + crank_r * c, bb_z - crank_r * s + 0.075))

    # Seat pelvis squarely on the saddle top (z ~ 0.96 m -> pelvis joint ~ 0.99 m)
    saddle_pelvis_z = 0.98 if is_cargo else 0.97
    hip_drop = saddle_pelvis_z - hp["pelvis"].z

    rots = {
        "pelvis": rot(X=0.16),
        "spine_01": rot(X=0.12),
        "spine_02": rot(X=0.08),
        "spine_03": rot(X=0.04),
        "neck_01": rot(X=-0.10),
        "head": rot(X=-0.18),
    }
    # Lock hands directly onto the exact handlebar grip coordinates in rider-local space!
    # Cargo bike: rider at y=0.44, handlebar grips at (±0.27, -0.14, 1.08) -> rider-local (±0.27, -0.58, 1.08)
    # Commuter:   rider at y=0.30, handlebar grips at (±0.26, -0.40, 1.04) -> rider-local (±0.26, -0.70, 1.04)
    grip_x = 0.27 if is_cargo else 0.26
    grip_y = -0.58 if is_cargo else -0.70
    grip_z = 1.08 if is_cargo else 1.04
    # Approximate posed shoulder location (shifted by hip_drop + forward spine lean)
    sh_l_approx = hp["upperarm_l"] + Vector((0.0, -0.14, hip_drop - 0.03))
    sh_r_approx = hp["upperarm_r"] + Vector((0.0, -0.14, hip_drop - 0.03))
    arms_ik = {
        "l": (Vector((grip_x, grip_y, grip_z)) - sh_l_approx, Vector((0.28, 0.20, -0.55))),
        "r": (Vector((-grip_x, grip_y, grip_z)) - sh_r_approx, Vector((-0.28, 0.20, -0.55))),
    }
    _apply_pose(
        h,
        rots,
        hips=(0.0, 0.02, hip_drop),
        feet={
            "l": (tuple(fl_target - hp["foot_l"]), 0.0, 0.05),
            "r": (tuple(fr_target - hp["foot_r"]), 0.0, 0.05),
        },
        arms_ik=arms_ik,
    )
