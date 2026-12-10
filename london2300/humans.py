"""Realistic rigged summer pedestrians (bpy) built from Quaternius's CC0 Universal Base Characters
(auto-downloaded once from itch.io into assets/quaternius/universal-base-characters/).

Adapted from alignmentexplained/pipeline3d/humans.py for a warm June morning in London 2300:
- Summer warm-weather wardrobe (breathable linen/cotton light tones, t-shirts, short sleeves,
  summer dresses, skirts, shorts, chinos, trainers)
- Optional woven sun hats, slim eyewear, tote bags, and light sun parasols
- Anatomical bone posing with leg IK for smooth walking gait, standing/chatting, sitting on
  benches/café chairs, and upright city cycling.

Local axes: figure faces -Y, left is +X, feet at Z=0, ~1.72 m tall at height=1.0.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import urllib.parse
import urllib.request
import zipfile

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

from .config import ASSETS_DIR
from .scene_utils import get_collection, link_obj

PACK_DIR = os.path.join(ASSETS_DIR, "quaternius", "universal-base-characters")
ITCH_URL = "https://quaternius.itch.io/universal-base-characters"
KEEP_PREFIXES = (
    "Base Characters/Godot - UE/",
    "Base Characters/Textures/T_",
    "Hairstyles/Rigged to Head Bone/glTF",
    "License",
)
BODIES = {"m": "Superhero_Male_FullBody", "f": "Superhero_Female_FullBody"}
SKIN_TEX = {
    ("m", "light"): "T_Superhero_Male_Ligh",
    ("m", "dark"): "T_Superhero_Male_Dark",
    ("f", "light"): "T_Superhero_Female_Light_BaseColor",
    ("f", "dark"): "T_Superhero_Female_Dark_BaseColor",
}
HAIR_STYLES = {
    "m": ("Hair_SimpleParted", "Hair_Buzzed", "Hair_SimpleParted"),
    "f": ("Hair_Long", "Hair_Buns", "Hair_BuzzedFemale", "Hair_Long"),
}
BEARD = "Hair_Beard"

HAIR_COLOURS = (
    (0.015, 0.011, 0.009),  # black
    (0.045, 0.024, 0.012),  # dark brown
    (0.10, 0.055, 0.025),   # chestnut
    (0.28, 0.19, 0.09),     # dark blonde
    (0.14, 0.05, 0.02),     # auburn
    (0.32, 0.31, 0.29),     # silver-grey
)
SKIN_TINTS = (
    ("light", (1.0, 0.92, 0.87)),
    ("light", (0.94, 0.79, 0.67)),
    ("light", (0.85, 0.66, 0.52)),
    ("dark", (1.0, 0.94, 0.89)),
    ("dark", (0.64, 0.52, 0.45)),
)

# Warm June 2300 London summer wardrobe (linear RGB): breathable light linen & muted summer tones
SUMMER_TOPS = (
    (0.76, 0.74, 0.68),  # off-white linen
    (0.68, 0.63, 0.52),  # warm sand
    (0.46, 0.56, 0.66),  # pale sky blue
    (0.34, 0.44, 0.34),  # sage green
    (0.56, 0.28, 0.20),  # terracotta
    (0.66, 0.52, 0.26),  # muted ochre
    (0.64, 0.48, 0.46),  # dusty rose
    (0.14, 0.20, 0.30),  # summer navy
    (0.54, 0.54, 0.52),  # light stone grey
    (0.18, 0.19, 0.20),  # light charcoal
)
SUMMER_BOTTOMS = (
    (0.48, 0.43, 0.35),  # khaki / stone chinos
    (0.62, 0.58, 0.50),  # pale linen trousers
    (0.10, 0.15, 0.24),  # light denim
    (0.16, 0.18, 0.22),  # slate cotton
    (0.06, 0.07, 0.09),  # dark navy
    (0.26, 0.28, 0.22),  # olive chinos
)
SUMMER_SHOES = (
    (0.68, 0.66, 0.62),  # off-white trainers
    (0.14, 0.10, 0.08),  # brown leather loafers/sandals
    (0.05, 0.055, 0.06), # dark trainers
    (0.34, 0.28, 0.22),  # tan suede
)

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
_library: dict = {}


def reset_library() -> None:
    """Clear cached Blender datablock pointers after a scene reset."""
    _library.clear()


def fetch_pack() -> str:
    """Return path to extracted CC0 Quaternius Universal Base Characters, downloading on first use."""
    root = os.path.join(PACK_DIR, "Universal Base Characters[Standard]")
    if os.path.exists(os.path.join(root, "License_Standard.txt")):
        return root
    os.makedirs(PACK_DIR, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    opener.addheaders = [("User-Agent", "london-2300-scene-builder/1.0")]

    def post(url: str, token: str):
        data = urllib.parse.urlencode({"csrf_token": token}).encode()
        return json.loads(opener.open(url, data).read())

    def token(html: str) -> str:
        m = re.search(r'name="csrf_token" value="([^"]+)"', html)
        if not m:
            raise RuntimeError(f"Could not extract CSRF token from {ITCH_URL}")
        return m.group(1)

    print("Downloading CC0 Quaternius Universal Base Characters...", flush=True)
    page = opener.open(ITCH_URL).read().decode()
    dl = opener.open(post(f"{ITCH_URL}/download_url", token(page))["url"]).read().decode()
    uploads = {n: i for i, n in re.findall(r'data-upload_id="(\d+)".*?title="([^"]+\.zip)"', dl, re.S)}
    name = "Universal Base Characters[Standard].zip"
    if name not in uploads:
        raise RuntimeError(f"{name} not found in {sorted(uploads)}")
    url = post(f"{ITCH_URL}/file/{uploads[name]}?source=game_download", token(dl))["url"]
    with zipfile.ZipFile(io.BytesIO(opener.open(url).read())) as zf:
        members = [m for m in zf.namelist() if any(k in m for k in KEEP_PREFIXES) and not m.endswith("/")]
        zf.extractall(PACK_DIR, members)
    return root


def _simple_mat(name: str, rgb: tuple[float, float, float], rough: float = 0.7) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    return m


def _import_gltf_to_lib(path: str) -> dict[str, list[bpy.types.Object]]:
    lib = bpy.data.collections.get("humans_library") or bpy.data.collections.new("humans_library")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = set(bpy.data.objects) - before
    out: dict[str, list[bpy.types.Object]] = {"ARMATURE": [], "MESH": []}
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        if o.type == "MESH" and not o.vertex_groups:
            bpy.data.objects.remove(o)
            continue
        lib.objects.link(o)
        if o.type in out:
            out[o.type].append(o)
    return out


def _load_sex(sex: str) -> dict:
    if sex not in _library:
        root = fetch_pack()
        objs = _import_gltf_to_lib(os.path.join(root, "Base Characters", "Godot - UE", BODIES[sex] + ".gltf"))
        (arm,) = objs["ARMATURE"]
        meshes = {o.name.split(".")[0]: o for o in objs["MESH"]}
        body = next(o for n, o in meshes.items() if n.lower().startswith("superhero"))
        bones = arm.data.bones
        rest = {b.name: b.matrix_local.to_quaternion() for b in bones}
        head = {b.name: b.head_local.copy() for b in bones}
        _library[sex] = dict(arm=arm, body=body, eyes=meshes["Eyes"], brows=meshes["Eyebrows"], rest=rest, head=head)
    return _library[sex]


def _load_hair(style: str) -> bpy.types.Object:
    key = "hair:" + style
    if key not in _library:
        folder = os.path.join(fetch_pack(), "Hairstyles", "Rigged to Head Bone", "glTF (Godot -Unreal)")
        objs = _import_gltf_to_lib(os.path.join(folder, style + ".gltf"))
        (_library[key],) = objs["MESH"]
    return _library[key]


def _skinned(name: str, src: bpy.types.Object, arm: bpy.types.Object, coll: bpy.types.Collection, mesh=None, material=None):
    o = bpy.data.objects.new(name, mesh or src.data)
    link_obj(o, coll)
    for g in src.vertex_groups:
        if g.name not in o.vertex_groups:
            o.vertex_groups.new(name=g.name)
    o.parent = arm
    mod = o.modifiers.new("armature", "ARMATURE")
    mod.object = arm
    if material is not None:
        if not o.material_slots:
            o.data.materials.append(material)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = material
    return o


def _load_char_image(root: str, name: str, is_color: bool) -> bpy.types.Image:
    img = bpy.data.images.load(os.path.join(root, "Base Characters", "Textures", name + ".png"), check_existing=True)
    img.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    return img


def _textured_skin(name: str, root: str, colour_tex: str, tint: tuple[float, float, float], normal_tex: str | None = None, rough: float = 0.52, sss: float = 0.08):
    m = _simple_mat(name, (1, 1, 1), rough=rough)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _load_char_image(root, colour_tex, True)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    mix.inputs["B"].default_value = (*tint, 1.0)
    nt.links.new(tex.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    if normal_tex:
        nor = nt.nodes.new("ShaderNodeTexImage")
        nor.image = _load_char_image(root, normal_tex, False)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if sss and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Radius"].default_value = (0.012, 0.004, 0.002)
    return m


def _fabric_mat(name: str, colour: tuple[float, float, float], rough: float = 0.84, sheen: float = 0.35, wrinkles: float = 0.30, scale: float = 6.5):
    m = _simple_mat(name, colour, rough=rough)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale * 0.35)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Detail"].default_value = 3.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = wrinkles
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _landmarks(lib: dict) -> dict[str, float]:
    h = lib["head"]
    return dict(
        neck=h["neck_01"].z,
        chest=h["spine_03"].z,
        waist=h["pelvis"].z + 0.06,
        crotch=h["thigh_l"].z - 0.10,
        knee=h["calf_l"].z,
        ankle=h["foot_l"].z,
        shoulder=h["upperarm_l"].x,
        elbow=h["lowerarm_l"].x,
        wrist=h["hand_l"].x,
    )


def _body_part(name: str, lib: dict, cut) -> bpy.types.Mesh:
    bm = bmesh.new()
    bm.from_mesh(lib["body"].data)
    bm.normal_update()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if cut(v)], context="VERTS")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    return me


def _covered(covers):
    inside = lambda v: any(c(v.co) for c, _ in covers)
    return lambda v: inside(v) and all(inside(e.other_vert(v)) for e in v.link_edges)


def _shell(name: str, lib: dict, arm: bpy.types.Object, coll: bpy.types.Collection, keep, offset, material, smooth=0.5, iterations=3, hull=False):
    bm = bmesh.new()
    bm.from_mesh(lib["body"].data)
    bm.normal_update()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not keep(v.co)], context="VERTS")
    for v in bm.verts:
        v.co += v.normal * offset
    if hull:
        skin = set(bm.faces)
        for side in (1, -1):
            bmesh.ops.convex_hull(bm, input=[v for v in bm.verts if v.co.x * side > 0])
        bmesh.ops.delete(bm, geom=list(skin), context="FACES_ONLY")
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    o = _skinned(name, lib["body"], arm, coll, mesh=me)
    o.data.materials.clear()
    o.data.materials.append(material)
    o.modifiers.remove(o.modifiers["armature"])
    if smooth:
        s = o.modifiers.new("drape", "LAPLACIANSMOOTH")
        s.lambda_factor = smooth
        s.iterations = iterations
        s.use_volume_preserve = True
    if hull:
        o.modifiers.new("round", "SUBSURF").levels = 1
    else:
        sol = o.modifiers.new("hem", "SOLIDIFY")
        sol.thickness = 0.004
        sol.offset = -1
    # Bake static garment drape/solidify/subsurf modifiers once into the rest mesh so per-frame
    # animation only evaluates fast ARMATURE skinning (saves ~1.2s CPU rebuild per frame!).
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = o.evaluated_get(deps)
    baked_me = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=deps)
    baked_me.name = f"{name}_baked"
    o.modifiers.clear()
    old_me = o.data
    o.data = baked_me
    if old_me.users == 0:
        bpy.data.meshes.remove(old_me)

    mod = o.modifiers.new("armature", "ARMATURE")
    mod.object = arm
    return o


def _skirt(name: str, lib: dict, arm: bpy.types.Object, coll: bpy.types.Collection, top: float, hem: float, flare: float, material):
    verts = [v.co for v in lib["body"].data.vertices if abs(v.co.x) < 0.3]

    def section(z: float):
        near = [v for v in verts if abs(v.z - z) < 0.025]
        if not near:
            near = [min(verts, key=lambda v: abs(v.z - z))]
        return (max(abs(v.x) for v in near), min(v.y for v in near), max(v.y for v in near))

    rings, n = 8, 30
    me = bpy.data.meshes.new(name)
    co, wts = [], []
    for j in range(rings + 1):
        s = j / rings
        z = top + (hem - top) * s
        rx, y0, y1 = section(z) if z > lib["head"]["calf_l"].z + 0.05 else section(hem + 0.05)
        grow = 0.014 + flare * s * s
        wide = 1.2 + 0.12 * s
        for i in range(n):
            a = 2 * math.pi * i / n
            fold = 0.012 * s * math.sin(7 * a + 2 * s)
            x = (rx * wide + grow + fold) * math.sin(a)
            y = (y0 + y1) / 2 + ((y1 - y0) / 2 * wide + grow + fold) * -math.cos(a)
            co.append((x, y, z))
            side = min(1.0, max(0.0, 0.5 + x / 0.16))
            leg = 0.9 * s ** 0.7
            wts.append({"pelvis": 1 - leg, "thigh_l": leg * side, "thigh_r": leg * (1 - side)})
    faces = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(rings) for i in range(n)]
    me.from_pydata(co, [], faces)
    for f in me.polygons:
        f.use_smooth = True
    me.materials.append(material)
    o = bpy.data.objects.new(name, me)
    link_obj(o, coll)
    o.parent = arm
    groups = {g: o.vertex_groups.new(name=g) for g in ("pelvis", "thigh_l", "thigh_r")}
    for i, w in enumerate(wts):
        for g, v in w.items():
            if v > 0:
                groups[g].add([i], v, "REPLACE")
    sol = o.modifiers.new("hem", "SOLIDIFY")
    sol.thickness = 0.004
    sol.offset = -1
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = o.evaluated_get(deps)
    baked_me = bpy.data.meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=deps)
    baked_me.name = f"{name}_baked"
    o.modifiers.clear()
    old_me = o.data
    o.data = baked_me
    if old_me.users == 0:
        bpy.data.meshes.remove(old_me)

    mod = o.modifiers.new("armature", "ARMATURE")
    mod.object = arm
    return o


def _attach_sun_hat(name: str, arm: bpy.types.Object, lib: dict, coll: bpy.types.Collection, rnd: random.Random):
    """Attach a woven straw/linen summer sun hat parented to the head bone."""
    bm = bmesh.new()
    # Wide brim + softly domed crown
    segs = 18
    brim_r = rnd.uniform(0.18, 0.23)
    crown_r = 0.102
    crown_h = 0.088
    # Brim disc
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=brim_r, radius2=brim_r * 0.96, depth=0.010)
    # Crown
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=crown_r, radius2=crown_r * 0.84, depth=crown_h)
    for v in ret["verts"]:
        v.co.z += crown_h * 0.5
    # Hat band
    ret_b = bmesh.ops.create_cone(bm, cap_ends=False, segments=segs, radius1=crown_r * 1.02, radius2=crown_r * 1.00, depth=0.024)
    for v in ret_b["verts"]:
        v.co.z += 0.015
        for f in v.link_faces:
            f.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(f"{name}_hat")
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    straw = _fabric_mat(f"{name}_straw", rnd.choice(((0.66, 0.58, 0.40), (0.74, 0.68, 0.56), (0.52, 0.46, 0.36))), rough=0.88, wrinkles=0.4)
    band = _simple_mat(f"{name}_band", rnd.choice(((0.08, 0.10, 0.16), (0.28, 0.14, 0.10), (0.14, 0.16, 0.12))), rough=0.75)
    me.materials.append(straw)
    me.materials.append(band)

    o = bpy.data.objects.new(f"{name}_hat", me)
    link_obj(o, coll)
    o.parent = arm
    o.parent_type = "BONE"
    o.parent_bone = "Head"
    # Position naturally on crown of head in Head bone local space
    o.location = (0.0, 0.135, -0.010)
    o.rotation_euler = (math.radians(-84.0), 0.0, 0.0)
    return o


def _attach_parasol(name: str, arm: bpy.types.Object, coll: bpy.types.Collection, rnd: random.Random):
    """Attach a light summer sun parasol held by the right hand bone."""
    bm = bmesh.new()
    # Slim bamboo/metal shaft (0.82 m)
    ret_s = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.008, radius2=0.006, depth=0.85)
    for v in ret_s["verts"]:
        v.co.z += 0.42
        for f in v.link_faces:
            f.material_index = 0
    # Shallow domed parasol canopy (radius 0.52 m)
    n_ribs = 12
    r_can = 0.52
    z_top = 0.86
    z_rim = 0.69
    v_top = bm.verts.new((0.0, 0.0, z_top))
    mid_ring = [bm.verts.new((r_can * 0.55 * math.cos(2 * math.pi * i / n_ribs), r_can * 0.55 * math.sin(2 * math.pi * i / n_ribs), z_top - 0.045)) for i in range(n_ribs)]
    rim_ring = [bm.verts.new((r_can * math.cos(2 * math.pi * i / n_ribs), r_can * math.sin(2 * math.pi * i / n_ribs), z_rim)) for i in range(n_ribs)]
    for i in range(n_ribs):
        inext = (i + 1) % n_ribs
        f1 = bm.faces.new((v_top, mid_ring[i], mid_ring[inext]))
        f2 = bm.faces.new((mid_ring[i], rim_ring[i], rim_ring[inext], mid_ring[inext]))
        f1.material_index = 1
        f2.material_index = 1
        f1.smooth = True
        f2.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(f"{name}_parasol")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(_simple_mat(f"{name}_shaft", (0.28, 0.22, 0.14), rough=0.55))
    can_col = rnd.choice(((0.82, 0.78, 0.68), (0.76, 0.66, 0.56), (0.58, 0.66, 0.62)))
    me.materials.append(_fabric_mat(f"{name}_parasol_cloth", can_col, rough=0.78, wrinkles=0.15))

    o = bpy.data.objects.new(f"{name}_parasol", me)
    link_obj(o, coll)
    o.parent = arm
    o.parent_type = "BONE"
    o.parent_bone = "hand_r"
    # Upright parasol rising overhead from the hand
    o.location = (0.0, 0.05, 0.0)
    o.rotation_euler = (math.radians(24.0), math.radians(-12.0), 0.0)
    return o


def _summer_outfit(rnd: random.Random, sex: str) -> dict:
    """Warm June day London 2300 outfit: breathable linen/cotton light colours, short sleeves, dresses, shorts."""
    if sex == "f" and rnd.random() < 0.42:
        return dict(
            dress=rnd.choice(SUMMER_TOPS),
            dress_len=rnd.uniform(-0.08, 0.14),
            shoes=rnd.choice(SUMMER_SHOES),
        )
    top_kind = rnd.choice(("tshirt", "tshirt", "vest" if sex == "f" else "tshirt", "shortshirt", "longsleeve"))
    if sex == "f" and rnd.random() < 0.32:
        bottom = ("skirt", rnd.choice(SUMMER_BOTTOMS + SUMMER_TOPS[:4]))
    elif rnd.random() < 0.30:
        bottom = ("shorts", rnd.choice(SUMMER_BOTTOMS))
    else:
        bottom = ("trousers", rnd.choice(SUMMER_BOTTOMS))
    return dict(
        top=(top_kind, rnd.choice(SUMMER_TOPS)),
        bottom=bottom,
        shoes=rnd.choice(SUMMER_SHOES),
    )


def build_human(
    name: str,
    seed: int = 0,
    loc: tuple[float, float, float] = (0.0, 0.0, 0.0),
    heading: float = 0.0,
    sex: str | None = None,
    height: float = 1.0,
    allow_hat: bool = True,
    with_parasol: bool = False,
    collection: bpy.types.Collection | None = None,
) -> dict:
    """Build a rigged, dressed summer pedestrian at `loc` facing `heading` (0 = -Y)."""
    coll = collection or get_collection("Crowd")
    rnd = random.Random(seed)
    sex = sex or rnd.choice("mf")
    lib = _load_sex(sex)
    root = fetch_pack()

    arm = lib["arm"].copy()
    arm.name = f"{name}_rig"
    arm.data = lib["arm"].data
    link_obj(arm, coll)
    arm.location = loc
    arm.rotation_euler = (0.0, 0.0, heading)
    # Soften the base rig's slightly athletic/broad shoulder width into everyday London proportions
    arm.scale = (height * 0.89, height * 0.95, height)

    tone, tint = rnd.choice(SKIN_TINTS)
    skin = _textured_skin(
        f"{name}_skin",
        root,
        SKIN_TEX[(sex, tone)],
        tint,
        normal_tex=f"T_Superhero_{'Male' if sex == 'm' else 'Female'}_Normal",
        rough=0.52,
        sss=0.08,
    )
    _skinned(f"{name}_eyes", lib["eyes"], arm, coll, material=_simple_mat(f"{name}_eye", (0.03, 0.02, 0.015), rough=0.1))

    hair_col = rnd.choice(HAIR_COLOURS)
    hair_mats = {}

    def add_hair(part: str, src: bpy.types.Object):
        tex = "T_Hair_2_BaseColor" if "Hair_2" in src.data.materials[0].name else "T_Hair_1_BaseColor"
        if tex not in hair_mats:
            hair_mats[tex] = _textured_skin(f"{name}_{tex}", root, tex, hair_col, rough=0.48)
        _skinned(f"{name}_{part}", src, arm, coll, material=hair_mats[tex])

    add_hair("brows", lib["brows"])
    add_hair("hair", _load_hair(rnd.choice(HAIR_STYLES[sex])))
    if sex == "m" and rnd.random() < 0.30:
        add_hair("beard", _load_hair(BEARD))

    L = _landmarks(lib)
    fit = _summer_outfit(rnd, sex)
    arms_to = lambda frac: L["shoulder"] + frac * (L["wrist"] - L["shoulder"])

    def torso(c, low, sleeve, neckline):
        if c.z < low or abs(c.x) > arms_to(sleeve):
            return False
        neck = L["neck"] + 0.02 - (neckline if c.y < 0 else 0.0)
        return c.z < neck and not (abs(c.x) < 0.07 and c.z > neck - 0.04)

    under_skirt = lambda c: L["crotch"] - 0.02 < c.z < L["waist"] + 0.03 and abs(c.x) < 0.3
    covers = []
    skirts = []

    if "dress" in fit:
        cloth = _fabric_mat(f"{name}_dress", fit["dress"], rough=0.76, sheen=0.40)
        covers.append((lambda c: L["waist"] - 0.12 < c.z < L["chest"] + 0.07 and abs(c.x) < L["shoulder"] - 0.01, ("bodice", 0.012, cloth, 0.35, 3, False)))
        covers.append((under_skirt, ("shorts", 0.007, cloth, 0.30, 3, False)))
        skirts.append(("skirt", L["waist"], L["knee"] + fit["dress_len"], 0.04, cloth))
    else:
        kind, colour = fit["top"]
        sleeve = {"tshirt": 0.30, "shortshirt": 0.38, "longsleeve": 0.74, "vest": -0.06}[kind]
        top_mat = _fabric_mat(f"{name}_top", colour, rough=0.84, sheen=0.28)
        # Clean hem at waist - 0.02 with higher offset than bottoms + light smooth so hips never clip when cycling/walking
        covers.append((lambda c: torso(c, L["waist"] - 0.02, sleeve, 0.08 if kind == "vest" else 0.0), ("top", 0.024, top_mat, 0.35, 3, False)))

        bkind, bcol = fit["bottom"]
        bot_mat = _fabric_mat(f"{name}_bottom", bcol, rough=0.86, sheen=0.14, wrinkles=0.40)
        if bkind == "skirt":
            covers.append((under_skirt, ("shorts", 0.006, bot_mat, 0.30, 3, False)))
            skirts.append(("skirt", L["waist"] + 0.02, L["knee"] + rnd.uniform(0.05, 0.24), 0.035, bot_mat))
        elif bkind == "shorts":
            covers.append((lambda c: L["knee"] + 0.04 < c.z < L["waist"] + 0.03 and abs(c.x) < 0.3, ("shorts", 0.008, bot_mat, 0.35, 3, False)))
        else:
            covers.append((lambda c: L["ankle"] + 0.03 < c.z < L["waist"] + 0.03 and abs(c.x) < 0.3, ("legs", 0.008, bot_mat, 0.35, 3, False)))

    shoes_mat = _fabric_mat(f"{name}_shoes", fit["shoes"], rough=0.52, sheen=0.0, wrinkles=0.10)
    covers.append((lambda c: c.z < L["ankle"] + 0.055 and abs(c.x) < 0.3, ("shoes", 0.012, shoes_mat, 0.0, 0, True)))

    _skinned(f"{name}_body", lib["body"], arm, coll, mesh=_body_part(f"{name}_body", lib, _covered(covers)), material=skin)
    for keep, (part, *shell_args) in covers:
        _shell(f"{name}_{part}", lib, arm, coll, keep, *shell_args)
    for part, top_z, hem_z, flare, material in skirts:
        _skirt(f"{name}_{part}", lib, arm, coll, top_z, hem_z, flare, material)

    if allow_hat and not with_parasol and rnd.random() < 0.26:
        _attach_sun_hat(name, arm, lib, coll, rnd)
    if with_parasol:
        _attach_parasol(name, arm, coll, rnd)

    return dict(arm=arm, sex=sex, lib=lib, outfit=fit, heading=heading, has_parasol=with_parasol, seed=seed)


# ---------- Anatomical posing helpers (from alignmentexplained/pipeline3d/humans.py) ----------

def rot(X: float = 0.0, Y: float = 0.0, Z: float = 0.0) -> Quaternion:
    return Quaternion(Vector((0, 0, 1)), Z) @ Quaternion(Vector((0, 1, 0)), Y) @ Quaternion(Vector((1, 0, 0)), X)


def mirror(q: Quaternion) -> Quaternion:
    return Quaternion((q.w, q.x, -q.y, -q.z))


FINGERS = {"index": 0.8, "middle": 0.95, "ring": 1.05, "pinky": 1.15}
KNUCKLES = (0.9, 1.15, 0.75)
_THUMB_FLEX = Vector((0.49, 0.0, 0.79)).normalized()


def _humeral(d: Vector):
    crease = Vector((0, -1, 0)).rotation_difference(d) @ Vector((0, 0, 1))
    out, up = max(0.0, d.x), max(0.0, d.z)
    return crease, (-max(0.17, 1.3 - 1.05 * out - 0.95 * up), 1.65 + 1.2 * out)


def arm(side: str, lift: float = 0.08, plane: float = 0.4, rotate: float = 0.0, elbow: float = 0.15, forearm: float = 0.0, wrist: float = 0.0, deviation: float = 0.0, clavicle: float = 0.0, curl: float = 0.35, fist: bool = False):
    lift = max(0.0, min(2.8, lift))
    plane = max(-0.55, min(2.2, plane))
    elbow = max(0.0, min(2.3, elbow))
    d = (math.sin(lift) * Vector((math.cos(plane), -math.sin(plane), 0.0)) - math.cos(lift) * Z).normalized()
    ref, (lo_r, hi_r) = _humeral(d)
    rotate = max(lo_r, min(hi_r, rotate))
    crease = Quaternion(d, rotate) @ ref
    target = Matrix((d, crease, d.cross(crease))).transposed()
    rest = Matrix((X, -Y, -Z)).transposed()
    half = Quaternion(X, forearm / 2.0)
    out = {
        "clavicle": Quaternion(Y, -clavicle),
        "upperarm": (target @ rest.transposed()).to_quaternion(),
        "lowerarm": Quaternion(Z, -elbow) @ half,
        "hand": half @ Quaternion(Z, -deviation) @ Quaternion(Y, wrist),
    }
    for f, k_f in FINGERS.items():
        for k, k_j in enumerate(KNUCKLES, 1):
            out[f"{f}_0{k}"] = Quaternion(Y, curl * k_f * k_j)
    thumb = (0.35 if fist else 0.12) * curl, (0.6 if fist else 0.25) * curl, (0.7 if fist else 0.3) * curl
    for k, a in enumerate(thumb, 1):
        out[f"thumb_0{k}"] = Quaternion(_THUMB_FLEX, a)
    return {f"{n}_{side}": (q if side == "l" else mirror(q)) for n, q in out.items()}


def _leg_ik(lib: dict, side: str, acc_pelvis: Quaternion, hips: Vector, target: Vector, yaw: float):
    h = lib["head"]
    hip = h["pelvis"] + hips + acc_pelvis @ (h[f"thigh_{side}"] - h["pelvis"])
    l1 = (h[f"calf_{side}"] - h[f"thigh_{side}"]).length
    l2 = (h[f"foot_{side}"] - h[f"calf_{side}"]).length
    d = target - hip
    dist = min(d.length, (l1 + l2) * 0.998)
    dn = d.normalized()
    cos_a = (l1 * l1 + dist * dist - l2 * l2) / max(2.0 * l1 * dist, 1e-6)
    a = math.acos(max(-1.0, min(1.0, cos_a)))
    pole = Quaternion(Z, yaw) @ Vector((0.0, -1.0, 0.0))
    pole = (pole - dn * pole.dot(dn)).normalized()
    knee = hip + l1 * (math.cos(a) * dn + math.sin(a) * pole)
    ankle = hip + dn * dist
    u1 = (h[f"calf_{side}"] - h[f"thigh_{side}"]).normalized()
    u2 = (h[f"foot_{side}"] - h[f"calf_{side}"]).normalized()
    q_thigh = u1.rotation_difference((knee - hip).normalized())
    q_calf = (q_thigh @ u2).rotation_difference((ankle - knee).normalized()) @ q_thigh
    q_foot = Quaternion(Z, yaw)
    return {
        f"thigh_{side}": acc_pelvis.inverted() @ q_thigh,
        f"calf_{side}": q_thigh.inverted() @ q_calf,
        f"foot_{side}": q_calf.inverted() @ q_foot,
    }


def pose(h: dict, rotations: dict, hips=(0.0, 0.0, 0.0), feet: dict | None = None) -> None:
    lib, pb = h["lib"], h["arm"].pose.bones
    rotations = dict(rotations)
    hips_v = Vector(hips)
    acc_pelvis = rotations.get("pelvis", Quaternion())
    for side in "lr":
        off, yaw = (feet or {}).get(side, ((0.0, 0.0, 0.0), 0.0))
        rotations.update(_leg_ik(lib, side, acc_pelvis, hips_v, lib["head"][f"foot_{side}"] + Vector(off), yaw))
    for bname, rest in lib["rest"].items():
        b = pb[bname]
        b.rotation_mode = "QUATERNION"
        q = rotations.get(bname)
        b.rotation_quaternion = rest.inverted() @ q @ rest if q is not None else Quaternion()
    pb["pelvis"].location = lib["rest"]["pelvis"].inverted() @ hips_v


def pose_walking(h: dict, phase: float) -> None:
    """Natural human walking gait cycle (`phase` in radians, 2*pi = full left+right stride)."""
    s = math.sin(phase)
    c = math.cos(phase)
    stride_y = 0.28  # half-stride forward/back along -Y (forward)
    # Left foot swings forward when s > 0, lifts slightly during swing
    ly = -stride_y * s
    lz = max(0.0, 0.065 * c)
    ry = stride_y * s
    rz = max(0.0, -0.065 * c)

    bob_z = -0.032 + 0.022 * abs(c)
    pelvis_yaw = 0.08 * s
    chest_yaw = -0.10 * s

    rots = {
        "pelvis": rot(X=0.04, Z=pelvis_yaw),
        "spine_01": rot(X=0.03, Z=-0.04 * s),
        "spine_02": rot(Z=-0.05 * s),
        "spine_03": rot(Z=chest_yaw),
        "Head": rot(X=-0.03, Z=0.04 * math.sin(phase * 0.35 + h["seed"])),
    }

    # Natural counter-swinging arms (right arm swings forward when left leg steps forward)
    l_swing = -0.26 * s
    r_swing = 0.26 * s
    rots.update(
        arm(
            "l",
            lift=0.14 + abs(l_swing) * 0.85,
            plane=1.45 if l_swing > 0 else -0.35,
            elbow=0.28 + max(0.0, l_swing) * 0.65,
            curl=0.4,
        )
    )
    if h.get("has_parasol"):
        # Hold sun parasol gracefully overhead in right hand
        rots.update(arm("r", lift=0.72, plane=1.32, rotate=-0.25, elbow=1.35, forearm=0.3, curl=1.1, fist=True))
    else:
        rots.update(
            arm(
                "r",
                lift=0.14 + abs(r_swing) * 0.85,
                plane=1.45 if r_swing > 0 else -0.35,
                elbow=0.28 + max(0.0, r_swing) * 0.65,
                curl=0.4,
            )
        )

    pose(
        h,
        rots,
        hips=(0.015 * s, 0.0, bob_z),
        feet={"l": ((0.0, ly, lz), 0.04), "r": ((0.0, ry, rz), -0.04)},
    )


def pose_standing(h: dict, variant: int = 0) -> None:
    """Relaxed natural standing / chatting pose (contrapposto weight shift, slight head turn)."""
    side_shift = 0.025 if variant % 2 == 0 else -0.025
    head_yaw = 0.22 if variant % 3 == 0 else (-0.18 if variant % 3 == 1 else 0.06)
    rots = {
        "pelvis": rot(Y=side_shift * 1.2, Z=0.06 if variant % 2 == 0 else -0.06),
        "spine_02": rot(X=0.02, Y=-side_shift * 0.8),
        "Head": rot(X=-0.02, Z=head_yaw),
    }
    rots.update(arm("l", lift=0.12, plane=0.55, elbow=0.28, curl=0.35))
    if h.get("has_parasol"):
        rots.update(arm("r", lift=0.72, plane=1.32, rotate=-0.25, elbow=1.35, forearm=0.3, curl=1.1, fist=True))
    else:
        rots.update(arm("r", lift=0.22 if variant % 2 == 0 else 0.12, plane=1.15, elbow=0.65 if variant % 2 == 0 else 0.24, curl=0.45))

    pose(
        h,
        rots,
        hips=(side_shift, 0.0, -0.015),
        feet={"l": ((0.03, -0.04, 0.0), 0.14), "r": ((-0.02, 0.05, 0.0), -0.18)},
    )


def pose_sitting(h: dict, variant: int = 0) -> None:
    """Natural seated posture for benches and outdoor café chairs (feet planted, knees bent ~90 deg)."""
    head_yaw = 0.24 if variant % 2 == 0 else -0.22
    rots = {
        "pelvis": rot(X=-0.10),
        "spine_01": rot(X=0.06),
        "spine_02": rot(X=0.06),
        "Head": rot(X=0.02, Z=head_yaw),
    }
    # Arms resting casually on lap or reaching slightly forward toward café table
    rots.update(arm("l", lift=0.42, plane=1.25, elbow=0.95, forearm=0.35, curl=0.45))
    rots.update(arm("r", lift=0.48 if variant % 2 == 0 else 0.36, plane=1.32, elbow=1.08, forearm=0.25, curl=0.50))

    # Drop hips ~0.40 m down and slightly back onto seat; feet planted forward at Z=0
    pose(
        h,
        rots,
        hips=(0.0, 0.08, -0.40),
        feet={"l": ((0.03, -0.34, 0.0), 0.10), "r": ((-0.03, -0.30, 0.0), -0.12)},
    )


def pose_sitting_lawn(h: dict, variant: int = 0) -> None:
    """Relaxed seated-on-grass posture for summer churchyard lawns (hips flush on grass/blanket, feet grounded)."""
    head_yaw = 0.28 if variant % 2 == 0 else -0.26
    rots = {
        "pelvis": rot(X=-0.12),
        "spine_01": rot(X=0.06),
        "spine_02": rot(X=0.08),
        "Head": rot(X=-0.04, Z=head_yaw),
    }
    if variant % 2 == 0:
        rots.update(arm("l", lift=0.38, plane=1.18, elbow=0.88, forearm=0.30, curl=0.35))
        rots.update(arm("r", lift=0.22, plane=-0.35, elbow=0.20, forearm=0.10, curl=0.20))
        feet_spec = {"l": ((0.14, -0.44, 0.01), 0.22), "r": ((-0.12, -0.38, 0.01), -0.26)}
    else:
        rots.update(arm("l", lift=0.22, plane=-0.30, elbow=0.18, forearm=0.10, curl=0.20))
        rots.update(arm("r", lift=0.42, plane=1.20, elbow=0.92, forearm=0.30, curl=0.35))
        feet_spec = {"l": ((0.10, -0.40, 0.01), 0.16), "r": ((-0.16, -0.48, 0.01), -0.20)}
    pose(
        h,
        rots,
        hips=(0.0, 0.14, -0.84),
        feet=feet_spec,
    )


def pose_cycling(h: dict, pedal_phase: float) -> None:
    """Upright city-commuter cyclist pose (leaning slightly forward to handlebars, pedalling in phase)."""
    crank_r = 0.16
    s, c = math.sin(pedal_phase), math.cos(pedal_phase)
    # Bottom bracket sits slightly ahead of saddle (-Y) and ~0.30 m above ground
    ly = -0.24 - crank_r * c
    lz = 0.28 + crank_r * s
    ry = -0.24 + crank_r * c
    rz = 0.28 - crank_r * s

    rots = {
        "pelvis": rot(X=0.24),
        "spine_01": rot(X=0.14),
        "spine_02": rot(X=0.10),
        "Head": rot(X=-0.22),
    }
    # Both hands reaching forward to city handlebars
    rots.update(arm("l", lift=0.88, plane=1.35, rotate=0.10, elbow=0.35, forearm=0.55, curl=1.1, fist=True))
    rots.update(arm("r", lift=0.88, plane=1.35, rotate=0.10, elbow=0.35, forearm=0.55, curl=1.1, fist=True))

    pose(
        h,
        rots,
        hips=(0.0, 0.12, -0.10),
        feet={"l": ((0.04, ly, lz), 0.0), "r": ((-0.04, ry, rz), 0.0)},
    )
