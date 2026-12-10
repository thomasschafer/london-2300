"""OSM context buildings (2300 mid-rise infill) and the eastern 2300 super-tall skyline."""

from __future__ import annotations

import math

import bpy
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .geo import OsmBuilding, OsmData, is_above_ground
from .materials import MaterialPalette
from .scene_utils import add_box, extrude_polygon, get_collection

# Heritage buildings near the junction that survive in Portland stone rather than 2300 infill
HERITAGE_PORTLAND_NAMES = (
    "the ned",
    "st. mary-le-bow",
    "st mary-le-bow",
    "st stephen walbrook",
    "st mary woolnoth",
    "st michael",
    "st peter",
)


def _is_heritage_portland(b: OsmBuilding) -> bool:
    low = b.name.lower()
    if any(k in low for k in HERITAGE_PORTLAND_NAMES):
        return True
    if b.tags.get("building") == "church":
        return True
    return False


def _add_roof_parapet(
    name: str,
    poly: Polygon,
    z_top: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    height: float = 0.85,
    inset: float = 0.45,
) -> None:
    """Add a clean parapet ring around a nearby building roofline so silhouettes read solidly."""
    inner = poly.buffer(-inset, join_style=2)
    if inner.is_empty:
        return
    parapet = poly.difference(inner)
    if parapet.geom_type == "Polygon" and parapet.area > 1.0:
        extrude_polygon(name, parapet, z_top, z_top + height, wall_mat=mat, roof_mat=mat, collection=coll)


def _build_eastern_skyline_2300(mats: MaterialPalette, coll: bpy.types.Collection) -> None:
    """Block out slender, calm 300-480m 2300 towers in the Bishopsgate/Leadenhall eastern cluster.

    Positioned so they rise gently behind the Royal Exchange when looking east from Bank junction,
    softened by morning haze. Calm architectural massing with setback tiers, recessed sky-garden
    bands, and subtle structural lattice ribs (no sci-fi neon or glowing gimmicks).
    """
    towers = [
        # (name, x, y, base_w, base_d, height, rot_deg, mat, sky_garden_fracs)
        ("Tower2300_BishopsgateNorth", 520.0, 115.0, 34.0, 30.0, 440.0, 12.0, mats.sky_tower_lattice, (0.38, 0.68)),
        ("Tower2300_LeadenhallCrown", 610.0, 48.0, 32.0, 28.0, 385.0, -8.0, mats.sky_tower_glass, (0.45, 0.74)),
        ("Tower2300_CornhillSpire", 495.0, -35.0, 28.0, 26.0, 325.0, 5.0, mats.sky_tower_lattice, (0.52,)),
    ]

    for name, cx, cy, bw, bd, total_h, rot_deg, facade_mat, garden_fracs in towers:
        rot_z = math.radians(rot_deg)
        # Split tower into 3 stepped/tapered tiers with recessed dark sky-garden bands
        z_cursor = 0.0
        tiers = [
            (0.0, garden_fracs[0], 1.00),
            (garden_fracs[0], garden_fracs[-1] if len(garden_fracs) > 1 else 0.85, 0.88),
            (garden_fracs[-1] if len(garden_fracs) > 1 else 0.85, 1.0, 0.74),
        ]
        for idx, (f0, f1, scale) in enumerate(tiers):
            if f1 <= f0 + 0.02:
                continue
            z0 = f0 * total_h
            z1 = f1 * total_h
            h = z1 - z0
            w = bw * scale
            d = bd * scale
            add_box(
                f"{name}_tier{idx}",
                (w, d, h),
                (cx, cy, z0 + h * 0.5),
                facade_mat,
                rot_z=rot_z,
                collection=coll,
            )
            # Recessed sky-garden shadow band at tier transitions
            if idx < len(tiers) - 1:
                add_box(
                    f"{name}_skygarden{idx}",
                    (w * 0.90, d * 0.90, 9.0),
                    (cx, cy, z1 - 3.0),
                    mats.dark_glass,
                    rot_z=rot_z,
                    collection=coll,
                )
            # Subtle vertical structural corner piers
            cos_r, sin_r = math.cos(rot_z), math.sin(rot_z)
            for sx in (-0.48, 0.48):
                for sy in (-0.48, 0.48):
                    px = cx + (sx * w) * cos_r - (sy * d) * sin_r
                    py = cy + (sx * w) * sin_r + (sy * d) * cos_r
                    add_box(
                        f"{name}_pier{idx}_{sx:.1f}_{sy:.1f}",
                        (2.4, 2.4, h),
                        (px, py, z0 + h * 0.5),
                        mats.portland_clean,
                        rot_z=rot_z,
                        collection=coll,
                    )
        # Crown parapet / open lantern frame
        add_box(
            f"{name}_crown",
            (bw * 0.68, bd * 0.68, 12.0),
            (cx, cy, total_h + 6.0),
            mats.portland_clean,
            rot_z=rot_z,
            collection=coll,
        )


def build_context_buildings(
    osm: OsmData,
    mats: MaterialPalette,
    exclude_ids: set[int],
    exclude_footprints: list[Polygon] | None = None,
) -> bpy.types.Collection:
    """Extrude real OSM context buildings around Bank junction, Poultry, Cheapside, and the eastern cluster."""
    coll = get_collection("ContextBuildings")
    origin = Point(0.0, 0.0)
    excl_union = unary_union(exclude_footprints) if exclude_footprints else None

    built_count = 0
    for b in osm.buildings:
        if not is_above_ground(b):
            continue
        if b.osm_id in exclude_ids:
            continue
        # Skip memorial/statue footprints tagged as building=yes near Bank junction
        if b.tags.get("historic") in ("memorial", "monument") or b.tags.get("memorial"):
            continue
        if b.tags.get("man_made") == "ventilation_shaft":
            continue

        poly = b.polygon
        if poly.area < 12.0:
            continue

        if excl_union is not None and poly.intersects(excl_union):
            overlap = poly.intersection(excl_union).area / max(poly.area, 1.0)
            if overlap > 0.35:
                continue

        dist = poly.centroid.distance(origin)
        # Keep everything within 520m, and also keep tall eastern skyline buildings up to 750m
        if dist > 520.0 and b.height < 60.0:
            continue

        height = b.height
        # Keep Cheapside / Poultry corridor mid-rise (St Paul's Heights) unless OSM explicitly marks taller
        if -380.0 < poly.centroid.x < 120.0 and height > 42.0 and "height" not in b.tags:
            height = 30.0
        # Ensure minimum believable urban massing
        height = max(8.0, min(height, 310.0))

        # Choose material
        if _is_heritage_portland(b):
            wall_mat = mats.portland_weathered
            roof_mat = mats.roof_slate
        elif height > 90.0:
            wall_mat = mats.sky_tower_glass if (b.osm_id % 2 == 0) else mats.sky_tower_lattice
            roof_mat = mats.roof_slate
        else:
            wall_mat = mats.infill_facades[b.osm_id % len(mats.infill_facades)]
            roof_mat = mats.roof_slate

        # Simplify distant footprints slightly for leaner geometry
        use_poly = poly.simplify(0.4, preserve_topology=True) if dist > 180.0 else poly.simplify(0.12, preserve_topology=True)
        if use_poly.is_empty or use_poly.geom_type != "Polygon":
            use_poly = poly

        obj = extrude_polygon(
            f"Bldg_{b.osm_id}",
            use_poly,
            z0=b.min_height,
            z1=height,
            wall_mat=wall_mat,
            roof_mat=roof_mat,
            collection=coll,
        )
        if obj is not None:
            built_count += 1
            # Add a subtle roof parapet on nearby buildings (improves roofline silhouettes)
            if dist < 170.0 and use_poly.area > 120.0:
                parapet_mat = mats.portland_clean if _is_heritage_portland(b) else mats.portland_dark
                _add_roof_parapet(f"Bldg_{b.osm_id}_parapet", use_poly, height, parapet_mat, coll)

    # Add 2300 eastern skyline super-tall towers behind the Royal Exchange
    _build_eastern_skyline_2300(mats, coll)
    print(f"Built {built_count} OSM context buildings + 2300 eastern skyline towers", flush=True)
    return coll
