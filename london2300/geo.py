"""OpenStreetMap data fetching, caching, and coordinate projection for Bank junction.

Fetches real building footprints, streets, and landmarks from Overpass API on first use
and caches the JSON in assets/osm/ so subsequent runs (and remote GPU renders) work offline
or bootstrap cleanly on a fresh machine.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import requests
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .config import ORIGIN_LAT, ORIGIN_LON, OSM_BBOX, OSM_BBOX_WEST, OSM_CACHE_DIR

OSM_MAP_API = "https://api.openstreetmap.org/api/0.6/map.json"
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

CACHE_FILENAME = "bank_junction_osm.json"
CACHE_FILENAME_WEST = "cheapside_stpauls_osm.json"

_TRANSFORMER = Transformer.from_crs(
    "EPSG:4326",
    f"+proj=aeqd +lat_0={ORIGIN_LAT} +lon_0={ORIGIN_LON} +datum=WGS84 +units=m +no_defs",
    always_xy=True,
)


def latlon_to_xy(lat: float, lon: float) -> tuple[float, float]:
    """Convert WGS84 (lat, lon) to local metres (x=East, y=North) relative to Bank junction."""
    x, y = _TRANSFORMER.transform(lon, lat)
    return float(x), float(y)


@dataclass
class OsmBuilding:
    osm_id: int
    osm_type: str  # "way" or "relation"
    polygon: Polygon
    tags: dict[str, str] = field(default_factory=dict)
    height: float = 20.0
    min_height: float = 0.0
    name: str = ""
    is_part: bool = False


@dataclass
class OsmStreet:
    osm_id: int
    line: LineString
    highway: str
    name: str
    width: float
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class OsmData:
    buildings: list[OsmBuilding]
    building_parts: list[OsmBuilding]
    streets: list[OsmStreet]
    monuments: list[dict[str, Any]]
    subway_entrances: list[dict[str, Any]]
    grass_polys: list[dict[str, Any]] = field(default_factory=list)
    barrier_lines: list[dict[str, Any]] = field(default_factory=list)


def _build_overpass_query(bbox: tuple[float, float, float, float]) -> str:
    s, w, n, e = bbox
    return f"""
[out:json][timeout:30];
(
  way["building"]({s},{w},{n},{e});
  relation["building"]({s},{w},{n},{e});
  way["building:part"]({s},{w},{n},{e});
  relation["building:part"]({s},{w},{n},{e});
  way["highway"]({s},{w},{n},{e});
  node["historic"~"memorial|monument"]({s},{w},{n},{e});
  way["historic"~"memorial|monument"]({s},{w},{n},{e});
  node["artwork_type"="statue"]({s},{w},{n},{e});
  node["railway"="subway_entrance"]({s},{w},{n},{e});
);
out body;
>;
out skel qt;
""".strip()


def _fetch_via_osm_map_api(bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Fetch OSM elements by tiling the official OSM v0.6 /map.json API (fast & reliable)."""
    s, w, n, e = bbox
    nx, ny = 4, 2
    dlon = (e - w) / nx
    dlat = (n - s) / ny
    headers = {"User-Agent": "london-2300-scene-builder/1.0"}
    merged: dict[tuple[str, int], dict[str, Any]] = {}

    for ix in range(nx):
        for iy in range(ny):
            tw = w + ix * dlon
            te = w + (ix + 1) * dlon
            ts = s + iy * dlat
            tn = s + (iy + 1) * dlat
            url = f"{OSM_MAP_API}?bbox={tw:.6f},{ts:.6f},{te:.6f},{tn:.6f}"
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            for el in data.get("elements", []):
                key = (el["type"], el["id"])
                prev = merged.get(key)
                if prev is None or ("tags" in el and "tags" not in prev):
                    merged[key] = el
            time.sleep(0.25)

    return {"elements": list(merged.values())}


def _fetch_osm_bbox(
    bbox: tuple[float, float, float, float],
    cache_filename: str,
    force: bool = False,
) -> dict[str, Any]:
    """Return cached OSM JSON for `bbox`, downloading on first use."""
    os.makedirs(OSM_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(OSM_CACHE_DIR, cache_filename)
    if not force and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    last_err: Exception | None = None
    try:
        print(f"Fetching OSM data ({cache_filename}) via tiled OSM v0.6 map API...", flush=True)
        data = _fetch_via_osm_map_api(bbox)
        if data.get("elements"):
            tmp_path = cache_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp_path, cache_path)
            print(f"Cached {len(data['elements'])} OSM elements to {cache_path}", flush=True)
            return data
    except Exception as exc:
        last_err = exc
        print(f"OSM v0.6 map API failed: {exc}", flush=True)

    query = _build_overpass_query(bbox)
    headers = {"User-Agent": "london-2300-scene-builder/1.0"}
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            print(f"Fetching OSM data ({cache_filename}) from {endpoint}...", flush=True)
            resp = requests.post(endpoint, data={"data": query}, headers=headers, timeout=35)
            resp.raise_for_status()
            data = resp.json()
            if "elements" not in data or len(data["elements"]) == 0:
                raise RuntimeError(f"Empty Overpass response from {endpoint}")
            tmp_path = cache_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp_path, cache_path)
            print(f"Cached {len(data['elements'])} OSM elements to {cache_path}", flush=True)
            return data
        except Exception as exc:
            last_err = exc
            print(f"Overpass fetch failed ({endpoint}): {exc}", flush=True)

    raise RuntimeError(f"Failed to fetch OSM data from all endpoints: {last_err}")


def fetch_osm_raw(force: bool = False, include_west: bool = False) -> dict[str, Any]:
    """Return cached OSM JSON (optionally merged with the western Cheapside/St Paul's extension)."""
    base = _fetch_osm_bbox(OSM_BBOX, CACHE_FILENAME, force=force)
    if not include_west:
        return base
    west = _fetch_osm_bbox(OSM_BBOX_WEST, CACHE_FILENAME_WEST, force=force)
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    for src in (base, west):
        for el in src.get("elements", []):
            key = (el["type"], el["id"])
            prev = merged.get(key)
            if prev is None or ("tags" in el and "tags" not in prev):
                merged[key] = el
    return {"elements": list(merged.values())}


def _parse_metres(val: str | None) -> float | None:
    if not val:
        return None
    s = val.strip().lower().replace("metres", "").replace("meters", "").replace("m", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _estimate_height(tags: dict[str, str], area: float) -> float:
    h = _parse_metres(tags.get("height")) or _parse_metres(tags.get("building:height"))
    if h is not None and h > 1.5:
        return h
    levels_raw = tags.get("building:levels")
    if levels_raw:
        try:
            levels = float(levels_raw.split(";")[0].strip())
            if levels > 0:
                return max(4.0, levels * 3.8 + 1.5)
        except ValueError:
            pass
    # Sensible City of London default based on footprint area
    if area > 2000:
        return 32.0
    if area > 600:
        return 24.0
    return 18.0


def _estimate_street_width(highway: str, tags: dict[str, str]) -> float:
    w = _parse_metres(tags.get("width"))
    if w is not None and 1.0 <= w <= 40.0:
        return w
    defaults = {
        "primary": 13.5,
        "secondary": 11.5,
        "tertiary": 10.0,
        "unclassified": 8.0,
        "residential": 7.5,
        "service": 5.0,
        "pedestrian": 8.0,
        "footway": 3.0,
        "path": 2.5,
        "steps": 3.0,
        "cycleway": 3.0,
    }
    return defaults.get(highway, 7.0)


def _assemble_rings(way_node_lists: list[list[int]], nodes: dict[int, tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Stitch ordered or unordered OSM way node chains into closed coordinate rings."""
    chains = [list(w) for w in way_node_lists if len(w) >= 2]
    rings: list[list[tuple[float, float]]] = []

    while chains:
        curr = chains.pop(0)
        changed = True
        while changed and curr[0] != curr[-1]:
            changed = False
            for i, cand in enumerate(chains):
                if curr[-1] == cand[0]:
                    curr.extend(cand[1:])
                    chains.pop(i)
                    changed = True
                    break
                elif curr[-1] == cand[-1]:
                    curr.extend(reversed(cand[:-1]))
                    chains.pop(i)
                    changed = True
                    break
                elif curr[0] == cand[-1]:
                    curr = cand[:-1] + curr
                    chains.pop(i)
                    changed = True
                    break
                elif curr[0] == cand[0]:
                    curr = list(reversed(cand[1:])) + curr
                    chains.pop(i)
                    changed = True
                    break
        coords = [nodes[nid] for nid in curr if nid in nodes]
        if len(coords) >= 3:
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            rings.append(coords)
    return rings


def _make_polygon(outer_ring: list[tuple[float, float]], inner_rings: list[list[tuple[float, float]]] | None = None) -> Polygon | None:
    try:
        poly = Polygon(outer_ring, inner_rings or [])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return None
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type != "Polygon" or poly.area < 4.0:
            return None
        return poly
    except Exception:
        return None


def load_osm_data(force: bool = False, include_west: bool = False) -> OsmData:
    """Load and parse OSM buildings, streets, monuments, and station entrances into local XY metres."""
    raw = fetch_osm_raw(force=force, include_west=include_west)
    elements = raw.get("elements", [])

    nodes_xy: dict[int, tuple[float, float]] = {}
    ways_by_id: dict[int, dict[str, Any]] = {}
    relations: list[dict[str, Any]] = []
    monuments: list[dict[str, Any]] = []
    subway_entrances: list[dict[str, Any]] = []

    for el in elements:
        etype = el["type"]
        if etype == "node":
            xy = latlon_to_xy(el["lat"], el["lon"])
            nodes_xy[el["id"]] = xy
            tags = el.get("tags", {})
            if tags.get("railway") == "subway_entrance":
                subway_entrances.append({"id": el["id"], "xy": xy, "tags": tags})
            if tags.get("historic") in ("memorial", "monument") or tags.get("artwork_type") == "statue":
                monuments.append({"id": el["id"], "xy": xy, "name": tags.get("name", ""), "tags": tags})
        elif etype == "way":
            prev = ways_by_id.get(el["id"])
            if prev is None or ("tags" in el and "tags" not in prev):
                ways_by_id[el["id"]] = el
        elif etype == "relation":
            relations.append(el)

    buildings: list[OsmBuilding] = []
    building_parts: list[OsmBuilding] = []
    streets: list[OsmStreet] = []
    grass_polys: list[dict[str, Any]] = []
    barrier_lines: list[dict[str, Any]] = []
    relation_member_way_ids: set[int] = set()

    # Parse multipolygon building relations first
    for rel in relations:
        tags = rel.get("tags", {})
        is_bldg = "building" in tags
        is_part = "building:part" in tags
        if not (is_bldg or is_part):
            continue
        outer_ways = []
        inner_ways = []
        for m in rel.get("members", []):
            if m.get("type") != "way":
                continue
            wid = m["ref"]
            w = ways_by_id.get(wid)
            if not w:
                continue
            role = m.get("role", "outer")
            if role == "inner":
                inner_ways.append(w.get("nodes", []))
            else:
                outer_ways.append(w.get("nodes", []))
            if is_bldg and role in ("", "outer"):
                relation_member_way_ids.add(wid)

        outer_rings = _assemble_rings(outer_ways, nodes_xy)
        inner_rings = _assemble_rings(inner_ways, nodes_xy)
        for ring in outer_rings:
            # Attach inner rings that lie inside this outer ring
            outer_poly = _make_polygon(ring)
            if outer_poly is None:
                continue
            holes = []
            for ir in inner_rings:
                ip = _make_polygon(ir)
                if ip is not None and outer_poly.contains(ip.representative_point()):
                    holes.append(ir)
            poly = _make_polygon(ring, holes)
            if poly is None:
                continue
            min_h = _parse_metres(tags.get("min_height")) or 0.0
            obj = OsmBuilding(
                osm_id=rel["id"],
                osm_type="relation",
                polygon=poly,
                tags=tags,
                height=_estimate_height(tags, poly.area),
                min_height=min_h,
                name=tags.get("name", ""),
                is_part=is_part and not is_bldg,
            )
            if obj.is_part:
                building_parts.append(obj)
            else:
                buildings.append(obj)

    # Parse individual ways
    for wid, w in ways_by_id.items():
        tags = w.get("tags", {})
        w_nodes = w.get("nodes", [])
        coords = [nodes_xy[nid] for nid in w_nodes if nid in nodes_xy]
        if len(coords) < 2:
            continue

        if tags.get("historic") in ("memorial", "monument"):
            poly = _make_polygon(coords) if len(coords) >= 3 else None
            if poly is not None:
                c = poly.centroid
                monuments.append({"id": wid, "xy": (c.x, c.y), "name": tags.get("name", ""), "tags": tags, "polygon": poly})

        if include_west:
            if tags.get("landuse") in ("grass", "flowerbed") or tags.get("leisure") == "garden":
                poly = _make_polygon(coords) if len(coords) >= 3 else None
                if poly is not None:
                    grass_polys.append({"id": wid, "kind": tags.get("landuse") or tags.get("leisure"), "polygon": poly, "tags": tags})
            if tags.get("barrier") in ("fence", "wall") and len(coords) >= 2:
                barrier_lines.append({"id": wid, "kind": tags["barrier"], "line": LineString(coords), "tags": tags})

        if "highway" in tags:
            hw = tags["highway"]
            if hw not in ("elevator", "corridor", "proposed", "construction"):
                streets.append(
                    OsmStreet(
                        osm_id=wid,
                        line=LineString(coords),
                        highway=hw,
                        name=tags.get("name", ""),
                        width=_estimate_street_width(hw, tags),
                        tags=tags,
                    )
                )
            continue

        is_bldg = "building" in tags
        is_part = "building:part" in tags
        if not (is_bldg or is_part):
            continue
        if is_bldg and wid in relation_member_way_ids and not tags.get("name"):
            continue
        if len(coords) < 3:
            continue
        poly = _make_polygon(coords)
        if poly is None:
            continue
        min_h = _parse_metres(tags.get("min_height")) or 0.0
        obj = OsmBuilding(
            osm_id=wid,
            osm_type="way",
            polygon=poly,
            tags=tags,
            height=_estimate_height(tags, poly.area),
            min_height=min_h,
            name=tags.get("name", ""),
            is_part=is_part and not is_bldg,
        )
        if obj.is_part:
            building_parts.append(obj)
        else:
            buildings.append(obj)

    return OsmData(
        buildings=buildings,
        building_parts=building_parts,
        streets=streets,
        monuments=monuments,
        subway_entrances=subway_entrances,
        grass_polys=grass_polys,
        barrier_lines=barrier_lines,
    )


def is_above_ground(b: OsmBuilding) -> bool:
    """Return False for underground tunnels, station caverns, and negative-layer structures."""
    tags = b.tags
    if tags.get("location") in ("underground", "underwater"):
        return False
    if tags.get("tunnel") in ("yes", "building_passage"):
        return False
    if "station (building and tunnels)" in b.name.lower():
        return False
    if tags.get("building") in ("transportation",) and b.osm_id == 15710692:
        return False
    layer_raw = tags.get("layer")
    if layer_raw:
        try:
            if float(layer_raw.split(";")[0].strip()) < 0:
                return False
        except ValueError:
            pass
    level_raw = tags.get("level")
    if level_raw:
        try:
            vals = [float(x.strip()) for x in level_raw.split(";") if x.strip()]
            if vals and max(vals) < 0:
                return False
        except ValueError:
            pass
    return True


def find_buildings_by_name(data: OsmData, substring: str, include_parts: bool = False) -> list[OsmBuilding]:
    """Find above-ground OSM buildings whose name contains `substring` (case-insensitive)."""
    sub = substring.lower()
    pool = [b for b in data.buildings if is_above_ground(b)]
    if include_parts:
        pool += [b for b in data.building_parts if is_above_ground(b)]
    return [b for b in pool if sub in b.name.lower()]


def merged_footprint(buildings: list[OsmBuilding]) -> Polygon | None:
    if not buildings:
        return None
    u = unary_union([b.polygon for b in buildings])
    if u.geom_type == "MultiPolygon":
        return max(u.geoms, key=lambda g: g.area)
    return u if u.geom_type == "Polygon" else None
