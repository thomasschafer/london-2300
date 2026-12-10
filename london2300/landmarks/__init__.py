"""Hero landmark orchestration across Clip A (Bank junction), Clip B (Cheapside / St Mary-le-Bow),
and Clip C (west Cheapside / St Paul's Cathedral)."""

from __future__ import annotations

from shapely.geometry import Polygon

from ..geo import OsmData
from ..materials import MaterialPalette
from .bank_of_england import build_bank_of_england
from .mansion_house import build_mansion_house
from .midland_bank import build_midland_bank
from .no1_poultry import build_no1_poultry
from .royal_exchange import build_royal_exchange
from .st_mary_le_bow import build_st_mary_le_bow
from .st_pauls import build_st_pauls


def build_landmarks(osm: OsmData, mats: MaterialPalette, clip: str = "A") -> tuple[set[int], list[Polygon]]:
    """Build only the landmarks visible for `clip` ('A', 'B', or 'C') to keep BVH & VRAM lean.
    Clip A builds the exact original Bank junction + Poultry set with zero changes."""
    clip_u = clip.upper()
    if clip_u == "A":
        builders = (
            build_bank_of_england,
            build_royal_exchange,
            build_mansion_house,
            build_no1_poultry,
            build_midland_bank,
        )
    elif clip_u == "B":
        builders = (
            build_st_mary_le_bow,
            build_st_pauls,
        )
    elif clip_u == "C":
        builders = (
            build_st_pauls,
            build_st_mary_le_bow,
        )
    else:
        raise ValueError(f"Unknown clip '{clip}' (expected 'A', 'B', or 'C')")

    excluded_ids: set[int] = set()
    footprints: list[Polygon] = []

    for builder in builders:
        ids, polys = builder(osm, mats)
        excluded_ids.update(ids)
        footprints.extend(polys)

    return excluded_ids, footprints
