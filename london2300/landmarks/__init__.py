"""Hero landmark orchestration for Bank junction."""

from __future__ import annotations

from shapely.geometry import Polygon

from ..geo import OsmData
from ..materials import MaterialPalette
from .bank_of_england import build_bank_of_england
from .mansion_house import build_mansion_house
from .midland_bank import build_midland_bank
from .no1_poultry import build_no1_poultry
from .royal_exchange import build_royal_exchange


def build_landmarks(osm: OsmData, mats: MaterialPalette) -> tuple[set[int], list[Polygon]]:
    """Build all Bank junction & Poultry landmarks and return (excluded_osm_ids, exclusion_footprints)."""
    excluded_ids: set[int] = set()
    footprints: list[Polygon] = []

    for builder in (
        build_bank_of_england,
        build_royal_exchange,
        build_mansion_house,
        build_no1_poultry,
        build_midland_bank,
    ):
        ids, polys = builder(osm, mats)
        excluded_ids.update(ids)
        footprints.extend(polys)

    return excluded_ids, footprints
