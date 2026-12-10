"""Shared configuration and constants for London 2300."""

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
OSM_CACHE_DIR = os.path.join(ASSETS_DIR, "osm")
POLYHAVEN_CACHE_DIR = os.path.join(ASSETS_DIR, "polyhaven")
RENDERS_DIR = os.path.join(ROOT_DIR, "renders")
FRAMES_DIR = os.path.join(ROOT_DIR, "frames")

# Video output defaults (DESIGN.md: 1920x1080 @ 30fps)
FPS = 30
RES_X = 1920
RES_Y = 1080
CLIP_DURATION = 28.0  # seconds for Clip A (Bank junction into Poultry)
CLIP_DURATIONS = {
    "A": 28.0,  # Bank junction into Poultry
    "B": 25.0,  # Cheapside east -> past St Mary-le-Bow
    "C": 28.0,  # West Cheapside / New Change -> St Paul's Churchyard gardens -> St Paul's Dome
}
DEFAULT_CLIP = "A"

# Local Cartesian origin right at Bank junction centre (WGS84).
# +X = East, +Y = North, +Z = Up (metres, Azimuthal Equidistant projection).
ORIGIN_LAT = 51.51334
ORIGIN_LON = -0.08895

# Bounding box for OpenStreetMap query:
# Covers Bank junction, Poultry, Cheapside (past St Mary-le-Bow),
# Bank of England, Royal Exchange, Mansion House, and the eastern tower cluster.
OSM_BBOX = (51.5105, -0.0965, 51.5162, -0.0795)  # (south, west, north, east)
# Western extension covering Cheapside, New Change, St Paul's Churchyard, St Paul's Cathedral & Ludgate Hill
OSM_BBOX_WEST = (51.5105, -0.1038, 51.5168, -0.0910)  # (south, west, north, east)

# Default sun: June morning around 10:30 BST in London (51.5N)
# Sun from SE (~136 deg clockwise from North), elevation ~46 deg.
SUN_ELEVATION_DEG = 46.0
SUN_AZIMUTH_DEG = 136.0
