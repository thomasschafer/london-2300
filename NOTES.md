# London 2300: notes

Handover document covering project structure, how to run local and remote renders, asset sources, and current progress.

## Repository layout

- `render.py`: CLI entry point for stills, low-res local preview clips, and headless frame ranges (supports Runpod NVIDIA OptiX/CUDA and multi-worker splitting).
- `london2300/config.py`: Project constants (`FPS = 30`, `1920x1080`, `CLIP_DURATION = 28.0 s`, local AEQD origin at Bank junction `51.51334, -0.08895`, June morning sun parameters).
- `london2300/geo.py`: Fetches real OpenStreetMap building footprints, streets, monuments, and Bank station entrances via tiled OSM v0.6 `/api/0.6/map.json` (with Overpass fallback), caches to `assets/osm/bank_junction_osm.json`, projects to local metres (`+X` East, `+Y` North, `+Z` Up), and filters underground station/tunnel structures.
- `london2300/scene_utils.py`: Blender Cycles reset, GPU auto-detection (`OPTIX > CUDA > METAL > CPU`), AgX colour management, 180-degree shutter motion blur, Mist pass setup, and hole-aware `bmesh` extrusion / classical column / pediment builders.
- `london2300/materials.py`: Procedural weathered Portland stone (wall ashlar + smooth column stone), No 1 Poultry striped pink/yellow sandstone, York-stone slabs, granite setts, 2300 infill masonry/terracotta/brick/timber facades, and a CC0 Poly Haven download/cache helper (`polyhaven_pbr_paths`) ready for future texture upgrades.
- `london2300/lighting.py`: Blender 5.0 physical sky (`MULTIPLE_SCATTERING`, fallback `NISHITA`) configured for June morning ~10:30 BST (`elevation 46°`, `azimuth 136°` SE) plus zero-overhead compositor Mist aerial haze.
- `london2300/streets.py`: Kerbless level shared-space streets from real OSM highways (pale high-albedo York-stone pedestrian ground, narrowed granite-sett carriageway ribbons, dark drainage channels, and a modest placeholder channel for the daylit Walbrook near Mansion House).
- `london2300/buildings.py`: 530 above-ground OSM context buildings around Bank junction, Poultry, Cheapside, and the eastern cluster, plus three calm 325–440 m 2300 eastern skyline towers behind the Royal Exchange.
- `london2300/landmarks/`: Recognisable architectural blockouts grounded on exact OSM footprints:
  - `bank_of_england.py`: Soane's windowless curtain wall, Corinthian columns on grounded pedestals, blind recessed niches, SW rotunda & NW Tivoli corner, and Baker's elevated 1920s–30s upper block with 6-column pedimented portico and paired copper-domed pavilions.
  - `royal_exchange.py`: Main neoclassical body, 8-column Corinthian west portico on broad steps, frieze band, sculpted pediment, east clock tower with copper cupola, plus the Duke of Wellington equestrian statue and London Troops War Memorial at exact OSM positions (excludes OSM's adjacent `way/367646971` portico roof).
  - `mansion_house.py`: Rusticated base, high podium with twin stepped flanking staircases & stone cheek walls, 6-column Palladian portico & pediment, and Egyptian Hall roof clerestory.
  - `no1_poultry.py`: Striped pink/yellow sandstone wedge, blunt eastern prow with recessed loggia & balcony, and cylindrical striped clock tower.
- `london2300/camera.py`: 28-second first-person walking trajectory through Bank junction into Poultry (`1.65 m` eye height, `24 mm` full-frame lens, `1.35–1.40 m/s` steady pace with natural pauses, non-sinusoidal step-driven bob with heel-strike jolts, half-frequency lateral sway, coupled roll/pitch, independent head turns with slight overshoot + idle drift, and light electronic stabilisation). Keyframes `f-1, f, f+1` for Cycles motion blur.
- `london2300/build.py`: Top-level `build_scene(...)` assembling all modules into a `SceneState`.

## How to run

Always wrap local Mac GPU renders in `~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh` so only one Metal render runs at a time.

### Local stills

Render all four preset views (`bank_of_england`, `royal_exchange`, `mansion_house`, `poultry`) into `renders/`:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --presets --samples 48 --scale 75
```

Render specific timestamps (seconds) or preset names:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still 1.2 6.4 27.2 --samples 64 --scale 100
```

### Local low-res preview clip

Renders every 2nd frame (15 fps rendered, encoded to 30 fps H.264 MP4) at 35% resolution and 10 samples:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py preview --step 2 --samples 10 --scale 35 --out renders/preview_chunk1.mp4
```

### Headless remote NVIDIA GPU frame range (Runpod / Linux)

The code fetches `assets/osm/bank_junction_osm.json` automatically on first run (takes ~6 s) and auto-detects `OPTIX > CUDA > METAL > CPU`:

```bash
.venv/bin/python render.py frames 0 840 --samples 96 --scale 100 --gpu OPTIX --resume --out frames/cut1
```

Time-range and multi-worker splitting are also supported (compatible with `GPU`, `SAMPLES`, `SCALE`, `STEP`, `WORKER`, `WORKERS` env vars):

```bash
.venv/bin/python render.py frames --t0 0 --t1 28 --samples 96 --scale 100 --gpu AUTO --worker 0 --workers 2
```

Encode rendered PNG frames to 1080p H.264 MP4 and a 720p mobile copy:

```bash
ffmpeg -y -framerate 30 -i frames/cut1/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart renders/london2300_cut1_1080p.mp4
ffmpeg -y -i renders/london2300_cut1_1080p.mp4 -vf scale=1280:720 -c:v libx264 -pix_fmt yuv420p -crf 21 -movflags +faststart renders/london2300_cut1_720p.mp4
```

## Asset and data sources

- **OpenStreetMap building footprints, streets, monuments, and Bank station entrances**: Fetched from the official OSM v0.6 `/api/0.6/map.json` API (OpenStreetMap contributors, ODbL) and cached locally in `assets/osm/bank_junction_osm.json` (gitignored).
- **Materials & sky**: 100% procedural Cycles shaders + Blender's built-in physical multiple-scattering sky. No third-party textures downloaded yet; `london2300/materials.py` includes a Poly Haven CC0 downloader helper (`polyhaven_pbr_paths`) for upcoming material detail chunks.

## Performance and state of work

- **Completed (Chunk 1 foundation)**:
  - Real OSM Bank junction + Poultry street layout and 530 above-ground context buildings + 3 eastern 2300 skyline towers.
  - Recognisable blockouts of Bank of England, Royal Exchange (+ Duke of Wellington statue & London Troops War Memorial), Mansion House, and No 1 Poultry.
  - Plausible procedural daylight, weathered stone/paving/infill materials, and compositor aerial haze.
  - 28-second step-driven first-person head-cam route from Bank of England across the junction into Poultry.
  - Headless render CLI (`render.py`) supporting stills, local preview MP4s, and remote GPU frame ranges.
- **Measured local render performance (M2 Pro Metal)**:
  - 1440×810 @ 48 samples: ~6.8 s/frame (after ~1 s scene build).
  - 672×378 @ 10 samples (preview): ~1.0 s/frame.
  - Expected Runpod RTX 4090 / L40S OptiX at 1920×1080 @ 96 samples: ~2–4 s/frame (well within the <10 s/frame budget and <4 GB VRAM).
- **Next chunks to build**:
  - Architectural detail on the four hero landmarks (fluted shafts, Corinthian capitals, pediment reliefs, Royal Exchange frieze inscription, Bank station stairwell entrances).
  - Climate-adapted 2300 street life: London plane & Mediterranean trees in planting beds/rain gardens, shade sails over Poultry/Cheapside, daylit Walbrook running water & footbridges, benches, drinking fountains, bollards, catenary lighting, ground-floor cafés/awnings.
  - Living streets: realistic walking/seated crowd dressed for summer heat, bicycles, cargo bikes, and low autonomous delivery robots.
  - Camera realism pass: mild barrel distortion, subtle edge chromatic aberration & vignette, lagging auto-exposure, fine film/sensor grain.
