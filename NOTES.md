# London 2300: notes

Handover document covering project structure, how to run local and remote renders, CC0 asset sources, measured timings, and current progress.

## Repository layout

- `render.py`: CLI entry point for stills (`--presets`, `--extras`, or custom timestamps), low-res local preview clips, and headless frame ranges (supports Runpod NVIDIA OptiX/CUDA and multi-worker splitting). Animates street life and Walbrook water flow deterministically for any frame number.
- `london2300/config.py`: Project constants (`FPS = 30`, `1920x1080`, `CLIP_DURATION = 28.0 s`, local AEQD origin at Bank junction `51.51334, -0.08895`, June morning sun parameters `elevation 46°`, `azimuth 136°` SE).
- `london2300/geo.py`: Fetches real OpenStreetMap footprints, streets, monuments, and Bank station entrances via tiled OSM v0.6 `/api/0.6/map.json` (with Overpass fallback), caches to `assets/osm/bank_junction_osm.json`, projects to local metres (`+X` East, `+Y` North, `+Z` Up), and filters underground station/tunnel geometry.
- `london2300/scene_utils.py`: Blender Cycles setup, GPU auto-detection (`OPTIX > CUDA > METAL > CPU`), AgX colour management, 180-degree shutter motion blur, Mist/Depth pass setup, hole-aware `bmesh` polygon extrusion, fluted Corinthian column generator, dentilled classical entablature, recessed pediment, and UV-mapped architectural quad helpers.
- `london2300/materials.py`: Downloads CC0 Poly Haven PBR textures & HDRI on first use into `assets/polyhaven/`, generates engraved inscription, clock-dial, and Bank station roundel textures via Pillow into `assets/generated/`, and provides:
  - Pale creamy London Portland oolitic limestone shaders (light even in north-facing shade, with localized AO crevice soot, vertical rain-drip streaks, rain-bleached faces, and subtle ashlar-aligned replacement stones);
  - Rectangular running-bond York-stone sandstone slabs (`1.15 m × 0.72 m`) with slab-to-slab warm buff variation, fine sandstone grain, slightly uneven slab height/riven bump, foot-traffic sheen, stains, and damp patches;
  - Solid architectural 2300 eastern super-tall facades (visible horizontal stone floor plates & recessed shaded window bands + bronze-stone structural frame);
  - Street-layer materials: mottled flaking London plane bark, fissured Mediterranean bark, opaque sunlit botanical leaves (zero alpha-stack overhead), damp soil/mulch, translucent tensioned shade-sail fabric, animated running Walbrook water, feathered spilt-water puddles, architectural timber, satin bronze, cast iron, café finishes, and matte delivery-robot shell.
- `london2300/lighting.py`: CC0 partly-cloudy sky HDRI (`kloofendal_48d_partly_cloudy_puresky`, auto-aligned to SE `136°` sun azimuth with elevated diffuse sky bounce for shaded facades) paired with a matched warm June morning Cycles `SUN` lamp (`1.35°` soft disc) plus zero-overhead Compositor aerial perspective Mist haze (preserving real HDRI sky clouds via Depth mask) and subtle clamped optical `Fog Glow`.
- `london2300/streets.py`: Kerbless level shared-space streets from real OSM highways (worn York-stone rectangular slabs, narrowed granite-sett carriageway ribbons, dark drainage borders) and the recessed 3D daylit Walbrook stone rill near Mansion House (~1.1 m wide, 0.38 m deep, wet cobble bed, animated running water, bronze weir baffles, and 4 flush stone-and-bronze pedestrian footbridges).
- `london2300/buildings.py`: 82 full-3D detailed nearby 2300 context buildings, 463 lightweight distant blocks, and 4 substantial, calm 275–405 m 2300 eastern super-tall towers (solid stone floor plates, recessed dark window bays, deeply carved green sky gardens, and disciplined structural diagrids expressed over the solid building volume).
- `london2300/landmarks/`: Detailed walking-distance landmarks grounded on exact OSM footprints:
  - `bank_of_england.py`: Soane's windowless Portland-stone curtain wall with coupled fluted Corinthian columns, Tivoli corners, and Baker's upper block with paired copper cupolas.
  - `royal_exchange.py`: 8-column fluted Corinthian west portico, carved UV-mapped frieze inscription `"THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"`, pediment relief, east clock tower, Wellington equestrian statue, and London Troops War Memorial.
  - `mansion_house.py`: High rusticated podium with three front basement arches, twin sweeping balustraded staircases, 6-column fluted Palladian portico, dentilled entablature, and pediment relief.
  - `no1_poultry.py`: Weathered banded pink/yellow sandstone wedge, recessed prow loggia, cylindrical clock tower with 10:30 AM dial, deep mullioned bays, and rooftop terrace garden.
  - `midland_bank.py`: Sir Edwin Lutyens' Midland Bank (`27 Poultry` / "The Ned") and Sir Edwin Cooper's `1 Princes Street` along the north side of Mansion House Street & Poultry.
- `london2300/foliage.py`: Instanced botanical urban forest — 17 mature trees (2 centuries-old London plane prototypes with flaking camo bark, Italian stone pines, holm oaks, gnarled Mediterranean olives) in 12 dressed stone rain gardens & planting beds with instanced sedge/lavender clumps and kerbside fallen plane leaves, casting real dappled shade without alpha-transparency slowdown.
- `london2300/street_furniture.py`: 6 translucent hyperbolic-paraboloid tensioned fabric shade sails strung high across Poultry, 7 catenary street-lighting cable spans with minimalist dark-bronze luminaires, 5 Bank station heritage cast-iron/Portland-stone stairwell entrances with UV-mapped roundel posts grounded on real OSM exits, 10 slatted-timber & Portland benches, 28 City bollards, 3 drinking fountains with misting caps, 10 litter bins, 12 outdoor café bistro sets outside ground-floor awnings, linear drainage grates, inspection/manhole covers, Sheffield bike stands, and feathered spilt-water puddles.
- `london2300/humans.py`: Adapted CC0 Quaternius Universal Base Characters loader (auto-downloads once from itch.io into `assets/quaternius/`), dressed for a warm June morning (light linen/cotton tops, summer dresses, skirts, shorts, chinos, trainers, optional woven sun hats and sun parasols) with anatomical bone posing and leg IK for walking, standing, sitting, and cycling.
- `london2300/crowd.py`: Living street layer with deterministic per-frame animation & motion blur — 16 walking summer pedestrians, 7 seated people on benches & café chairs, 4 standing/chatting figures, 5 parked bicycles, 3 moving bicycles/wooden-box cargo bikes with cyclists, and 3 small, low matte 6-wheeled autonomous delivery robots.
- `london2300/camera.py`: 28-second first-person walking trajectory (`1.65 m` eye height, `24 mm` full-frame lens, `1.35–1.40 m/s` steady pace, non-sinusoidal step bob with heel-strike jolts, half-frequency lateral sway, coupled roll/pitch, slowed 140° turn from Royal Exchange to Mansion House, slight overshoot + idle drift, light EIS damping, and `f-1, f, f+1` motion-blur keyframing).
- `london2300/build.py`: Top-level `build_scene(...)` assembling all modules into a `SceneState`.

## How to run

Always wrap local Mac GPU renders in `~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh` so only one Metal render runs at a time.

### Local stills

Render the 4 trajectory presets + architectural & street detail views into `renders/`:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --presets walbrook_detail poultry_canopies --samples 48 --scale 75
```

Render all presets and all extra views (`midland_bank_poultry`, `royal_exchange_detail`, `walbrook_detail`, `poultry_canopies`):

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --presets --extras --samples 48 --scale 75
```

### Local low-res preview clip

Renders every 2nd frame (15 fps rendered, encoded to 30 fps H.264 MP4):

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py preview --step 2 --samples 8 --scale 32 --out renders/preview_chunk3.mp4
```

### Headless remote NVIDIA GPU frame range (Runpod / Linux)

Downloads OSM data, CC0 Poly Haven assets, and CC0 Quaternius Universal Base Characters automatically on first run and auto-detects `OPTIX > CUDA > METAL > CPU`:

```bash
.venv/bin/python render.py frames 0 840 --samples 96 --scale 100 --gpu OPTIX --resume --out frames/cut1
```

Encode rendered PNG frames to 1080p H.264 MP4 and a 720p mobile copy:

```bash
ffmpeg -y -framerate 30 -i frames/cut1/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart renders/london2300_cut1_1080p.mp4
ffmpeg -y -i renders/london2300_cut1_1080p.mp4 -vf scale=1280:720 -c:v libx264 -pix_fmt yuv420p -crf 21 -movflags +faststart renders/london2300_cut1_720p.mp4
```

## Asset and data sources

All third-party assets are CC0 or ODbL and downloaded automatically into gitignored `assets/`:

- **OpenStreetMap** (ODbL, OpenStreetMap contributors): Building footprints, highways, monuments, and Bank station entrances via OSM v0.6 `/api/0.6/map.json`, cached in `assets/osm/bank_junction_osm.json`.
- **Quaternius Universal Base Characters** (CC0, https://quaternius.itch.io/universal-base-characters): Rigged male/female base meshes, skin/normal textures, and hairstyles, extracted automatically into `assets/quaternius/universal-base-characters/`.
- **Poly Haven HDRI** (CC0, https://polyhaven.com):
  - `kloofendal_48d_partly_cloudy_puresky` (2k `.hdr`): partly-cloudy warm morning sky dome & bounce light.
- **Poly Haven PBR textures** (CC0, https://polyhaven.com, 1k `Diffuse`/`Rough`/`nor_gl`):
  - `concrete_wall_006`: fine stone micro-grain/normal base for Portland limestone, York-stone slabs, and No 1 Poultry stonework.
  - `cobblestone_floor_04`: shared-space granite setts and wet Walbrook river-cobble bed.
  - `brick_wall_001`: 2300 reclaimed brick infill facades.
  - `clay_plaster`: 2300 terracotta infill facades.
  - `white_sandstone_blocks_02`: warm limestone 2300 infill facades.
  - `sandstone_blocks_04`: warm sandstone 2300 infill facades.
  - `brown_planks_03`: engineered timber shading fins, street benches, and cargo bike boxes.
  - `roof_slates_02`: heritage slate/mansard roofs.
  - `bark_brown_02`: tree bark normal/roughness for London plane & Mediterranean trunks.
  - `brown_mud_leaves_01`: damp soil and leaf mulch inside planting beds and rain gardens.
- **Generated textures** (Pillow, cached in `assets/generated/`):
  - `royal_exchange_frieze_col_v2.png` & `royal_exchange_frieze_bump_v2.png` (carved `"THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"` frieze matched to pale creamy Portland stone).
  - `no1_poultry_clock.png` & `royal_exchange_clock.png` (10:30 AM architectural clock dials).
  - `bank_station_roundel.png` (weathered heritage `BANK` Underground roundel plaque).

## Performance and state of work

- **Completed (Chunk 1 + Chunk 2 + Chunk 3)**:
  - Real OSM Bank junction + Poultry geography, 82 3D-detailed 2300 context buildings, 463 distant blocks, and 4 substantial eastern 2300 super-tall towers (solid floor plates & shaded window facades with expressed structural diagrids and carved green sky gardens).
  - Walking-distance detailed landmarks in calibrated pale creamy London Portland stone (with streaky soot weathering and subtle ashlar replacement stones): Bank of England, Royal Exchange, Mansion House, No 1 Poultry, and Lutyens' Midland Bank + 1 Princes Street.
  - Large worn rectangular York-stone sandstone slabs, granite-sett carriageways, and the recessed 3D daylit Walbrook stone channel with animated running water and 4 flush footbridges.
  - Full 2300 street layer: 17 instanced trees (London planes + stone pines, holm oaks, olives) in 12 rain gardens casting dappled shade, 6 translucent hypar shade sails across Poultry, catenary street lighting, 5 Bank station stairwell entrances, benches, bollards, drinking fountains, litter bins, outdoor café seating, drainage grates, inspection covers, bike stands, and feathered spilt-water puddles.
  - Living animated summer crowd (16 walkers, 7 seated, 4 standing, 5 parked bikes, 3 moving bikes/cargo bikes, 3 low delivery robots) kept at realistic mid-distance from the camera.
- **Measured local render performance (M2 Pro Metal)**:
  - Scene build + character rig load + static garment bake + BVH + first-frame compile: ~35 s once per process.
  - 1440×810 @ 48 samples (stills): **27.4 – 34.8 s/frame**.
  - 576×324 @ 6 samples (`--step 3`, 280 frames preview): **~2.18 s/frame** (~10.5 min total; baking static garment modifiers once at build time halved per-frame overhead).
  - Expected Runpod RTX 4090 / L40S OptiX at 1920×1080 @ 96 samples: **~5 – 8 s/frame** (comfortably within the <10 s/frame budget; VRAM well under 8 GB thanks to full instancing of trees, grass clumps, furniture, bikes, and robots).
- **Next chunk to build**:
  - **Chunk 4 (Camera realism & final polish)**: Mild 24 mm barrel distortion, subtle edge chromatic aberration & vignette, lagging auto-exposure between shade and bright sky, fine sensor grain, subtle compression softness, and optional extension down Poultry/Cheapside toward St Mary-le-Bow & St Paul's.
