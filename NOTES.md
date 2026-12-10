# London 2300: notes

Handover document covering project structure, how to run local and remote renders, CC0 asset sources, measured timings, and current progress.

## Repository layout

- `render.py`: CLI entry point for stills (`--presets`, `--extras`, or custom timestamps), low-res local preview clips, and headless frame ranges (supports Runpod NVIDIA OptiX/CUDA and multi-worker splitting). Renders linear float32 OpenEXR internally and runs `london2300/postprocess.py` on every frame (pass `--no-post` for raw AgX PNGs or `--keep-exr` to retain intermediate EXRs).
- `london2300/config.py`: Project constants (`FPS = 30`, `1920x1080`, `CLIP_DURATION = 28.0 s`, local AEQD origin at Bank junction `51.51334, -0.08895`, June morning sun parameters `elevation 46°`, `azimuth 136°` SE).
- `london2300/geo.py`: Fetches real OpenStreetMap footprints, streets, monuments, and Bank station entrances via tiled OSM v0.6 `/api/0.6/map.json` (with Overpass fallback), caches to `assets/osm/bank_junction_osm.json`, projects to local metres (`+X` East, `+Y` North, `+Z` Up), and filters underground station/tunnel geometry.
- `london2300/scene_utils.py`: Blender Cycles setup, GPU auto-detection (`OPTIX > CUDA > METAL > CPU`), AgX colour management, 180-degree shutter motion blur, Mist/Depth pass setup, hole-aware `bmesh` polygon extrusion, fluted Corinthian column generator, dentilled classical entablature, recessed pediment, and UV-mapped architectural quad helpers.
- `london2300/materials.py`: Downloads CC0 Poly Haven PBR textures & HDRI on first use into `assets/polyhaven/`, generates engraved inscription, clock-dial, and Bank station roundel textures via Pillow into `assets/generated/`, and provides:
  - Pale creamy London Portland oolitic limestone shaders with varied two-scale vertical rain-drip soot streaks under cornices/sills, darker sheltered AO crevices, base-of-wall splash grime, rain-bleached exposed patches, and subtle ashlar-aligned replacement stones;
  - Large worn rectangular running-bond York-stone sandstone slabs (`1.15 m × 0.72 m`) with slab-to-slab warm buff variation, fine sandstone grain, slightly uneven slab height/riven bump, foot-traffic sheen, stains, and damp patches;
  - Solid architectural 2300 eastern super-tall facades (visible horizontal stone floor plates & recessed shaded window bands + dark bronze-stone structural frame);
  - Street-layer materials: mottled flaking London plane bark, fissured Mediterranean bark, opaque sunlit botanical leaves (zero alpha-stack overhead), damp soil/mulch, translucent tensioned shade-sail fabric, animated running Walbrook water, feathered spilt-water puddles, architectural timber, satin bronze, cast iron, café finishes, and matte delivery-robot shell.
- `london2300/lighting.py`: Warm, pale, humid June morning London sky (`kloofendal_48d_partly_cloudy_puresky` desaturated and blended with an elevation-dependent milky atmospheric horizon veil, auto-aligned to SE `136°` sun azimuth) paired with a matched warm June morning Cycles `SUN` lamp (`1.65°` soft hazy disc) plus analytically anti-aliased Compositor aerial perspective haze (`film_transparent = True` with multi-sampled `Alpha + Environment + Mist`, `start = 55 m`, `depth = 880 m`, `haze_strength = 0.62`, zero binary Z-depth aliasing on distant towers, trees, or cornices) and subtle optical `Fog Glow`.
- `london2300/postprocess.py`: Pure NumPy + SciPy + Pillow small-sensor head-cam / smart-glasses optical and sensor post-processing pipeline operating directly on linear HDR float32 Cycles output (identical on macOS and Linux GPU hosts, ~0.59 s/frame at 1080p):
  - 24 mm wide-angle barrel distortion (`k1 = -0.026`) + subtle radial lateral edge chromatic aberration + natural `cos^4` corner vignetting + micro optical MTF softness;
  - Lagging Auto-Exposure: causal 1st-order low-pass lag (`tau ~ 0.68 s`) between shaded Mansion House and bright sunlit Bank junction/sky (image-measured centre-weighted metering across `preview` sequences; calibrated trajectory-coupled deterministic AE curve for `still` and distributed `frames` renders);
  - Signal-dependent CMOS photon shot noise + shadow read noise (per-frame deterministic temporal grain);
  - Small-sensor consumer camera colour response, mild local shadow lift, smooth highlight roll-off with mild sky clipping/desaturation, halo-clamped ISP luma micro-sharpening, and 4:2:0-style chroma softening.
- `london2300/streets.py`: Kerbless level shared-space streets from real OSM highways (worn York-stone rectangular slabs, narrowed granite-sett carriageway ribbons, dark drainage borders) and the recessed 3D daylit Walbrook stone rill near Mansion House (~1.1 m wide, 0.38 m deep, wet cobble bed, animated running water, bronze weir baffles, and 4 flush stone-and-bronze pedestrian footbridges).
- `london2300/buildings.py`: 82 full-3D detailed nearby 2300 context buildings, 463 lightweight distant blocks, and 4 substantial, calm 275–405 m 2300 eastern super-tall towers.
- `london2300/landmarks/`: Detailed walking-distance landmarks grounded on exact OSM footprints: Bank of England, Royal Exchange (+ carved inscription, baked 11-figure allegorical draped Portland pediment relief with soot-darkened recesses, Wellington statue & War Memorial), Mansion House, No 1 Poultry, and Lutyens' Midland Bank + 1 Princes Street.
- `london2300/foliage.py`: Mature instanced urban forest — 17 trees across 5 high-density botanical prototypes (centuries-old 17.5–19 m London planes with ~68k realistically sized 15 cm leaves in dense overlapping foliage pads, Italian stone pines, holm oaks, gnarled olives) in 12 dressed-stone rain gardens casting crisp dappled morning shade.
- `london2300/street_furniture.py`: 6 translucent hypar tensioned shade sails strung high across Poultry, 7 catenary street-lighting spans, 5 Bank station heritage stairwell entrances with `BANK` roundel posts grounded on real OSM exits, 10 benches, 27 bollards, 3 drinking fountains, 10 litter bins, 12 outdoor café bistro sets, drainage grates, inspection covers, bike stands, and feathered spilt-water puddles.
- `london2300/humans.py` & `london2300/crowd.py`: Adapted CC0 Quaternius Universal Base Characters (auto-downloaded once from itch.io into `assets/quaternius/`, with static garment modifiers baked once at build time) dressed for a warm June morning, animated deterministically per frame with motion blur: 16 walkers, 7 seated patrons, 4 standing figures, 5 parked bikes, 3 moving bikes/cargo bikes with cyclists, and 3 low matte 6-wheeled autonomous delivery robots.
- `london2300/camera.py`: 28-second first-person walking trajectory (`1.65 m` eye height, `24 mm` full-frame lens, `1.35–1.40 m/s` steady pace, non-sinusoidal step bob with heel-strike jolts, half-frequency lateral sway, coupled roll/pitch, slowed 140° turn from Royal Exchange to Mansion House, slight overshoot + idle drift, light EIS damping, and `f-1, f, f+1` motion-blur keyframing).
- `london2300/build.py`: Top-level `build_scene(...)` assembling all modules into a `SceneState`.

## How to run

Always wrap local Mac GPU renders in `~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh` so only one Metal render runs at a time.

### Local stills

Render the 4 trajectory presets + street/architectural close-ups into `renders/`:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --presets walbrook_detail poultry_canopies --samples 48 --scale 75
```

Render a single full-quality 1080p frame locally:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still royal_exchange --samples 96 --scale 100 --out renders/bench_1080p
```

### Local low-res preview clip

Renders every 3rd frame with true image-measured causal lagging auto-exposure and head-cam post-processing, encoded to 30 fps H.264 MP4:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py preview --step 3 --samples 6 --scale 30 --out renders/preview_chunk4.mp4
```

### Headless remote NVIDIA GPU frame range (Runpod / Linux)

Downloads OSM data, CC0 Poly Haven assets, and CC0 Quaternius Universal Base Characters automatically on first run, auto-detects `OPTIX > CUDA > METAL > CPU`, and runs the full linear-HDR head-cam post-processing pipeline on every frame:

```bash
.venv/bin/python render.py frames 0 840 --samples 96 --scale 100 --gpu OPTIX --resume --out frames/cut1
```

Encode rendered PNG frames to 1080p H.264 MP4 and a 720p mobile copy:

```bash
ffmpeg -y -framerate 30 -i frames/cut1/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 19 -movflags +faststart renders/london2300_cut1_1080p.mp4
ffmpeg -y -i renders/london2300_cut1_1080p.mp4 -vf scale=1280:720 -c:v libx264 -pix_fmt yuv420p -crf 21 -movflags +faststart renders/london2300_cut1_720p.mp4
```

## Asset and data sources

All third-party assets are CC0 or ODbL and downloaded automatically into gitignored `assets/`:

- **OpenStreetMap** (ODbL, OpenStreetMap contributors): Building footprints, highways, monuments, and Bank station entrances via OSM v0.6 `/api/0.6/map.json`, cached in `assets/osm/bank_junction_osm.json`.
- **Quaternius Universal Base Characters** (CC0, https://quaternius.itch.io/universal-base-characters): Rigged male/female base meshes, skin/normal textures, and hairstyles, extracted automatically into `assets/quaternius/universal-base-characters/`.
- **Poly Haven HDRI** (CC0, https://polyhaven.com):
  - `kloofendal_48d_partly_cloudy_puresky` (2k `.hdr`): partly-cloudy morning sky dome (desaturated & blended with warm London horizon haze).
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
  - `royal_exchange_frieze_col_v2.png` & `royal_exchange_frieze_bump_v2.png` (carved `"THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"` frieze).
  - `no1_poultry_clock.png` & `royal_exchange_clock.png` (10:30 AM architectural clock dials).
  - `bank_station_roundel.png` (weathered heritage `BANK` Underground roundel plaque).

## Performance and state of work

- **Completed (Chunks 1 – 4)**:
  - Real OSM Bank junction + Poultry geography, detailed landmarks, 82 3D-detailed 2300 context buildings, 463 distant blocks, and 4 substantial eastern super-talls receding into humid summer haze.
  - Mature dense-canopy London planes (~68k realistic 15 cm leaves per instanced prototype) & Mediterranean trees in rain gardens casting dappled morning shade; Poultry translucent hypar shade sails; recessed 3D daylit Walbrook with animated water & 4 footbridges; Bank station entrances, benches, bollards, drinking fountains, catenary lights, outdoor cafés, drainage grates, inspection covers, puddles, and animated summer crowd + bikes + cargo bikes + delivery robots.
  - Full linear-HDR small-sensor head-cam post-processing pipeline (`postprocess.py`): 24 mm barrel distortion, subtle lateral edge CA, natural vignetting, causal lagging auto-exposure, photon + shadow read noise, small-sensor colour response with mild sky clipping, and ISP luma sharpening + 4:2:0 chroma softness.
- **Measured local render performance (Apple M2 Pro Metal)**:
  - Scene build + mature tree prototypes + character rig load/bake: ~35 s once per process.
  - **Full-quality 1920×1080 @ 96 samples (`royal_exchange`)**: **87.9 s render** (first frame incl. ~14 s Metal BVH/kernel compile; ~74 s steady-state) **+ 0.59 s camera post-processing**.
  - 1440×810 @ 48 samples (stills): **27.1 – 32.5 s/frame** steady-state + 0.32 s post.
  - 576×324 @ 6 samples (`--step 3`, 280-frame preview): ~2.2 s/frame.
  - **Expected Runpod NVIDIA RTX 4090 / L40S OptiX at 1920×1080 @ 96 samples**: **~6 – 8.5 s/frame** including 0.59 s post-processing (within the <10 s/frame budget; VRAM well under 8 GB).
- **Ready for**:
  - Full 840-frame 1080p Runpod OptiX render of Cut 1 (28 s Bank junction -> Poultry), or optional Cut 2 extension down Poultry/Cheapside toward St Mary-le-Bow & St Paul's.
