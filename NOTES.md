# London 2300: notes

Handover document covering project structure, how to run local and remote renders across all three walk clips (`A`, `B`, `C`), CC0 asset sources, measured timings, and current progress.

## Repository layout

- `render.py`: CLI entry point supporting `--clip A|B|C` (default `A`, or `CLIP` env var) for stills (`--presets`, `--extras`, or custom timestamps), low-res local preview clips, and headless frame ranges (supports Runpod NVIDIA OptiX/CUDA and multi-worker splitting). Renders linear float32 OpenEXR internally and runs `london2300/postprocess.py` on every frame (pass `--no-post` for raw AgX PNGs or `--keep-exr` to retain intermediate EXRs).
- `runpod_render.py`: Runpod GPU orchestration wrapper supporting `--clip A|B|C` (`python3 runpod_render.py 0 750 --clip B --out frames/clipB`).
- `london2300/config.py`: Project constants (`FPS = 30`, `1920x1080`, `CLIP_DURATIONS = {"A": 28.0, "B": 25.0, "C": 28.0}`, local AEQD origin at Bank junction `51.51334, -0.08895`, `OSM_BBOX` for Bank/Poultry/Cheapside east, `OSM_BBOX_WEST` extending west across Cheapside, New Change, St Paul's Churchyard, St Paul's Cathedral and Ludgate Hill, June morning sun parameters `elevation 46°`, `azimuth 136°` SE).
- `london2300/geo.py`: Fetches real OpenStreetMap footprints, streets, monuments, station entrances, and (when `include_west=True`) churchyard lawn polygons (`grass_polys`) and perimeter barrier lines (`barrier_lines`) via tiled OSM v0.6 `/api/0.6/map.json` (with Overpass fallback). Clip A loads `assets/osm/bank_junction_osm.json` unchanged; Clips B and C merge in `assets/osm/cheapside_stpauls_osm.json` (fetched automatically on first use) for seamless coverage from Bank junction past St Paul's Cathedral and Ludgate Hill.
- `london2300/scene_utils.py`: Blender Cycles setup, GPU auto-detection (`OPTIX > CUDA > METAL > CPU`), AgX colour management, 180-degree shutter motion blur, Mist/Depth pass setup, hole-aware `bmesh` polygon extrusion, fluted Corinthian column generator, dentilled classical entablature, recessed pediment, and UV-mapped architectural quad helpers.
- `london2300/materials.py`: Downloads CC0 Poly Haven PBR textures & HDRI on first use into `assets/polyhaven/`, generates engraved inscription, clock-dial, and Bank station roundel textures via Pillow into `assets/generated/`, and provides:
  - Pale creamy London Portland oolitic limestone shaders with varied two-scale vertical rain-drip soot streaks under cornices/sills, darker sheltered AO crevices, base-of-wall splash grime, rain-bleached exposed patches, and subtle ashlar-aligned replacement stones;
  - St Paul's close-range Portland wall & trim shaders (`stpauls_portland_wall`, `stpauls_portland_trim`, separate from Clip A/B Portland shaders), weathered silvery blue-grey lead dome sheeting (`lead_dome`), weathered gilded gold leaf (`gilded_gold`) for St Paul's Golden Gallery / Ball & Cross / West Tower finials and St Mary-le-Bow's gilded dragon weathervane, textured sun-dappled churchyard lawn (`churchyard_lawn`), and warm bound-stone churchyard paths (`churchyard_path`);
  - Large worn rectangular running-bond York-stone sandstone slabs (`1.15 m × 0.72 m`) with slab-to-slab warm buff variation, fine sandstone grain, slightly uneven slab height/riven bump, foot-traffic sheen, stains, and damp patches;
  - Solid architectural 2300 eastern super-tall facades (Clip A) and 2300 mid-rise Cheapside infill PBR materials;
  - Street-layer materials: mottled flaking London plane bark, fissured Mediterranean bark, opaque sunlit botanical leaves (zero alpha-stack overhead), damp soil/mulch, translucent tensioned shade-sail fabric, animated running Walbrook water, feathered spilt-water puddles, architectural timber, satin bronze, cast iron, café finishes, and matte delivery-robot shell.
- `london2300/lighting.py`: Warm, pale, humid June morning London sky (`kloofendal_48d_partly_cloudy_puresky` desaturated and blended with an elevation-dependent milky atmospheric horizon veil, auto-aligned to SE `136°` sun azimuth) paired with a matched warm June morning Cycles `SUN` lamp (`1.65°` soft hazy disc) plus analytically anti-aliased Compositor aerial perspective haze (`film_transparent = True` with multi-sampled `Alpha + Environment + Mist`, `start = 55 m`, `depth = 880 m`, `haze_strength = 0.62`) and subtle optical `Fog Glow`.
- `london2300/postprocess.py`: Pure NumPy + SciPy + Pillow small-sensor head-cam / smart-glasses optical and sensor post-processing pipeline operating directly on linear HDR float32 Cycles output (~0.3–0.6 s/frame):
  - 24 mm wide-angle barrel distortion (`k1 = -0.026`) + subtle radial lateral edge chromatic aberration + natural `cos^4` corner vignetting + micro optical MTF softness;
  - Lagging Auto-Exposure: causal 1st-order low-pass lag (`tau ~ 0.68–0.72 s`), image-measured across `preview` sequences and calibrated per clip (`A`, `B`, `C`) against measured linear HDR passes for `still` and distributed `frames` renders;
  - Signal-dependent CMOS photon shot noise + shadow read noise (per-frame deterministic temporal grain);
  - Small-sensor consumer camera colour response, mild local shadow lift, smooth highlight roll-off with mild sky clipping/desaturation, halo-clamped ISP luma micro-sharpening, and 4:2:0-style chroma softening.
- `london2300/streets.py`: Kerbless level shared-space streets from real OSM highways (worn York-stone rectangular slabs, narrowed granite-sett carriageway ribbons, dark drainage borders), clip-scoped to keep geometry lean, plus the recessed 3D daylit Walbrook stone rill near Mansion House in Clip A.
- `london2300/buildings.py`: Clip-scoped 3D-detailed nearby 2300 context buildings and lightweight distant blocks:
  - Clip A: 82 detailed 3D context buildings, 463 distant blocks, and 4 substantial 275–405 m 2300 eastern super-tall towers.
  - Clip B: 178 detailed 3D mid-rise Cheapside context buildings (St Paul's Heights protected views), 352 distant blocks.
  - Clip C: 58 detailed 3D mid-rise west Cheapside / One New Change / Paternoster Square context buildings (St Paul's Heights), 409 distant blocks.
- `london2300/landmarks/`: Clip-scoped detailed walking-distance landmarks grounded on exact OSM footprints:
  - Clip A: Bank of England, Royal Exchange (+ carved inscription, baked 11-figure allegorical draped Portland pediment relief, Wellington statue & War Memorial), Mansion House, No 1 Poultry, and Lutyens' Midland Bank + 1 Princes Street.
  - Clips B & C:
    - `st_mary_le_bow.py`: Wren's Grade I Cheapside church and 68.4 m Baroque steeple on OSM way `90244113` — clipped nave behind the tower, rusticated square tower with Wren's grounded Renaissance Cheapside doorway, mullioned oculus, cantilevered double-sided Bow Clock, paired Ionic belfry pilasters & dark recessed acoustic louvres, pierced balustrade & corner urns, 12-column circular Corinthian peristyle with scroll consoles, 12 Baroque S-scroll flying buttresses, 12-column upper tempietto, tapered octagonal stone obelisk spire, gilded orb, and sculpted gilded bronze Bow Dragon weathervane.
    - `st_pauls.py`: Wren's 111.3 m masterpiece on OSM way `369161987` (dome centred at `(-649.15, 49.04)`, E–W axis `+6.17°`) built for 20–60 m close-range inspection — stepped rusticated basement plinth with recessed crypt windows, horizontal channelled ashlar rustication across lower and upper walls, paired fluted Corinthian/Composite pilasters with Attic bases & multi-tier capitals, deeply recessed arched lower windows with continuous stepped curved archivolts, integral tapered keystones, mullion/transom grids, console-bracket sills & continuous attached carved Grinling Gibbons festoon swags, upper Baroque aedicules with alternating triangular & segmental pediments, modillion/dentil cornices, articulated diagonal crossing bastions, pierced roof balustrade & urns; semi-circular East Apse with radial pilasters, framed windows & lead half-dome; North & South Transepts with classical pediments & semi-circular 6-column domed Corinthian porticoes; monumental 111.3 m Dome (drum plinth, 32-column Corinthian peristyle colonnade alternating with Wren's 8 solid masonry niche piers, Stone Gallery balustrade, pilastered Attic drum, tall elliptical-pointed lead dome with 32 standing-seam ribs, gilded Golden Gallery, 16-column Baroque stone lantern, and gilded Ball & Cross); West Front two-storey paired Corinthian portico, grand pediment & twin Baroque West Towers; plus real-OSM St Paul's Churchyard lawns (`way/1216264602..605`, `327242732`), dressed kerbs, flower borders, bound-stone garden paths, heritage wrought-iron perimeter railings (`way/1373331437`) on a Portland dwarf wall with grand NE stone gate piers (`-566.4, 114.2`), and the St Paul's Cross monument (`node/1163955070`, fluted column & patinated bronze St Paul statue).
- `london2300/foliage.py`: Clip-scoped mature instanced urban forest (15–18 trees across 5 high-density botanical prototypes — centuries-old 17.5–19 m London planes, Italian stone pines, holm oaks, gnarled Mediterranean olives — in 12 dressed-stone rain gardens per clip, plus 94 instanced lavender/perennial sedge tufts along the St Paul's Churchyard lawn flower borders in Clip C).
- `london2300/street_furniture.py`: Clip-scoped translucent hypar shade sails (Poultry in Clip A; Cheapside east & west with a clear sky window over St Mary-le-Bow in Clip B; west Cheapside mouth in Clip C), catenary lighting, Bank station entrances (Clip A), benches (14 along the real OSM churchyard walks in Clip C), bollards, drinking fountains, litter bins, outdoor café bistro sets, drainage grates, inspection covers, bike stands, and puddles.
- `london2300/humans.py` & `london2300/crowd.py`: Adapted CC0 Quaternius Universal Base Characters dressed for a warm June morning, animated deterministically per frame with motion blur (Clips A & B: 16 walkers, 7 seated, 4 standing, 5 parked bikes, 3 moving bikes/cargo bikes, 3 delivery robots; Clip C: 20 walkers, 10 bench/café sitters, 10 lawn sitters on 4 picnic blankets using `pose_sitting_lawn`, 6 standing visitors, plus bikes and delivery robots along the outer north walk and New Change outside the railings).
- `london2300/camera.py`: Shared step-driven first-person head-cam biomechanical synthesis (`1.65 m` eye height, `24 mm` full-frame lens, ~1.35–1.62 m/s walking pace, non-sinusoidal step bob + heel-strike jolts, half-frequency lateral sway, independent head turns with overshoot & idle drift, light EIS damping) with three continuous clip trajectories:
  - Clip A (28 s): Bank junction into Poultry.
  - Clip B (25 s): Cheapside east -> past St Mary-le-Bow (glancing up at the full Wren steeple & gilded dragon) -> west Cheapside.
  - Clip C (28 s): West end of Cheapside / New Change threshold (`-557.5, 118.2`, `d_dome = 115 m`) -> through the NE Churchyard Gate piers & heritage wrought-iron railings onto the curved garden path (`way/1372512678 -> way/126465543`) past sunlit lawns, trees, benches & St Paul's Cross, ending close (`-594.8, 104.7`, `d_dome = 78 m`) on an unhurried slow upward look (`pitch -> 35.8°`) filling the upper frame with the Drum Colonnade, Ribbed Lead Dome, Golden Gallery & Lantern.
- `london2300/build.py`: Top-level `build_scene(..., clip="A"|"B"|"C")` assembling only what each clip sees into a `SceneState`.

## How to run

Always wrap local Mac GPU renders in `~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh` so only one Metal render runs at a time.

### Local stills

Render key trajectory presets and architectural close-ups for any clip (`A`, `B`, or `C`) into `renders/`:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --clip B --presets --extras --samples 48 --scale 75
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --clip C --presets --extras --samples 48 --scale 75
```

Render a single full-quality 1080p frame locally (Clip A remains the default when `--clip` is omitted):

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --clip A royal_exchange --samples 96 --scale 100 --out renders/bench_1080p
```

### Local low-res preview clips

Renders every 3rd frame with true image-measured causal lagging auto-exposure and head-cam post-processing, encoded to 30 fps H.264 MP4:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py preview --clip B --step 3 --samples 6 --scale 30 --out renders/preview_clipB.mp4
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py preview --clip C --step 3 --samples 6 --scale 30 --out renders/preview_clipC.mp4
```

### Headless remote NVIDIA GPU frame ranges (Runpod / Linux)

Downloads OSM data (`bank_junction_osm.json` and `cheapside_stpauls_osm.json`), CC0 Poly Haven assets, and CC0 Quaternius Universal Base Characters automatically on first run, auto-detects `OPTIX > CUDA > METAL > CPU`, and runs the full linear-HDR head-cam post-processing pipeline on every frame:

```bash
# Clip A (28 s -> 840 frames)
.venv/bin/python render.py frames 0 840 --clip A --samples 96 --scale 100 --gpu OPTIX --resume --out frames/cut1
# Clip B (25 s -> 750 frames)
.venv/bin/python render.py frames 0 750 --clip B --samples 96 --scale 100 --gpu OPTIX --resume --out frames/clipB
# Clip C (28 s -> 840 frames)
.venv/bin/python render.py frames 0 840 --clip C --samples 96 --scale 100 --gpu OPTIX --resume --out frames/clipC
```

Or via `runpod_render.py` (driven by the directing agent):

```zsh
python3 runpod_render.py 0 750 --clip B --out frames/clipB --samples 96
python3 runpod_render.py 0 840 --clip C --out frames/clipC --samples 96
```

Encode rendered PNG frames to 1080p H.264 MP4 (or concatenate Clips A + B + C with jump cuts) and a 720p mobile copy:

```bash
ffmpeg -y -framerate 30 -i frames/cut1/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 19 -movflags +faststart renders/london2300_clipA_1080p.mp4
ffmpeg -y -framerate 30 -i frames/clipB/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 19 -movflags +faststart renders/london2300_clipB_1080p.mp4
ffmpeg -y -framerate 30 -i frames/clipC/%05d.png -c:v libx264 -pix_fmt yuv420p -crf 19 -movflags +faststart renders/london2300_clipC_1080p.mp4
ffmpeg -y -i renders/london2300_clipA_1080p.mp4 -vf scale=1280:720 -c:v libx264 -pix_fmt yuv420p -crf 21 -movflags +faststart renders/london2300_clipA_720p.mp4
```

## Asset and data sources

All third-party assets are CC0 or ODbL and downloaded automatically into gitignored `assets/`:

- **OpenStreetMap** (ODbL, OpenStreetMap contributors): Building footprints, highways, monuments, and station entrances via OSM v0.6 `/api/0.6/map.json`, cached in `assets/osm/bank_junction_osm.json` (Bank/Poultry/east Cheapside) and `assets/osm/cheapside_stpauls_osm.json` (west Cheapside/New Change/St Paul's Churchyard/St Paul's Cathedral/Ludgate Hill).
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
  - `no1_poultry_clock.png` & `royal_exchange_clock.png` (10:30 AM architectural clock dials, also reused on St Mary-le-Bow's projecting Bow Clock and St Paul's SW Clock Tower).
  - `bank_station_roundel.png` (weathered heritage `BANK` Underground roundel plaque).

## Performance and state of work

- **Completed (Chunks 1 – 6)**:
  - **Clip A (28 s, Bank junction -> Poultry)**: Approved; unchanged with zero regression.
  - **Clip B (25 s, Cheapside -> St Mary-le-Bow)**: Real OSM Cheapside corridor, St Mary-le-Bow Wren church & 68.4 m Baroque steeple (Corinthian peristyle, 12 scroll flying buttresses, obelisk spire, gilded dragon vane, projecting Bow Clock, grounded Renaissance doorway), 178 3D-detailed mid-rise 2300 Cheapside buildings (St Paul's Heights), shade sails (leaving a clear sky window over the steeple), mature trees & Bow Churchyard rain gardens, street furniture, and animated summer crowd/bikes/robots.
  - **Clip C (28 s, West Cheapside / New Change -> St Paul's Churchyard -> St Paul's Cathedral)**: Reworked climax walking through the real OSM NE Churchyard Gate piers and heritage wrought-iron railings (`way/1373331437`) along the curved churchyard garden path (`way/1372512678 -> way/126465543`) past real OSM lawns (`1216264602..605`), lavender flower borders, 18 mature trees, 14 benches, St Paul's Cross monument (`node/1163955070`), and a busy summer morning churchyard crowd (20 walkers, 10 bench/café sitters, 10 lawn sitters on 4 blankets, 6 standing visitors, plus bikes/robots outside the railings), growing from `d_dome = 115 m` down to `78 m` and ending on a slow upward look filling the upper frame with the 32-column Drum Colonnade, Ribbed Lead Dome, Golden Gallery, and Lantern. Close-range cathedral masonry features channelled ashlar rustication, continuous wall-embedded archivolts & integral tapered keystones, smooth attached carved festoon swags, alternating triangular/segmental Baroque pediments, modillion cornices, and weathered Portland chiaroscuro.
  - Clip-scoped scene construction (`build_scene(clip="A"|"B"|"C")`) keeps VRAM and per-frame ray-tracing cost at or below Clip A levels.
- **Measured local render performance (Apple M2 Pro Metal)**:
  - Scene build + tree prototypes + character rig load/bake: ~35–48 s once per process.
  - **Clip A**: 1440×810 @ 48 samples: 27–33 s/frame; 1920×1080 @ 96 samples: ~74 s steady-state + 0.59 s post.
  - **Clip B**: 1440×810 @ 48 samples: **14.1 – 31.3 s/frame** + 0.31 s post; 576×324 @ 6 samples preview (`250` frames): **~2.3 s/frame** (609 s total).
  - **Clip C**: 1440×810 @ 48 samples: **23.8 – 32.0 s/frame** + 0.33 s post; 576×324 @ 6 samples preview (`280` frames): **~1.22 s/frame** (380 s total).
  - **Expected Runpod NVIDIA RTX 4090 / L40S OptiX at 1920×1080 @ 96 samples**: **~5 – 8.5 s/frame** across all three clips (VRAM well under 8 GB).
- **Ready for**:
  - Review of reworked Clip C stills and low-res preview (`renders/preview_clipC.mp4`), followed by full-quality 1080p Runpod OptiX renders of Clips B (750 frames) and C (840 frames) to join with Clip A.
