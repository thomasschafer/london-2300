# London 2300: notes

Handover document covering project structure, how to run local and remote renders across all three walk clips (`A`, `B`, `C`), CC0 asset sources, measured timings, and current progress.

## Repository layout

- `render.py`: CLI entry point supporting `--clip A|B|C` (default `A`, or `CLIP` env var) for stills (`--presets`, `--extras`, or custom timestamps), low-res local preview clips, and headless frame ranges (supports Runpod NVIDIA OptiX/CUDA and multi-worker splitting). Renders linear float32 OpenEXR internally and runs `london2300/postprocess.py` on every frame (pass `--no-post` for raw AgX PNGs or `--keep-exr` to retain intermediate EXRs).
- `runpod_render.py`: Runpod GPU orchestration wrapper supporting `--clip A|B|C` (`python3 runpod_render.py 0 750 --clip B --out frames/clipB`).
- `london2300/config.py`: Project constants (`FPS = 30`, `1920x1080`, `CLIP_DURATIONS = {"A": 28.0, "B": 25.0, "C": 28.0}`, local AEQD origin at Bank junction `51.51334, -0.08895`, `OSM_BBOX` for Bank/Poultry/Cheapside east, `OSM_BBOX_WEST` extending west across Cheapside, New Change, St Paul's Churchyard, St Paul's Cathedral and Ludgate Hill, June morning sun parameters `elevation 46°`, `azimuth 136°` SE).
- `london2300/geo.py`: Fetches real OpenStreetMap footprints, streets, monuments, station entrances, and (when `include_west=True`) churchyard lawn polygons (`grass_polys`) and perimeter barrier lines (`barrier_lines`) via tiled OSM v0.6 `/api/0.6/map.json` (with Overpass fallback). Clip A loads `assets/osm/bank_junction_osm.json` unchanged; Clips B and C merge in `assets/osm/cheapside_stpauls_osm.json` (fetched automatically on first use) for seamless coverage from Bank junction past St Paul's Cathedral and Ludgate Hill.
- `london2300/scene_utils.py`: Blender Cycles setup, GPU auto-detection (`OPTIX > CUDA > METAL > CPU`), AgX colour management, 180-degree shutter motion blur, Mist/Depth pass setup, hole-aware `bmesh` polygon extrusion, fluted Corinthian column generator, dentilled classical entablature, recessed pediment, and UV-mapped architectural quad helpers.
- `london2300/materials.py`: Downloads CC0 Poly Haven PBR textures & HDRI on first use into `assets/polyhaven/`, generates engraved inscription, clock-dial, and Bank station roundel textures via Pillow into `assets/generated/`, and provides:
  - Geometry-driven London Portland oolitic limestone shaders (`portland_clean`, `portland_weathered`, `portland_dark`, `portland_column`, `portland_sculpture`, `stpauls_portland_wall`, `stpauls_portland_trim`) using Cycles AO + `Normal.Z` for rain-washed bright exposed stone vs charcoal-black sheltered carbon-soot crusts under cornices/sills/soffits, projection-modulated vertical runoff streaks, pavement-level splash grime + low damp green algae (`Z = 0..0.68 m`), subtle ashlar replacement stones, macro roughness modulation, and `ShaderNodeBevel` (`samples = 2`) edge rounding with chipped pale arrises;
  - Weathered metals & heritage roofs: mottled matte turquoise verdigris bronze (`bronze_patina`, `roof_copper`) with dark AO recesses and burnished bright bevelled high points, copper-runoff stained Portland stone pedestals (`portland_verdigris_plinth` used under Wellington and St Paul's Cross bronze plaques), a matte chalky mottled grey-white weathered lead dome shader (`lead_dome`, `Roughness = 0.72..0.92`, `Metallic = 0.14`, vertical seam streaks) for St Paul's, and weathered gilded gold leaf (`gilded_gold`);
  - Physical dielectric Fresnel architectural glazing (`dark_glass`, `cathedral_glass`, `shopfront_glass`) with `IOR = 1.54`, glossy `Coat Weight = 1.0`, per-pane quantized tilt + roller-wave ripple, shaded dark recessed daylight interiors (varied per-bay roller blinds on offices; blind-free leaded-depth glass on St Paul's and St Mary-le-Bow), plus kiln-varied reclaimed London brickwork (`reclaimed_brick`) with recessed stained mortar;
  - Ground shaders with camera-distance anti-moiré: worn rectangular York-stone sandstone slabs (`1.15 m × 0.72 m`) with hairline Voronoi cracks, wear stains, sparse gum specks, damp patches, and strong contact AO; organic hand-laid London granite setts (`0.135 m × 0.088 m`) with individual height variation, dusty sand mortar, road-dust wear masking, and kerbside joint moss/weeds; and bevelled dressed granite kerbs (`granite_kerb`);
  - Photographed 2300 vertical-city shaders (`supertall_pv_skin` glossy Fresnel dark PV tiling with restrained per-tile tilt and thin-film iridescence, `supertall_adaptive_warm/cool/timber` contrasting matte travertine/timber/slate spandrels with sky-reflecting curtain-wall glazing, `supertall_composite_dark`, `supertall_mineral_pale`, `supertall_timber_hybrid`, `supertall_bronze_alloy`, sunlit summer `supertall_forest_foliage`, `supertall_turbine_white`, `vertiport_deck`) and aerospace finishes (`aircraft_hull_light/cargo/garden`, `aircraft_canopy`, `aircraft_carbon`, subtle aviation `aircraft_nav_white/amber`);
  - Street-layer materials: mottled flaking London plane bark, fissured Mediterranean bark, opaque sunlit botanical leaves, damp soil/mulch, sun-dappled churchyard lawn (`churchyard_lawn`), bound-stone churchyard paths (`churchyard_path`), translucent shade-sail fabric, animated Walbrook water, puddles, timber, ironwork, café finishes, and matte delivery-robot shell.
- `london2300/lighting.py`: Physically grounded June morning London daylight using a single unified partly-cloudy blue sky dome (`kloofendal_48d_partly_cloudy_puresky`, auto-aligned to SE `136°`, airy London azure-cyan balance, `Strength = 1.30`, subtle low-horizon Rayleigh veil only below `z = 0.20`) driving both camera sky and cool 7500–9500 K open-shade illumination with no extra ambient fill, paired with a crisp warm 5300 K Cycles `SUN` lamp (`energy = 15.8`, `0.62°` disc) giving 4.6–8.0:1 sunlit-to-shade contrast and sharp architectural shadows, plus analytically anti-aliased Beer-Lambert Compositor aerial perspective haze (`start = 60 m`, `depth = 4500 m`, `k = 1.30`, `max_haze = 0.72`, Rayleigh sky-blue inscatter blended 35% with `Environment`) and subtle clamped `Fog Glow`.
- `london2300/postprocess.py`: Pure NumPy + SciPy + Pillow small-sensor head-cam / smart-glasses optical and sensor post-processing pipeline operating directly on linear HDR float32 Cycles output (~0.3–0.6 s/frame):
  - 24 mm wide-angle barrel distortion (`k1 = -0.026`) + subtle radial lateral edge chromatic aberration + natural `cos^4` corner vignetting + micro optical MTF softness;
  - Lagging Auto-Exposure: causal 1st-order low-pass lag (`tau ~ 0.65–0.72 s`), `base_ev = -0.88`, `white_point = 2.45`, true deep shadow black floor (`+0.0008`), image-measured across `preview` sequences and calibrated per clip (`A`, `B`, `C`) for `still` and distributed `frames` renders;
  - Signal-dependent CMOS photon shot noise + shadow read noise (per-frame deterministic temporal grain);
  - Small-sensor consumer camera colour response, highlight roll-off with mild sky clipping/desaturation, halo-clamped ISP luma micro-sharpening, and 4:2:0-style chroma softening.
- `london2300/streets.py`: Real OSM shared-space streets with morphologically smoothed pavement/carriageway boundaries (`buffer(-0.42).buffer(0.42).simplify(0.06)`), segmented 3D granite kerb blocks (`~0.95 m` pieces with subtle height/joint jitter), recessed 3D drainage dish channels, and periodic cast-iron gully grates within 135 m of each clip's focus (replacing flat polygonal seams), plus the recessed 3D daylit Walbrook stone rill near Mansion House in Clip A.
- `london2300/buildings.py`: Clip-scoped 3D-detailed nearby 2300 context buildings (with working-building exterior fixtures: rainwater downpipes + hopper heads + wall brackets, ventilation grilles, civic plaques, horizontal conduit, corner housings, 3D drawn roller blinds, and occasional ajar casement panes) and lightweight distant blocks:
  - Clip A: 82 detailed 3D context buildings, 463 distant blocks.
  - Clip B: 178 detailed 3D mid-rise Cheapside context buildings (St Paul's Heights protected views), 352 distant blocks.
  - Clip C: 58 detailed 3D mid-rise west Cheapside / One New Change / Paternoster Square context buildings (St Paul's Heights), 409 distant blocks.
- `london2300/vertical_city.py`: The 2300 vertical city surrounding the heritage core, built across all three clips with clip-focused distance LOD (`hero < 1280 m`, `mid < 2250 m`, `far >= 2250 m`):
  - **51 supertall towers (610 m – 1,490 m)** across 5 distinct architectural archetypes (`diagrid_forest`, `twin_portal`, `stepped_buttress`, `terraced_timber`, `sky_arch`) arranged in an alpine mountain range to the East (Bishopsgate / Leadenhall / Aldgate / Shoreditch / Whitechapel / Stratford horizon) and North / North-West (Moorgate / Finsbury / Barbican-North / Clerkenwell / Farringdon / Holborn-North / King's Cross-East), strictly outside the protected St Paul's view corridors.
  - Cohesive per-tower facade identities (dark faintly iridescent PV tiling, adaptive shading zones, engineered timber-hybrid, self-healing mineral concrete), flush-proud structural diagrids, subtle dark recessed mechanical refuge bands, deeply carved multi-storey sky forests (grounded planter plinths + 22–38 individual craggy varied-height tree crowns per terrace), open upper wind portals housing **28 deterministically animated spinning 3-blade wind turbines**, and **12 cantilevered octagonal docking vertiports**.
  - **26 multi-level sky bridges & elevated sky-parks (`185 m – 510 m`)** with arched Warren-truss structural undersides and dense continuous linear woodland canopies linking neighbouring towers into a three-dimensional city.
- `london2300/air_traffic.py`: Instanced, deterministically animated 2300 air traffic with Cycles 180° motion blur (zero neon; sunlit aerospace finishes + subtle aviation position lights):
  - **52 high-corridor flights** (eVTOL air taxis & twin-boom heavy cargo drones) cruising at `182 m – 415 m` along 9 organised paired directional lanes following Cheapside/Threadneedle/Bishopsgate, Moorgate N–S, Clerkenwell/Barbican, and upper diagonals (never swooping low over the heritage core).
  - **8 active vertiport docking / departure flights** executing decelerating approaches, vertical touchdowns, and departures on cantilevered tower ports.
  - **14 compact horticultural drones** patrolling and tending the nearest tower sky gardens and elevated sky-bridge parks.
- `london2300/landmarks/`: Clip-scoped detailed walking-distance landmarks grounded on exact OSM footprints:
  - Clip A: Bank of England, Royal Exchange (+ carved inscription, baked 11-figure allegorical draped Portland pediment relief, Wellington statue & War Memorial), Mansion House, No 1 Poultry, and Lutyens' Midland Bank + 1 Princes Street.
  - Clips B & C:
    - `st_mary_le_bow.py`: Wren's Grade I Cheapside church and 68.4 m Baroque steeple on OSM way `90244113` — clipped nave behind the tower, rusticated square tower with Wren's grounded Renaissance Cheapside doorway, mullioned oculus, cantilevered double-sided Bow Clock, paired Ionic belfry pilasters & dark recessed acoustic louvres, pierced balustrade & corner urns, 12-column circular Corinthian peristyle with scroll consoles, 12 Baroque S-scroll flying buttresses, 12-column upper tempietto, tapered octagonal stone obelisk spire, gilded orb, and sculpted gilded bronze Bow Dragon weathervane.
    - `st_pauls.py`: Wren's 111.3 m masterpiece on OSM way `369161987` (dome centred at `(-649.15, 49.04)`, E–W axis `+6.17°`) built for 20–60 m close-range inspection — stepped rusticated basement plinth with recessed crypt windows, horizontal channelled ashlar rustication across lower and upper walls, paired fluted Corinthian/Composite pilasters with Attic bases & multi-tier capitals, deeply recessed arched lower windows with continuous stepped curved archivolts, integral tapered keystones, mullion/transom grids, console-bracket sills & continuous attached carved Grinling Gibbons festoon swags, upper Baroque aedicules with alternating triangular & segmental pediments, modillion/dentil cornices, articulated diagonal crossing bastions, pierced roof balustrade & urns; semi-circular East Apse with radial pilasters, framed windows & lead half-dome; North & South Transepts with classical pediments & semi-circular 6-column domed Corinthian porticoes; monumental 111.3 m Dome (drum plinth, 32-column Corinthian peristyle colonnade alternating with Wren's 8 solid masonry niche piers, Stone Gallery balustrade, pilastered Attic drum, tall elliptical-pointed lead dome with 32 standing-seam ribs, gilded Golden Gallery, 16-column Baroque stone lantern, and gilded Ball & Cross); West Front two-storey paired Corinthian portico, grand pediment & twin Baroque West Towers; plus real-OSM St Paul's Churchyard lawns (`way/1216264602..605`, `327242732`), dressed kerbs, flower borders, bound-stone garden paths, heritage wrought-iron perimeter railings (`way/1373331437`) on a Portland dwarf wall with grand NE stone gate piers (`-566.4, 114.2`), and the St Paul's Cross monument (`node/1163955070`, fluted column & patinated bronze St Paul statue).
- `london2300/foliage.py`: Clip-scoped mature instanced urban forest (15–18 trees across 5 high-density botanical prototypes — centuries-old 17.5–19 m London planes, Italian stone pines, holm oaks, gnarled Mediterranean olives — in 12 dressed-stone rain gardens per clip, plus 94 instanced lavender/perennial sedge tufts along the St Paul's Churchyard lawn flower borders in Clip C).
- `london2300/street_furniture.py`: Clip-scoped translucent hypar shade sails (Poultry in Clip A; Cheapside east & west with a clear sky window over St Mary-le-Bow in Clip B; west Cheapside mouth in Clip C), catenary lighting, Bank station entrances (Clip A), benches (14 along the real OSM churchyard walks in Clip C), bollards, drinking fountains, litter bins, outdoor café bistro sets, drainage grates, inspection covers, bike stands, and puddles.
- `london2300/humans.py` & `london2300/crowd.py`: Adapted CC0 Quaternius Universal Base Characters dressed for a warm June morning, animated deterministically per frame with motion blur (Clips A & B: 16 walkers, 7 seated, 4 standing, 5 parked bikes, 3 moving bikes/cargo bikes, 3 delivery robots; Clip C: 20 walkers, 10 bench/café sitters, 10 lawn sitters on 4 picnic blankets using `pose_sitting_lawn`, 6 standing visitors, plus bikes and delivery robots along the outer north walk and New Change outside the railings).
- `london2300/camera.py`: Shared step-driven first-person head-cam biomechanical synthesis (`1.65 m` eye height, `24 mm` full-frame lens, `clip_end = 8500 m`, ~1.35–1.78 m/s walking pace, non-sinusoidal step bob + heel-strike jolts, half-frequency lateral sway, independent head turns with overshoot & idle drift, light EIS damping) with three continuous clip trajectories, each including an unhurried upward look at the vertical city:
  - Clip A (28 s): Bank junction (Bank of England -> Royal Exchange -> upward tilt at `t = 7.4..8.6 s`, `pitch 34°` across the 1.5 km Eastern Mountain Range, sky bridges & air traffic -> Mansion House) into Poultry (distant WNW supertall closing the vista).
  - Clip B (25 s): Cheapside east -> past St Mary-le-Bow (glancing up at the full Wren steeple & gilded dragon) -> upward look down the Cheapside canyon (`t = 19.0..20.8 s`, `pitch 27.5°`) above the shade sails at the Farringdon/Holborn-North supertalls, sky-park bridge & gliding air taxis -> west Cheapside.
  - Clip C (28 s): West end of Cheapside / New Change threshold (`-557.5, 118.2`) -> pause at the open NE gate threshold (`t = 7.8..9.8 s`, `yaw 38°..52°`, `pitch 29.5°`) sweeping across the low Paternoster/Cheapside roofs to take in the Northern & Eastern 1.5 km skyline, arched sky-park bridge & air corridors -> turn back into St Paul's Churchyard gardens along the curved garden path past sunlit lawns, trees, benches & St Paul's Cross, ending close (`-594.8, 104.7`, `d_dome = 78 m`) on an unhurried slow upward look (`pitch -> 35.8°`) at Wren's Dome in its clean protected corridor.
- `london2300/build.py`: Top-level `build_scene(..., clip="A"|"B"|"C")` assembling only what each clip sees plus the LOD-tiered vertical city and air traffic into a `SceneState`.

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

Or via `runpod_render.py`, which rents a pod, uploads the committed code and the asset cache, renders, copies the frames back and always deletes the pod (see its docstring; run it detached with `nohup`, as a long render outlives a tool's time limit):

```zsh
python3 runpod_render.py 0 840 --clip A --out frames/clipA --max-minutes 185 --gpus "<cheap GPU ids>"
```

Join the three clips with hard jump cuts into a 1080p H.264 master and a 720p phone copy in `renders/final/` (it refuses sequences with missing frames):

```zsh
./assemble.sh
```

## Performance and state of work

- **Completed (Chunks 1 – 6)**:
  - **Clip A (28 s, Bank junction -> Poultry)**: Approved; unchanged with zero regression.
  - **Clip B (25 s, Cheapside -> St Mary-le-Bow)**: Real OSM Cheapside corridor, St Mary-le-Bow Wren church & 68.4 m Baroque steeple (Corinthian peristyle, 12 scroll flying buttresses, obelisk spire, gilded dragon vane, projecting Bow Clock, grounded Renaissance doorway), 178 3D-detailed mid-rise 2300 Cheapside buildings (St Paul's Heights), shade sails (leaving a clear sky window over the steeple), mature trees & Bow Churchyard rain gardens, street furniture, and animated summer crowd/bikes/robots.
  - **Clip C (28 s, West Cheapside / New Change -> St Paul's Churchyard -> St Paul's Cathedral)**: Reworked climax walking through the real OSM NE Churchyard Gate piers and heritage wrought-iron railings (`way/1373331437`) along the curved churchyard garden path (`way/1372512678 -> way/126465543`) past real OSM lawns (`1216264602..605`), lavender flower borders, 18 mature trees, 14 benches, St Paul's Cross monument (`node/1163955070`), and a busy summer morning churchyard crowd (20 walkers, 10 bench/café sitters, 10 lawn sitters on 4 blankets, 6 standing visitors, plus bikes/robots outside the railings), growing from `d_dome = 115 m` down to `78 m` and ending on a slow upward look filling the upper frame with the 32-column Drum Colonnade, Ribbed Lead Dome, Golden Gallery, and Lantern. Close-range cathedral masonry features channelled ashlar rustication, continuous wall-embedded archivolts & integral tapered keystones, smooth attached carved festoon swags, alternating triangular/segmental Baroque pediments, modillion cornices, and weathered Portland chiaroscuro.
  - Clip-scoped scene construction (`build_scene(clip="A"|"B"|"C")`) keeps VRAM and per-frame ray-tracing cost at or below Clip A levels.
  - **Round 1 (Vertical City & Air Traffic, 2026-12-10)**:
    - Replaced the old 4 boxy eastern towers with the 51-tower (610 m – 1,490 m) 2300 Vertical City mountain range (`vertical_city.py`), 26 multi-level sky bridges & elevated woodland parks (185 – 510 m), 28 spinning wind-portal turbines, and 12 cantilevered vertiports outside St Paul's protected view corridors across all three clips.
    - Added 74 instanced, motion-blurred 2300 aircraft (`air_traffic.py`): 52 high-corridor eVTOL air taxis & heavy cargo drones across 9 organised sky lanes (182 – 415 m), 8 active vertiport docking/departure flights, and 14 compact horticultural drones tending tower sky gardens & sky-bridge parks.
    - Upgraded `lighting.py` to Beer-Lambert exponential aerial perspective haze across `55 m – 3,855 m` (inscatter blended 32% with sky `Environment`), extended camera `clip_end = 8500 m`, added upward look-ups at the vertical city to all three clips' gaze schedules (`camera.py`), and recalibrated deterministic AE curves (`postprocess.py`) against the measured preview passes.
  - **Round 2 (Look-Dev Foundation — Backlog §§1, 4, 5, 6, 2026-12-10)**:
    - **Lighting & aerial perspective** (`lighting.py`, `postprocess.py`): Replaced the weak sun + lifted ambient fill with a single unified bright June London blue sky dome + crisp `0.62°` warm `5300 K` sun (`4.6–8.0:1` linear sun-to-shade contrast, cool blue sky-lit shadows), lowered the black-point floor (`+0.0008`), and switched Compositor haze to clear-morning Rayleigh blue (`k = 1.30`, `depth = 4500 m`) so distant supertalls retain material contrast and never wash out to flat white.
    - **Stone, brick, metal & working buildings** (`materials.py`, `buildings.py`, `landmarks/royal_exchange.py`, `landmarks/st_pauls.py`): Added geometry-driven weathering (AO + `Normal.Z` rain-wash vs black under-cornice soot, projection runoff streaks, low damp green algae, macro roughness modulation), Cycles Bevel edge rounding + chipped arrises, kiln-varied brickwork, mottled matte verdigris bronze + copper-runoff stained stone pedestals (Wellington & St Paul's Cross), St Paul's matte chalky weathered lead dome, and exterior working-building fixtures (downpipes, hoppers, vents, plaques, conduit, blinds, ajar casements).
    - **Glass & photographed supertall facades** (`materials.py`, `vertical_city.py`, `landmarks/st_mary_le_bow.py`, `landmarks/st_pauls.py`): Rebuilt architectural glazing with physical Fresnel sky/street reflections, per-pane tilt variation, dark recessed daylight interiors (blind-free `cathedral_glass` for St Paul's and Bow Church), and upgraded supertall facades/cantilevered sunlit sky gardens so towers read as real reflective glass/PV, travertine, bronze, and timber structures at every distance.
    - **Ground & 3D kerbs** (`materials.py`, `streets.py`): Added organic variegated granite setts + York-stone cracks/gum/anti-moiré, morphologically smoothed carriageway boundaries, and segmented 3D granite kerbs + recessed drainage channels + gully grates.
    - **Zero new external assets** were required.
- **Measured local render performance (Apple M2 Pro Metal, post Round 2)**:
  - Scene build + vertical city + air traffic + tree prototypes + character rig load/bake: ~40–60 s once per process.
  - **1920×1080 @ 96 samples (Clip A benchmark)**: `186.3 s` first frame (`royal_exchange`, incl. BVH build + shader compile) + `0.63 s` post; **`105.0 s` steady-state + `0.55 s` post** on `eastern_skyline_lookup` (~55% higher than Round 1's `67.5 s`, primarily from `ShaderNodeBevel` on masonry/kerb/bronze shaders; projects to ~11–13 s/frame on Runpod RTX PRO 4000/4500 OptiX).
  - **1440×810 @ 48 samples stills**: Clip A `33.6 – 70.6 s/frame` (`55.6 s` on `royal_exchange` after `bev.samples=2` / `ao.samples=4`), Clip B `29.4 – 61.7 s/frame`, Clip C `38.5 – 57.5 s/frame` (+ `0.31 – 0.37 s` post).
  - **576×324 @ 6 samples previews (Round 1 baseline)**: Clip A (`280` frames) `476.4 s` (`~1.70 s/frame`), Clip B (`250` frames) `354.1 s` (`~1.42 s/frame`), Clip C (`280` frames) `443.6 s` (`~1.58 s/frame`).
- **Runpod (1920x1080, 96 samples, OptiX)**: about 8-9 s render + 1.4-1.8 s post a frame on an RTX PRO 4000 or 4500 Blackwell, plus about 10 minutes of setup per pod (installing bpy, an 8-minute CPU scene build, and a 2-minute OptiX kernel compile on the first frame). An L40S was no faster, as much of each frame is CPU-side scene syncing, so the cheaper GPUs give the best value. `use_persistent_data` (on by default) cuts that syncing.
- **Previous full render (2026-12-10, pre-Round 1)**: all three clips rendered at full quality and assembled into `renders/final/london-2300.mp4` (81 s, 2,430 frames). Runpod cost about $5.40 in total, of which about $1.00 went on failed pod starts while the render script was being made reliable. Clip A frames 283-288 were re-rendered after fixing a camera motion-blur bug (Euler keys flipping between equivalent solutions).

