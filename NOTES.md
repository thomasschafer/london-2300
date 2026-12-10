# London 2300: notes

Handover document covering project structure, how to run local and remote renders, CC0 asset sources, measured timings, and current progress.

## Repository layout

- `render.py`: CLI entry point for stills (`--presets`, `--extras`, or custom timestamps), low-res local preview clips, and headless frame ranges (supports Runpod NVIDIA OptiX/CUDA and multi-worker splitting).
- `london2300/config.py`: Project constants (`FPS = 30`, `1920x1080`, `CLIP_DURATION = 28.0 s`, local AEQD origin at Bank junction `51.51334, -0.08895`, June morning sun parameters `elevation 46°`, `azimuth 136°` SE).
- `london2300/geo.py`: Fetches real OpenStreetMap footprints, streets, monuments, and Bank station entrances via tiled OSM v0.6 `/api/0.6/map.json` (with Overpass fallback), caches to `assets/osm/bank_junction_osm.json`, projects to local metres (`+X` East, `+Y` North, `+Z` Up), and filters underground station/tunnel geometry.
- `london2300/scene_utils.py`: Blender Cycles setup, GPU auto-detection (`OPTIX > CUDA > METAL > CPU`), AgX colour management, 180-degree shutter motion blur, Mist/Depth pass setup, hole-aware `bmesh` polygon extrusion, fluted Corinthian column generator (20 flutes, entasis, Attic base, two-tier acanthus capital, corner volutes, moulded abacus), dentilled classical entablature, recessed pediment, and UV-mapped architectural quad helpers.
- `london2300/materials.py`: Downloads CC0 Poly Haven PBR textures & HDRI on first use into `assets/polyhaven/`, generates engraved inscription & clock-dial textures via Pillow into `assets/generated/`, and layers London weathering (AO crevice soot, vertical rain streaks, rain-bleached faces, base-of-wall splash grime, occasional visibly newer replaced Portland stone blocks, and multi-scale paving wear/staining).
- `london2300/lighting.py`: CC0 partly-cloudy sky HDRI (`kloofendal_48d_partly_cloudy_puresky`, auto-aligned to SE `136°` sun azimuth with elevated diffuse sky bounce for shaded facades) paired with a matched warm June morning Cycles `SUN` lamp (`1.35°` soft disc) plus zero-overhead Compositor aerial perspective Mist haze (preserving real HDRI sky clouds via Depth mask) and subtle optical `Fog Glow`.
- `london2300/streets.py`: Kerbless level shared-space streets from real OSM highways (worn high-albedo York-stone slabs, narrowed granite-sett carriageway ribbons, dark drainage channels, and a modest placeholder channel for the daylit Walbrook near Mansion House).
- `london2300/buildings.py`: 82 full-3D detailed nearby 2300 context buildings (deep 0.50 m window reveals, projecting stone/terracotta/brick piers, spandrels, external engineered-timber shading fins, active ground-floor shopfronts with sloped awnings, projecting upper balconies with foliage planters, varied stepped/green/mansard/solar-tile rooflines, and surviving heritage blocks), 463 lightweight distant blocks, and 4 slender, tapered 275–415 m 2300 eastern super-tall towers with exposed 3D structural diagrid lattices and recessed sky gardens (replacing bulky 2020s eastern glass skyscrapers).
- `london2300/landmarks/`: Detailed walking-distance landmarks grounded on exact OSM footprints:
  - `bank_of_england.py`: Soane's windowless Portland-stone curtain wall with coupled fluted Corinthian columns on grounded rusticated pedestals, recessed blind aedicules with keystones, continuous dentilled entablature, SW & NW Tivoli corners, and Baker's elevated 1920s–30s upper block with 6-column fluted portico, sculpted pediment relief, mullioned windows, and paired columned copper cupolas.
  - `royal_exchange.py`: 8-column fluted Corinthian west portico (+ 4 inner return columns), coffered ceiling, grand granite steps, dentilled entablature carrying the carved UV-mapped frieze inscription `"THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"`, sculpted multi-figure allegorical pediment relief, east clock tower with UV dial & copper cupola, plus sculpted Duke of Wellington equestrian statue and London Troops War Memorial (excludes OSM's adjacent `way/367646971` portico roof).
  - `mansion_house.py`: High rusticated podium with three front basement arches, twin sweeping balustraded staircases with turned stone balusters & heavy die-piers, 6-column fluted Palladian portico, dentilled entablature, pediment relief, and mullioned Palladian wing/flank windows.
  - `no1_poultry.py`: Weathered banded pink/yellow sandstone wedge, recessed prow loggia, cantilevered lookout balcony with iron railings, cylindrical clock tower with crisp 10:30 AM Roman-numeral clock dial, deep mullioned side windows, ground-floor shopfront arcade, and rooftop terrace garden.
  - `midland_bank.py`: Sir Edwin Lutyens' 1924–39 Midland Bank (`27 Poultry` / "The Ned", `way/159646583`) and adjacent Sir Edwin Cooper's `1 Princes Street` (`way/143412657`) along the north side of Mansion House Street & Poultry — rusticated channelled ground-floor arches with bronze grilles, giant engaged fluted Corinthian columns, classical architraved windows, muted fabric awnings, stepped setback attics, and Lutyens' twin copper-domed corner cupolas.
- `london2300/camera.py`: 28-second first-person walking trajectory (`1.65 m` eye height, `24 mm` full-frame lens, `1.35–1.40 m/s` steady pace, non-sinusoidal step bob with heel-strike jolts, half-frequency lateral sway, coupled roll/pitch, slowed 140° turn from Royal Exchange to Mansion House over ~3.3 s, slight overshoot + idle drift, light EIS damping, and `f-1, f, f+1` motion-blur keyframing).
- `london2300/build.py`: Top-level `build_scene(...)` assembling all modules into a `SceneState`.

## How to run

Always wrap local Mac GPU renders in `~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh` so only one Metal render runs at a time.

### Local stills

Render the 4 trajectory presets + 2 architectural close-ups (`midland_bank_poultry`, `royal_exchange_detail`) into `renders/`:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still --presets --extras --samples 48 --scale 75
```

Render specific timestamps (seconds) or named views:

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py still bank_of_england royal_exchange 15.0 --samples 64 --scale 100
```

### Local low-res preview clip

Renders every 2nd frame (15 fps rendered, encoded to 30 fps H.264 MP4):

```zsh
~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh \
  .venv/bin/python render.py preview --step 2 --samples 8 --scale 32 --out renders/preview_chunk2.mp4
```

### Headless remote NVIDIA GPU frame range (Runpod / Linux)

Downloads OSM data and CC0 Poly Haven assets automatically on first run (takes ~15 s total) and auto-detects `OPTIX > CUDA > METAL > CPU`:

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
- **Poly Haven HDRI** (CC0, https://polyhaven.com):
  - `kloofendal_48d_partly_cloudy_puresky` (2k `.hdr`): partly-cloudy warm morning sky dome & bounce light.
- **Poly Haven PBR textures** (CC0, https://polyhaven.com, 1k `Diffuse`/`Rough`/`nor_gl`):
  - `concrete_wall_006`: fine stone micro-grain/normal base for dressed London Portland limestone, columns, and No 1 Poultry stonework.
  - `stone_tiles_02`: York-stone pedestrian paving base (layered with procedural wear, damp staining, and edge AO).
  - `cobblestone_floor_04`: shared-space granite setts base (layered with wear and staining).
  - `brick_wall_001`: 2300 reclaimed brick infill facades.
  - `clay_plaster`: 2300 terracotta infill facades.
  - `white_sandstone_blocks_02`: warm limestone 2300 infill facades.
  - `sandstone_blocks_04`: warm sandstone 2300 infill facades.
  - `brown_planks_03`: engineered timber shading fins and cladding.
  - `roof_slates_02`: heritage slate/mansard roofs.
- **Generated textures** (Pillow, cached in `assets/generated/`):
  - `royal_exchange_frieze_col.png` & `royal_exchange_frieze_bump.png` (carved `"THE EARTH IS THE LORD'S AND THE FULLNESS THEREOF"` frieze).
  - `no1_poultry_clock.png` & `royal_exchange_clock.png` (10:30 AM architectural clock dials).

## Performance and state of work

- **Completed (Chunk 1 + Chunk 2)**:
  - Real OSM Bank junction + Poultry geography, 82 3D-detailed 2300 context buildings, 463 distant blocks, and 4 slender tapered eastern 2300 super-tall lattice towers with recessed sky gardens.
  - Walking-distance detailed landmarks: Bank of England, Royal Exchange (+ carved inscription, pediment sculpture, Wellington statue & War Memorial), Mansion House (rusticated basement arches & balustraded twin stairs), No 1 Poultry (UV clock & mullioned bays), and Lutyens' Midland Bank + 1 Princes Street.
  - Real CC0 Poly Haven PBR textures + procedural London Portland weathering (AO crevice soot, vertical rain streaks, base splash grime, subtle replacement stone blocks, and worn/stained paving).
  - Partly-cloudy June morning HDRI + matched SE sun + distance-based Compositor aerial perspective haze preserving real clouds.
  - 28-second head-cam walk with slowed 140° turn from Royal Exchange to Mansion House.
- **Measured local render performance (M2 Pro Metal)**:
  - Scene build + BVH + first-frame compile: ~23 s once per process.
  - 1440×810 @ 48 samples (stills): **17.9 – 20.7 s/frame**.
  - 614×345 @ 8 samples (preview): ~2.2 s/frame.
  - Expected Runpod RTX 4090 / L40S OptiX at 1920×1080 @ 96 samples: **~4 – 7 s/frame** (within the <10 s/frame budget; VRAM well under 6 GB).
- **Next chunks to build**:
  - **Chunk 3 (2300 streets & climate adaptation)**: Large London plane & Mediterranean trees (holm oak, stone pine, olive) in planting beds and rain gardens, tensioned shade sails strung across Poultry/Cheapside, running water & footbridges in the daylit Walbrook rill, Bank station stairwell entrances, benches, bollards, drinking fountains, catenary street lighting, and outdoor café seating.
  - **Chunk 4 (Living streets)**: Realistic walking/seated crowd dressed for summer heat, bicycles, cargo bikes, and low autonomous delivery robots.
  - **Chunk 5 (Camera realism & final polish)**: Mild 24 mm barrel distortion, subtle edge chromatic aberration & vignette, lagging auto-exposure between shade and bright sky, fine sensor grain, and extension down Poultry/Cheapside toward St Mary-le-Bow & St Paul's.
