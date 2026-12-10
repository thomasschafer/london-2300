# Working in this repo

This repo builds the video described in `DESIGN.md`: read that first, it's the brief. You're the implementer;
another agent directs the work, reviews your stills and clips, and runs the final renders. Technical choices
(code structure, modelling approach, materials, how the crowd or camera is built) are yours.

## Environment

- macOS on an M2 Pro with 16 GB RAM. Blender is used as a Python module: run scripts with `.venv/bin/python`
  (Python 3.11 with bpy 5.0.1, numpy, scipy, pillow, shapely, pyproj and requests). Add packages with
  `uv pip install --python .venv/bin/python <pkg>`. There's no Blender GUI, so check your work by rendering.
- ffmpeg is installed.
- Network access is available, for things like OpenStreetMap data and CC0 assets (Poly Haven textures, HDRIs and
  models). Download assets into `assets/` (gitignored), and make the code fetch them on first use, because the same
  code must also run on a fresh Linux GPU machine.
- Only use assets that are CC0 or otherwise free to use, and record each source in `NOTES.md`.
- `~/Development/Personal/alignmentexplained/pipeline3d/` is an earlier Blender project by the same team, and you can
  read it and copy from it freely; never modify it. Its `scene.py` (GPU device setup), its Poly Haven download
  helpers, `humans.py` and `people.py` (crowds), and `runpod_render.py` may save you time.

## Rendering and cost

- Render locally with Cycles on the Mac's GPU (Metal), but only for stills and small, low-sample previews: a
  full-quality 1080p frame takes 10-20 s or more here.
- Only one local GPU render may run at a time, across every agent: wrap each render command in
  `~/Development/Personal/alignmentexplained/pipeline3d/gpu_queue.sh <command>`.
- Full-quality frames are rendered on a rented NVIDIA GPU (Runpod, Linux, OptiX), driven by the directing agent.
  Make sure the render entry point can render any frame range headless, chooses OptiX/CUDA when it finds them, and
  doesn't depend on anything outside this repo except what it downloads. Never create Runpod pods yourself.
- Keep the scene renderable within an NVIDIA GPU's memory (assume 24-48 GB) and at a reasonable cost per frame:
  aim for under about 10 s a frame on a modern NVIDIA GPU at final quality. If something precious costs more,
  say so.

## How to work

- Write stills and previews under `renders/` (gitignored) and list the paths of the ones to review in your final
  message.
- Don't commit: the directing agent reviews and commits.
- Keep `NOTES.md` up to date: how to run things, asset sources, and the state of the work. It's the handover
  document, so a fresh agent should be able to pick up from it.
- If a shell command is refused, stop immediately and say which command it was, rather than trying alternatives.
- End each turn with a short report: what you built, what you'd improve next, any concerns, and the render paths.
