#!/bin/zsh
# Join the rendered clips into the final video: hard jump cuts between clips, as when the wearer stops and restarts
# recording. Runs the whole-sequence head-cam finishing pass (motion-aware temporal NR, rare capture glitches,
# and a 12 Mbps GOP-30 device codec pass), then writes a 720p copy for phones.
#   ./assemble.sh [out-name]          (default: london-2300)
# Expects full frame sequences in frames/clipA, frames/clipB and frames/clipC (from runpod_render.py).
set -euo pipefail
cd "${0:A:h}"
name=${1:-london-2300}
mkdir -p renders/final

# Whole-sequence temporal NR + rare capture glitches + device codec pass (12 Mbps, GOP 30)
.venv/bin/python -m london2300.video_post \
  --clips A:frames/clipA B:frames/clipB C:frames/clipC \
  --out "renders/final/$name.mp4" \
  --bitrate 12.0 \
  --gop 30 \
  --codec h264 \
  --temporal-nr 0.28

# Phone-friendly 720p copy derived from the finished master
ffmpeg -v error -y -i "renders/final/$name.mp4" -vf scale=-2:720 \
  -c:v libx264 -preset medium -b:v 6.0M -maxrate 7.8M -bufsize 9.0M -g 30 -keyint_min 30 \
  -pix_fmt yuv420p -movflags +faststart "renders/final/$name-720p.mp4"

ls -la renders/final/$name*.mp4
