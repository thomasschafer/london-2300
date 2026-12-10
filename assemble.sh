#!/bin/zsh
# Join the rendered clips into the final video: hard jump cuts between clips, as when the wearer stops and restarts
# recording. Writes a 1080p H.264 master and a 720p copy for phones.
#   ./assemble.sh [out-name]          (default: london-2300)
# Expects full frame sequences in frames/clipA, frames/clipB and frames/clipC (from runpod_render.py).
set -euo pipefail
cd "${0:A:h}"
name=${1:-london-2300}
mkdir -p renders/final
inputs=() filters=""
i=0
for clip in A B C; do
  dir=frames/clip$clip
  n=$(ls $dir/*.png 2>/dev/null | wc -l | tr -d ' ')
  [ "$n" -gt 0 ] || { echo "no frames in $dir" >&2; exit 1; }
  first=$(ls $dir/*.png | head -1 | xargs basename .png)
  last=$(ls $dir/*.png | tail -1 | xargs basename .png)
  if [ $(( 10#$last - 10#$first + 1 )) -ne "$n" ]; then
    echo "$dir has gaps: $n frames from $first to $last" >&2; exit 1
  fi
  inputs+=(-framerate 30 -start_number $((10#$first)) -i "$dir/%05d.png")
  filters+="[$i:v]"
  i=$((i + 1))
done
filters+="concat=n=$i:v=1[v]"
ffmpeg -v error -y "${inputs[@]}" -filter_complex "$filters" -map "[v]" \
  -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -movflags +faststart "renders/final/$name.mp4"
ffmpeg -v error -y -i "renders/final/$name.mp4" -vf scale=-2:720 \
  -c:v libx264 -preset slow -crf 23 -pix_fmt yuv420p -movflags +faststart "renders/final/$name-720p.mp4"
ls -la renders/final/$name*.mp4
