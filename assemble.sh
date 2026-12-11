#!/bin/zsh
# Join the rendered clips into the final video: hard jump cuts between clips, as when the wearer stops and restarts
# recording. One whole-sequence pass (london2300/video_post.py) runs the temporal NR and encodes once, as the
# device's hardware encoder would: H.264 CBR 16 Mbps, GOP 30, no B-frames, BT.709. The 720p phone copy is encoded
# from the same frames in the same pass.
#   ./assemble.sh [out-name]          (default: london-2300)
# Expects full frame sequences in frames/clipA, frames/clipB and frames/clipC (from runpod_render.py).
#
# Soundtrack: audio/<out-name>.wav is muxed into both files as AAC 48 kHz stereo in the same pass. For the default
# name it is (re)generated from the scene by london2300/soundtrack.py if it is missing; for any other name it must
# already exist, or the files have no audio track.
set -euo pipefail
cd "${0:A:h}"
name=${1:-london-2300}
mkdir -p renders/final

audio_args=()
if [[ $name == london-2300 && ! -f audio/$name.wav ]]; then
  .venv/bin/python -m london2300.soundtrack --out audio/$name.wav
fi
if [[ -f audio/$name.wav ]]; then
  audio_args=(--audio "audio/$name.wav")
else
  echo "No soundtrack at audio/$name.wav: writing video without audio" >&2
fi

.venv/bin/python -m london2300.video_post \
  --clips A:frames/clipA B:frames/clipB C:frames/clipC \
  --out "renders/final/$name.mp4" \
  --phone-out "renders/final/$name-720p.mp4" \
  --bitrate 16.0 \
  --gop 30 \
  --temporal-nr 0.28 \
  "${audio_args[@]}"

ls -la renders/final/$name*.mp4
