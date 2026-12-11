#!/bin/zsh
# Review copy of the soundtrack: the three low-res preview clips joined without re-encoding the video (concat
# demuxer, -c:v copy; they must share codec parameters, which this checks), with audio/london-2300.wav muxed in as
# AAC 48 kHz stereo, as video_post.py would.
#   tools/sound_review.sh [previews-dir] [out.mp4]   (defaults: renders/r9c_previews, renders/sound_review.mp4)
set -euo pipefail
cd "${0:A:h}/.."
dir=${1:-renders/r9c_previews}
out=${2:-renders/sound_review.mp4}
wav=audio/london-2300.wav
[[ -f $wav ]] || .venv/bin/python -m london2300.soundtrack

params=()
for c in A B C; do
  params+=("$(ffprobe -v error -select_streams v -show_entries stream=codec_name,profile,level,width,height,pix_fmt,r_frame_rate,time_base,color_space -of csv=p=0 $dir/preview_clip$c.mp4)")
done
if [[ ${params[1]} != ${params[2]} || ${params[1]} != ${params[3]} ]]; then
  print -l "The previews' video parameters differ, so they can't be joined without re-encoding:" $params >&2
  exit 1
fi

list=$(mktemp)
trap 'rm -f $list' EXIT
for c in A B C; do print "file '$PWD/$dir/preview_clip$c.mp4'" >> $list; done
ffmpeg -y -v error -f concat -safe 0 -i $list -i $wav -map 0:v:0 -map 1:a:0 -c:v copy \
  -c:a aac -b:a 192k -ar 48000 -ac 2 -shortest -movflags +faststart $out
ffprobe -v error -show_entries stream=codec_type,codec_name,nb_frames,duration -of compact $out
