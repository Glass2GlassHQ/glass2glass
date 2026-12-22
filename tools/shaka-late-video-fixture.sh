#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# An HLS master playlist from Shaka Packager whose video starts 200 ms after its separate
# audio, in fMP4 whose edit lists skip the video's reorder delay and the audio's priming.
set -euo pipefail

packager="${SHAKA_PACKAGER:-$HOME/opt/shaka-packager/packager-linux-x64}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$root/g2g-plugins/tests/fixtures/shaka_late_video"
source="$(mktemp --suffix=.mp4)"
trap 'rm -f "$source"' EXIT

ffmpeg -v error -y -itsoffset 0.2 -f lavfi -i testsrc=d=1:s=160x120:r=25 \
    -f lavfi -i sine=440:d=1:r=48000 -map 0:v -map 1:a \
    -c:v libx264 -pix_fmt yuv420p -g 25 -bf 2 -c:a aac "$source"

rm -rf "$out"
mkdir -p "$out"
cd "$out"
"$packager" \
    "in=$source,stream=video,init_segment=video_init.mp4,segment_template=video_\$Number\$.m4s,playlist_name=video.m3u8" \
    "in=$source,stream=audio,init_segment=audio_init.mp4,segment_template=audio_\$Number\$.m4s,playlist_name=audio.m3u8,hls_group_id=audio,hls_name=audio" \
    --segment_duration 4 --hls_master_playlist_output master.m3u8
