#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0
# Regenerate g2g-plugins/tests/fixtures/silent_text* with ffmpeg and GPAC, two cues 23 seconds apart over 30 seconds of 5 fps video.
set -euo pipefail
cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"
printf '1\n00:00:01,000 --> 00:00:02,000\nFIRST\n\n2\n00:00:25,000 --> 00:00:26,000\nSECOND\n' > silent_text.srt
encode() {
    ffmpeg -v error -y -f lavfi -i color=black:s=64x48:r=5:d=30 -i silent_text.srt -map 0:v -map 1:s \
        -c:v libx264 -g 10 -fflags +bitexact -flags:v +bitexact "$@"
}
encode -c:s srt silent_text.mkv
encode -c:s mov_text -movflags +faststart silent_text.mp4
# ffmpeg gives a cue in a fragment a duration up to the next cue
MP4Box -frag 2000 silent_text.mp4 -out silent_text_fragmented.mp4
