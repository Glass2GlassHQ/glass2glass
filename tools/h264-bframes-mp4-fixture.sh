#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/h264_128x96_bframes.mp4, 30 pictures with B-frames
# in a size that every hardware decoder takes.
set -euo pipefail
cd "$(dirname "$0")/.."

ffmpeg -v error -y -f lavfi -i testsrc2=s=128x96:r=25 -frames:v 30 -pix_fmt yuv420p \
    -c:v libx264 -x264-params keyint=15:bframes=2 -crf 40 -use_editlist 0 \
    g2g-plugins/tests/fixtures/h264_128x96_bframes.mp4
