#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the one-frame H.264 fixtures in 4:4:4 and monochrome.
set -euo pipefail
cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"

encode() {
    ffmpeg -v error -y -f lavfi -i testsrc2=s=128x96:r=25 -frames:v 1 \
        -pix_fmt "$1" -c:v libx264 -crf 40 -bsf:v 'filter_units=remove_types=6' "$2"
}
encode yuv444p h264_128x96_high_444.h264
encode gray h264_128x96_monochrome.h264
