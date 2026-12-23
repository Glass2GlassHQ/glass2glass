#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/h264_96x64_mbaff_bottom_first.h264, bottom field
# first frames that x264 codes with macroblock-adaptive field coding.
set -euo pipefail
cd "$(dirname "$0")/.."

ffmpeg -v error -y -f lavfi -i testsrc2=s=96x64:r=50 -vf interlace=scan=bff -frames:v 4 \
    -pix_fmt yuv420p -c:v libx264 -flags +ildct+ilme -x264-params bff=1:bframes=0 -qp 30 \
    -bsf:v 'filter_units=remove_types=6' \
    g2g-plugins/tests/fixtures/h264_96x64_mbaff_bottom_first.h264
