#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/h264_320x240_intra_refresh.h264, one IDR and
# then recovery points whose picture is refreshed a macroblock column at a time.
set -euo pipefail
cd "$(dirname "$0")/.."

ffmpeg -v error -y -f lavfi -i testsrc2=s=320x240:r=30 -frames:v 45 -pix_fmt yuv420p \
    -c:v libx264 -x264-params intra-refresh=1:keyint=15:bframes=2:b-pyramid=0 -crf 40 \
    g2g-plugins/tests/fixtures/h264_320x240_intra_refresh.h264
