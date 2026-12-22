#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/h265_320x192_tiles_2x2.hevc, a
# motion-constrained tiled H.265 stream from ffmpeg's libkvazaar encoder.
# The 2x2 grid is non-uniform: columns 192 and 128 samples wide, rows 128 and
# 64 high, where uniform spacing gives 128 and 192 by 64 and 128. One slice per
# tile. ffmpeg splits -kvazaar-params on commas, so a grid needing a list of
# split points cannot be passed.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"

ffmpeg -hide_banner -loglevel error -y \
    -f lavfi -i testsrc2=size=320x192:rate=25 -frames:v 10 -pix_fmt yuv420p \
    -c:v libkvazaar \
    -kvazaar-params "preset=ultrafast,gop=0,tiles-width-split=192,tiles-height-split=128,slices=tiles,mv-constraint=frametilemargin,period=5,qp=40" \
    "$fixtures/h265_320x192_tiles_2x2.hevc"
