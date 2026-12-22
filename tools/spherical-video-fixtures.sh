#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the g2g-plugins/tests/fixtures/*_gpac.mp4 spherical video fixtures:
# one 64x32 H.264 frame that GPAC muxes with st3d and sv3d boxes. Needs ffmpeg
# with libx264 and gpac on PATH. ffmpeg then copies each one into the matching
# *_ffmpeg.mkv, with the Matroska StereoMode and Projection elements.
#
# GPAC's InitialPose is yaw, pitch and roll in 16.16 degrees, and EQRClamp is the
# top, bottom, left and right bounds in 0.32 fixed point.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

ffmpeg -v error -y -f lavfi -i testsrc=size=64x32:rate=10 -frames:v 1 -c:v libx264 \
    -bsf:v filter_units=remove_types=6 "$work/frame.mp4"
gpac -i "$work/frame.mp4:#Projection=2:#Stereo=1:#InitialPose=5898240x-1310720x65536:#EQRClamp=1073741824x536870912x268435456x134217728" \
    -o "$fixtures/equirectangular_top_bottom_gpac.mp4"
gpac -i "$work/frame.mp4:#Projection=1:#Stereo=2:#CMPad=4" -o "$fixtures/cubemap_left_right_gpac.mp4"

for name in equirectangular_top_bottom cubemap_left_right; do
    ffmpeg -v error -y -fflags +bitexact -i "$fixtures/${name}_gpac.mp4" -c copy \
        -flags +bitexact -map_metadata -1 "$fixtures/${name}_ffmpeg.mkv"
done
