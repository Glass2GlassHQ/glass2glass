#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the image sequence fixtures in g2g-plugins/tests/fixtures/image_sequence from ffmpeg.
#
# Each format has three 32x16 frames of one colour each, in the pixel format film scans and
# renders use, and frame_<n>.<format>.rgb beside each is ffmpeg's own decode of it to rgb24,
# the pixels a DCP build reads from that frame.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures/image_sequence"
colours=(0xc02040 0x20c040 0x4020c0)

frames() {
    local format=$1 pixel_format=$2
    for n in 0 1 2; do
        local file="$fixtures/frame_$n.$format"
        ffmpeg -v error -y -f lavfi -i "color=c=${colours[$n]}:size=32x16" -frames:v 1 \
            -pix_fmt "$pixel_format" "$file"
        ffmpeg -v error -y -i "$file" -pix_fmt rgb24 -f rawvideo "$file.rgb"
    done
}

mkdir -p "$fixtures"
frames dpx gbrp10le
frames tif rgb48le
frames exr gbrpf32le
frames bmp bgr24
