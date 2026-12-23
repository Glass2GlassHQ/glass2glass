#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/h264_80x48_corner_crops.h264, a 96x64
# stream with B-frames whose 80x48 crop moves at each keyframe, and ffmpeg's
# checksum of every picture of it and of h264_304x180_crop.h264.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
crops="$fixtures/h264_80x48_corner_crops.h264"

: >"$crops"
index=0
for crop in \
    crop_left=10:crop_right=6:crop_top=4:crop_bottom=12 \
    crop_left=2:crop_right=14:crop_top=12:crop_bottom=4 \
    crop_left=0:crop_right=16:crop_top=0:crop_bottom=16; do
    ffmpeg -v error -f lavfi -i "testsrc2=size=96x64:rate=25" -vf "select=gte(n\,$index)" \
        -frames:v 5 -pix_fmt yuv420p -c:v libx264 -preset veryslow -crf 30 -bf 2 \
        -bsf:v "h264_metadata=$crop,filter_units=remove_types=6" -f h264 - >>"$crops"
    index=$((index + 5))
done

for file in "$crops" "$fixtures/h264_304x180_crop.h264"; do
    # without this flag ffmpeg moves the crop to an aligned column
    ffmpeg -v error -y -flags unaligned -i "$file" -fps_mode passthrough -pix_fmt yuv420p \
        -f framemd5 "$file.framemd5"
done
