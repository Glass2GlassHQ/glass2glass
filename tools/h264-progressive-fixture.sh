#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/h264_96x64_progressive.h264 and ffmpeg's
# checksum of every picture. Its size and reference count are those of
# h264_96x64_field_pictures.h264, so a stream can go from one to the other.
set -euo pipefail

file="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures/h264_96x64_progressive.h264"
ffmpeg -v error -y -f lavfi -i "testsrc2=size=96x64:rate=25" -frames:v 5 -pix_fmt yuv420p \
    -c:v libx264 -preset veryslow -crf 30 -refs 4 -bf 0 -bsf:v filter_units=remove_types=6 \
    -f h264 "$file"
ffmpeg -v error -y -i "$file" -fps_mode passthrough -f framemd5 "$file.framemd5"
