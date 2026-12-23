#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/p010_32x28.raw, a BT.709 picture with
# every 10-bit luma code from black up and a slow chroma ramp, and
# p010_32x28_rgba.raw, ffmpeg's conversion of it.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
source="$fixtures/p010_32x28.raw"

python3 -I - "$source" <<'PY'
import struct
import sys

WIDTH, HEIGHT = 32, 28
BLACK, NEUTRAL = 64, 512
luma = [BLACK + index for index in range(WIDTH * HEIGHT)]
chroma = [
    code
    for row in range(HEIGHT // 2)
    for column in range(WIDTH // 2)
    for code in (NEUTRAL + 8 * (row - 7), NEUTRAL + 8 * (column - 8))
]
codes = luma + chroma
with open(sys.argv[1], "wb") as output:
    output.write(struct.pack(f"<{len(codes)}H", *(code << 6 for code in codes)))
PY

ffmpeg -v error -y -f rawvideo -pix_fmt p010le -video_size 32x28 -i "$source" \
    -vf "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:sws_flags=neighbor+accurate_rnd+full_chroma_int+full_chroma_inp:sws_dither=none" \
    -pix_fmt rgba -f rawvideo "$fixtures/p010_32x28_rgba.raw"
