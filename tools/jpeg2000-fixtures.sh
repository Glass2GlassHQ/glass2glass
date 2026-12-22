#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the JPEG 2000 fixtures in g2g-plugins/tests/fixtures from ffmpeg, opj_compress and python3.
#
# Each jpeg2000_<name>.j2k or .jp2 is one testsrc2 picture, and <file>.raw beside it is
# ffmpeg's decode of it. jpeg2000_cinema.j2k.raw is that decode converted from X'Y'Z' to
# 10-bit G, B, R planes with the sRGB transfer.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
picture="testsrc2=size=64x48:rate=24:duration=0.04"

decode() {
    local file=$1 pixel_format=$2
    shift 2
    ffmpeg -v error -y "$@" -i "$file" -pix_fmt "$pixel_format" -f rawvideo -
}

reversible() {
    local file="$fixtures/jpeg2000_$1" pixel_format=$2
    shift 2
    ffmpeg -v error -y -f lavfi -i "$picture" -frames:v 1 "$@" -pix_fmt "$pixel_format" \
        -c:v jpeg2000 -pred dwt53 -format "${file##*.}" -f image2 "$file"
    decode "$file" "$pixel_format" > "$file.raw"
}

# 65x49 needs chroma planes rounded up
reversible yuv420.j2k yuv420p -vf scale=65:49
reversible yuv422p10.j2k yuv422p10le
reversible rgb.jp2 rgb24
reversible yuv444.jp2 yuv444p
reversible grey.jp2 gray
decode "$fixtures/jpeg2000_yuv422p10.j2k" yuv422p10le -lowres 1 > "$fixtures/jpeg2000_yuv422p10_half.raw"

cinema="$fixtures/jpeg2000_cinema.j2k"
planes="$(mktemp --suffix=.raw)"
ffmpeg -v error -y -f lavfi -i "$picture" -frames:v 1 -pix_fmt gbrp12le -f rawvideo "$planes"
opj_compress -i "$planes" -o "$cinema" -F 64,48,3,12,u -cinema2K 24 > /dev/null
rm "$planes"
decode "$cinema" xyz12le | python3 -I -c '
import array, sys

samples = array.array("H", sys.stdin.buffer.read())
# libavcodec keeps the 12 bits at the top of each word
linear = [((s >> 4) / 4095) ** 2.6 * 52.37 / 48 for s in samples]
# the BT.709 primaries with a D65 white
matrix = [
    [3.2409699419, -1.5373831776, -0.4986107603],
    [-0.9692436363, 1.8759675015, 0.0415550574],
    [0.0556300797, -0.2039769589, 1.0569715142],
]

def code(light):
    light = min(max(light, 0.0), 1.0)
    signal = 12.92 * light if light <= 0.0031308 else 1.055 * light ** (1 / 2.4) - 0.055
    return round(signal * 1023)

pixels = list(zip(linear[0::3], linear[1::3], linear[2::3]))
for row in (matrix[1], matrix[2], matrix[0]):
    plane = array.array("H", (code(sum(m * v for m, v in zip(row, p))) for p in pixels))
    sys.stdout.buffer.write(plane.tobytes())
' > "$cinema.raw"
