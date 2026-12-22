#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the g2g-plugins/tests/fixtures/*_dolby_vision_* fixtures: four
# 160x120 frames at 24 fps with a Dolby Vision RPU in every access unit, and
# GPAC's MP4 of each. Needs ffmpeg with libx265 and libsvtav1, dovi_tool and
# MP4Box on PATH.
#
# dovi_tool injects RPUs into HEVC only, so the AV1 stream gets them in ITU-T
# T.35 metadata OBUs, wrapped in the EMDF header ffmpeg's dovi_rpudec reads.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# dovi_tool's generator config for one profile
generate_rpu() {
    cat >"$work/$1.json" <<JSON
{
  "cm_version": "V40",
  "profile": "$1",
  "length": 4,
  "level6": {
    "max_display_mastering_luminance": 1000,
    "min_display_mastering_luminance": 1,
    "max_content_light_level": 1000,
    "max_frame_average_light_level": 400
  }
}
JSON
    dovi_tool generate -j "$work/$1.json" -o "$work/$1.rpu"
}

source_frames=(-f lavfi -i testsrc2=size=160x120:rate=24 -frames:v 4 -pix_fmt yuv420p10le)
generate_rpu 8.1
generate_rpu 5
ffmpeg -v error -y "${source_frames[@]}" -c:v libx265 \
    -x265-params "keyint=2:bframes=0:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error" \
    "$work/pq.hevc"
ffmpeg -v error -y "${source_frames[@]}" -c:v libx265 \
    -x265-params "keyint=2:bframes=0:range=full:log-level=error" "$work/full_range.hevc"
dovi_tool inject-rpu -i "$work/pq.hevc" --rpu-in "$work/8.1.rpu" -o "$fixtures/h265_dolby_vision_8_1.hevc"
dovi_tool inject-rpu -i "$work/full_range.hevc" --rpu-in "$work/5.rpu" -o "$fixtures/h265_dolby_vision_5.hevc"
ffmpeg -v error -y "${source_frames[@]}" -c:v libsvtav1 -g 2 \
    -svtav1-params "color-primaries=9:transfer-characteristics=16:matrix-coefficients=9:color-range=0" \
    -f obu "$work/pq.obu"

python3 -I - "$work/pq.obu" "$work/8.1.rpu" "$fixtures/av1_dolby_vision_10_1.obu" <<'PY'
import sys


def read_leb128(data, at):
    value = 0
    for index in range(8):
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << (7 * index)
        if not byte & 0x80:
            break
    return value, at


def leb128(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if not value:
            out.append(byte)
            return bytes(out)
        out.append(byte | 0x80)


def unescape(nal):
    out = bytearray()
    zeros = 0
    for byte in nal:
        if zeros >= 2 and byte == 3:
            zeros = 0
            continue
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def rpu_payloads(path):
    # dovi_tool's RPU file is start-code separated, each RPU led by its 0x19 prefix byte
    for nal in open(path, "rb").read().split(b"\x00\x00\x00\x01")[1:]:
        rbsp = unescape(nal)
        assert rbsp[0] == 0x19
        yield rbsp[1:].rstrip(b"\x00")


def t35(rpu):
    bits = []

    def put(count, value):
        bits.extend((value >> shift) & 1 for shift in range(count - 1, -1, -1))

    # the EMDF header, payload size and footer ffmpeg's dovi_rpudec checks
    put(27, 0x01BE6841)
    if len(rpu) > 0xFF:
        put(8, (len(rpu) >> 8) - 1)
        put(1, 1)
        put(8, len(rpu) & 0xFF)
    else:
        put(8, len(rpu))
    put(1, 0)
    for byte in rpu:
        put(8, byte)
    put(17, 0x400)
    bits.extend([0] * (-len(bits) % 8))
    body = bytes(int("".join(map(str, bits[at : at + 8])), 2) for at in range(0, len(bits), 8))
    return bytes([0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x00]) + body


source, rpu_path, destination = sys.argv[1:4]
data = open(source, "rb").read()
rpus = list(rpu_payloads(rpu_path))
out = bytearray()
at = 0
frame = 0
temporal_unit_has_rpu = False
while at < len(data):
    header = data[at]
    obu_type = (header >> 3) & 0xF
    size, payload_at = read_leb128(data, at + 1 + ((header >> 2) & 1))
    end = payload_at + size
    # the RPU goes ahead of the temporal unit's first frame header or frame OBU
    if obu_type in (3, 6) and not temporal_unit_has_rpu:
        # metadata type 4 is ITU-T T.35, and 0x80 is the trailing one bit
        payload = leb128(4) + t35(rpus[frame]) + b"\x80"
        out += bytes([(5 << 3) | 2]) + leb128(len(payload)) + payload
        frame += 1
        temporal_unit_has_rpu = True
    if obu_type == 2:
        temporal_unit_has_rpu = False
    out += data[at:end]
    at = end
assert frame == len(rpus)
open(destination, "wb").write(out)
PY

MP4Box -quiet -add "$fixtures/h265_dolby_vision_8_1.hevc:fps=24" -new "$fixtures/h265_dolby_vision_8_1_gpac.mp4"
MP4Box -quiet -add "$fixtures/h265_dolby_vision_5.hevc:fps=24" -new "$fixtures/h265_dolby_vision_5_gpac.mp4"
MP4Box -quiet -add "$fixtures/av1_dolby_vision_10_1.obu:fps=24:dvp=10.1" -new "$fixtures/av1_dolby_vision_10_1_gpac.mp4"
