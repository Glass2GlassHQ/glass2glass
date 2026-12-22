#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the Shaka Packager fixtures in g2g-plugins/tests/fixtures/shaka_dash_key_rotation.
#
# ffmpeg encodes a 3 s H.264 clip with one GOP per second. Shaka Packager encrypts it under each
# scheme with 1 s crypto periods, and rotates the key id and the key left by one byte per period.
#
# PACKAGER names the Shaka Packager binary (tested with v3.9.3 packager-linux-x64).
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures/shaka_dash_key_rotation"
packager="${PACKAGER:-$HOME/opt/shaka-packager/packager-linux-x64}"

key_id=102132435465768798a9bacbdcedfe0f
key=00112233445566778899aabbccddeeff

rm -rf "$fixtures"
mkdir -p "$fixtures"
ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=64x48:rate=5 -t 3 \
    -c:v libx264 -g 5 -bf 0 -pix_fmt yuv420p -fflags +bitexact -flags +bitexact "$fixtures/clear.mp4"
for scheme in cenc cbcs; do
    out="$fixtures/$scheme"
    mkdir -p "$out"
    "$packager" \
        "in=$fixtures/clear.mp4,stream=video,init_segment=$out/init.mp4,segment_template=$out/seg\$Number\$.m4s" \
        --enable_raw_key_encryption --keys "label=:key_id=$key_id:key=$key" --clear_lead 0 \
        --crypto_period_duration 1 --protection_scheme "$scheme" --segment_duration 1 \
        --generate_static_live_mpd --mpd_output "$out/manifest.mpd" >/dev/null 2>&1
done
