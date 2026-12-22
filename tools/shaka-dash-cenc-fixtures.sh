#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the Shaka Packager DASH fixtures in g2g-plugins/tests/fixtures/shaka_dash_cenc.
#
# Shaka Packager encrypts the video track of av_h264_aac.mp4 under each scheme with a raw key
# and writes a static MPD, its init segment and its media segments.
#
# PACKAGER names the Shaka Packager binary (tested with v3.9.3 packager-linux-x64).
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
packager="${PACKAGER:-$HOME/opt/shaka-packager/packager-linux-x64}"

key_id=102132435465768798a9bacbdcedfe0f
key=00112233445566778899aabbccddeeff

for scheme in cenc cbcs; do
    out="$fixtures/shaka_dash_cenc/$scheme"
    rm -rf "$out"
    mkdir -p "$out"
    "$packager" \
        "in=$fixtures/av_h264_aac.mp4,stream=video,init_segment=$out/init.mp4,segment_template=$out/seg\$Number\$.m4s" \
        --enable_raw_key_encryption --keys "label=:key_id=$key_id:key=$key" --clear_lead 0 \
        --protection_scheme "$scheme" --segment_duration 0.1 --generate_static_live_mpd \
        --mpd_output "$out/manifest.mpd" >/dev/null 2>&1
done
