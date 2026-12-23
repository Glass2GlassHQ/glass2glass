#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the one-frame AV1 fixtures of the High and Professional profiles and of
# monochrome in the Main profile. They came from libaom v3.15.3 through ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"

encode() {
    ffmpeg -v error -y -f lavfi -i testsrc2=s=320x192:r=25 -frames:v 1 \
        -c:v libaom-av1 -cpu-used 8 -crf 50 -pix_fmt "$1" "$2"
}
encode yuv444p av1_320x192_high_444.obu
encode yuv420p12le av1_320x192_professional_12bit.obu
encode gray av1_320x192_monochrome.obu
