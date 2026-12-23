#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the DTS container fixtures from dts_stereo_48000.dts, each written by ffmpeg.
set -euo pipefail

cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"
remux() {
    ffmpeg -v error -y -f dts -i dts_stereo_48000.dts -c copy -fflags +bitexact -flags +bitexact "$@"
}
remux -f mpegts dts_stereo_48000.ts
remux -mpegts_m2ts_mode 1 -f mpegts dts_stereo_48000.m2ts
