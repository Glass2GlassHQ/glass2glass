#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the DTS container fixtures from the dts_*.dts files, each written by ffmpeg.
set -euo pipefail

cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"
remux() {
    ffmpeg -v error -y -f dts -i "$1" -c copy -fflags +bitexact -flags +bitexact "${@:2}"
}
stereo=dts_stereo_48000.dts
remux "$stereo" -f mpegts dts_stereo_48000.ts
# a 5.1 frame is longer than the payload of a pack, so frames straddle packets
remux dts_5_1_48000.dts -f vob dts_5_1_48000.vob
remux "$stereo" -f mov dts_stereo_48000.mov
# ffmpeg writes DTS in MP4 as mp4a with objectTypeIndication 0xA9
remux "$stereo" -f mp4 dts_stereo_48000.mp4
remux "$stereo" -f wav dts_stereo_48000.wav
remux "$stereo" -mpegts_m2ts_mode 1 -f mpegts dts_stereo_48000.m2ts
