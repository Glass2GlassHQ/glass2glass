#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the VP8 and AV1 streams m2864_cenc_vp8_av1_headers encrypts.
#
# libaom's decoder model puts presentation and buffer removal times in the frame headers, and its
# error resilient mode puts frame ids there. Tested with ffmpeg 8.1.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"

encode() {
    local size="$1" duration="$2" name="$3"
    shift 3
    ffmpeg -v error -y -f lavfi -i "testsrc2=s=$size:r=25:d=$duration" -pix_fmt yuv420p \
        -flags +bitexact -fflags +bitexact "$@" "$fixtures/$name"
}

encode 160x120 0.6 vp8_160x120.ivf -c:v libvpx -b:v 100k -g 8

av1=(-c:v libaom-av1 -cpu-used 6 -b:v 0 -crf 40)
encode 320x180 0.6 av1_320x180_decoder_model.obu \
    "${av1[@]}" -aom-params timing-info=model
encode 320x180 0.6 av1_320x180_decoder_model_frame_ids.obu \
    "${av1[@]}" -aom-params timing-info=model:error-resilient=1:tile-columns=1
