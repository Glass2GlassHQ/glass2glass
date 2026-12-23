#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/av1_320x192_error_resilient.obu: a KEY frame and
# two INTER frames, whose headers parse without any reference because primary_ref_frame
# is PRIMARY_REF_NONE. The checked-in fixture came from libaom v3.15.3 through ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/.."

ffmpeg -v error -y -f lavfi -i testsrc2=s=320x192:r=25 -frames:v 3 -pix_fmt yuv420p \
    -c:v libaom-av1 -cpu-used 8 -usage realtime -error-resilience default -crf 45 \
    -lag-in-frames 0 g2g-plugins/tests/fixtures/av1_320x192_error_resilient.obu
