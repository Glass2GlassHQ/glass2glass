#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/two_programs_ffmpeg.ts, a transport stream with programs 1 and 7.
set -euo pipefail
cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"
ffmpeg -v error -y \
    -f lavfi -i testsrc2=s=64x48:r=25:d=1 -f lavfi -i sine=440:r=48000:d=1 \
    -f lavfi -i testsrc=s=96x64:r=25:d=1 -f lavfi -i sine=880:r=48000:d=1 \
    -map 0 -map 1 -map 2 -map 3 -c:v libx264 -g 10 -bf 0 -c:a mp2 -b:a 64k \
    -program program_num=1:title=One:st=0:st=1 -program program_num=7:title=Seven:st=2:st=3 \
    -f mpegts two_programs_ffmpeg.ts
