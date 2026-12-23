#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/avc_intra_50_720p.mov, one frame of x264's AVC-Intra class 50 under
# the `ai5q` sample entry ffmpeg gives it. gst's qtdemux sends its sample on unchanged as a byte stream.
set -euo pipefail
cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# x264 refuses the separate headers a MOV output asks for, so the stream is muxed in a second step
ffmpeg -v error -y -f lavfi -i testsrc2=s=960x720:r=50 -frames:v 1 -pix_fmt yuv420p10le \
    -c:v libx264 -x264-params avcintra-class=50 "$work/stream.h264"
ffmpeg -v error -y -r 50 -i "$work/stream.h264" -c copy avc_intra_50_720p.mov
