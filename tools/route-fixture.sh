#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/route_gpac.pcap, a ROUTE session from GPAC's routeout.
#
# GPAC's dasher cuts a 4 s, 25 fps H.264 clip into four one-second segments and
# routeout sends them to 239.255.1.1:6000, recorded by GPAC's netcap.
#
# GPAC names the gpac binary (tested with 26.07), with its libraries on LD_LIBRARY_PATH.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
gpac="${GPAC:-gpac}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=size=160x120:rate=25 -t 4 \
    -c:v libx264 -g 25 -keyint_min 25 -sc_threshold 0 -pix_fmt yuv420p clip.mp4
"$gpac" -netcap=dst=route.pcap -i clip.mp4 dasher:profile=live:segdur=1 \
    -o route://239.255.1.1:6000/manifest.mpd
cp route.pcap "$fixtures/route_gpac.pcap"
