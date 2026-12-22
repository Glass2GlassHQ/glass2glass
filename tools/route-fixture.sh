#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the ROUTE sessions from GPAC's routeout in g2g-plugins/tests/fixtures.
#
# route_gpac.pcap: GPAC's dasher cuts a 4 s, 25 fps H.264 clip into four one-second
# segments and routeout sends them to 239.255.1.1:6000, recorded by GPAC's netcap.
# route_gpac_av.pcap: the same for a 2 s H.264 and AAC clip.
# mabr_gpac_av.pcap: that clip as a DVB-MABR session, its configuration on port 6000 and
# its media on port 6001.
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

ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=size=160x120:rate=25 \
    -f lavfi -i sine=440:sample_rate=48000 -t 2 -c:v libx264 -g 25 -keyint_min 25 \
    -sc_threshold 0 -pix_fmt yuv420p -c:a aac -b:a 64k av.mp4
"$gpac" -netcap=dst=route-av.pcap -i av.mp4 dasher:profile=live:segdur=1 \
    -o route://239.255.1.1:6000/manifest.mpd
cp route-av.pcap "$fixtures/route_gpac_av.pcap"
"$gpac" -netcap=dst=mabr-av.pcap -i av.mp4 dasher:profile=live:segdur=1 \
    -o mabr://239.255.1.1:6000/manifest.mpd
cp mabr-av.pcap "$fixtures/mabr_gpac_av.pcap"
