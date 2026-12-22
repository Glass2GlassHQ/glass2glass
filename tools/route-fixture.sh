#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the ROUTE sessions from GPAC's routeout in g2g-plugins/tests/fixtures.
#
# route_gpac.pcap: GPAC's dasher cuts a 4 s, 25 fps H.264 clip into four one-second
# segments and routeout sends them to 239.255.1.1:6000, recorded by GPAC's netcap.
# route_gpac_av.pcap: the same for a 2 s H.264 and AAC clip.
# route_gpac_av_large.pcap: a clip like it, with a picture of 320x240 where the others have 160x120.
# route_gpac_ladder.pcap: both pictures and the audio as three representations.
# mabr_gpac_av.pcap: that clip as a DVB-MABR session, its configuration on port 6000 and
# its media on port 6001.
# mabr_gpac_two_services.pcap: the 160x120 picture as one service, and the 320x240 one with audio as another.
# mabr_gpac_repair.pcap: route_gpac_av.pcap's clip with an HTTP server for lost bytes in its configuration.
# mabr_gpac_repair_low_latency.pcap: its picture alone, each fragment sent as a file.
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

ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=size=320x240:rate=25 -t 2 \
    -c:v libx264 -g 25 -keyint_min 25 -sc_threshold 0 -pix_fmt yuv420p large.mp4
ffmpeg -hide_banner -loglevel error -i av.mp4 -map 0:v -c copy small.mp4
ffmpeg -hide_banner -loglevel error -i av.mp4 -map 0:a -c copy audio.mp4
ffmpeg -hide_banner -loglevel error -i large.mp4 -i audio.mp4 -map 0 -map 1 -c copy large_av.mp4
"$gpac" -netcap=dst=route-av-large.pcap -i large_av.mp4 dasher:profile=live:segdur=1 \
    -o route://239.255.1.1:6000/manifest.mpd
cp route-av-large.pcap "$fixtures/route_gpac_av_large.pcap"
"$gpac" -netcap=dst=route-ladder.pcap -i small.mp4 -i large.mp4 -i audio.mp4 \
    dasher:profile=live:segdur=1 -o route://239.255.1.1:6000/manifest.mpd
cp route-ladder.pcap "$fixtures/route_gpac_ladder.pcap"

"$gpac" -netcap=dst=mabr-two.pcap \
    -i small.mp4:#ServiceID=1 dasher:FID=ONE:profile=live:segdur=1:mname=one.mpd \
    -i large_av.mp4:#ServiceID=2 dasher:FID=TWO:SID=#ServiceID=2:profile=live:segdur=1:mname=two.mpd \
    -o mabr://239.255.1.1:6000/manifest.mpd:SID=ONE,TWO
cp mabr-two.pcap "$fixtures/mabr_gpac_two_services.pcap"

repair_server="gpac::#MABRBaseURLs=-1;src,http://127.0.0.1:18080/cdn"
"$gpac" -netcap=dst=mabr-repair.pcap -i "av.mp4:$repair_server" dasher:profile=live:segdur=1 \
    -o mabr://239.255.1.1:6000/manifest.mpd
cp mabr-repair.pcap "$fixtures/mabr_gpac_repair.pcap"
"$gpac" -netcap=dst=mabr-repair-ll.pcap -i "small.mp4:$repair_server" \
    dasher:profile=live:segdur=1:cdur=0.2:asto=0.8 -o mabr://239.255.1.1:6000/manifest.mpd:llmode
cp mabr-repair-ll.pcap "$fixtures/mabr_gpac_repair_low_latency.pcap"
