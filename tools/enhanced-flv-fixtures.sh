#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the Enhanced RTMP fixtures in g2g-plugins/tests/fixtures.
#
# ffmpeg writes the single-track hvc1, av01 and vp09 files, gst's eflvmux the
# two-track file (legacy H.264 on track 0, multitrack hvc1 on track 1). ffmpeg's
# framemd5 of each decoded track, in I420, is what g2g's decode must match.
# ffmpeg also writes the single-track Opus, fLaC, ac-3 and ec-3 audio files.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
video="testsrc2=size=128x96:rate=10:duration=1"

encode() {
    ffmpeg -hide_banner -loglevel error -y -f lavfi -i "$video" -pix_fmt yuv420p -g 5 \
        "${@:2}" "$fixtures/$1"
}
framemd5() {
    ffmpeg -hide_banner -loglevel error -y -i "$fixtures/$1" -map "0:$2" -pix_fmt yuv420p \
        -f framemd5 "$fixtures/$3"
}

encode flv_hvc1_128x96.flv -c:v libx265 -x265-params log-level=none
encode flv_av01_128x96.flv -c:v libaom-av1 -cpu-used 8
encode flv_vp09_128x96.flv -c:v libvpx-vp9 -deadline realtime
for name in flv_hvc1_128x96 flv_av01_128x96 flv_vp09_128x96; do
    framemd5 "$name.flv" 0 "$name.flv.framemd5"
done

caps="video/x-raw,format=I420,width=128,height=96,framerate=10/1"
gst-launch-1.0 -q eflvmux name=m ! filesink location="$fixtures/flv_two_video_tracks_gst.flv" \
    videotestsrc num-buffers=10 pattern=smpte ! "$caps" ! x264enc key-int-max=5 ! h264parse ! m.video \
    videotestsrc num-buffers=10 pattern=ball ! "$caps" ! x265enc key-int-max=5 ! h265parse \
    ! video/x-h265,stream-format=hvc1 ! m.video_1
for track in 0 1; do
    framemd5 flv_two_video_tracks_gst.flv "$track" "flv_two_video_tracks_gst.flv.track$track.framemd5"
done

tone="sine=frequency=440:duration=0.2:sample_rate=48000"
for codec in libopus flac ac3 eac3; do
    ffmpeg -hide_banner -loglevel error -y -f lavfi -i "$tone" -ac 2 -c:a "$codec" \
        "$fixtures/flv_${codec#lib}_48k.flv"
done
