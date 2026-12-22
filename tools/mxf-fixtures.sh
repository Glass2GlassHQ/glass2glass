#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the MXF demuxer fixtures in g2g-plugins/tests/fixtures from ffmpeg.
#
# Each mxf_<essence>.mxf is ten frames at 25 fps from ffmpeg's frame-wrapping OP1a
# muxer, or its OP-Atom muxer for the sound file, and <file>.<stream>.data beside
# it is ffmpeg's stream copy of that track, every packet back to back.
# mxf_imf_pcm_clip.mxf is not written here: it is an asdcplib AS-02 stereo 24-bit
# sound file, the clip-wrapped layout IMF uses, which ffmpeg cannot write.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
sound="sine=frequency=440:sample_rate=48000:duration=0.4"

picture() {
    echo "testsrc2=size=$1:rate=25:duration=0.4"
}

copy() {
    local file=$1 stream=$2
    ffmpeg -v error -y -i "$file" -map "0:$stream" -c copy -f data "$file.$stream.data"
}

video() {
    local name=$1 size=$2
    shift 2
    local file="$fixtures/mxf_${name}.mxf"
    ffmpeg -v error -y -f lavfi -i "$(picture "$size")" "$@" -f mxf "$file"
    copy "$file" v
}

# ffmpeg writes no temporal offsets for h.264, so its b-frames would play out of order
video h264 64x48 -c:v libx264 -g 5 -bf 0 -pix_fmt yuv420p
video prores 64x48 -c:v prores_ks -profile:v 0
video jpeg2000 64x48 -c:v jpeg2000 -q:v 20
video jpeg2000_rgb24 64x48 -c:v jpeg2000 -q:v 20 -pix_fmt rgb24
video jpeg2000_rgb48 64x48 -c:v jpeg2000 -q:v 20 -pix_fmt rgb48le
# dnxhr takes nothing smaller than 256x120
video dnxhr 256x120 -c:v dnxhd -profile:v dnxhr_lb -pix_fmt yuv422p

mpeg2="$fixtures/mxf_mpeg2_pcm.mxf"
ffmpeg -v error -y -f lavfi -i "$(picture 64x48)" -f lavfi -i "$sound" \
    -c:v mpeg2video -g 5 -bf 2 -q:v 10 -c:a pcm_s24le -ac 2 -f mxf "$mpeg2"
copy "$mpeg2" v
copy "$mpeg2" a

# two six-frame gops cut at an open gop's second keyframe, so the two pictures stored after it present first
open_gop="$fixtures/mxf_mpeg2_open_gop.mxf"
open_gop_stream="$(mktemp --suffix=.ts)"
ffmpeg -v error -y -f lavfi -i "testsrc2=size=64x48:rate=25:duration=1.2" \
    -c:v mpeg2video -g 6 -bf 2 -flags -cgop "$open_gop_stream"
ffmpeg -v error -y -ss 0.24 -i "$open_gop_stream" -c copy -frames:v 12 -f mxf "$open_gop"
rm "$open_gop_stream"

opatom="$fixtures/mxf_pcm_opatom.mxf"
ffmpeg -v error -y -f lavfi -i "$sound" -c:a pcm_s24le -f mxf_opatom "$opatom"
copy "$opatom" a

clip="$fixtures/mxf_imf_pcm_clip.mxf"
ffmpeg -v error -y -i "$clip" -map 0:a -c copy -f data "$clip.a.data"

# gst's mxfmux writes A-law sound, which ffmpeg cannot, and ffmpeg decodes it
alaw="$fixtures/mxf_alaw_gst.mxf"
gst-launch-1.0 -q audiotestsrc num-buffers=3 samplesperbuffer=1600 \
    ! audio/x-raw,rate=8000,channels=1 ! alawenc ! mxfmux ! filesink location="$alaw"
copy "$alaw" a
ffmpeg -v error -y -i "$alaw" -f s16le "$alaw.s16le"

# DV frames are 120000 bytes, so these are short: one frame-wrapped, two in an OP-Atom clip
dv=(-f lavfi -i testsrc2=size=720x480:rate=30000/1001 -c:v dvvideo -pix_fmt yuv411p)
ffmpeg -v error -y "${dv[@]}" -frames:v 1 -f mxf "$fixtures/mxf_dv25.mxf"
ffmpeg -v error -y "${dv[@]}" -frames:v 2 -f mxf_opatom "$fixtures/mxf_dv25_opatom.mxf"

# gst's mxfmux writes the generic container's uncompressed picture mapping, which ffmpeg cannot
for format in UYVY YUY2 RGB BGR RGBA BGRA BGRx; do
    gst-launch-1.0 -q videotestsrc num-buffers=2 \
        ! "video/x-raw,format=$format,width=16,height=8,framerate=25/1" \
        ! mxfmux ! filesink location="$fixtures/mxf_raw_$format.mxf"
done
