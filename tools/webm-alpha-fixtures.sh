#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the g2g-plugins/tests/fixtures/vp{8,9}_alpha_ffmpeg.webm files, gst's split of each into
# colour and alpha streams, and three frames of the VP9 one as libvpx decodes them.
set -euo pipefail
cd "$(dirname "$0")/../g2g-plugins/tests/fixtures"
for codec in vp8 vp9; do
    encoder=libvpx
    [ "$codec" = vp9 ] && encoder=libvpx-vp9
    file="${codec}_alpha_ffmpeg.webm"
    ffmpeg -v error -y -f lavfi \
        -i "testsrc2=s=64x48:r=25:d=0.6,format=yuva420p,geq=lum='p(X,Y)':cb='p(X,Y)':cr='p(X,Y)':a='X*4'" \
        -c:v "$encoder" -auto-alt-ref 0 -pix_fmt yuva420p -g 5 -b:v 100k "$file"
    gst-launch-1.0 -q filesrc location="$file" ! matroskademux ! codecalphademux name=a \
        a.src ! queue ! filesink location="$file.color" \
        a.alpha ! queue ! filesink location="$file.alpha"
done
ffmpeg -v error -y -c:v libvpx-vp9 -i vp9_alpha_ffmpeg.webm -frames:v 3 -pix_fmt yuva420p -f rawvideo \
    vp9_alpha_ffmpeg.webm.yuva420p
