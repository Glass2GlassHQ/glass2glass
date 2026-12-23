#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

magick -size 24x16 gradient:red-blue -alpha set -channel A -evaluate set 50% +channel "$work/source.png"
ffmpeg -v error -y -i "$work/source.png" -vf format=gbrapf32le -compression zip16 -format half \
    "$fixtures/openexr_zip_half.exr"
magick "$work/source.png" -compress Piz "$fixtures/openexr_piz.exr"
magick "$work/source.png" -compress DWAA "$fixtures/openexr_dwaa.exr"
magick "$work/source.png" -compress Zip -define exr:color-type=Y "$fixtures/openexr_gray.exr"

for name in zip_half piz dwaa gray; do
    gst-launch-1.0 -q multifilesrc location="$fixtures/openexr_$name.exr" num-buffers=1 \
        caps=image/x-exr,framerate=1/1 ! openexrdec ! videoconvert ! video/x-raw,format=RGBA64_LE \
        ! filesink location="$fixtures/openexr_$name.rgba64"
done
