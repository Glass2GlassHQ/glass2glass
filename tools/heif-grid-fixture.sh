#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/{hevc,av1}_grid_mp4box.{heic,avif} and
# ffmpeg's decode of each to I420.
#
# A 96x48 testsrc2 picture is cut into 2 rows of 3 tiles of 32x24, each tile is
# encoded as a still, and GPAC's MP4Box stores them as hidden items under a grid
# item whose 92x46 output crops into the last column and row. ffmpeg's avif muxer
# writes no grid. Set MP4BOX to the MP4Box binary when it is not on PATH.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
mp4box="${MP4BOX:-MP4Box}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

ffmpeg -v error -f lavfi -i testsrc2=size=96x48 -frames:v 1 -pix_fmt yuv420p -f rawvideo "$work/picture.yuv"

grid() {
    local codec=$1 extension=$2 output=$3
    shift 3
    local images=() references=""
    for tile in 0 1 2 3 4 5; do
        local x=$((tile % 3 * 32)) y=$((tile / 3 * 24)) id=$((tile + 1))
        ffmpeg -v error -f rawvideo -pix_fmt yuv420p -s 96x48 -i "$work/picture.yuv" \
            -vf "crop=32:24:$x:$y" -frames:v 1 "$@" "$work/tile$tile.$codec"
        images+=(-add-image "$work/tile$tile.$codec:id=$id:hidden")
        references+=":ref=dimg,$id"
    done
    "$mp4box" -quiet "${images[@]}" \
        -add-derived-image ":type=grid:id=7:image-grid-size=2x3:image-size=92x46$references:primary" \
        -new "$fixtures/$output.$extension"
    ffmpeg -v error -y -i "$fixtures/$output.$extension" -pix_fmt yuv420p -f rawvideo \
        "$fixtures/$output.$extension.yuv420p"
}

grid hevc heic hevc_grid_mp4box -c:v libx265 -x265-params log-level=error:info=0
grid obu avif av1_grid_mp4box -c:v libaom-av1 -still-picture 1 -cpu-used 8 -f obu
