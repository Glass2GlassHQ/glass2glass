#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/h265_320x192_tiles_2x2.hevc, a
# motion-constrained tiled H.265 stream from ffmpeg's libkvazaar encoder.
# The 2x2 grid is non-uniform: columns 192 and 128 samples wide, rows 128 and
# 64 high, where uniform spacing gives 128 and 192 by 64 and 128. One slice per
# tile. ffmpeg splits -kvazaar-params on commas, so a grid needing a list of
# split points cannot be passed.
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"

encode_tiles() {
    local qp=$1 output=$2
    ffmpeg -hide_banner -loglevel error -y \
        -f lavfi -i testsrc2=size=320x192:rate=25 -frames:v 10 -pix_fmt yuv420p \
        -c:v libkvazaar \
        -kvazaar-params "preset=ultrafast,gop=0,tiles-width-split=192,tiles-height-split=128,slices=tiles,mv-constraint=frametilemargin,period=5,qp=$qp" \
        "$output"
}

encode_tiles 40 "$fixtures/h265_320x192_tiles_2x2.hevc"

# The same stream split into tile tracks by GPAC's MP4 muxer.
gpac -i "$fixtures/h265_320x192_tiles_2x2.hevc" tilesplit @ -o "$fixtures/h265_320x192_tiles_2x2_gpac.mp4"

# The GPAC file encrypted, for tests that decrypt it.
encrypt_tiles() {
    local scheme=$1 initialization_vector=$2 output=$3
    local drm
    drm="$(mktemp --suffix=.xml)"
    cat >"$drm" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<GPACDRM type="$scheme">
<CrypTrack trackID="*" IsEncrypted="1" $initialization_vector saiSavedBox="senc">
<key KID="0x279926496a7f5d25da69f2b3b2799a7f" value="0xccc0f2b3b279926496a7f5d25da692f6"/>
</CrypTrack></GPACDRM>
XML
    gpac -i "$fixtures/h265_320x192_tiles_2x2_gpac.mp4" cecrypt:cfile="$drm" @ -o "$fixtures/$output"
    rm "$drm"
}
counter_iv='IV_size="8" first_IV="0x0a610676cb88f302"'
encrypt_tiles "CENC AES-CTR" "$counter_iv" h265_320x192_tiles_2x2_cenc_gpac.mp4
encrypt_tiles "CENC AES-CTR" "$counter_iv" h265_320x192_tiles_2x2_cenc_frag_gpac.mp4:frag
# GPAC 26.07 never finishes a tile track with a skip_byte_block above 0
encrypt_tiles "CENC AES-CBC Pattern" \
    'constant_IV_size="16" constant_IV="0x0a610676cb88f3020a610676cb88f302" crypt_byte_block="10" skip_byte_block="0"' \
    h265_320x192_tiles_2x2_cbcs_gpac.mp4

# The same stream as GPAC's DASH package, a segment per IDR.
rm -rf "$fixtures/h265_tiles_dash_gpac"
mkdir "$fixtures/h265_tiles_dash_gpac"
(cd "$fixtures/h265_tiles_dash_gpac" &&
    gpac -i ../h265_320x192_tiles_2x2.hevc tilesplit @ -o 'tiles.mpd:segdur=0.2:stl:profile=live:template=tile')

# Two qualities of each tile in one GPAC package, which has the tile base of the first one alone.
two_qualities="$fixtures/h265_tiles_dash_two_qualities_gpac"
rm -rf "$two_qualities"
mkdir "$two_qualities"
encode_tiles 24 "$two_qualities/high.hevc"
encode_tiles 40 "$two_qualities/low.hevc"
(cd "$two_qualities" &&
    gpac -i high.hevc tilesplit:FID=1 -i low.hevc tilesplit:FID=2 -o 'tiles.mpd:SID=1,2:segdur=0.2:stl:profile=live' &&
    rm high.hevc low.hevc)

# g2g's output for those tracks with tiles 0 and 3 left out. Compare its decoded
# tiles 1 and 2 with the source's before replacing the fixture.
cargo run -p g2g-plugins --bin g2g-launch --features std -- \
    "filesrc location=$fixtures/h265_320x192_tiles_2x2_gpac.mp4 ! qtdemux tile-drop=0,3 ! filesink location=$fixtures/h265_320x192_tiles_2x2_drop_0_3.hevc"
