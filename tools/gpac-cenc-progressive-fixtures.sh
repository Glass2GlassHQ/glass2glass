#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the GPAC progressive Common Encryption fixtures in g2g-plugins/tests/fixtures.
#
# MP4Box encrypts both tracks of av_h264_aac.mp4 and keeps the file progressive. The uuid_psec
# files have saiz and saio but no senc, the other has its senc in the trak rather than the stbl.
#
# MP4BOX names the MP4Box binary (tested with GPAC 26.07).
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
mp4box="${MP4BOX:-MP4Box}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

key='<key KID="0x102132435465768798a9bacbdcedfe0f" value="0x00112233445566778899aabbccddeeff"/>'

encrypt() {
    local type="$1" iv="$2" box="$3" name="$4"
    {
        echo "<GPACDRM type=\"$type\">"
        for track in 1 2; do
            echo "<CrypTrack trackID=\"$track\" IsEncrypted=\"1\" $iv saiSavedBox=\"$box\">$key</CrypTrack>"
        done
        echo "</GPACDRM>"
    } > "$work/drm.xml"
    "$mp4box" -crypt "$work/drm.xml" "$fixtures/av_h264_aac.mp4" -out "$fixtures/$name"
}

counter_iv='IV_size="8" first_IV="0x0a610676cb88f302"'
constant_iv='constant_IV="0x0a610676cb88f3020a610676cb88f302" constant_IV_size="16" crypt_byte_block="1" skip_byte_block="9"'

encrypt "CENC AES-CTR" "$counter_iv" uuid_psec gpac_cenc_uuid_psec.mp4
encrypt "CENC AES-CTR" "$counter_iv" senc gpac_cenc_senc_in_trak.mp4
encrypt "CENC AES-CBC Pattern" "$constant_iv" uuid_psec gpac_cbcs_uuid_psec.mp4
