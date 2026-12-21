#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate the Widevine and PlayReady pssh fixtures in g2g-plugins/tests/fixtures.
#
# Shaka Packager encrypts a short H.264 clip with a raw key and generates each
# system's pssh for the key id. The boxes are taken from the cenc:pssh elements
# of its MPD.
#
# PACKAGER names the Shaka Packager binary (tested with v3.9.3 packager-linux-x64).
set -euo pipefail

fixtures="$(cd "$(dirname "$0")/.." && pwd)/g2g-plugins/tests/fixtures"
packager="${PACKAGER:-$HOME/opt/shaka-packager/packager-linux-x64}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

key_id=102132435465768798a9bacbdcedfe0f
key=00112233445566778899aabbccddeeff

ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc2=size=96x64:rate=10 -frames:v 10 \
    -c:v libx264 clear.mp4
"$packager" "in=clear.mp4,stream=video,init_segment=init.mp4,segment_template=\$Number\$.m4s" \
    --enable_raw_key_encryption --keys "label=:key_id=$key_id:key=$key" --clear_lead 0 \
    --protection_systems Widevine,PlayReady --mpd_output out.mpd >/dev/null 2>&1

pssh() {
    grep -A1 "schemeIdUri=\"urn:uuid:$1\"" out.mpd | sed -n 's|.*<cenc:pssh>\(.*\)</cenc:pssh>.*|\1|p' |
        base64 -d >"$fixtures/$2"
}
pssh edef8ba9-79d6-4ace-a3c8-27dcd51d21ed widevine.pssh
pssh 9a04f079-9840-4286-ab92-e65be0885f95 playready.pssh
