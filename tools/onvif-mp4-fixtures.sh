#!/usr/bin/env bash
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Regenerate g2g-plugins/tests/fixtures/onvif_metx_gpac*.mp4: GPAC muxes an H.264 track and a `metx` track of
# ONVIF XML, then the `_cstb` files get the ONVIF export format's `cstb` box behind their moov, where
# gst-plugins-rs's ONVIF muxers write it. gst's qtdemux reads both. GPAC=<prefix of a GPAC 26 install>.
set -euo pipefail
fixtures="$(cd "$(dirname "$0")/../g2g-plugins/tests/fixtures" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export LD_LIBRARY_PATH="$GPAC/lib64"
cp "$fixtures"/onvif_{missing_bbox_attribute,multi_class,parent_object}.xml "$work"
cat > "$work/onvif.nhml" <<'NHML'
<?xml version="1.0" encoding="UTF-8"?>
<NHNTStream version="1.0" timeScale="1000" mediaType="meta" mediaSubType="metx" xml_namespace="http://www.onvif.org/ver10/schema">
<NHNTSample DTS="0" isRAP="yes" mediaFile="onvif_missing_bbox_attribute.xml"/>
<NHNTSample DTS="400" isRAP="yes" mediaFile="onvif_multi_class.xml"/>
<NHNTSample DTS="1000" duration="500" isRAP="yes" mediaFile="onvif_parent_object.xml"/>
</NHNTStream>
NHML
"$GPAC/bin/MP4Box" -add "$fixtures/h264_64x48_25fps_gop10.mp4#video" -add "$work/onvif.nhml" \
    -new "$fixtures/onvif_metx_gpac.mp4" > "$work/log" 2>&1
"$GPAC/bin/MP4Box" -frag 500 -out "$work/fragmented.mp4" "$fixtures/onvif_metx_gpac.mp4" \
    > "$work/log" 2>&1
python3 -I - "$fixtures" "$work" <<'PYTHON'
import struct, sys

fixtures, work = sys.argv[1:]
UNIX_NS = 1289391897_721000000  # 2010-11-10T12:24:57.721Z


def box(kind, payload):
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


ticks = UNIX_NS // 100 + 11644473600 * 10_000_000
cstb = box(b"cstb", struct.pack(">IIQ", 1, 0, ticks))
handler = box(b"hdlr", bytes(8) + b"null" + bytes(12) + b"MetadataHandler\0")
meta = box(b"meta", bytes(4) + handler + cstb)


def add_meta(source, target):
    data = bytearray(open(source, "rb").read())
    at = 0
    while data[at + 4 : at + 8] != b"moov":
        at += struct.unpack_from(">I", data, at)[0]
    moov_end = at + struct.unpack_from(">I", data, at)[0]
    table = data.find(b"stco", at, moov_end)
    while table >= 0:
        (count,) = struct.unpack_from(">I", data, table + 8)
        for entry in range(table + 12, table + 12 + 4 * count, 4):
            offset = struct.unpack_from(">I", data, entry)[0]
            struct.pack_into(">I", data, entry, offset + len(meta))
        table = data.find(b"stco", table + 4, moov_end)
    header = data.find(b"tfhd", moov_end)
    while header >= 0:
        # base_data_offset counts from the start of the file
        if data[header + 7] & 1:
            offset = struct.unpack_from(">Q", data, header + 12)[0]
            struct.pack_into(">Q", data, header + 12, offset + len(meta))
        header = data.find(b"tfhd", header + 4)
    data[moov_end:moov_end] = meta
    open(target, "wb").write(data)


add_meta(f"{fixtures}/onvif_metx_gpac.mp4", f"{fixtures}/onvif_metx_gpac_cstb.mp4")
add_meta(f"{work}/fragmented.mp4", f"{fixtures}/onvif_metx_gpac_cstb_frag.mp4")
PYTHON
