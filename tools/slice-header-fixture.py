# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# usage: uv run tools/slice-header-fixture.py <h264|h265> <annex-b file>
# writes <file>.slice_header_lengths, the bytes each slice NAL's header spans
# (NAL header included) as ffmpeg's trace_headers filter measures it

import re
import subprocess
import sys

SLICE_TYPES = {
    "h264": {1, 5},
    "h265": set(range(0, 10)) | set(range(16, 22)),
}
# ffmpeg reads these after the slice header, at the start of the slice data
SLICE_DATA_ELEMENTS = {"cabac_alignment_one_bit"}
TRACE_LINE = re.compile(r"\] (\d+)\s+(\S+)\s+([01]+) = ")


def main():
    codec, path = sys.argv[1], sys.argv[2]
    trace = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", path, "-c", "copy",
         "-bsf:v", "trace_headers", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    lengths = []
    elements = []

    def close_nal():
        nal_type = next((int(bits, 2) for _, name, bits in elements if name == "nal_unit_type"), None)
        if nal_type in SLICE_TYPES[codec]:
            end_bits = max(pos + len(bits) for pos, name, bits in elements
                           if name not in SLICE_DATA_ELEMENTS)
            lengths.append((end_bits + 7) // 8)

    for line in trace.splitlines():
        match = TRACE_LINE.search(line)
        if not match:
            continue
        pos, name, bits = int(match[1]), match[2], match[3]
        if name == "forbidden_zero_bit" and pos == 0:
            close_nal()
            elements = []
        elements.append((pos, name, bits))
    close_nal()
    with open(path + ".slice_header_lengths", "w") as out:
        out.writelines(f"{length}\n" for length in lengths)


main()
