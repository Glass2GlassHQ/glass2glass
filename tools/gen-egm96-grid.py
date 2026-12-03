#!/usr/bin/env python3
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

import math
import struct
import sys

# jmisb egm96.dat: six big-endian f32 (bottom, top, left, right, y and x step
# in degrees), then f32 metres row by row from the top row, columns from 0E.
HEADER = struct.Struct(">6f")
DEGREE_ROWS = 181
DEGREE_COLUMNS = 360


def main(source_path, output_path):
    data = open(source_path, "rb").read()
    bottom, top, left, right, y_step, x_step = HEADER.unpack_from(data)
    if (bottom, top, left, right) != (-90.0, 90.0, 0.0, 360.0) or y_step != x_step:
        sys.exit(f"unexpected grid extent {bottom} {top} {left} {right} {y_step} {x_step}")
    rows = 1 + math.ceil((top - bottom) / y_step)
    columns = 1 + math.ceil((right - left) / x_step)
    values = struct.unpack_from(f">{rows * columns}f", data, HEADER.size)
    stride = round(1.0 / x_step)
    out = bytearray()
    for row in range(DEGREE_ROWS):
        for column in range(DEGREE_COLUMNS):
            metres = values[row * stride * columns + column * stride]
            out += struct.pack(">h", round(metres * 100.0))
    open(output_path, "wb").write(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
