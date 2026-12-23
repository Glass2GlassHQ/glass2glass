#!/usr/bin/env python3
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Regenerate g2g-plugins/tests/fixtures/av1_320x180_short_signaling.obu.

No encoder at hand sets frame_refs_short_signaling, so the script rewrites the frame headers
of av1_320x180_decoder_model.obu. A header is rewritten when set_frame_refs() (AV1 spec 7.8)
derives the pictures its ref_frame_idx names from the last and golden frame alone. Every
other bit is copied. ffmpeg must decode both streams to the same pictures, or the script
fails.

Usage: tools/av1-short-signaling-fixture.py
"""

import pathlib
import re
import subprocess
import sys

FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "g2g-plugins/tests/fixtures"
SOURCE = FIXTURES / "av1_320x180_decoder_model.obu"
TARGET = FIXTURES / "av1_320x180_short_signaling.obu"
REFERENCE_SLOTS = 8
LAST, LAST2, LAST3, GOLDEN, BWDREF, ALTREF2, ALTREF = range(7)
OBU_SEQUENCE_HEADER, OBU_FRAME_HEADER, OBU_FRAME = 1, 3, 6
KEY_FRAME = 0
TRACE_FIELD = re.compile(r"^\[trace_headers @ \S+\] (\d+) +(\S+) +([01]*) = (-?\d+)$")


def traced_units(path):
    """Each OBU as (name, bit position, bit count, value) rows, in stream order."""
    trace = subprocess.run(
        ["ffmpeg", "-v", "verbose", "-i", path, "-c", "copy", "-bsf:v", "trace_headers"]
        + ["-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    # the extradata repeats the sequence header ahead of the first packet
    trace = trace[trace.index("] Packet:") :]
    units = []
    for line in trace.splitlines():
        field = TRACE_FIELD.match(line)
        if not field:
            continue
        position, name, bits, value = field.groups()
        if name == "obu_forbidden_bit":
            units.append([])
        units[-1].append((name, int(position), len(bits), int(value)))
    return units


def leb128(value):
    out = bytearray()
    while True:
        out.append((value & 0x7F) | (0x80 if value > 0x7F else 0))
        value >>= 7
        if not value:
            return bytes(out)


def split_obus(stream):
    """The header, size field length and payload end of each OBU."""
    position = 0
    while position < len(stream):
        assert not stream[position] & 0b100 and stream[position] & 0b10, "plain sized OBUs"
        size, size_length = 0, 0
        while True:
            byte = stream[position + 1 + size_length]
            size |= (byte & 0x7F) << (7 * size_length)
            size_length += 1
            if not byte & 0x80:
                break
        end = position + 1 + size_length + size
        yield stream[position:end], 1 + size_length
        position = end


def relative_distance(a, b, order_hint_bits):
    sign = 1 << (order_hint_bits - 1)
    difference = a - b
    return (difference & (sign - 1)) - (difference & sign)


def derived_references(slot_hints, current_hint, last, golden, order_hint_bits):
    """set_frame_refs(), AV1 spec 7.8."""
    middle = 1 << (order_hint_bits - 1)
    shifted = [
        middle + relative_distance(hint, current_hint, order_hint_bits) for hint in slot_hints
    ]
    used = {last, golden}
    names = {LAST: last, GOLDEN: golden}

    def take(name, slots, key):
        if slots:
            names[name] = key(slots)
            used.add(names[name])

    def backward():
        return [s for s in range(REFERENCE_SLOTS) if s not in used and shifted[s] >= middle]

    def forward():
        return [s for s in range(REFERENCE_SLOTS) if s not in used and shifted[s] < middle]

    # among equal hints the latest search keeps the last slot, the earliest the first
    latest = lambda slots: max(slots, key=lambda s: (shifted[s], s))
    earliest = lambda slots: min(slots, key=lambda s: (shifted[s], s))
    take(ALTREF, backward(), latest)
    take(BWDREF, backward(), earliest)
    take(ALTREF2, backward(), earliest)
    for name in (LAST2, LAST3, BWDREF, ALTREF2, ALTREF):
        if name not in names:
            take(name, forward(), latest)
    fallback = earliest(range(REFERENCE_SLOTS))
    return [names.get(name, fallback) for name in range(7)]


def bits_of(data):
    return "".join(f"{byte:08b}" for byte in data)


def rewrite(stream, units):
    out = bytearray()
    rewritten = 0
    order_hint_bits = 0
    slot_hints = [0] * REFERENCE_SLOTS
    slot_pictures = [None] * REFERENCE_SLOTS
    slot_types = [None] * REFERENCE_SLOTS
    obus = list(split_obus(stream))
    assert len(obus) == len(units), (len(obus), len(units))
    for index, ((obu, payload_start), unit) in enumerate(zip(obus, units)):
        fields = {name: value for name, _, _, value in unit}
        at = {name: position for name, position, _, _ in unit}
        obu_type = fields["obu_type"]
        if obu_type == OBU_SEQUENCE_HEADER:
            order_hint_bits = fields["order_hint_bits_minus_1"] + 1
        if obu_type not in (OBU_FRAME_HEADER, OBU_FRAME):
            out += obu
            continue
        if fields["show_existing_frame"]:
            shown = fields["frame_to_show_map_idx"]
            if slot_types[shown] == KEY_FRAME:
                slot_hints = [slot_hints[shown]] * REFERENCE_SLOTS
                slot_pictures = [slot_pictures[shown]] * REFERENCE_SLOTS
                slot_types = [KEY_FRAME] * REFERENCE_SLOTS
            out += obu
            continue
        if fields.get("frame_refs_short_signaling") == 0:
            coded = [fields[f"ref_frame_idx[{name}]"] for name in range(7)]
            derived = derived_references(
                slot_hints, fields["order_hint"], coded[LAST], coded[GOLDEN], order_hint_bits
            )
            pictures = lambda slots: [slot_pictures[slot] for slot in slots]
            if pictures(coded) == pictures(derived):
                bits = bits_of(obu)
                # byte_alignment() follows the last field of the header
                _, last_position, last_length, _ = unit[-1]
                header_end = next(
                    (
                        position
                        for name, position, _, _ in unit
                        if name in ("zero_bit", "tile_start_and_end_present_flag")
                        and position > at["reduced_tx_set"]
                    ),
                    last_position + last_length,
                )
                start = at["frame_refs_short_signaling"]
                names_end = at["ref_frame_idx[6]"] + 3
                header = (
                    bits[8 * payload_start : start]
                    + f"1{coded[LAST]:03b}{coded[GOLDEN]:03b}"
                    + bits[names_end:header_end]
                )
                assert obu_type == OBU_FRAME, "a tile group in the same OBU"
                header += "0" * (-len(header) % 8)
                tile_group = obu[(header_end + 7) // 8 :]
                payload = int(header, 2).to_bytes(len(header) // 8, "big") + tile_group
                obu = obu[:1] + leb128(len(payload)) + payload
                rewritten += 1
        refreshed = fields.get("refresh_frame_flags", 0xFF)
        for slot in range(REFERENCE_SLOTS):
            if refreshed >> slot & 1:
                slot_hints[slot] = fields["order_hint"]
                slot_pictures[slot] = index
                slot_types[slot] = fields["frame_type"]
        out += obu
    return bytes(out), rewritten


def decoded(path):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", path, "-f", "framemd5", "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def main():
    stream, rewritten = rewrite(SOURCE.read_bytes(), traced_units(SOURCE))
    TARGET.write_bytes(stream)
    if not rewritten or decoded(SOURCE) != decoded(TARGET):
        TARGET.unlink()
        sys.exit("the rewritten stream decodes to other pictures")
    print(f"{rewritten} frame headers rewritten")


main()
