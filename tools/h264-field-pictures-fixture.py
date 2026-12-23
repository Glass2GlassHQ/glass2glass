#!/usr/bin/env python3
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# usage: tools/h264-field-pictures-fixture.py pairs|lone-top|lone-bottom <output.h264>
# x264 codes no field pictures, so this writes a PAFF stream: PCM intra blocks, then motion without residuals
# lone-top and lone-bottom leave out one field of every frame after the first
# the checksums beside it are from ffmpeg -threads 1 -i <output.h264> -fps_mode passthrough -f framemd5 <output.h264>.framemd5
# ffmpeg drops lone fields when it decodes frames on several threads

import random
import sys

WIDTH_IN_MBS = 6
HEIGHT_IN_MBS = 4
LOG2_MAX_FRAME_NUM = 4
LOG2_MAX_POC_LSB = 6
MAX_NUM_REF_FRAMES = 4
MAX_ACTIVE_REFERENCES = 4
MAIN_PROFILE = 77
LEVEL_3 = 30

NAL_SLICE = 1
NAL_IDR_SLICE = 5
NAL_SPS = 7
NAL_PPS = 8

FRAME, TOP, BOTTOM = "frame", "top", "bottom"
SLICE_TYPES = {"P": 0, "B": 1, "I": 2}
I_PCM_MB_TYPE = 25
# mb_type of a 16x16 block predicted from list 0, list 1 and both
P_L0_16X16 = 0
B_16X16_LISTS = {1: (0,), 2: (1,), 3: (0, 1)}


class BitWriter:
    def __init__(self):
        self.bits = []

    def u(self, value, count):
        self.bits += [(value >> shift) & 1 for shift in reversed(range(count))]

    def ue(self, value):
        length = (value + 1).bit_length()
        self.u(0, length - 1)
        self.u(value + 1, length)

    def se(self, value):
        self.ue(2 * value - 1 if value > 0 else -2 * value)

    def te(self, value, largest):
        if largest > 1:
            self.ue(value)
        elif largest == 1:
            self.u(1 - value, 1)

    def align(self, stop_bit):
        if stop_bit:
            self.u(1, 1)
        while len(self.bits) % 8:
            self.u(0, 1)

    def nal(self, reference_idc, unit_type):
        self.align(stop_bit=True)
        rbsp = [
            int("".join(map(str, self.bits[start : start + 8])), 2)
            for start in range(0, len(self.bits), 8)
        ]
        payload = bytearray()
        zeros = 0
        for byte in rbsp:
            if zeros >= 2 and byte <= 3:
                payload.append(3)
                zeros = 0
            payload.append(byte)
            zeros = zeros + 1 if byte == 0 else 0
        return b"\0\0\0\1" + bytes([reference_idc << 5 | unit_type]) + bytes(payload)


def sequence_parameter_set():
    writer = BitWriter()
    writer.u(MAIN_PROFILE, 8)
    writer.u(0, 8)
    writer.u(LEVEL_3, 8)
    writer.ue(0)  # seq_parameter_set_id
    writer.ue(LOG2_MAX_FRAME_NUM - 4)
    writer.ue(0)  # pic_order_cnt_type
    writer.ue(LOG2_MAX_POC_LSB - 4)
    writer.ue(MAX_NUM_REF_FRAMES)
    writer.u(0, 1)  # gaps_in_frame_num_value_allowed_flag
    writer.ue(WIDTH_IN_MBS - 1)
    writer.ue(HEIGHT_IN_MBS // 2 - 1)
    writer.u(0, 1)  # frame_mbs_only_flag
    writer.u(0, 1)  # mb_adaptive_frame_field_flag
    writer.u(1, 1)  # direct_8x8_inference_flag
    writer.u(0, 1)  # frame_cropping_flag
    writer.u(0, 1)  # vui_parameters_present_flag
    return writer.nal(3, NAL_SPS)


def picture_parameter_set():
    writer = BitWriter()
    writer.ue(0)  # pic_parameter_set_id
    writer.ue(0)  # seq_parameter_set_id
    writer.u(0, 1)  # entropy_coding_mode_flag
    writer.u(1, 1)  # bottom_field_pic_order_in_frame_present_flag
    writer.ue(0)  # num_slice_groups_minus1
    writer.ue(0)  # num_ref_idx_l0_default_active_minus1
    writer.ue(0)  # num_ref_idx_l1_default_active_minus1
    writer.u(0, 1)  # weighted_pred_flag
    writer.u(0, 2)  # weighted_bipred_idc
    writer.se(0)  # pic_init_qp_minus26
    writer.se(0)  # pic_init_qs_minus26
    writer.se(0)  # chroma_qp_index_offset
    writer.u(1, 1)  # deblocking_filter_control_present_flag
    writer.u(0, 1)  # constrained_intra_pred_flag
    writer.u(0, 1)  # redundant_pic_cnt_present_flag
    return writer.nal(3, NAL_PPS)


def pcm_macroblock(writer, column, row, generator):
    writer.align(stop_bit=False)
    for y in range(16):
        for x in range(16):
            slope = 40 + 2 * (16 * column + x) + (16 * row + y)
            writer.u(min(slope + generator.randrange(24), 235), 8)
    for base in (90, 160):
        for y in range(8):
            for x in range(8):
                writer.u(base + (8 * column + x) // 2 + y, 8)


def inter_macroblocks(writer, kind, macroblocks, active, generator):
    skipped = 0
    for _ in range(macroblocks):
        if generator.random() < 0.3:
            skipped += 1
            continue
        writer.ue(skipped)
        skipped = 0
        if kind == "P":
            writer.ue(P_L0_16X16)
            lists = (0,)
        else:
            mb_type = generator.randint(1, 3)
            writer.ue(mb_type)
            lists = B_16X16_LISTS[mb_type]
        for _ in lists:
            writer.te(generator.randrange(active), active - 1)
        for _ in lists:
            writer.se(generator.randint(-9, 9))
            writer.se(generator.randint(-7, 7))
        writer.ue(0)  # coded_block_pattern, no residual
    if skipped:
        writer.ue(skipped)


def picture(
    kind,
    structure,
    frame_num,
    order_count,
    active=1,
    reference=True,
    idr=False,
    operations=(),
    spatial_direct=False,
    seed=0,
):
    generator = random.Random(seed)
    writer = BitWriter()
    writer.ue(0)  # first_mb_in_slice
    writer.ue(SLICE_TYPES[kind])
    writer.ue(0)  # pic_parameter_set_id
    writer.u(frame_num, LOG2_MAX_FRAME_NUM)
    writer.u(structure != FRAME, 1)
    if structure != FRAME:
        writer.u(structure == BOTTOM, 1)
    if idr:
        writer.ue(0)  # idr_pic_id
    writer.u(order_count, LOG2_MAX_POC_LSB)
    if structure == FRAME:
        writer.se(1)  # delta_pic_order_cnt_bottom
    if kind == "B":
        writer.u(spatial_direct, 1)
    if kind != "I":
        writer.u(1, 1)  # num_ref_idx_active_override_flag
        writer.ue(active - 1)
        if kind == "B":
            writer.ue(active - 1)
            writer.u(0, 1)  # ref_pic_list_modification_flag_l1
        writer.u(0, 1)  # ref_pic_list_modification_flag_l0
    if reference and idr:
        writer.u(0, 2)
    elif reference:
        writer.u(bool(operations), 1)
        for operation in operations:
            for value in operation:
                writer.ue(value)
        if operations:
            writer.ue(0)
    writer.se(0)  # slice_qp_delta
    writer.ue(0)  # disable_deblocking_filter_idc
    writer.se(0)
    writer.se(0)
    rows = HEIGHT_IN_MBS if structure == FRAME else HEIGHT_IN_MBS // 2
    if kind == "I":
        for index in range(WIDTH_IN_MBS * rows):
            writer.ue(I_PCM_MB_TYPE)
            pcm_macroblock(writer, index % WIDTH_IN_MBS, index // WIDTH_IN_MBS, generator)
    else:
        inter_macroblocks(writer, kind, WIDTH_IN_MBS * rows, active, generator)
    return writer.nal(2 if reference else 0, NAL_IDR_SLICE if idr else NAL_SLICE)


def difference_of_pic_nums_minus1(frame_num, target_frame_num, same_parity):
    return 2 * (frame_num - target_frame_num) - (1 if same_parity else 0)


def lone_fields(parity):
    bottom = parity == BOTTOM
    yield picture("I", TOP, 0, 0, idr=True, seed=21)
    yield picture("P", BOTTOM, 0, 1, active=1, seed=22)
    yield picture("P", parity, 1, 2 + bottom, active=2, seed=23)
    yield picture("P", parity, 2, 4 + bottom, active=3, seed=24)
    yield picture("P", parity, 3, 8 + bottom, active=3, seed=25)
    yield picture("B", parity, 4, 6 + bottom, active=3, reference=False, seed=26)
    yield picture("P", parity, 4, 10 + bottom, active=3, reference=False, seed=27)


def field_pairs():
    yield picture("I", TOP, 0, 0, idr=True, seed=1)
    yield picture("P", BOTTOM, 0, 1, active=1, seed=2)
    # shown fourth, two B frames before it
    yield picture("P", TOP, 1, 6, active=2, seed=3)
    yield picture("P", BOTTOM, 1, 7, active=3, seed=4)
    yield picture("B", TOP, 2, 2, active=2, reference=False, seed=5)
    yield picture("B", BOTTOM, 2, 3, active=2, reference=False, seed=6)
    yield picture("B", TOP, 2, 4, active=2, reference=False, spatial_direct=True, seed=7)
    yield picture("B", BOTTOM, 2, 5, active=2, reference=False, spatial_direct=True, seed=8)
    # a frame picture that references decoded fields
    yield picture("P", FRAME, 2, 8, active=2, seed=9)
    # bottom field first, both fields of frame 1 become long-term and a field of frame 0 goes
    long_term = [
        (4, 1),
        (3, difference_of_pic_nums_minus1(3, 1, same_parity=True), 0),
        (3, difference_of_pic_nums_minus1(3, 1, same_parity=False), 0),
        (1, difference_of_pic_nums_minus1(3, 0, same_parity=True)),
    ]
    yield picture("P", BOTTOM, 3, 10, active=4, operations=long_term, seed=10)
    yield picture("P", TOP, 3, 11, active=4, seed=11)
    yield picture("P", TOP, 4, 12, active=4, seed=12)
    yield picture("P", BOTTOM, 4, 13, active=4, seed=13)
    # the window drops frame 2
    yield picture("P", TOP, 5, 14, active=4, seed=14)
    yield picture("P", BOTTOM, 5, 15, active=4, seed=15)


STREAMS = {
    "pairs": field_pairs,
    "lone-top": lambda: lone_fields(TOP),
    "lone-bottom": lambda: lone_fields(BOTTOM),
}


def main():
    with open(sys.argv[2], "wb") as output:
        output.write(sequence_parameter_set() + picture_parameter_set())
        for unit in STREAMS[sys.argv[1]]():
            output.write(unit)


main()
