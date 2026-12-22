#!/usr/bin/env python3
# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# usage: caption-fixtures.py <output directory>, with GStreamer's x264enc, x265enc and closedcaption plugins installed

import sys
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstApp, GstVideo

WIDTH, HEIGHT, FRAMES_PER_SECOND = 64, 48, 25
FRAME_COUNT = 50
CC_DATA = GstVideo.VideoCaptionType.CEA708_RAW
CEA608_FIELD_1 = 0xFC
ENCODERS = {
    "h264": "x264enc bframes=3 b-adapt=false key-int-max=20 option-string=scenecut=0",
    "h265": "x265enc key-int-max=20",
}

RESUME_CAPTION_LOADING = (0x14, 0x20)
ERASE_NON_DISPLAYED = (0x14, 0x2E)
ROW_15 = (0x14, 0x70)
END_OF_CAPTION = (0x14, 0x2F)
ERASE_DISPLAYED = (0x14, 0x2C)
PADDING = (0, 0)
TEXT = "B-FRAMES ARE SHOWN IN ORDER"


def with_odd_parity(byte):
    return byte if byte.bit_count() % 2 else byte | 0x80


# one CEA-608 byte pair per displayed frame
def pop_on_caption():
    text = TEXT.encode().ljust(len(TEXT) + len(TEXT) % 2, b"\0")
    pairs = [PADDING] * 2
    for command in (RESUME_CAPTION_LOADING, ERASE_NON_DISPLAYED, ROW_15):
        pairs += [command] * 2
    pairs += zip(text[::2], text[1::2])
    pairs += [END_OF_CAPTION] * 2 + [PADDING] * 12 + [ERASE_DISPLAYED] * 2
    pairs += [PADDING] * (FRAME_COUNT - len(pairs))
    return [bytes([CEA608_FIELD_1, *map(with_odd_parity, pair)]) for pair in pairs]


def picture(index):
    luma = bytes((x * (1 + index % 3) + y + 4 * index) & 0xFF for y in range(HEIGHT) for x in range(WIDTH))
    buffer = Gst.Buffer.new_wrapped(luma + bytes([128]) * (WIDTH * HEIGHT // 2))
    buffer.pts = index * Gst.SECOND // FRAMES_PER_SECOND
    buffer.duration = Gst.SECOND // FRAMES_PER_SECOND
    return buffer


def pull_all(description, buffers):
    pipeline = Gst.parse_launch(f"appsrc name=source format=time max-bytes=0 {description} ! appsink name=sink sync=false")
    pipeline.set_state(Gst.State.PLAYING)
    source, sink = pipeline.get_by_name("source"), pipeline.get_by_name("sink")
    for buffer in buffers:
        source.push_buffer(buffer)
    source.end_of_stream()
    pulled = []
    while sample := sink.pull_sample():
        pulled.append(sample.get_buffer())
    error = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
    pipeline.set_state(Gst.State.NULL)
    if error:
        raise RuntimeError(error.parse_error())
    return pulled


def contents(buffer):
    return buffer.extract_dup(0, buffer.get_size())


def main(output_directory):
    Gst.init(None)
    captions = pop_on_caption()
    raw = f"caps=video/x-raw,format=I420,width={WIDTH},height={HEIGHT},framerate={FRAMES_PER_SECOND}/1"
    for codec, encoder in ENCODERS.items():
        byte_stream = f"video/x-{codec},stream-format=byte-stream,alignment=au"
        encoded = pull_all(
            f"{raw} ! {encoder} ! {codec}parse ! {byte_stream}",
            [picture(index) for index in range(FRAME_COUNT)],
        )
        first_pts = min(buffer.pts for buffer in encoded)
        display_order = [round((buffer.pts - first_pts) * FRAMES_PER_SECOND / Gst.SECOND) for buffer in encoded]
        print(codec, "decode order", display_order)

        def in_order(caption_indexes):
            units = []
            for buffer, index in zip(encoded, caption_indexes):
                unit = Gst.Buffer.new_wrapped(contents(buffer))
                unit.pts, unit.dts = buffer.pts, buffer.dts
                GstVideo.buffer_add_video_caption_meta(unit, CC_DATA, captions[index])
                units.append(unit)
            return units

        caps = f"caps={byte_stream},width={WIDTH},height={HEIGHT},framerate={FRAMES_PER_SECOND}/1"
        inserted = pull_all(f"{caps} ! {codec}ccinserter", in_order(display_order))
        shuffled = pull_all(f"{caps} ! {codec}ccinserter caption-meta-order=display", in_order(range(FRAME_COUNT)))
        stream = b"".join(map(contents, inserted))
        assert stream == b"".join(map(contents, shuffled))
        extracted = pull_all(f"{caps} ! {codec}parse ! {codec}ccextractor", inserted)
        assert list(map(contents, extracted)) == captions
        name = f"{codec}_{WIDTH}x{HEIGHT}_{FRAMES_PER_SECOND}fps_bframes_cea608_gst"
        Path(output_directory, f"{name}.{codec}").write_bytes(stream)
        Path(output_directory, f"{name}_uncaptioned.{codec}").write_bytes(b"".join(map(contents, encoded)))
    Path(output_directory, "bframes_cea608_gst.cc_data").write_bytes(b"".join(captions))


main(sys.argv[1])
