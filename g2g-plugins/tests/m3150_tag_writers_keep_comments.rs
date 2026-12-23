// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, PropValue, Tag, TagList, TagScope};
use g2g_plugins::flactag::FlacTag;
use g2g_plugins::typefind::elementary_audio_caps;
use g2g_plugins::vorbistag::VorbisTag;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const VENDOR: &str = "reference encoder 1.0";
const FIELDS: [&str; 7] = [
    "TITLE=Kept title",
    "ALBUM=Kept album",
    "Artist=First",
    "ARTIST=Second",
    "MYFIELD=no tag has this name",
    "DATE=2020",
    "DESCRIPTION=Kept comment",
];
const COMMENT_BLOCK: u8 = 4;
const LAST_BLOCK: u8 = 0x80;
const VORBIS_COMMENT_MAGIC: &[u8] = b"\x03vorbis";

fn comment_body(fields: &[&str]) -> Vec<u8> {
    let mut body = Vec::new();
    let mut push = |text: &str| {
        body.extend((text.len() as u32).to_le_bytes());
        body.extend(text.as_bytes());
    };
    push(VENDOR);
    let count_at = 4 + VENDOR.len();
    fields.iter().for_each(|field| push(field));
    body.splice(count_at..count_at, (fields.len() as u32).to_le_bytes());
    body
}

fn take_length(rest: &mut &[u8]) -> usize {
    let (length, after) = rest.split_first_chunk::<4>().unwrap();
    *rest = after;
    u32::from_le_bytes(*length) as usize
}

fn take_text(rest: &mut &[u8]) -> String {
    let length = take_length(rest);
    let (text, after) = rest.split_at(length);
    *rest = after;
    String::from_utf8(text.to_vec()).unwrap()
}

// (vendor, fields)
fn read_comment(body: &[u8]) -> (String, Vec<String>) {
    let mut rest = body;
    let vendor = take_text(&mut rest);
    let count = take_length(&mut rest);
    let fields = (0..count).map(|_| take_text(&mut rest)).collect();
    (vendor, fields)
}

async fn written(
    mut element: impl AsyncElement,
    format: AudioFormat,
    tags: &str,
    stream_tags: Option<TagList>,
    bytes: Vec<u8>,
) -> Vec<u8> {
    element
        .set_property("tags", PropValue::Str(tags.into()))
        .unwrap();
    element
        .configure_pipeline(&elementary_audio_caps(format))
        .unwrap();
    let mut out = CollectSink::default();
    let stream_tags = stream_tags.map(|tags| PipelinePacket::Tags {
        tags,
        scope: TagScope::Stream,
    });
    let data =
        PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0));
    for packet in stream_tags.into_iter().chain([data, PipelinePacket::Eos]) {
        element.process(packet, &mut out).await.unwrap();
    }
    out.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .concat()
}

async fn flac_comment(tags: &str, stream_tags: Option<TagList>) -> (String, Vec<String>) {
    const STREAMINFO: [u8; 38] = {
        let mut block = [0; 38];
        // a 34-byte block, 44.1 kHz stereo
        block[3] = 34;
        block[14] = 0x0A;
        block[15] = 0xC4;
        block[16] = 0x42;
        block
    };
    let body = comment_body(&FIELDS);
    let mut stream = b"fLaC".to_vec();
    stream.extend(STREAMINFO);
    stream.push(LAST_BLOCK | COMMENT_BLOCK);
    stream.extend(&(body.len() as u32).to_be_bytes()[1..]);
    stream.extend(body);
    let output = written(FlacTag::new(), AudioFormat::Flac, tags, stream_tags, stream).await;
    let block = output.strip_prefix(b"fLaC").unwrap();
    let block = block.strip_prefix(&STREAMINFO).unwrap();
    assert_eq!(block[0], LAST_BLOCK | COMMENT_BLOCK);
    read_comment(&block[4..])
}

async fn vorbis_comment(tags: &str, stream_tags: Option<TagList>) -> (String, Vec<String>) {
    let mut packet = VORBIS_COMMENT_MAGIC.to_vec();
    packet.extend(comment_body(&FIELDS));
    packet.push(1);
    let output = written(
        VorbisTag::new(),
        AudioFormat::Vorbis,
        tags,
        stream_tags,
        packet,
    )
    .await;
    assert_eq!(output.last(), Some(&1), "the framing bit");
    read_comment(output.strip_prefix(VORBIS_COMMENT_MAGIC).unwrap())
}

#[tokio::test]
async fn setting_one_tag_keeps_the_other_comments() {
    let expected = [
        "TITLE=Kept title",
        "ALBUM=Kept album",
        "MYFIELD=no tag has this name",
        "DATE=2020",
        "DESCRIPTION=Kept comment",
        "ARTIST=Someone",
    ];
    for (vendor, fields) in [
        flac_comment("artist=Someone", None).await,
        vorbis_comment("artist=Someone", None).await,
    ] {
        assert_eq!(vendor, VENDOR);
        assert_eq!(fields, expected);
    }
}

#[tokio::test]
async fn the_property_wins_over_the_stream_and_the_stream_over_the_file() {
    let stream_tags = || {
        let tags = [
            Tag::Artist("From the stream".into()),
            Tag::Album("From the stream".into()),
        ];
        Some(tags.into_iter().collect::<TagList>())
    };
    let expected = [
        "TITLE=Kept title",
        "MYFIELD=no tag has this name",
        "DESCRIPTION=Kept comment",
        "ALBUM=From the stream",
        "ARTIST=Someone",
        "date=2026",
    ];
    for (_, fields) in [
        flac_comment("artist=Someone,date=2026", stream_tags()).await,
        vorbis_comment("artist=Someone,date=2026", stream_tags()).await,
    ] {
        assert_eq!(fields, expected);
    }
}
