// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/tagged_av.rs"]
mod tagged_av;

use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, AudioFormat, ByteStreamEncoding, Caps, Tag, TagList, TagScope};
use g2g_plugins::id3demux::Id3Demux;
use g2g_plugins::id3v2mux::Id3V2Mux;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::rgvolume::{RgGains, RgVolume};
use tagged_av::{
    caps_of, demux, frame, mp4_demuxer, mux, opening_tags, stream_of, tags, Ports, WrittenFile,
    AUDIO, VIDEO,
};

const MP3_BYTES: &[u8] = &[0xAB; 300];

fn replay_gain() -> TagList {
    [
        ("REPLAYGAIN_TRACK_GAIN", "+6.50 dB"),
        ("REPLAYGAIN_TRACK_PEAK", "0.900000"),
        ("REPLAYGAIN_ALBUM_GAIN", "-2.00 dB"),
        ("REPLAYGAIN_ALBUM_PEAK", "0.950000"),
        ("REPLAYGAIN_REFERENCE_LEVEL", "92.00 dB"),
    ]
    .iter()
    .map(|(key, value)| Tag::from_key_value(key, value))
    .collect()
}

fn in_stream(tags: TagList) -> PipelinePacket {
    PipelinePacket::Tags {
        tags,
        scope: TagScope::Stream,
    }
}

async fn mp4_with(tags: TagList) -> Vec<u8> {
    let audio = [in_stream(tags)].into_iter().chain(stream_of(AUDIO));
    let muxer = Mp4MuxN::new(2).with_fragmented(false);
    mux(muxer, vec![stream_of(VIDEO), audio.collect()]).await
}

async fn read_mp4(file: Vec<u8>) -> TagList {
    let mut demuxer = mp4_demuxer(&file);
    let ports = demux(&mut demuxer, ByteStreamEncoding::Mp4, file).await;
    only_stream_tags(&ports[AUDIO])
}

async fn mp3_with(tags: TagList) -> Vec<u8> {
    let mut writer = Id3V2Mux::new();
    writer.configure_pipeline(&caps_of(AUDIO)).unwrap();
    let mut file = WrittenFile::default();
    let audio = frame(MP3_BYTES.to_vec(), 0);
    for packet in [in_stream(tags), audio, PipelinePacket::Eos] {
        writer.process(packet, &mut file).await.unwrap();
    }
    file.0
}

async fn read_mp3(file: Vec<u8>) -> TagList {
    let mut reader = Id3Demux::new();
    reader.configure_pipeline(&caps_of(AUDIO)).unwrap();
    let mut received = Ports::default();
    for packet in [frame(file, 0), PipelinePacket::Eos] {
        reader.process(packet, &mut received).await.unwrap();
    }
    only_stream_tags(&received.0[0])
}

fn only_stream_tags(packets: &[PipelinePacket]) -> TagList {
    let lists = opening_tags(packets);
    let [(list, TagScope::Stream)] = lists.as_slice() else {
        panic!("{lists:?}");
    };
    list.clone()
}

async fn gains_applied(tags: TagList, album_mode: bool) -> RgGains {
    let mut volume = RgVolume::new().with_album_mode(album_mode);
    volume
        .configure_pipeline(&Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        })
        .unwrap();
    volume
        .process(in_stream(tags), &mut Ports::default())
        .await
        .unwrap();
    volume.gains()
}

#[tokio::test]
async fn a_remuxed_file_has_the_same_tags_and_gets_the_same_gain() {
    let original = replay_gain();
    let from_mp4 = read_mp4(mp4_with(original.clone()).await).await;
    let from_mp3 = read_mp3(mp3_with(original.clone()).await).await;
    // the tags read from one container go into the other
    let mp4_to_mp3 = read_mp3(mp3_with(from_mp4.clone()).await).await;
    for remuxed in [from_mp4, from_mp3, mp4_to_mp3] {
        assert_eq!(remuxed, original);
        for album_mode in [true, false] {
            let expected = gains_applied(original.clone(), album_mode).await;
            assert_ne!(expected.target_db, 0.0);
            assert_eq!(gains_applied(remuxed.clone(), album_mode).await, expected);
        }
    }
}

// gst's qtdemux reads the MP4 spelling and ffmpeg writes the ID3 one
#[tokio::test]
async fn the_keys_are_spelled_as_other_tools_spell_them() {
    let gst_spelling = tags(&[Tag::from_key_value("replaygain-track-gain", "-6.5")]);
    let has = |file: &[u8], wanted: &[u8]| file.windows(wanted.len()).any(|bytes| bytes == wanted);
    let mp4 = mp4_with(gst_spelling.clone()).await;
    for part in [
        b"com.apple.iTunes".as_slice(),
        b"replaygain_track_gain",
        b"-6.5 dB",
    ] {
        assert!(has(&mp4, part), "{part:?}");
    }
    let mp3 = mp3_with(gst_spelling).await;
    assert!(has(&mp3, b"TXXX"));
    assert!(has(&mp3, b"REPLAYGAIN_TRACK_GAIN\0-6.5 dB"));
}

#[tokio::test]
async fn a_gain_that_is_no_number_is_not_written() {
    let title = Tag::Title("Song".into());
    let broken = tags(&[
        title.clone(),
        Tag::from_key_value("REPLAYGAIN_TRACK_GAIN", "loud"),
    ]);
    assert_eq!(
        read_mp4(mp4_with(broken.clone()).await).await,
        tags(std::slice::from_ref(&title))
    );
    assert_eq!(read_mp3(mp3_with(broken).await).await, tags(&[title]));
}
