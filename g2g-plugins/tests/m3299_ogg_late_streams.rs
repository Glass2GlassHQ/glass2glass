// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{ByteStreamEncoding, MultiOutputElement};
use g2g_plugins::ogg::OggCodec;
use g2g_plugins::oggdemux::{OggDemuxN, OggPort};

#[path = "common/demux_ports.rs"]
mod demux_ports;
use demux_ports::Port;

const MS: u64 = 1_000_000;

async fn demuxed(file: &[u8], codecs: &[OggCodec]) -> Vec<Port> {
    let ports = codecs.iter().enumerate();
    let ports = ports.map(|(slot, codec)| OggPort::new(slot, *codec));
    let mut demux = OggDemuxN::new(ports.collect());
    demux.configure_liveness(false);
    demux_ports::play(demux, ByteStreamEncoding::Ogg, file, None, 0).await
}

// ffmpeg -itsoffset 10.2 -i <testsrc2 64x48 25 fps, 0.8 s> -itsoffset 10 -i <sine, 1 s> -c:v libvpx -c:a libvorbis v.mkv, then -copyts -i v.mkv -c copy -copyts
#[tokio::test]
async fn streams_that_start_late_keep_their_times() {
    let file = include_bytes!("fixtures/ogg_vp8_late_vorbis.ogg");
    let ports = demuxed(file, &[OggCodec::Vp8, OggCodec::Vorbis]).await;
    let [video, audio] = &ports[..] else {
        unreachable!("two ports");
    };
    assert_eq!(video.pts_ns[0], 10_200 * MS);
    const VORBIS_HEADERS: usize = 3;
    let audio_start_ns = audio.pts_ns[VORBIS_HEADERS];
    assert!((9_980 * MS..=10_000 * MS).contains(&audio_start_ns));
    // running time starts at the stream that starts first
    assert_eq!(video.segment, audio.segment);
    assert_eq!(video.segment.start, audio_start_ns);
}

// ffmpeg -i <testsrc2 64x48 25 fps, 0.8 s> -itsoffset 0.2 -i <sine, 0.8 s> -c:v libtheora -c:a libopus
#[tokio::test]
async fn sound_that_starts_after_the_picture_does_so_from_ogg() {
    let file = include_bytes!("fixtures/ogg_theora_late_opus.ogg");
    let ports = demuxed(file, &[OggCodec::Theora, OggCodec::Opus]).await;
    let [video, audio] = &ports[..] else {
        unreachable!("two ports");
    };
    const OPUS_HEADERS: usize = 1;
    // the three header packets go ahead of the first picture
    assert_eq!(video.pts_ns[..4], [0; 4]);
    assert!(video.pts_ns.iter().all(|pts_ns| pts_ns % (40 * MS) == 0));
    assert!((180 * MS..=200 * MS).contains(&audio.pts_ns[OPUS_HEADERS]));
}

// ffmpeg -i <sine, 2.6 s> -af aselect=not(between(t\,1.3\,1.899)) into Matroska, then -c copy
#[tokio::test]
async fn a_gap_in_the_sound_stays_where_gst_puts_it() {
    const LONGEST_PACKET_NS: u64 = 25 * MS;
    // gst counts the 6.5 ms Opus pre-skip off its times
    const TOLERANCE_NS: u64 = 7 * MS;
    // the times gst's oggdemux gives the packets on both sides of the gap and the last one
    let files = [
        (
            &include_bytes!("fixtures/ogg_opus_gap.ogg")[..],
            OggCodec::Opus,
            [1_354 * MS, 1_992 * MS, 2_592 * MS],
        ),
        (
            &include_bytes!("fixtures/ogg_flac_gap.ogg")[..],
            OggCodec::Flac,
            [1_343 * MS, 1_984 * MS, 2_581 * MS],
        ),
    ];
    for (file, codec, gst_ns) in files {
        let ports = demuxed(file, &[codec]).await;
        let pts_ns = &ports[0].pts_ns;
        let gaps: Vec<(u64, u64)> = pts_ns
            .windows(2)
            .map(|pair| (pair[0], pair[1]))
            .filter(|(before, after)| after - before > LONGEST_PACKET_NS)
            .collect();
        let [(before_ns, after_ns)] = gaps[..] else {
            panic!("{codec:?}: one gap, not {gaps:?}");
        };
        let times_ns = [before_ns, after_ns, *pts_ns.last().unwrap()];
        for (time_ns, gst_ns) in times_ns.into_iter().zip(gst_ns) {
            assert!(
                time_ns.abs_diff(gst_ns) < TOLERANCE_NS,
                "{codec:?}: {times_ns:?}"
            );
        }
    }
}
