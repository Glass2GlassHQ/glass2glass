// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::Frame;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, FrameTiming, PipelinePacket, PropValue,
};
use g2g_plugins::mkvdemux::MkvDemux;
use g2g_plugins::typefind::elementary_audio_caps;
use g2g_plugins::vorbisparse::VorbisParse;

mod ffprobe;
mod parserfeed;
use ffprobe::fixture_path;
use parserfeed::collect_sink::{feed_in_chunks, CollectSink};
use parserfeed::{run_line, slashed, Captured};

// ffmpeg's fate-suite mkv/xiph_lacing.mka, 44.1 kHz stereo with a millisecond timestamp per block
const LACED: &str = "vorbis_xiph_laced.mka";
const HEADER_PACKETS: usize = 3;

async fn matroska_packets() -> Vec<PipelinePacket> {
    let mut demux = MkvDemux::new();
    demux
        .set_property("stream", PropValue::Str("vorbis".into()))
        .unwrap();
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    let file = std::fs::read(fixture_path(LACED)).unwrap();
    feed_in_chunks(&mut demux, &file, &mut sink).await;
    sink.packets
}

async fn parse(packets: Vec<PipelinePacket>) -> Captured {
    let mut parser = VorbisParse::new();
    parser
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Vorbis))
        .unwrap();
    let mut out = CollectSink::default();
    for packet in packets {
        parser.process(packet, &mut out).await.unwrap();
    }
    out.into()
}

#[tokio::test]
async fn matroska_packets_get_sample_accurate_times() {
    let out = parse(matroska_packets().await).await;
    assert_eq!(
        out.caps,
        [Caps::Audio {
            format: AudioFormat::Vorbis,
            channels: 2,
            sample_rate: 44_100,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }]
    );
    let audio = &out.frames[HEADER_PACKETS..];
    // gst vorbisparse's durations: nothing, short after long, then long blocks of 2048
    let samples = [
        0, 576, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 576,
    ];
    for (frame, samples) in audio.iter().zip(samples) {
        assert_eq!(frame.timing.duration_ns, ticks_to_ns(samples, 44_100));
    }
    // ffprobe's pts of the second packet
    let base_ns = audio[1].timing.pts_ns;
    assert!(base_ns.abs_diff(2_902_000) < 1_000, "{base_ns}");
    for pair in audio[1..].windows(2) {
        let end_ns = pair[0].timing.pts_ns + pair[0].timing.duration_ns;
        assert!(pair[1].timing.pts_ns.abs_diff(end_ns) <= 1);
    }
    let last_ns = audio.last().unwrap().timing.pts_ns;
    assert!(last_ns.abs_diff(991_194_000) < 2_000_000, "{last_ns}");
}

#[tokio::test]
async fn a_gap_in_the_stream_stays_a_gap() {
    const GAP_NS: u64 = 500_000_000;
    let mut packets = matroska_packets().await;
    for packet in packets.iter_mut().rev().take(10) {
        if let PipelinePacket::DataFrame(frame) = packet {
            frame.timing.pts_ns += GAP_NS;
        }
    }
    let out = parse(packets).await;
    let jumps: Vec<u64> = out.frames[HEADER_PACKETS + 1..]
        .windows(2)
        .map(|pair| {
            pair[1]
                .timing
                .pts_ns
                .saturating_sub(pair[0].timing.pts_ns + pair[0].timing.duration_ns)
        })
        .filter(|jump_ns| *jump_ns > 1)
        .collect();
    assert_eq!(jumps.len(), 1, "{jumps:?}");
    assert!(jumps[0].abs_diff(GAP_NS) < 2_000_000, "{jumps:?}");
}

#[tokio::test]
async fn untimed_packets_count_from_zero_and_keep_a_shortened_end() {
    let mut packets: Vec<PipelinePacket> = matroska_packets().await;
    for packet in &mut packets {
        if let PipelinePacket::DataFrame(frame) = packet {
            frame.timing = FrameTiming::default();
        }
    }
    if let Some(PipelinePacket::DataFrame(last)) = packets
        .iter_mut()
        .rev()
        .find(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
    {
        last.timing.duration_ns = 1_000;
    }
    let out = parse(packets).await;
    let audio: &[Frame] = &out.frames[HEADER_PACKETS..];
    // gst vorbisparse's timestamps on the same packets
    let starts: Vec<u64> = audio[..5].iter().map(|f| f.timing.pts_ns).collect();
    assert_eq!(
        starts,
        [0, 0, 576, 1600, 2624].map(|n| ticks_to_ns(n, 44_100))
    );
    assert_eq!(audio.last().unwrap().timing.duration_ns, 1_000);
}

#[tokio::test]
async fn a_remux_from_matroska_to_ogg_runs() {
    let ogg = std::env::temp_dir().join(format!("g2g_m2982_{}.ogg", std::process::id()));
    run_line(&format!(
        "filesrc location=\"{}\" ! matroskademux stream=vorbis ! vorbisparse ! oggmux ! filesink location=\"{}\"",
        slashed(&fixture_path(LACED)),
        slashed(&ogg)
    ))
    .await;
    let bytes = std::fs::read(&ogg).unwrap();
    std::fs::remove_file(&ogg).unwrap();
    // the granule position of the last page is the stream's sample count
    let last_page = bytes.windows(4).rposition(|w| w == b"OggS").unwrap();
    let granule = u64::from_le_bytes(bytes[last_page + 6..last_page + 14].try_into().unwrap());
    // gst vorbisparse's end of the last packet, 989.750567 ms + 13.061224 ms
    assert_eq!(ticks_to_ns(granule, 44_100).div_ceil(1_000), 1_002_812);
}
