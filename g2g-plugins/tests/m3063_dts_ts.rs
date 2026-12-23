// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, MultiInputElement};
use g2g_launch::written_bytes;
use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter, STREAM_TYPE_DTS};
use g2g_plugins::tsmuxn::TsMux;
use g2g_plugins::typefind::elementary_audio_caps;
use hls_mux_fixture::{frame, CaptureSink};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn read(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURES}/{name}")).unwrap()
}

fn demuxed(path: &str, output: &str) -> Vec<u8> {
    written_bytes(
        &format!("filesrc location={path} ! tsdemux stream=dts ! dcaparse"),
        output,
    )
}

fn stream_types(ts: &[u8]) -> Vec<u8> {
    let mut demuxer = TsDemuxer::new();
    let mut splitter = TsPacketSplitter::new();
    splitter.push(ts, &mut demuxer);
    splitter.finish(&mut demuxer);
    demuxer
        .streams()
        .iter()
        .map(|stream| stream.stream_type)
        .collect()
}

#[test]
fn the_dts_of_an_ffmpeg_transport_stream_comes_out_whole() {
    let source = read("dts_stereo_48000.dts");
    for name in ["dts_stereo_48000.ts", "dts_stereo_48000.m2ts"] {
        let carried = demuxed(&format!("{FIXTURES}/{name}"), &format!("m3063_{name}.dts"));
        assert!(carried == source, "{name}");
    }
}

#[test]
fn a_blu_ray_dts_hd_stream_type_is_dts_and_not_scte_35() {
    const DTS_ENTRY: [u8; 5] = [0x82, 0xF1, 0x00, 0xF0, 0x00];
    let mut m2ts = read("dts_stereo_48000.m2ts");
    let at = m2ts
        .windows(DTS_ENTRY.len())
        .position(|window| window == DTS_ENTRY)
        .expect("ffmpeg's PMT entry");
    m2ts[at] = 0x86;
    assert_eq!(stream_types(&m2ts), [STREAM_TYPE_DTS]);
}

#[tokio::test]
async fn a_dts_hd_extension_in_its_own_pes_joins_its_core_again() {
    const CORE_LEN: usize = 1792;
    const FRAME_LENS: [usize; 3] = [1892, 1896, 1900];
    const FRAME_NS: u64 = 10_666_667;
    let source = read("dts_stereo_48000_hd.dts");
    let mut mux = TsMux::new(1);
    mux.configure_pipeline(0, &elementary_audio_caps(AudioFormat::Dts))
        .unwrap();
    let mut sink = CaptureSink::default();
    let mut rest = source.as_slice();
    for (index, frame_len) in FRAME_LENS.into_iter().enumerate() {
        let (dts_frame, following) = rest.split_at(frame_len);
        rest = following;
        let pts_ns = index as u64 * FRAME_NS;
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            ..FrameTiming::default()
        };
        for part in [&dts_frame[..CORE_LEN], &dts_frame[CORE_LEN..]] {
            mux.process(0, frame(part.to_vec(), timing), &mut sink)
                .await
                .unwrap();
        }
    }
    mux.process(0, PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let ts = sink
        .frames
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect::<Vec<u8>>();
    assert_eq!(stream_types(&ts), [STREAM_TYPE_DTS]);
    let path = format!("{}/m3063_hd.ts", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, ts).unwrap();
    assert!(demuxed(&path, "m3063_hd.dts") == source);
}
