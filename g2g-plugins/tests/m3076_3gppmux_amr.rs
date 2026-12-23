// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, CodecTag, Frame, FrameTiming, G2gError, MultiInputElement,
    PipelineClock, PipelinePacket, TagNamespace,
};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::registry::default_registry;

#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;
use mxf_klvs::Written;

const NARROWBAND: &str = "amr_nb_440hz_11frames.amr";
const WIDEBAND: &str = "amr_wb_440hz_10frames.amr";

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g-m3076-{}-{name}", std::process::id()))
}

async fn run(line: &str) -> Result<(), G2gError> {
    let graph = parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4).await.map(|_| ())
}

fn contains(bytes: &[u8], wanted: &[u8]) -> bool {
    bytes.windows(wanted.len()).any(|window| window == wanted)
}

#[tokio::test]
async fn amr_tracks_have_a_damr_box() {
    // 3GPP TS 26.244 6.7: every mode and comfort noise is 0x81FF for AMR and 0x83FF for AMR-WB
    let cases = [
        (NARROWBAND, b"samr", 6, [0x81, 0xFF], 8_000u32),
        (WIDEBAND, b"sawb", 9, [0x83, 0xFF], 16_000),
    ];
    for (source, fourcc, magic_len, modes, rate) in cases {
        let muxed = temp_path(source);
        let source = fixture(source);
        run(&format!(
            "filesrc location={source} ! amrparse ! 3gppmux ! filesink location={}",
            muxed.display()
        ))
        .await
        .unwrap();
        let file = std::fs::read(&muxed).unwrap();
        let mut entry = vec![0, 0, 0, 53];
        entry.extend(fourcc);
        entry.extend([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
        entry.extend([0, 1, 0, 16, 0, 0, 0, 0]);
        entry.extend((rate << 16).to_be_bytes());
        entry.extend([0, 0, 0, 17]);
        entry.extend(b"damr");
        entry.extend([0, 0, 0, 0, 0, modes[0], modes[1], 0, 1]);
        assert!(contains(&file, &entry));

        let frames = &std::fs::read(source).unwrap()[magic_len..];
        assert!(contains(&file, frames));
        std::fs::remove_file(&muxed).unwrap();
    }
}

#[tokio::test]
async fn a_remuxed_track_keeps_its_damr_box() {
    // qtdemux sends the track's sample entry first: this damr box allows mode 7 alone, two frames a sample
    let stated = [b'T', b'E', b'S', b'T', 3, 0, 0x80, 0, 2];
    let mut entry = vec![0; 8 + 28];
    entry[4..8].copy_from_slice(b"samr");
    entry.extend([0, 0, 0, 17]);
    entry.extend(b"damr");
    entry.extend(stated);
    let speech = std::fs::read(fixture(NARROWBAND)).unwrap()[6..70].to_vec();

    let mut mux = Mp4MuxN::three_gpp(1);
    mux.configure_pipeline(
        0,
        &Caps::Audio {
            format: AudioFormat::Tagged(CodecTag {
                namespace: TagNamespace::Mov,
                tag: u32::from_le_bytes(*b"samr"),
            }),
            channels: 1,
            sample_rate: 8_000,
            channel_layout: ChannelLayout::UNSPECIFIED,
        },
    )
    .unwrap();
    let mut written = Written::default();
    for packet in [entry.clone(), speech.clone()] {
        let frame = Frame::from_system_bytes(packet, FrameTiming::default(), 0);
        mux.process(0, PipelinePacket::DataFrame(frame), &mut written)
            .await
            .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut written)
        .await
        .unwrap();
    assert!(contains(
        &written.0,
        &[b"damr".as_slice(), &stated].concat()
    ));
    assert!(contains(
        &written.0,
        &[b"mdat".as_slice(), &speech].concat()
    ));
}

#[tokio::test]
async fn amr_is_refused_outside_a_3gpp_file() {
    let source = fixture(NARROWBAND);
    let line = |mux: &str| format!("filesrc location={source} ! amrparse ! {mux} ! fakesink");
    assert!(run(&line("mp4mux")).await.is_err());
    assert!(run(&line("3gppmux")).await.is_ok());
}
