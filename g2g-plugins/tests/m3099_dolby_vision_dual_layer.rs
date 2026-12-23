// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// The base layer is a 160x120 x265 encode with HDR10 colour and top left chroma, the enhancement layer an 80x60
// one with dovi_tool's RPUs injected, and h265_dolby_vision_7.hevc dovi_tool's `mux` of the two
#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use g2g_launch::{launch, written_bytes};
use g2g_plugins::mp4demuxn::forwardable_streams;
use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter};

const SINGLE: &str = "h265_dolby_vision_7.hevc";
const BASE: &str = "h265_dolby_vision_7_base.hevc";
const ENHANCEMENT: &str = "h265_dolby_vision_7_enhancement.hevc";

// profile 7, level 1, an RPU, both layers and compatibility id 6, what GPAC 26.07 writes for SINGLE
const SINGLE_TRACK: [u8; 5] = [1, 0, 0x0E, 0x0F, 0x60];
// the same without the base layer
const ENHANCEMENT_TRACK: [u8; 5] = [1, 0, 0x0E, 0x0E, 0x60];

fn source(name: &str) -> String {
    format!(
        "filesrc location={}/tests/fixtures/{name} ! h265parse",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn scratch(name: &str) -> String {
    format!("{}/m3099_{name}", env!("CARGO_TARGET_TMPDIR"))
}

// two inputs into one muxer, in the order given
fn muxed(inputs: [&str; 2], muxer: &str, name: &str) -> Vec<u8> {
    let path = scratch(name);
    let line = format!(
        "{} ! m.  {} ! m.  {muxer} name=m dolby-vision-profile=7.6 ! filesink location={path}",
        source(inputs[0]),
        source(inputs[1])
    );
    let output = launch(&[], &line);
    assert!(
        output.status.success(),
        "{line}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::read(path).unwrap()
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

// the NAL units but VPS, SPS and PPS, which an MP4 track keeps in its hvcC
fn coded_nals(stream: &[u8]) -> Vec<&[u8]> {
    let starts: Vec<usize> = (0..stream.len() - 3)
        .filter(|&at| stream[at..at + 3] == [0, 0, 1])
        .map(|at| at + 3)
        .collect();
    let ends = starts.iter().skip(1).map(|start| start - 3);
    starts
        .iter()
        .zip(ends.chain([stream.len()]))
        .map(|(&start, end)| {
            // the first zero of a four-byte start code
            let nal = &stream[start..end];
            nal.strip_suffix(&[0]).unwrap_or(nal)
        })
        .filter(|nal| !matches!(nal[0] >> 1, 32..=34))
        .collect()
}

// each track's bytes in the moov
fn tracks(mp4: &[u8]) -> Vec<&[u8]> {
    let starts: Vec<usize> = (0..mp4.len() - 4)
        .filter(|&at| &mp4[at..at + 4] == b"trak")
        .collect();
    starts
        .iter()
        .map(|&at| {
            let size = u32::from_be_bytes(mp4[at - 4..at].try_into().unwrap()) as usize;
            &mp4[at..at - 4 + size]
        })
        .collect()
}

#[test]
fn both_layers_in_one_stream_are_profile_7() {
    let file = written_bytes(&format!("{} ! mp4mux", source(SINGLE)), "m3099_single.mp4");
    assert!(contains(&file, &[b"dvcC", &SINGLE_TRACK[..]].concat()));
    assert!(contains(tracks(&file)[0], b"hvc1"));
}

#[test]
fn an_enhancement_layer_track_refers_to_its_base_layer() {
    for (name, inputs, layout) in [
        ("progressive.mp4", [BASE, ENHANCEMENT], "fragmented=false"),
        ("fragmented.mp4", [ENHANCEMENT, BASE], ""),
    ] {
        let enhancement_index = usize::from(inputs[1] == ENHANCEMENT);
        let base_track_id = 2 - enhancement_index as u32;
        let file = muxed(inputs, &format!("mp4mux {layout}"), name);
        let tracks = tracks(&file);
        let enhancement = tracks[enhancement_index];
        assert!(contains(enhancement, b"dvh1"), "{name}");
        assert!(contains(
            enhancement,
            &[b"dvcC", &ENHANCEMENT_TRACK[..]].concat()
        ));
        let reference = [b"vdep", &base_track_id.to_be_bytes()[..]].concat();
        assert!(contains(enhancement, &reference), "{name}");
        // the base layer is plain HDR10 to every reader
        let base = tracks[1 - enhancement_index];
        assert!(contains(base, b"hvc1") && !contains(base, b"dvcC"));

        assert_eq!(forwardable_streams(&file).len(), 1, "{name}");
        // a track that refers to no other is a stream by itself, whatever its flags are
        let at = file.windows(4).position(|w| w == b"vdep").unwrap();
        let mut unlinked = file.clone();
        unlinked[at..at + 4].copy_from_slice(b"free");
        assert_eq!(forwardable_streams(&unlinked).len(), 2, "{name}");

        let demuxed = |selection: &str| {
            written_bytes(
                &format!("filesrc location={} ! qtdemux {selection}", scratch(name)),
                &format!("m3099_{name}.hevc"),
            )
        };
        let enhancement_id = enhancement_index + 1;
        for (selection, fixture) in [
            (String::from("stream=h265"), BASE),
            (
                format!("stream=h265 track-id={enhancement_id}"),
                ENHANCEMENT,
            ),
        ] {
            let original = written_bytes(&source(fixture), "m3099_parsed.hevc");
            assert!(
                coded_nals(&demuxed(&selection)) == coded_nals(&original),
                "{name} {selection}"
            );
        }
    }
}

#[test]
fn an_enhancement_layer_pid_depends_on_its_base_layer() {
    let ts = muxed([ENHANCEMENT, BASE], "mpegtsmux", "dual.ts");
    let mut demuxer = TsDemuxer::new();
    let mut splitter = TsPacketSplitter::new();
    splitter.push(&ts, &mut demuxer);
    splitter.finish(&mut demuxer);
    let [enhancement, base] = demuxer.streams() else {
        panic!("{:?}", demuxer.streams());
    };
    assert_eq!(enhancement.dolby_vision_base_pid, Some(base.pid));
    // Dolby Vision Streams Within the MPEG-2 Transport Stream Format 1.2, table 3-2 and section 7.2.2
    let mut entry = vec![
        0x06,
        0xE0 | (enhancement.pid >> 8) as u8,
        enhancement.pid as u8,
    ];
    entry.extend([0xF0, 15, 0x05, 4, b'D', b'O', b'V', b'I', 0xB0, 7]);
    entry.extend(&ENHANCEMENT_TRACK[..4]);
    entry.extend((base.pid << 3).to_be_bytes());
    entry.push(ENHANCEMENT_TRACK[4]);
    assert!(contains(&ts, &entry));

    let demuxed = |selection: &str| {
        written_bytes(
            &format!(
                "filesrc location={} ! tsdemux {selection}",
                scratch("dual.ts")
            ),
            "m3099_ts.hevc",
        )
    };
    let parsed = |fixture: &str| written_bytes(&source(fixture), "m3099_ts_parsed.hevc");
    assert!(demuxed("stream=h265") == parsed(BASE));
    let enhancement_pid = format!("stream=h265 pid={}", enhancement.pid);
    assert!(demuxed(&enhancement_pid) == parsed(ENHANCEMENT));
}

#[test]
fn an_enhancement_layer_without_its_base_is_refused() {
    for muxer in ["mp4mux", "mpegtsmux", "matroskamux"] {
        let line = format!(
            "{} ! {muxer} dolby-vision-profile=7.6 ! fakesink",
            source(ENHANCEMENT)
        );
        assert!(!launch(&[], &line).status.success(), "{muxer}");
    }
}
