// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

use std::path::{Path, PathBuf};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{G2gError, PipelineClock};
use g2g_plugins::mpd::{parse, Mpd, PropertyDescriptor, Representation, SegmentSource};
use g2g_plugins::registry::default_registry;

// tools/h265-tiles-fixture.sh: ten frames, an IDR every fifth, a non-uniform 2x2 grid
const FIXTURE: &str = "h265_320x192_tiles_2x2.hevc";
const PICTURE: [u16; 2] = [320, 192];
const TILE_REGIONS: [[u16; 4]; 4] = [
    [0, 0, 192, 128],
    [192, 0, 128, 128],
    [0, 128, 192, 64],
    [192, 128, 128, 64],
];
const FRAMES: u32 = 10;
const SEGMENTS: usize = 2;
const SRD_SCHEME: &str = "urn:mpeg:dash:srd:2014";
const FULL_BOX_HEADER: usize = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn boxes(mut data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut children = Vec::new();
    while data.len() >= 8 {
        let size = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[4..8].try_into().unwrap();
        children.push((kind, &data[8..size]));
        data = &data[size..];
    }
    children
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
    boxes(data)
        .into_iter()
        .find(|(found, _)| found == kind)
        .map(|(_, payload)| payload)
        .unwrap()
}

fn be32(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(data[at..at + 4].try_into().unwrap())
}

fn srd(value: String) -> Vec<PropertyDescriptor> {
    vec![PropertyDescriptor {
        scheme_id_uri: String::from(SRD_SCHEME),
        value: Some(value),
    }]
}

fn work_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("g2g-m2837-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

async fn package_tiles(
    dir: &Path,
    mux_properties: &str,
    sink_properties: &str,
) -> Result<(), G2gError> {
    let fixture = format!("{}/tests/fixtures/{FIXTURE}", env!("CARGO_MANIFEST_DIR"));
    let branches: String = (0..=TILE_REGIONS.len())
        .map(|port| format!(" s.src_{port} ! m."))
        .collect();
    let line = format!(
        "filesrc location={fixture} ! h265parse ! h265tilesplit name=s{branches} \
         mp4mux name=m {mux_properties} ! dashsink mpd-root-path={} target-duration=0 {sink_properties}",
        dir.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4).await.map(drop)
}

fn read_mpd(dir: &Path) -> Mpd {
    parse(&std::fs::read_to_string(dir.join("dash.mpd")).unwrap()).unwrap()
}

// the track ids of every moof in a run of fragments, and their summed sample count
fn fragment_tracks_and_samples(media: &[u8]) -> (Vec<u32>, u32) {
    let mut track_ids = Vec::new();
    let mut samples = 0;
    for (kind, payload) in boxes(media) {
        if &kind != b"moof" {
            continue;
        }
        let traf = child(payload, b"traf");
        track_ids.push(be32(child(traf, b"tfhd"), FULL_BOX_HEADER));
        samples += be32(child(traf, b"trun"), FULL_BOX_HEADER);
    }
    (track_ids, samples)
}

#[tokio::test]
async fn tile_set_shares_one_init_and_writes_a_segment_stream_per_track() {
    let dir = work_dir("live");
    package_tiles(&dir, "", "").await.expect("pipeline runs");
    let mpd = read_mpd(&dir);
    let sets = &mpd.periods[0].adaptation_sets;
    assert_eq!(sets.len(), 1 + TILE_REGIONS.len(), "one set per track");

    let base = &sets[0].representations[0];
    let [width, height] = PICTURE;
    assert_eq!(
        sets[0].essential_properties,
        srd(format!("1,0,0,0,0,{width},{height}"))
    );
    assert!(sets[0].supplemental_properties.is_empty());
    let base_codecs = base.codecs.as_deref().unwrap();
    assert!(base_codecs.starts_with("hvc2."), "{base_codecs}");
    let SegmentSource::Template(base_template) = &base.source else {
        panic!("live addresses segments by template");
    };
    let init_name = base_template.init_url(&base.id).unwrap();

    for (set, [x, y, width, height]) in sets[1..].iter().zip(TILE_REGIONS) {
        assert_eq!(
            set.supplemental_properties,
            srd(format!("1,{x},{y},{width},{height}"))
        );
        assert!(set.essential_properties.is_empty());
        let tile = &set.representations[0];
        assert_eq!(tile.dependency_ids, vec![base.id.clone()]);
        assert_eq!(
            tile.codecs.as_deref(),
            Some(base_codecs.replacen("hvc2", "hvt1", 1).as_str())
        );
        assert_eq!(
            (tile.width, tile.height),
            (Some(u32::from(width)), Some(u32::from(height)))
        );
    }

    let init = std::fs::read(dir.join(&init_name)).unwrap();
    let track_ids: Vec<u32> = boxes(child(&init, b"moov"))
        .into_iter()
        .filter(|(kind, _)| kind == b"trak")
        .map(|(_, trak)| be32(child(trak, b"tkhd"), FULL_BOX_HEADER + 8))
        .collect();
    assert_eq!(track_ids.len(), sets.len(), "the init holds every track");
    for (set, track_id) in sets.iter().zip(track_ids) {
        let representation: &Representation = &set.representations[0];
        let SegmentSource::Template(template) = &representation.source else {
            panic!("live addresses segments by template");
        };
        assert_eq!(template.init_url(&representation.id).unwrap(), init_name);
        let segments = template.segments(mpd.duration_secs);
        assert_eq!(segments.len(), SEGMENTS, "a segment per IDR");
        let media: Vec<u8> = segments
            .iter()
            .flat_map(|&segment| {
                std::fs::read(dir.join(template.media_url(&representation.id, segment))).unwrap()
            })
            .collect();
        let (fragment_tracks, samples) = fragment_tracks_and_samples(&media);
        assert!(
            fragment_tracks.iter().all(|&id| id == track_id),
            "{} holds only track {track_id}: {fragment_tracks:?}",
            representation.id
        );
        assert_eq!(samples, FRAMES, "{} holds every sample", representation.id);
    }
}

#[tokio::test]
async fn on_demand_tile_set_puts_the_shared_init_in_every_file() {
    let dir = work_dir("on-demand");
    package_tiles(&dir, "", "profile=on-demand")
        .await
        .expect("pipeline runs");
    let mpd = read_mpd(&dir);
    let sets = &mpd.periods[0].adaptation_sets;
    assert_eq!(sets.len(), 1 + TILE_REGIONS.len());
    let mut inits = Vec::new();
    for set in sets {
        let representation = &set.representations[0];
        let SegmentSource::Base(base) = &representation.source else {
            panic!("on-demand addresses segments by SegmentBase");
        };
        let file = std::fs::read(dir.join(representation.base_url.as_ref().unwrap())).unwrap();
        let init_range = base.init_range.unwrap();
        let index_end = (base.index_range.offset + base.index_range.length) as usize;
        inits.push(file[..init_range.length as usize].to_vec());
        let (_, samples) = fragment_tracks_and_samples(&file[index_end..]);
        assert_eq!(samples, FRAMES, "{} holds every sample", representation.id);
    }
    assert!(inits.windows(2).all(|pair| pair[0] == pair[1]));
}

#[tokio::test]
async fn a_tile_set_without_fragments_fails() {
    let dir = work_dir("progressive");
    assert!(package_tiles(&dir, "fragmented=false", "").await.is_err());
}
