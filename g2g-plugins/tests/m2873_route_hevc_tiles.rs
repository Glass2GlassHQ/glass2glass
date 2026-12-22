// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, CaptureSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{listed_bytes, read_mpd, work_dir};

use std::path::Path;
use std::time::Duration;

use g2g_core::runtime::{parse_launch, run_graph, SourceLoop};
use g2g_core::{ByteStreamEncoding, PipelineClock, PropValue};
use g2g_plugins::registry::default_registry;
use g2g_plugins::routesrc::RouteSrc;

// tools/h265-tiles-fixture.sh: ten frames, an IDR every fifth, a non-uniform 2x2 grid
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h265_320x192_tiles_2x2.hevc"
);
const TRACK_REPRESENTATIONS: [&str; 5] = [
    "video_0",
    "video_0_2",
    "video_0_3",
    "video_0_4",
    "video_0_5",
];
const SEGMENTS: i64 = 2;
const LOOPBACK: &str = "127.0.0.1";
const RECEIVE_DEADLINE: Duration = Duration::from_secs(10);

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

async fn send_tiles(dir: &Path, port: u16) {
    let branches: String = (0..TRACK_REPRESENTATIONS.len())
        .map(|port| format!(" s.src_{port} ! m."))
        .collect();
    let line = format!(
        "filesrc location={FIXTURE} ! h265parse ! h265tilesplit name=s{branches} \
         mp4mux name=m ! dashsink mpd-root-path={} target-duration=0 \
         route-address={LOOPBACK} route-port={port}",
        dir.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
}

#[tokio::test]
async fn each_track_of_a_tile_set_arrives_as_its_own_flow() {
    let dir = work_dir("m2873", "tiles");
    let port = std::net::UdpSocket::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    for id in TRACK_REPRESENTATIONS {
        let mut source = RouteSrc::default();
        for (name, value) in [
            ("address", PropValue::Str(LOOPBACK.into())),
            ("port", PropValue::Uint(u64::from(port))),
            ("representation", PropValue::Str(id.into())),
            ("num-buffers", PropValue::Int(1 + SEGMENTS)),
        ] {
            source.set_property(name, value).unwrap();
        }
        source
            .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        send_tiles(&dir, port).await;
        let mut received = CaptureSink::default();
        tokio::time::timeout(RECEIVE_DEADLINE, source.run(&mut received))
            .await
            .expect("every segment arrives")
            .unwrap();

        let mpd = read_mpd(&dir);
        let representation = mpd.periods[0]
            .adaptation_sets
            .iter()
            .flat_map(|set| &set.representations)
            .find(|listed| listed.id == id)
            .expect("the MPD lists the track");
        assert_eq!(
            dash_fixture::concat(&received.frames),
            listed_bytes(&dir, &mpd, representation),
            "{id}"
        );
    }
}
