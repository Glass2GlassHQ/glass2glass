// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

const DOCUMENT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ebu_tt_d.ttml");
const WIDTH: usize = 640;
const HEIGHT: usize = 360;
const FRAME_BYTES: usize = WIDTH * HEIGHT * 4;
const FRAMES: usize = 50;
const YELLOW: [u8; 3] = [255, 255, 0];
const CYAN: [u8; 3] = [0, 255, 255];

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// the first and last row, in percent of the height, with a pixel of that colour
fn rows_with(frame: &[u8], color: [u8; 3]) -> Option<(usize, usize)> {
    let has_color = |row: &[u8]| row.as_chunks::<4>().0.iter().any(|p| p[..3] == color);
    let rows: Vec<usize> = frame
        .chunks(WIDTH * 4)
        .enumerate()
        .filter(|(_, row)| has_color(row))
        .map(|(y, _)| y * 100 / HEIGHT)
        .collect();
    Some((*rows.first()?, *rows.last()?))
}

#[tokio::test]
async fn a_launch_line_with_the_gst_names_draws_styled_ttml() {
    let output = std::env::temp_dir().join(format!("g2g-m2990-{}.rgba", std::process::id()));
    let line = format!(
        "videotestsrc pattern=black num-buffers={FRAMES} ! \
         video/x-raw,format=RGBA,width={WIDTH},height={HEIGHT},framerate=25/1 ! r.video_sink \
         filesrc location={DOCUMENT} ! ttmlparse ! r.text_sink \
         ttmlrender name=r ! filesink location={}",
        output.display()
    )
    .replace('\\', "/");
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
    let video = std::fs::read(&output).unwrap();
    std::fs::remove_file(&output).ok();
    assert_eq!(video.len(), FRAMES * FRAME_BYTES);
    let frame = |index: usize| &video[index * FRAME_BYTES..(index + 1) * FRAME_BYTES];

    // both speakers at the bottom, the yellow one above the cyan one
    let (yellow, cyan) = (rows_with(frame(10), YELLOW), rows_with(frame(10), CYAN));
    let (yellow, cyan) = (yellow.expect("yellow text"), cyan.expect("cyan text"));
    assert!(
        yellow.0 >= 60 && yellow.1 < cyan.0 && cyan.1 <= 91,
        "{yellow:?} {cyan:?}"
    );

    // the second paragraph overlaps the first, at the top
    assert!(rows_with(frame(20), YELLOW).is_some_and(|(first, last)| first < 20 && last >= 60));
    assert!(rows_with(frame(30), YELLOW).is_some_and(|(_, last)| last < 30));
    assert_eq!(rows_with(frame(30), CYAN), None);

    for index in [0, 45] {
        let is_black = |p: &[u8; 4]| p[..3] == [0; 3];
        assert!(
            frame(index).as_chunks::<4>().0.iter().all(is_black),
            "frame {index}"
        );
    }
}
