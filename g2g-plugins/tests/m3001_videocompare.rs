// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "videocompare")]

use std::path::PathBuf;
use std::time::Duration;

use g2g_core::runtime::{parse_launch, RunBuilder};
use g2g_core::{Bus, BusMessage, G2gError};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FRAMES: u32 = 4;
const FRAME_PERIOD_NS: u64 = 250_000_000;
const BUS_CAPACITY: usize = 256;
const LINK_CAPACITY: usize = 4;
const RUN_TIMEOUT: Duration = Duration::from_secs(20);

fn reference_pixel(n: u32, x: u32, y: u32) -> [u8; 3] {
    [4 * x + 40 * n, 5 * y, x * y].map(|v| v as u8)
}

fn other_pixel(n: u32, x: u32, y: u32) -> [u8; 3] {
    [4 * x + 30 * n, 5 * y + 60 * n, x * y + 90 * n].map(|v| v as u8)
}

struct RawFile(PathBuf);

impl RawFile {
    fn write(name: &str, frames: u32, pixel: fn(u32, u32, u32) -> [u8; 3]) -> Self {
        let path = std::env::temp_dir().join(format!("m3001-{name}-{}.rgb", std::process::id()));
        let bytes: Vec<u8> = (0..frames)
            .flat_map(|n| (0..HEIGHT).flat_map(move |y| (0..WIDTH).map(move |x| (n, x, y))))
            .flat_map(|(n, x, y)| pixel(n, x, y))
            .collect();
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }

    fn branch(&self) -> String {
        format!(
            "filesrc location={} ! rawvideoparse format=rgb width={WIDTH} height={HEIGHT} framerate=4/1",
            self.0.to_str().unwrap().replace('\\', "/")
        )
    }
}

impl Drop for RawFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

async fn comparisons(line: &str) -> Result<Vec<(u64, Vec<f64>)>, G2gError> {
    let graph = parse_launch(&default_registry(), line).expect("the line builds");
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let stats = tokio::time::timeout(
        RUN_TIMEOUT,
        RunBuilder::new(graph, &WallClock::new(), LINK_CAPACITY)
            .with_bus(&handle)
            .run(),
    )
    .await
    .expect("the run ends")?;
    assert_eq!(stats.frames_consumed, u64::from(FRAMES));
    Ok(std::iter::from_fn(|| bus.try_recv())
        .filter_map(|message| match message {
            BusMessage::VideoCompare {
                element,
                pts_ns,
                distances,
            } => {
                assert_eq!(element, "c");
                Some((pts_ns, distances))
            }
            _ => None,
        })
        .collect())
}

// distances recorded from gst-plugins-rs' `videocompare` over the same two files
#[tokio::test]
async fn hash_distances_match_gstreamer() {
    let reference = RawFile::write("reference", FRAMES, reference_pixel);
    let other = RawFile::write("other", FRAMES, other_pixel);
    for (algorithm, recorded) in [
        ("mean", [0.0, 19.0, 53.0, 48.0]),
        ("gradient", [0.0, 8.0, 2.0, 16.0]),
        ("vertgradient", [0.0, 16.0, 16.0, 8.0]),
        ("doublegradient", [0.0, 5.0, 5.0, 20.0]),
        ("blockhash", [0.0, 14.0, 16.0, 26.0]),
    ] {
        let line = format!(
            "videocompare name=c hash-algo={algorithm} max-dist-threshold=1000 ! fakesink {} ! c. {} ! c.",
            reference.branch(),
            other.branch()
        );
        let expected: Vec<(u64, Vec<f64>)> = recorded
            .iter()
            .zip(0..)
            .map(|(&distance, n)| (n * FRAME_PERIOD_NS, vec![distance]))
            .collect();
        assert_eq!(comparisons(&line).await, Ok(expected), "{algorithm}");
    }
}

#[tokio::test]
async fn one_still_is_looked_for_in_the_whole_stream() {
    let reference = RawFile::write("stream", FRAMES, reference_pixel);
    let still = RawFile::write("still", 1, |_, x, y| reference_pixel(2, x, y));
    let line = format!(
        "videocompare name=c ! fakesink {} ! c. {} ! c.",
        reference.branch(),
        still.branch()
    );
    assert_eq!(
        comparisons(&line).await,
        Ok(vec![(2 * FRAME_PERIOD_NS, vec![0.0])])
    );
}

#[tokio::test]
async fn frames_of_different_sizes_fail() {
    let line = "videocompare name=c ! fakesink \
        videotestsrc num-buffers=4 ! video/x-raw,format=RGBA,width=64,height=48 ! c. \
        videotestsrc num-buffers=4 ! video/x-raw,format=RGBA,width=32,height=48 ! c.";
    assert!(comparisons(line).await.is_err());
}
