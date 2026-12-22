// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/launch.rs"]
mod launch;

use g2g_core::meta::WallClockMeta;
use g2g_core::Frame;
use g2g_plugins::appsink::register_appsink_pull;
use launch::{fixture, registry, try_run};

// every file is written by tools/onvif-mp4-fixtures.sh, which gives the documents these times
const PLAIN: &str = "onvif_metx_gpac.mp4";
const START_TIME: [&str; 2] = ["onvif_metx_gpac_cstb.mp4", "onvif_metx_gpac_cstb_frag.mp4"];
const NS_PER_MS: u64 = 1_000_000;
const DOCUMENTS: [(&str, u64, u64); 3] = [
    ("onvif_missing_bbox_attribute.xml", 0, 400),
    ("onvif_multi_class.xml", 400, 600),
    ("onvif_parent_object.xml", 1000, 500),
];
const VIDEO_FRAMES: usize = 75;
// the start time gst's qtdemux reads from the files, 2010-11-10T12:24:57.721Z
const START_UNIX_NS: i64 = 1_289_391_897_721_000_000;

async fn frames<const N: usize>(line: &str) -> [Vec<Frame>; N] {
    let mut line = line.to_string();
    let collectors: [_; N] = std::array::from_fn(|index| {
        let channel = format!("m2973-{}-{index}", line.len());
        let pull = register_appsink_pull(&channel);
        line = line.replacen("{sink}", &format!("appsink channel={channel}"), 1);
        tokio::spawn(async move {
            let mut frames = Vec::new();
            while let Some(frame) = pull.pull().await {
                frames.push(frame);
            }
            frames
        })
    });
    try_run(&registry(), &line).await.unwrap();
    let mut received = std::array::from_fn(|_| Vec::new());
    for (frames, collector) in received.iter_mut().zip(collectors) {
        *frames = collector.await.unwrap();
    }
    received
}

fn assert_documents(frames: &[Frame]) {
    assert_eq!(frames.len(), DOCUMENTS.len());
    for (frame, (document, pts_ms, duration_ms)) in frames.iter().zip(DOCUMENTS) {
        // git checks text files out with CRLF on Windows
        let expected = std::fs::read_to_string(fixture(document))
            .unwrap()
            .replace("\r\n", "\n");
        assert!(
            frame.domain.as_system_slice().unwrap() == expected.as_bytes(),
            "{document}"
        );
        assert_eq!(frame.timing.pts_ns, pts_ms * NS_PER_MS);
        assert_eq!(frame.timing.duration_ns, duration_ms * NS_PER_MS);
    }
}

fn unix_ns(frame: &Frame) -> Option<i64> {
    frame
        .meta
        .get::<WallClockMeta>()
        .map(|clock| clock.unix_nanos)
}

#[tokio::test]
async fn qtdemux_sends_the_onvif_documents_beside_the_video() {
    let line = format!(
        "filesrc location={} ! qtdemux name=d d.meta_0 ! {{sink}} d.video_0 ! {{sink}}",
        fixture(PLAIN)
    );
    let [documents, video] = frames(&line).await;
    assert_documents(&documents);
    assert_eq!(video.len(), VIDEO_FRAMES);
    assert!(video.iter().all(|frame| unix_ns(frame).is_none()));
}

#[tokio::test]
async fn a_start_time_box_gives_every_frame_its_utc_time() {
    for file in START_TIME {
        let line = format!(
            "filesrc location={} ! qtdemux name=d d.video_0 ! {{sink}} d.meta_0 ! {{sink}}",
            fixture(file)
        );
        let [video, documents] = frames(&line).await;
        assert_documents(&documents);
        assert_eq!(video.len(), VIDEO_FRAMES, "{file}");
        for frame in video.iter().chain(&documents) {
            let expected = START_UNIX_NS + frame.timing.pts_ns as i64;
            assert_eq!(unix_ns(frame), Some(expected), "{file}");
        }
    }
}

#[tokio::test]
async fn one_link_selects_the_onvif_track() {
    let line = format!(
        "filesrc location={} ! qtdemux stream=onvif-metadata ! {{sink}}",
        fixture(START_TIME[0])
    );
    let [documents] = frames(&line).await;
    assert_documents(&documents);
}
