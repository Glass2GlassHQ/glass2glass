// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{h264_caps, synthetic_aus};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, end_inputs, feed, mux, read_mpd, template};

use std::path::Path;

use g2g_core::MultiInputElement;
use g2g_core::PropValue;
use g2g_plugins::dashsink::DashSink;

const TARGET_DURATION_SECS: u64 = 1;
const GOPS: usize = 6;
const MAX_FILES: u64 = 2;

fn live_sink(dir: &Path) -> DashSink {
    let mut sink = dash_sink(dir, 1, TARGET_DURATION_SECS);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("minimum-update-period", PropValue::Uint(100)),
        ("suggested-presentation-delay", PropValue::Uint(500)),
        (
            "utc-timing-url",
            PropValue::Str("https://time.example/".into()),
        ),
    ] {
        sink.set_property(name, value).unwrap();
    }
    sink
}

fn on_disk(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".m4s"))
        .collect();
    names.sort_unstable();
    names
}

#[tokio::test]
async fn live_window_lists_only_the_segments_still_on_disk() {
    let dir = dash_fixture::work_dir("m2782", "window");
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let mut sink = live_sink(&dir);
    sink.set_property("max-files", PropValue::Uint(MAX_FILES))
        .unwrap();
    feed(&mut sink, std::slice::from_ref(&video)).await;

    // the sixth GOP's segment stays open until EOS, so five have closed
    let mpd = read_mpd(&dir);
    assert!(mpd.dynamic);
    assert!(mpd.availability_start_unix.is_some());
    assert!(mpd.publish_time_unix.is_some());
    assert_eq!(mpd.minimum_update_period_secs, Some(0.1));
    assert_eq!(mpd.suggested_presentation_delay_secs, Some(0.5));
    assert_eq!(mpd.time_shift_buffer_depth_secs, Some(2.0));
    assert_eq!(mpd.utc_timings[0].value, "https://time.example/");
    let representation = &mpd.periods[0].adaptation_sets[0].representations[0];
    let live = template(representation);
    let ticks_per_segment = TARGET_DURATION_SECS * u64::from(live.timescale);
    assert_eq!(live.start_number, 4);
    assert_eq!(live.timeline[0].t, Some(3 * ticks_per_segment));
    assert_eq!(on_disk(&dir), ["video_0_00004.m4s", "video_0_00005.m4s"]);

    end_inputs(&mut sink, 1).await;
    let mpd = read_mpd(&dir);
    assert!(!mpd.dynamic);
    assert_eq!(mpd.duration_secs, GOPS as f64);
    assert!(mpd.utc_timings.is_empty());
    let ended = template(&mpd.periods[0].adaptation_sets[0].representations[0]);
    assert_eq!(ended.start_number, 5);
    let listed = ended.segments(mpd.duration_secs);
    assert_eq!(listed.len(), MAX_FILES as usize);
    assert_eq!(listed[0].time, 4 * ticks_per_segment);
    assert_eq!(on_disk(&dir), ["video_0_00005.m4s", "video_0_00006.m4s"]);
}

#[cfg(feature = "http-server")]
#[tokio::test]
async fn dashsrc_plays_the_live_mpd_over_http_until_it_turns_static() {
    use dash_fixture::{concat, Body};
    use g2g_core::runtime::SourceLoop;
    use g2g_core::ByteStreamEncoding;
    use g2g_plugins::dashsrc::DashSrc;
    use hls_mux_fixture::bytestream;

    let dir = dash_fixture::work_dir("m2782", "http");
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let mut sink = live_sink(&dir);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    sink.set_property("http-address", PropValue::Str("127.0.0.1".into()))
        .unwrap();
    sink.set_property("http-port", PropValue::Uint(u64::from(port)))
        .unwrap();
    feed(&mut sink, std::slice::from_ref(&video)).await;
    assert_eq!(sink.http_port(), Some(port));
    assert!(read_mpd(&dir).dynamic);

    let player = async {
        let mut src =
            DashSrc::new(format!("http://127.0.0.1:{port}/dash.mpd")).with_reload_interval_ms(50);
        src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        let mut body = Body::default();
        src.run(&mut body).await.unwrap();
        body.0
    };
    let ender = async {
        tokio::time::sleep(core::time::Duration::from_millis(300)).await;
        end_inputs(&mut sink, 1).await;
    };
    let (played, ()) = tokio::time::timeout(core::time::Duration::from_secs(20), async {
        tokio::join!(player, ender)
    })
    .await
    .unwrap();

    let muxed = concat(&video);
    let init_len = std::fs::read(dir.join("video_0_init.mp4")).unwrap().len();
    assert!(
        played.len() > init_len,
        "media segments followed the init segment"
    );
    assert_eq!(played[..init_len], muxed[..init_len]);
    assert!(muxed.ends_with(&played[init_len..]));
}
