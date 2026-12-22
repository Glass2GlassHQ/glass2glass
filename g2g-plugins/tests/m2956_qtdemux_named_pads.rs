// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls",))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use dash_fixture::work_dir;
use launch::{file_uri, fixture, launch_path, try_launch_sinks};
use separate_audio::{package, source_tracks};

use g2g_core::ByteStreamEncoding;

// one Representation with the video and the audio track of one fragmented file
const MUXED_MPD: &str = r#"<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static"
 mediaPresentationDuration="PT1S" profiles="urn:mpeg:dash:profile:full:2011"><Period><AdaptationSet
 mimeType="video/mp4"><Representation id="av" bandwidth="1000000"><SegmentList duration="1">
 <Initialization sourceURL="init.mp4"/><SegmentURL media="seg00000.m4s"/></SegmentList>
 </Representation></AdaptationSet></Period></MPD>"#;

#[tokio::test]
async fn named_pads_behind_a_network_source_carry_their_kind() {
    let file = format!(
        "filesrc location={} ! qtdemux name=d",
        fixture("av_h264_aac.mp4")
    );
    let dir = work_dir("m2956", "muxed");
    let root = launch_path(&dir);
    try_launch_sinks(&format!(
        "{file} d.video_0 ! m. d.audio_0 ! m. mp4mux name=m fragment-duration=1000 ! hlssink \
         location={root}/seg%05d.m4s init-location={root}/init.mp4 playlist-location={root}/index.m3u8"
    ))
    .await
    .unwrap();
    std::fs::write(dir.join("dash.mpd"), MUXED_MPD).unwrap();
    let sources = [("dashsrc", "dash.mpd"), ("hlssrc", "index.m3u8")];
    for branches in [
        "d.video_0 ! {sink} d.audio_0 ! {sink}",
        "d.audio_0 ! {sink} d.video_0 ! {sink}",
        "d.video_0 ! h264parse ! {sink} d.audio_0 ! aacparse ! {sink}",
        "d.audio_0 ! {sink}",
    ] {
        let expected = try_launch_sinks(&format!("{file} {branches}"))
            .await
            .unwrap();
        assert!(expected.iter().all(|packets| !packets.is_empty()));
        for (source, name) in sources {
            let location = file_uri(&dir.join(name));
            let line = format!("{source} location={location} ! qtdemux name=d {branches}");
            assert!(try_launch_sinks(&line).await.unwrap() == expected, "{line}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_named_pad_takes_the_audio_adaptation_set() {
    let tracks = source_tracks().await;
    let dir = work_dir("m2956", "audio");
    let uri = package(&dir, ByteStreamEncoding::IsoBmff, &tracks, &["eng"]).await;
    let source = format!("dashsrc location={uri} content-type=audio ! qtdemux name=d");
    let received = try_launch_sinks(&format!("{source} d.audio_0 ! {{sink}}"))
        .await
        .unwrap();
    let packaged: Vec<_> = tracks[1]
        .frames
        .iter()
        .map(|(bytes, _)| bytes.clone())
        .collect();
    assert!(received[0] == packaged);
    try_launch_sinks(&format!("{source} d.audio_1 ! {{sink}}"))
        .await
        .expect_err("the set has one track");
    let _ = std::fs::remove_dir_all(&dir);
}
