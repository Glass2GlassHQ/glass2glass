// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/hls_ts_fixture.rs"]
mod hls_ts_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use std::task::{Context, Poll, Waker};

use g2g_core::runtime::{SeekController, SourceLoop};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, G2gError, OutputSink, PipelinePacket, PushOutcome, Seek,
};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::textencoding::hex_encode;
use g2g_plugins::tsdemux::TsDemux;

use hls_mux_fixture::{bytestream, CaptureSink};
use hls_ts_fixture::{
    key_tag, serve_playlist, ts_bytes, TsSegment, FIRST_KEY, FIRST_KEY_FILE, SECOND_KEY,
    SECOND_KEY_FILE,
};
use launch::{launch, try_launch, try_launch_sinks};
use sample_aes_fixture::{demux, unit_bytes, CLEAR_TS, IV};

const MEDIA_SEQUENCE: u64 = 7;
const NO_KEY_TAG: &str = "#EXT-X-KEY:METHOD=NONE\n";

// RFC 8216 5.2: the media sequence number, big-endian, is the IV of a key line without one
fn sequence_iv(segment: u64) -> [u8; 16] {
    u128::from(MEDIA_SEQUENCE + segment).to_be_bytes()
}

// a clear lead, two segments with an IV each from their sequence number, another key, then clear again
async fn changing_segments() -> Vec<TsSegment> {
    let mut segments = Vec::new();
    for (tags, encryption) in [
        (String::new(), None),
        (
            key_tag(FIRST_KEY_FILE, None),
            Some((FIRST_KEY, sequence_iv(1))),
        ),
        (String::new(), Some((FIRST_KEY, sequence_iv(2)))),
        (key_tag(SECOND_KEY_FILE, Some(IV)), Some((SECOND_KEY, IV))),
        (String::from(NO_KEY_TAG), None),
    ] {
        segments.push(TsSegment {
            tags,
            bytes: ts_bytes(encryption).await,
        });
    }
    segments
}

async fn play_both_streams(segments: Vec<TsSegment>) -> Vec<Vec<Vec<u8>>> {
    let origin = serve_playlist(MEDIA_SEQUENCE, segments);
    try_launch_sinks(&format!(
        "hlssrc location={origin}/index.m3u8 ! tsdemux name=d d.video_0 ! h264parse ! {{sink}} d.audio_0 ! aacparse ! {{sink}}"
    ))
    .await
    .unwrap()
}

#[tokio::test]
async fn each_segment_plays_under_its_own_key() {
    let segments = changing_segments().await;
    let clear_segment = TsSegment {
        tags: String::new(),
        bytes: ts_bytes(None).await,
    };
    let clear = play_both_streams(vec![clear_segment; segments.len()]).await;
    assert!(clear.iter().all(|units| units.len() > segments.len()));
    assert!(play_both_streams(segments).await == clear);
}

#[tokio::test]
async fn an_encrypted_segment_the_playlist_names_no_key_for_fails() {
    let mut segments = changing_segments().await;
    segments[1].tags = String::new();
    let origin = serve_playlist(MEDIA_SEQUENCE, segments);
    let line = format!("hlssrc location={origin}/index.m3u8 ! tsdemux");
    assert!(try_launch(&line).await.is_err());
}

#[tokio::test]
async fn a_playlist_with_only_a_fairplay_key_plays_under_the_demuxers_key() {
    let fairplay = String::from(
        "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"skd://asset1\",KEYFORMAT=\"com.apple.streamingkeydelivery\",KEYFORMATVERSIONS=\"1\"\n",
    );
    let segment = TsSegment {
        tags: fairplay,
        bytes: ts_bytes(Some((FIRST_KEY, IV))).await,
    };
    let origin = serve_playlist(MEDIA_SEQUENCE, vec![segment]);
    let line = format!("hlssrc location={origin}/index.m3u8 ! tsdemux");
    let keys = format!(
        "decryption-key={} decryption-iv={}",
        hex_encode(&FIRST_KEY),
        hex_encode(&IV)
    );
    let clear = demux(&std::fs::read(CLEAR_TS).unwrap());
    assert!(launch(&format!("{line} {keys}")).await == unit_bytes(&clear.video));
    assert!(try_launch(&line).await.is_err());
}

// demuxes what the source pushes, and asks for a seek to the start after `seek_after` buffers
struct SeekingDemux {
    demux: TsDemux,
    units: CaptureSink,
    seek: SeekController,
    seek_after: usize,
    buffers: usize,
}

impl OutputSink for SeekingDemux {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        let packet = packet_slot.take().expect("poll_push without a packet");
        if matches!(packet, PipelinePacket::Flush) {
            self.units.frames.clear();
        }
        if matches!(packet, PipelinePacket::DataFrame(_)) {
            self.buffers += 1;
            if self.buffers == self.seek_after {
                self.seek.seek(Seek::flush_to(0));
            }
        }
        let mut processed = self.demux.process(packet, &mut self.units);
        let Poll::Ready(result) = processed
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("the capture sink never waits");
        };
        Poll::Ready(result.map(|()| PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn a_seek_back_to_the_clear_lead_plays_every_segment_again() {
    let segments = changing_segments().await;
    let count = segments.len();
    let origin = serve_playlist(MEDIA_SEQUENCE, segments);
    let keys = new_key_handle();
    let seek = SeekController::new();
    let mut src = HlsSrc::new(format!("{origin}/index.m3u8"))
        .with_sample_aes_key_handle(keys.clone())
        .with_seek(seek.clone());
    let caps = bytestream(ByteStreamEncoding::MpegTs);
    src.configure_pipeline(&caps).unwrap();
    let mut demux_after = SeekingDemux {
        demux: TsDemux::new().with_sample_aes_key_handle(keys),
        units: CaptureSink::default(),
        seek,
        seek_after: count - 1,
        buffers: 0,
    };
    demux_after.demux.configure_pipeline(&caps).unwrap();
    src.run(&mut demux_after).await.unwrap();
    assert_eq!(demux_after.buffers, 2 * count - 1);
    let played: Vec<Vec<u8>> = demux_after
        .units
        .frames
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect();
    let clear = unit_bytes(&demux(&std::fs::read(CLEAR_TS).unwrap()).video);
    assert!(played == vec![clear; count].concat());
}
