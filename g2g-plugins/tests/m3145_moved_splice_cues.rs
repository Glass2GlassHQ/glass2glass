// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "hls")]

mod fallback_fanout_common;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/splice_cue.rs"]
mod splice_cue;

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll};
use std::time::Duration;

use g2g_core::fanout::DynMultiOutputSource;
use g2g_core::runtime::{run_graph, LaunchFactory, Registry, UriFanoutHead};
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, ConfigureOutcome,
    G2gError, MultiOutputSink, OutputSink, PipelinePacket, PushOutcome, VideoCodec,
};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::registry::default_registry;
use g2g_plugins::scte35::shift_splice_info;
use g2g_plugins::uridecodebin::hls_uri_fanout;
use g2g_plugins::uriplaylist::uri_playlist_fanout;

use fallback_fanout_common::{
    byte_stream, compressed_audio, compressed_video, parsed, registry_without_sinks, StubContainer,
    ZeroClock,
};
use launch::file_uri;
use splice_cue::splice_ticks;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_scte35_splice_insert.ts"
);
const AUDIO_FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/aac_48000.ts");
const POLL_INTERVAL: Duration = Duration::from_millis(20);
const RUN_BOUND: Duration = Duration::from_secs(20);
const LINK_CAPACITY: usize = 4;
const CLOCK_HZ: i64 = 90_000;
const NANOSECONDS_PER_SECOND: i64 = 1_000_000_000;

#[derive(Debug, Clone, Copy)]
enum Presented {
    Frame { pts_ns: i64 },
    Cue { pts_ns: i64, splice_ticks: i64 },
}

static PRESENTED: Mutex<Vec<Presented>> = Mutex::new(Vec::new());

fn record(packet: PipelinePacket) {
    let presented = match packet {
        PipelinePacket::DataFrame(frame) => Presented::Frame {
            pts_ns: frame.timing.pts_ns as i64,
        },
        PipelinePacket::SpliceInfo(cue) => Presented::Cue {
            pts_ns: cue.timing.pts_ns as i64,
            splice_ticks: splice_ticks(cue.domain.as_system_slice().unwrap()) as i64,
        },
        _ => return,
    };
    PRESENTED.lock().unwrap().push(presented);
}

struct RecordingPort;

impl MultiOutputSink for RecordingPort {
    fn poll_push_to(
        &mut self,
        _context: &mut Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        record(packet.take().expect("poll_push without a packet"));
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

struct RecordingSink;

impl AsyncElement for RecordingSink {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        record(packet);
        Box::pin(async { Ok(()) })
    }
}

fn registry() -> Registry {
    let mut registry = registry_without_sinks(StubContainer {
        fanout: hls_uri_fanout,
        bytes: byte_stream(ByteStreamEncoding::MpegTs),
        video: compressed_video(VideoCodec::H264),
        audio: compressed_audio(AudioFormat::Aac),
    });
    registry.register_splice_info_shift(shift_splice_info);
    registry.register_launch(LaunchFactory::new("autovideosink", Vec::new(), || {
        Box::new(RecordingSink)
    }));
    registry.register_launch(LaunchFactory::new("autoaudiosink", Vec::new(), || {
        Box::new(FakeSink::new())
    }));
    registry
}

fn cues(presented: &[Presented]) -> Vec<(usize, i64, i64)> {
    let cue = |(at, packet): (usize, &Presented)| match *packet {
        Presented::Cue {
            pts_ns,
            splice_ticks,
        } => Some((at, pts_ns, splice_ticks)),
        Presented::Frame { .. } => None,
    };
    presented.iter().enumerate().filter_map(cue).collect()
}

fn first_pts(presented: &[Presented]) -> i64 {
    let pts = |packet: &Presented| match *packet {
        Presented::Frame { pts_ns } => Some(pts_ns),
        Presented::Cue { .. } => None,
    };
    presented.iter().find_map(pts).unwrap()
}

// the second half of what was presented repeats the first at a later time, its cues as much later as its frames
fn assert_cues_move_with_the_frames(presented: &[Presented]) {
    let (first, second) = presented.split_at(presented.len() / 2);
    let shift_ns = first_pts(second) - first_pts(first);
    assert!(shift_ns > 0);
    let (first_cues, second_cues) = (cues(first), cues(second));
    assert_eq!(first_cues.len(), second_cues.len(), "{presented:?}");
    assert!(!first_cues.is_empty());
    for ((_, first_ns, first_ticks), (_, second_ns, second_ticks)) in
        first_cues.into_iter().zip(second_cues)
    {
        assert_eq!(second_ns - first_ns, shift_ns);
        let shift_ticks = (second_ticks - first_ticks) * NANOSECONDS_PER_SECOND / CLOCK_HZ;
        let tick_ns = NANOSECONDS_PER_SECOND / CLOCK_HZ;
        assert!(
            (shift_ticks - shift_ns).abs() <= tick_ns,
            "{shift_ticks} for {shift_ns}"
        );
    }
}

async fn play_twice_in_a_playlist() -> Vec<Presented> {
    PRESENTED.lock().unwrap().clear();
    let fanout =
        uri_playlist_fanout(&default_registry(), &[file_uri(Path::new(FIXTURE))], 2).unwrap();
    let UriFanoutHead::FanoutSource { mut source, .. } = fanout.head else {
        panic!("a playlist is a source with a pad per stream");
    };
    let played = DynMultiOutputSource::run(&mut *source, &mut RecordingPort).await;
    played.unwrap();
    PRESENTED.lock().unwrap().clone()
}

// a variant with an audio rendition, one segment each: `hlssrc` times both with a `Segment`, so `tsdemux` moves no cue
fn write_playlist(dir: &Path) -> String {
    let master = dir.join("master.m3u8");
    std::fs::write(
        &master,
        "#EXTM3U\n\
         #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"a\",DEFAULT=YES,URI=\"audio.m3u8\"\n\
         #EXT-X-STREAM-INF:BANDWIDTH=1000000,CODECS=\"avc1.64000A,mp4a.40.2\",AUDIO=\"a\"\n\
         video.m3u8\n",
    )
    .unwrap();
    for (name, segment) in [("video.m3u8", FIXTURE), ("audio.m3u8", AUDIO_FIXTURE)] {
        let segment = file_uri(Path::new(segment));
        std::fs::write(
            dir.join(name),
            format!(
                "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:4\n#EXTINF:3.0,\n{segment}\n#EXT-X-ENDLIST\n"
            ),
        )
        .unwrap();
    }
    file_uri(&master)
}

async fn play_two_lives(uri: &str, packets: usize) -> Vec<Presented> {
    PRESENTED.lock().unwrap().clear();
    // the fallback never takes over within the run
    let line = format!("fallbacksrc uri={uri} restart-on-eos=true timeout=60000000000");
    let graph = parsed(&registry(), &line);
    let presented_all = async {
        while PRESENTED.lock().unwrap().len() < packets {
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    };
    tokio::select! {
        stats = run_graph(graph, &ZeroClock, LINK_CAPACITY) => panic!("the run ended: {stats:?}"),
        run = tokio::time::timeout(RUN_BOUND, presented_all) => run.expect("two lives are played"),
    }
    PRESENTED.lock().unwrap()[..packets].to_vec()
}

#[tokio::test]
async fn cues_move_with_the_frames_of_a_repeated_and_a_restarted_source() {
    let twice = play_twice_in_a_playlist().await;
    assert_cues_move_with_the_frames(&twice);

    let dir = std::env::temp_dir().join(format!("g2g-m3145-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let two_lives = play_two_lives(&write_playlist(&dir), twice.len()).await;
    assert_cues_move_with_the_frames(&two_lives);
    std::fs::remove_dir_all(&dir).unwrap();
}
