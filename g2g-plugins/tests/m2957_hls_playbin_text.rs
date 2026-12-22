// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
mod fallback_fanout_common;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use g2g_core::frame::FrameTiming;
use g2g_core::runtime::{run_graph, LaunchFactory, Registry, SourceLoop};
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, ConfigureOutcome,
    G2gError, MultiInputElement, OutputSink, PipelinePacket, TextFormat, VideoCodec,
};
use g2g_plugins::ccinsert::CcInsert;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::subparse::{parse_webvtt, write_cue_block, WEBVTT_HEADER};
use g2g_plugins::tsmuxn::TsMux;
use g2g_plugins::uridecodebin::{dash_uri_fanout, hls_playbin};

use cenc_fixture::Track;
use dash_fixture::{cmaf_mux, mux, work_dir};
use fallback_fanout_common::{
    byte_stream, compressed_audio, compressed_video, parsed, registry_without_sinks, StubContainer,
    ZeroClock,
};
use hls_mux_fixture::frame;
use launch::file_uri;
use separate_audio::{package_hls, source_tracks, write_hls, CONTAINERS};

const LINK_CAPACITY: usize = 4;
const VIDEO_FRAMES: u64 = 60;
const VIDEO_FRAME_NS: u64 = 40_000_000;
const AUDIO_FRAMES: u64 = 110;
const CUES: u64 = 4;
const CUE_NS: u64 = 300_000_000;
const CUE_INTERVAL_NS: u64 = 500_000_000;
const CUE_TEXT: &str = "HELLO";
const LIT_LUMA: u8 = 200;
// slower than the text branch, so a cue reaches the overlay ahead of pictures it covers
const SINK_DELAY: Duration = Duration::from_millis(10);

static PICTURES_WITH_TEXT: AtomicUsize = AtomicUsize::new(0);
static PICTURES: AtomicUsize = AtomicUsize::new(0);
static SOUND_BUFFERS: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct CountingSink {
    picture_luma_bytes: Option<usize>,
}

impl AsyncElement for CountingSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.picture_luma_bytes = match absolute_caps {
            Caps::RawVideo { width, height, .. } => {
                Some((width.fixed().unwrap() * height.fixed().unwrap()) as usize)
            }
            _ => None,
        };
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let PipelinePacket::DataFrame(frame) = packet else {
                return Ok(());
            };
            let Some(luma_bytes) = self.picture_luma_bytes else {
                SOUND_BUFFERS.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            };
            tokio::time::sleep(SINK_DELAY).await;
            PICTURES.fetch_add(1, Ordering::Relaxed);
            let luma = &frame.domain.as_system_slice().unwrap()[..luma_bytes];
            if luma.iter().any(|&sample| sample > LIT_LUMA) {
                PICTURES_WITH_TEXT.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })
    }
}

fn registry() -> Registry {
    let mut registry = registry_without_sinks(StubContainer {
        fanout: dash_uri_fanout,
        bytes: byte_stream(ByteStreamEncoding::IsoBmff),
        video: compressed_video(VideoCodec::H264),
        audio: compressed_audio(AudioFormat::Aac),
    });
    registry.register_playbin(hls_playbin);
    for sink in ["autovideosink", "autoaudiosink"] {
        registry.register_launch(LaunchFactory::new(sink, Vec::new(), || {
            Box::new(CountingSink::default())
        }));
    }
    registry
}

fn cues() -> Vec<(Vec<u8>, FrameTiming)> {
    (0..CUES)
        .map(|cue| {
            let timing = FrameTiming {
                pts_ns: cue * CUE_INTERVAL_NS,
                duration_ns: CUE_NS,
                ..FrameTiming::default()
            };
            (CUE_TEXT.as_bytes().to_vec(), timing)
        })
        .collect()
}

#[derive(Default)]
struct Collected(Vec<(Vec<u8>, FrameTiming)>);

impl OutputSink for Collected {
    fn poll_push(
        &mut self,
        _cx: &mut std::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> std::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            let bytes = frame.domain.as_system_slice().unwrap().to_vec();
            self.0.push((bytes, frame.timing));
        }
        std::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
    }
}

// the fixture's first keyframe over and over with CUE_TEXT in its caption SEI, and its audio as long
async fn captioned_tracks() -> [Track; 2] {
    let [mut video, mut audio] = source_tracks().await;
    let keyframe = video.frames[0].clone();
    let mut inserter = CcInsert::new();
    inserter.configure_pipeline(0, &video.caps).unwrap();
    let text_caps = Caps::Text {
        format: TextFormat::Utf8,
    };
    inserter.configure_pipeline(1, &text_caps).unwrap();
    let mut captioned = Collected::default();
    let mut cues = cues().into_iter().peekable();
    for index in 0..VIDEO_FRAMES {
        let pts_ns = index * VIDEO_FRAME_NS;
        while let Some((text, timing)) = cues.next_if(|(_, timing)| timing.pts_ns <= pts_ns) {
            inserter
                .process(1, frame(text, timing), &mut captioned)
                .await
                .unwrap();
        }
        let mut timing = keyframe.1;
        timing.pts_ns = pts_ns;
        timing.dts_ns = pts_ns;
        timing.duration_ns = VIDEO_FRAME_NS;
        inserter
            .process(0, frame(keyframe.0.clone(), timing), &mut captioned)
            .await
            .unwrap();
    }
    video.frames = captioned.0;
    let (sound, first_timing) = audio.frames[0].clone();
    audio.frames = (0..AUDIO_FRAMES)
        .map(|index| {
            let mut timing = first_timing;
            timing.pts_ns = index * first_timing.duration_ns;
            timing.dts_ns = timing.pts_ns;
            (sound.clone(), timing)
        })
        .collect();
    [video, audio]
}

fn webvtt() -> Vec<u8> {
    let blocks: String = cues()
        .iter()
        .map(
            |(
                _,
                FrameTiming {
                    pts_ns,
                    duration_ns,
                    ..
                },
            )| {
                write_cue_block(
                    0,
                    *pts_ns,
                    pts_ns + duration_ns,
                    CUE_TEXT,
                    TextFormat::WebVtt,
                )
            },
        )
        .collect();
    format!("{WEBVTT_HEADER}\n\n{blocks}").into_bytes()
}

async fn imsc1_file() -> Vec<u8> {
    let documents: Vec<_> = cues()
        .into_iter()
        .map(|(_, timing)| {
            let end_ns = timing.pts_ns + timing.duration_ns;
            let document = write_cue_block(0, timing.pts_ns, end_ns, CUE_TEXT, TextFormat::Ttml);
            (document.into_bytes(), timing)
        })
        .collect();
    let caps = Caps::Text {
        format: TextFormat::Ttml,
    };
    let packets = mux(cmaf_mux(), &caps, &documents).await;
    packets.into_iter().flat_map(|(bytes, _)| bytes).collect()
}

fn subtitle_playlist(name: &str) -> String {
    format!("#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\n{name}\n#EXT-X-ENDLIST\n")
}

// binds a rendition with the one segment `subtitles` to the variant of master.m3u8
fn add_subtitles(dir: &Path, name: &str, subtitles: Vec<u8>) {
    std::fs::write(dir.join(name), subtitles).unwrap();
    std::fs::write(dir.join("subtitles.m3u8"), subtitle_playlist(name)).unwrap();
    let mut master = String::from(
        "#EXTM3U\n#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"subs\",NAME=\"English\",DEFAULT=YES,URI=\"subtitles.m3u8\"\n",
    );
    let written = std::fs::read_to_string(dir.join("master.m3u8")).unwrap();
    for line in written.lines().skip(1) {
        master.push_str(line);
        if line.starts_with("#EXT-X-STREAM-INF:") {
            master.push_str(",SUBTITLES=\"subs\"");
        }
        master.push('\n');
    }
    std::fs::write(dir.join("master.m3u8"), master).unwrap();
}

#[derive(Debug)]
struct Played {
    pictures: usize,
    pictures_with_text: usize,
    sound_buffers: usize,
}

async fn play(registry: &Registry, uri: &str) -> Played {
    static ONE_RUN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _one_run = ONE_RUN.lock().await;
    let counters = [&PICTURES, &PICTURES_WITH_TEXT, &SOUND_BUFFERS];
    for counter in counters {
        counter.store(0, Ordering::Relaxed);
    }
    let graph = parsed(registry, &format!("playbin uri={uri}"));
    run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
    let [pictures, pictures_with_text, sound_buffers] =
        counters.map(|counter| counter.load(Ordering::Relaxed));
    Played {
        pictures,
        pictures_with_text,
        sound_buffers,
    }
}

// both tracks in the segments of one playlist
async fn mux_together(
    mut mux: impl MultiInputElement,
    tracks: &[Track; 2],
) -> Vec<(Vec<u8>, FrameTiming)> {
    for (input, track) in tracks.iter().enumerate() {
        mux.configure_pipeline(input, &track.caps).unwrap();
    }
    let mut frames: Vec<_> = tracks
        .iter()
        .enumerate()
        .flat_map(|(input, track)| track.frames.iter().map(move |packet| (input, packet)))
        .collect();
    frames.sort_by_key(|(_, (_, timing))| timing.pts_ns);
    let mut muxed = Collected::default();
    for (input, (bytes, timing)) in frames {
        mux.process(input, frame(bytes.clone(), *timing), &mut muxed)
            .await
            .unwrap();
    }
    for input in 0..tracks.len() {
        mux.process(input, PipelinePacket::Eos, &mut muxed)
            .await
            .unwrap();
    }
    muxed.0
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Variant {
    SeparateAudio,
    MuxedAudio,
    VideoOnly,
    AudioOnly,
}

async fn package_variant(
    dir: &Path,
    encoding: ByteStreamEncoding,
    tracks: &[Track; 2],
    variant: Variant,
) -> String {
    match variant {
        Variant::SeparateAudio => package_hls(dir, encoding, tracks, &["en"]).await,
        Variant::VideoOnly => package_hls(dir, encoding, &tracks[..1], &[]).await,
        Variant::AudioOnly => package_hls(dir, encoding, &tracks[1..], &[]).await,
        Variant::MuxedAudio => {
            let muxed = match encoding {
                ByteStreamEncoding::MpegTs => mux_together(TsMux::new(2), tracks).await,
                _ => {
                    let mux = Mp4MuxN::new(2).with_fragment_duration_ms(1000);
                    mux_together(mux, tracks).await
                }
            };
            write_hls(dir, encoding, &[muxed], &[]).await
        }
    }
}

#[tokio::test]
async fn playbin_draws_captions_and_subtitles_beside_the_audio() {
    let tracks = captioned_tracks().await;
    let registry = registry();
    for encoding in CONTAINERS {
        for variant in [
            Variant::SeparateAudio,
            Variant::MuxedAudio,
            Variant::VideoOnly,
            Variant::AudioOnly,
        ] {
            let dir = work_dir("m2957", &format!("{encoding:?}-{variant:?}"));
            let uri = package_variant(&dir, encoding, &tracks, variant).await;
            let (has_video, has_sound) =
                (variant != Variant::AudioOnly, variant != Variant::VideoOnly);
            let check = |played: Played, has_text: bool, case: &str| {
                assert!(
                    played.pictures == if has_video { VIDEO_FRAMES as usize } else { 0 }
                        && (played.pictures_with_text > 0) == (has_text && has_video)
                        && (played.sound_buffers > 0) == has_sound,
                    "{encoding:?} {variant:?} {case}: {played:?}"
                );
            };
            if has_video && has_sound {
                check(play(&registry, &uri).await, false, "no text");
            }
            let captions = format!("{uri}#closed-captions=cc1");
            check(play(&registry, &captions).await, true, "captions");
            add_subtitles(&dir, "cues.vtt", webvtt());
            check(play(&registry, &uri).await, true, "subtitles");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

// the caption is asked for by name, so the subtitle rendition beside it is not fetched
#[tokio::test]
async fn captions_win_over_a_subtitle_rendition() {
    let tracks = captioned_tracks().await;
    let dir = work_dir("m2957", "captions-win");
    let uri = package_hls(&dir, ByteStreamEncoding::MpegTs, &tracks, &["en"]).await;
    add_subtitles(&dir, "cues.vtt", webvtt());
    std::fs::remove_file(dir.join("subtitles.m3u8")).unwrap();
    let played = play(&registry(), &format!("{uri}#closed-captions=cc1")).await;
    assert!(
        played.pictures_with_text > 0 && played.sound_buffers > 0,
        "{played:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn an_imsc1_rendition_reads_as_webvtt_cues() {
    let dir = work_dir("m2957", "imsc1");
    std::fs::write(dir.join("cues.mp4"), imsc1_file().await).unwrap();
    let playlist = dir.join("subtitles.m3u8");
    std::fs::write(&playlist, subtitle_playlist("cues.mp4")).unwrap();
    let mut source = HlsSrc::new(file_uri(&playlist)).with_text();
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut received = Collected::default();
    source.run(&mut received).await.unwrap();
    let text: Vec<u8> = received
        .0
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect();
    let read: Vec<_> = parse_webvtt(core::str::from_utf8(&text).unwrap())
        .into_iter()
        .map(|cue| (cue.start_ns, cue.end_ns, cue.text))
        .collect();
    let written: Vec<_> = cues()
        .into_iter()
        .map(|(_, timing)| {
            let end_ns = timing.pts_ns + timing.duration_ns;
            (timing.pts_ns, end_ns, String::from(CUE_TEXT))
        })
        .collect();
    assert_eq!(read, written);
    let _ = std::fs::remove_dir_all(&dir);
}
