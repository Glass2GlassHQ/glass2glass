// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{
    bytestream, frame, h264_caps, mux_ts, synthetic_aus, CaptureSink, NullSink, GOP,
};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, audio_access_units, cmaf_mux, mux};
#[path = "common/g2g_launch.rs"]
mod g2g_launch;
use g2g_launch::launch;
#[path = "common/http_routes.rs"]
mod http_routes;

use std::path::{Path, PathBuf};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    ByteStreamEncoding, G2gError, MultiInputElement, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::hls::ByteRange;
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::hlstompd::{mpd_from_hls, HlsToMpdFailure};
use g2g_plugins::mpd::{write_mpd, AdaptationSet, Mpd, SegmentList, SegmentSource};
use g2g_plugins::tsmuxn::TsMux;

type Frames = Vec<(Vec<u8>, FrameTiming)>;

const GOPS: usize = 4;
const FIXTURE: &[u8] = include_bytes!("fixtures/h264_320x192.h264");
const FIXTURE_CODECS: &str = "avc1.64000D";
const START_NS: u64 = 10_000_000_000;
// the converter counts in the 90 kHz MPEG-TS clock
const TICKS_PER_SECOND: u64 = 90_000;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2855", name)
}

// starts at START_NS, and every keyframe has the fixture's SPS
fn video_access_units() -> Frames {
    synthetic_aus(GOPS)
        .into_iter()
        .map(|(bytes, timing)| {
            let bytes = if timing.keyframe {
                FIXTURE.to_vec()
            } else {
                bytes
            };
            let timing = FrameTiming {
                pts_ns: timing.pts_ns + START_NS,
                dts_ns: timing.dts_ns + START_NS,
                ..timing
            };
            (bytes, timing)
        })
        .collect()
}

fn text(value: &str) -> PropValue {
    PropValue::Str(String::from(value))
}

async fn package(
    dir: &Path,
    settings: &[(&str, &str)],
    inputs: &[(ByteStreamEncoding, Frames)],
) -> PathBuf {
    let playlist = dir.join("multivariant.m3u8");
    let mut sink = HlsMultivariantSink::new(inputs.len());
    let common = [
        (
            "multivariant-playlist-location",
            text(playlist.to_str().unwrap()),
        ),
        ("target-duration", PropValue::Uint(2)),
        ("playlist-length", PropValue::Uint(0)),
        ("max-files", PropValue::Uint(0)),
    ];
    for (name, value) in common {
        sink.set_property(name, value).unwrap();
    }
    for (name, value) in settings {
        sink.set_property(name, text(value)).unwrap();
    }
    for (input, (encoding, frames)) in inputs.iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(*encoding))
            .unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    for input in 0..inputs.len() {
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }
    playlist
}

#[derive(Default)]
struct Body(Vec<u8>);

impl OutputSink for Body {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.0
                .extend_from_slice(frame.domain.as_system_slice().expect("system memory"));
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

async fn played(mut source: impl SourceLoop, encoding: ByteStreamEncoding) -> Vec<u8> {
    source.configure_pipeline(&bytestream(encoding)).unwrap();
    let mut body = Body::default();
    source.run(&mut body).await.expect("the package plays");
    assert!(!body.0.is_empty());
    body.0
}

fn file_url(path: &Path) -> String {
    let path = path.to_str().unwrap().replace('\\', "/");
    format!("file:///{}", path.trim_start_matches('/'))
}

async fn assert_plays_the_same(playlist: &Path, mpd: &Mpd, encoding: ByteStreamEncoding) {
    let mpd_path = playlist.with_extension("mpd");
    std::fs::write(&mpd_path, write_mpd(mpd).unwrap()).unwrap();
    let hls = played(HlsSrc::new(file_url(playlist)), encoding).await;
    let dash = played(DashSrc::new(file_url(&mpd_path)), encoding).await;
    assert!(hls == dash, "{} and {} bytes", hls.len(), dash.len());
}

async fn convert(playlist: &Path) -> Result<Mpd, HlsToMpdFailure> {
    mpd_from_hls(playlist.to_str().unwrap())
        .await
        .map_err(|error| error.reason)
}

fn list(set: &AdaptationSet, representation: usize) -> &SegmentList {
    let SegmentSource::List(list) = &set.representations[representation].source else {
        panic!("a converted playlist lists its segments");
    };
    list
}

fn set_of<'a>(mpd: &'a Mpd, content_type: &str) -> &'a AdaptationSet {
    mpd.periods[0]
        .adaptation_sets
        .iter()
        .find(|set| set.content_type.as_deref() == Some(content_type))
        .unwrap()
}

#[tokio::test]
async fn a_cmaf_ladder_with_audio_becomes_one_video_and_one_audio_set() {
    let dir = work_dir("ladder");
    let video = mux(cmaf_mux(), &h264_caps(), &video_access_units()).await;
    let audio_units = audio_access_units(GOPS * GOP);
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_units).await;
    let settings = [
        ("sink0-audio-group", "aud"),
        ("sink1-audio-group", "aud"),
        ("sink2-rendition", "audio"),
        ("sink2-group-id", "aud"),
        ("sink2-name", "English"),
        ("sink2-language", "en"),
    ];
    let inputs = [
        (ByteStreamEncoding::IsoBmff, video.clone()),
        (ByteStreamEncoding::IsoBmff, video),
        (ByteStreamEncoding::IsoBmff, audio),
    ];
    let playlist = package(&dir, &settings, &inputs).await;

    let mpd = convert(&playlist).await.unwrap();
    assert_eq!(mpd.periods.len(), 1);
    assert_eq!(mpd.duration_secs, GOPS as f64);
    let video = set_of(&mpd, "video");
    assert_eq!(video.representations.len(), 2);
    let first = &video.representations[0];
    // the variant's CODECS names its audio rendition too
    assert_eq!(first.codecs.as_deref(), Some(FIXTURE_CODECS));
    assert_eq!(first.mime_type.as_deref(), Some("video/mp4"));
    let audio = set_of(&mpd, "audio");
    assert_eq!(audio.lang.as_deref(), Some("en"));
    assert_eq!(
        audio.representations[0].codecs.as_deref(),
        Some("mp4a.40.2")
    );
    assert!(audio.representations[0].bandwidth > 0);
    for (set, representation) in [(video, 0), (video, 1), (audio, 0)] {
        assert!(list(set, representation).init_present);
    }
    assert_plays_the_same(&playlist, &mpd, ByteStreamEncoding::IsoBmff).await;
}

// TsMux may add a constant to every timestamp, so the offset is read from the segment
fn first_pts_ticks(ts: &[u8]) -> u64 {
    use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter};
    let (mut splitter, mut demuxer) = (TsPacketSplitter::new(), TsDemuxer::new());
    splitter.push(ts, &mut demuxer);
    demuxer.flush();
    let units = demuxer.take_units();
    units
        .iter()
        .filter_map(|unit| unit.pts_90khz)
        .min()
        .unwrap()
}

#[tokio::test]
async fn a_discontinuity_starts_a_period_with_its_own_time_offset() {
    let dir = work_dir("discontinuity");
    let ts = mux_ts(&video_access_units()).await;
    package(&dir, &[], &[(ByteStreamEncoding::MpegTs, ts)]).await;
    let media = std::fs::read_to_string(dir.join("stream_0.m3u8")).unwrap();
    let segments: Vec<&str> = media.lines().filter(|line| line.ends_with(".ts")).collect();
    assert_eq!(segments.len(), 2);
    // the second segment first, so each Period starts at another media time
    let playlist = dir.join("spliced.m3u8");
    let spliced = format!(
        "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.0,\n{}\n#EXT-X-DISCONTINUITY\n#EXTINF:2.0,\n{}\n#EXT-X-ENDLIST\n",
        segments[1], segments[0]
    );
    std::fs::write(&playlist, spliced).unwrap();

    let mpd = convert(&playlist).await.unwrap();
    let starts: Vec<f64> = mpd.periods.iter().map(|period| period.start_secs).collect();
    assert_eq!(starts, [0.0, 2.0]);
    for (period, segment) in mpd.periods.iter().zip([segments[1], segments[0]]) {
        let set = &period.adaptation_sets[0];
        let representation = &set.representations[0];
        assert_eq!(representation.mime_type.as_deref(), Some("video/mp2t"));
        assert_eq!(representation.codecs.as_deref(), Some(FIXTURE_CODECS));
        assert_eq!(
            (representation.width, representation.height),
            (Some(320), Some(192))
        );
        let bytes = std::fs::read(dir.join(segment)).unwrap();
        assert_eq!(
            list(set, 0).presentation_time_offset,
            first_pts_ticks(&bytes)
        );
    }
    assert_plays_the_same(&playlist, &mpd, ByteStreamEncoding::MpegTs).await;
}

#[tokio::test]
async fn byte_ranges_in_a_subdirectory_stay_byte_ranges() {
    const SEGMENT_SECONDS: u64 = 2;
    let dir = work_dir("ranges");
    let video = mux(cmaf_mux(), &h264_caps(), &video_access_units()).await;
    package(&dir, &[], &[(ByteStreamEncoding::IsoBmff, video)]).await;
    let media = std::fs::read_to_string(dir.join("stream_0.m3u8")).unwrap();
    let map = media
        .lines()
        .find_map(|line| line.strip_prefix("#EXT-X-MAP:URI=\""))
        .and_then(|rest| rest.split('"').next())
        .unwrap();
    let files = media
        .lines()
        .filter(|line| line.ends_with(".m4s") && !line.starts_with('#'));
    let mut track = std::fs::read(dir.join(map)).unwrap();
    let init_len = track.len() as u64;
    let mut ranges = Vec::new();
    for file in files {
        let bytes = std::fs::read(dir.join(file)).unwrap();
        ranges.push(ByteRange {
            offset: track.len() as u64,
            length: bytes.len() as u64,
        });
        track.extend(bytes);
    }
    // a playlist cut from the middle of a recording starts at a later media time
    ranges.remove(0);
    std::fs::create_dir_all(dir.join("video")).unwrap();
    std::fs::write(dir.join("video/track.mp4"), track).unwrap();
    let mut media = format!(
        "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-MAP:URI=\"track.mp4\",BYTERANGE=\"{init_len}@0\"\n"
    );
    for range in &ranges {
        media += &format!(
            "#EXTINF:2.0,\n#EXT-X-BYTERANGE:{}@{}\ntrack.mp4\n",
            range.length, range.offset
        );
    }
    media += "#EXT-X-ENDLIST\n";
    std::fs::write(dir.join("video/media.m3u8"), media).unwrap();
    let playlist = dir.join("ranged.m3u8");
    std::fs::write(
        &playlist,
        "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=9000\nvideo/media.m3u8\n",
    )
    .unwrap();

    let mpd = convert(&playlist).await.unwrap();
    let set = set_of(&mpd, "video");
    assert_eq!(set.representations[0].bandwidth, 9000);
    let list = list(set, 0);
    assert_eq!(list.init_range.unwrap().length, init_len);
    assert_eq!(
        list.presentation_time_offset,
        (START_NS / 1_000_000_000 + SEGMENT_SECONDS) * TICKS_PER_SECOND
    );
    let listed: Vec<ByteRange> = list
        .segments
        .iter()
        .map(|segment| segment.media_range.unwrap())
        .collect();
    assert_eq!(listed, ranges);
    assert_plays_the_same(&playlist, &mpd, ByteStreamEncoding::IsoBmff).await;
}

#[tokio::test]
async fn an_http_playlist_and_early_audio_keep_the_video_timeline() {
    const AUDIO_LEAD_NS: u64 = 200_000_000;
    let mut muxer = TsMux::new(2);
    muxer.configure_pipeline(0, &h264_caps()).unwrap();
    muxer.configure_pipeline(1, &aac_caps()).unwrap();
    let audio = audio_access_units(GOPS * GOP)
        .into_iter()
        .map(|(bytes, timing)| {
            let pts_ns = timing.pts_ns + START_NS - AUDIO_LEAD_NS;
            (1, bytes, FrameTiming { pts_ns, ..timing })
        });
    let mut units: Vec<_> = video_access_units()
        .into_iter()
        .map(|(bytes, timing)| (0, bytes, timing))
        .chain(audio)
        .collect();
    units.sort_by_key(|(_, _, timing)| timing.pts_ns);
    let mut muxed = CaptureSink::default();
    for (input, bytes, timing) in units {
        muxer
            .process(input, frame(bytes, timing), &mut muxed)
            .await
            .unwrap();
    }
    for input in 0..2 {
        muxer
            .process(input, PipelinePacket::Eos, &mut muxed)
            .await
            .unwrap();
    }
    let ts: Vec<u8> = muxed.frames.into_iter().flat_map(|(ts, _)| ts).collect();
    let video_start = {
        use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter, STREAM_TYPE_H264};
        let (mut splitter, mut demuxer) = (TsPacketSplitter::new(), TsDemuxer::new());
        splitter.push(&ts, &mut demuxer);
        demuxer.flush();
        let units = demuxer.take_units();
        units
            .iter()
            .filter(|unit| unit.stream_type == STREAM_TYPE_H264)
            .filter_map(|unit| unit.pts_90khz)
            .min()
            .unwrap()
    };
    assert!(first_pts_ticks(&ts) < video_start);

    let host = http_routes::serve(move |path| match path {
        "/show/media.m3u8" => {
            Some(b"#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4.0,\na.ts\n#EXT-X-ENDLIST\n".to_vec())
        }
        "/show/a.ts" => Some(ts.clone()),
        _ => None,
    });
    let mpd = mpd_from_hls(&format!("{host}/show/media.m3u8"))
        .await
        .unwrap();
    assert_eq!(mpd.base_url, Some(format!("{host}/show/")));
    let set = &mpd.periods[0].adaptation_sets[0];
    assert_eq!(
        set.representations[0].codecs,
        Some(format!("{FIXTURE_CODECS},mp4a.40.2"))
    );
    assert_eq!(set.content_components, ["video", "audio"]);
    assert_eq!(list(set, 0).presentation_time_offset, video_start);
}

#[tokio::test]
async fn mpeg_ts_audio_codecs_are_named() {
    let fixture = |name: &str| format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    let dir = work_dir("audio-codecs");
    let muxed = [
        ("ac3_stereo_48000.ac3", "ac3parse", "ac-3"),
        ("mp3_stereo_44100_id3v2.mp3", "mpegaudioparse", "mp4a.40.34"),
    ];
    for (name, parser, codecs) in muxed {
        let pipeline = format!(
            "filesrc location={} ! {parser} ! mpegtsmux ! filesink location={}",
            fixture(name),
            dir.join(format!("{codecs}.ts")).display()
        );
        assert!(launch(&[], &pipeline).status.success(), "{pipeline}");
    }
    std::fs::copy(fixture("eac3_48000_ffmpeg.ts"), dir.join("ec-3.ts")).unwrap();
    let playlist = dir.join("audio.m3u8");
    for codecs in ["ac-3", "mp4a.40.34", "ec-3"] {
        let media = format!(
            "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.0,\n{codecs}.ts\n#EXT-X-ENDLIST\n"
        );
        std::fs::write(&playlist, media).unwrap();
        let mpd = convert(&playlist).await.unwrap();
        let representation = &set_of(&mpd, "audio").representations[0];
        assert_eq!(representation.codecs.as_deref(), Some(codecs));
        assert_eq!(representation.mime_type.as_deref(), Some("audio/mp2t"));
    }
}

#[tokio::test]
async fn webvtt_cue_times_line_up_with_the_media() {
    // cue time 0 is one second before the first video frame
    const CUE_LEAD_SECONDS: u64 = 1;
    let dir = work_dir("subtitles");
    let ts = mux_ts(&video_access_units()).await;
    package(&dir, &[], &[(ByteStreamEncoding::MpegTs, ts)]).await;
    let media = std::fs::read_to_string(dir.join("stream_0.m3u8")).unwrap();
    let first = media.lines().find(|line| line.ends_with(".ts")).unwrap();
    let start = first_pts_ticks(&std::fs::read(dir.join(first)).unwrap());
    let write_cues = |cue_zero: u64| {
        let cues = format!(
            "WEBVTT\nX-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:{cue_zero}\n\n00:01.000 --> 00:02.000\nhello\n"
        );
        std::fs::write(dir.join("cues.vtt"), cues).unwrap();
    };
    std::fs::write(
        dir.join("cues.m3u8"),
        "#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4.0,\ncues.vtt\n#EXT-X-ENDLIST\n",
    )
    .unwrap();
    let playlist = dir.join("subtitled.m3u8");
    std::fs::write(
        &playlist,
        "#EXTM3U\n\
         #EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"subs\",NAME=\"English\",LANGUAGE=\"en\",URI=\"cues.m3u8\"\n\
         #EXT-X-STREAM-INF:BANDWIDTH=9000,SUBTITLES=\"subs\"\n\
         stream_0.m3u8\n",
    )
    .unwrap();

    write_cues(start - CUE_LEAD_SECONDS * TICKS_PER_SECOND);
    let mpd = convert(&playlist).await.unwrap();
    let set = set_of(&mpd, "text");
    assert_eq!(set.lang.as_deref(), Some("en"));
    assert_eq!(
        set.representations[0].mime_type.as_deref(),
        Some("text/vtt")
    );
    assert_eq!(
        list(set, 0).presentation_time_offset,
        CUE_LEAD_SECONDS * TICKS_PER_SECOND
    );

    write_cues(start + TICKS_PER_SECOND);
    assert_eq!(
        convert(&playlist).await,
        Err(HlsToMpdFailure::CuesBeforePeriodStart)
    );
}

#[tokio::test]
async fn playlists_dash_cannot_describe_are_refused() {
    let dir = work_dir("refused");
    let cases = [
        ("#EXTINF:2.0,\na.ts\n", HlsToMpdFailure::Live),
        ("#EXT-X-ENDLIST\n", HlsToMpdFailure::NoSegments),
        (
            "#EXT-X-KEY:METHOD=AES-128,URI=\"key\"\n#EXTINF:2.0,\na.ts\n#EXT-X-ENDLIST\n",
            HlsToMpdFailure::Encrypted,
        ),
        (
            "#EXT-X-GAP\n#EXTINF:2.0,\na.ts\n#EXT-X-ENDLIST\n",
            HlsToMpdFailure::SegmentWithoutFile,
        ),
        (
            "#EXTINF:bogus,\na.ts\n#EXT-X-ENDLIST\n",
            HlsToMpdFailure::SegmentWithoutDuration,
        ),
        (
            "#EXTINF:2.0,\n#EXT-X-BYTERANGE:18446744073709551615@2\na.ts\n#EXT-X-ENDLIST\n",
            HlsToMpdFailure::EmptyByteRange,
        ),
        (
            "#EXTINF:2.0,\na\u{1}.ts\n#EXT-X-ENDLIST\n",
            HlsToMpdFailure::ControlCharacter,
        ),
        (
            "#EXTINF:2.0,\nadts.aac\n#EXT-X-ENDLIST\n",
            HlsToMpdFailure::UnsupportedMedia,
        ),
    ];
    std::fs::write(
        dir.join("adts.aac"),
        include_bytes!("fixtures/aac_stereo_44100.adts"),
    )
    .unwrap();
    let playlist = dir.join("refused.m3u8");
    for (tags, reason) in cases {
        std::fs::write(&playlist, format!("#EXTM3U\n{tags}")).unwrap();
        assert_eq!(convert(&playlist).await, Err(reason), "{tags}");
    }
}
