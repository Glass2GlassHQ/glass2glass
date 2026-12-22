// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "http-server", feature = "dash", feature = "mp4-cenc"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink, FRAME_25FPS_NS, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, dash_sink, end_inputs, mux, read_mpd, template, Body,
};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};
#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
use cenc_fixture::{demux, frame_bytes};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_cancel, splice_insert, splice_packet, time_signal, Break};

use std::path::{Path, PathBuf};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    ByteStreamEncoding, Caps, G2gError, MultiInputElement, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::mpd::{parse_sidx, Mpd, Representation, SegmentSource};
use g2g_plugins::tsmuxn::TsMux;

type Fragments = Vec<(Vec<u8>, FrameTiming)>;

const GOPS: usize = 8;
const VIDEO: usize = 0;
const AUDIO: usize = 1;
const KEY: &str = "00112233445566778899aabbccddeeff";
const KID: &str = "102132435465768798a9bacbdcedfe0f";

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2844", name)
}

fn splicing_sink(dir: &Path, inputs: usize) -> DashSink {
    let mut sink = dash_sink(dir, inputs, 2);
    sink.set_property("splice-periods", PropValue::Bool(true))
        .unwrap();
    sink
}

fn set(sink: &mut DashSink, name: &str, value: PropValue) {
    sink.set_property(name, value).unwrap();
}

async fn video_fragments() -> Fragments {
    mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await
}

// 700 ms fragments, so a splice on a whole second falls inside one
fn audio_mux() -> Mp4MuxN {
    cmaf_mux().with_fragment_duration_ms(700)
}

async fn audio_fragments(mux_audio: Mp4MuxN) -> Fragments {
    mux(mux_audio, &aac_caps(), &audio_access_units(GOPS * GOP)).await
}

async fn send_cue(sink: &mut DashSink, input: usize, section: Vec<u8>, pts_ns: u64) {
    sink.process(input, splice_packet(section, pts_ns), &mut NullSink)
        .await
        .unwrap();
}

// every input's fragments in presentation order, as a live pipeline delivers them
async fn feed_interleaved(sink: &mut DashSink, inputs: &[Fragments]) {
    let mut frames: Vec<(usize, &(Vec<u8>, FrameTiming))> = inputs
        .iter()
        .enumerate()
        .flat_map(|(input, frames)| frames.iter().map(move |frame| (input, frame)))
        .collect();
    frames.sort_by_key(|(_, (_, timing))| timing.pts_ns);
    for (input, (bytes, timing)) in frames {
        sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
}

fn configure(sink: &mut DashSink, inputs: usize) {
    for input in 0..inputs {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
    }
}

fn period_starts(mpd: &Mpd) -> Vec<f64> {
    mpd.periods.iter().map(|period| period.start_secs).collect()
}

fn representation(mpd: &Mpd, period: usize, set: usize) -> &Representation {
    &mpd.periods[period].adaptation_sets[set].representations[0]
}

// every Period's segments of one representation, in order, behind the init segment
fn presentation_bytes(dir: &Path, mpd: &Mpd, set: usize) -> Vec<u8> {
    let first = representation(mpd, 0, set);
    let init = template(first).init_url(&first.id).unwrap();
    let mut bytes = std::fs::read(dir.join(init)).unwrap();
    for period in 0..mpd.periods.len() {
        let listed = representation(mpd, period, set);
        for segment in template(listed).segments(mpd.duration_secs) {
            let url = template(listed).media_url(&listed.id, segment);
            bytes.extend(std::fs::read(dir.join(url)).unwrap());
        }
    }
    bytes
}

fn ad_break() -> Vec<u8> {
    splice_insert(
        7,
        3.0,
        Some(Break {
            secs: 2.0,
            auto_return: true,
        }),
    )
}

#[tokio::test]
async fn every_track_starts_the_ad_and_the_content_after_it_together() {
    let dir = work_dir("static");
    let clear_audio = audio_fragments(audio_mux()).await;
    let mut sink = splicing_sink(&dir, 2);
    configure(&mut sink, 2);
    // the cue repeats, and its splice makes one Period
    send_cue(&mut sink, VIDEO, ad_break(), 0).await;
    send_cue(&mut sink, VIDEO, ad_break(), 0).await;
    feed_interleaved(&mut sink, &[video_fragments().await, clear_audio.clone()]).await;
    end_inputs(&mut sink, 2).await;

    let mpd = read_mpd(&dir);
    assert_eq!(period_starts(&mpd), [0.0, 3.0, 5.0]);
    assert_eq!(mpd.periods[1].duration_secs, Some(2.0));
    assert_eq!(mpd.duration_secs, GOPS as f64);
    for period in 0..3 {
        for set in [VIDEO, AUDIO] {
            let listed = template(representation(&mpd, period, set));
            let offset = mpd.periods[period].start_secs * f64::from(listed.timescale);
            assert_eq!(listed.presentation_time_offset, offset as u64);
            let first = listed.segments(mpd.duration_secs)[0];
            assert_eq!(first.time, listed.presentation_time_offset);
        }
    }
    // cut two seconds in by target-duration, then at the splice
    let content = template(representation(&mpd, 0, VIDEO)).segments(mpd.duration_secs);
    let ticks: Vec<u64> = content.iter().map(|segment| segment.duration).collect();
    assert_eq!(ticks, [180_000, 90_000]);

    let source: Vec<Vec<u8>> = clear_audio.into_iter().map(|(bytes, _)| bytes).collect();
    let packaged = demux(&presentation_bytes(&dir, &mpd, AUDIO), &[]).await;
    let whole = demux(&source.concat(), &[]).await;
    assert_eq!(frame_bytes(&packaged), frame_bytes(&whole));
    let times = |tracks: &[cenc_fixture::Track]| -> Vec<u64> {
        tracks[0].frames.iter().map(|(_, t)| t.pts_ns).collect()
    };
    assert_eq!(times(&packaged), times(&whole));
}

#[tokio::test]
async fn a_split_encrypted_fragment_still_decrypts() {
    let hex = |text: &str| -> [u8; 16] {
        core::array::from_fn(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
    };
    for scheme in ["cenc", "cbcs"] {
        let dir = work_dir(scheme);
        let mut encrypting = audio_mux();
        for (name, value) in [
            ("encryption-scheme", scheme),
            ("encryption-key", KEY),
            ("encryption-kid", KID),
        ] {
            encrypting
                .set_property(name, PropValue::Str(value.into()))
                .unwrap();
        }
        let encrypted = audio_fragments(encrypting).await;
        let mut sink = splicing_sink(&dir, 2);
        configure(&mut sink, 2);
        send_cue(&mut sink, VIDEO, ad_break(), 0).await;
        feed_interleaved(&mut sink, &[video_fragments().await, encrypted]).await;
        end_inputs(&mut sink, 2).await;

        let mpd = read_mpd(&dir);
        assert_eq!(mpd.periods.len(), 3);
        let keys = [(hex(KID), hex(KEY))];
        let packaged = demux(&presentation_bytes(&dir, &mpd, AUDIO), &keys).await;
        let clear: Vec<Vec<u8>> = audio_fragments(audio_mux())
            .await
            .into_iter()
            .map(|(bytes, _)| bytes)
            .collect();
        let clear = demux(&clear.concat(), &[]).await;
        assert_eq!(frame_bytes(&packaged), frame_bytes(&clear), "{scheme}");
    }
}

#[tokio::test]
async fn a_splice_between_keyframes_waits_for_the_next_one() {
    let dir = work_dir("off-grid");
    let mut sink = splicing_sink(&dir, 2);
    configure(&mut sink, 2);
    send_cue(&mut sink, VIDEO, time_signal(2.4), 0).await;
    let first_event = splice_insert(1, 5.0, None);
    send_cue(&mut sink, VIDEO, first_event, 0).await;
    send_cue(&mut sink, VIDEO, splice_cancel(1), 0).await;
    feed_interleaved(
        &mut sink,
        &[video_fragments().await, audio_fragments(audio_mux()).await],
    )
    .await;
    end_inputs(&mut sink, 2).await;
    let mpd = read_mpd(&dir);
    assert_eq!(period_starts(&mpd), [0.0, 3.0]);
    let audio = template(representation(&mpd, 1, AUDIO));
    assert_eq!(audio.segments(mpd.duration_secs)[0].time, 3 * 48_000);
}

#[tokio::test]
async fn splice_times_follow_the_pipeline_clock_of_a_stream_starting_late() {
    const STREAM_START_NS: u64 = 40_000_000_000;
    let dir = work_dir("late-start");
    let shifted = |units: Fragments| -> Fragments {
        units
            .into_iter()
            .map(|(bytes, mut timing)| {
                timing.pts_ns += STREAM_START_NS;
                if timing.dts_ns != 0 || timing.keyframe {
                    timing.dts_ns = timing.pts_ns;
                }
                (bytes, timing)
            })
            .collect()
    };
    let video = mux(cmaf_mux(), &h264_caps(), &shifted(synthetic_aus(GOPS))).await;
    let mut sink = splicing_sink(&dir, 1);
    configure(&mut sink, 1);
    let cue = splice_insert(7, 44.0, None);
    send_cue(&mut sink, VIDEO, cue, STREAM_START_NS + FRAME_25FPS_NS).await;
    feed_interleaved(&mut sink, &[video]).await;
    end_inputs(&mut sink, 1).await;
    let mpd = read_mpd(&dir);
    assert_eq!(period_starts(&mpd), [0.0, 4.0]);
    assert_eq!(mpd.duration_secs, GOPS as f64);
    let first = template(representation(&mpd, 0, VIDEO));
    assert_eq!(first.presentation_time_offset, 40 * 90_000);
    assert_eq!(first.segments(4.0)[0].time, first.presentation_time_offset);
}

#[tokio::test]
async fn a_live_window_drops_the_periods_it_has_left() {
    let dir = work_dir("live");
    let mut sink = splicing_sink(&dir, 2);
    set(&mut sink, "dynamic", PropValue::Bool(true));
    set(&mut sink, "target-duration", PropValue::Uint(1));
    set(&mut sink, "max-files", PropValue::Uint(3));
    configure(&mut sink, 2);
    send_cue(&mut sink, VIDEO, ad_break(), 0).await;
    let (video, audio) = (video_fragments().await, audio_fragments(cmaf_mux()).await);
    // the fifth fragment closes the ad's first second
    let first_half = [video[..5].to_vec(), audio[..5].to_vec()];
    feed_interleaved(&mut sink, &first_half).await;
    let mpd = read_mpd(&dir);
    assert!(mpd.dynamic);
    assert_eq!(period_starts(&mpd), [0.0, 3.0]);
    assert_eq!(mpd.periods[1].adaptation_sets.len(), 2);

    let second_half = [video[5..].to_vec(), audio[5..].to_vec()];
    feed_interleaved(&mut sink, &second_half).await;
    let mpd = read_mpd(&dir);
    let ids: Vec<&str> = mpd.periods.iter().filter_map(|p| p.id.as_deref()).collect();
    assert_eq!(ids, ["1", "2"]);
    assert_eq!(period_starts(&mpd), [3.0, 5.0]);
    let ad = template(representation(&mpd, 0, VIDEO));
    assert_eq!(ad.segments(mpd.duration_secs).len(), 1);
    assert_eq!(ad.presentation_time_offset, 270_000);
    end_inputs(&mut sink, 2).await;
}

#[tokio::test]
async fn on_demand_writes_a_file_per_period() {
    let dir = work_dir("on-demand");
    let mut sink = splicing_sink(&dir, 2);
    set(&mut sink, "profile", PropValue::Str("on-demand".into()));
    configure(&mut sink, 2);
    send_cue(&mut sink, VIDEO, ad_break(), 0).await;
    feed_interleaved(
        &mut sink,
        &[video_fragments().await, audio_fragments(audio_mux()).await],
    )
    .await;
    end_inputs(&mut sink, 2).await;
    let mpd = read_mpd(&dir);
    let names = ["video_0.mp4", "video_0_p1.mp4", "video_0_p2.mp4"];
    let seconds = [3, 2, 3];
    for (period, (name, seconds)) in names.into_iter().zip(seconds).enumerate() {
        let listed = representation(&mpd, period, VIDEO);
        assert_eq!(listed.base_url.as_deref(), Some(name));
        let SegmentSource::Base(base) = &listed.source else {
            panic!("on-demand addresses media through SegmentBase");
        };
        let start = mpd.periods[period].start_secs * f64::from(base.timescale);
        assert_eq!(base.presentation_time_offset, start as u64);
        let file = std::fs::read(dir.join(name)).unwrap();
        let sidx = parse_sidx(&file[base.index_range.offset as usize..]).unwrap();
        let ticks: u64 = sidx.entries.iter().map(|entry| entry.duration).sum();
        assert_eq!(ticks, seconds * u64::from(base.timescale));
        let samples = demux(&file, &[]).await;
        assert_eq!(samples[0].frames.len(), seconds as usize * GOP);
    }
}

#[tokio::test]
async fn dashsrc_plays_every_period() {
    let dir = work_dir("play");
    let mut sink = splicing_sink(&dir, 1);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    set(
        &mut sink,
        "http-address",
        PropValue::Str("127.0.0.1".into()),
    );
    set(&mut sink, "http-port", PropValue::Uint(u64::from(port)));
    configure(&mut sink, 1);
    send_cue(&mut sink, VIDEO, ad_break(), 0).await;
    let video = video_fragments().await;
    feed_interleaved(&mut sink, std::slice::from_ref(&video)).await;
    end_inputs(&mut sink, 1).await;

    let mut src = DashSrc::new(format!("http://127.0.0.1:{port}/dash.mpd"));
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut body = Body::default();
    src.run(&mut body).await.unwrap();
    let played = demux(&body.0, &[]).await;
    let source: Vec<Vec<u8>> = video.into_iter().map(|(bytes, _)| bytes).collect();
    assert_eq!(
        frame_bytes(&played),
        frame_bytes(&demux(&source.concat(), &[]).await)
    );
}

// the whole of one rendition arrives and ends before the other starts
#[tokio::test]
async fn a_ladder_switches_periods_together_in_any_arrival_order() {
    for first_to_arrive in [0, 1] {
        let dir = work_dir(&format!("ladder-{first_to_arrive}"));
        let mut sink = splicing_sink(&dir, 2);
        configure(&mut sink, 2);
        send_cue(&mut sink, 0, ad_break(), 0).await;
        send_cue(&mut sink, 1, ad_break(), 0).await;
        for input in [first_to_arrive, 1 - first_to_arrive] {
            for (bytes, timing) in video_fragments().await {
                sink.process(input, frame(bytes, timing), &mut NullSink)
                    .await
                    .unwrap();
            }
            sink.process(input, PipelinePacket::Eos, &mut NullSink)
                .await
                .unwrap();
        }
        let mpd = read_mpd(&dir);
        assert_eq!(period_starts(&mpd), [0.0, 3.0, 5.0]);
        for period in &mpd.periods {
            let ladder = &period.adaptation_sets[0].representations;
            assert_eq!(ladder.len(), 2);
            assert_eq!(template(&ladder[0]).timeline, template(&ladder[1]).timeline);
        }
    }
}

#[derive(Default)]
struct PacketLog(Vec<PipelinePacket>);

impl OutputSink for PacketLog {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.0.extend(packet_slot.take());
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

// one stream through mpegtsmux, as every packet it pushes downstream
async fn transport_stream(caps: &Caps, units: Fragments, cue: Option<Vec<u8>>) -> PacketLog {
    let mut mux = TsMux::new(1);
    mux.configure_pipeline(0, caps).unwrap();
    let mut log = PacketLog::default();
    if let Some(section) = cue {
        mux.process(0, splice_packet(section, 0), &mut log)
            .await
            .unwrap();
    }
    for (bytes, timing) in units {
        mux.process(0, frame(bytes, timing), &mut log)
            .await
            .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut log).await.unwrap();
    log
}

#[tokio::test]
async fn transport_streams_start_a_period_together_and_keep_the_muxer_offset() {
    // what tsmux adds to every timestamp it writes
    const DECODER_DELAY_TICKS: u64 = 9_000;
    const TS_CLOCK_HZ: f64 = 90_000.0;
    let dir = work_dir("mpeg-ts");
    let mut sink = splicing_sink(&dir, 2);
    for input in [VIDEO, AUDIO] {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::MpegTs))
            .unwrap();
    }
    let units = with_parameter_sets(synthetic_aus(GOPS));
    let video = transport_stream(&h264_caps(), units, Some(ad_break())).await;
    let audio = transport_stream(&aac_caps(), audio_access_units(GOPS * GOP), None).await;
    assert!(matches!(video.0[0], PipelinePacket::SpliceInfo(_)));
    let mut written = [Vec::new(), Vec::new()];
    let mut packets: Vec<(usize, PipelinePacket)> = Vec::new();
    for (input, log) in [(VIDEO, video), (AUDIO, audio)] {
        packets.extend(log.0.into_iter().map(|packet| (input, packet)));
    }
    let position = |packet: &PipelinePacket| match packet {
        PipelinePacket::DataFrame(frame) => frame.timing.pts_ns,
        PipelinePacket::SpliceInfo(_) => 0,
        _ => u64::MAX,
    };
    packets.sort_by_key(|(_, packet)| position(packet));
    for (input, packet) in packets {
        if let PipelinePacket::DataFrame(frame) = &packet {
            written[input].extend_from_slice(frame.domain.as_system_slice().unwrap());
        }
        sink.process(input, packet, &mut NullSink).await.unwrap();
    }
    end_inputs(&mut sink, 2).await;

    let mpd = read_mpd(&dir);
    assert_eq!(period_starts(&mpd), [0.0, 3.0, 5.0]);
    for set in [VIDEO, AUDIO] {
        let mut listed_bytes = Vec::new();
        for period in 0..mpd.periods.len() {
            let listed = representation(&mpd, period, set);
            let addressing = template(listed);
            let start_ticks = (mpd.periods[period].start_secs * TS_CLOCK_HZ) as u64;
            assert_eq!(
                addressing.presentation_time_offset,
                start_ticks + DECODER_DELAY_TICKS
            );
            let segments = addressing.segments(mpd.duration_secs);
            assert_eq!(segments[0].time, addressing.presentation_time_offset);
            for segment in segments {
                let url = addressing.media_url(&listed.id, segment);
                listed_bytes.extend(std::fs::read(dir.join(url)).unwrap());
            }
        }
        assert_eq!(listed_bytes, written[set]);
    }
    let content = template(representation(&mpd, 0, VIDEO)).segments(mpd.duration_secs);
    let ticks: Vec<u64> = content.iter().map(|segment| segment.duration).collect();
    assert_eq!(ticks, [180_000, 90_000]);
}

#[tokio::test]
async fn a_muxed_program_starts_its_periods_on_the_video_keyframe() {
    let dir = work_dir("mpeg-ts-muxed");
    let units = with_parameter_sets(synthetic_aus(GOPS));
    let ts = mux_av_ts(&units, &audio_access_units(GOPS * GOP)).await;
    let mut sink = splicing_sink(&dir, 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    // the splice time is 2.4 s, and the next keyframe is at 3 s
    send_cue(&mut sink, 0, time_signal(2.4), 0).await;
    for (bytes, timing) in ts {
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(&mut sink, 1).await;
    let mpd = read_mpd(&dir);
    assert_eq!(period_starts(&mpd), [0.0, 3.0]);
    let first_period = template(representation(&mpd, 0, 0)).segments(mpd.duration_secs);
    let ticks: u64 = first_period.iter().map(|segment| segment.duration).sum();
    assert_eq!(ticks, 3 * 90_000);
}
