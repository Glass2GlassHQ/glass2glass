// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M362 - demuxer seek (`Fmp4Demux` over a seekable `FileSrc`). A demuxer is a
//! transform with no random access; it becomes seek-aware by driving its
//! upstream byte source. The app seeks the demuxer (time); the demuxer asks
//! `FileSrc` to reposition (byte offset 0, re-scan), resets its parser on the
//! returned `Flush`, and re-syncs from the keyframe at or before the target.
//!
//! The clip has keyframes at AU 0 and AU 4. A seek to a time after AU 5 must
//! resume from AU 4 (the last keyframe <= target), with the parameter sets
//! re-prepended so a decoder can start, and a fresh segment emitted.
//!
//! The pipeline is driven as a manual `FileSrc -> Fmp4Demux -> capture` chain so
//! the test exercises the real byte-seek round-trip (FileSrc repositions, the
//! demuxer resets and re-syncs) without the graph runner's startup negotiation,
//! which is orthogonal here (`Fmp4Demux` advertises runtime-refined geometry, so
//! a real graph puts an `h264parse` after it to fixate).

#![cfg(feature = "std")]

use core::future::Future;
use core::pin::Pin;

use g2g_core::element::{AsyncElement, OutputSink, PushOutcome};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::memory::MemoryDomain;
use g2g_core::runtime::{SeekController, SourceLoop};
use g2g_core::{
    ByteStreamEncoding, Caps, Dim, G2gError, MultiInputElement, Rate, Seek, SeekFlags, Segment,
    VideoCodec,
};
use g2g_plugins::filesrc::FileSrc;
use g2g_plugins::fmp4demux::Fmp4Demux;
use g2g_plugins::mp4muxn::Mp4MuxN;

use std::path::PathBuf;

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g_m362_{}_{}.mp4", std::process::id(), name))
}

fn h264_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

fn au_frame(bytes: Vec<u8>, pts_ns: u64, seq: u64) -> Frame {
    Frame::from_system_bytes(
        bytes,
        FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns: 33_333_333,
            ..FrameTiming::default()
        },
        seq,
    )
}

/// Concatenate the ISO-BMFF byte stream `Mp4MuxN` forwards.
#[derive(Default)]
struct Bytes {
    out: Vec<u8>,
}
impl OutputSink for Bytes {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let packet = packet_slot.take().expect("poll_push without a packet");
        core::task::Poll::Ready({
            if let PipelinePacket::DataFrame(Frame {
                domain: MemoryDomain::System(s),
                ..
            }) = packet
            {
                self.out.extend_from_slice(s.as_slice());
            }
            Ok(PushOutcome::Accepted)
        })
    }
}

/// Records the demuxed access units, the `Flush`, the resume segment, and caps.
#[derive(Default)]
struct Capture {
    frames: Vec<Vec<u8>>,
    frame_pts: Vec<u64>,
    frame_ends: Vec<u64>,
    flushes: usize,
    segment_starts: Vec<u64>,
    // each segment with the number of frames out before it
    segments: Vec<(usize, Segment)>,
    caps: usize,
    // issued through the controller once this many frames are out
    seek_after_frames: Option<(usize, SeekController, Seek)>,
}
impl OutputSink for Capture {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let packet = packet_slot.take().expect("poll_push without a packet");
        core::task::Poll::Ready({
            match packet {
                PipelinePacket::DataFrame(Frame {
                    domain: MemoryDomain::System(s),
                    timing,
                    ..
                }) => {
                    self.frames.push(s.as_slice().to_vec());
                    self.frame_pts.push(timing.pts_ns);
                    self.frame_ends.push(timing.pts_ns + timing.duration_ns);
                    if let Some((frames, controller, seek)) = &self.seek_after_frames {
                        if self.frames.len() == *frames {
                            controller.seek(*seek);
                        }
                    }
                }
                PipelinePacket::Flush => self.flushes += 1,
                PipelinePacket::Segment(segment) => {
                    self.segment_starts.push(segment.start);
                    self.segments.push((self.frames.len(), segment));
                }
                PipelinePacket::CapsChanged(_) => self.caps += 1,
                _ => {}
            }
            Ok(PushOutcome::Accepted)
        })
    }
}

/// Adapter sink that feeds each packet `FileSrc` emits straight into the demuxer,
/// whose own output lands in `capture`: a `FileSrc -> Fmp4Demux -> capture` chain
/// in one task, so the byte-seek the demuxer drives round-trips to `FileSrc`.
struct Chain<'a> {
    demux: &'a mut Fmp4Demux,
    capture: &'a mut Capture,
}
impl OutputSink for Chain<'_> {
    fn poll_push(
        &mut self,
        cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let packet = packet.take().expect("poll_push without a packet");
        let mut fut = self.demux.process(packet, self.capture);
        match fut.as_mut().poll(cx) {
            core::task::Poll::Ready(r) => {
                core::task::Poll::Ready(r.map(|()| PushOutcome::Accepted))
            }
            // In-memory test elements never block: their only awaits are
            // pushes into always-ready capture sinks.
            core::task::Poll::Pending => panic!("element future did not resolve in one poll"),
        }
    }
}

/// Mux the access units to an fMP4 byte buffer via `Mp4MuxN`.
async fn make_fmp4(aus: &[Vec<u8>]) -> Vec<u8> {
    let mut mux = Mp4MuxN::new(1);
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    let mut bytes = Bytes::default();
    for (i, au) in aus.iter().enumerate() {
        mux.process(
            0,
            PipelinePacket::DataFrame(au_frame(au.clone(), i as u64 * 33_333_333, i as u64)),
            &mut bytes,
        )
        .await
        .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut bytes)
        .await
        .unwrap();
    bytes.out
}

/// Run a `FileSrc(path) -> Fmp4Demux -> Capture` chain to EOS.
async fn run_chain(src: &mut FileSrc, demux: &mut Fmp4Demux) -> Capture {
    run_chain_into(src, demux, Capture::default()).await
}

async fn run_chain_into(src: &mut FileSrc, demux: &mut Fmp4Demux, capture: Capture) -> Capture {
    let caps = {
        let c: Pin<Box<dyn Future<Output = _>>> = Box::pin(src.intercept_caps());
        c.await.expect("probe")
    };
    src.configure_pipeline(&caps).expect("configure src");
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .expect("configure demux");
    let mut capture = capture;
    {
        let mut chain = Chain {
            demux,
            capture: &mut capture,
        };
        src.run(&mut chain).await.expect("filesrc runs");
    }
    capture
}

// 8 AUs; keyframes (IDR, NAL type 5) at index 0 and 4.
fn two_gop_access_units() -> Vec<Vec<u8>> {
    let sps = [0x67u8, 0x42, 0xC0, 0x1E, 0x11, 0x22];
    let pps = [0x68u8, 0xCE, 0x3C, 0x80];
    let sc = &[0, 0, 0, 1][..];
    let idr0: Vec<u8> = [sc, &sps, sc, &pps, sc, &[0x65, 0xA0]].concat();
    let idr4: Vec<u8> = [sc, &[0x65, 0xA4]].concat(); // bare IDR: param sets re-prepended on resume
    let p = |f: u8| [sc, &[0x41, f][..]].concat();
    vec![idr0, p(1), p(2), p(3), idr4, p(5), p(6), p(7)]
}

// the second GOP, from AU 4
const SECOND_GOP_FRAMES: usize = 4;

#[tokio::test]
async fn fmp4demux_seeks_to_the_target_keyframe_over_filesrc() {
    let aus = two_gop_access_units();

    let fmp4 = make_fmp4(&aus).await;
    let path = temp_path("seek");
    std::fs::write(&path, &fmp4).unwrap();

    // `byte` drives FileSrc (and is the demuxer's upstream); `time` is the
    // app-facing time seek. Seek to 180 ms: between AU 5 (167 ms) and AU 6
    // (200 ms), so the demuxer must resume from the keyframe AU 4 (133 ms).
    let target_ns = 180_000_000;
    let byte = SeekController::new();
    let time = SeekController::new();
    time.seek(Seek::flush_to(target_ns));

    let mut src = FileSrc::new(
        &path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        },
    )
    .with_chunk_size(64) // many chunks: FileSrc observes the byte-seek mid-read
    .with_seek(byte.clone());
    let mut demux = Fmp4Demux::new().with_seek(time.clone(), byte.clone());

    let cap = run_chain(&mut src, &mut demux).await;

    // Re-synced from AU 4: exactly the tail idr4, p5, p6, p7.
    assert_eq!(
        cap.frames.len(),
        SECOND_GOP_FRAMES,
        "resumed from the keyframe before the target (AU 4) to the end"
    );
    assert!(
        cap.flushes >= 1,
        "the upstream byte-seek flushed downstream"
    );
    assert_eq!(
        cap.segment_starts.last(),
        Some(&target_ns),
        "the resume segment starts at the target, so a decoder drops AU 4 and AU 5"
    );
    assert_eq!(
        cap.caps, 1,
        "caps announced exactly once despite the re-scan"
    );

    // The first resumed frame is the IDR with parameter sets re-prepended.
    let first = &cap.frames[0];
    assert!(
        first.windows(2).any(|w| w == [0x65, 0xA4]),
        "resumed at AU 4's IDR"
    );
    assert!(
        first.windows(2).any(|w| w == [0x67, 0x42]),
        "parameter sets re-prepended for resume"
    );
    // No pre-target frames leaked through.
    assert!(
        !cap.frames
            .iter()
            .any(|f| f.windows(2).any(|w| w == [0x65, 0xA0])),
        "the pre-target keyframe (AU 0) was discarded"
    );

    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn no_seek_demuxes_the_whole_clip_over_filesrc() {
    let sc = &[0, 0, 0, 1][..];
    let sps = [0x67u8, 0x42, 0xC0, 0x1E, 0x11, 0x22];
    let pps = [0x68u8, 0xCE, 0x3C, 0x80];
    let idr0: Vec<u8> = [sc, &sps, sc, &pps, sc, &[0x65, 0xA0]].concat();
    let p = |f: u8| [sc, &[0x41, f][..]].concat();
    let aus = vec![idr0, p(1), p(2), p(3)];
    let fmp4 = make_fmp4(&aus).await;
    let path = temp_path("noseek");
    std::fs::write(&path, &fmp4).unwrap();

    let mut src = FileSrc::new(
        &path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        },
    )
    .with_chunk_size(64);
    let mut demux = Fmp4Demux::new();
    let cap = run_chain(&mut src, &mut demux).await;

    // All four access units recovered when not seeking (no flush, one caps).
    assert_eq!(cap.frames.len(), 4);
    assert_eq!(cap.flushes, 0);
    assert_eq!(cap.caps, 1);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn a_non_flushing_seek_carries_running_time_on_from_the_end_of_the_last_frame() {
    let fmp4 = make_fmp4(&two_gop_access_units()).await;
    let path = temp_path("nonflushing");
    std::fs::write(&path, &fmp4).unwrap();

    // in the second GOP, as in the flushing seek above
    let target_ns = 180_000_000;
    let frames_before_seek = 2;
    let byte = SeekController::new();
    let time = SeekController::new();
    let mut src = FileSrc::new(
        &path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        },
    )
    .with_chunk_size(64)
    .with_seek(byte.clone());
    let mut demux = Fmp4Demux::new().with_seek(time.clone(), byte);
    let capture = Capture {
        seek_after_frames: Some((
            frames_before_seek,
            time,
            Seek {
                flags: SeekFlags::NONE,
                ..Seek::flush_to(target_ns)
            },
        )),
        ..Capture::default()
    };
    let cap = run_chain_into(&mut src, &mut demux, capture).await;

    assert_eq!(cap.flushes, 0, "playback carries on through the seek");
    let &(frames_out, seek_segment) = cap.segments.last().expect("the seek sent a segment");
    assert!(frames_out >= frames_before_seek);
    assert_eq!(seek_segment.start, target_ns);
    assert_eq!(
        seek_segment.base,
        cap.frame_ends[frames_out - 1],
        "running time carries on from the end of the last frame out, which played under a segment from 0"
    );
    assert_eq!(cap.frames.len() - frames_out, SECOND_GOP_FRAMES);
    let _ = std::fs::remove_file(&path);
}
