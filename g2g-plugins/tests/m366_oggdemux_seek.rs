// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M366 - Ogg/Opus demuxer seek (`OggDemux` over a seekable `FileSrc`). Drives an
//! upstream byte-seek and re-syncs from the packet at or before the target. The
//! Ogg demuxer carries no per-packet PTS, so the element now accumulates one from
//! each Opus packet's decoded duration (TOC byte, 48 kHz); every audio packet is
//! a resync point.
//!
//! The clip is five 20 ms Opus packets (PTS 0, 20, 40, 60, 80 ms). A seek to
//! 50 ms resumes from the 40 ms packet.
//!
//! M862 adds the proportional first guess: with enough of the file played to
//! interpolate through, the seek lands near the target instead of at offset `0`,
//! and delivers exactly the packets the re-scan would. A chained file falls back
//! to the re-scan, since one global proportion cannot describe two physical
//! streams.

#![cfg(feature = "std")]

use core::future::Future;
use core::pin::Pin;

use g2g_core::element::{AsyncElement, OutputSink, PushOutcome};
use g2g_core::frame::{Frame, PipelinePacket};
use g2g_core::memory::MemoryDomain;
use g2g_core::runtime::{SeekController, SourceLoop};
use g2g_core::{ByteStreamEncoding, Caps, G2gError, Seek};
use g2g_plugins::filesrc::FileSrc;
use g2g_plugins::ogg::OggCodec;
use g2g_plugins::oggdemux::{OggDemux, OggDemuxN, OggPort};
use g2g_plugins::oneport::OnePortElement;

use std::path::PathBuf;

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g_m366_{}_{}.opus", std::process::id(), name))
}

/// One Ogg page carrying `packets` (each laced into 255-byte segments), at
/// granule position `granule`.
fn page_g(header_type: u8, serial: u32, seq: u32, granule: u64, packets: &[&[u8]]) -> Vec<u8> {
    let mut table = Vec::new();
    let mut body = Vec::new();
    for p in packets {
        let mut n = p.len();
        loop {
            let seg = n.min(255);
            table.push(seg as u8);
            n -= seg;
            if seg < 255 {
                break;
            }
        }
        body.extend_from_slice(p);
    }
    let mut out = b"OggS".to_vec();
    out.push(0); // version
    out.push(header_type);
    out.extend_from_slice(&granule.to_le_bytes());
    out.extend_from_slice(&serial.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // CRC (ignored on read)
    out.push(table.len() as u8);
    out.extend_from_slice(&table);
    out.extend_from_slice(&body);
    out
}

fn page(header_type: u8, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
    page_g(header_type, serial, seq, 0, packets)
}

fn opus_head(channels: u8) -> Vec<u8> {
    let mut h = b"OpusHead".to_vec();
    h.push(1);
    h.push(channels);
    h.extend_from_slice(&[0, 0]);
    h.extend_from_slice(&48_000u32.to_le_bytes());
    h.extend_from_slice(&[0, 0, 0]);
    h
}

const SYNTHETIC_PACKETS: u8 = 40;

/// OpusHead (BOS) + OpusTags + 40 20 ms audio packets (TOC 0x08 = SILK NB
/// 20 ms, one frame), each tagged with its number as the second byte.
fn synthetic_ogg() -> Vec<u8> {
    let serial = 0x0BAD_F00D;
    let pkts: Vec<Vec<u8>> = (0..SYNTHETIC_PACKETS).map(|i| vec![0x08, i]).collect();
    let refs: Vec<&[u8]> = pkts.iter().map(|p| p.as_slice()).collect();
    let mut s = Vec::new();
    s.extend_from_slice(&page(0x02, serial, 0, &[&opus_head(2)]));
    s.extend_from_slice(&page(0x00, serial, 1, &[b"OpusTags\0\0\0\0"]));
    s.extend_from_slice(&page(0x00, serial, 2, &refs));
    s
}

/// Samples one 20 ms Opus packet decodes to at 48 kHz.
const PACKET_SAMPLES: u64 = 960;
const PACKET_NS: u64 = 20_000_000;

// what each decoder needs ahead of a seek target for the samples of an uninterrupted decode
const OPUS_PREROLL_NS: u64 = 500_000_000;
const VORBIS_PREROLL_NS: u64 = 200_000_000;

/// A 20 ms Opus packet (TOC 0x08) of `payload` bytes carrying `index`.
fn audio_packet(index: u32, payload: usize) -> Vec<u8> {
    let mut p = vec![0x08u8, index as u8, (index >> 8) as u8];
    p.resize(payload.max(3), 0x5A);
    p
}

/// One physical stream: OpusHead + OpusTags, then `count` 20 ms packets laced
/// `per_page` to a page whose granule position is the sample count decoded
/// through it (the anchor a mid-file landing re-times from). The final page is
/// flagged end-of-stream.
fn opus_chain(serial: u32, first_index: u32, count: u32, per_page: u32, payload: usize) -> Vec<u8> {
    let mut out = page_g(0x02, serial, 0, 0, &[&opus_head(2)]);
    out.extend_from_slice(&page_g(0x00, serial, 1, 0, &[b"OpusTags\0\0\0\0"]));
    let mut seq = 2u32;
    let mut done = 0u32;
    while done < count {
        let n = per_page.min(count - done);
        let pkts: Vec<Vec<u8>> = (0..n)
            .map(|i| audio_packet(first_index + done + i, payload))
            .collect();
        let refs: Vec<&[u8]> = pkts.iter().map(|p| p.as_slice()).collect();
        done += n;
        let last = done == count;
        let granule = u64::from(done) * PACKET_SAMPLES;
        out.extend_from_slice(&page_g(
            if last { 0x04 } else { 0x00 },
            serial,
            seq,
            granule,
            &refs,
        ));
        seq += 1;
    }
    out
}

/// One frame the demuxer emitted: the codec config rides the same pad, at time
/// zero with no duration.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Emitted {
    payload: Vec<u8>,
    pts_ns: u64,
    duration_ns: u64,
}

impl Emitted {
    /// Codec config rather than audio: `OpusHead`, or one of the three Vorbis
    /// headers (packet type byte odd, then the `vorbis` magic).
    fn is_config(&self) -> bool {
        self.payload.starts_with(b"OpusHead")
            || (self.payload.len() > 7
                && self.payload[0] & 1 == 1
                && &self.payload[1..7] == b"vorbis")
    }
}

#[derive(Default)]
struct Capture {
    frames: Vec<Emitted>,
    flushes: usize,
    segment_starts: Vec<u64>,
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
                }) => self.frames.push(Emitted {
                    payload: s.as_slice().to_vec(),
                    pts_ns: timing.pts_ns,
                    duration_ns: timing.duration_ns,
                }),
                // A flush discards what came before it, as a downstream element
                // does: only the post-seek stream is compared.
                PipelinePacket::Flush => {
                    self.flushes += 1;
                    self.frames.clear();
                }
                PipelinePacket::Segment(segment) => self.segment_starts.push(segment.start),
                _ => {}
            }
            Ok(PushOutcome::Accepted)
        })
    }
}

/// Sits between the source and the demuxer: counts the bytes the source served
/// (the evidence that a seek did not re-read the file), records every byte
/// offset the demuxer asked the source to seek to, and arms the app seek once
/// enough of the file has played for the demuxer to have anchors.
struct Chain<'a, D> {
    demux: &'a mut D,
    capture: &'a mut Capture,
    bytes: u64,
    arm: Option<(u64, u64, SeekController)>,
    /// The byte-seek channel, watched between pushes: the demuxer's request is
    /// read and put back before the source (same task, polls at the top of its
    /// loop) gets to it.
    byte: SeekController,
    requested: Vec<u64>,
}
impl<D: AsyncElement> OutputSink for Chain<'_, D> {
    fn poll_push(
        &mut self,
        cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let packet = packet.take().expect("poll_push without a packet");
        if let PipelinePacket::DataFrame(Frame {
            domain: MemoryDomain::System(s),
            ..
        }) = &packet
        {
            self.bytes += s.as_slice().len() as u64;
        }
        match core::pin::pin!(self.demux.process(packet, self.capture)).poll(cx) {
            core::task::Poll::Ready(Ok(())) => {}
            core::task::Poll::Ready(Err(e)) => return core::task::Poll::Ready(Err(e)),
            // In-memory test elements never block: their only awaits are
            // pushes into always-ready capture sinks.
            core::task::Poll::Pending => panic!("element future did not resolve in one poll"),
        }
        if let Some(seek) = self.byte.take_seek(Ok) {
            self.requested.push(seek.start);
            self.byte.seek(seek);
        }
        if let Some((at, target_ns, ctl)) = &self.arm {
            if self.bytes >= *at {
                ctl.seek(Seek::flush_to(*target_ns));
                self.arm = None;
            }
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

/// Play `path` through `filesrc ! oggdemux`, optionally seeking to `target_ns`
/// once `after_bytes` have been served. Returns what the demuxer emitted after
/// the last flush, how many bytes the source read in total, and every byte
/// offset the demuxer asked the source to seek to.
async fn play(path: &PathBuf, seek: Option<(u64, u64)>, chunk: usize) -> (Capture, u64, Vec<u64>) {
    play_through(stream_demux("opus"), path, seek, chunk).await
}

async fn play_stream(
    path: &PathBuf,
    seek: Option<(u64, u64)>,
    chunk: usize,
    stream: &str,
) -> (Capture, u64, Vec<u64>) {
    play_through(stream_demux(stream), path, seek, chunk).await
}

fn stream_demux(stream: &str) -> OggDemux {
    let mut demux = OggDemux::new();
    demux
        .set_property("stream", g2g_core::PropValue::Str(stream.into()))
        .expect("stream property");
    demux
}

fn one_port_multi_output_demux() -> OnePortElement<OggDemuxN> {
    let port = OggPort {
        stream: 0,
        codec: OggCodec::Opus,
    };
    OnePortElement::wrap(OggDemuxN::new(vec![port]), "oggdemux")
}

async fn play_through(
    mut demux: impl AsyncElement,
    path: &PathBuf,
    seek: Option<(u64, u64)>,
    chunk: usize,
) -> (Capture, u64, Vec<u64>) {
    let byte = SeekController::new();
    let time = SeekController::new();

    let mut src = FileSrc::new(
        path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Ogg,
        },
    )
    .with_chunk_size(chunk)
    .with_seek(byte.clone());
    demux.set_seek(time.clone(), byte.clone());

    let caps = {
        let c: Pin<Box<dyn Future<Output = _>>> = Box::pin(src.intercept_caps());
        c.await.expect("probe")
    };
    src.configure_pipeline(&caps).expect("configure src");
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Ogg,
        })
        .expect("configure demux");

    let mut capture = Capture::default();
    let (bytes, requested) = {
        let mut chain = Chain {
            demux: &mut demux,
            capture: &mut capture,
            bytes: 0,
            arm: seek.map(|(target_ns, at)| (at, target_ns, time.clone())),
            byte: byte.clone(),
            requested: Vec::new(),
        };
        src.run(&mut chain).await.expect("filesrc runs");
        (chain.bytes, chain.requested)
    };
    (capture, bytes, requested)
}

/// What a seek must deliver whose preroll starts at `decode_start_ns`: the codec
/// config, then every packet from the last one at or before that time, exactly as
/// a full scan produced them.
fn expected_after(reference: &[Emitted], decode_start_ns: u64) -> Vec<Emitted> {
    let first_pts_ns = reference
        .iter()
        .filter(|e| !e.is_config() && e.pts_ns <= decode_start_ns)
        .map(|e| e.pts_ns)
        .max()
        .expect("a packet at or before the preroll");
    reference
        .iter()
        .filter(|e| e.is_config() || e.pts_ns >= first_pts_ns)
        .cloned()
        .collect()
}

/// Compare two frame lists, reporting the first difference as
/// `(pts, duration, payload length)`: a whole payload list is megabytes.
fn assert_same_frames(got: &[Emitted], want: &[Emitted], what: &str) {
    let brief = |e: &Emitted| (e.pts_ns, e.duration_ns, e.payload.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(brief(g), brief(w), "{what}: frame {i} (pts, dur, len)");
        assert_eq!(g.payload, w.payload, "{what}: frame {i} payload");
    }
    assert_eq!(got.len(), want.len(), "{what}: frame count");
}

#[tokio::test]
async fn oggdemux_seeks_to_the_target_packet_over_filesrc() {
    let path = temp_path("seek");
    std::fs::write(&path, synthetic_ogg()).unwrap();

    let byte = SeekController::new();
    let time = SeekController::new();
    // Seek to 650 ms: resume from the last packet at/before 150 ms, the 140 ms one.
    let target_ns = 650_000_000;
    time.seek(Seek::flush_to(target_ns));

    let mut src = FileSrc::new(
        &path,
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Ogg,
        },
    )
    .with_chunk_size(16)
    .with_seek(byte.clone());
    let mut demux = OggDemux::new().with_seek(time.clone(), byte.clone());

    let caps = {
        let c: Pin<Box<dyn Future<Output = _>>> = Box::pin(src.intercept_caps());
        c.await.expect("probe")
    };
    src.configure_pipeline(&caps).expect("configure src");
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Ogg,
        })
        .expect("configure demux");

    let mut capture = Capture::default();
    {
        let mut chain = Chain {
            demux: &mut demux,
            capture: &mut capture,
            bytes: 0,
            arm: None,
            byte: byte.clone(),
            requested: Vec::new(),
        };
        src.run(&mut chain).await.expect("filesrc runs");
    }

    assert!(
        capture.flushes >= 1,
        "the upstream byte-seek flushed downstream"
    );
    assert_eq!(
        capture.segment_starts.last(),
        Some(&target_ns),
        "the resume segment starts at the target"
    );
    // The demuxer forwards OpusHead in-band (the decoder's pre-skip source),
    // then the packets from the last one at/before the preroll: the first 7
    // dropped, resume from 140 ms.
    let payloads: Vec<Vec<u8>> = capture.frames.iter().map(|e| e.payload.clone()).collect();
    let mut expected = vec![opus_head(2)];
    expected.extend((7..SYNTHETIC_PACKETS).map(|i| vec![0x08, i]));
    assert_eq!(
        payloads, expected,
        "resumed from the 140 ms packet, earlier packets discarded"
    );
    let _ = std::fs::remove_file(&path);
}

/// M862: a seek near the end of a long file lands on a proportional byte-offset
/// guess and delivers exactly what a full scan does, without re-reading the file
/// from zero.
#[tokio::test]
async fn oggdemux_guessed_seek_matches_a_full_scan_without_rereading() {
    guessed_seek_matches_a_full_scan_without_rereading(|| stream_demux("opus"), "guess").await;
}

#[tokio::test]
async fn the_multi_output_demuxer_guesses_the_seek_landing_too() {
    guessed_seek_matches_a_full_scan_without_rereading(one_port_multi_output_demux, "guess-n")
        .await;
}

async fn guessed_seek_matches_a_full_scan_without_rereading<D: AsyncElement>(
    demux: impl Fn() -> D,
    file_name: &str,
) {
    let path = temp_path(file_name);
    // 3000 packets of 20 ms = 60 s, four to a page: ~620 kB.
    let count = 3000u32;
    std::fs::write(&path, opus_chain(0x0BAD_F00D, 0, count, 4, 200)).unwrap();
    let file_len = std::fs::metadata(&path).unwrap().len();

    // Reference: the whole file, no seek.
    let (reference, scanned, _) = play_through(demux(), &path, None, 8 * 1024).await;
    assert_eq!(
        reference.frames.len() as u32,
        count + 1,
        "every packet plus the in-band OpusHead"
    );
    assert_eq!(scanned, file_len, "the reference read the file once");

    // Seek to 50 s, armed once ~96 kB has played (enough for two anchors).
    let target_ns = 50 * 1_000_000_000;
    let (seeked, bytes, _) =
        play_through(demux(), &path, Some((target_ns, 96 * 1024)), 8 * 1024).await;

    assert_eq!(seeked.flushes, 1, "one byte-seek, no fallback re-scan");
    assert_eq!(
        seeked.segment_starts.last(),
        Some(&target_ns),
        "the resume segment starts at the target"
    );
    assert_same_frames(
        &seeked.frames,
        &expected_after(&reference.frames, target_ns - OPUS_PREROLL_NS),
        "guessed landing",
    );
    assert_eq!(
        seeked.frames[1].pts_ns,
        target_ns - OPUS_PREROLL_NS,
        "resumed on the packet at the start of the preroll"
    );
    assert!(
        bytes < file_len,
        "the seek did not re-read the file: {bytes} of {file_len} bytes served"
    );
}

/// M862: the guess lands past the target when the interpolation runs long. The
/// element re-seeks and still delivers the full-scan packets.
#[tokio::test]
async fn oggdemux_recovers_when_the_guess_lands_past_the_target() {
    let path = temp_path("overshoot");
    // The first 10 s of the file are denser than the rest, so a proportion
    // measured there runs long and the landing sits past the target. The sparse
    // tail runs to 70 s, well past the target, so the overshoot is what the
    // landing has to recover from rather than the end-of-file clamp.
    let serial = 0x0BAD_F00Du32;
    let count = 3500u32;
    let mut data = page_g(0x02, serial, 0, 0, &[&opus_head(2)]);
    data.extend_from_slice(&page_g(0x00, serial, 1, 0, &[b"OpusTags\0\0\0\0"]));
    for i in 0..count {
        let payload = if i < 500 { 200 } else { 120 };
        let granule = u64::from(i + 1) * PACKET_SAMPLES;
        let last = i + 1 == count;
        data.extend_from_slice(&page_g(
            if last { 0x04 } else { 0x00 },
            serial,
            i + 2,
            granule,
            &[&audio_packet(i, payload)],
        ));
    }
    std::fs::write(&path, &data).unwrap();

    let (reference, _, _) = play(&path, None, 8 * 1024).await;
    // Seek to 25 s of 70 s, armed after ~80 kB (inside the dense stretch).
    let target_ns = 25 * 1_000_000_000;
    let (seeked, _, _) = play(&path, Some((target_ns, 80 * 1024)), 8 * 1024).await;

    assert!(
        seeked.flushes >= 2,
        "the first landing overshot, so a second seek followed"
    );
    assert_same_frames(
        &seeked.frames,
        &expected_after(&reference.frames, target_ns - OPUS_PREROLL_NS),
        "recovered seek",
    );
}

/// M864: a front-dense file extrapolates a tail target past the end of the file.
/// The source reports its byte length, so the guess clamps inside the stream
/// instead of landing at EOF (where the source ends the stream and playback dead
/// ends).
#[tokio::test]
async fn oggdemux_guess_clamps_to_the_reported_byte_length() {
    let path = temp_path("eofclamp");
    // 10 s at ~21 kB/s, then 20 s at ~3 kB/s: a proportion measured in the front
    // puts a 28 s target roughly 250 kB past the ~283 kB file.
    let serial = 0x0BAD_F00Du32;
    let count = 1500u32;
    let mut data = page_g(0x02, serial, 0, 0, &[&opus_head(2)]);
    data.extend_from_slice(&page_g(0x00, serial, 1, 0, &[b"OpusTags\0\0\0\0"]));
    for i in 0..count {
        let payload = if i < 500 { 400 } else { 40 };
        let granule = u64::from(i + 1) * PACKET_SAMPLES;
        let last = i + 1 == count;
        data.extend_from_slice(&page_g(
            if last { 0x04 } else { 0x00 },
            serial,
            i + 2,
            granule,
            &[&audio_packet(i, payload)],
        ));
    }
    std::fs::write(&path, &data).unwrap();
    let file_len = std::fs::metadata(&path).unwrap().len();

    let (reference, _, _) = play(&path, None, 8 * 1024).await;
    // Seek to 28 s of 30 s, armed after ~80 kB (inside the dense stretch).
    let target_ns = 28 * 1_000_000_000;
    let (seeked, _, requested) = play(&path, Some((target_ns, 80 * 1024)), 8 * 1024).await;

    assert!(!requested.is_empty(), "the seek reached the source");
    for off in &requested {
        assert!(
            *off < file_len,
            "byte-seek to {off} is past the {file_len} byte file: {requested:?}"
        );
    }
    assert_same_frames(
        &seeked.frames,
        &expected_after(&reference.frames, target_ns - OPUS_PREROLL_NS),
        "clamped landing",
    );
    let _ = std::fs::remove_file(&path);
}

/// M862: a chained file (two physical streams back to back) cannot be described
/// by one global proportion, so a landing in the wrong chain falls back to the
/// re-scan and stays correct.
#[tokio::test]
async fn oggdemux_chained_seek_falls_back_to_the_rescan() {
    let path = temp_path("chained");
    let per_chain = 1500u32; // 30 s each
    let mut data = opus_chain(0x1111_1111, 0, per_chain, 4, 200);
    data.extend_from_slice(&opus_chain(0x2222_2222, per_chain, per_chain, 4, 200));
    std::fs::write(&path, &data).unwrap();
    let file_len = std::fs::metadata(&path).unwrap().len();

    let (reference, _, _) = play(&path, None, 8 * 1024).await;
    assert_eq!(
        reference.frames.len() as u32,
        2 * per_chain + 2,
        "both chains' packets plus one OpusHead each"
    );

    // Seek into the second chain, armed while the first one is still playing.
    let target_ns = 45 * 1_000_000_000;
    let (seeked, bytes, _) = play(&path, Some((target_ns, 96 * 1024)), 8 * 1024).await;

    assert_same_frames(
        &seeked.frames,
        &expected_after(&reference.frames, target_ns - OPUS_PREROLL_NS),
        "chained seek",
    );
    assert!(
        bytes > file_len,
        "the fallback re-scanned the file: {bytes} served of {file_len}"
    );
    let last = seeked.frames.last().expect("packets were emitted");
    assert_eq!(
        last.pts_ns,
        u64::from(2 * per_chain - 1) * PACKET_NS,
        "played to the end of the second chain"
    );
}

/// M862 on a real encoder's file: Vorbis packets are timed by the lapped
/// `(prev + cur) / 4` model against an initial priming anchor, so a mid-file
/// landing has to pick both up from the page granule and the packet the landing
/// page ended on. Pink noise mixes short and long blocks, where getting either
/// wrong shifts the timeline. Skipped without ffmpeg.
#[tokio::test]
async fn oggdemux_guessed_seek_is_exact_on_an_encoded_vorbis_file() {
    let path = temp_path("vorbis");
    let path = path.with_extension("ogg");
    if std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_err()
    {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    let ok = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "lavfi"])
        .args(["-i", "anoisesrc=d=60:c=pink:r=44100"])
        .args(["-ac", "2", "-c:a", "libvorbis", "-f", "ogg"])
        .arg(&path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        eprintln!("skipping: ffmpeg cannot encode vorbis");
        return;
    }
    let file_len = std::fs::metadata(&path).unwrap().len();

    let (reference, _, _) = play_stream(&path, None, 8 * 1024, "vorbis").await;
    let target_ns = 50 * 1_000_000_000;
    let (seeked, bytes, _) =
        play_stream(&path, Some((target_ns, 96 * 1024)), 8 * 1024, "vorbis").await;

    assert_eq!(seeked.flushes, 1, "one byte-seek, no fallback re-scan");
    assert_same_frames(
        &seeked.frames,
        &expected_after(&reference.frames, target_ns - VORBIS_PREROLL_NS),
        "guessed landing",
    );
    assert!(
        bytes < file_len,
        "the seek did not re-read the file: {bytes} of {file_len} bytes served"
    );
    let _ = std::fs::remove_file(&path);
}
