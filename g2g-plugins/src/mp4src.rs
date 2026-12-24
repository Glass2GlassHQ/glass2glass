// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Fragmented-MP4 demuxer source (H.264 and HEVC), the read-side counterpart
//! of `mp4mux`: parses a single-video-track fMP4 and emits Annex-B H.264 or
//! H.265 access units with their recovered timing, so a recording plays back
//! through `MfDecode` / `FfmpegH264Dec` exactly like a live stream.
//!
//! Caps discovery is the async-source path: `intercept_caps` reads the
//! file's `ftyp`/`moov` (dims from `tkhd`, codec + parameter sets from the
//! `avc1`/`avcC` or `hvc1`/`hvcC` sample entry, timescale from `mdhd`) before
//! negotiation, so downstream solves against the real geometry. The fragment
//! scan happens in `run`.
//!
//! Supported profile: what `mp4mux` writes and CMAF-style single-track
//! files generally share: one video track, `trun` v0 with explicit sample
//! sizes, `default-base-is-moof` data offsets landing on the following
//! `mdat`'s payload. Anything else fails loud rather than emitting a
//! corrupt bitstream. If the first sample carries no in-band parameter sets,
//! the ones from the config record are prepended so a decoder can start.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use std::path::PathBuf;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::runtime::{eos_then_wait_for_seek, SeekController, SeekFormat, SourceLoop};
use g2g_core::{
    BusHandle, BusMessage, Caps, CapsConstraint, CapsSet, ConfigureOutcome, FrameTiming, G2gError,
    MemoryDomain, OutputSink, PipelinePacket, Seek, SeekFlags, SeekType, Segment, TagScope,
    VideoCodec,
};

use crate::demuxseek::{segment_after_seek, segment_from, with_stream_time};
use crate::filesink::path_io_err;
use crate::fmp4::{
    edit_track_samples, every_sample_ends_by, first_track_duration_ns, keyframe_index_for,
    parse_all_tracks, parse_chapters, parse_first_track, parse_whole_file, prepend_param_sets,
    starts_with_param_set, stream_start_ns, track_frame_meta, track_framerate_q16, FragmentStarts,
    Sample, TrackHeader, TrackKind,
};
use crate::mp4box::{find_box, parse_ilst_tags};
use crate::mp4demuxn::{
    earliest_presentation_ns, follow_composition_shifts, plays_together, real_caps,
    stream_collection, with_framerate,
};
use crate::pcmclip::within_presentation;
use crate::streamtags::{announced, send_held, tags_packet};
use crate::typefind::framerate_within_placeholder;
use g2g_core::log::short_type_name;

/// # Example
///
/// ```no_run
/// use g2g_core::runtime::SeekController;
/// use g2g_plugins::mp4src::Mp4Src;
///
/// let src = Mp4Src::new("recording.mp4").with_seek(SeekController::new());
/// ```
#[derive(Debug)]
pub struct Mp4Src {
    path: PathBuf,
    track: Option<TrackHeader>,
    duration_ns: Option<u64>,
    configured: bool,
    bus: Option<BusHandle>,
    seek: Option<SeekController>,
}

impl Mp4Src {
    /// The file is read during caps probing and `run`; construction has no
    /// filesystem side effects.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            track: None,
            duration_ns: None,
            configured: false,
            bus: None,
            seek: None,
        }
    }

    /// Attach the pipeline bus so the file's `moov/udta/meta/ilst` metadata posts
    /// as a [`BusMessage::Tag`] once read.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Make the source seekable: `run` polls `controller` between frames and, on a
    /// flushing seek, emits `Flush`, repositions to the keyframe at or before the
    /// target, emits the post-flush `Segment`, and resumes. A non-flushing seek
    /// repositions and emits an accumulating `Segment` (no flush). A
    /// `SeekFlags::SEGMENT` seek clips playback to the segment `stop` and,
    /// at the boundary, reports segment-done (`notify_segment_done`) and parks for
    /// the next loop seek or `shutdown` instead of running to `Eos`, so the app can
    /// loop a clip gaplessly. The application keeps a clone of the controller to
    /// drive scrubbing / editing / looping. A reverse seek (`rate < 0`)
    /// walks the sync samples backward from the segment `stop`, emitting each GOP
    /// forward so a decoder can decode it; [`GopReverse`](crate::gopreverse)
    /// restores presentation order downstream of the decoder.
    pub fn with_seek(mut self, controller: SeekController) -> Self {
        self.seek = Some(controller);
        self
    }

    fn read_file(&self) -> Result<Vec<u8>, G2gError> {
        std::fs::read(&self.path)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "read", &self.path, e))
    }

    fn probe_track(&mut self) -> Result<&TrackHeader, G2gError> {
        let track = match self.track.take() {
            Some(track) => track,
            None => {
                let data = self.read_file()?;
                let track = self.playable_track(&data)?;
                self.duration_ns = track
                    .presented_duration_ns()
                    .or_else(|| first_track_duration_ns(&data));
                track
            }
        };
        Ok(self.track.insert(track))
    }

    fn playable_track(&self, data: &[u8]) -> Result<TrackHeader, G2gError> {
        let track = parse_first_track(data)?;
        if track.cenc.is_some() {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category("mp4src"),
                "{} is encrypted, and qtdemux decrypts it with a decryption-key",
                self.path.display()
            );
            return Err(G2gError::CapsMismatch);
        }
        // a file URI with any other video codec plays through qtdemux
        let playable = matches!(
            track.kind,
            TrackKind::Video {
                codec: VideoCodec::H264
                    | VideoCodec::H265
                    | VideoCodec::H266
                    | VideoCodec::Mpeg2
                    | VideoCodec::Mpeg4Part2
                    | VideoCodec::Av1
                    | VideoCodec::Av2,
                stored_as_annexb: false,
                ..
            }
        );
        playable.then_some(track).ok_or(G2gError::CapsMismatch)
    }

    // the probe a URI handler plugs the decode chain from, with whether the track has a clean aperture
    pub(crate) fn probe_stream(&mut self) -> Result<(Caps, bool), G2gError> {
        let track = self.probe_track()?;
        Ok((real_caps(&track.kind), track.clean_aperture.is_some()))
    }
}

impl SourceLoop for Mp4Src {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    /// Header probe during negotiation (file I/O is synchronous, so a
    /// ready future carries the result).
    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(self.probe_stream().map(|(caps, _)| caps))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(
            self.probe_stream()
                .map(|(caps, _)| CapsConstraint::Produces(CapsSet::one(caps))),
        )
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    /// The length the edit list presents, else the `mdhd` duration, known after the header
    /// probe at negotiation. `None` for a file whose box reports `0`. The runner
    /// publishes it on the progress handle and posts `DurationChanged`.
    fn query_duration(&self) -> Option<u64> {
        self.duration_ns
    }

    fn seek_format(&self) -> Option<SeekFormat> {
        Some(SeekFormat::Time)
    }

    fn set_seek(&mut self, controller: SeekController) {
        self.seek = Some(controller);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            self.probe_track()?;
            let data = self.read_file()?;
            let mut tracks = [self.track.clone().expect("probed above")];
            let mut fragment_starts = FragmentStarts::default();
            let samples = parse_whole_file(&data, &tracks, 0, &mut fragment_starts, None)?;
            follow_composition_shifts(&mut tracks, &fragment_starts);
            let samples: Vec<Sample> = edit_track_samples(&tracks, samples)
                .into_iter()
                .map(|(_, sample)| sample)
                .collect();
            let [track] = &tracks;
            let TrackKind::Video {
                codec, param_sets, ..
            } = &track.kind
            else {
                unreachable!("only a video track is playable");
            };
            // Surface the file's metadata once, before the samples flow.
            let global = find_box(&data, b"moov").map(parse_ilst_tags);
            let mut opening_tags: Vec<PipelinePacket> = [
                announced(
                    global.unwrap_or_default(),
                    TagScope::Global,
                    self.bus.as_ref(),
                ),
                tags_packet(track.tags.clone(), TagScope::Stream),
            ]
            .into_iter()
            .flatten()
            .collect();
            if let Some(bus) = &self.bus {
                let chapters = parse_chapters(&data);
                if !chapters.is_empty() {
                    bus.try_post(BusMessage::Chapters(chapters));
                }
                // lists every track of the file, the one played alone when another is malformed
                let tracks = parse_all_tracks(&data).unwrap_or_else(|_| Vec::from([track.clone()]));
                if let Some(collection) = stream_collection(&tracks) {
                    bus.try_post(BusMessage::StreamCollection(collection));
                }
            }
            if samples.is_empty() && find_box(&data, b"moof").is_some() {
                g2g_core::g2g_error!(
                    g2g_core::log::Target::category("mp4src"),
                    "{} has fragments, but none has samples of track {}, the first in its moov",
                    self.path.display(),
                    track.track_id
                );
                return Err(G2gError::CapsMismatch);
            }
            let framerate = framerate_within_placeholder(track_framerate_q16(&data, track));
            let mut caps_announcement = Some(with_framerate(real_caps(&track.kind), framerate));

            let meta = track_frame_meta(track.clean_aperture, None);
            let mut sequence = 0u64;
            // The next emitted frame is a (re)start: prepend the out-of-band
            // parameter sets if it lacks them, so a decoder can resume. Set again
            // after every seek, since the landed keyframe also needs them.
            let mut need_param_sets = true;
            let mut i = 0usize;
            // The active playback segment (M211/M358). Open-ended until a seek
            // with a `stop` arrives; `segment_mode` tracks whether that seek
            // asked for SEGMENT looping (segment-done at `stop` instead of Eos).
            let edit = track.presentation_segment();
            let first_pts_ns = stream_start_ns(&samples).max(edit.start);
            // seek targets and positions count from the earliest track of the file, as ffmpeg's do
            let other_tracks = parse_all_tracks(&data).unwrap_or_default();
            let other_starts = other_tracks
                .iter()
                .filter(|other| other.track_id != track.track_id && plays_together(other))
                // a malformed track beside the one that plays is passed over
                .filter_map(|other| earliest_presentation_ns(&data, 0, other).ok().flatten())
                .map(|start_ns| edit.start.saturating_add(start_ns));
            let stream_start_ns = other_starts.fold(first_pts_ns, u64::min);
            let mut segment =
                within_presentation(segment_from(first_pts_ns, stream_start_ns), &edit);
            // goes out before the first frame unless a seek's segment did, a stream from 0 has the runner's
            let mut opening_segment = Some(segment).filter(|opening| *opening != Segment::new());
            let mut segment_mode = false;
            // Stream-time playback has reached (the end of the last emitted frame), so a
            // non-flushing `accumulate_seek` anchors its running-time base.
            let mut position = 0u64;
            // Reverse playback (M897): a `rate < 0` seek walks the sync samples
            // backward, emitting each GOP forward (decode order) so a forward-only
            // decoder can decode it; `gopreverse` restores presentation order after
            // the decoder. `[gop_start, gop_end)` is the GOP being emitted.
            let mut reverse = false;
            let mut gop_start = 0usize;
            let mut gop_end = 0usize;
            loop {
                // Apply a pending seek before the next frame (GStreamer-style:
                // upstream to the source, latest-wins). A flushing seek emits
                // `Flush` + a reset segment; a non-flushing one accumulates the
                // running-time base (no flush). Both snap to the keyframe at or
                // before the target so a decoder resumes from a clean reference.
                if let Some(seek) = self.seek.as_ref().and_then(|c| c.take_seek(Ok)) {
                    let seek = seek_from_stream_start(seek, stream_start_ns);
                    if seek.is_flush() {
                        out.push(PipelinePacket::Flush).await?;
                    }
                    let new_seg = with_stream_time(
                        within_presentation(segment_after_seek(segment, position, &seek), &edit),
                        stream_start_ns,
                    );
                    opening_segment = None;
                    segment = new_seg;
                    segment_mode = seek.flags.contains(SeekFlags::SEGMENT);
                    position = new_seg.start;
                    reverse = seek.is_reverse();
                    if reverse {
                        // Reverse plays from the segment's `stop` downward, so it
                        // opens on the GOP holding `stop` (an open-ended segment
                        // starts at the last one). The whole GOP is emitted:
                        // samples above `stop` are decode references, and the sink
                        // clips them out of the segment.
                        gop_start = keyframe_index_for(&samples, new_seg.stop.unwrap_or(u64::MAX));
                        gop_end = gop_end_after(&samples, gop_start);
                        i = gop_start;
                    } else if edit.stop.is_some_and(|stop| seek.start >= stop)
                        || every_sample_ends_by(&samples, seek.start)
                    {
                        // past the end: emit nothing rather than the last GOP
                        i = samples.len();
                    } else {
                        i = keyframe_index_for(&samples, seek.start);
                    }
                    need_param_sets = true;
                    out.push(PipelinePacket::Segment(new_seg)).await?;
                    continue; // re-evaluate from the repositioned index
                }

                // Reverse: at the end of a GOP, step back to the previous one
                // until the GOP holding the segment start has been emitted.
                let holds_segment_start =
                    gop_start == 0 || samples[gop_start].pts_ns <= segment.start;
                let reverse_ended = reverse && i >= gop_end && holds_segment_start;
                if reverse && i >= gop_end && !reverse_ended {
                    gop_end = gop_start;
                    gop_start = prev_keyframe_before(&samples, gop_start);
                    i = gop_start;
                    // The GOP restarts decoding, so its keyframe needs the
                    // out-of-band parameter sets again.
                    need_param_sets = true;
                    continue;
                }

                // End of the stream, or past the active segment's stop: a SEGMENT
                // segment reports segment-done and parks for the next loop seek;
                // anything else ends with Eos. Reverse ends once the GOP holding
                // the segment start is out, and deliberately emits past `stop`
                // (decode references).
                let at_end = !reverse && i >= samples.len();
                let past_stop = !reverse
                    && !at_end
                    && segment.stop.is_some_and(|stop| samples[i].dts_ns > stop);
                if at_end || past_stop || reverse_ended {
                    if segment_mode {
                        if let Some(ctl) = self.seek.as_ref() {
                            let done_pos = match reverse {
                                true => segment.start,
                                false => segment.stop.unwrap_or(position),
                            };
                            // Anchor the next loop's accumulation at the segment
                            // end, so a gapless loop advances base by a full span.
                            position = done_pos;
                            ctl.notify_segment_done(done_pos.saturating_sub(stream_start_ns));
                            // Park (wakefully) until the app loops or shuts down.
                            if !ctl.wait_for_seek().await {
                                out.push(PipelinePacket::Eos).await?;
                                return Ok(sequence);
                            }
                            continue;
                        }
                    }
                    if !eos_then_wait_for_seek(self.seek.as_ref(), out).await? {
                        return Ok(sequence);
                    }
                    continue;
                }

                let s = &samples[i];
                let mut annexb = s.annexb.clone();
                if need_param_sets && !starts_with_param_set(&annexb, *codec) {
                    // out-of-band parameter sets: prepend so a decoder can
                    // start (our own writer keeps them in-band).
                    annexb = prepend_param_sets(&annexb, param_sets, *codec);
                }
                need_param_sets = false;
                position = match reverse {
                    true => s.pts_ns,
                    false => position.max(s.pts_ns.saturating_add(s.duration_ns)),
                };
                let frame = Frame {
                    domain: MemoryDomain::System(SystemSlice::from_boxed(
                        annexb.into_boxed_slice(),
                    )),
                    timing: FrameTiming {
                        pts_ns: s.pts_ns,
                        dts_ns: s.dts_ns,
                        duration_ns: s.duration_ns,
                        capture_ns: s.pts_ns,
                        arrival_ns: g2g_core::metrics::monotonic_ns(),
                        keyframe: s.keyframe, // MP4 sync-sample (stss) table
                        ..FrameTiming::default()
                    },
                    sequence,
                    meta: meta.clone(),
                };
                sequence += 1;
                i += 1;
                if let Some(caps) = caps_announcement.take() {
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                if let Some(seg) = opening_segment.take() {
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                send_held(&mut opening_tags, out).await?;
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
        })
    }
}

fn seek_from_stream_start(seek: Seek, stream_start_ns: u64) -> Seek {
    let to_pts = |edge_type: SeekType, edge_ns: u64| match edge_type {
        SeekType::Set => edge_ns.saturating_add(stream_start_ns),
        SeekType::None | SeekType::End => edge_ns,
    };
    Seek {
        start: to_pts(seek.start_type, seek.start),
        stop: to_pts(seek.stop_type, seek.stop),
        ..seek
    }
}

/// Exclusive end of the GOP opened by the sync sample at `gop_start`: the next
/// sync sample, or the end of the stream (reverse playback).
fn gop_end_after(samples: &[Sample], gop_start: usize) -> usize {
    samples
        .iter()
        .enumerate()
        .skip(gop_start.saturating_add(1))
        .find(|(_, s)| s.keyframe)
        .map(|(i, _)| i)
        .unwrap_or(samples.len())
}

/// The sync sample opening the GOP before the one at `gop_start`; `0` when none
/// precedes it (a stream whose first sample is not a sync sample).
fn prev_keyframe_before(samples: &[Sample], gop_start: usize) -> usize {
    samples
        .get(..gop_start)
        .unwrap_or(&[])
        .iter()
        .rposition(|s| s.keyframe)
        .unwrap_or(0)
}
