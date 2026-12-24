// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Multi-output fragmented-MP4 demuxer element: one ISO-BMFF byte stream
//! in, N elementary streams out, one track per output port. The MP4 sibling of
//! [`MkvDemuxN`](crate::mkvdemux::MkvDemuxN) and
//! [`TsDemuxN`](crate::tsdemux::TsDemuxN), and the multi-track read-side analog
//! of [`Mp4Src`](crate::mp4src::Mp4Src) (which forwards a single video track).
//!
//! A [`MultiOutputElement`] driven by
//! [`run_source_fanout`](g2g_core::runtime::run_source_fanout): it parses every
//! `moov/trak` (`parse_all_tracks`) and routes each `moof`+`mdat` fragment to
//! the port matching its `track_ID` (`parse_fragments_multi`), so one demuxer
//! feeds several decode branches (audio + video together). Port `i` emits its
//! elementary [`Caps`] ([`PipelinePacket::CapsChanged`]) before its first frame.
//! With a bus, announces the file's tracks as a `StreamCollection`.
//!
//! A *fragmented* (CMAF) file is demuxed **progressively**: once the
//! `moov` is buffered, each complete `moof`+`mdat` is emitted and drained as it
//! arrives, so a live / long stream flows segment by segment and the buffer stays
//! bounded, rather than stalling until `Eos`. A *progressive* (non-fragmented)
//! `moov`+`mdat` file has one big `mdat` its sample tables index, so each sample
//! goes out once its bytes arrive when a seekable byte source gives the stream
//! length, and the file is otherwise accumulated whole and parsed at `Eos`.
//!
//! Scope (v1): fragmented multi-track files (what [`Mp4MuxN`](crate::mp4muxn)
//! writes and CMAF shares); clear (unencrypted) H.264 / H.265 video + AAC audio.
//! A progressive (non-fragmented) multi-track file carries no `moof`, so it
//! yields no fragments here; single-track progressive playback stays on `Mp4Src`.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::Target;
use g2g_core::runtime::{ElementSeekRoute, PadRequest, SeekController, StreamSelectController};
use g2g_core::{
    g2g_error, AudioFormat, BusHandle, BusMessage, ByteStreamEncoding, Caps, CapsConstraint,
    CapsSet, ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError, LatencyReport,
    MultiOutputElement, MultiOutputSink, PipelinePacket, PropError, PropValue, PropertySpec, Rate,
    Segment, Stream, StreamCollection, StreamType, TagScope, VideoCodec,
};

use crate::cenc::FileWindow;
use crate::demuxseek::{decoder_preroll_ns, with_stream_time, Admitted, DemuxSeek, SeekUnit};
use crate::demuxstreams::{confirm_selection, map_ports, take_selection};
#[cfg(feature = "mp4-cenc")]
use crate::fmp4::SampleDecrypt;
use crate::fmp4::{
    clip_stored_pcm, edit_track_samples, moof_samples, moov_holds_samples, movie_duration_ns,
    parse_all_tracks, parse_chapters, parse_fragments_multi, parse_whole_file, prepend_param_sets,
    progressive_track_indexes, starts_with_param_set, track_fragment_framerate_q16,
    track_framerate_q16, unsupported_pcm_layout, vorbis_headers, FragmentSampleTiming,
    FragmentStarts, ProgressiveTrackIndex, Sample, StoredSample, TrackHeader, TrackKind,
};
use crate::h265tilesplit::DroppedTiles;
use crate::mp4box::{boxes_at, find_box, parse_ilst_tags, BOX_HEADER_LEN};
use crate::mp4demux::{StreamSelect, MP4DEMUX_PROPS};
use crate::mp4tileset::{absent_samples, TileSets};
use crate::pcmclip::{shifted_by, within_presentation};
use crate::silenttext::SilentTextPorts;
use crate::streamtags::{announced, tags_packet, HeldTags};
use crate::typefind::framerate_within_placeholder;
use crate::uncompressedvideo::{
    raw_video_caps, raw_video_frame_bytes, warn_short_raw_video_frame, with_colorimetry,
};

/// The id a track carries in the `StreamCollection` and on its `StreamTag`s.
pub(crate) fn stream_id(track_id: u32) -> alloc::string::String {
    alloc::format!("mp4-track-{track_id}")
}

pub(crate) fn stream_collection(tracks: &[TrackHeader]) -> Option<StreamCollection> {
    let streams: Vec<Stream> = tracks
        .iter()
        .filter(|t| t.stands_alone())
        .map(|t| {
            let ty = match t.kind {
                TrackKind::Video { .. } | TrackKind::RawVideo { .. } => StreamType::Video,
                TrackKind::Audio { .. } => StreamType::Audio,
                // A caption track is a text stream to a selector, even though
                // its samples are cc_data rather than cues.
                TrackKind::Text { .. } | TrackKind::ClosedCaption { .. } => StreamType::Text,
                TrackKind::OnvifMetadata => StreamType::Unknown,
            };
            Stream::new(stream_id(t.track_id), ty, real_caps(&t.kind))
        })
        .collect();
    (!streams.is_empty()).then(|| StreamCollection::new("mp4-0", streams))
}

/// One output port: the `track_ID` it forwards and the elementary [`Caps`] the
/// downstream decode branch plugs from (parsed from the file's `moov` when the
/// fan-out is built). The MP4 analog of a [`TsStream`](crate::tsdemux::TsStream)
/// selection, but a track is named by its numeric id rather than a codec enum.
#[derive(Debug, Clone)]
pub struct Mp4Port {
    pub track_id: u32,
    pub caps: Caps,
}

#[derive(Debug, Clone)]
enum PortTrack {
    // probed from the moov when the graph was built, or picked by the app
    Track(Mp4Port),
    // the first track `stream` matches, or the one `track_id` names among them
    Matching {
        stream: StreamSelect,
        track_id: Option<u32>,
    },
    // a pad named `video_1` or `audio_0`, `stream` when its consumer takes one codec
    NthOfKind {
        kind: StreamType,
        index: usize,
        stream: Option<StreamSelect>,
    },
}

/// A forwardable track for the `playbin uri=*.mp4` fan-out: the
/// `track_ID` a demux port forwards, the elementary caps the decode branch plugs
/// from, and whether it is video (vs audio). The MP4 analog of
/// [`TsStreamInfo`](crate::tsdemux::TsStreamInfo).
#[derive(Debug, Clone)]
pub struct Mp4StreamInfo {
    pub track_id: u32,
    pub caps: Caps,
    pub video: bool,
    /// An audio track's out-of-band codec config (empty for video): the AAC
    /// AudioSpecificConfig, which an AAC decode branch needs because the muxed
    /// access units are raw AAC, or an Opus `OpusHead` rebuilt from the `dOps`.
    pub config: Vec<u8>,
}

/// The track's **negotiation** caps (and video flag): what the decode branch
/// solves against at startup. Video advertises `Fixed` geometry and a `Range`
/// framerate (per-frame PTS carries the real timing); compressed audio uses the
/// `0/0` "unknown until parsed" form (AAC caps intersect by strict equality, so
/// concrete channels/rate would not match a decoder's wildcard sink), the same
/// convention [`TsDemux`](crate::tsdemux::TsDemux) uses. Refined at runtime by
/// [`real_caps`] via the port's `CapsChanged`.
fn nego_caps(kind: &TrackKind) -> (Caps, bool) {
    match kind {
        TrackKind::Video {
            codec,
            width,
            height,
            pixel_aspect,
            colorimetry,
            ..
        } => (
            Caps::CompressedVideo {
                codec: *codec,
                width: Dim::Fixed(*width),
                height: Dim::Fixed(*height),
                framerate: crate::typefind::PLACEHOLDER_FRAMERATE,
                colorimetry: *colorimetry,
                pixel_aspect: *pixel_aspect,
                alignment: crate::annexb::sample_alignment(*codec),
            },
            true,
        ),
        TrackKind::RawVideo {
            format,
            width,
            height,
            pixel_aspect,
            colorimetry,
            compression,
            ..
        } => {
            let raw = with_colorimetry(
                raw_video_caps(
                    *format,
                    Dim::Fixed(*width),
                    Dim::Fixed(*height),
                    crate::typefind::PLACEHOLDER_FRAMERATE,
                    *pixel_aspect,
                ),
                *colorimetry,
            );
            let caps = match compression {
                Some(compression) => Caps::LosslesslyCompressed {
                    compression: *compression,
                    original: Some(alloc::boxed::Box::new(raw)),
                },
                None => raw,
            };
            (caps, true)
        }
        // PCM negotiates its real layout, as `AviDemux` does, since a lone wildcard cannot fixate
        TrackKind::Audio { format, .. } if is_pcm(*format) => (real_caps(kind), false),
        TrackKind::Audio { format, .. } => (
            Caps::Audio {
                format: *format,
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
            false,
        ),
        // A timed-text track plugs as its cue format directly (the container
        // carries the timing); not video, so the fan-out flag is false.
        TrackKind::Text { format, .. } => (Caps::Text { format: *format }, false),
        // A raw-caption track plugs as the cc_data stream its sample entry
        // declared (M883); a caption decoder turns it into text.
        TrackKind::ClosedCaption { format } => (Caps::ClosedCaption { format: *format }, false),
        TrackKind::OnvifMetadata => (Caps::OnvifMetadata, false),
    }
}

/// The track's **real** caps: the concrete channel layout / sample rate (audio)
/// for the runtime `CapsChanged` refinement and the discovery `StreamCollection`.
/// For video this equals [`nego_caps`] (geometry is already concrete).
pub(crate) fn real_caps(kind: &TrackKind) -> Caps {
    match kind {
        TrackKind::Video { .. }
        | TrackKind::RawVideo { .. }
        | TrackKind::Text { .. }
        | TrackKind::ClosedCaption { .. }
        | TrackKind::OnvifMetadata => nego_caps(kind).0,
        TrackKind::Audio {
            format,
            channels,
            sample_rate,
            ..
        } => Caps::Audio {
            format: *format,
            channels: *channels,
            sample_rate: *sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        },
    }
}

// ADTS synthesis moved to the ungated `aacparse` module (M662, the no_std FLV
// demuxer shares it); imported so this module's uses keep reading the same.
use crate::aacparse::{is_raw_aac_config, require_adts, unframable_object_type};
use crate::avidemux::is_pcm;
#[cfg(feature = "metadata")]
use crate::correctstarttime::CorrectStartTimes;
use g2g_core::log::short_type_name;

use crate::outputselector::push_to_every_port;

/// The forwardable tracks an MP4 carries, in `moov` order: one
/// [`Mp4StreamInfo`] per A/V `trak`, carrying the negotiation caps (what a decode
/// branch plugs from). `data` must hold the `moov` (a file prefix covering the
/// init is enough); returns empty for a non-MP4 or unparseable input, which the
/// `playbin` hook reads as "decline, fall through".
pub fn forwardable_streams(data: &[u8]) -> Vec<Mp4StreamInfo> {
    parse_all_tracks(data)
        .map(|tracks| {
            tracks
                .iter()
                // Text tracks are discovered and forwardable by an explicit
                // [`Mp4Port`], but `playbin` has no text-branch auto-plug yet, so
                // omit them from the fan-out (an unplumbed `Caps::Text` branch
                // would fail negotiation). Wired when the text auto-plug lands.
                .filter(|t| {
                    !matches!(
                        t.kind,
                        TrackKind::Text { .. }
                            | TrackKind::ClosedCaption { .. }
                            | TrackKind::OnvifMetadata
                    )
                })
                .filter(|t| unframable_aac_object_type(&t.kind).is_none())
                .filter(|t| t.stands_alone())
                .map(|t| {
                    let (caps, video) = nego_caps(&t.kind);
                    let config = match &t.kind {
                        TrackKind::Audio { config, .. } => config.clone(),
                        TrackKind::Video { .. }
                        | TrackKind::RawVideo { .. }
                        | TrackKind::Text { .. }
                        | TrackKind::ClosedCaption { .. }
                        | TrackKind::OnvifMetadata => Vec::new(),
                    };
                    Mp4StreamInfo {
                        track_id: t.track_id,
                        caps,
                        video,
                        config,
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

fn unframable_aac_object_type(kind: &TrackKind) -> Option<u32> {
    match kind {
        TrackKind::Audio {
            format: AudioFormat::Aac,
            config,
            ..
        } => unframable_object_type(config),
        _ => None,
    }
}

pub(crate) fn encrypted_tracks(data: &[u8]) -> Vec<u32> {
    parse_all_tracks(data)
        .map(|tracks| {
            tracks
                .iter()
                .filter(|track| track.cenc.is_some())
                .map(|track| track.track_id)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn clean_aperture_tracks(data: &[u8]) -> Vec<u32> {
    parse_all_tracks(data)
        .map(|tracks| {
            tracks
                .iter()
                .filter(|track| track.clean_aperture.is_some())
                .map(|track| track.track_id)
                .collect()
        })
        .unwrap_or_default()
}

pub fn unsupported_sample_entries(data: &[u8]) -> Vec<alloc::string::String> {
    use crate::mp4box::{be32, boxes, find_box, find_path};
    let forwarded: Vec<u32> = forwardable_streams(data)
        .iter()
        .map(|stream| stream.track_id)
        .collect();
    let tracks = parse_all_tracks(data).unwrap_or_default();
    let unframable_aac: Vec<(u32, u32)> = tracks
        .iter()
        .filter_map(|track| Some((track.track_id, unframable_aac_object_type(&track.kind)?)))
        .collect();
    let completes_another = |track_id: u32| {
        tracks
            .iter()
            .any(|track| track.track_id == track_id && !track.stands_alone())
    };
    let Some(moov) = find_box(data, b"moov") else {
        return Vec::new();
    };
    boxes(moov)
        .filter(|(kind, _)| *kind == b"trak")
        .filter_map(|(_, trak)| {
            let tkhd = find_box(trak, b"tkhd")?;
            let track_id_offset = match tkhd.first()? {
                0 => TKHD_V0_TRACK_ID,
                _ => TKHD_V1_TRACK_ID,
            };
            let track_id = be32(tkhd, track_id_offset).ok()?;
            if forwarded.contains(&track_id) || completes_another(track_id) {
                return None;
            }
            if let Some((_, object_type)) = unframable_aac.iter().find(|(id, _)| *id == track_id) {
                return Some(alloc::format!("mp4a audio object type {object_type}"));
            }
            let mdia = find_box(trak, b"mdia")?;
            let handler = find_box(mdia, b"hdlr")?.get(HDLR_HANDLER_TYPE)?;
            if handler != b"vide" && handler != b"soun" {
                return None;
            }
            let stsd = find_path(mdia, &[b"minf", b"stbl", b"stsd"])?;
            let entry_type = stsd.get(STSD_FIRST_ENTRY_TYPE)?;
            let entry: alloc::string::String =
                entry_type.iter().map(|&byte| char::from(byte)).collect();
            let pcm_layout = stsd.get(STSD_ENTRIES_AT..).and_then(unsupported_pcm_layout);
            Some(match (entry_type, pcm_layout) {
                (b"encv" | b"enca", _) => alloc::format!("{entry} (encrypted)"),
                (_, Some(layout)) => alloc::format!("{entry} {layout}"),
                _ => entry,
            })
        })
        .collect()
}

// offsets into the box payloads, past the version and flags
const TKHD_V0_TRACK_ID: usize = 12;
const TKHD_V1_TRACK_ID: usize = 20;
const HDLR_HANDLER_TYPE: core::ops::Range<usize> = 8..12;
const STSD_ENTRIES_AT: usize = 8;
const STSD_FIRST_ENTRY_TYPE: core::ops::Range<usize> = 12..16;

/// The subtitle (timed-text) tracks an MP4 carries: one [`Mp4StreamInfo`]
/// per text `trak`, in `moov` order. The read-side complement of
/// [`forwardable_streams`] (which is A/V-only, because the `playbin` fan-out has no
/// text branch): the subtitle-overlay `playbin` builder pairs these with the A/V
/// streams to plug a `TextOverlayN` onto the video branch. `video` is always
/// `false` and `config` empty for a text track.
pub fn subtitle_streams(data: &[u8]) -> Vec<Mp4StreamInfo> {
    configless_streams(data, |kind| matches!(kind, TrackKind::Text { .. }))
}

pub(crate) fn onvif_metadata_streams(data: &[u8]) -> Vec<Mp4StreamInfo> {
    configless_streams(data, |kind| *kind == TrackKind::OnvifMetadata)
}

fn configless_streams(data: &[u8], wanted: impl Fn(&TrackKind) -> bool) -> Vec<Mp4StreamInfo> {
    parse_all_tracks(data)
        .map(|tracks| {
            tracks
                .iter()
                .filter(|t| wanted(&t.kind))
                .map(|t| {
                    let (caps, video) = nego_caps(&t.kind);
                    Mp4StreamInfo {
                        track_id: t.track_id,
                        caps,
                        video,
                        config: Vec::new(),
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The raw closed-caption tracks an MP4 carries: one [`Mp4StreamInfo`] per
/// `c608` / `c708` `trak`, in `moov` order, carrying the
/// [`Caps::ClosedCaption`] a port forwards. The caption analog of
/// [`subtitle_streams`]: a caption track's samples are `cc_data` triples, not
/// cues, so it plugs into a [`CcExtract`](crate::ccextract::CcExtract) rather than
/// straight into an overlay. `video` is always `false` and `config` empty.
pub fn caption_streams(data: &[u8]) -> Vec<Mp4StreamInfo> {
    parse_all_tracks(data)
        .map(|tracks| {
            tracks
                .iter()
                .filter(|t| matches!(t.kind, TrackKind::ClosedCaption { .. }))
                .map(|t| Mp4StreamInfo {
                    track_id: t.track_id,
                    caps: nego_caps(&t.kind).0,
                    video: false,
                    config: Vec::new(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Multi-output fragmented-MP4 demuxer: one ISO-BMFF byte stream in, N
/// elementary streams out, one track per port.
#[derive(Debug)]
pub struct Mp4DemuxN {
    /// The byte stream as it arrives. A *fragmented* (CMAF) file is parsed
    /// progressively: each complete `moof`+`mdat` is emitted and drained as it
    /// lands (so a live stream neither stalls until `Eos` nor grows unbounded). A
    /// *progressive* (non-fragmented) `moov`+`mdat` file streams by sample
    /// offset when a seekable byte source gives its length, and is otherwise
    /// accumulated whole and parsed at `Eos`. A `moov` stored after the `mdat`
    /// is read by seeking the byte source past the `mdat` and back, when the run
    /// parks the source at the end of the stream.
    buf: Vec<u8>,
    /// The file's tracks, parsed once the `moov` is complete (shared by the
    /// progressive emit and the `Eos` whole-file parse).
    tracks: Option<Vec<TrackHeader>>,
    /// The layout, learned from the `moov`: `Some(true)` fragmented (has `mvex`
    /// and every sample in a fragment, emit per fragment), `Some(false)` parse
    /// whole at `Eos`, `None` until the `moov` is buffered.
    fragmented: Option<bool>,
    // where the moov behind `tracks` sits in the source stream
    moov_at: u64,
    fragment_starts: FragmentStarts,
    #[cfg(feature = "metadata")]
    start_times: CorrectStartTimes,
    tile_sets: TileSets,
    ports: Vec<PortTrack>,
    // the track_ID port `i` forwards, `None` until the moov names a matching port's track
    port_track_ids: Vec<Option<u32>>,
    encodings: &'static [ByteStreamEncoding],
    /// Whether port `i` has emitted its opening `CapsChanged` yet.
    announced: Vec<bool>,
    held_tags: HeldTags,
    /// Whether port `i` still owes the `moov`'s out-of-band codec config: a video
    /// track's parameter sets, prepended to its next frame when it carries none
    /// in band, or an Opus track's `OpusHead` or a raw AAC track's
    /// AudioSpecificConfig, pushed ahead of it as its own frame. Persists across
    /// the incremental fragment emits, so only the first frame pays it.
    need_config: Vec<bool>,
    bus: Option<BusHandle>,
    /// Set once the `StreamCollection` has been announced, so it posts once.
    collection_posted: bool,
    /// Set once the container's tags have been posted, so they post once.
    tags_posted: bool,
    /// App-driven stream selection: the app names the track id each port
    /// should carry (port `i` <- selection id `i`); the demuxer re-maps its ports.
    /// Inert unless `with_stream_select` wired it. Unlike the codec-routed
    /// [`TsDemuxN`](crate::tsdemux::TsDemuxN) / [`MkvDemuxN`](crate::mkvdemux::MkvDemuxN),
    /// MP4 routes by `track_ID`, so two same-codec tracks are distinguishable.
    stream_select: Option<StreamSelectController>,
    /// Content keys for an encrypted file: a clear key the app supplies,
    /// or the store an [`HlsSrc`](crate::hlssrc) publishes its `#EXT-X-KEY`
    /// material into. The scheme, IV and pattern come from the file's own
    /// protection metadata. Without a key an encrypted track fails loud.
    #[cfg(feature = "mp4-cenc")]
    cenc_keys: crate::cenc::DecryptionKeys,
    /// Bytes already drained from `buf`, so a fragment's offset in the source
    /// stream survives the incremental parse (it selects the key in force when a
    /// playlist rotates keys mid-stream).
    drained: u64,
    emitted: u64,
    // a fragment's moof waits for its mdat, then the whole fragment emits at once
    held_fragment_ns: Vec<Option<u64>>,
    /// The last `Segment` from upstream, re-sent per port with that port's
    /// [`port_edit`](Self::port_edit) applied.
    upstream_segment: Segment,
    // the segment of the last seek this demuxer served, on the presentation timeline the tracks share
    seek_segment: Option<Segment>,
    /// Per port, the stream time the track's edit list presents: an audio edit
    /// list's priming trim, a video edit's start and stop, open when none or not
    /// yet known.
    port_edit: Vec<Segment>,
    // where the earliest forwarded track starts on the presentation timeline, so the ports keep one origin
    presentation_start_ns: Option<u64>,
    port_first_presented_ns: Vec<Option<u64>>,
    noted_unlinked: Vec<u32>,
    segment_sent: Vec<Segment>,
    seek: DemuxSeek<Sample>,
    duration_ns: Option<u64>,
    progressive: Option<ProgressiveStream>,
    // the byte a seek this demuxer asked its byte source for lands on, input before that seek's Flush is dropped
    own_seek_landing: Option<u64>,
    read_moov_past_mdat: bool,
    silent_text: SilentTextPorts,
}

// no real fragment runs this long
const MAX_HELD_FRAGMENT_NS: u64 = 30_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ByteInput {
    Open,
    Ended,
}

impl SeekUnit for Sample {
    fn duration_ns(&self) -> u64 {
        self.duration_ns
    }
}

fn track_by_id(tracks: &[TrackHeader], track_id: u32) -> &TrackHeader {
    tracks
        .iter()
        .find(|track| track.track_id == track_id)
        .expect("the index was read for these tracks")
}

fn presented_pts_ns(track: &TrackHeader, stored: &StoredSample) -> u64 {
    track.edited_sample(stored.without_bytes()).pts_ns
}

// past the track's edit-list start, 0 for a sample the edit list cuts before it
fn presentation_time_ns(track: &TrackHeader, pts_ns: u64) -> u64 {
    pts_ns.saturating_sub(track.presentation_segment().start)
}

// the earliest time a track's samples in `data` present at, read from the sample tables or the fragments
pub(crate) fn earliest_presentation_ns(
    data: &[u8],
    base_offset: u64,
    track: &TrackHeader,
) -> Result<Option<u64>, G2gError> {
    let tracks = core::slice::from_ref(track);
    if let Some(moov) = find_box(data, b"moov").filter(|moov| moov_holds_samples(moov)) {
        let file = FileWindow {
            bytes: data,
            start: base_offset,
        };
        let indexes = progressive_track_indexes(moov, file, tracks, data.len() as u64)?;
        let samples = indexes
            .iter()
            .flatten()
            .flat_map(|(_, index)| &index.samples);
        let presented = |stored| presentation_time_ns(track, presented_pts_ns(track, stored));
        return Ok(samples.map(presented).min());
    }
    let mut fragment_starts = FragmentStarts::default();
    let stored = moof_samples(data, base_offset, &mut fragment_starts, |track_id| {
        (track_id == Some(track.track_id)).then_some((track.timescale, None, track.trex_defaults))
    })?;
    let mut followed = [track.clone()];
    follow_composition_shifts(&mut followed, &fragment_starts);
    let [followed] = followed;
    let presented = |timing: &FragmentSampleTiming| {
        let sample = Sample {
            annexb: Vec::new(),
            pts_ns: timing.pts_ns,
            dts_ns: timing.dts_ns,
            duration_ns: timing.duration_ns,
            keyframe: true,
            start_discard_ns: 0,
            end_discard_ns: 0,
        };
        presentation_time_ns(&followed, followed.edited_sample(sample).pts_ns)
    };
    let times = stored.iter().map(|sample| presented(&sample.timing));
    Ok(times.min())
}

pub(crate) fn plays_together(track: &TrackHeader) -> bool {
    matches!(
        track.kind,
        TrackKind::Video { .. } | TrackKind::RawVideo { .. } | TrackKind::Audio { .. }
    )
}

#[derive(Debug)]
struct ProgressiveStream {
    // in moov order
    indexes: Vec<(u32, ProgressiveTrackIndex)>,
    // (track, sample) positions in `indexes`, in the decode order the samples go out in
    order: Vec<(usize, usize)>,
    // the lowest sample offset in `order[i..]`, the bytes before it are no longer needed
    lowest_offset_from: Vec<u64>,
    next: usize,
    // the samples stored before the byte an indexed seek landed on are passed over
    skip_below: u64,
    // by track, a sample cut short by the end of the stream is its last
    ended: Vec<bool>,
    // by track, in the order of the tracks the index was read for
    framerates_q16: Vec<Option<u32>>,
    // the byte the seek in flight reads from
    landing: Option<u64>,
    // by track, where its next sample presents, `None` until it is looked up
    next_pts_ns: Vec<Option<u64>>,
}

impl ProgressiveStream {
    // None when an encrypted track's sample aux info is not in the bytes read so far
    fn new(
        file: FileWindow<'_>,
        tracks: &[TrackHeader],
        stream_len: u64,
    ) -> Result<Option<Self>, G2gError> {
        let moov = find_box(file.bytes, b"moov").ok_or(G2gError::CapsMismatch)?;
        let Some(indexes) = progressive_track_indexes(moov, file, tracks, stream_len)? else {
            return Ok(None);
        };
        let stored = |(track, sample): (usize, usize)| &indexes[track].1.samples[sample];
        let mut order: Vec<(usize, usize)> = indexes
            .iter()
            .enumerate()
            .flat_map(|(track, (_, index))| {
                (0..index.samples.len()).map(move |sample| (track, sample))
            })
            .collect();
        // stable, so each track keeps its own sample order, as the whole-file parse does
        order.sort_by_key(|&position| stored(position).dts_ns);
        let mut lowest_offset_from = alloc::vec![u64::MAX; order.len() + 1];
        for (at, &position) in order.iter().enumerate().rev() {
            lowest_offset_from[at] = lowest_offset_from[at + 1].min(stored(position).offset);
        }
        Ok(Some(Self {
            ended: alloc::vec![false; indexes.len()],
            next_pts_ns: alloc::vec![None; indexes.len()],
            framerates_q16: tracks
                .iter()
                .map(|track| track_framerate_q16(file.bytes, track))
                .collect(),
            indexes,
            order,
            lowest_offset_from,
            next: 0,
            skip_below: 0,
            landing: None,
        }))
    }

    // each sample's track_ID and its pts on the timeline its track's edit list presents
    fn presented_pts<'a>(
        &'a self,
        tracks: &'a [TrackHeader],
    ) -> impl Iterator<Item = (u32, u64)> + Clone + 'a {
        self.indexes.iter().flat_map(move |(track_id, index)| {
            let track = track_by_id(tracks, *track_id);
            index
                .samples
                .iter()
                .map(move |stored| (*track_id, presented_pts_ns(track, stored)))
        })
    }

    // the earliest of the forwarded tracks' last keyframes at or before the target, so every port can decode from it
    fn landing_offset(
        &self,
        tracks: &[TrackHeader],
        port_track_ids: &[Option<u32>],
        target_ns: u64,
    ) -> Option<u64> {
        self.indexes
            .iter()
            .filter(|(track_id, _)| port_track_ids.contains(&Some(*track_id)))
            .filter_map(|(track_id, index)| {
                let track = track_by_id(tracks, *track_id);
                let landing = index
                    .samples
                    .iter()
                    .filter(|stored| stored.keyframe)
                    .map(|stored| {
                        let pts_ns = presented_pts_ns(track, stored);
                        (presentation_time_ns(track, pts_ns), stored)
                    })
                    .filter(|&(presentation_ns, _)| presentation_ns <= target_ns)
                    .max_by_key(|&(presentation_ns, _)| presentation_ns)
                    .map(|(_, stored)| stored)
                    .or_else(|| index.samples.first())?;
                let tile_offsets = self
                    .indexes
                    .iter()
                    .filter(|(tile_id, _)| {
                        track_by_id(tracks, *tile_id).tile_base == Some(*track_id)
                    })
                    .filter_map(|(_, tile)| {
                        let same_picture = tile
                            .samples
                            .iter()
                            .find(|stored| stored.dts_ns == landing.dts_ns)?;
                        Some(same_picture.offset)
                    });
                tile_offsets.chain([landing.offset]).min()
            })
            .min()
    }

    fn restart_at_landing(&mut self) -> u64 {
        let landing = self
            .landing
            .take()
            .expect("an indexed seek resolved where it lands");
        self.next = 0;
        self.skip_below = landing;
        self.ended.fill(false);
        self.next_pts_ns.fill(None);
        landing
    }

    // the end of the last sample for a track with no more samples
    fn next_pts_ns(&mut self, tracks: &[TrackHeader], track_id: u32) -> Option<u64> {
        let track = self.indexes.iter().position(|(id, _)| *id == track_id)?;
        if self.next_pts_ns[track].is_none() {
            let header = track_by_id(tracks, track_id);
            let next = self.order[self.next..]
                .iter()
                .find(|(ordered_track, _)| *ordered_track == track)
                .map(|&(_, position)| {
                    presented_pts_ns(header, &self.indexes[track].1.samples[position])
                });
            self.next_pts_ns[track] = next.or_else(|| {
                self.indexes
                    .iter()
                    .filter_map(|(id, index)| {
                        let last = index.samples.last()?;
                        let pts_ns = presented_pts_ns(track_by_id(tracks, *id), last);
                        Some(pts_ns.saturating_add(last.duration_ns))
                    })
                    .max()
            });
        }
        self.next_pts_ns[track]
    }
}

pub(crate) fn follow_composition_shifts(
    tracks: &mut [TrackHeader],
    fragment_starts: &FragmentStarts,
) {
    for track in tracks {
        if let Some(shift) = fragment_starts.composition_shift(track.track_id) {
            track.follow_composition_shift(shift);
        }
    }
}

impl Mp4DemuxN {
    /// A demuxer with one output port per entry of `ports`, in port order. Panics
    /// if `ports` is empty (a fan-out needs a port).
    pub fn new(ports: Vec<Mp4Port>) -> Self {
        Self::with_ports(
            ports.into_iter().map(PortTrack::Track).collect(),
            &[ByteStreamEncoding::IsoBmff, ByteStreamEncoding::Mp4],
        )
    }

    // leaves these tiles of an H.265 tile set grey, by raster index
    pub fn with_tile_drop(mut self, tiles: &[usize]) -> Self {
        self.tile_sets.requested_drop = DroppedTiles(tiles.to_vec());
        self
    }

    // a port for each pad of a file no hook read ahead, `None` for a pad and consumer that pick no stream
    pub(crate) fn for_pads(wanted: &[Option<CapsSet>], pads: &[PadRequest]) -> Option<Self> {
        let port = |(accepted, pad): (&Option<CapsSet>, &PadRequest)| {
            let stream = match accepted {
                Some(accepted) => Some(crate::mp4demux::stream_carrying(accepted, pad.kind)?),
                None => None,
            };
            Some(match crate::demuxstream::named_stream_type(pad.kind) {
                Some(kind) => PortTrack::NthOfKind {
                    kind,
                    index: pad.index,
                    stream,
                },
                None => PortTrack::Matching {
                    stream: stream?,
                    track_id: None,
                },
            })
        };
        let ports = wanted.iter().zip(pads).map(port).collect::<Option<_>>()?;
        Some(Self::with_ports(
            ports,
            &[ByteStreamEncoding::IsoBmff, ByteStreamEncoding::Mp4],
        ))
    }

    // one port emitting the first track `stream` matches
    pub(crate) fn whole_file(stream: StreamSelect) -> Self {
        Self::with_ports(
            Vec::from([PortTrack::Matching {
                stream,
                track_id: None,
            }]),
            &[ByteStreamEncoding::Mp4, ByteStreamEncoding::IsoBmff],
        )
    }

    fn with_ports(ports: Vec<PortTrack>, encodings: &'static [ByteStreamEncoding]) -> Self {
        assert!(
            !ports.is_empty(),
            "Mp4DemuxN needs at least one output port"
        );
        let port_track_ids = ports
            .iter()
            .map(|port| match port {
                PortTrack::Track(track) => Some(track.track_id),
                PortTrack::Matching { .. } | PortTrack::NthOfKind { .. } => None,
            })
            .collect();
        let announced = alloc::vec![false; ports.len()];
        let held_tags = HeldTags::new(ports.len());
        let port_first_presented_ns = alloc::vec![None; ports.len()];
        let need_config = alloc::vec![true; ports.len()];
        let held_fragment_ns = alloc::vec![None; ports.len()];
        let port_edit = alloc::vec![Segment::new(); ports.len()];
        let silent_text = SilentTextPorts::new(ports.len());
        let seek = DemuxSeek::for_ports(ports.len());
        Self {
            buf: Vec::new(),
            tracks: None,
            fragmented: None,
            moov_at: 0,
            fragment_starts: FragmentStarts::default(),
            #[cfg(feature = "metadata")]
            start_times: CorrectStartTimes::default(),
            tile_sets: TileSets::default(),
            ports,
            port_track_ids,
            encodings,
            announced,
            held_tags,
            need_config,
            bus: None,
            collection_posted: false,
            tags_posted: false,
            stream_select: None,
            #[cfg(feature = "mp4-cenc")]
            cenc_keys: crate::cenc::DecryptionKeys::default(),
            drained: 0,
            emitted: 0,
            held_fragment_ns,
            upstream_segment: Segment::new(),
            seek_segment: None,
            segment_sent: port_edit.clone(),
            port_edit,
            presentation_start_ns: None,
            port_first_presented_ns,
            noted_unlinked: Vec::new(),
            seek,
            duration_ns: None,
            progressive: None,
            own_seek_landing: None,
            read_moov_past_mdat: false,
            silent_text,
        }
    }

    /// Make the per-port track assignment app-selectable: the controller
    /// carries track ids (from the announced collection, e.g. `"mp4-track-2"`);
    /// port `i` re-maps to the track named by selection id `i`. The demuxer
    /// re-emits that port's `CapsChanged` (and re-owes the `moov`'s parameter sets)
    /// for the new track and confirms the active ids on the bus
    /// ([`BusMessage::StreamsSelected`]). Because MP4 routes by `track_ID`, a re-map
    /// takes effect at routing even between two tracks of the same codec (a strict
    /// superset of the codec-routed [`TsDemuxN`](crate::tsdemux::TsDemuxN) /
    /// [`MkvDemuxN`](crate::mkvdemux::MkvDemuxN)). Meaningful for a *fragmented*
    /// file (tracks parse and stream early); a progressive file emits once at `Eos`.
    pub fn with_stream_select(mut self, select: StreamSelectController) -> Self {
        self.stream_select = Some(select);
        self
    }

    /// Apply any pending app selection: re-map port `i` to the track named
    /// by the `i`-th selected id, re-arming that port's `CapsChanged` and
    /// parameter-set debt when its track changes, and confirm the active ids on the
    /// bus.
    fn apply_stream_selection(&mut self, tracks: &[TrackHeader]) {
        let Some(ids) = take_selection(self.stream_select.as_ref(), true) else {
            return;
        };
        let active = map_ports(&ids, self.ports.len(), |port, id| {
            let Some(track) = tracks.iter().find(|track| stream_id(track.track_id) == id) else {
                return false;
            };
            let track_id = track.track_id;
            if self.port_track_ids[port] != Some(track_id) {
                let caps = nego_caps(&track.kind).0;
                self.seek.set_preroll_ns(port, decoder_preroll_ns(&caps));
                self.ports[port] = PortTrack::Track(Mp4Port { track_id, caps });
                self.port_track_ids[port] = Some(track_id);
                self.announced[port] = false; // re-emit caps for the new track
                self.need_config[port] = true; // the new track owes its codec config
            }
            true
        });
        confirm_selection(self.bus.as_ref(), active);
    }

    /// Supply the clear-key content key for an encrypted file: the scheme,
    /// IV and pattern come from the file's own protection metadata. Without a key
    /// an encrypted track fails loud.
    #[cfg(feature = "mp4-cenc")]
    pub fn with_cenc_key(mut self, key: [u8; 16]) -> Self {
        self.cenc_keys.share(crate::cenc::single_key_store(key));
        self
    }

    /// Supply a content key per key identifier (clear key): the `tenc` default
    /// KID, or a `seig` sample group's KID, selects which one a sample uses. This
    /// is how content that re-keys mid-stream is decrypted.
    #[cfg(feature = "mp4-cenc")]
    pub fn with_cenc_keys(mut self, keys: &[([u8; 16], [u8; 16])]) -> Self {
        let keys = keys
            .iter()
            .map(|&(kid, key)| crate::cenc::KeyWithId { kid, key });
        self.cenc_keys.share(crate::cenc::kid_key_store(keys));
        self
    }

    /// Share the key store an [`HlsSrc`](crate::hlssrc) publishes the playlist's
    /// `#EXT-X-KEY` material into, for an encrypted HLS fMP4 rendition (the audio
    /// or video branch of the CMAF fan-out). Keys published for later segments
    /// never overtake the fragments the previous key governs: each fragment
    /// resolves the key covering its own byte position in the stream.
    #[cfg(feature = "mp4-cenc")]
    pub fn with_cenc_key_handle(mut self, keys: crate::cenc::CencKeyHandle) -> Self {
        self.cenc_keys.share(keys);
        self
    }

    /// Attach the pipeline bus so the file's tracks post as a `StreamCollection`,
    /// the way [`Mp4Src::with_bus`](crate::mp4src::Mp4Src::with_bus) does.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Number of output ports (the forwarded-track count).
    pub fn port_count(&self) -> usize {
        self.ports.len()
    }

    /// Count of frames forwarded across all ports.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn poll_seek(&mut self) {
        if self.own_seek_landing.is_some() {
            return;
        }
        let (Some(stream), Some(tracks)) = (self.progressive.as_mut(), self.tracks.as_ref()) else {
            self.seek.poll_request();
            return;
        };
        let port_track_ids = &self.port_track_ids;
        let mut landing = None;
        let taken = self.seek.poll_request_indexed(|target_ns| {
            landing = stream.landing_offset(tracks, port_track_ids, target_ns);
            landing
        });
        if taken {
            stream.landing = landing;
        }
    }

    /// The fan-out demuxer reads a whole MP4, so it accepts both the streaming
    /// `IsoBmff` form (HLS / DASH fragments) and the whole-file `Mp4` form (a
    /// `filesrc` progressive `.mp4`); the parse is the same either way.
    fn accepts(&self, caps: &Caps) -> bool {
        self.input_caps().accepts(caps)
    }

    fn input_caps(&self) -> CapsSet {
        CapsSet::from_alternatives(
            self.encodings
                .iter()
                .map(|&encoding| Caps::ByteStream { encoding })
                .collect(),
        )
    }

    fn port_of(&self, track_id: u32) -> Option<usize> {
        self.port_track_ids
            .iter()
            .position(|id| *id == Some(track_id))
    }

    fn port_caps(&self, port: usize) -> CapsSet {
        match &self.ports[port] {
            PortTrack::Track(track) => CapsSet::one(track.caps.clone()),
            PortTrack::Matching { stream, .. }
            | PortTrack::NthOfKind {
                stream: Some(stream),
                ..
            } => stream.nego_caps(),
            PortTrack::NthOfKind {
                stream: None, kind, ..
            } => crate::mp4demux::caps_of_kind(*kind),
        }
    }

    // the first video port, else the first port, carries the source's SCTE-35 sections
    fn splice_port(&self) -> usize {
        (0..self.ports.len())
            .find(|&port| {
                StreamType::of(&self.port_caps(port).alternatives()[0]) == StreamType::Video
            })
            .unwrap_or(0)
    }

    fn resolve_ports(&mut self, tracks: &[TrackHeader]) -> Result<(), G2gError> {
        for (port, port_track) in self.ports.iter().enumerate() {
            let track = match port_track {
                PortTrack::Track(_) => continue,
                PortTrack::Matching { stream, track_id } => tracks
                    .iter()
                    .filter(|track| match track_id {
                        Some(id) => track.track_id == *id,
                        None => !track.is_enhancement_layer,
                    })
                    .find(|track| stream.matches(&track.kind)),
                PortTrack::NthOfKind {
                    kind,
                    index,
                    stream,
                } => tracks
                    .iter()
                    .filter(|track| track.stands_alone())
                    .filter(|track| StreamType::of(&nego_caps(&track.kind).0) == *kind)
                    .nth(*index)
                    .filter(|track| stream.is_none_or(|stream| stream.matches(&track.kind))),
            }
            .ok_or(G2gError::CapsMismatch)?;
            self.port_track_ids[port] = Some(track.track_id);
        }
        Ok(())
    }

    // a file that neither streams from its index nor arrives fragment by fragment goes out at Eos
    fn emits_at_eos(&self) -> bool {
        self.progressive.is_none() && self.fragmented != Some(true)
    }

    fn take_header(&mut self, tracks: &[TrackHeader]) -> Result<(), G2gError> {
        self.resolve_ports(tracks)?;
        if self.bus.is_some() {
            self.post_stream_collection(tracks);
        }
        self.apply_stream_selection(tracks);
        for (port, track_id) in self.port_track_ids.iter().enumerate() {
            let track = tracks.iter().find(|t| Some(t.track_id) == *track_id);
            let preroll_ns = track.map_or(0, |t| decoder_preroll_ns(&nego_caps(&t.kind).0));
            self.seek.set_preroll_ns(port, preroll_ns);
        }
        self.announce_tags(tracks);
        Ok(())
    }

    /// Announce every forwardable track as a `StreamCollection`, once. A
    /// no-op without a bus or once posted.
    fn post_stream_collection(&mut self, tracks: &[TrackHeader]) {
        if self.collection_posted {
            return;
        }
        let Some(collection) = stream_collection(tracks) else {
            return;
        };
        self.collection_posted = true;
        if let Some(bus) = &self.bus {
            bus.try_post(BusMessage::StreamCollection(collection));
        }
    }

    /// Post the file's metadata, once: the `moov`'s own `udta/meta/ilst` as a
    /// [`BusMessage::Tag`], each `trak`'s as a [`BusMessage::StreamTag`] on that
    /// track's stream id, and the file's chapters as a
    /// [`BusMessage::Chapters`]. The two tag scopes stay separate, so an
    /// application applies the conflict rule (`g2g_core::resolve_tags`: the
    /// stream's tag wins on its own pad) itself. The file's tags go to every
    /// port, a track's to the port that carries it.
    fn announce_tags(&mut self, tracks: &[TrackHeader]) {
        if self.tags_posted {
            return;
        }
        self.tags_posted = true;
        let global = find_box(&self.buf, b"moov").map(parse_ilst_tags);
        self.held_tags.hold_for_every_port(announced(
            global.unwrap_or_default(),
            TagScope::Global,
            self.bus.as_ref(),
        ));
        for t in tracks.iter().filter(|t| !t.tags.is_empty()) {
            if let Some(bus) = &self.bus {
                bus.try_post(BusMessage::StreamTag {
                    stream_id: stream_id(t.track_id),
                    tags: t.tags.clone(),
                });
            }
            let port = self
                .port_track_ids
                .iter()
                .position(|id| *id == Some(t.track_id));
            if let Some(port) = port {
                self.held_tags
                    .hold(port, tags_packet(t.tags.clone(), TagScope::Stream));
            }
        }
        if let Some(bus) = &self.bus {
            let chapters = parse_chapters(&self.buf);
            if !chapters.is_empty() {
                bus.try_post(BusMessage::Chapters(chapters));
            }
        }
    }

    /// Parse the fragments in `data`, decrypting an encrypted track in place with
    /// the supplied cbcs key. `data` is either the whole progressive-`Eos`
    /// buffer or a single `moof`+`mdat` fragment (the progressive emit). Without the
    /// `mp4-cenc` feature (or a key), an encrypted track fails loud inside
    /// `parse_fragments_multi`.
    fn parse_fragments_in(
        &self,
        data: &[u8],
        tracks: &[TrackHeader],
        base_offset: u64,
        fragment_starts: &mut FragmentStarts,
    ) -> Result<Vec<(u32, Sample)>, G2gError> {
        #[cfg(feature = "mp4-cenc")]
        let mut decryptor = self.cenc_keys.decryptor();
        #[cfg(feature = "mp4-cenc")]
        let decrypt = decryptor.as_mut().map(|d| d as SampleDecrypt<'_>);
        #[cfg(not(feature = "mp4-cenc"))]
        let decrypt = None;
        parse_fragments_multi(data, tracks, base_offset, fragment_starts, decrypt)
    }

    // a source parked at the end of the stream can still seek back to the mdat after the moov is read
    fn seek_past_leading_mdat(&mut self) {
        let Some(stream_len) = self
            .seek
            .upstream_len()
            .filter(|_| self.seek.takes_seeks_after_end())
        else {
            return;
        };
        let Some(mdat_end) = leading_mdat_end(&self.buf)
            .and_then(|end| self.drained.checked_add(end as u64))
            .filter(|end| *end < stream_len)
        else {
            return;
        };
        self.seek_byte_source(mdat_end);
        self.read_moov_past_mdat = true;
    }

    // gst-plugins-rs writes the `meta` with the start times right behind the moov
    #[cfg(feature = "metadata")]
    fn awaits_start_times(&self) -> bool {
        let moov_end = crate::mp4box::box_spans(&self.buf)
            .find(|span| span.kind == b"moov")
            .map(|span| span.end);
        let (Some(moov_end), Some(stream_len)) = (moov_end, self.seek.upstream_len()) else {
            return false;
        };
        if self.drained.saturating_add(moov_end as u64) >= stream_len {
            return false;
        }
        let kind_at = moov_end.saturating_add(4);
        match self.buf.get(kind_at..kind_at.saturating_add(4)) {
            Some(kind) => {
                kind == b"meta"
                    && matches!(next_box(&self.buf, moov_end, ByteInput::Open), Ok(None))
            }
            None => true,
        }
    }

    fn seek_byte_source(&mut self, offset: u64) {
        self.seek.seek_upstream(offset);
        self.own_seek_landing = Some(offset);
    }

    /// Make progress on the buffered bytes: learn the layout from the `moov`,
    /// then for a *fragmented* file emit every complete `moof`+`mdat` fragment that
    /// has landed and drain it, so captions / audio / video flow as segments arrive
    /// instead of all at `Eos`. A no-op until the `moov` is complete; a no-op for a
    /// *progressive* (non-fragmented) file, whose one big `mdat` is parsed whole at
    /// `Eos` by [`parse_and_emit_whole`](Self::parse_and_emit_whole).
    async fn advance(
        &mut self,
        input: ByteInput,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        // Until the `moov` is fully buffered we cannot tell fragmented from
        // progressive, so keep accumulating. A fragmented file carries `mvex`.
        if self.fragmented.is_none() {
            let Some(moov) = find_box(&self.buf, b"moov") else {
                self.seek_past_leading_mdat();
                return Ok(());
            };
            let fragmented = !moov_holds_samples(moov);
            let sample_tables_only = find_box(moov, b"mvex").is_none();
            #[cfg(feature = "metadata")]
            if input == ByteInput::Open && sample_tables_only && self.awaits_start_times() {
                return Ok(());
            }
            self.duration_ns = movie_duration_ns(moov);
            self.seek.set_duration(self.duration_ns);
            let tracks = parse_all_tracks(&self.buf)?;
            self.take_header(&tracks)?;
            // the sample count bound comes from the stream length, and replayed edits take samples out of file order
            let streamed_len = self
                .seek
                .upstream_len()
                .filter(|_| sample_tables_only)
                .filter(|_| tracks.iter().all(|track| track.replayed_edits.is_empty()));
            if let Some(stream_len) = streamed_len {
                let file = FileWindow {
                    bytes: &self.buf,
                    start: self.drained,
                };
                if let Some(stream) = ProgressiveStream::new(file, &tracks, stream_len)? {
                    self.learn_presentation_start(&tracks, stream.presented_pts(&tracks));
                    self.progressive = Some(stream);
                }
            }
            self.fragmented = Some(fragmented);
            #[cfg(feature = "metadata")]
            self.start_times.read(&self.buf);
            let moov_at = boxes_at(&self.buf)
                .find_map(|(kind, _, at)| (kind == b"moov").then_some(at))
                .expect("the moov was just read");
            self.moov_at = self.drained.saturating_add(moov_at as u64);
            self.tile_sets.read_tracks(&tracks)?;
            self.tracks = Some(tracks);
            if self.read_moov_past_mdat {
                let first_sample_offset = self
                    .progressive
                    .as_ref()
                    .map_or(0, |stream| stream.lowest_offset_from[0]);
                self.seek_byte_source(first_sample_offset);
                return Ok(());
            }
        }
        if let Some(mut stream) = self.progressive.take() {
            let tracks = self
                .tracks
                .take()
                .expect("tracks set with the progressive stream");
            let emitted = self
                .emit_progressive(&mut stream, &tracks, input, out)
                .await;
            self.tracks = Some(tracks);
            self.progressive = Some(stream);
            return emitted;
        }
        // Only a fragmented (CMAF) file emits progressively.
        if self.emits_at_eos() {
            return Ok(());
        }

        // Take the tracks out so the per-sample emit can borrow `self` mutably while
        // reading the (now local) track headers.
        let mut tracks = self
            .tracks
            .take()
            .expect("tracks set once fragmented is known");
        let mut forwarded = self.forwarded_tracks(&tracks);
        let mut off = 0usize;
        let mut consumed = 0usize; // bytes safe to drain (a pending moof is kept)
        let mut frag_start: Option<usize> = None;
        while let Some((kind, size)) = next_box(&self.buf, off, input)? {
            match &kind {
                // Remember the fragment header; do not advance `consumed` past it
                // until its `mdat` has also landed (the moof is needed to parse it).
                b"moof" => {
                    let absent =
                        find_box(&self.buf[off..off + size], b"moof").and_then(absent_samples);
                    if let Some(absent) = absent {
                        let samples = self.tile_sets.join_without(&absent, &forwarded)?;
                        self.emit_fragment(&forwarded, off..off + size, samples, out)
                            .await?;
                        off += size;
                        consumed = off;
                        continue;
                    }
                    frag_start = Some(off);
                    off += size;
                }
                b"mdat" => {
                    let Some(start) = frag_start.take() else {
                        // no moof describes this mdat, and the moov holds no samples for it
                        g2g_error!(
                            Target::category(short_type_name::<Self>()),
                            "a fragmented file with samples outside its fragments is not supported"
                        );
                        return Err(G2gError::CapsMismatch);
                    };
                    let end = off + size;
                    let mut fragment_starts = core::mem::take(&mut self.fragment_starts);
                    let samples = self.parse_fragments_in(
                        &self.buf[start..end],
                        &forwarded,
                        self.drained.saturating_add(start as u64),
                        &mut fragment_starts,
                    );
                    follow_composition_shifts(&mut tracks, &fragment_starts);
                    follow_composition_shifts(&mut forwarded, &fragment_starts);
                    self.fragment_starts = fragment_starts;
                    self.note_unlinked_tracks(&tracks, start..end);
                    let samples = self.tile_sets.join(samples?)?;
                    self.emit_fragment(&forwarded, start..end, samples, out)
                        .await?;
                    off = end;
                    consumed = off;
                }
                // an adaptive source sends the init segment again when it switches quality
                b"moov" if self.drained.saturating_add(off as u64) != self.moov_at => {
                    let samples = self.tile_sets.finish()?;
                    self.emit_fragment(&forwarded, off..off, samples, out)
                        .await?;
                    let mut read = parse_all_tracks(&self.buf[off..off + size])?;
                    follow_composition_shifts(&mut read, &self.fragment_starts);
                    self.resolve_ports(&read)?;
                    self.tile_sets.read_tracks(&read)?;
                    for (port, track_id) in self.port_track_ids.iter().enumerate() {
                        let kind = |tracks: &[TrackHeader]| {
                            tracks
                                .iter()
                                .find(|track| Some(track.track_id) == *track_id)
                                .map(|track| track.kind.clone())
                        };
                        let (before, after) = (kind(&tracks), kind(&read));
                        if before != after {
                            self.need_config[port] = true;
                            if before.map(|kind| real_caps(&kind))
                                != after.map(|kind| real_caps(&kind))
                            {
                                self.announced[port] = false;
                            }
                        }
                    }
                    tracks = read;
                    forwarded = self.forwarded_tracks(&tracks);
                    off += size;
                    consumed = off;
                }
                #[cfg(feature = "metadata")]
                b"meta" => {
                    self.start_times.read(&self.buf[off..off + size]);
                    off += size;
                    consumed = off;
                }
                // ftyp / styp / sidx / moov / free: skip and let it be drained.
                _ => {
                    off += size;
                    consumed = off;
                }
            }
        }
        if input == ByteInput::Ended {
            let samples = self.tile_sets.finish()?;
            self.emit_fragment(&forwarded, consumed..consumed, samples, out)
                .await?;
            let framerates = alloc::vec![None; forwarded.len()];
            self.send_last_samples(&forwarded, &framerates, out).await?;
        }
        self.tracks = Some(tracks);
        if consumed > 0 {
            self.buf.drain(..consumed);
            self.drained = self.drained.saturating_add(consumed as u64);
        }
        Ok(())
    }

    // the tracks no port forwards count too, as ffmpeg's start time does
    fn note_unlinked_tracks(&mut self, tracks: &[TrackHeader], fragment: core::ops::Range<usize>) {
        let base_offset = self.drained.saturating_add(fragment.start as u64);
        for track in tracks.iter().filter(|track| plays_together(track)) {
            let is_linked = self
                .port_of(track.tile_base.unwrap_or(track.track_id))
                .is_some();
            if is_linked || self.noted_unlinked.contains(&track.track_id) {
                continue;
            }
            // a malformed track no port forwards does not stop the ones that play
            let start_ns =
                earliest_presentation_ns(&self.buf[fragment.clone()], base_offset, track);
            if let Ok(Some(start_ns)) = start_ns {
                self.noted_unlinked.push(track.track_id);
                self.seek
                    .note_track_unit(u64::from(track.track_id), start_ns);
            }
        }
    }

    // hlssrc and dashsrc place a segment on the presentation timeline the tracks share, any other source leaves the runner's opening one
    fn source_segment(&self) -> Option<Segment> {
        Some(self.upstream_segment).filter(|segment| {
            self.seek_segment.is_none()
                && self.fragmented != Some(false)
                && *segment != Segment::new()
        })
    }

    async fn emit_fragment(
        &mut self,
        forwarded: &[TrackHeader],
        fragment: core::ops::Range<usize>,
        samples: Vec<(u32, Sample)>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        self.learn_held_fragment(&samples);
        let samples = edit_track_samples(forwarded, samples);
        self.learn_presentation_start(forwarded, presented_pts(&samples));
        for port in 0..self.announced.len() {
            // the init segment after a discontinuity can carry another edit list
            let track = forwarded
                .iter()
                .find(|track| Some(track.track_id) == self.port_track_ids[port]);
            if let Some(track) = track.filter(|_| self.announced[port]) {
                self.port_edit[port] = track.presentation_segment();
            }
            let sent = self.segment_sent[port];
            // the first fragment of a track no port forwards can only move the stream time
            let next = Segment {
                time: sent.time,
                ..self.port_segment(port)
            };
            if self.announced[port] && next != sent {
                self.send_port_segment(port, out).await?;
            }
        }
        let fragment = &self.buf[fragment];
        let framerates = forwarded
            .iter()
            .map(|track| {
                // the fragment that completes a picture can hold a tile track alone
                forwarded
                    .iter()
                    .filter(|other| {
                        other.track_id == track.track_id || other.tile_base == Some(track.track_id)
                    })
                    .find_map(|other| track_fragment_framerate_q16(fragment, other))
            })
            .collect::<Vec<_>>();
        self.emit_samples(forwarded, &framerates, samples, out)
            .await
    }

    // latched per port from the first fragment that carries its track
    fn learn_held_fragment(&mut self, samples: &[(u32, Sample)]) {
        for (port, held) in self.held_fragment_ns.iter_mut().enumerate() {
            if held.is_some() {
                continue;
            }
            let Some(track_id) = self.port_track_ids[port] else {
                continue;
            };
            let span = samples
                .iter()
                .filter(|(id, _)| *id == track_id)
                .map(|(_, sample)| {
                    let end = sample.pts_ns.saturating_add(sample.duration_ns);
                    (sample.pts_ns, end)
                })
                .reduce(|(start, end), (sample_start, sample_end)| {
                    (start.min(sample_start), end.max(sample_end))
                });
            *held = span
                .map(|(start, end)| end.saturating_sub(start))
                .filter(|&span_ns| span_ns > 0 && span_ns <= MAX_HELD_FRAGMENT_NS);
        }
    }

    /// The upstream segment as port `port` sees it: within its track's
    /// presentation, so the priming before it and the frames an edit cuts are
    /// clipped, starting no earlier than the stream start its positions count from.
    fn port_segment(&self, port: usize) -> Segment {
        let edit = &self.port_edit[port];
        let source_segment = self.source_segment();
        let requested = match self.seek_segment.or(source_segment) {
            Some(shared) => shifted_by(shared, i128::from(edit.start)),
            None => self.upstream_segment,
        };
        let presented = within_presentation(requested, edit);
        if source_segment.is_some() {
            return presented;
        }
        let Some(presentation_start_ns) = self.presentation_start_ns else {
            return presented;
        };
        let stream_start_ns = self.port_edit[port]
            .start
            .saturating_add(presentation_start_ns);
        // positions count from the earliest track of the file, as seek targets do
        let counts_from_ns = self
            .seek
            .stream_start_ns()
            .map_or(presentation_start_ns, |start| {
                start.min(presentation_start_ns)
            });
        with_stream_time(
            Segment {
                start: presented.start.max(stream_start_ns),
                ..presented
            },
            self.port_edit[port].start.saturating_add(counts_from_ns),
        )
    }

    async fn send_port_segment(
        &mut self,
        port: usize,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let segment = self.port_segment(port);
        self.segment_sent[port] = segment;
        out.push_to(port, PipelinePacket::Segment(segment)).await?;
        Ok(())
    }

    fn learn_presentation_start(
        &mut self,
        tracks: &[TrackHeader],
        samples_pts: impl Iterator<Item = (u32, u64)> + Clone,
    ) {
        for track in tracks {
            let Some(port) = self.port_of(track.track_id) else {
                continue;
            };
            // a track's first pts past its edit-list start, as ffmpeg's start_time
            let fragment_first_ns = samples_pts
                .clone()
                .filter(|(track_id, _)| *track_id == track.track_id)
                .map(|(_, pts_ns)| pts_ns)
                .min()
                .map(|first_pts_ns| presentation_time_ns(track, first_pts_ns));
            // a later fragment can carry a frame presenting earlier, an open-GOP B frame
            self.port_first_presented_ns[port] = self.port_first_presented_ns[port]
                .into_iter()
                .chain(fragment_first_ns)
                .min();
        }
        // a seek counts from the earliest track, so every start is known before a sample is admitted
        for track in tracks.iter().filter(|track| plays_together(track)) {
            let mut presented = samples_pts
                .clone()
                .filter(|(track_id, _)| *track_id == track.track_id)
                .map(|(_, pts_ns)| pts_ns);
            // ffmpeg -ss counts from an edit list's first presented pts, which B frames put before the first decoded sample's
            let origin_ns = if track.presentation_segment().start > 0 {
                presented
                    .map(|pts_ns| presentation_time_ns(track, pts_ns))
                    .min()
            } else {
                presented.next()
            };
            if let Some(origin_ns) = origin_ns {
                self.seek
                    .note_track_unit(u64::from(track.track_id), origin_ns);
            }
        }
        // a fragment can carry one track alone, and a later track can start earlier
        if self.port_first_presented_ns.iter().all(Option::is_some) {
            self.presentation_start_ns =
                self.port_first_presented_ns.iter().flatten().min().copied();
        }
    }

    /// Parse the whole buffered file at `Eos` and emit every sample, for a
    /// *progressive* (non-fragmented) `moov`+`mdat` layout whose samples reference
    /// one big `mdat` (nothing can emit incrementally). The fragmented path emits in
    /// [`advance`](Self::advance) instead, so this is reached only when `fragmented`
    /// is not `Some(true)`.
    async fn parse_and_emit_whole(
        &mut self,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if find_box(&self.buf, b"moov").is_none() {
            return self.emit_primary_image(out).await;
        }
        let tracks = parse_all_tracks(&self.buf)?;
        #[cfg(feature = "metadata")]
        self.start_times.read(&self.buf);
        self.take_header(&tracks)?;
        let mut forwarded = self.forwarded_tracks(&tracks);
        let mut fragment_starts = FragmentStarts::default();
        let mut samples = {
            #[cfg(feature = "mp4-cenc")]
            let mut decryptor = self.cenc_keys.decryptor();
            #[cfg(feature = "mp4-cenc")]
            let decrypt = decryptor.as_mut().map(|d| d as SampleDecrypt<'_>);
            #[cfg(not(feature = "mp4-cenc"))]
            let decrypt = None;
            parse_whole_file(
                &self.buf,
                &forwarded,
                self.drained,
                &mut fragment_starts,
                decrypt,
            )?
        };
        follow_composition_shifts(&mut forwarded, &fragment_starts);
        // stable, so each track keeps its own sample order
        samples.sort_by_key(|(_, sample)| sample.dts_ns);
        self.tile_sets.read_tracks(&tracks)?;
        let mut samples = self.tile_sets.join(samples)?;
        samples.extend(self.tile_sets.finish()?);
        let samples = edit_track_samples(&forwarded, samples);
        self.note_unlinked_tracks(&tracks, 0..self.buf.len());
        self.learn_presentation_start(&forwarded, presented_pts(&samples));
        let framerates = forwarded
            .iter()
            .map(|track| track_framerate_q16(&self.buf, track))
            .collect::<Vec<_>>();
        self.emit_samples(&forwarded, &framerates, samples, out)
            .await?;
        self.send_last_samples(&forwarded, &framerates, out).await
    }

    // a HEIF or AVIF file keeps its picture as an item of a top-level meta and has no moov
    async fn emit_primary_image(&mut self, out: &mut dyn MultiOutputSink) -> Result<(), G2gError> {
        let image = crate::heif::primary_image(&self.buf)?;
        let samples = image.samples(&self.buf)?;
        let tracks = [image.track];
        self.take_header(&tracks)?;
        // the tiles of a grid share the item's track, each with its own place in the grid
        for (tile_track, sample) in samples {
            let track_id = tile_track.track_id;
            self.emit_samples(&[tile_track], &[None], alloc::vec![(track_id, sample)], out)
                .await?;
        }
        Ok(())
    }

    /// The tracks some port forwards or joins into one it forwards, the only ones worth de-framing.
    fn forwarded_tracks(&self, tracks: &[TrackHeader]) -> Vec<TrackHeader> {
        tracks
            .iter()
            .filter(|track| {
                self.port_of(track.tile_base.unwrap_or(track.track_id))
                    .is_some()
            })
            .cloned()
            .collect()
    }

    /// Route a parsed sample run to its track's port, each port's opening
    /// `CapsChanged` first. Video samples that lack in-band parameter sets get the
    /// `moov`'s sets prepended to their first frame, so a decoder can start
    /// (matching [`Mp4Src`](crate::mp4src::Mp4Src)). Shared by the progressive
    /// [`advance`](Self::advance) and the `Eos` [`parse_and_emit_whole`](Self::parse_and_emit_whole),
    /// so `announced` / `need_config` persist across the incremental fragments.
    async fn emit_samples(
        &mut self,
        tracks: &[TrackHeader],
        framerates_q16: &[Option<u32>],
        samples: Vec<(u32, Sample)>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let mut text_pts = self.text_pts_ahead(tracks, &samples);
        for (track_id, sample) in samples {
            if self.seek.app_seek_pending() {
                return Ok(());
            }
            self.send_text_gaps(tracks, framerates_q16, &text_pts, out)
                .await?;
            for (port, ahead) in &mut text_pts {
                if self.port_track_ids[*port] == Some(track_id) {
                    ahead.pop_front();
                }
            }
            self.admit_and_emit(tracks, framerates_q16, track_id, sample, out)
                .await?;
        }
        self.send_text_gaps(tracks, framerates_q16, &text_pts, out)
            .await
    }

    async fn send_text_gaps(
        &mut self,
        tracks: &[TrackHeader],
        framerates_q16: &[Option<u32>],
        text_pts: &[(usize, VecDeque<u64>)],
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        for (port, ahead) in text_pts {
            if let Some(&until_ns) = ahead.front() {
                self.send_text_gap(tracks, framerates_q16, *port, until_ns, out)
                    .await?;
            }
        }
        Ok(())
    }

    // for each text port the pts of its cues in `samples`, then the time up to which later samples can add none
    fn text_pts_ahead(
        &self,
        tracks: &[TrackHeader],
        samples: &[(u32, Sample)],
    ) -> Vec<(usize, VecDeque<u64>)> {
        let ends_ns: Vec<(u32, u64)> = tracks
            .iter()
            .filter_map(|track| {
                let (_, last) = samples.iter().rfind(|(id, _)| *id == track.track_id)?;
                let end_ns = last.dts_ns.saturating_add(last.duration_ns);
                Some((track.track_id, end_ns))
            })
            .collect();
        (0..self.ports.len())
            .filter_map(|port| {
                let text_id = self.port_text_track(tracks, port)?;
                let text_end_ns = ends_ns
                    .iter()
                    .find(|(id, _)| *id == text_id)
                    .map(|&(_, end_ns)| end_ns);
                let other_ends_ns = ends_ns
                    .iter()
                    .filter(|(id, _)| *id != text_id)
                    .map(|&(_, end_ns)| end_ns);
                // muxers that write a fragment for each track can write this fragment's text next
                let others_ns = if ends_ns.len() > 1 {
                    other_ends_ns.min()
                } else {
                    samples
                        .first()
                        .filter(|(id, _)| *id != text_id)
                        .map(|(_, first)| first.dts_ns)
                };
                let pts = samples
                    .iter()
                    .filter(|(id, _)| *id == text_id)
                    .map(|(_, cue)| cue.pts_ns)
                    .chain(text_end_ns.max(others_ns))
                    .collect();
                Some((port, pts))
            })
            .collect()
    }

    async fn admit_and_emit(
        &mut self,
        tracks: &[TrackHeader],
        framerates_q16: &[Option<u32>],
        track_id: u32,
        sample: Sample,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let Some(port) = self.port_of(track_id) else {
            return Ok(()); // a track no port forwards
        };
        let track = track_by_id(tracks, track_id);
        self.seek.note_track_unit(
            u64::from(track_id),
            presentation_time_ns(track, sample.pts_ns),
        );
        let presentation_ns = presentation_time_ns(track, sample.pts_ns);
        let decode_ns = presentation_time_ns(track, sample.dts_ns);
        let admitted =
            self.seek
                .admit_reordered(port, presentation_ns, decode_ns, sample.keyframe, sample);
        self.send_admitted(tracks, framerates_q16, port, admitted, out)
            .await
    }

    async fn send_admitted(
        &mut self,
        tracks: &[TrackHeader],
        framerates_q16: &[Option<u32>],
        port: usize,
        admitted: Admitted<Sample>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seek_segment) = admitted.segment {
            self.seek_segment = Some(seek_segment);
            for announced_port in 0..self.announced.len() {
                if self.announced[announced_port] {
                    self.send_port_segment(announced_port, out).await?;
                }
            }
        }
        for sample in admitted {
            let track_id = self.port_track_ids[port].expect("a port with samples has a track");
            self.emit_sample(tracks, framerates_q16, port, track_id, sample, out)
                .await?;
        }
        Ok(())
    }

    async fn send_last_samples(
        &mut self,
        tracks: &[TrackHeader],
        framerates_q16: &[Option<u32>],
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        for port in 0..self.ports.len() {
            let last = self.seek.admit_end(port);
            self.send_admitted(tracks, framerates_q16, port, last, out)
                .await?;
        }
        Ok(())
    }

    // a sample goes out once all its bytes have arrived, or once no more can arrive
    async fn emit_progressive(
        &mut self,
        stream: &mut ProgressiveStream,
        tracks: &[TrackHeader],
        input: ByteInput,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        self.send_stored_text_gaps(stream, tracks, out).await?;
        while let Some(&(track, position)) = stream.order.get(stream.next) {
            // the seek is taken at the next packet, and the samples after it come from where it lands
            if self.seek.app_seek_pending() && !self.seek.is_seeking() {
                break;
            }
            let (track_id, index) = &stream.indexes[track];
            let track_id = *track_id;
            let stored = &index.samples[position];
            if stream.ended[track] || stored.offset < stream.skip_below {
                stream.next += 1;
                continue;
            }
            let start = stored
                .offset
                .checked_sub(self.drained)
                .expect("the bytes from the lowest offset still to go out are kept");
            let available = usize::try_from(start)
                .ok()
                .and_then(|start| self.buf.get(start..))
                .unwrap_or_default();
            let complete = available.len() as u64 >= stored.len;
            if !complete && input == ByteInput::Open {
                break;
            }
            let sample = {
                #[cfg(feature = "mp4-cenc")]
                let mut decryptor = self.cenc_keys.decryptor();
                #[cfg(feature = "mp4-cenc")]
                let mut decrypt = decryptor.as_mut().map(|d| d as SampleDecrypt<'_>);
                #[cfg(not(feature = "mp4-cenc"))]
                let mut decrypt = None;
                index.unpack(stored, available, &mut decrypt)?
            };
            stream.ended[track] = !complete;
            stream.next += 1;
            stream.next_pts_ns[track] = None;
            let Some(sample) = sample else {
                continue;
            };
            let samples = self.tile_sets.join(alloc::vec![(track_id, sample)])?;
            self.emit_stored(stream, tracks, samples, out).await?;
            self.send_stored_text_gaps(stream, tracks, out).await?;
        }
        if input == ByteInput::Ended && stream.next == stream.order.len() {
            let samples = self.tile_sets.finish()?;
            self.emit_stored(stream, tracks, samples, out).await?;
            self.send_last_samples(tracks, &stream.framerates_q16, out)
                .await?;
        }
        let keep_from = stream.lowest_offset_from[stream.next].max(stream.skip_below);
        let unneeded = keep_from
            .saturating_sub(self.drained)
            .min(self.buf.len() as u64) as usize;
        self.buf.drain(..unneeded);
        self.drained = self.drained.saturating_add(unneeded as u64);
        Ok(())
    }

    async fn send_stored_text_gaps(
        &mut self,
        stream: &mut ProgressiveStream,
        tracks: &[TrackHeader],
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        for port in 0..self.ports.len() {
            let Some(track_id) = self.port_text_track(tracks, port) else {
                continue;
            };
            let Some(until_ns) = stream.next_pts_ns(tracks, track_id) else {
                continue;
            };
            self.send_text_gap(tracks, &stream.framerates_q16, port, until_ns, out)
                .await?;
        }
        Ok(())
    }

    fn port_text_track(&self, tracks: &[TrackHeader], port: usize) -> Option<u32> {
        tracks
            .iter()
            .find(|track| Some(track.track_id) == self.port_track_ids[port])
            .filter(|track| matches!(track.kind, TrackKind::Text { .. }))
            .map(|track| track.track_id)
    }

    async fn send_text_gap(
        &mut self,
        tracks: &[TrackHeader],
        framerates_q16: &[Option<u32>],
        port: usize,
        until_ns: u64,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let silent = self
            .silent_text
            .silent_until(port, until_ns, &mut self.seek);
        let Some((kept, gap)) = silent else {
            return Ok(());
        };
        let track_id = self.port_track_ids[port].expect("a text port's track is known");
        for sample in kept {
            self.emit_sample(tracks, framerates_q16, port, track_id, sample, out)
                .await?;
        }
        self.port_edit[port] = track_by_id(tracks, track_id).presentation_segment();
        if self.port_segment(port) != self.segment_sent[port] {
            self.send_port_segment(port, out).await?;
        }
        out.push_to(port, gap).await?;
        Ok(())
    }

    async fn emit_stored(
        &mut self,
        stream: &ProgressiveStream,
        tracks: &[TrackHeader],
        samples: Vec<(u32, Sample)>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        for (track_id, sample) in samples {
            let sample = track_by_id(tracks, track_id).edited_sample(sample);
            self.admit_and_emit(tracks, &stream.framerates_q16, track_id, sample, out)
                .await?;
        }
        Ok(())
    }

    async fn emit_sample(
        &mut self,
        tracks: &[TrackHeader],
        framerates_q16: &[Option<u32>],
        port: usize,
        track_id: u32,
        sample: Sample,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let track_index = tracks.iter().position(|t| t.track_id == track_id);
        let track = track_index.map(|index| &tracks[index]);
        let kind = track.map(|t| &t.kind);
        // Announce the port's real caps once (refining the looser negotiation
        // caps the branch solved against, e.g. concrete AAC channels/rate).
        if !self.announced[port] {
            let caps = match track_index {
                Some(index) => with_framerate(
                    real_caps(&tracks[index].kind),
                    framerate_within_placeholder(framerates_q16[index]),
                ),
                None => self.port_caps(port).alternatives()[0].clone(),
            };
            out.push_to(port, PipelinePacket::CapsChanged(caps)).await?;
            self.announced[port] = true;
            self.port_edit[port] = track.map_or(Segment::new(), TrackHeader::presentation_segment);
            if self.port_segment(port) != self.segment_sent[port] {
                self.send_port_segment(port, out).await?;
            }
        }
        self.held_tags.send(port, out).await?;

        self.silent_text.note_unit(port, sample.pts_ns);
        let mut data = sample.annexb;
        // An Opus, Vorbis, ALAC, FLAC, MPEG-H raw, raw AAC or tagged track's config goes downstream as
        // frames of its own ahead of the samples, so they are built here and pushed below.
        let mut lead_frames: Vec<Vec<u8>> = Vec::new();
        match kind {
            // a tagged codec's whole sample entry leads it as a frame of its own
            Some(TrackKind::Video {
                codec: VideoCodec::Tagged(_),
                param_sets,
                ..
            }) => {
                if self.need_config[port] {
                    lead_frames.extend(param_sets.first().cloned());
                }
            }
            Some(TrackKind::Audio {
                format:
                    AudioFormat::Tagged(_)
                    | AudioFormat::Alac
                    | AudioFormat::Flac
                    | AudioFormat::MpeghRaw,
                config,
                ..
            }) => {
                if self.need_config[port] {
                    lead_frames.push(config.clone());
                }
            }
            // Prepend out-of-band parameter sets to the first video frame if
            // it carries none (our own muxer keeps them in-band; CMAF may not).
            Some(TrackKind::Video {
                codec, param_sets, ..
            }) => {
                if self.need_config[port] && !starts_with_param_set(&data, *codec) {
                    data = prepend_param_sets(&data, param_sets, *codec);
                }
            }
            // Opus packets are stored raw; the `dOps`-derived `OpusHead`
            // (M791) leads them in-band, the convention `OggDemux` uses, so
            // `OpusDec` trims the pre-skip and a remux writes the real value.
            Some(TrackKind::Audio {
                format: AudioFormat::Opus,
                config,
                ..
            }) => {
                if self.need_config[port] && !config.is_empty() {
                    lead_frames.push(config.clone());
                }
            }
            // the three Vorbis headers lead the packets, the way `OggDemux` forwards them
            Some(TrackKind::Audio {
                format: AudioFormat::Vorbis,
                config,
                ..
            }) => {
                if self.need_config[port] {
                    let headers = vorbis_headers(config).expect("read with the track");
                    lead_frames.extend(headers.into_iter().map(<[u8]>::to_vec));
                }
            }
            Some(TrackKind::Audio {
                format: AudioFormat::Aac,
                config,
                ..
            }) if is_raw_aac_config(config) => {
                if self.need_config[port] {
                    lead_frames.push(config.clone());
                }
            }
            // ADTS-frame every AAC access unit from the track's ASC, so the
            // audio elementary stream is self-describing (carries its profile
            // / rate / channels per frame) and a decoder can start without the
            // out-of-band config, symmetric with the in-band video param sets.
            Some(TrackKind::Audio {
                format: AudioFormat::Aac,
                config,
                ..
            }) => {
                data = require_adts(config, &data, short_type_name::<Self>())?;
            }
            // MP3 frames carry their own headers, and the sample parse already
            // turned PCM into the graph's byte layout
            Some(TrackKind::Audio { .. }) => {}
            // the sample parse already put the rows in the graph's layout
            Some(TrackKind::RawVideo {
                format,
                width,
                height,
                compression: None,
                ..
            }) => {
                let Some(pixels) = raw_video_frame_bytes(*format, *width, *height, data.len())
                else {
                    warn_short_raw_video_frame("qtdemux", *format, *width, *height, data.len());
                    return Ok(());
                };
                data.truncate(pixels);
            }
            // Text cues and caption cc_data arrive already de-framed by the
            // sample parse (the tx3g length prefix stripped, the caption atoms
            // unwrapped); forward the payload as is.
            Some(TrackKind::Text { .. })
            | Some(TrackKind::ClosedCaption { .. })
            | Some(TrackKind::OnvifMetadata)
            | Some(TrackKind::RawVideo {
                compression: Some(_),
                ..
            })
            | None => {}
        }
        self.need_config[port] = false;

        for head in lead_frames {
            let frame = self.next_frame(head, FrameTiming::default());
            out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
        }
        let timing = FrameTiming {
            pts_ns: sample.pts_ns,
            dts_ns: sample.dts_ns,
            duration_ns: sample.duration_ns,
            capture_ns: sample.pts_ns,
            arrival_ns: g2g_core::metrics::monotonic_ns(),
            keyframe: sample.keyframe,
            start_discard_ns: sample.start_discard_ns,
            end_discard_ns: sample.end_discard_ns,
        };
        let clipped = match kind {
            Some(kind) => clip_stored_pcm(kind, &self.port_segment(port), timing, data)?,
            None => Some((timing, data)),
        };
        let Some((timing, data)) = clipped else {
            return Ok(());
        };
        let mut frame = self.next_frame(data, timing);
        if let Some(track) = track {
            frame.meta = crate::fmp4::track_frame_meta(track.clean_aperture, track.grid_tile);
        }
        #[cfg(feature = "metadata")]
        if let Some(unix_nanos) = self.start_times.unix_nanos(track_id, timing.pts_ns) {
            frame
                .meta
                .attach(g2g_core::meta::WallClockMeta { unix_nanos });
        }
        out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }

    /// Wrap `data` as the next outgoing frame, taking the running sequence number.
    fn next_frame(&mut self, data: Vec<u8>, timing: FrameTiming) -> Frame {
        let frame = Frame::from_system_bytes(data, timing, self.emitted);
        self.emitted += 1;
        frame
    }
}

fn presented_pts(samples: &[(u32, Sample)]) -> impl Iterator<Item = (u32, u64)> + Clone + '_ {
    samples
        .iter()
        .map(|(track_id, sample)| (*track_id, sample.pts_ns))
}

// the end of an mdat stored ahead of the moov, once the mdat's header is buffered
fn leading_mdat_end(buf: &[u8]) -> Option<usize> {
    let mut off = 0usize;
    loop {
        let rest = buf.get(off..)?;
        let size = crate::mp4box::next_box_len(rest).ok().flatten()?;
        match rest.get(4..8)? {
            b"mdat" => return off.checked_add(size),
            // HEIF image items index the mdat after a top-level meta
            b"moov" | b"moof" | b"meta" => return None,
            _ => off = off.checked_add(size)?,
        }
    }
}

/// The next complete top-level box at `buf[off..]`: its 4cc and total size (header
/// plus payload), or `None` if fewer than the whole box is buffered yet.
fn next_box(
    buf: &[u8],
    off: usize,
    input: ByteInput,
) -> Result<Option<([u8; 4], usize)>, G2gError> {
    let rest = &buf[off..];
    if rest.len() < BOX_HEADER_LEN {
        return Ok(None);
    }
    // ISO/IEC 14496-12 4.2: a size of 0 is a last box that runs to the end of the file
    let size = match (crate::mp4box::be32(rest, 0)?, input) {
        (0, ByteInput::Open) => return Ok(None),
        (0, ByteInput::Ended) => rest.len(),
        _ => {
            let size = crate::mp4box::next_box_len(rest).inspect_err(|_| {
                g2g_error!(
                    Target::category(short_type_name::<Mp4DemuxN>()),
                    "a box in the stream gives a size smaller than its header"
                );
            })?;
            match size {
                Some(size) if size <= rest.len() => size,
                _ => return Ok(None),
            }
        }
    };
    let kind = rest[4..8].try_into().expect("4 bytes");
    Ok(Some((kind, size)))
}

impl MultiOutputElement for Mp4DemuxN {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if self.accepts(upstream_caps) {
            Ok(upstream_caps.clone())
        } else {
            Err(G2gError::CapsMismatch)
        }
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(self.input_caps())
    }

    /// Declare each port's elementary caps, so the solver negotiates each
    /// branch against its track at startup. `None` for an out-of-range port.
    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        (port < self.ports.len()).then(|| self.port_caps(port).alternatives()[0].clone())
    }

    // a port matching its track by codec alone offers every codec it could find
    fn port_caps_constraint(&self, port: usize) -> Option<CapsConstraint<'_>> {
        (port < self.ports.len()).then(|| CapsConstraint::Produces(self.port_caps(port)))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.accepts(absolute_caps) {
            Ok(ConfigureOutcome::Accepted)
        } else {
            Err(G2gError::CapsMismatch)
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            self.seek.hold_at_segment_end().await;
            self.poll_seek();
            match packet {
                // Buffer the bytes, then emit any complete fragments that have
                // landed (a fragmented file streams; a progressive one streams
                // by sample offset or waits for Eos).
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() || self.own_seek_landing.is_some() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.buf.extend_from_slice(slice);
                    // Honor an app selection before emitting this batch, so a re-map
                    // takes effect for the fragments now. One made ahead of the
                    // moov stays pending until it parses.
                    if let Some(tracks) = self.tracks.take() {
                        self.apply_stream_selection(&tracks);
                        self.tracks = Some(tracks);
                    }
                    self.advance(ByteInput::Open, out).await?;
                }
                // End of stream: flush any final fragment, then for a progressive
                // (non-fragmented) file parse the whole buffer now; the runner
                // broadcasts the merged Eos to every port after this.
                PipelinePacket::Eos => {
                    let awaiting_flush =
                        self.seek.dropping_input() || self.own_seek_landing.is_some();
                    if self.seek.eos_before_flush(awaiting_flush).await? {
                        return Ok(());
                    }
                    if !self.seek.dropping_input() {
                        self.advance(ByteInput::Ended, out).await?;
                        // a restarted source can end before the next file's first byte
                        let restarted_empty = self.buf.is_empty() && self.emitted > 0;
                        if self.emits_at_eos() && !restarted_empty {
                            self.parse_and_emit_whole(out).await?;
                        }
                    }
                    self.seek
                        .end_ports_and_wait_for_seek(self.ports.len(), out)
                        .await?;
                    self.poll_seek();
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => {
                    self.process(PipelinePacket::Eos, out).await?;
                    self.buf.clear();
                }
                // A flush discards the buffer. An indexed seek's flush keeps the
                // parse and reads on from where it landed, any other restarts the
                // file, so the layout resets.
                PipelinePacket::Flush => {
                    if let Some(landing) = self.own_seek_landing.take() {
                        self.buf.clear();
                        self.drained = landing;
                        return Ok(());
                    }
                    let landed = self.seek.dropping_input() && self.seek.keeps_state();
                    let forward = self.seek.on_flush();
                    self.tile_sets.discard();
                    self.buf.clear();
                    match self.progressive.as_mut().filter(|_| landed) {
                        Some(stream) => self.drained = stream.restart_at_landing(),
                        None => {
                            self.progressive = None;
                            self.tracks = None;
                            self.fragmented = None;
                            #[cfg(feature = "metadata")]
                            {
                                self.start_times = CorrectStartTimes::default();
                            }
                            self.fragment_starts = FragmentStarts::default();
                            // The byte coordinate restarts with the re-read stream, the
                            // same reset the key publisher does at this flush.
                            self.drained = 0;
                        }
                    }
                    if !forward {
                        return Ok(());
                    }
                    self.silent_text.restart();
                    // the decoders restart at the flush, so they need the codec config again
                    self.need_config.fill(true);
                    for port in 0..self.ports.len() {
                        out.push_to(port, PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Segment(seg) => {
                    self.upstream_segment = seg;
                    self.seek_segment = None;
                    for port in 0..self.ports.len() {
                        self.send_port_segment(port, out).await?;
                    }
                }
                // The input's (byte-stream) CapsChanged is consumed: each port
                // defines its own caps, announced per port in parse_and_emit.
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::SpliceInfo(frame) => {
                    if self.seek.dropping_input() || self.own_seek_landing.is_some() {
                        return Ok(());
                    }
                    out.push_to(self.splice_port(), PipelinePacket::SpliceInfo(frame))
                        .await?;
                }
                tags @ PipelinePacket::Tags { .. } => push_to_every_port(tags, out).await?,
                // future PipelinePacket variants: no-op.
                _ => {}
            }
            Ok(())
        })
    }

    // progressive files never latch, they stream by sample offset or are held whole until Eos
    fn latency(&self) -> LatencyReport {
        let held_ns = self
            .held_fragment_ns
            .iter()
            .flatten()
            .copied()
            .max()
            .unwrap_or(0);
        LatencyReport::buffered(held_ns, Some(held_ns))
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn query_duration(&self) -> Option<u64> {
        self.duration_ns
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "MP4 demuxer",
            "Codec/Demuxer",
            "Demuxes an MP4 / QuickTime byte stream into the tracks its ports select",
            crate::AARON_BOXER,
        )
    }

    #[cfg(feature = "mp4-cenc")]
    fn content_key_slot(&mut self) -> Option<&mut Option<g2g_core::runtime::ContentKeyStore>> {
        Some(self.cenc_keys.content_key_slot())
    }

    fn properties(&self) -> &'static [PropertySpec] {
        match self.ports[..] {
            [PortTrack::Matching { .. }] => MP4DEMUX_PROPS,
            _ => FAN_OUT_PROPS,
        }
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "tile-drop" => {
                self.tile_sets.requested_drop = DroppedTiles::from_property(&value)?;
                return Ok(());
            }
            #[cfg(feature = "mp4-cenc")]
            "decryption-key" | "decryption-keys" => {
                return self.cenc_keys.set_property(name, &value);
            }
            _ => {}
        }
        let [PortTrack::Matching { stream, track_id }] = &mut self.ports[..] else {
            return Err(PropError::Unknown);
        };
        match name {
            "stream" | "track-id" if self.tracks.is_some() => Err(PropError::NotWhileRunning),
            "stream" => {
                let name = value.as_str().ok_or(PropError::Type)?;
                *stream = StreamSelect::from_name(name).ok_or(PropError::Value)?;
                Ok(())
            }
            "track-id" => {
                let id = value.as_uint().ok_or(PropError::Type)?;
                *track_id = match id {
                    0 => None,
                    _ => Some(u32::try_from(id).map_err(|_| PropError::Value)?),
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if name == "tile-drop" {
            return Some(self.tile_sets.requested_drop.to_property());
        }
        let [PortTrack::Matching { stream, track_id }] = &self.ports[..] else {
            return None;
        };
        match name {
            "stream" => Some(PropValue::Str(stream.name())),
            "track-id" => Some(PropValue::Uint(track_id.map_or(0, u64::from))),
            _ => None,
        }
    }
}

// with its tracks picked by the pads a launch line links
static FAN_OUT_PROPS: &[PropertySpec] = &[
    DroppedTiles::PROPERTY,
    #[cfg(feature = "mp4-cenc")]
    crate::cenc::DecryptionKeys::KEY_SPEC,
    #[cfg(feature = "mp4-cenc")]
    crate::cenc::DecryptionKeys::KEYS_SPEC,
];

// the rate the sample durations give, which the negotiation span stood in for
pub(crate) fn with_framerate(mut caps: Caps, rate: Rate) -> Caps {
    match &mut caps {
        Caps::CompressedVideo { framerate, .. } | Caps::RawVideo { framerate, .. } => {
            *framerate = rate;
        }
        Caps::LosslesslyCompressed {
            original: Some(original),
            ..
        } => {
            **original = with_framerate((**original).clone(), rate);
        }
        _ => {}
    }
    caps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aacparse::adts_from_asc;
    use crate::mp4muxn::Mp4MuxN;
    use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};

    use g2g_core::runtime::block_on;
    use g2g_core::{
        AudioFormat, Caps, Dim, G2gError, MultiInputElement, OutputSink, PushOutcome, Rate,
        VideoCodec,
    };

    /// An OutputSink that captures the muxer's byte stream.
    #[derive(Default)]
    struct ByteCapture {
        bytes: Vec<u8>,
    }
    impl OutputSink for ByteCapture {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                if let PipelinePacket::DataFrame(f) = packet {
                    if let Some(s) = f.domain.as_system_slice() {
                        self.bytes.extend_from_slice(s);
                    }
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    /// A MultiOutputSink that records, per port, the CapsChanged and DataFrame
    /// payloads it receives.
    #[derive(Default)]
    struct PortCapture {
        caps: Vec<Option<Caps>>,
        frames: Vec<Vec<Vec<u8>>>,
        ptss: Vec<Vec<u64>>,
        segments: Vec<Vec<Segment>>,
    }
    impl PortCapture {
        fn new(ports: usize) -> Self {
            Self {
                caps: alloc::vec![None; ports],
                frames: alloc::vec![Vec::new(); ports],
                ptss: alloc::vec![Vec::new(); ports],
                segments: alloc::vec![Vec::new(); ports],
            }
        }
    }
    impl MultiOutputSink for PortCapture {
        fn port_count(&self) -> usize {
            self.frames.len()
        }

        fn poll_push_to(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            port: usize,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                match packet {
                    PipelinePacket::CapsChanged(c) => self.caps[port] = Some(c),
                    PipelinePacket::Segment(segment) => self.segments[port].push(segment),
                    PipelinePacket::DataFrame(f) => {
                        self.ptss[port].push(f.timing.pts_ns);
                        if let Some(s) = f.domain.as_system_slice() {
                            self.frames[port].push(s.to_vec());
                        }
                    }
                    _ => {}
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        let mut v = Vec::new();
        for n in nals {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.extend_from_slice(n);
        }
        v
    }

    use crate::aacparse::test_frames::adts_au;

    fn vframe(data: Vec<u8>, pts_ns: u64) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            data,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                ..FrameTiming::default()
            },
            0,
        ))
    }

    /// Mux a minimal two-track (H.264 + AAC) fragmented MP4 via `Mp4MuxN`.
    fn mux_av() -> Vec<u8> {
        let sps = [0x67u8, 0x42, 0x00, 0x1e, 0x88];
        let pps = [0x68u8, 0xce, 0x3c, 0x80];
        let idr = [0x65u8, 0x88, 0x84, 0x00];
        block_on(async {
            let mut mux = Mp4MuxN::new(2);
            mux.configure_pipeline(
                0,
                &Caps::CompressedVideo {
                    codec: VideoCodec::H264,
                    width: Dim::Fixed(320),
                    height: Dim::Fixed(240),
                    framerate: Rate::Fixed(30 << 16),
                    colorimetry: g2g_core::Colorimetry::UNKNOWN,
                    pixel_aspect: g2g_core::PixelAspect::Any,
                    alignment: g2g_core::BitstreamAlignment::Unspecified,
                },
            )
            .unwrap();
            mux.configure_pipeline(
                1,
                &Caps::Audio {
                    format: AudioFormat::Aac,
                    channels: 2,
                    sample_rate: 48000,
                    channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
                },
            )
            .unwrap();
            let mut sink = ByteCapture::default();
            mux.process(0, vframe(annexb(&[&sps, &pps, &idr]), 0), &mut sink)
                .await
                .unwrap();
            mux.process(1, vframe(adts_au(&[0x01, 0x02, 0x03]), 0), &mut sink)
                .await
                .unwrap();
            mux.process(
                0,
                vframe(annexb(&[&[0x41u8, 0x9a, 0x00]]), 33_000_000),
                &mut sink,
            )
            .await
            .unwrap();
            mux.process(1, vframe(adts_au(&[0x04, 0x05]), 21_000_000), &mut sink)
                .await
                .unwrap();
            mux.process(0, PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();
            mux.process(1, PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();
            sink.bytes
        })
    }

    #[test]
    fn next_box_reads_a_64_bit_size() {
        const LARGE_HEADER_LEN: u64 = 16;
        let payload = [0xAB; 4];
        let mut buf = 1u32.to_be_bytes().to_vec();
        buf.extend_from_slice(b"mdat");
        buf.extend_from_slice(&(LARGE_HEADER_LEN + payload.len() as u64).to_be_bytes());
        buf.extend_from_slice(&payload);
        let next = |buf: &[u8]| next_box(buf, 0, ByteInput::Open);
        assert_eq!(next(&buf), Ok(Some((*b"mdat", buf.len()))));
        assert_eq!(next(&buf[..buf.len() - 1]), Ok(None), "incomplete");
    }

    #[test]
    fn a_box_size_of_0_runs_to_the_end_and_one_below_a_header_fails() {
        let to_the_end = b"\0\0\0\0mdat\xAB\xAB";
        assert_eq!(next_box(to_the_end, 0, ByteInput::Open), Ok(None));
        assert_eq!(
            next_box(to_the_end, 0, ByteInput::Ended),
            Ok(Some((*b"mdat", to_the_end.len())))
        );
        assert!(next_box(b"\0\0\0\x07mdat", 0, ByteInput::Open).is_err());
    }

    #[test]
    fn adts_from_asc_builds_a_valid_lc_header() {
        // ASC [0x11, 0x90]: AOT 2 (LC), sr_index 3 (48 kHz), channel config 2.
        let framed = adts_from_asc(&[0x11, 0x90], &[0xAA, 0xBB]).expect("ADTS built");
        assert_eq!(framed[0], 0xFF);
        assert_eq!(framed[1], 0xF1);
        // profile = AOT-1 = 1; sr_index 3; channel high bit 0.
        assert_eq!(framed[2], (1 << 6) | (3 << 2));
        // channel low 2 bits (2) in the top, then frame_len (9) high bits.
        let frame_len: u32 = 2 + 7;
        assert_eq!(
            framed[3],
            ((2u8 & 3) << 6) | (((frame_len >> 11) & 3) as u8)
        );
        assert_eq!(
            &framed[7..],
            &[0xAA, 0xBB],
            "the AU follows the 7-byte header"
        );
        // A too-short ASC declines (the AU would be forwarded raw).
        assert!(adts_from_asc(&[0x11], &[0xAA]).is_none());
    }

    /// Build a two-track (H.264 + AAC) fragmented MP4 by driving `Mp4MuxN`, then
    /// fan it back out with `Mp4DemuxN`: each track's samples must land on its own
    /// port with the right caps, and the video's parameter sets must survive.
    #[test]
    fn fans_a_muxed_av_file_out_to_two_ports() {
        let sps = [0x67u8, 0x42, 0x00, 0x1e, 0x88];
        let pps = [0x68u8, 0xce, 0x3c, 0x80];
        let idr = [0x65u8, 0x88, 0x84, 0x00];

        // --- mux an A/V file ---------------------------------------------
        let bytes = block_on(async {
            let mut mux = Mp4MuxN::new(2);
            mux.configure_pipeline(
                0,
                &Caps::CompressedVideo {
                    codec: VideoCodec::H264,
                    width: Dim::Fixed(320),
                    height: Dim::Fixed(240),
                    framerate: Rate::Fixed(30 << 16),
                    colorimetry: g2g_core::Colorimetry::UNKNOWN,
                    pixel_aspect: g2g_core::PixelAspect::Any,
                    alignment: g2g_core::BitstreamAlignment::Unspecified,
                },
            )
            .unwrap();
            mux.configure_pipeline(
                1,
                &Caps::Audio {
                    format: AudioFormat::Aac,
                    channels: 2,
                    sample_rate: 48000,
                    channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
                },
            )
            .unwrap();
            let mut sink = ByteCapture::default();
            mux.process(0, vframe(annexb(&[&sps, &pps, &idr]), 0), &mut sink)
                .await
                .unwrap();
            mux.process(1, vframe(adts_au(&[0x01, 0x02, 0x03]), 0), &mut sink)
                .await
                .unwrap();
            mux.process(
                0,
                vframe(annexb(&[&[0x41u8, 0x9a, 0x00]]), 33_000_000),
                &mut sink,
            )
            .await
            .unwrap();
            mux.process(1, vframe(adts_au(&[0x04, 0x05]), 21_000_000), &mut sink)
                .await
                .unwrap();
            mux.process(0, PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();
            mux.process(1, PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();
            sink.bytes
        });

        // --- discover the tracks and fan back out ------------------------
        let streams = forwardable_streams(&bytes);
        assert_eq!(streams.len(), 2, "video + audio tracks discovered");
        assert!(streams[0].video, "track 0 is video");
        assert!(!streams[1].video, "track 1 is audio");

        let ports: Vec<Mp4Port> = streams
            .iter()
            .map(|s| Mp4Port {
                track_id: s.track_id,
                caps: s.caps.clone(),
            })
            .collect();
        let mut demux = Mp4DemuxN::new(ports);
        let mut out = PortCapture::new(2);
        block_on(async {
            demux.process(vframe(bytes, 0), &mut out).await.unwrap();
            demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
        });

        // Port 0 (video) got both frames; the first opens with parameter sets.
        assert!(matches!(
            out.caps[0],
            Some(Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            })
        ));
        assert_eq!(out.frames[0].len(), 2, "two video access units");
        assert!(
            starts_with_param_set(&out.frames[0][0], VideoCodec::H264),
            "first video frame opens with an SPS"
        );
        // Port 1 (audio) got both AAC access units.
        assert!(matches!(
            out.caps[1],
            Some(Caps::Audio {
                format: AudioFormat::Aac,
                ..
            })
        ));
        assert_eq!(out.frames[1].len(), 2, "two audio access units");
        assert_eq!(
            demux.emitted(),
            4,
            "four frames forwarded across both ports"
        );
    }

    /// Progressive demux: a fragmented file streamed in byte by byte must
    /// emit each fragment as it completes, *before* any `Eos` (the old demuxer
    /// emitted nothing until `Eos`). Feeding one byte at a time also exercises the
    /// partial-box buffering, and the result must match the all-at-once decode.
    #[test]
    fn a_fragment_without_tfdt_starts_where_the_previous_one_ended() {
        use crate::testutil::two_fragments_with_and_without_tfdt;
        let (with_tfdt, without_tfdt) = two_fragments_with_and_without_tfdt();
        let demux = |file: &[u8]| {
            let ports: Vec<Mp4Port> = forwardable_streams(file)
                .iter()
                .map(|s| Mp4Port {
                    track_id: s.track_id,
                    caps: s.caps.clone(),
                })
                .collect();
            let mut demux = Mp4DemuxN::new(ports);
            let mut out = PortCapture::new(1);
            block_on(async {
                demux
                    .process(vframe(file.to_vec(), 0), &mut out)
                    .await
                    .unwrap();
                demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
            });
            out.ptss.remove(0)
        };
        assert_eq!(demux(&without_tfdt), demux(&with_tfdt));
    }

    #[test]
    fn a_negative_trun_offset_moves_the_segment_with_the_samples() {
        // the fixture's most negative trun offset, in its track's 1/12800 timescale
        const LEAST_OFFSET_TICKS: u64 = 512;
        let file = include_bytes!("../tests/fixtures/h264_64x48_negative_cts_frag.mp4");
        let ports: Vec<Mp4Port> = forwardable_streams(file)
            .iter()
            .map(|s| Mp4Port {
                track_id: s.track_id,
                caps: s.caps.clone(),
            })
            .collect();
        let mut demux = Mp4DemuxN::new(ports);
        let mut out = PortCapture::new(1);
        block_on(async {
            demux
                .process(vframe(file.to_vec(), 0), &mut out)
                .await
                .unwrap();
            demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
        });
        let timescale = parse_all_tracks(file).unwrap()[0].timescale;
        let segment = out.segments[0].last().expect("the port's segment");
        assert_eq!(
            segment.start,
            g2g_core::time::ticks_to_ns(LEAST_OFFSET_TICKS, timescale)
        );
        assert_eq!(
            out.ptss[0].iter().min(),
            Some(&segment.start),
            "the first picture still opens the presentation"
        );
    }

    #[test]
    fn emits_fragments_progressively_before_eos() {
        let bytes = mux_av();
        let streams = forwardable_streams(&bytes);
        let ports: Vec<Mp4Port> = streams
            .iter()
            .map(|s| Mp4Port {
                track_id: s.track_id,
                caps: s.caps.clone(),
            })
            .collect();
        let mut demux = Mp4DemuxN::new(ports);
        let mut out = PortCapture::new(2);
        block_on(async {
            // Stream the whole file one byte per DataFrame, NO Eos.
            for b in &bytes {
                demux
                    .process(vframe(alloc::vec![*b], 0), &mut out)
                    .await
                    .unwrap();
            }
        });

        // All four samples (2 video + 2 audio) landed without ever sending Eos:
        // the fragments emitted as they completed, the progressive guarantee.
        assert_eq!(demux.emitted(), 4, "every fragment emitted before Eos");
        assert_eq!(out.frames[0].len(), 2, "both video AUs streamed");
        assert_eq!(out.frames[1].len(), 2, "both audio AUs streamed");
        assert!(
            starts_with_param_set(&out.frames[0][0], VideoCodec::H264),
            "the first video frame still opens with its parameter sets"
        );

        // A final Eos must not double-emit (the fragments were already drained).
        block_on(async { demux.process(PipelinePacket::Eos, &mut out).await.unwrap() });
        assert_eq!(
            demux.emitted(),
            4,
            "Eos after a fully-streamed fragmented file adds nothing"
        );
    }

    /// The audio port emits self-describing ADTS (the ASC wired in-band), so a
    /// real `AacParse` accepts the demuxed stream and recovers the concrete
    /// channel layout / sample rate from the headers, the proof that audio decodes.
    #[test]
    fn audio_port_emits_decodable_adts() {
        use crate::aacparse::AacParse;
        use g2g_core::AsyncElement;

        let bytes = mux_av();
        let streams = forwardable_streams(&bytes);
        let ports: Vec<Mp4Port> = streams
            .iter()
            .map(|s| Mp4Port {
                track_id: s.track_id,
                caps: s.caps.clone(),
            })
            .collect();
        let mut demux = Mp4DemuxN::new(ports);
        let mut out = PortCapture::new(2);
        block_on(async {
            demux.process(vframe(bytes, 0), &mut out).await.unwrap();
            demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
        });

        // Every audio frame opens with an ADTS syncword (0xFFF).
        for au in &out.frames[1] {
            assert!(
                au.len() >= 7 && au[0] == 0xFF && (au[1] & 0xF0) == 0xF0,
                "ADTS-framed AAC"
            );
        }

        // A real AAC parser recovers 48 kHz / stereo from the ADTS headers.
        #[derive(Default)]
        struct CapsCapture {
            last: Option<Caps>,
        }
        impl OutputSink for CapsCapture {
            fn poll_push(
                &mut self,
                _cx: &mut core::task::Context<'_>,
                packet_slot: &mut Option<PipelinePacket>,
            ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
                let packet = packet_slot.take().expect("poll_push without a packet");
                core::task::Poll::Ready({
                    if let PipelinePacket::CapsChanged(c) = packet {
                        self.last = Some(c);
                    }
                    Ok(PushOutcome::Accepted)
                })
            }
        }

        let recovered = block_on(async {
            let mut parser = AacParse::new();
            parser
                .configure_pipeline(&Caps::Audio {
                    format: AudioFormat::Aac,
                    channels: 0,
                    sample_rate: 0,
                    channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
                })
                .unwrap();
            let mut sink = CapsCapture::default();
            for au in &out.frames[1] {
                parser
                    .process(vframe(au.clone(), 0), &mut sink)
                    .await
                    .unwrap();
            }
            sink.last
        });
        assert_eq!(
            recovered,
            Some(Caps::Audio {
                format: AudioFormat::Aac,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED
            }),
            "AacParse recovers the real channel layout / sample rate from the wired-in ASC"
        );
    }

    /// A progressive MP4 carrying a `tx3g` 3GPP-timed-text subtitle track fans its
    /// cues out as a `Caps::Text { Utf8 }` port: each cue's UTF-8 payload (the
    /// 2-byte length prefix stripped) lands on the text port with the container's
    /// per-cue PTS. Proves subtitle-track extraction end to end. The text track is
    /// also kept out of `forwardable_streams` (no playbin text-branch auto-plug
    /// yet), so existing A/V auto-plug is unaffected.
    #[test]
    fn extracts_a_tx3g_subtitle_track() {
        use crate::fmp4::parse_all_tracks;
        use crate::mp4box::{full_box, mp4_box};
        use g2g_core::TextFormat;

        // --- box builders (same offsets the parser reads) -----------------
        let tkhd = |track_id: u32| {
            let mut c = alloc::vec![0u8; 80];
            c[8..12].copy_from_slice(&track_id.to_be_bytes());
            full_box(b"tkhd", 0, 0, &c)
        };
        let mdhd = |timescale: u32| {
            let mut c = alloc::vec![0u8; 16];
            c[8..12].copy_from_slice(&timescale.to_be_bytes());
            full_box(b"mdhd", 0, 0, &c)
        };
        let hdlr = |handler: &[u8; 4]| {
            let mut c = alloc::vec![0u8; 20];
            c[4..8].copy_from_slice(handler);
            full_box(b"hdlr", 0, 0, &c)
        };
        let stsd = |entry: &[u8]| {
            let mut p = 1u32.to_be_bytes().to_vec();
            p.extend_from_slice(entry);
            full_box(b"stsd", 0, 0, &p)
        };
        let stsz = |sizes: &[u32]| {
            let mut b = alloc::vec![0u8; 8]; // default_size 0, then count
            b[4..8].copy_from_slice(&(sizes.len() as u32).to_be_bytes());
            for s in sizes {
                b.extend_from_slice(&s.to_be_bytes());
            }
            full_box(b"stsz", 0, 0, &b)
        };
        let stts = |count: u32, delta: u32| {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&count.to_be_bytes());
            b.extend_from_slice(&delta.to_be_bytes());
            full_box(b"stts", 0, 0, &b)
        };
        let stsc = |spc: u32| {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&1u32.to_be_bytes()); // first_chunk = 1
            b.extend_from_slice(&spc.to_be_bytes()); // samples_per_chunk
            b.extend_from_slice(&1u32.to_be_bytes()); // sample_desc_index
            full_box(b"stsc", 0, 0, &b)
        };
        let stco = |offset: u32| {
            let mut b = 1u32.to_be_bytes().to_vec();
            b.extend_from_slice(&offset.to_be_bytes());
            full_box(b"stco", 0, 0, &b)
        };

        // A tx3g sample = 2-byte big-endian text length + that many UTF-8 bytes.
        let cue = |text: &str| {
            let mut s = (text.len() as u16).to_be_bytes().to_vec();
            s.extend_from_slice(text.as_bytes());
            s
        };
        let c0 = cue("Hello");
        let c1 = cue("World");
        let sizes = [c0.len() as u32, c1.len() as u32];

        // Minimal tx3g sample entry: the 8-byte SampleEntry header is all the
        // parser inspects (it only needs the `tx3g` box to be present).
        let tx3g = mp4_box(b"tx3g", &[0u8; 8]);

        // mdat first, so the chunk offset is the constant 8 (after the box header)
        // and the moov needs no placeholder rebuild.
        let mut mdat_body = c0.clone();
        mdat_body.extend_from_slice(&c1);
        let mdat = mp4_box(b"mdat", &mdat_body);

        // timescale 1000 (ms): cue 0 at t=0, cue 1 at t=1000 (1 s), each 1 s long.
        let stbl = [stsd(&tx3g), stsz(&sizes), stts(2, 1000), stsc(2), stco(8)].concat();
        let minf = mp4_box(b"minf", &mp4_box(b"stbl", &stbl));
        let mdia = mp4_box(b"mdia", &[mdhd(1000), hdlr(b"text"), minf].concat());
        let trak = mp4_box(b"trak", &[tkhd(1), mdia].concat());
        let moov = mp4_box(b"moov", &trak);

        let mut file = mdat;
        file.extend_from_slice(&moov);

        // --- parse: one Utf8 text track --------------------------------------
        let tracks = parse_all_tracks(&file).expect("text track parses");
        assert_eq!(tracks.len(), 1, "the subtitle track is discovered");
        assert!(
            matches!(
                tracks[0].kind,
                TrackKind::Text {
                    format: TextFormat::Utf8,
                    ..
                }
            ),
            "tx3g maps to Caps::Text {{ Utf8 }}"
        );

        // The playbin fan-out omits text (no text-branch auto-plug yet).
        assert!(
            forwardable_streams(&file).is_empty(),
            "text excluded from auto-plug"
        );

        // --- fan out: the cues land on the text port -------------------------
        let ports = alloc::vec![Mp4Port {
            track_id: 1,
            caps: real_caps(&tracks[0].kind)
        }];
        let mut demux = Mp4DemuxN::new(ports);
        let mut out = PortCapture::new(1);
        block_on(async {
            demux.process(vframe(file, 0), &mut out).await.unwrap();
            demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
        });

        assert_eq!(
            out.caps[0],
            Some(Caps::Text {
                format: TextFormat::Utf8
            })
        );
        assert_eq!(out.frames[0].len(), 2, "two cues");
        assert_eq!(
            out.frames[0][0], b"Hello",
            "tx3g length prefix stripped to the cue"
        );
        assert_eq!(out.frames[0][1], b"World");
        assert_eq!(
            out.ptss[0],
            alloc::vec![0, 1_000_000_000],
            "per-cue PTS from the container"
        );
    }

    /// An encrypted (cbcs) H.264 track fans out and decrypts: a hand-built `encv`
    /// fragment whose sample is AES-128-CBC encrypted under a known key + constant
    /// IV is routed through `Mp4DemuxN::with_cenc_key`, and the demuxed Annex-B must
    /// match the original clear access unit. Without the key the encrypted track
    /// fails loud. Proves the per-track cbcs path the multi-track demuxer adds.
    #[cfg(feature = "mp4-cenc")]
    #[test]
    fn encrypted_track_decrypts_with_the_cenc_key() {
        use crate::mp4box::{full_box, mp4_box};

        let key = [0x11u8; 16];
        let iv = [0x22u8; 16];
        let (crypt, skip) = (1u8, 9u8);

        // The clear AVCC sample: a 4-byte length prefix + a 12-byte IDR NAL, 16
        // bytes total so the whole sample is one cbcs block (no clear remainder).
        let nal: [u8; 12] = [0x65, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let mut clear = alloc::vec![0u8, 0, 0, 12];
        clear.extend_from_slice(&nal);
        assert_eq!(clear.len(), 16);
        let cipher = cbc_encrypt_block(&clear, &key, &iv);

        // --- box builders --------------------------------------------------
        let tkhd = |track_id: u32, w: u32, h: u32| {
            let mut c = alloc::vec![0u8; 80];
            c[8..12].copy_from_slice(&track_id.to_be_bytes());
            c[72..76].copy_from_slice(&(w << 16).to_be_bytes());
            c[76..80].copy_from_slice(&(h << 16).to_be_bytes());
            full_box(b"tkhd", 0, 0, &c)
        };
        let mdhd = |ts: u32| {
            let mut c = alloc::vec![0u8; 16];
            c[8..12].copy_from_slice(&ts.to_be_bytes());
            full_box(b"mdhd", 0, 0, &c)
        };
        let hdlr = |h: &[u8; 4]| {
            let mut c = alloc::vec![0u8; 20];
            c[4..8].copy_from_slice(h);
            full_box(b"hdlr", 0, 0, &c)
        };
        let avcc = {
            let sps: &[u8] = &[0x67, 0x42, 0x00, 0x1e];
            let pps: &[u8] = &[0x68, 0xce];
            let mut p = alloc::vec![0u8; 5];
            p.push(0xE1);
            p.extend_from_slice(&(sps.len() as u16).to_be_bytes());
            p.extend_from_slice(sps);
            p.push(1);
            p.extend_from_slice(&(pps.len() as u16).to_be_bytes());
            p.extend_from_slice(pps);
            mp4_box(b"avcC", &p)
        };
        // sinf: frma=avc1 + schm=cbcs + schi[tenc v1: pattern + constant IV].
        let tenc = {
            // [reserved, packed pattern, isProtected, per_sample_IV_size]
            let mut c = alloc::vec![0u8, (crypt << 4) | skip, 1, 0];
            c.extend_from_slice(&[0u8; 16]); // default_KID
            c.push(16); // default_constant_IV_size
            c.extend_from_slice(&iv); // constant IV
            full_box(b"tenc", 1, 0, &c)
        };
        let schm = {
            let mut c = Vec::new();
            c.extend_from_slice(b"cbcs"); // scheme_type (schm[4..8])
            c.extend_from_slice(&0u32.to_be_bytes()); // scheme_version
            full_box(b"schm", 0, 0, &c)
        };
        let sinf = mp4_box(
            b"sinf",
            &[mp4_box(b"frma", b"avc1"), schm, mp4_box(b"schi", &tenc)].concat(),
        );
        let encv = {
            let mut p = alloc::vec![0u8; 78];
            p.extend_from_slice(&avcc);
            p.extend_from_slice(&sinf);
            mp4_box(b"encv", &p)
        };
        let stsd = {
            let mut p = 1u32.to_be_bytes().to_vec();
            p.extend_from_slice(&encv);
            full_box(b"stsd", 0, 0, &p)
        };
        let trak = {
            let minf = mp4_box(b"minf", &mp4_box(b"stbl", &stsd));
            let mdia = mp4_box(b"mdia", &[mdhd(90_000), hdlr(b"vide"), minf].concat());
            mp4_box(b"trak", &[tkhd(1, 320, 240), mdia].concat())
        };
        // a fragmented file declares its fragments with an mvex, which ffmpeg needs too
        let trex = {
            let mut c = 1u32.to_be_bytes().to_vec(); // track_ID
            c.extend_from_slice(&1u32.to_be_bytes()); // default_sample_description_index
            c.extend_from_slice(&[0u8; 12]); // default duration, size, flags
            full_box(b"trex", 0, 0, &c)
        };
        let moov = mp4_box(b"moov", &[trak, mp4_box(b"mvex", &trex)].concat());

        // moof: tfhd(track 1) + tfdt(0) + trun(1 sample) + senc(1 sample, whole-AU).
        let tfhd = full_box(b"tfhd", 0, 0, &1u32.to_be_bytes());
        let tfdt = full_box(b"tfdt", 1, 0, &0u64.to_be_bytes());
        let trun = {
            let mut p = 1u32.to_be_bytes().to_vec(); // sample count
            p.extend_from_slice(&3000u32.to_be_bytes()); // duration
            p.extend_from_slice(&(cipher.len() as u32).to_be_bytes()); // size
            full_box(b"trun", 0, 0x000300, &p)
        };
        // senc with a subsample map (flags 0x2): one sample, one subsample with no
        // clear bytes so the whole 16-byte AU is the protected range.
        let senc = {
            let mut c = 1u32.to_be_bytes().to_vec(); // sample count
            c.extend_from_slice(&1u16.to_be_bytes()); // subsample count
            c.extend_from_slice(&0u16.to_be_bytes()); // clear bytes
            c.extend_from_slice(&(clear.len() as u32).to_be_bytes()); // protected bytes
            full_box(b"senc", 0, 0x2, &c)
        };
        let moof = mp4_box(
            b"moof",
            &mp4_box(b"traf", &[tfhd, tfdt, trun, senc].concat()),
        );

        let mut file = Vec::new();
        file.extend_from_slice(&moov);
        file.extend_from_slice(&moof);
        file.extend_from_slice(&mp4_box(b"mdat", &cipher));

        // forwardable_streams discovers the (encrypted) video track.
        let streams = forwardable_streams(&file);
        assert_eq!(streams.len(), 1, "the encrypted video track is discovered");
        let ports: Vec<Mp4Port> = streams
            .iter()
            .map(|s| Mp4Port {
                track_id: s.track_id,
                caps: s.caps.clone(),
            })
            .collect();

        // With the key the sample decrypts back to the original Annex-B.
        let mut demux = Mp4DemuxN::new(ports.clone()).with_cenc_key(key);
        let mut out = PortCapture::new(1);
        block_on(async {
            demux
                .process(vframe(file.clone(), 0), &mut out)
                .await
                .unwrap();
            demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
        });
        assert_eq!(out.frames[0].len(), 1, "one video access unit");
        let frame = &out.frames[0][0];
        // The decrypted IDR rides at the tail (the parameter sets are prepended);
        // its bytes matching the clear NAL is the proof decryption succeeded.
        let mut idr = alloc::vec![0u8, 0, 0, 1];
        idr.extend_from_slice(&nal);
        assert!(frame.ends_with(&idr), "decrypted to the clear Annex-B IDR");
        assert!(
            starts_with_param_set(frame, VideoCodec::H264),
            "param sets prepended"
        );

        // Without a key, the encrypted track fails loud rather than emitting garbage.
        let mut keyless = Mp4DemuxN::new(ports);
        let mut out2 = PortCapture::new(1);
        let result = block_on(async {
            keyless.process(vframe(file, 0), &mut out2).await?;
            keyless.process(PipelinePacket::Eos, &mut out2).await
        });
        assert!(
            result.is_err(),
            "an encrypted track without a key fails loud"
        );
    }

    /// AES-128-CBC encrypt one 16-byte block (the fixture side of the cbcs
    /// decrypt), so the test data round-trips through the demuxer's decryptor.
    #[cfg(feature = "mp4-cenc")]
    fn cbc_encrypt_block(clear: &[u8], key: &[u8; 16], iv: &[u8; 16]) -> Vec<u8> {
        use aes::cipher::{block_padding::NoPadding, BlockEncryptMut, KeyIvInit};
        type Enc = cbc::Encryptor<aes::Aes128>;
        let mut buf = clear.to_vec();
        let len = buf.len();
        let ct = Enc::new(&(*key).into(), &(*iv).into())
            .encrypt_padded_mut::<NoPadding>(&mut buf, len)
            .expect("block-aligned");
        ct.to_vec()
    }
}
