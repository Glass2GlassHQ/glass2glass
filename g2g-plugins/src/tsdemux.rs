// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! MPEG-TS demuxers: `Caps::ByteStream{MpegTs}` in, selected
//! elementary streams out. H.264 / H.265 video leave as `Caps::CompressedVideo`
//! (Annex-B); AAC audio leaves as `Caps::Audio` (ADTS).
//!
//! Wraps the pure [`crate::mpegts::TsDemuxer`] parser. Incoming byte frames are
//! resynchronized to 188-byte TS packets and fed to the demuxer; the reassembled
//! PES access units of the selected streams ([`TsStream`]) are forwarded with
//! their PTS, ready for the matching parser. CPU, `no_std` baseline.
//!
//! ```text
//! filesrc(location=x.ts, caps=ByteStream{MpegTs}) ! tsdemux ! h264parse ! <decoder> ! <sink>
//! tsdemux stream=aac ! aacparse ! <audio>
//! ```
//!
//! [`TsDemuxN`] routes one selected stream to each of its output ports, and
//! [`TsDemux`] is a one-port `TsDemuxN` run as a single-output element. The
//! parser reassembles every stream the PMT names, and the [`TsStream`] selection
//! picks which to emit, so a second `tsdemux` selecting another stream demuxes
//! the rest of the multiplex. The choice is by codec, not a runtime-discovered
//! "first video", because the output caps are fixed at negotiation before any
//! packet is parsed. Scope: the first stream of the selected codec within
//! the active PAT program (`program-number`, default the first program).

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::Target;
use g2g_core::runtime::{ElementSeekRoute, SeekController, StreamSelectController};
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, AudioFormat, BusHandle, BusMessage, ByteStreamEncoding,
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError,
    LatencyReport, MultiOutputElement, MultiOutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, Rate, Segment, St2038Alignment, Stream,
    StreamType, SubPictureFormat, Tag, TagList, TagScope, VideoCodec,
};

use crate::demuxseek::{decoder_preroll_ns, Admitted, DemuxSeek, SeekUnit, TailRead};
use crate::demuxstreams::{confirm_selection, map_ports, post_collection, take_selection};
use crate::mpegts::{
    latest_pts_90khz, ticks_90khz_to_ns, unwrap_metadata_au_cells, EitSlot, EsUnit, TsDemuxer,
    TsPacketSplitter, STREAM_TYPE_AAC, STREAM_TYPE_AAC_LATM, STREAM_TYPE_AC3, STREAM_TYPE_DTS,
    STREAM_TYPE_EAC3, STREAM_TYPE_H264, STREAM_TYPE_H265, STREAM_TYPE_H266, STREAM_TYPE_JPEG_XS,
    STREAM_TYPE_METADATA_PES, STREAM_TYPE_MPEG1_AUDIO, STREAM_TYPE_MPEG1_VIDEO,
    STREAM_TYPE_MPEG2_AUDIO, STREAM_TYPE_MPEG2_VIDEO, STREAM_TYPE_MPEG4P2, STREAM_TYPE_MPEGH_MHAS,
    STREAM_TYPE_PRIVATE_PES, STREAM_TYPE_SCTE35, TAG_KEY_EVENT_DURATION, TAG_KEY_EVENT_NAME,
    TAG_KEY_EVENT_START, TAG_KEY_EVENT_TEXT, TAG_KEY_NEXT_EVENT_DURATION, TAG_KEY_NEXT_EVENT_NAME,
    TAG_KEY_NEXT_EVENT_START, TAG_KEY_NEXT_EVENT_TEXT, TAG_KEY_SCHEDULE_EVENT_DURATION,
    TAG_KEY_SCHEDULE_EVENT_ID, TAG_KEY_SCHEDULE_EVENT_NAME, TAG_KEY_SCHEDULE_EVENT_START,
    TAG_KEY_SCHEDULE_EVENT_TEXT, TAG_KEY_SERVICE_PROVIDER,
};
use crate::oneport::OnePortElement;
use crate::openingunits::{OpeningUnits, UnitPlace};
use crate::outputselector::push_to_every_port;
#[cfg(feature = "sample-aes")]
use crate::sampleaes::{SampleAesCodec, SampleAesKeys};
use crate::silenttext::SilentTextPorts;
use crate::streamtags::{tags_packet, HeldTags};
use crate::typefind::{elementary_video_caps, sized_by_sps};
use crate::video_pts_synth::LeadingUnits;

const LOG_CATEGORY: &str = "tsdemux";

/// The published stream id of an elementary stream: the id it takes in the
/// `StreamCollection`, and the id its per-stream tags post on.
fn stream_id(pid: u16) -> alloc::string::String {
    alloc::format!("mpegts-pid-{pid}")
}

/// Posts a transport stream's tags on the bus once each: each SDT service's
/// text as a [`BusMessage::Tag`] scoped to its program (the service name as
/// [`Tag::Title`], the provider as a [`Tag::Other`] under ffprobe's
/// `service_provider` key), and each PMT stream's ISO 639 language as a
/// [`BusMessage::StreamTag`] on that stream's collection id. The MPEG-TS sibling of
/// the Matroska `MetadataPoster`.
///
/// The SDT describes the whole multiplex, so every service it names posts under its
/// own `program_number`, not only the one this element routes: an
/// application learns what the transport stream carries from one demuxer. TS
/// carries nothing else, the SDT and the language descriptor being its only
/// standard tag slots. State survives a seek's parser reset, so re-reading the
/// tables of the same stream does not re-post.
#[derive(Debug, Default)]
struct TagPoster {
    service_posted: bool,
    languages_posted: bool,
    /// The parser's EIT generation this poster last posted at. Unlike the
    /// SDT and the language descriptors, present/following events change during
    /// the stream, so they re-post whenever a new table version arrives and never
    /// on a table that only repeats itself.
    eit_generation_posted: u64,
}

fn service_tags(service: &crate::mpegts::ServiceInfo) -> TagList {
    let mut list = TagList::new();
    if !service.name.is_empty() {
        list.push(Tag::Title(service.name.clone()));
    }
    if !service.provider.is_empty() {
        list.push(Tag::Other {
            key: TAG_KEY_SERVICE_PROVIDER.into(),
            value: service.provider.clone(),
        });
    }
    list
}

impl TagPoster {
    /// Post whatever the demuxer has parsed since the last call; a no-op until the
    /// SDT / PMT parse, and once each thereafter. Takes the demuxer by `&mut`
    /// because the EIT schedule events are drained rather than kept.
    fn post(&mut self, demux: &mut TsDemuxer, bus: Option<&BusHandle>) {
        if !self.service_posted {
            for (program, service) in demux.services() {
                let list = service_tags(service);
                if !list.is_empty() {
                    self.service_posted = true;
                    if let Some(bus) = bus {
                        bus.try_post(BusMessage::Tag {
                            tags: list,
                            program: Some(program),
                        });
                    }
                }
            }
        }
        self.post_events(demux, bus);
        if self.languages_posted || demux.streams().is_empty() {
            return;
        }
        self.languages_posted = true;
        for es in demux.streams() {
            let Some(code) = es.language_code() else {
                continue;
            };
            let tags: TagList = [Tag::Language(code.into())].into_iter().collect();
            if let Some(bus) = bus {
                bus.try_post(BusMessage::StreamTag {
                    stream_id: stream_id(es.pid),
                    tags,
                });
            }
        }
    }

    /// Post each service's EIT present/following text, start time and duration as
    /// a [`BusMessage::Tag`] scoped to its program, the way the SDT
    /// service name posts: a `service_id` is a `program_number`, so the two
    /// describe the same program. The event on air and the one after it share one
    /// tag list per service, under their own keys, since [`Tag::Title`] there is
    /// already the service name.
    ///
    /// A schedule table names days of events rather than those two, so each of its
    /// events posts as a message of its own: one tag list holds one event's
    /// fields, which is what lets a consumer tell whose start time is whose.
    fn post_events(&mut self, demux: &mut TsDemuxer, bus: Option<&BusHandle>) {
        for event in demux.take_eit_schedule() {
            let mut list = TagList::new();
            list.push(Tag::Number {
                key: TAG_KEY_SCHEDULE_EVENT_ID.into(),
                value: event.event_id.into(),
            });
            if !event.name.is_empty() {
                list.push(Tag::Other {
                    key: TAG_KEY_SCHEDULE_EVENT_NAME.into(),
                    value: event.name,
                });
            }
            if !event.text.is_empty() {
                list.push(Tag::Other {
                    key: TAG_KEY_SCHEDULE_EVENT_TEXT.into(),
                    value: event.text,
                });
            }
            push_event_timing(
                &mut list,
                TAG_KEY_SCHEDULE_EVENT_START,
                TAG_KEY_SCHEDULE_EVENT_DURATION,
                event.start_unix_secs,
                event.duration_secs,
            );
            if let Some(bus) = bus {
                bus.try_post(BusMessage::Tag {
                    tags: list,
                    program: Some(event.service_id),
                });
            }
        }

        let generation = demux.eit_generation();
        if generation == self.eit_generation_posted {
            return;
        }
        self.eit_generation_posted = generation;
        let mut posted: Vec<u16> = Vec::new();
        for service in demux.eit_events().iter().map(|e| e.service_id) {
            if posted.contains(&service) {
                continue;
            }
            posted.push(service);
            let mut list = TagList::new();
            for event in demux
                .eit_events()
                .iter()
                .filter(|e| e.service_id == service)
            {
                let keys = if event.slot == EitSlot::Following {
                    [
                        TAG_KEY_NEXT_EVENT_NAME,
                        TAG_KEY_NEXT_EVENT_TEXT,
                        TAG_KEY_NEXT_EVENT_START,
                        TAG_KEY_NEXT_EVENT_DURATION,
                    ]
                } else {
                    [
                        TAG_KEY_EVENT_NAME,
                        TAG_KEY_EVENT_TEXT,
                        TAG_KEY_EVENT_START,
                        TAG_KEY_EVENT_DURATION,
                    ]
                };
                if !event.name.is_empty() {
                    list.push(Tag::Other {
                        key: keys[0].into(),
                        value: event.name.clone(),
                    });
                }
                if !event.text.is_empty() {
                    list.push(Tag::Other {
                        key: keys[1].into(),
                        value: event.text.clone(),
                    });
                }
                push_event_timing(
                    &mut list,
                    keys[2],
                    keys[3],
                    event.start_unix_secs,
                    event.duration_secs,
                );
            }
            if list.is_empty() {
                continue;
            }
            if let Some(bus) = bus {
                bus.try_post(BusMessage::Tag {
                    tags: list,
                    program: Some(service),
                });
            }
        }
    }
}

/// Append an EIT event's start time (Unix seconds, UTC) and duration (seconds) to
/// a tag list. A stream that declared either field undefined or encoded it
/// invalidly posts no tag for it, rather than a zero a consumer would read as a
/// real time.
fn push_event_timing(
    list: &mut TagList,
    start_key: &str,
    duration_key: &str,
    start_unix_secs: Option<u64>,
    duration_secs: u32,
) {
    if let Some(start) = start_unix_secs {
        list.push(Tag::Number {
            key: start_key.into(),
            value: start,
        });
    }
    if duration_secs != 0 {
        list.push(Tag::Number {
            key: duration_key.into(),
            value: duration_secs.into(),
        });
    }
}

// the pts tsdemux stamps on the earliest presented unit of this stretch of stream
#[cfg(any(feature = "hls", feature = "dash"))]
pub(crate) fn earliest_pts_ns(ts: &[u8]) -> Option<u64> {
    demux_segment(ts)
        .take_units()
        .into_iter()
        .filter_map(|unit| unit.pts_90khz)
        .min()
        .map(ticks_90khz_to_ns)
}

#[cfg(any(feature = "hls", feature = "dash"))]
pub(crate) fn demux_segment(ts: &[u8]) -> TsDemuxer {
    let mut demuxer = TsDemuxer::new();
    let mut packets = TsPacketSplitter::new();
    packets.push(ts, &mut demuxer);
    packets.finish(&mut demuxer);
    demuxer.flush();
    demuxer
}

/// The bytes to forward for one access unit: a metadata-in-PES (0x15) payload
/// has its ISO 13818-1 AU cells unwrapped when it carries them (a spec-strict
/// synchronous KLV writer), and is forwarded unchanged otherwise. Every other
/// stream type passes through.
fn unwrap_sync_klv(stream_type: u8, data: Vec<u8>) -> Vec<u8> {
    if stream_type != STREAM_TYPE_METADATA_PES {
        return data;
    }
    unwrap_metadata_au_cells(&data).unwrap_or(data)
}

/// Which elementary stream a [`TsDemuxN`] port forwards. A TS multiplex
/// carries several (video + audio); a port emits exactly one, chosen here. The
/// choice is by codec because the output caps are fixed at negotiation, before
/// any packet is parsed: H.264 and H.265 are distinct downstream decoders, not a
/// geometry refinement of one another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TsStream {
    /// The first H.264 (AVC) video elementary stream. The default.
    #[default]
    H264,
    /// The first H.265 (HEVC) video elementary stream.
    H265,
    H266,
    /// The first MPEG-4 Part 2 (Visual) video elementary stream.
    Mpeg4Part2,
    /// The first AV1 video elementary stream: a private PES (0x06)
    /// carrying an AV1 registration descriptor. Each PES payload is one temporal
    /// unit in the low-overhead OBU format, which `av1parse` and the AV1 decoders
    /// read as-is.
    Av1,
    /// The first MPEG-1 / MPEG-2 video elementary stream (stream_type 0x01 /
    /// 0x02). The broadcast and DVD video codec; access units are forwarded as
    /// the PES payload carries them (start-code framed, no parse element).
    Mpeg2,
    /// The first AAC audio elementary stream: ADTS (stream_type 0x0F), or
    /// LOAS/LATM (0x11, or 0x0F where a broadcaster mislabels it), whose frames
    /// go out as the PES carries them for `aacparse` to read.
    Aac,
    /// The first MPEG-1/2 Audio (Layer II, `mp2`) elementary stream (stream_type
    /// 0x03 / 0x04).
    Mp2,
    /// The first Opus audio elementary stream (private PES 0x06 with an 'Opus'
    /// registration descriptor); the control-header framing is unwrapped to raw
    /// Opus packets before forwarding.
    Opus,
    /// The first AC-3 audio elementary stream: ATSC `stream_type` 0x81, or a DVB
    /// private PES (0x06) carrying an AC-3 descriptor. Self-syncing frames are
    /// forwarded raw.
    Ac3,
    /// The first KLV metadata elementary stream (STANAG 4609 / MISB ST 1402):
    /// a private PES (0x06) carrying a 'KLVA' registration descriptor
    /// (asynchronous KLV), or a metadata-in-PES (0x15) stream (synchronous KLV).
    /// Each PES payload (one or more SMPTE ST 336 KLV packets) is forwarded raw
    /// as one `Caps::Klv` frame.
    Klv,
    /// The first DVB subtitle elementary stream (ETSI EN 300 743): a private PES
    /// (0x06) carrying a `subtitling_descriptor` (tag 0x59). Each PES payload is
    /// one display set, forwarded with its PES data-field header intact, and the
    /// descriptor's composition / ancillary page ids go out in band ahead of the
    /// first one so the decoder knows which page to compose.
    DvbSub,
    /// The first EBU teletext elementary stream (ETSI EN 300 472): a private PES
    /// (0x06) carrying a `teletext_descriptor` (tag 0x56 / 0x46). Each PES
    /// payload is a run of teletext lines, forwarded whole, and the descriptor's
    /// page selection goes out in band ahead of the first one so the decoder
    /// knows which page to assemble.
    Teletext,
    // a private PES (0x06) with a 'VANC' registration, each PES payload SMPTE ST 2038 ANC packets
    St2038,
    // the first JPEG XS (0x32) video stream, whose JXS_video_descriptor gives the caps
    JpegXs,
    // the first metadata-in-PES (0x15) stream its descriptors name 'ID3 ', each PES payload one ID3v2 tag
    Id3,
    // the first MPEG-H 3D Audio main stream (0x2D), its PES payloads MHAS packets the decoder frames
    Mpegh,
    // the first E-AC-3 stream, ATSC 0x87 or a DVB private PES (0x06) with an enhanced_AC-3_descriptor
    Eac3,
    // the first AC-4 stream, a private PES (0x06) its descriptors mark, sync frames as the PES has them
    Ac4,
    // the first DTS stream: 0x8A, 0x82, Blu-ray DTS-HD, or a private PES (0x06) its descriptors mark
    Dts,
}

/// Demuxes an MPEG-TS byte stream into one selected elementary stream.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::tsdemux::{TsDemux, TsStream};
///
/// let element = TsDemux::new()
///     .with_stream(TsStream::Aac)
///     .with_program_number(Some(1));
/// ```
pub type TsDemux = OnePortElement<TsDemuxN>;

impl Default for TsDemux {
    fn default() -> Self {
        Self::new()
    }
}

impl SeekUnit for EsUnit {
    fn duration_ns(&self) -> u64 {
        0
    }
}

const DEFAULT_STREAM: TsStream = TsStream::H264;

impl TsDemux {
    pub fn new() -> Self {
        Self::wrap(TsDemuxN::new(Vec::from([DEFAULT_STREAM])), "TsDemux")
    }

    /// Select which elementary stream to forward (default [`TsStream::H264`]).
    pub fn with_stream(self, stream: TsStream) -> Self {
        self.map(|mut demux| {
            demux.ports[0] = stream;
            demux
        })
    }

    /// Select which PAT program to demux by `program_number` (`None` = the first
    /// program in PAT order, the default). Matches GStreamer `tsdemux`'s
    /// `program-number` (its `-1` is this `None`).
    pub fn with_program_number(self, n: Option<u16>) -> Self {
        self.map(|demux| demux.with_program_number(n))
    }

    /// See [`TsDemuxN::with_sample_aes_key_handle`].
    #[cfg(feature = "hls")]
    pub fn with_sample_aes_key_handle(self, handle: crate::cenc::CencKeyHandle) -> Self {
        self.map(|demux| demux.with_sample_aes_key_handle(handle))
    }

    /// Attach the pipeline bus so the program's `StreamCollection` is
    /// announced once the PMT is parsed, and its SDT service text / per-stream
    /// languages post as tags, the MPEG-TS sibling of
    /// [`MkvDemux::with_bus`](crate::mkvdemux::MkvDemux::with_bus).
    pub fn with_bus(self, bus: BusHandle) -> Self {
        self.map(|demux| demux.with_bus(bus))
    }

    /// Make the demuxer seekable: `app` carries app time seeks; `upstream`
    /// is the byte source's (`FileSrc`) byte-seek controller.
    /// On a time seek the demuxer rewinds the source and re-syncs from the
    /// keyframe at/before the target.
    pub fn with_seek(mut self, app: SeekController, upstream: SeekController) -> Self {
        AsyncElement::set_seek(&mut self, app, upstream);
        self
    }
}

/// The input a TS demuxer accepts: an MPEG-TS byte stream.
fn input_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::MpegTs,
    }
}

/// The output caps for the selected elementary stream. Video geometry is
/// unknown until the bitstream parser reads the SPS, so H.264 / H.265
/// advertise a fixatable placeholder `Range` (`Dim::Any` would fail Phase-2
/// fixate) refined downstream via `CapsChanged`, the pattern `RtspSrc` uses
/// for async-discovered dims. AAC has no open `Caps` field, so it advertises
/// the sentinel channels/rate 0 that `aacparse` accepts pre-header and
/// refines from the ADTS header.
// gst tsdemux labels an ST 2038 PES alignment=line
fn st2038_caps() -> Caps {
    Caps::St2038 {
        alignment: St2038Alignment::Line,
        framerate: Rate::Any,
    }
}

fn output_caps(stream: TsStream) -> Caps {
    match stream {
        TsStream::H264 => elementary_video_caps(VideoCodec::H264),
        TsStream::H265 => elementary_video_caps(VideoCodec::H265),
        TsStream::H266 => elementary_video_caps(VideoCodec::H266),
        TsStream::Mpeg4Part2 => elementary_video_caps(VideoCodec::Mpeg4Part2),
        TsStream::Av1 => elementary_video_caps(VideoCodec::Av1),
        TsStream::Mpeg2 => elementary_video_caps(VideoCodec::Mpeg2),
        TsStream::Aac => compressed_audio(AudioFormat::Aac),
        TsStream::Mp2 => compressed_audio(AudioFormat::Mp2),
        TsStream::Opus => compressed_audio(AudioFormat::Opus),
        TsStream::Ac3 => compressed_audio(AudioFormat::Ac3),
        TsStream::Eac3 => compressed_audio(AudioFormat::Eac3),
        TsStream::Ac4 => compressed_audio(AudioFormat::Ac4),
        TsStream::Dts => compressed_audio(AudioFormat::Dts),
        TsStream::Mpegh => compressed_audio(AudioFormat::MpeghMhas),
        TsStream::Klv => Caps::Klv,
        TsStream::St2038 => st2038_caps(),
        TsStream::JpegXs => elementary_video_caps(VideoCodec::JpegXs),
        TsStream::Id3 => Caps::Id3,
        TsStream::Teletext => Caps::Text {
            format: g2g_core::TextFormat::Teletext,
        },
        TsStream::DvbSub => Caps::SubPicture {
            format: SubPictureFormat::DvbSub,
        },
    }
}

fn compressed_audio(format: AudioFormat) -> Caps {
    Caps::Audio {
        format,
        channels: 0,
        sample_rate: 0,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

/// The canonical PMT `stream_type` for a selection (the first, for Mp2 which
/// spans 0x03 / 0x04). Prefer [`accepts_stream_type`]
/// for routing; this is the representative value the PMT round-trip test uses.
fn selected_stream_type(stream: TsStream) -> u8 {
    match stream {
        TsStream::H264 => STREAM_TYPE_H264,
        TsStream::H265 => STREAM_TYPE_H265,
        TsStream::H266 => STREAM_TYPE_H266,
        TsStream::Mpeg4Part2 => STREAM_TYPE_MPEG4P2,
        TsStream::Av1 => STREAM_TYPE_PRIVATE_PES,
        TsStream::Mpeg2 => STREAM_TYPE_MPEG2_VIDEO,
        TsStream::Aac => STREAM_TYPE_AAC,
        TsStream::Mp2 => STREAM_TYPE_MPEG1_AUDIO,
        TsStream::Opus => STREAM_TYPE_PRIVATE_PES,
        TsStream::Ac3 => STREAM_TYPE_AC3,
        TsStream::Eac3 => STREAM_TYPE_EAC3,
        TsStream::Ac4 => STREAM_TYPE_PRIVATE_PES,
        TsStream::Dts => STREAM_TYPE_DTS,
        TsStream::Klv => STREAM_TYPE_PRIVATE_PES,
        TsStream::DvbSub => STREAM_TYPE_PRIVATE_PES,
        TsStream::Teletext => STREAM_TYPE_PRIVATE_PES,
        TsStream::St2038 => STREAM_TYPE_PRIVATE_PES,
        TsStream::JpegXs => STREAM_TYPE_JPEG_XS,
        TsStream::Id3 => STREAM_TYPE_METADATA_PES,
        TsStream::Mpegh => STREAM_TYPE_MPEGH_MHAS,
    }
}

/// Whether a selection carries a PMT `stream_type`. Mp2 accepts both MPEG-1
/// (0x03) and MPEG-2 (0x04) audio; Opus accepts the private PES 0x06 (the
/// 'Opus' registration is checked separately, at PMT parse); Klv accepts the
/// private PES 0x06 (the 'KLVA' registration likewise) and metadata-in-PES
/// 0x15; Av1 accepts the private PES 0x06 (its registration likewise); Ac3
/// accepts ATSC 0x81 and the DVB private PES 0x06 (its AC-3 descriptor likewise);
/// Aac accepts ADTS 0x0F and LOAS/LATM 0x11.
fn accepts_stream_type(stream: TsStream, stream_type: u8) -> bool {
    match stream {
        TsStream::Aac => stream_type == STREAM_TYPE_AAC || stream_type == STREAM_TYPE_AAC_LATM,
        TsStream::Mp2 => {
            stream_type == STREAM_TYPE_MPEG1_AUDIO || stream_type == STREAM_TYPE_MPEG2_AUDIO
        }
        TsStream::Ac3 => stream_type == STREAM_TYPE_AC3 || stream_type == STREAM_TYPE_PRIVATE_PES,
        TsStream::Klv => {
            stream_type == STREAM_TYPE_PRIVATE_PES || stream_type == STREAM_TYPE_METADATA_PES
        }
        TsStream::Mpeg2 => {
            stream_type == STREAM_TYPE_MPEG1_VIDEO || stream_type == STREAM_TYPE_MPEG2_VIDEO
        }
        TsStream::H265 => stream_type == STREAM_TYPE_H265 || stream_type == STREAM_TYPE_PRIVATE_PES,
        other => selected_stream_type(other) == stream_type,
    }
}

/// Map one PMT elementary stream to a [`Stream`] for the collection: its kind
/// (video / audio) and the media-type [`Caps`] it carries (geometry is
/// unknown from the PMT, so `Any`, refined later by `CapsChanged`). `None` for
/// a `stream_type` g2g does not forward.
fn es_to_stream(es: &crate::mpegts::ElementaryStream) -> Option<Stream> {
    let caps = match output_caps(es_to_ts_stream(es)?) {
        Caps::CompressedVideo { codec, .. } => Caps::CompressedVideo {
            codec,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        },
        caps => caps,
    };
    Some(Stream::new(stream_id(es.pid), StreamType::of(&caps), caps))
}

// an audio frame is always a seek resync point, a video AU only when it carries an IDR or IRAP
fn is_keyframe(stream: TsStream, au: &[u8]) -> bool {
    match stream {
        TsStream::H264 => crate::annexb::au_is_keyframe(VideoCodec::H264, au),
        TsStream::H265 => crate::annexb::au_is_keyframe(VideoCodec::H265, au),
        TsStream::H266 => crate::annexb::au_is_keyframe(VideoCodec::H266, au),
        TsStream::Mpeg4Part2 => crate::annexb::au_is_keyframe(VideoCodec::Mpeg4Part2, au),
        TsStream::Mpeg2 => crate::annexb::au_is_keyframe(VideoCodec::Mpeg2, au),
        // AV1 is OBU-framed, not Annex-B: its resume points read from the
        // frame header instead.
        TsStream::Av1 => crate::av1parse::av1_keyframe(au),
        TsStream::Aac
        | TsStream::Mp2
        | TsStream::Opus
        | TsStream::Ac3
        | TsStream::Eac3
        | TsStream::Ac4
        | TsStream::Dts
        | TsStream::Mpegh
        | TsStream::Klv
        | TsStream::DvbSub
        | TsStream::Teletext
        | TsStream::St2038
        | TsStream::JpegXs
        | TsStream::Id3 => true,
    }
}

fn no_pinned_stream(pid: u16, stream: TsStream) -> G2gError {
    g2g_error!(
        Target::category(LOG_CATEGORY),
        "pid={pid} carries no {} stream",
        ts_stream_to_str(stream)
    );
    G2gError::CapsMismatch
}

const PROGRAM_NUMBER_PROP: PropertySpec = PropertySpec::new(
    "program-number",
    PropKind::Int,
    "PAT program to demux (-1 = the first program)",
);

/// A one-port `TsDemuxN`'s settable properties.
static ONE_PORT_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "stream",
        PropKind::Str,
        "elementary stream to emit: h264 | h265 | h266 | av1 | mpeg2 | mpeg4part2 | aac | mp2 (or mp3) | opus | ac3 | eac3 | ac4 | dts | klv | dvbsub | teletext | st2038 | jpegxs | id3 | mpegh",
    ),
    PROGRAM_NUMBER_PROP,
    PropertySpec::new(
        "pid",
        PropKind::Uint,
        "PID of the elementary stream to emit among those carrying `stream` (0 = the first of them, never a Dolby Vision enhancement layer)",
    ),
    #[cfg(feature = "sample-aes")]
    SampleAesKeys::KEY_SPEC,
    #[cfg(feature = "sample-aes")]
    SampleAesKeys::IV_SPEC,
];

/// `TsDemuxN`'s settable properties with several ports.
static MULTI_PORT_PROPS: &[PropertySpec] = &[
    PROGRAM_NUMBER_PROP,
    #[cfg(feature = "sample-aes")]
    SampleAesKeys::KEY_SPEC,
    #[cfg(feature = "sample-aes")]
    SampleAesKeys::IV_SPEC,
];

/// Map the `program-number` property (`-1` = first program) to the demuxer's
/// selection.
fn program_number_to_int(n: Option<u16>) -> i64 {
    n.map_or(-1, i64::from)
}

/// Parse the `program-number` property: `-1` is "first program" (`None`), any
/// other non-negative value in `u16` range is that program; other negatives (and
/// out-of-range values) are rejected.
fn program_number_from_int(v: i64) -> Result<Option<u16>, PropError> {
    match v {
        -1 => Ok(None),
        0..=0xFFFF => Ok(Some(v as u16)),
        _ => Err(PropError::Value),
    }
}

/// Parse a `stream` property string to a [`TsStream`].
fn ts_stream_from_str(s: &str) -> Option<TsStream> {
    match s {
        "h264" => Some(TsStream::H264),
        "h265" => Some(TsStream::H265),
        "h266" => Some(TsStream::H266),
        "mpeg4part2" => Some(TsStream::Mpeg4Part2),
        "av1" => Some(TsStream::Av1),
        "mpeg2" => Some(TsStream::Mpeg2),
        "aac" => Some(TsStream::Aac),
        // one PMT stream type carries every MPEG audio layer
        "mp2" | "mp3" => Some(TsStream::Mp2),
        "opus" => Some(TsStream::Opus),
        "ac3" => Some(TsStream::Ac3),
        "eac3" => Some(TsStream::Eac3),
        "ac4" => Some(TsStream::Ac4),
        "dts" => Some(TsStream::Dts),
        "mpegh" => Some(TsStream::Mpegh),
        "klv" => Some(TsStream::Klv),
        "dvbsub" => Some(TsStream::DvbSub),
        "teletext" => Some(TsStream::Teletext),
        "st2038" => Some(TsStream::St2038),
        "jpegxs" => Some(TsStream::JpegXs),
        "id3" => Some(TsStream::Id3),
        _ => None,
    }
}

#[cfg(feature = "std")]
const TS_STREAMS: [TsStream; 20] = [
    TsStream::H264,
    TsStream::H265,
    TsStream::H266,
    TsStream::Mpeg4Part2,
    TsStream::Av1,
    TsStream::Mpeg2,
    TsStream::Aac,
    TsStream::Mp2,
    TsStream::Opus,
    TsStream::Ac3,
    TsStream::Eac3,
    TsStream::Ac4,
    TsStream::Dts,
    TsStream::Klv,
    TsStream::DvbSub,
    TsStream::Teletext,
    TsStream::St2038,
    TsStream::JpegXs,
    TsStream::Id3,
    TsStream::Mpegh,
];

#[cfg(feature = "std")]
pub(crate) fn stream_carrying(
    accepted: Option<&CapsSet>,
    pad: g2g_core::runtime::PadKind,
) -> Option<TsStream> {
    let streams = TS_STREAMS.map(|stream| (stream, output_caps(stream)));
    crate::demuxstream::stream_for_pad(streams, accepted, pad)
}

#[cfg(feature = "std")]
pub(crate) fn stream_for_consumer(accepted: &CapsSet) -> Option<alloc::string::String> {
    crate::demuxstream::stream_for_consumer(
        &CapsSet::one(output_caps(DEFAULT_STREAM)),
        TS_STREAMS.map(|stream| (stream, output_caps(stream))),
        accepted,
    )
    .map(|stream| alloc::string::String::from(ts_stream_to_str(stream)))
}

/// The `stream` property string for a [`TsStream`].
pub(crate) fn ts_stream_to_str(stream: TsStream) -> &'static str {
    match stream {
        TsStream::H264 => "h264",
        TsStream::H265 => "h265",
        TsStream::H266 => "h266",
        TsStream::Mpeg4Part2 => "mpeg4part2",
        TsStream::Av1 => "av1",
        TsStream::Mpeg2 => "mpeg2",
        TsStream::Aac => "aac",
        TsStream::Mp2 => "mp2",
        TsStream::Opus => "opus",
        TsStream::Ac3 => "ac3",
        TsStream::Eac3 => "eac3",
        TsStream::Ac4 => "ac4",
        TsStream::Dts => "dts",
        TsStream::Klv => "klv",
        TsStream::DvbSub => "dvbsub",
        TsStream::Teletext => "teletext",
        TsStream::St2038 => "st2038",
        TsStream::JpegXs => "jpegxs",
        TsStream::Id3 => "id3",
        TsStream::Mpegh => "mpegh",
    }
}

/// The [`TsStream`] a demuxer forwards for a PMT elementary stream, or `None` for
/// one g2g does not forward. Takes the whole [`ElementaryStream`] because a private
/// (0x06) stream is only Opus when its descriptors carried the 'Opus' registration.
fn es_to_ts_stream(es: &crate::mpegts::ElementaryStream) -> Option<TsStream> {
    Some(match es.stream_type {
        STREAM_TYPE_H264 => TsStream::H264,
        STREAM_TYPE_H265 => TsStream::H265,
        STREAM_TYPE_H266 => TsStream::H266,
        STREAM_TYPE_MPEG4P2 => TsStream::Mpeg4Part2,
        STREAM_TYPE_MPEG1_VIDEO | STREAM_TYPE_MPEG2_VIDEO => TsStream::Mpeg2,
        STREAM_TYPE_AAC | STREAM_TYPE_AAC_LATM => TsStream::Aac,
        STREAM_TYPE_MPEG1_AUDIO | STREAM_TYPE_MPEG2_AUDIO => TsStream::Mp2,
        STREAM_TYPE_JPEG_XS if es.jpeg_xs.is_some() => TsStream::JpegXs,
        STREAM_TYPE_AC3 => TsStream::Ac3,
        STREAM_TYPE_EAC3 => TsStream::Eac3,
        STREAM_TYPE_DTS => TsStream::Dts,
        STREAM_TYPE_MPEGH_MHAS => TsStream::Mpegh,
        STREAM_TYPE_PRIVATE_PES if es.opus.is_some() => TsStream::Opus,
        STREAM_TYPE_PRIVATE_PES if es.av1 => TsStream::Av1,
        STREAM_TYPE_PRIVATE_PES if es.ac3 => TsStream::Ac3,
        STREAM_TYPE_PRIVATE_PES if es.ac4 => TsStream::Ac4,
        STREAM_TYPE_PRIVATE_PES if es.subtitling.is_some() => TsStream::DvbSub,
        STREAM_TYPE_PRIVATE_PES if es.teletext.is_some() => TsStream::Teletext,
        _ if es.klv => TsStream::Klv,
        STREAM_TYPE_PRIVATE_PES if es.st2038 => TsStream::St2038,
        _ if es.id3 => TsStream::Id3,
        _ => return None,
    })
}

// the audio and video streams a playbin branch or an HLS variant can carry, AC-4 has no decoder here
pub(crate) fn playable_ts_stream(es: &crate::mpegts::ElementaryStream) -> Option<TsStream> {
    es_to_ts_stream(es).filter(|&stream| {
        stream != TsStream::Ac4
            && matches!(
                StreamType::of(&output_caps(stream)),
                StreamType::Video | StreamType::Audio
            )
    })
}

/// One forwardable elementary stream discovered in a parsed transport stream:
/// which [`TsStream`] a demux port would carry, the elementary [`Caps`] a
/// decode branch plugs from, and whether it is video (vs audio). The
/// `playbin uri=*.ts` auto-fan-out builds one decode branch per entry. The
/// MPEG-TS analog of [`crate::mkvdemux::MkvStreamInfo`].
#[derive(Debug, Clone)]
pub struct TsStreamInfo {
    /// The stream a demux port forwards for this PMT entry.
    pub stream: TsStream,
    /// The elementary-stream caps the decode chain plugs from.
    pub caps: Caps,
    /// `true` for a video stream, `false` for audio (picks the auto sink).
    pub video: bool,
    pub pid: u16,
    // the PMT lists it under its HLS SAMPLE-AES type
    pub encrypted: bool,
}

/// The forwardable elementary streams a parsed transport stream carries, in PMT
/// order within the active program: one [`TsStreamInfo`] per PMT
/// entry whose `stream_type` maps to a [`TsStream`]. `demux` must have parsed its
/// PMT (feed a file prefix first);
/// returns empty for a non-MPEG-TS or not-yet-parsed input, which the `playbin`
/// hook reads as "decline, fall through". It drains the PES units `demux`
/// completed, and a video stream takes its picture size from the first SPS
/// among them.
pub fn forwardable_streams(demux: &mut TsDemuxer) -> Vec<TsStreamInfo> {
    let units = demux.take_units();
    demux
        .streams()
        .iter()
        .filter_map(|es| Some(stream_info(es, playable_ts_stream(es)?, &units)))
        .collect()
}

// the first SPS in the stream's PES units lets auto-plug weigh decoders by cost
fn stream_info(
    es: &crate::mpegts::ElementaryStream,
    stream: TsStream,
    units: &[EsUnit],
) -> TsStreamInfo {
    let placeholder = output_caps(stream);
    let video = StreamType::of(&placeholder) == StreamType::Video;
    let caps = units
        .iter()
        .filter(|unit| unit.pid == es.pid)
        .find_map(|unit| sized_by_sps(&placeholder, &unit.data))
        .unwrap_or(placeholder);
    TsStreamInfo {
        stream,
        caps,
        video,
        pid: es.pid,
        encrypted: es.sample_aes,
    }
}

// a probed transport stream's audio and video streams, split by whether a demux port forwards them
#[derive(Debug, Default)]
pub struct TsProbedStreams {
    pub forwardable: Vec<TsStreamInfo>,
    pub unsupported: Vec<&'static str>,
}

// reads the PES units `demux` completed so far, to size video and tell apart ambiguous stream types
pub fn probe_streams(demux: &mut TsDemuxer) -> TsProbedStreams {
    let units = demux.take_units();
    let first_payload = |pid: u16| {
        units
            .iter()
            .find(|unit| unit.pid == pid)
            .map(|unit| unit.data.as_slice())
    };
    let mut probed = TsProbedStreams::default();
    for es in demux.streams() {
        if let Some(codec) = unsupported_codec(es, first_payload(es.pid)) {
            probed.unsupported.push(codec);
        } else if let Some(stream) = playable_ts_stream(es) {
            let info = stream_info(es, stream, &units);
            probed.forwardable.push(info);
        }
    }
    probed
}

// ISO/IEC 13818-1 audio and video stream types no `TsStream` carries
const UNSUPPORTED_STREAM_TYPES: [(u8, &str); 2] = [(0x21, "jpeg2000"), (0x42, "cavs")];
const DTS_CORE_SYNC: [u8; 4] = [0x7F, 0xFE, 0x80, 0x01];

fn unsupported_codec(
    es: &crate::mpegts::ElementaryStream,
    first_payload: Option<&[u8]>,
) -> Option<&'static str> {
    match es.stream_type {
        STREAM_TYPE_PRIVATE_PES if es.ac4 => Some("ac4"),
        STREAM_TYPE_PRIVATE_PES if playable_ts_stream(es).is_none() => first_payload
            .is_some_and(|payload| payload.starts_with(&DTS_CORE_SYNC))
            .then_some("dts"),
        stream_type => UNSUPPORTED_STREAM_TYPES
            .iter()
            .find(|(unsupported, _)| *unsupported == stream_type)
            .map(|(_, codec)| *codec),
    }
}

impl PadTemplates for TsDemux {
    fn pad_templates() -> Vec<PadTemplate> {
        // One sink (the TS byte stream); the source pad can carry any of the
        // selectable elementary streams (an instance pins one via with_stream).
        let source = CapsSet::from_alternatives(Vec::from([
            output_caps(TsStream::H264),
            output_caps(TsStream::H265),
            output_caps(TsStream::H266),
            output_caps(TsStream::Av1),
            output_caps(TsStream::Mpeg2),
            output_caps(TsStream::Aac),
            output_caps(TsStream::Mp2),
            output_caps(TsStream::Opus),
            output_caps(TsStream::Ac3),
            output_caps(TsStream::Eac3),
            output_caps(TsStream::Ac4),
            output_caps(TsStream::Dts),
            output_caps(TsStream::Klv),
            output_caps(TsStream::DvbSub),
            output_caps(TsStream::Teletext),
            output_caps(TsStream::JpegXs),
            output_caps(TsStream::Id3),
            output_caps(TsStream::Mpegh),
        ]));
        Vec::from([
            PadTemplate::sink(CapsSet::one(input_caps())),
            PadTemplate::source(source),
        ])
    }
}

/// Multi-output MPEG-TS demuxer: one TS byte stream in, N elementary
/// streams out, one selected [`TsStream`] per output port. The MPEG-TS sibling of
/// [`MkvDemuxN`](crate::mkvdemux::MkvDemuxN). [`TsDemux`] is this element with
/// one port.
///
/// A [`MultiOutputElement`] driven by
/// `run_source_fanout`: it parses the
/// transport stream once and routes each PES access unit to the port whose
/// selected codec matches the unit's PMT `stream_type` (and whose PID matches, for
/// ports built with `from_stream_infos`), so one demuxer feeds
/// several decode branches in one pipeline (audio + video together). Port `i`
/// emits its elementary [`Caps`] ([`PipelinePacket::CapsChanged`]) before its
/// first frame (the branch retypes from the byte-stream input caps); a parsed
/// stream no port carries is dropped, and a port whose stream the multiplex lacks
/// stays dark. With a bus, announces the program's `StreamCollection`.
/// The `playbin uri=*.ts` fan-out builds this.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::tsdemux::{TsDemuxN, TsStream};
///
/// let element = TsDemuxN::new(vec![TsStream::H264, TsStream::Aac])
///     .with_program_number(Some(1));
/// ```
#[derive(Debug)]
pub struct TsDemuxN {
    demux: TsDemuxer,
    /// Bytes not yet consumed as whole TS packets (realignment and stride
    /// detection across frames).
    packets: TsPacketSplitter,
    /// Port `i` emits this elementary stream (one selected stream per output pad).
    ports: Vec<TsStream>,
    /// Whether port `i` has emitted its opening `CapsChanged` and the in-band
    /// config its PMT descriptor implies. Re-armed on a flush.
    announced: Vec<bool>,
    port_pids: Vec<PortPid>,
    // where each port's stream is among those of its codec, as first carried
    codec_positions: Vec<Option<usize>>,
    // the PID each port carried before a discontinuity, until the PMT after it parses
    pids_before_discontinuity: Option<Vec<Option<u16>>>,
    bus: Option<BusHandle>,
    /// Set once the `StreamCollection` has been announced, so it posts once.
    collection_posted: bool,
    /// Posts the SDT service text and per-stream languages as tags.
    tags: TagPoster,
    sent_tags: Vec<SentTags>,
    held_tags: HeldTags,
    /// App-driven stream selection: the app names the stream id each port
    /// should carry (port `i` <- selection id `i`); the demuxer re-maps its ports.
    /// Inert unless `with_stream_select` wired it. The MPEG-TS sibling of
    /// [`MkvDemuxN::with_stream_select`](crate::mkvdemux::MkvDemuxN::with_stream_select).
    stream_select: Option<StreamSelectController>,
    /// The PAT program to demux (`None` = the first program in PAT order),
    /// preserved across a parser reset so a seek keeps the selection.
    program_number: Option<u16>,
    emitted: u64,
    /// Seek support: app time seeks drive an upstream byte-seek and a
    /// re-sync. Inert unless `set_seek` wired the controllers.
    opening: OpeningUnits<EsUnit>,
    seek: DemuxSeek<EsUnit>,
    // units of every PID held while a seek waits for the earliest stream's first pts
    start_probe: Vec<EsUnit>,
    start_probe_bytes: usize,
    // every port opens with this segment, so the ports share one running-time origin
    segment: Option<Segment>,
    /// Whether port `i` has emitted its opening `Segment` yet. Re-armed on a flush.
    segment_sent: Vec<bool>,
    /// MPEG-1/2 video only: whether port `i` has seen a sequence header. Those
    /// pictures carry no geometry of their own, so a mid-GOP join hands
    /// libavcodec a stream it cannot size and it fails the lot ("invalid frame
    /// dimensions"). Dropping to the first sequence header is the tune-in
    /// convention `RtspSrc` follows for the same reason. The other video codecs
    /// keep their parameter sets in band and their decoders resynchronize on
    /// their own, so they are never dropped. Re-armed on a flush.
    mpeg2_tuned_in: Vec<bool>,
    mpeg2_skipped_before_tune_in: Vec<u64>,
    last_unit_dts_ns: Vec<Option<u64>>,
    held_unit_ns: Vec<Option<u64>>,
    timeline: RestartTimeline,
    // a Flush this demuxer did not seek for, sent on only if a Segment follows it
    withheld_flush: bool,
    // SCTE-35 sections waiting for the next unit on the splice port
    splice_sections: Vec<SpliceSection>,
    splice_port_pts_ns: Option<u64>,
    // 13818-1 lets a PES go unstamped, and such a unit seeks as if at the last stamp
    last_stamp: Option<UnitStamp>,
    // gst's tsdemux holds units until the program shows a timestamp
    unstamped_ahead_of_first_stamp: LeadingUnits<EsUnit>,
    tail: TailRead,
    silent_text: SilentTextPorts,
    #[cfg(feature = "sample-aes")]
    sample_aes_keys: SampleAesKeys,
}

// which of its stream's tags a port has sent
#[derive(Debug, Clone, Copy, Default)]
struct SentTags {
    service: bool,
    language: bool,
}

#[derive(Debug)]
struct SpliceSection {
    data: Vec<u8>,
    // the source's time for the section, `None` for one from the transport stream
    source_pts_ns: Option<u64>,
}

#[derive(Debug, Clone, Copy)]
struct UnitStamp {
    pts_ns: u64,
    dts_ns: u64,
}

// the PID a port carries among those carrying its stream
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PortPid {
    FirstInPmtOrder,
    // a probed or app-selected track, routed whatever a later PMT lists it as
    Track(u16),
    // set through the `pid` property, which fails the run on a PID that carries another codec or never appears
    Required(u16),
    // the nth stream of the kind in PMT order, whose codec the port takes
    NthOfKind { kind: StreamType, index: usize },
}

// ISO/IEC 13818-1 caps the gap between coded PTS at 0.7 s, so a longer one is a discontinuity
const MAX_PTS_INTERVAL_NS: u64 = 700_000_000;

// output timestamps continue across a source restart, a Flush with no seek behind it, as gst's tsdemux does
#[derive(Debug, Default)]
struct RestartTimeline {
    // added to every timestamp the restarted stream carries
    offset_ns: i128,
    // the latest output dts, and the last gap between two output dts
    last_dts_ns: Option<u64>,
    step_ns: u64,
    // where the next unit's dts lands after a restart
    resume_at_ns: Option<u64>,
}

impl RestartTimeline {
    fn restart(&mut self) {
        self.resume_at_ns = self
            .last_dts_ns
            .map(|last| last.saturating_add(self.step_ns));
    }

    // a seek moves the timeline on purpose
    fn seek(&mut self) {
        *self = Self::default();
    }

    fn resuming(&self) -> bool {
        self.resume_at_ns.is_some()
    }

    fn shift(&self, ns: u64) -> u64 {
        u64::try_from((i128::from(ns) + self.offset_ns).max(0)).unwrap_or(u64::MAX)
    }

    // the output pts and dts of a unit
    fn map(&mut self, pts_ns: u64, dts_ns: u64) -> (u64, u64) {
        if let Some(resume_at_ns) = self.resume_at_ns.take() {
            self.offset_ns = i128::from(resume_at_ns) - i128::from(dts_ns);
        }
        let (pts_ns, dts_ns) = (self.shift(pts_ns), self.shift(dts_ns));
        if let Some(step) = self
            .last_dts_ns
            .and_then(|last| dts_ns.checked_sub(last))
            .filter(|&step| step > 0 && step <= MAX_PTS_INTERVAL_NS)
        {
            self.step_ns = step;
        }
        self.last_dts_ns = Some(self.last_dts_ns.map_or(dts_ns, |last| last.max(dts_ns)));
        (pts_ns, dts_ns)
    }
}

// a sparse stream (subtitles, KLV) holds a unit until the next one arrives, however long that is
fn holds_timed_units(stream: TsStream) -> bool {
    matches!(
        output_caps(stream),
        Caps::CompressedVideo { .. } | Caps::Audio { .. }
    )
}

impl TsDemuxN {
    /// A demuxer with one output port per entry of `ports` (the selected streams),
    /// in port order. Panics if `ports` is empty (a fan-out needs a port).
    pub fn new(ports: Vec<TsStream>) -> Self {
        assert!(!ports.is_empty(), "TsDemuxN needs at least one output port");
        let announced = alloc::vec![false; ports.len()];
        let sent_tags = alloc::vec![SentTags::default(); ports.len()];
        let held_tags = HeldTags::new(ports.len());
        let port_pids = alloc::vec![PortPid::FirstInPmtOrder; ports.len()];
        let codec_positions = alloc::vec![None; ports.len()];
        let segment_sent = alloc::vec![false; ports.len()];
        let mpeg2_tuned_in = alloc::vec![false; ports.len()];
        let mpeg2_skipped_before_tune_in = alloc::vec![0; ports.len()];
        let last_unit_dts_ns = alloc::vec![None; ports.len()];
        let held_unit_ns = alloc::vec![None; ports.len()];
        let silent_text = SilentTextPorts::new(ports.len());
        let seek = DemuxSeek::for_ports(ports.len());
        Self {
            demux: TsDemuxer::new(),
            packets: TsPacketSplitter::new(),
            ports,
            announced,
            port_pids,
            codec_positions,
            pids_before_discontinuity: None,
            opening: OpeningUnits::default(),
            seek,
            start_probe: Vec::new(),
            start_probe_bytes: 0,
            segment: None,
            segment_sent,
            mpeg2_tuned_in,
            mpeg2_skipped_before_tune_in,
            last_unit_dts_ns,
            held_unit_ns,
            timeline: RestartTimeline::default(),
            withheld_flush: false,
            splice_sections: Vec::new(),
            splice_port_pts_ns: None,
            last_stamp: None,
            unstamped_ahead_of_first_stamp: LeadingUnits::default(),
            tail: TailRead::default(),
            silent_text,
            #[cfg(feature = "sample-aes")]
            sample_aes_keys: SampleAesKeys::default(),
            bus: None,
            collection_posted: false,
            tags: TagPoster::default(),
            sent_tags,
            held_tags,
            stream_select: None,
            program_number: None,
            emitted: 0,
        }
    }

    // one port per probed stream, so two streams of one codec each reach their own port
    pub fn from_stream_infos(infos: &[TsStreamInfo]) -> Self {
        let mut demux = Self::new(infos.iter().map(|info| info.stream).collect());
        demux.port_pids = infos.iter().map(|info| PortPid::Track(info.pid)).collect();
        demux
    }

    // `port` carries the nth stream of `kind` the PMT lists, whatever its codec
    pub fn with_nth_of_kind(mut self, port: usize, kind: StreamType, index: usize) -> Self {
        self.port_pids[port] = PortPid::NthOfKind { kind, index };
        self
    }

    fn take_codecs_from_pmt(&mut self) {
        for port in 0..self.ports.len() {
            let PortPid::NthOfKind { kind, index } = self.port_pids[port] else {
                continue;
            };
            let Some((_, stream)) = nth_of_kind(&self.demux, kind, index) else {
                continue;
            };
            if self.ports[port] != stream {
                self.ports[port] = stream;
                self.announced[port] = false;
                self.mpeg2_tuned_in[port] = false;
            }
        }
    }

    // a PES stays in the parser until the next one on its PID starts
    fn learn_held_unit(&mut self, port: usize, dts_ns: Option<u64>) {
        let previous = core::mem::replace(&mut self.last_unit_dts_ns[port], dts_ns);
        if self.held_unit_ns[port].is_some() {
            return;
        }
        self.held_unit_ns[port] = previous
            .zip(dts_ns)
            .and_then(|(previous, now)| now.checked_sub(previous))
            .filter(|&interval| interval > 0 && interval <= MAX_PTS_INTERVAL_NS);
    }

    /// Attach the pipeline bus so the program's `StreamCollection` posts
    /// once the PMT is parsed, and its SDT service text / per-stream languages
    /// post as tags.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Decrypt HLS SAMPLE-AES streams with the keys
    /// [`HlsSrc`](crate::hlssrc::HlsSrc) publishes into `handle`.
    #[cfg(feature = "hls")]
    pub fn with_sample_aes_key_handle(mut self, handle: crate::cenc::CencKeyHandle) -> Self {
        *self.sample_aes_keys.content_key_slot() = Some(handle);
        self
    }

    /// Select which PAT program to demux by `program_number` (`None` = the first
    /// program in PAT order, the default).
    pub fn with_program_number(mut self, n: Option<u16>) -> Self {
        self.program_number = n;
        self.demux.set_program_number(n);
        self
    }

    /// Make the per-port stream assignment app-selectable: the controller
    /// carries stream ids (from the announced collection, e.g. `"mpegts-pid-256"`);
    /// port `i` re-maps to the stream named by selection id `i`. The demuxer
    /// re-emits that port's `CapsChanged` for the new stream and confirms the active
    /// ids on the bus ([`BusMessage::StreamsSelected`]). A port carries the PID its
    /// id names, so a re-map can pick the second of two tracks of one codec. The
    /// MPEG-TS sibling of [`MkvDemuxN::with_stream_select`](crate::mkvdemux::MkvDemuxN::with_stream_select).
    pub fn with_stream_select(mut self, select: StreamSelectController) -> Self {
        self.stream_select = Some(select);
        self
    }

    /// Apply any pending app selection: re-map port `i` to the stream named
    /// by the `i`-th selected id, re-arming that port's `CapsChanged` when its
    /// stream changes, and confirm the active ids on the bus. A selection made
    /// before the PMT parses stays pending.
    fn apply_stream_selection(&mut self) {
        // the ids name PIDs of a PMT still to come
        let streams_known =
            !self.demux.streams().is_empty() && self.pids_before_discontinuity.is_none();
        let Some(ids) = take_selection(self.stream_select.as_ref(), streams_known) else {
            return;
        };
        let active = map_ports(&ids, self.ports.len(), |port, id| {
            let Some((pid, stream)) = resolve_ts_stream_id(&self.demux, id) else {
                return false;
            };
            if self.ports[port] != stream || self.port_pids[port] != PortPid::Track(pid) {
                self.ports[port] = stream;
                self.port_pids[port] = PortPid::Track(pid);
                self.codec_positions[port] = None;
                self.announced[port] = false; // re-emit caps for the new stream
                self.sent_tags[port] = SentTags::default();
            }
            true
        });
        confirm_selection(self.bus.as_ref(), active);
    }

    /// Number of output ports (the selected-stream count).
    pub fn port_count(&self) -> usize {
        self.ports.len()
    }

    /// Count of frames forwarded across all ports.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    // called once units arrive, so the first PMT has parsed
    fn port_pid(&self, port: usize) -> Result<Option<u16>, G2gError> {
        let stream = self.ports[port];
        let pid = match self.port_pids[port] {
            PortPid::FirstInPmtOrder => {
                return Ok(pids_carrying(&self.demux, stream)
                    .find(|&pid| !self.demux.is_enhancement_layer(pid)))
            }
            PortPid::Track(pid) => return Ok(Some(pid)),
            PortPid::NthOfKind { kind, index } => {
                return Ok(nth_of_kind(&self.demux, kind, index).map(|(pid, _)| pid))
            }
            PortPid::Required(pid) => pid,
        };
        let Some(listed) = self.demux.streams().iter().find(|es| es.pid == pid) else {
            // a later PMT version can still add the PID
            return Ok(None);
        };
        if pid_carries(&self.demux, stream, pid, listed.stream_type) {
            return Ok(Some(pid));
        }
        Err(no_pinned_stream(pid, stream))
    }

    fn start_discontinuity(&mut self) -> Result<(), G2gError> {
        if self.pids_before_discontinuity.is_none() {
            let mut pids = Vec::with_capacity(self.ports.len());
            for port in 0..self.ports.len() {
                let pid = self.port_pid(port)?;
                // a pinned PID has appeared by now, and the media ahead can list the stream on another
                if let (PortPid::Required(_), Some(pid)) = (self.port_pids[port], pid) {
                    self.port_pids[port] = PortPid::Track(pid);
                }
                if self.codec_positions[port].is_none() {
                    self.codec_positions[port] = pids_carrying(&self.demux, self.ports[port])
                        .position(|carrying| Some(carrying) == pid);
                }
                pids.push(pid);
            }
            self.pids_before_discontinuity = Some(pids);
        }
        self.demux.start_discontinuity();
        Ok(())
    }

    // a port whose PID the new PMT does not list moves to the stream of its codec at the same position
    fn follow_new_pids(&mut self) -> Result<(), G2gError> {
        if self.demux.awaits_pmt() {
            return Ok(());
        }
        let Some(pids_before) = self.pids_before_discontinuity.take() else {
            return Ok(());
        };
        let listed = |port: usize, pid: u16| {
            pids_carrying(&self.demux, self.ports[port]).any(|carrying| carrying == pid)
        };
        let kept: Vec<u16> = (0..self.ports.len())
            .filter_map(|port| pids_before[port].filter(|&pid| listed(port, pid)))
            .collect();
        for port in 0..self.ports.len() {
            let PortPid::Track(pid) = self.port_pids[port] else {
                continue;
            };
            if kept.contains(&pid) {
                continue;
            }
            let counterpart = self.codec_positions[port]
                .and_then(|position| pids_carrying(&self.demux, self.ports[port]).nth(position))
                .filter(|counterpart| !kept.contains(counterpart));
            match counterpart {
                Some(counterpart) => self.port_pids[port] = PortPid::Track(counterpart),
                None => g2g_warn!(
                    Target::category(LOG_CATEGORY),
                    "no {} stream takes the place of pid {pid} after the discontinuity",
                    ts_stream_to_str(self.ports[port])
                ),
            }
        }
        for (port, pid_before) in pids_before.into_iter().enumerate() {
            let pid = self.port_pid(port)?;
            if pid.is_some() && pid != pid_before {
                self.announced[port] = false;
                self.sent_tags[port] = SentTags::default();
                self.mpeg2_tuned_in[port] = false;
                self.collection_posted = false;
            }
        }
        Ok(())
    }

    fn port_for_pid(&self, pid: u16) -> Result<Option<usize>, G2gError> {
        for port in 0..self.ports.len() {
            if self.port_pid(port)? == Some(pid) {
                return Ok(Some(port));
            }
        }
        Ok(None)
    }

    fn hold_tags(&mut self) -> Result<(), G2gError> {
        let has_services = self.demux.services().next().is_some();
        for port in 0..self.ports.len() {
            let sent = self.sent_tags[port];
            if sent.language && (sent.service || !has_services) {
                continue;
            }
            let Some(pid) = self.port_pid(port)? else {
                continue;
            };
            if !sent.language {
                let Some(stream) = self.demux.streams().iter().find(|es| es.pid == pid) else {
                    continue;
                };
                self.sent_tags[port].language = true;
                let language = stream
                    .language_code()
                    .map(|code| Tag::Language(code.into()));
                let tags = language.into_iter().collect();
                self.held_tags
                    .hold(port, tags_packet(tags, TagScope::Stream));
            }
            let service = self
                .demux
                .programs()
                .find(|(_, streams)| streams.iter().any(|es| es.pid == pid))
                .and_then(|(program, _)| {
                    self.demux
                        .services()
                        .find(|(service_id, _)| *service_id == program)
                });
            if let Some((_, service)) = service.filter(|_| !sent.service) {
                self.sent_tags[port].service = true;
                self.held_tags
                    .hold(port, tags_packet(service_tags(service), TagScope::Global));
            }
        }
        Ok(())
    }

    /// Announce the active program's elementary streams as a
    /// [`BusMessage::StreamCollection`], once, when that program's PMT has
    /// parsed. The collection is the selected program's streams (GStreamer's
    /// collection is per-program too). A no-op without a bus, before the PMT, or
    /// once already posted.
    fn post_stream_collection(&mut self) {
        post_collection(
            &mut self.collection_posted,
            self.bus.as_ref(),
            "mpegts-0",
            self.demux.streams().iter().filter_map(es_to_stream),
        );
    }

    /// Reset the parser for a discontinuity (a `Flush` / seek): drop buffered
    /// bytes and the demuxer's PAT/PMT/PES state, which the re-read stream
    /// re-establishes from its start, and re-arm what each port sends ahead of
    /// its first unit.
    fn reset_parser(&mut self) {
        self.packets.clear();
        self.demux = TsDemuxer::new();
        self.demux.set_program_number(self.program_number);
        self.start_probe.clear();
        self.start_probe_bytes = 0;
        self.announced.fill(false);
        self.segment_sent.fill(false);
        self.splice_sections.clear();
        self.mpeg2_tuned_in.fill(false);
        self.mpeg2_skipped_before_tune_in.fill(0);
        self.last_unit_dts_ns.fill(None);
        self.last_stamp = None;
        self.unstamped_ahead_of_first_stamp = LeadingUnits::default();
        self.pids_before_discontinuity = None;
    }

    // ffmpeg -ss counts from the earliest stream's start, and a file can carry that stream last
    fn past_stream_start_probe(&mut self, units: Vec<EsUnit>, ended: bool) -> Vec<EsUnit> {
        // ffmpeg's default probesize
        const STREAM_START_PROBE_BYTES: usize = 5_000_000;
        if !self.seek.awaits_stream_start() {
            return units;
        }
        self.start_probe_bytes = units.iter().fold(self.start_probe_bytes, |bytes, u| {
            bytes.saturating_add(u.data.len())
        });
        self.start_probe.extend(units);
        let probe = &self.start_probe;
        let every_stream_started = self
            .demux
            .streams()
            .iter()
            .filter(|es| playable_ts_stream(es).is_some())
            .all(|es| {
                probe
                    .iter()
                    .any(|u| u.pid == es.pid && u.pts_90khz.is_some())
            });
        if !every_stream_started && !ended && self.start_probe_bytes <= STREAM_START_PROBE_BYTES {
            return Vec::new();
        }
        // a stream starts at its first stamped unit in decode order, as ffmpeg's start_time does
        let mut started_pids: Vec<u16> = Vec::new();
        let mut start_90khz: Option<u64> = None;
        for u in probe {
            let Some(pts) = u.pts_90khz.filter(|_| !started_pids.contains(&u.pid)) else {
                continue;
            };
            started_pids.push(u.pid);
            start_90khz = Some(start_90khz.map_or(pts, |start| start.min(pts)));
        }
        if let Some(start) = start_90khz {
            self.seek.note_stream_start(ticks_90khz_to_ns(start));
        }
        self.start_probe_bytes = 0;
        core::mem::take(&mut self.start_probe)
    }

    fn past_opening(&mut self, units: Vec<EsUnit>, ended: bool) -> Result<Vec<EsUnit>, G2gError> {
        if self.opening.is_open() {
            return Ok(units);
        }
        let mut opening_ports: Vec<(u16, usize)> = Vec::new();
        for es in self.demux.streams() {
            if let Some(port) = self.port_for_pid(es.pid)? {
                if holds_timed_units(self.ports[port]) {
                    opening_ports.push((es.pid, port));
                }
            }
        }
        let expected: Vec<u64> = opening_ports
            .iter()
            .map(|(pid, _)| u64::from(*pid))
            .collect();
        let place = |u: &EsUnit| {
            let port = opening_ports.iter().find(|(pid, _)| *pid == u.pid);
            let tunes_in = port.is_none_or(|&(_, port)| {
                self.ports[port] != TsStream::Mpeg2
                    || self.mpeg2_tuned_in[port]
                    || mpeg2_can_open_here(&u.data)
            });
            let pts_ns = ticks_90khz_to_ns(u.pts_90khz.filter(|_| tunes_in)?);
            Some(UnitPlace {
                track: port.map(|&(pid, _)| u64::from(pid)),
                pts_ns,
                dts_ns: u.dts_90khz.map_or(pts_ns, ticks_90khz_to_ns),
            })
        };
        let places = units.iter().filter_map(place).collect();
        let released = self.opening.pass(units, &expected, places, ended);
        if let Some(start_ns) = self.opening.start_ns().filter(|_| !released.is_empty()) {
            self.seek.note_stream_start(start_ns);
        }
        Ok(released)
    }

    /// Route each completed access unit to the port carrying its PID. While a
    /// seek re-syncs, hold from the keyframe at or before the target until the
    /// target.
    async fn route_units(
        &mut self,
        units: Vec<EsUnit>,
        ended: bool,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let units = self.past_opening(units, ended)?;
        if self.opening.is_waiting() {
            return Ok(());
        }
        for u in units {
            if u.stream_type == STREAM_TYPE_SCTE35 {
                self.splice_sections.push(SpliceSection {
                    data: u.data,
                    source_pts_ns: None,
                });
                continue;
            }
            let stamp = u.pts_90khz.map(|pts_90khz| {
                let pts_ns = ticks_90khz_to_ns(pts_90khz);
                UnitStamp {
                    pts_ns,
                    dts_ns: u.dts_90khz.map_or(pts_ns, ticks_90khz_to_ns),
                }
            });
            let released = self
                .unstamped_ahead_of_first_stamp
                .pass(u, stamp.is_some(), |_, _| {});
            if let Some(stamp) = stamp {
                self.seek.note_stream_start(stamp.pts_ns);
                self.last_stamp = Some(stamp);
            }
            for u in released {
                self.route_unit(u, out).await?;
            }
        }
        if ended {
            for u in self.unstamped_ahead_of_first_stamp.release() {
                self.route_unit(u, out).await?;
            }
        }
        self.send_text_gaps(out).await
    }

    // a unit is in before the program clock reaches its pts
    async fn send_text_gaps(&mut self, out: &mut dyn MultiOutputSink) -> Result<(), G2gError> {
        // the safety margin gst's tsdemux keeps behind the program clock
        const CLOCK_MARGIN_NS: u64 = 800_000_000;
        let Some(clock_90khz) = self.demux.clock_90khz() else {
            return Ok(());
        };
        // the first unit out opens the segment, and after a restart places the stream on the timeline
        if self.segment.is_none() || self.timeline.resuming() {
            return Ok(());
        }
        let until_ns = self
            .timeline
            .shift(ticks_90khz_to_ns(clock_90khz))
            .saturating_sub(CLOCK_MARGIN_NS);
        for port in 0..self.ports.len() {
            if !matches!(self.ports[port], TsStream::DvbSub | TsStream::Teletext) {
                continue;
            }
            let silent = self
                .silent_text
                .silent_until(port, until_ns, &mut self.seek);
            let Some((kept, gap)) = silent else {
                continue;
            };
            for u in kept {
                self.emit_unit(port, u, out).await?;
            }
            self.open_port(port, out).await?;
            out.push_to(port, gap).await?;
        }
        Ok(())
    }

    #[cfg(feature = "sample-aes")]
    fn decrypt(&self, unit: &EsUnit, input_offset: u64) -> Result<Vec<u8>, G2gError> {
        let codec = match unit.stream_type {
            STREAM_TYPE_H264 => SampleAesCodec::H264,
            STREAM_TYPE_AAC => SampleAesCodec::Aac,
            STREAM_TYPE_AC3 => SampleAesCodec::Ac3,
            STREAM_TYPE_EAC3 => SampleAesCodec::Eac3,
            other => unreachable!("stream type {other:#x} has no SAMPLE-AES form"),
        };
        self.sample_aes_keys
            .decrypt(codec, &unit.data, input_offset)
            .ok_or_else(|| {
                g2g_error!(
                    Target::category(LOG_CATEGORY),
                    "no content key for the SAMPLE-AES stream on pid {}",
                    unit.pid
                );
                G2gError::CapsMismatch
            })
    }

    #[cfg(not(feature = "sample-aes"))]
    fn decrypt(&self, unit: &EsUnit, _input_offset: u64) -> Result<Vec<u8>, G2gError> {
        g2g_error!(
            Target::category(LOG_CATEGORY),
            "pid {} is a SAMPLE-AES stream, which a build without the sample-aes feature cannot decrypt",
            unit.pid
        );
        Err(G2gError::CapsMismatch)
    }

    async fn route_unit(
        &mut self,
        mut u: EsUnit,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let Some(port) = self.port_for_pid(u.pid)? else {
            return Ok(()); // a stream no selected port carries
        };
        if let Some(input_offset) = u.sample_aes_at {
            u.data = self.decrypt(&u, input_offset)?;
        }
        let stream = self.ports[port];
        // MPEG-2 tune-in: nothing before the first sequence header can be
        // sized, let alone decoded.
        if stream == TsStream::Mpeg2 && !self.mpeg2_tuned_in[port] {
            if !mpeg2_can_open_here(&u.data) {
                self.mpeg2_skipped_before_tune_in[port] += 1;
                return Ok(());
            }
            self.mpeg2_tuned_in[port] = true;
            g2g_core::g2g_debug!(
                Target::category(LOG_CATEGORY),
                "port {port} tuned in at the first sequence header after dropping {} units",
                self.mpeg2_skipped_before_tune_in[port]
            );
            self.mpeg2_skipped_before_tune_in[port] = 0;
        }
        // a stream that never shows a stamp starts at 0, as gst's tsdemux does
        let (position_ns, decode_ns) = self
            .last_stamp
            .map_or((0, 0), |stamp| (stamp.pts_ns, stamp.dts_ns));
        let keyframe = is_keyframe(stream, &u.data);
        self.seek
            .set_preroll_ns(port, decoder_preroll_ns(&output_caps(stream)));
        let admitted = self
            .seek
            .admit_reordered(port, position_ns, decode_ns, keyframe, u);
        self.send_admitted(port, admitted, out).await
    }

    async fn send_admitted(
        &mut self,
        port: usize,
        admitted: Admitted<EsUnit>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if admitted.segment.is_some() {
            self.segment = admitted.segment;
        }
        for u in admitted {
            self.emit_unit(port, u, out).await?;
        }
        Ok(())
    }

    // the first video port, else the first port, carries the program's SCTE-35 sections
    fn splice_port(&self) -> usize {
        self.ports
            .iter()
            .position(|stream| {
                matches!(
                    stream,
                    TsStream::H264
                        | TsStream::H265
                        | TsStream::H266
                        | TsStream::Mpeg4Part2
                        | TsStream::Av1
                        | TsStream::Mpeg2
                )
            })
            .unwrap_or(0)
    }

    // the queued sections, their splice times moved by the restart offset the units get, once the splice port has timed a unit
    async fn emit_splice_sections(
        &mut self,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let Some(unit_pts_ns) = self.splice_port_pts_ns else {
            return Ok(());
        };
        let offset_ticks =
            self.timeline.offset_ns * i128::from(crate::mpegts::PES_CLOCK_HZ) / 1_000_000_000;
        let offset_ticks = i64::try_from(offset_ticks).map_err(|_| G2gError::CapsMismatch)?;
        for section in core::mem::take(&mut self.splice_sections) {
            let pts_ns = section
                .source_pts_ns
                .map_or(unit_pts_ns, |pts_ns| self.timeline.shift(pts_ns));
            let data = crate::scte35::shift_pts_adjustment(&section.data, offset_ticks)
                .expect("the demuxer keeps only well-formed splice sections");
            let frame = Frame::from_system_bytes(
                data,
                FrameTiming {
                    pts_ns,
                    ..FrameTiming::default()
                },
                self.emitted,
            );
            self.emitted += 1;
            out.push_to(self.splice_port(), PipelinePacket::SpliceInfo(frame))
                .await?;
        }
        Ok(())
    }

    async fn place_on_timeline(
        &mut self,
        pts_90khz: u64,
        dts_90khz: Option<u64>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(u64, u64), G2gError> {
        let pts_ns = ticks_90khz_to_ns(pts_90khz);
        // Reordered video carries a separate DTS; fall back to the PTS when
        // absent (the no-DTS convention shared with the fmp4 / mkv demux).
        let dts_ns = dts_90khz.map_or(pts_ns, ticks_90khz_to_ns);
        let resuming = self.timeline.resuming();
        let (pts_ns, dts_ns) = self.timeline.map(pts_ns, dts_ns);
        // Stream start: map the first emitted DTS to running time 0, since
        // open-GOP B frames present before the first I frame. A seek's resume
        // already did that for its own case.
        if resuming && self.segment.is_some() {
            self.seek.keep_segment();
        } else if let Some(opening) = self
            .seek
            .opening_segment(self.opening.segment_start_ns(dts_ns))
        {
            self.segment = Some(opening);
        }
        // another stream can start before the first unit out, gst's tsdemux opens at the lowest first pts
        if let Some(lowered) = self.seek.lowered_segment(pts_ns) {
            self.segment = Some(lowered);
            for (opened_port, sent) in self.segment_sent.iter().enumerate() {
                if *sent {
                    out.push_to(opened_port, PipelinePacket::Segment(lowered))
                        .await?;
                }
            }
        }
        Ok((pts_ns, dts_ns))
    }

    async fn open_port(
        &mut self,
        port: usize,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if !self.segment_sent[port] {
            self.segment_sent[port] = true;
            let segment = self.segment.expect("the stream opened with a segment");
            out.push_to(port, PipelinePacket::Segment(segment)).await?;
        }
        Ok(())
    }

    /// Emit one access unit on `port` as frames (Annex-B for H.264 / H.265, ADTS
    /// for AAC, raw MPEG-audio frames for Mp2, and control-header-unwrapped raw
    /// Opus packets for Opus), preceded by the port's opening `Segment`,
    /// `CapsChanged` and in-band config when it has not sent them yet.
    async fn emit_unit(
        &mut self,
        port: usize,
        u: EsUnit,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let stream = self.ports[port];
        let (pts_ns, dts_ns) = match u.pts_90khz {
            Some(pts_90khz) => self.place_on_timeline(pts_90khz, u.dts_90khz, out).await?,
            None => {
                // a held unit goes out just ahead of the stamped unit that released it, on the segment that unit opens
                let first_dts_ns = self.last_stamp.map_or(0, |stamp| stamp.dts_ns);
                if let Some(opening) = self
                    .seek
                    .opening_segment(self.opening.segment_start_ns(first_dts_ns))
                {
                    self.segment = Some(opening);
                }
                (FrameTiming::PTS_NONE, FrameTiming::DTS_NONE)
            }
        };
        if u.pts_90khz.is_some() {
            self.silent_text.note_unit(port, pts_ns);
        }
        self.open_port(port, out).await?;
        if !self.announced[port] {
            let caps = match stream {
                TsStream::Opus => opus_stream_caps(&self.demux, u.pid),
                TsStream::JpegXs => self
                    .demux
                    .jpeg_xs(u.pid)
                    .and_then(|descriptor| descriptor.caps())
                    .ok_or(G2gError::CapsMismatch)?,
                stream => output_caps(stream),
            };
            out.push_to(port, PipelinePacket::CapsChanged(caps)).await?;
            self.announced[port] = true;
            self.held_tags.send(port, out).await?;
            if let Some(blob) = in_band_config(&self.demux, u.pid, stream) {
                let frame = config_frame(blob, pts_ns, self.emitted);
                self.emitted += 1;
                out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
            }
        }
        self.held_tags.send(port, out).await?;
        if holds_timed_units(stream) {
            self.learn_held_unit(port, u.pts_90khz.map(|_| dts_ns));
        }
        if port == self.splice_port() && u.pts_90khz.is_some() {
            self.splice_port_pts_ns = Some(pts_ns);
            self.emit_splice_sections(out).await?;
        }
        let data = unwrap_sync_klv(u.stream_type, u.data);
        let units = match stream {
            TsStream::Opus => crate::mpegts::opus_ts_packets(&data)
                .into_iter()
                .map(<[u8]>::to_vec)
                .collect(),
            // gst's tsdemux drops a PES that does not open with the jxes box
            TsStream::JpegXs => crate::jpegxs::strip_jxes_box(&data)
                .map(<[u8]>::to_vec)
                .into_iter()
                .collect(),
            _ => alloc::vec![data],
        };
        let mut samples_before = 0;
        for unit in units {
            let samples = match stream {
                TsStream::Opus => u64::from(crate::opusparse::packet_samples(&unit)),
                _ => 0,
            };
            let mut timing = FrameTiming {
                pts_ns,
                dts_ns,
                ..FrameTiming::default()
            };
            // the PTS of a PES is that of its first packet
            if u.pts_90khz.is_some() {
                let after_first_ns =
                    g2g_core::time::ticks_to_ns(samples_before, crate::opusparse::OPUS_RATE_HZ);
                timing.pts_ns = pts_ns.saturating_add(after_first_ns);
                timing.dts_ns = dts_ns.saturating_add(after_first_ns);
            }
            samples_before += samples;
            let frame = Frame::from_system_bytes(unit, timing, self.emitted);
            self.emitted += 1;
            out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

// an Opus stream's caps carry its descriptor's channel count, since no OpusHead rides a transport stream
fn opus_stream_caps(demux: &TsDemuxer, pid: u16) -> Caps {
    Caps::Audio {
        format: AudioFormat::Opus,
        channels: demux.opus_channels(pid).unwrap_or(2),
        sample_rate: 0,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

/// Whether an MPEG-1/2 video access unit can open a decode: it must carry the
/// sequence header, the only thing that states the picture geometry. Shared with
/// the program stream demuxer's tune-in, which drops on the same rule.
fn mpeg2_can_open_here(au: &[u8]) -> bool {
    crate::psdemux::parse_sequence_header(au).is_some()
}

/// The in-band config a stream's PMT descriptor implies: the DVB
/// `subtitling_descriptor`'s page ids (the same bytes a Matroska `S_DVBSUB`
/// `CodecPrivate` carries), the `teletext_descriptor`'s page and language, or
/// an `OpusHead` for the Opus descriptor's channel count. The PMT is the only
/// place a transport stream states these, so they have to reach the decoder
/// some way, and this is the one a Matroska source already uses.
fn in_band_config(demux: &TsDemuxer, pid: u16, stream: TsStream) -> Option<Vec<u8>> {
    match stream {
        // a transport stream states no pre-skip, which is what ffmpeg's demuxer assumes too
        TsStream::Opus => Some(
            demux
                .opus_config(pid)?
                .opus_head(crate::opusparse::OPUS_RATE_HZ, 0),
        ),
        TsStream::DvbSub => {
            let (subtitling_type, composition, ancillary) = demux.subtitling(pid)?;
            Some(
                crate::dvbsub::page_id_blob(
                    crate::dvbsub::PageIds {
                        composition,
                        ancillary,
                    },
                    subtitling_type,
                )
                .to_vec(),
            )
        }
        TsStream::Teletext => {
            let service = demux.teletext(pid)?;
            Some(
                crate::teletext::page_config_blob(service.page_number(), service.language).to_vec(),
            )
        }
        _ => None,
    }
}

fn config_frame(blob: Vec<u8>, pts_ns: u64, seq: u64) -> Frame {
    Frame::from_system_bytes(
        blob,
        FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            ..FrameTiming::default()
        },
        seq,
    )
}

/// Resolve a collection stream id (`"mpegts-pid-{pid}"`) to its PID and the [`TsStream`] that
/// selects it, by looking the PID up in the parsed PMT and mapping its
/// `stream_type`. `None` for an unparseable id, an unknown PID, or a stream_type
/// g2g does not forward.
fn resolve_ts_stream_id(demux: &TsDemuxer, id: &str) -> Option<(u16, TsStream)> {
    let pid: u16 = id.strip_prefix("mpegts-pid-")?.parse().ok()?;
    let es = demux.streams().iter().find(|e| e.pid == pid)?;
    Some((pid, es_to_ts_stream(es)?))
}

// a private PES (0x06) carries a codec only when its PMT descriptors name it
fn pid_carries(demux: &TsDemuxer, stream: TsStream, pid: u16, stream_type: u8) -> bool {
    if !accepts_stream_type(stream, stream_type) {
        return false;
    }
    let private = stream_type == STREAM_TYPE_PRIVATE_PES;
    match stream {
        TsStream::Opus => demux.opus_channels(pid).is_some(),
        TsStream::Ac3 => !private || demux.is_dvb_ac3(pid),
        TsStream::Ac4 => demux.is_ac4(pid),
        TsStream::H265 => !private || demux.is_enhancement_layer(pid),
        TsStream::Klv => demux.is_klv(pid),
        TsStream::Av1 => demux.is_av1(pid),
        TsStream::DvbSub => demux.subtitling(pid).is_some(),
        TsStream::Teletext => demux.teletext(pid).is_some(),
        TsStream::St2038 => demux.is_st2038(pid),
        TsStream::JpegXs => demux.jpeg_xs(pid).is_some(),
        TsStream::Id3 => demux.is_id3(pid),
        _ => true,
    }
}

fn nth_of_kind(demux: &TsDemuxer, kind: StreamType, index: usize) -> Option<(u16, TsStream)> {
    demux
        .streams()
        .iter()
        .filter_map(|es| Some((es.pid, playable_ts_stream(es)?)))
        .filter(|(_, stream)| StreamType::of(&output_caps(*stream)) == kind)
        .nth(index)
}

// in PMT order, so several tracks of one codec (languages) never interleave on one output
fn pids_carrying(demux: &TsDemuxer, stream: TsStream) -> impl Iterator<Item = u16> + '_ {
    demux
        .streams()
        .iter()
        .filter(move |es| pid_carries(demux, stream, es.pid, es.stream_type))
        .map(|es| es.pid)
}

impl MultiOutputElement for TsDemuxN {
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
        upstream_caps.intersect(&input_caps())
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(input_caps()))
    }

    /// Declare each port's elementary-stream caps, so the solver negotiates
    /// each branch against its codec at startup. `None` for an out-of-range port.
    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        self.ports.get(port).map(|&stream| output_caps(stream))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        #[cfg(feature = "sample-aes")]
        if self.sample_aes_keys.has_key_without_iv_or_iv_without_key() {
            g2g_error!(
                Target::category(LOG_CATEGORY),
                "decryption-key and decryption-iv go together"
            );
            return Err(G2gError::CapsMismatch);
        }
        absolute_caps
            .intersect(&input_caps())
            .map(|_| ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            // M362: a pending app seek triggers an upstream byte-seek; until its
            // `Flush` returns, drop input so no stale pre-seek units are emitted.
            self.seek.hold_at_segment_end().await;
            if !self.tail.in_flight() {
                self.seek.poll_request();
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.withheld_flush = false;
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self.tail.takes_bytes(&self.seek, slice) {
                        return Ok(());
                    }
                    self.packets.push(slice, &mut self.demux);
                    self.follow_new_pids()?;
                    if self.bus.is_some() {
                        self.post_stream_collection();
                        self.tags.post(&mut self.demux, self.bus.as_ref());
                    }
                    // Honor an app selection before routing this batch, so a re-map
                    // (and its re-armed CapsChanged) takes effect for the frames now.
                    self.apply_stream_selection();
                    self.take_codecs_from_pmt();
                    self.hold_tags()?;
                    let units = self.demux.take_units();
                    let units = self.past_stream_start_probe(units, false);
                    self.route_units(units, false, out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                // The upstream byte-seek's flush or a source restart: reset the
                // parser, then re-sync from the re-read stream. Broadcast it to
                // every branch.
                PipelinePacket::Flush => {
                    if self.tail.takes_flush() {
                        return Ok(());
                    }
                    let seeking = self.seek.dropping_input();
                    if seeking {
                        self.timeline.seek();
                        self.silent_text.restart();
                    } else {
                        self.timeline.restart();
                    }
                    let forward = self.seek.on_flush();
                    self.reset_parser();
                    self.opening.flush();
                    // a restarted source's next stream carries on the timeline, so the
                    // decoders keep the frames they hold, as gst's do
                    if !seeking {
                        self.withheld_flush = true;
                        return Ok(());
                    }
                    if !forward {
                        return Ok(());
                    }
                    for port in 0..self.ports.len() {
                        out.push_to(port, PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Segment(seg) => {
                    // an upstream seek, or a discontinuity once the stream is open
                    let stream_opened = self.segment.is_some();
                    if stream_opened {
                        // the held units are timed by the segment before this one
                        if self.opening.is_waiting() {
                            self.opening.stop_waiting();
                        }
                        self.packets.finish(&mut self.demux);
                        self.demux.finish_pending();
                        let units = self.demux.take_units();
                        let units = self.past_stream_start_probe(units, false);
                        self.route_units(units, false, out).await?;
                        self.start_discontinuity()?;
                    }
                    let after_upstream_flush = core::mem::take(&mut self.withheld_flush);
                    if after_upstream_flush {
                        for port in 0..self.ports.len() {
                            out.push_to(port, PipelinePacket::Flush).await?;
                        }
                    }
                    self.timeline.seek();
                    self.silent_text.restart();
                    self.segment = Some(seg);
                    for port in 0..self.ports.len() {
                        out.push_to(port, PipelinePacket::Segment(seg)).await?;
                    }
                    // the source mapped this segment onto the stream's timestamps, the runner's opening segment it did not
                    if after_upstream_flush || stream_opened {
                        self.seek.keep_segment();
                        self.segment_sent.fill(true);
                    }
                }
                PipelinePacket::Eos => {
                    self.withheld_flush = false;
                    if let Some(tail) = self.tail.take_tail(&self.seek) {
                        self.seek
                            .set_stream_end_ns(latest_pts_90khz(&tail).map(ticks_90khz_to_ns));
                        return Ok(());
                    }
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input() || self.tail.in_flight())
                        .await?
                    {
                        return Ok(());
                    }
                    // Flush the final in-flight PES, route it; the runner
                    // broadcasts the merged Eos to every port.
                    self.packets.finish(&mut self.demux);
                    self.demux.flush();
                    self.follow_new_pids()?;
                    self.take_codecs_from_pmt();
                    self.hold_tags()?;
                    let units = self.demux.take_units();
                    let units = self.past_stream_start_probe(units, true);
                    self.route_units(units, true, out).await?;
                    self.emit_splice_sections(out).await?;
                    // the flush of the seek to the end at a segment stop reset the parser
                    let ended_at_stop = self.seek.dropping_input();
                    for port in 0..self.ports.len() {
                        if let (false, PortPid::Required(pid), None) =
                            (ended_at_stop, self.port_pids[port], self.port_pid(port)?)
                        {
                            return Err(no_pinned_stream(pid, self.ports[port]));
                        }
                    }
                    for port in 0..self.ports.len() {
                        let last = self.seek.admit_end(port);
                        self.send_admitted(port, last, out).await?;
                    }
                    self.seek
                        .end_ports_and_wait_for_seek(self.ports.len(), out)
                        .await?;
                    self.seek.poll_request();
                }
                // The input's (byte-stream) CapsChanged is consumed: each port
                // defines its own caps, announced per port above.
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::SpliceInfo(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let section = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let data = crate::scte35::shift_pts_adjustment(section, 0)
                        .ok_or(G2gError::CapsMismatch)?;
                    self.splice_sections.push(SpliceSection {
                        data,
                        source_pts_ns: Some(frame.timing.pts_ns),
                    });
                }
                tags @ PipelinePacket::Tags { .. } => push_to_every_port(tags, out).await?,
                // future PipelinePacket variants: no-op.
                _ => {}
            }
            Ok(())
        })
    }

    #[cfg(feature = "hls")]
    fn content_key_slot(&mut self) -> Option<&mut Option<g2g_core::runtime::ContentKeyStore>> {
        Some(self.sample_aes_keys.content_key_slot())
    }

    fn configure_liveness(&mut self, live: bool) {
        self.opening.configure_liveness(live);
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn query_duration(&self) -> Option<u64> {
        self.seek.duration_ns()
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "MPEG-TS demuxer",
            "Codec/Demuxer",
            "Demuxes an MPEG transport stream into the elementary streams its ports select",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        if self.ports.len() == 1 {
            ONE_PORT_PROPS
        } else {
            MULTI_PORT_PROPS
        }
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let one_port = self.ports.len() == 1;
        match name {
            #[cfg(feature = "sample-aes")]
            "decryption-key" | "decryption-iv" => self.sample_aes_keys.set_property(name, &value),
            "program-number" => {
                let n = program_number_from_int(value.as_int().ok_or(PropError::Type)?)?;
                self.program_number = n;
                self.demux.set_program_number(n);
                Ok(())
            }
            "stream" | "pid" if one_port && self.announced[0] => Err(PropError::NotWhileRunning),
            "stream" if one_port => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.ports[0] = ts_stream_from_str(s).ok_or(PropError::Value)?;
                if matches!(self.port_pids[0], PortPid::NthOfKind { .. }) {
                    self.port_pids[0] = PortPid::FirstInPmtOrder;
                }
                Ok(())
            }
            "pid" if one_port => {
                let pid = value.as_uint().ok_or(PropError::Type)?;
                self.port_pids[0] = match (pid, self.port_pids[0]) {
                    (0, _) => PortPid::FirstInPmtOrder,
                    // the PID a probed port reads back, so setting it again changes nothing
                    (pid, PortPid::Track(track)) if pid == u64::from(track) => {
                        PortPid::Track(track)
                    }
                    (pid, _) => {
                        PortPid::Required(u16::try_from(pid).map_err(|_| PropError::Value)?)
                    }
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let one_port = self.ports.len() == 1;
        match name {
            "program-number" => Some(PropValue::Int(program_number_to_int(self.program_number))),
            "stream" if one_port => Some(PropValue::Str(ts_stream_to_str(self.ports[0]).into())),
            "pid" if one_port => Some(PropValue::Uint(match self.port_pids[0] {
                PortPid::FirstInPmtOrder | PortPid::NthOfKind { .. } => 0,
                PortPid::Track(pid) | PortPid::Required(pid) => pid.into(),
            })),
            _ => None,
        }
    }

    fn latency(&self) -> LatencyReport {
        let held_ns = self
            .held_unit_ns
            .iter()
            .flatten()
            .copied()
            .max()
            .unwrap_or(0);
        LatencyReport::buffered(held_ns, Some(held_ns))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpegts::{SYNC_BYTE, TS_PACKET_LEN};
    use g2g_core::{OutputSink, PushOutcome, RawVideoFormat};

    /// PMT stream_type 0x10 maps to an MPEG-4 Part 2 video stream, and the
    /// selection round-trips through the `stream` property string and the
    /// stream_type <-> TsStream tables.
    #[test]
    fn stream_type_0x10_is_mpeg4_part2() {
        let es = crate::mpegts::ElementaryStream {
            pid: 0x100,
            stream_type: STREAM_TYPE_MPEG4P2,
            opus: None,
            ac3: false,
            ac4: false,
            dolby_vision_base_pid: None,
            klv: false,
            av1: false,
            subtitling: None,
            teletext: None,
            language: None,
            st2038: false,
            jpeg_xs: None,
            id3: false,
            sample_aes: false,
        };
        let stream = es_to_stream(&es).expect("0x10 is forwarded");
        assert_eq!(stream.stream_type, StreamType::Video);
        assert!(
            matches!(
                stream.caps,
                Caps::CompressedVideo {
                    codec: VideoCodec::Mpeg4Part2,
                    ..
                }
            ),
            "0x10 -> MPEG-4 Part 2 caps"
        );

        assert_eq!(
            es_to_ts_stream(&crate::mpegts::ElementaryStream {
                pid: 0x100,
                stream_type: STREAM_TYPE_MPEG4P2,
                opus: None,
                ac3: false,
                ac4: false,
                dolby_vision_base_pid: None,
                klv: false,
                av1: false,
                subtitling: None,
                teletext: None,
                language: None,
                st2038: false,
                jpeg_xs: None,
                id3: false,
                sample_aes: false,
            }),
            Some(TsStream::Mpeg4Part2)
        );
        assert_eq!(
            selected_stream_type(TsStream::Mpeg4Part2),
            STREAM_TYPE_MPEG4P2
        );
        assert_eq!(ts_stream_from_str("mpeg4part2"), Some(TsStream::Mpeg4Part2));
        assert_eq!(ts_stream_to_str(TsStream::Mpeg4Part2), "mpeg4part2");
    }

    /// The playbin fan-out must put an MPEG-4 Part 2 stream in a video branch:
    /// it once fell through the H.264/H.265-only `video` match and was routed
    /// as audio.
    #[test]
    fn forwardable_streams_marks_mpeg4part2_video() {
        let mut d = TsDemuxer::new();
        d.push_packet(&pat(0x1000));
        d.push_packet(&pmt2(0x100, STREAM_TYPE_MPEG4P2, 0x101, STREAM_TYPE_AAC));
        let infos = forwardable_streams(&mut d);
        let v = infos
            .iter()
            .find(|i| i.stream == TsStream::Mpeg4Part2)
            .expect("mpeg4part2 is forwardable");
        assert!(v.video, "mpeg4part2 routes to a video branch");
        let a = infos
            .iter()
            .find(|i| i.stream == TsStream::Aac)
            .expect("aac is forwardable");
        assert!(!a.video);
    }

    // Re-use the synthetic TS builders by constructing equivalent packets here.
    fn ts_packet(pid: u16, pusi: bool, payload: &[u8]) -> Vec<u8> {
        const ROOM: usize = TS_PACKET_LEN - 4;
        let mut p = alloc::vec![0u8; TS_PACKET_LEN];
        p[0] = SYNC_BYTE;
        p[1] = if pusi { 0x40 } else { 0x00 } | ((pid >> 8) as u8 & 0x1F);
        p[2] = (pid & 0xFF) as u8;
        let continuity_counter = crate::mpegts::tests::next_continuity_counter(pid);
        let l = payload.len();
        if l == ROOM {
            p[3] = 0x10 | continuity_counter;
            p[4..].copy_from_slice(payload);
        } else {
            p[3] = 0x30 | continuity_counter;
            let af_len = ROOM - 1 - l;
            p[4] = af_len as u8;
            if af_len >= 1 {
                p[5] = 0x00;
                for b in p.iter_mut().take(6 + (af_len - 1)).skip(6) {
                    *b = 0xFF;
                }
            }
            p[5 + af_len..].copy_from_slice(payload);
        }
        p
    }

    fn psi(pid: u16, table_id: u8, body: &[u8]) -> Vec<u8> {
        let section_length = body.len() + 4;
        let mut s = alloc::vec![
            table_id,
            0xB0 | ((section_length >> 8) as u8 & 0x0F),
            (section_length & 0xFF) as u8
        ];
        s.extend_from_slice(body);
        s.extend_from_slice(&[0, 0, 0, 0]);
        let mut payload = alloc::vec![0u8];
        payload.extend_from_slice(&s);
        ts_packet(pid, true, &payload)
    }

    fn pat(pmt_pid: u16) -> Vec<u8> {
        psi(
            0x0000,
            0x00,
            &[
                0,
                1,
                0xC1,
                0,
                0,
                0,
                1,
                0xE0 | (pmt_pid >> 8) as u8 & 0x1F,
                pmt_pid as u8,
            ],
        )
    }

    fn pmt(es_pid: u16) -> Vec<u8> {
        psi(
            0x1000,
            0x02,
            &[
                0x00,
                0x01,
                0xC1,
                0x00,
                0x00,
                0xE0 | (es_pid >> 8) as u8 & 0x1F,
                es_pid as u8,
                0xF0,
                0x00,
                STREAM_TYPE_H264,
                0xE0 | (es_pid >> 8) as u8 & 0x1F,
                es_pid as u8,
                0xF0,
                0x00,
            ],
        )
    }

    fn pes(es: &[u8]) -> Vec<u8> {
        pes_id(0xE0, es)
    }

    /// A PES with an explicit `stream_id` (video 0xE0, audio 0xC0), no PTS.
    fn pes_id(stream_id: u8, es: &[u8]) -> Vec<u8> {
        let mut p = alloc::vec![0x00, 0x00, 0x01, stream_id];
        let header = [0x80u8, 0x00, 0x00];
        let len = header.len() + es.len();
        p.push((len >> 8) as u8);
        p.push((len & 0xFF) as u8);
        p.extend_from_slice(&header);
        p.extend_from_slice(es);
        p
    }

    /// A two-stream PMT (one video, one audio), the common A/V multiplex shape.
    fn pmt2(v_pid: u16, v_type: u8, a_pid: u16, a_type: u8) -> Vec<u8> {
        psi(
            0x1000,
            0x02,
            &[
                0x00,
                0x01,
                0xC1,
                0x00,
                0x00,
                0xE0 | (v_pid >> 8) as u8 & 0x1F,
                v_pid as u8, // PCR_PID
                0xF0,
                0x00,
                v_type,
                0xE0 | (v_pid >> 8) as u8 & 0x1F,
                v_pid as u8,
                0xF0,
                0x00,
                a_type,
                0xE0 | (a_pid >> 8) as u8 & 0x1F,
                a_pid as u8,
                0xF0,
                0x00,
            ],
        )
    }

    #[derive(Default)]
    struct CaptureSink {
        caps: Vec<Caps>,
        frames: Vec<Vec<u8>>,
        pts_ns: Vec<u64>,
        segments: Vec<Segment>,
        flushes: usize,
        eos: bool,
    }
    impl OutputSink for CaptureSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                match packet {
                    PipelinePacket::DataFrame(f) => {
                        if let Some(s) = f.domain.as_system_slice() {
                            self.frames.push(s.to_vec());
                        }
                        self.pts_ns.push(f.timing.pts_ns);
                    }
                    PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
                    PipelinePacket::Segment(seg) => self.segments.push(seg),
                    PipelinePacket::Flush => self.flushes += 1,
                    PipelinePacket::Eos => self.eos = true,
                    _ => {}
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    #[test]
    fn caps_byte_stream_in_h264_out() {
        let d = TsDemux::new();
        assert!(d.intercept_caps(&input_caps()).is_ok());
        // A non-TS byte stream / other caps is rejected.
        let raw = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(2),
            height: Dim::Fixed(2),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert!(d.intercept_caps(&raw).is_err());
    }

    #[tokio::test]
    async fn demuxes_h264_frames_from_ts_bytes() {
        let es_pid = 0x0100;
        let mut d = TsDemux::new();
        d.configure_pipeline(&input_caps()).unwrap();

        // Build a TS byte stream: PAT, PMT, then two H.264 access units, each its
        // own PES (PUSI). The first flushes when the second's PES starts; the
        // second flushes on EOS.
        let au0 = [0u8, 0, 0, 1, 0x65, 0xAA];
        let au1 = [0u8, 0, 0, 1, 0x41, 0xBB, 0xCC];
        let mut stream = Vec::new();
        stream.extend_from_slice(&pat(0x1000));
        stream.extend_from_slice(&pmt(es_pid));
        stream.extend_from_slice(&ts_packet(es_pid, true, &pes(&au0)));
        stream.extend_from_slice(&ts_packet(es_pid, true, &pes(&au1)));

        let mut sink = CaptureSink::default();
        // Feed the whole stream as one System frame.
        let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
        d.process(PipelinePacket::Eos, &mut sink).await.unwrap();

        assert_eq!(sink.frames.len(), 2, "two H.264 access units demuxed");
        assert_eq!(
            sink.frames[0], au0,
            "first AU bytes intact (PES header stripped)"
        );
        assert_eq!(sink.frames[1], au1);
        assert!(
            !sink.eos,
            "EOS is forwarded by the runner's arm, not the element"
        );
    }

    /// Feed the whole stream as one frame, then EOS, capturing the output.
    async fn run_demux(d: &mut TsDemux, stream: &[u8], sink: &mut CaptureSink) {
        let frame = Frame::from_system_bytes(stream.to_vec(), FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), sink)
            .await
            .unwrap();
        d.process(PipelinePacket::Eos, sink).await.unwrap();
    }

    const RESTART_FRAME_TICKS: u64 = 3_000;
    const FIRST_SESSION_TICKS: u64 = 900_000;
    // a restarted origin starts its clock again, below where the first session stopped
    const SECOND_SESSION_TICKS: u64 = 90_000;

    // one access unit per frame period from `start_ticks`
    fn session(
        mut muxer: crate::mpegts::TsMuxer,
        start_ticks: u64,
        aus: &[Vec<u8>],
    ) -> PipelinePacket {
        let mut stream = Vec::new();
        for (frame, au) in (0..).zip(aus) {
            let pts = start_ticks + frame * RESTART_FRAME_TICKS;
            stream.extend(muxer.push_au(au, Some(pts), None, true));
        }
        PipelinePacket::DataFrame(Frame::from_system_bytes(stream, FrameTiming::default(), 0))
    }

    fn h264_session(start_ticks: u64, frames: u64) -> PipelinePacket {
        let aus: Vec<Vec<u8>> = (0..frames)
            .map(|frame| alloc::vec![0, 0, 0, 1, 0x65, frame as u8])
            .collect();
        session(
            crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264]),
            start_ticks,
            &aus,
        )
    }

    // the pts a demuxer reads back from `h264_session`, which adds the muxer's decoder delay
    fn session_pts_ns(start_ticks: u64, frames: u64) -> Vec<u64> {
        let delay = crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264]).decoder_delay_90khz();
        (0..frames)
            .map(|frame| ticks_90khz_to_ns(start_ticks + delay + frame * RESTART_FRAME_TICKS))
            .collect()
    }

    // the first session's two emitted frames, then the second session one frame gap after them
    fn continued_pts_ns() -> Vec<u64> {
        let first = session_pts_ns(FIRST_SESSION_TICKS, 2);
        let second = session_pts_ns(SECOND_SESSION_TICKS, 3);
        let resume_ns = first[1] + (first[1] - first[0]);
        let continued = second.iter().map(|pts| pts - second[0] + resume_ns);
        first.iter().copied().chain(continued).collect()
    }

    // the flush drops the first session's last unit, still waiting for the PES after it
    #[tokio::test]
    async fn a_restarted_source_continues_the_timeline() {
        let mut d = TsDemux::new();
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        for packet in [
            h264_session(FIRST_SESSION_TICKS, 3),
            PipelinePacket::Flush,
            h264_session(SECOND_SESSION_TICKS, 3),
            PipelinePacket::Eos,
        ] {
            d.process(packet, &mut sink).await.unwrap();
        }

        assert_eq!(sink.pts_ns, continued_pts_ns());
        let [opening, continued] = sink.segments.as_slice() else {
            panic!("one segment per session, got {:?}", sink.segments);
        };
        assert_eq!(continued, opening);
        assert_eq!(sink.flushes, 0, "the decoders keep their frames");
    }

    #[tokio::test]
    async fn an_upstream_seek_keeps_the_new_timestamps() {
        let mut d = TsDemux::new();
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        for packet in [
            h264_session(FIRST_SESSION_TICKS, 3),
            PipelinePacket::Flush,
            PipelinePacket::Segment(Segment::new()),
            h264_session(SECOND_SESSION_TICKS, 3),
            PipelinePacket::Eos,
        ] {
            d.process(packet, &mut sink).await.unwrap();
        }

        let mut expected = session_pts_ns(FIRST_SESSION_TICKS, 2);
        expected.extend(session_pts_ns(SECOND_SESSION_TICKS, 3));
        assert_eq!(sink.pts_ns, expected);
        assert_eq!(sink.flushes, 1);
    }

    #[tokio::test]
    async fn an_upstream_seek_keeps_its_segment() {
        const SEEK_STREAM_TIME_NS: i64 = 4_000_000_000;
        let mut d = TsDemux::new();
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        // starts past the session's first frame, which the sink then clips
        let seek_segment = Segment {
            start: session_pts_ns(SECOND_SESSION_TICKS, 2)[1],
            time: SEEK_STREAM_TIME_NS,
            ..Segment::new()
        };
        for packet in [
            h264_session(FIRST_SESSION_TICKS, 3),
            PipelinePacket::Flush,
            PipelinePacket::Segment(seek_segment),
            h264_session(SECOND_SESSION_TICKS, 3),
            PipelinePacket::Eos,
        ] {
            d.process(packet, &mut sink).await.unwrap();
        }

        let [_opening, after_seek] = sink.segments.as_slice() else {
            panic!(
                "the opening segment, then the seek's, got {:?}",
                sink.segments
            );
        };
        assert_eq!(*after_seek, seek_segment);
    }

    // an HLS discontinuity: the source's segment moves running time onto the new timestamps
    #[tokio::test]
    async fn a_discontinuity_keeps_the_sources_segment() {
        const DISCONTINUITY_STREAM_TIME_NS: u64 = 4_000_000_000;
        let mut d = TsDemux::new();
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        let discontinuity = Segment {
            base: DISCONTINUITY_STREAM_TIME_NS,
            start: session_pts_ns(SECOND_SESSION_TICKS, 1)[0],
            time: g2g_core::stream_time_ns(DISCONTINUITY_STREAM_TIME_NS),
            ..Segment::new()
        };
        for packet in [
            h264_session(FIRST_SESSION_TICKS, 3),
            PipelinePacket::Segment(discontinuity),
            h264_session(SECOND_SESSION_TICKS, 3),
            PipelinePacket::Eos,
        ] {
            d.process(packet, &mut sink).await.unwrap();
        }

        let [_opening, after] = sink.segments.as_slice() else {
            panic!(
                "the opening segment, then the source's, got {:?}",
                sink.segments
            );
        };
        assert_eq!(*after, discontinuity);
    }

    #[derive(Default)]
    struct PortCapture {
        frames: Vec<Vec<u8>>,
        pts_ns: Vec<u64>,
    }

    impl MultiOutputSink for PortCapture {
        fn port_count(&self) -> usize {
            1
        }

        fn poll_push_to(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            _port: usize,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
                if let Some(bytes) = frame.domain.as_system_slice() {
                    self.frames.push(bytes.to_vec());
                }
                self.pts_ns.push(frame.timing.pts_ns);
            }
            core::task::Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    async fn run_ports(
        demux: &mut TsDemuxN,
        packets: impl IntoIterator<Item = PipelinePacket>,
    ) -> Result<PortCapture, G2gError> {
        let mut sink = PortCapture::default();
        for packet in packets {
            MultiOutputElement::process(demux, packet, &mut sink).await?;
        }
        Ok(sink)
    }

    #[tokio::test]
    async fn a_restarted_source_continues_every_port_timeline() {
        let mut d = TsDemuxN::new(Vec::from([TsStream::H264]));
        let sink = run_ports(
            &mut d,
            [
                h264_session(FIRST_SESSION_TICKS, 3),
                PipelinePacket::Flush,
                h264_session(SECOND_SESSION_TICKS, 3),
                PipelinePacket::Eos,
            ],
        )
        .await
        .unwrap();

        assert_eq!(sink.pts_ns, continued_pts_ns());
    }

    // a 16x16, 25 fps sequence header, then a picture start code
    const MPEG2_SEQUENCE: [u8; 13] = [0, 0, 1, 0xB3, 0x01, 0x00, 0x10, 0x13, 0, 0, 1, 0x00, 0xAA];
    const MPEG2_PICTURE: [u8; 5] = [0, 0, 1, 0x00, 0xBB];

    // the flush drops each session's last unit, still waiting for the PES after it
    #[tokio::test]
    async fn a_restarted_mpeg2_port_tunes_in_again() {
        let mpeg2 = || crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_MPEG2_VIDEO]);
        let (sequence, picture) = (MPEG2_SEQUENCE.to_vec(), MPEG2_PICTURE.to_vec());
        let mut d = TsDemuxN::new(Vec::from([TsStream::Mpeg2]));
        let sink = run_ports(
            &mut d,
            [
                session(
                    mpeg2(),
                    FIRST_SESSION_TICKS,
                    &[sequence.clone(), picture.clone(), picture.clone()],
                ),
                PipelinePacket::Flush,
                session(
                    mpeg2(),
                    SECOND_SESSION_TICKS,
                    &[picture.clone(), sequence.clone(), picture.clone()],
                ),
                PipelinePacket::Eos,
            ],
        )
        .await
        .unwrap();

        assert_eq!(
            sink.frames,
            [sequence.clone(), picture.clone(), sequence, picture]
        );
    }

    #[tokio::test]
    async fn a_restarted_dvb_subtitle_port_sends_its_page_ids_again() {
        const SUBTITLING_TYPE: u8 = 0x10;
        let ids = crate::dvbsub::PageIds {
            composition: 1,
            ancillary: 2,
        };
        let dvbsub = || {
            let mut muxer = crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_PRIVATE_PES]);
            muxer.set_stream_subtitling(0, "eng", SUBTITLING_TYPE, ids);
            muxer
        };
        let display_sets = [
            alloc::vec![0x0F, 0x10, 0x00, 0x01],
            alloc::vec![0x0F, 0x10, 0x00, 0x02],
        ];
        let mut d = TsDemuxN::new(Vec::from([TsStream::DvbSub]));
        let sink = run_ports(
            &mut d,
            [
                session(dvbsub(), FIRST_SESSION_TICKS, &display_sets),
                PipelinePacket::Flush,
                session(dvbsub(), SECOND_SESSION_TICKS, &display_sets),
                PipelinePacket::Eos,
            ],
        )
        .await
        .unwrap();

        let page_ids = crate::dvbsub::page_id_blob(ids, SUBTITLING_TYPE).to_vec();
        assert_eq!(sink.frames.len(), 6, "page ids and two sets, twice");
        assert_eq!(sink.frames[0], page_ids);
        assert_eq!(sink.frames[3], page_ids);
    }

    #[tokio::test]
    async fn a_pid_carrying_another_codec_fails_the_run() {
        const VIDEO_PID: u16 = 0x0100;
        const AUDIO_PID: u16 = 0x0101;
        let mut stream = Vec::new();
        stream.extend_from_slice(&pat(0x1000));
        stream.extend_from_slice(&pmt2(
            VIDEO_PID,
            STREAM_TYPE_H264,
            AUDIO_PID,
            STREAM_TYPE_AAC,
        ));
        stream.extend_from_slice(&ts_packet(
            VIDEO_PID,
            true,
            &pes_id(0xE0, &[0, 0, 0, 1, 0x65]),
        ));

        let mut d = TsDemuxN::new(Vec::from([TsStream::Aac]));
        d.set_property("pid", PropValue::Uint(VIDEO_PID.into()))
            .unwrap();
        let ran = run_ports(
            &mut d,
            [
                PipelinePacket::DataFrame(Frame::from_system_bytes(
                    stream,
                    FrameTiming::default(),
                    0,
                )),
                PipelinePacket::Eos,
            ],
        )
        .await;
        assert!(matches!(ran, Err(G2gError::CapsMismatch)));
    }

    // the PID `h264_session` muxes its track on
    const TRACK_PID: u16 = crate::mpegts::MUX_ES_PID;
    const MOVED_TRACK_PID: u16 = TRACK_PID + 1;

    // the port a playbin fan-out builds for a probed H.264 track
    fn probed_track_port() -> TsDemuxN {
        TsDemuxN::from_stream_infos(&[TsStreamInfo {
            stream: TsStream::H264,
            caps: output_caps(TsStream::H264),
            video: true,
            pid: TRACK_PID,
            encrypted: false,
        }])
    }

    fn two_units(pmt: Vec<u8>, pid: u16, stream_id: u8, units: [&[u8]; 2]) -> PipelinePacket {
        let mut stream = pat(0x1000);
        stream.extend_from_slice(&pmt);
        for unit in units {
            stream.extend_from_slice(&ts_packet(pid, true, &pes_id(stream_id, unit)));
        }
        PipelinePacket::DataFrame(Frame::from_system_bytes(stream, FrameTiming::default(), 0))
    }

    const H264_AU: [u8; 5] = [0, 0, 0, 1, 0x65];

    #[tokio::test]
    async fn a_probed_track_port_ends_cleanly_without_data() {
        let ran = run_ports(&mut probed_track_port(), [PipelinePacket::Eos]).await;
        assert!(ran.is_ok(), "{:?}", ran.err());
    }

    // the flush drops the first session's last unit, still waiting for the PES after it
    #[tokio::test]
    async fn a_probed_track_port_stays_dark_when_a_restart_moves_its_pid() {
        let sink = run_ports(
            &mut probed_track_port(),
            [
                h264_session(FIRST_SESSION_TICKS, 3),
                PipelinePacket::Flush,
                two_units(
                    pmt(MOVED_TRACK_PID),
                    MOVED_TRACK_PID,
                    0xE0,
                    [&H264_AU, &H264_AU],
                ),
                PipelinePacket::Eos,
            ],
        )
        .await
        .unwrap();
        assert_eq!(sink.pts_ns, session_pts_ns(FIRST_SESSION_TICKS, 2));
    }

    fn encrypted_h264_units() -> PipelinePacket {
        const PES_LEN: usize = 100;
        let mut unit = H264_AU.to_vec();
        unit.resize(PES_LEN, 0xAB);
        two_units(
            pmt2(
                TRACK_PID,
                crate::mpegts::STREAM_TYPE_SAMPLE_AES_H264,
                TRACK_PID + 1,
                STREAM_TYPE_AAC,
            ),
            TRACK_PID,
            0xE0,
            [&unit, &unit],
        )
    }

    #[tokio::test]
    async fn an_encrypted_unit_without_a_key_fails_the_run() {
        let mut video = TsDemuxN::new(Vec::from([TsStream::H264]));
        assert!(
            run_ports(&mut video, [encrypted_h264_units(), PipelinePacket::Eos])
                .await
                .is_err()
        );
        // the clear stream beside it still plays
        let mut audio = TsDemuxN::new(Vec::from([TsStream::Aac]));
        assert!(
            run_ports(&mut audio, [encrypted_h264_units(), PipelinePacket::Eos])
                .await
                .is_ok()
        );
    }

    async fn run_a_restart_that_lists_the_track_pid_as_aac(
        demux: &mut TsDemuxN,
    ) -> Result<PortCapture, G2gError> {
        const ADTS: [u8; 4] = [0xFF, 0xF1, 0x50, 0x80];
        run_ports(
            demux,
            [
                h264_session(FIRST_SESSION_TICKS, 3),
                PipelinePacket::Flush,
                two_units(
                    pmt2(
                        MOVED_TRACK_PID,
                        STREAM_TYPE_H264,
                        TRACK_PID,
                        STREAM_TYPE_AAC,
                    ),
                    TRACK_PID,
                    0xC0,
                    [&ADTS, &ADTS],
                ),
                PipelinePacket::Eos,
            ],
        )
        .await
    }

    #[tokio::test]
    async fn a_probed_track_port_survives_a_restart_that_lists_its_pid_as_another_codec() {
        let ran = run_a_restart_that_lists_the_track_pid_as_aac(&mut probed_track_port()).await;
        assert!(ran.is_ok(), "{:?}", ran.err());
    }

    #[tokio::test]
    async fn setting_a_probed_port_the_pid_it_reads_back_keeps_it_routing() {
        let mut demux = probed_track_port();
        let pid = demux
            .get_property("pid")
            .expect("a one-port demuxer has a pid");
        demux.set_property("pid", pid).unwrap();
        let ran = run_a_restart_that_lists_the_track_pid_as_aac(&mut demux).await;
        assert!(ran.is_ok(), "{:?}", ran.err());
    }

    #[test]
    #[should_panic(expected = "a one-port element is a demuxer with caps for port 0 alone")]
    fn a_one_port_demuxer_rejects_a_second_port() {
        let _ = TsDemux::new().map(|_| TsDemuxN::new(Vec::from([TsStream::H264, TsStream::Aac])));
    }

    #[tokio::test]
    async fn open_gop_b_frames_before_the_first_i_frame_stay_in_the_segment() {
        const FRAME_TICKS: u64 = 3_600;
        const START_TICKS: u64 = 900_000;
        let mut m = crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264]);
        let mut stream = m.push_au(
            &[0, 0, 0, 1, 0x65, 0x11],
            Some(START_TICKS + 3 * FRAME_TICKS),
            Some(START_TICKS + FRAME_TICKS),
            true,
        );
        for frame in [1, 2] {
            let pts = START_TICKS + frame * FRAME_TICKS;
            stream.extend(m.push_au(&[0, 0, 0, 1, 0x01, 0x22], Some(pts), None, false));
        }

        let mut d = TsDemux::new();
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &stream, &mut sink).await;
        assert_eq!(sink.pts_ns.len(), 3);
        // the first B frame presents at the I frame's DTS
        let first_pts_ns = *sink.pts_ns.iter().min().expect("pictures came out");
        assert!(
            sink.segments.iter().all(|seg| seg.start == first_pts_ns),
            "every segment opens at the first DTS: {:?}",
            sink.segments
        );
        let seg = sink.segments.last().expect("a stream-start segment");
        assert_eq!(
            seg.to_stream_time(first_pts_ns),
            Some(0),
            "the B frame presenting first reads 0"
        );
        assert!(
            sink.pts_ns.iter().all(|&pts| seg.presents(pts)),
            "every picture presents inside {seg:?}: {:?}",
            sink.pts_ns
        );
    }

    const FIRST_AAC_PID: u16 = 0x0101;
    const SECOND_AAC_PID: u16 = 0x0102;
    const FIRST_AAC: [u8; 6] = [0xFF, 0xF1, 0x50, 0x80, 0x01, 0x23];
    const SECOND_AAC: [u8; 6] = [0xFF, 0xF1, 0x50, 0x80, 0x02, 0x45];

    // two AAC tracks, the second PID's units around the first's
    fn two_aac_tracks() -> Vec<u8> {
        let mut stream = Vec::new();
        stream.extend_from_slice(&pat(0x1000));
        stream.extend_from_slice(&pmt2(
            FIRST_AAC_PID,
            STREAM_TYPE_AAC,
            SECOND_AAC_PID,
            STREAM_TYPE_AAC,
        ));
        for (pid, unit) in [
            (SECOND_AAC_PID, SECOND_AAC),
            (FIRST_AAC_PID, FIRST_AAC),
            (SECOND_AAC_PID, SECOND_AAC),
        ] {
            stream.extend_from_slice(&ts_packet(pid, true, &pes_id(0xC0, &unit)));
        }
        stream
    }

    #[tokio::test]
    async fn forwards_only_the_first_pmt_stream_of_the_selected_codec() {
        let mut d = TsDemux::new().with_stream(TsStream::Aac);
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &two_aac_tracks(), &mut sink).await;
        assert_eq!(sink.frames, alloc::vec![FIRST_AAC.to_vec()]);
    }

    #[tokio::test]
    async fn pid_picks_a_track_among_those_of_the_selected_codec() {
        let mut d = TsDemux::new().with_stream(TsStream::Aac);
        d.set_property("pid", PropValue::Uint(SECOND_AAC_PID.into()))
            .unwrap();
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &two_aac_tracks(), &mut sink).await;
        assert_eq!(sink.frames, alloc::vec![SECOND_AAC.to_vec(); 2]);
    }

    // a PMT naming each (stream_type, pid, descriptors) entry in order, PCR on the first
    fn pmt_entries(entries: &[(u8, u16, &[u8])]) -> Vec<u8> {
        pmt_of_program(&[], entries)
    }

    fn pmt_of_program(program_descriptors: &[u8], entries: &[(u8, u16, &[u8])]) -> Vec<u8> {
        let pcr_pid = entries[0].1;
        let mut body = alloc::vec![
            0x00,
            0x01,
            0xC1,
            0x00,
            0x00,
            0xE0 | (pcr_pid >> 8) as u8 & 0x1F,
            pcr_pid as u8,
            0xF0,
            program_descriptors.len() as u8,
        ];
        body.extend_from_slice(program_descriptors);
        for (stream_type, pid, descriptors) in entries {
            body.extend_from_slice(&[
                *stream_type,
                0xE0 | (pid >> 8) as u8 & 0x1F,
                *pid as u8,
                0xF0 | (descriptors.len() >> 8) as u8 & 0x0F,
                descriptors.len() as u8,
            ]);
            body.extend_from_slice(descriptors);
        }
        psi(0x1000, 0x02, &body)
    }

    #[test]
    fn a_descriptor_marks_a_private_pes_as_eac3_or_dts() {
        const AUDIO_PID: u16 = 0x0134;
        let eac3_descriptor = [crate::mpegts::DESC_TAG_EAC3, 1, 0x00];
        let dts_descriptor = [crate::mpegts::DESC_TAG_DTS, 5, 0x35, 0xC1, 0xFC, 0x0A, 0x40];
        for (descriptor, expected) in [
            (eac3_descriptor.as_slice(), TsStream::Eac3),
            (&dts_descriptor, TsStream::Dts),
            (b"\x05\x04DTS2", TsStream::Dts),
        ] {
            let mut stream = pat(0x1000).to_vec();
            stream.extend_from_slice(&pmt_entries(&[(
                STREAM_TYPE_PRIVATE_PES,
                AUDIO_PID,
                descriptor,
            )]));
            let mut probe = TsDemuxer::new();
            for packet in stream.chunks(TS_PACKET_LEN) {
                probe.push_packet(packet);
            }
            let streams: Vec<TsStream> = forwardable_streams(&mut probe)
                .iter()
                .map(|info| info.stream)
                .collect();
            assert_eq!(streams, alloc::vec![expected]);
        }
    }

    #[test]
    fn stream_type_0x82_is_dts_unless_a_registration_says_otherwise() {
        const DTS_OR_SUBTITLES: u8 = 0x82;
        const PID: u16 = 0x0134;
        let is_dts = |program_descriptors: &[u8], stream_descriptors: &[u8]| {
            let entry = (DTS_OR_SUBTITLES, PID, stream_descriptors);
            let mut probe = TsDemuxer::new();
            probe.push_packet(&pat(0x1000));
            probe.push_packet(&pmt_of_program(program_descriptors, &[entry]));
            assert_eq!(probe.streams().len(), 1);
            !forwardable_streams(&mut probe).is_empty()
        };
        assert!(is_dts(&[], &[]), "ffmpeg's PMT");
        assert!(is_dts(b"\x05\x04HDMV", &[]));
        assert!(is_dts(b"\x05\x04GA94\x05\x04HDMV", &[]));
        assert!(is_dts(b"\x05\x04GA94", b"\x05\x04DTS1"));
        for registration in [b"GA94", b"SCTE", b"CUEI"] {
            let descriptor = [b"\x05\x04".as_slice(), registration].concat();
            assert!(!is_dts(&descriptor, &[]));
            assert!(!is_dts(&[], &descriptor));
        }
    }

    #[tokio::test]
    async fn dolbys_ac4_descriptor_marks_a_private_pes_as_ac4() {
        const AC4_PID: u16 = 0x0101;
        const PRIVATE_STREAM_1: u8 = 0xBD;
        // the ES info of the transport streams in Dolby's AC-4 Online Delivery Kit
        let descriptor = [0x7F, 0x02, 0x15, 0x00];
        let sync_frame = [0xAC, 0x40, 0x00, 0x02, 0xBF, 0xCE];
        let mut stream = pat(0x1000).to_vec();
        stream.extend_from_slice(&pmt_entries(&[(
            STREAM_TYPE_PRIVATE_PES,
            AC4_PID,
            &descriptor,
        )]));
        stream.extend_from_slice(&ts_packet(
            AC4_PID,
            true,
            &pes_id(PRIVATE_STREAM_1, &sync_frame),
        ));
        let mut demuxer = TsDemux::new().with_stream(TsStream::Ac4);
        demuxer.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut demuxer, &stream, &mut sink).await;
        assert_eq!(sink.frames, alloc::vec![sync_frame.to_vec()]);
    }

    #[tokio::test]
    async fn a_pid_listed_twice_in_the_pmt_takes_its_last_entry() {
        const AC3_PID: u16 = 0x0134;
        const PRIVATE_STREAM_1: u8 = 0xBD;
        let ac3_descriptor = [crate::mpegts::DESC_TAG_AC3, 1, 0x00];
        let syncframe = [0x0Bu8, 0x77, 0x12, 0x34];
        let mut stream = Vec::new();
        stream.extend_from_slice(&pat(0x1000));
        stream.extend_from_slice(&pmt_entries(&[
            (STREAM_TYPE_MPEG2_AUDIO, AC3_PID, &[]),
            (STREAM_TYPE_PRIVATE_PES, AC3_PID, &ac3_descriptor),
        ]));
        stream.extend_from_slice(&ts_packet(
            AC3_PID,
            true,
            &pes_id(PRIVATE_STREAM_1, &syncframe),
        ));

        let mut probe = TsDemuxer::new();
        for packet in stream.chunks(TS_PACKET_LEN) {
            probe.push_packet(packet);
        }
        let streams: Vec<TsStream> = forwardable_streams(&mut probe)
            .iter()
            .map(|info| info.stream)
            .collect();
        assert_eq!(streams, alloc::vec![TsStream::Ac3]);

        let mut d = TsDemux::new().with_stream(TsStream::Ac3);
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &stream, &mut sink).await;
        assert_eq!(sink.frames, alloc::vec![syncframe.to_vec()]);
    }

    // tools/jpegxs-fixtures.sh: SvtJpegxsEncApp, 96x48 8-bit 4:2:2 at 25 fps, three frames
    const JPEG_XS_FIXTURE: &[u8] =
        include_bytes!("../tests/fixtures/jpegxs_96x48_i422_3frames.jxs");
    const JPEG_XS_CODESTREAM_START: [u8; 4] = [0xFF, 0x10, 0xFF, 0x50];

    fn jpeg_xs_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::JpegXs,
            width: Dim::Fixed(96),
            height: Dim::Fixed(48),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn jpeg_xs_frames() -> Vec<Vec<u8>> {
        let starts: Vec<usize> = JPEG_XS_FIXTURE
            .windows(JPEG_XS_CODESTREAM_START.len())
            .enumerate()
            .filter(|(_, window)| *window == JPEG_XS_CODESTREAM_START)
            .map(|(at, _)| at)
            .chain([JPEG_XS_FIXTURE.len()])
            .collect();
        starts
            .windows(2)
            .map(|span| JPEG_XS_FIXTURE[span[0]..span[1]].to_vec())
            .collect()
    }

    async fn ts_of_jpeg_xs_frames() -> Vec<u8> {
        use g2g_core::MultiInputElement;
        const FRAME_NS: u64 = 40_000_000;
        let mut mux = crate::tsmuxn::TsMux::new(1);
        mux.configure_pipeline(0, &jpeg_xs_caps()).unwrap();
        let mut sink = CaptureSink::default();
        for (index, codestream) in jpeg_xs_frames().into_iter().enumerate() {
            let frame = Frame::from_system_bytes(
                codestream,
                FrameTiming {
                    pts_ns: index as u64 * FRAME_NS,
                    keyframe: true,
                    ..FrameTiming::default()
                },
                index as u64,
            );
            mux.process(0, PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        sink.frames.concat()
    }

    async fn demux_jpeg_xs(ts: &[u8]) -> CaptureSink {
        let mut d = TsDemux::new().with_stream(TsStream::JpegXs);
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, ts, &mut sink).await;
        sink
    }

    #[tokio::test]
    async fn jpeg_xs_round_trips_with_its_descriptor_caps() {
        let frames = jpeg_xs_frames();
        assert!(frames.len() > 1, "the fixture holds several codestreams");
        let sink = demux_jpeg_xs(&ts_of_jpeg_xs_frames().await).await;
        assert_eq!(sink.caps, [jpeg_xs_caps()]);
        assert_eq!(sink.frames, frames);
    }

    // two ID3v2.4 tags of the same length, so gst's filesrc blocksize splits them
    fn id3_tags() -> Vec<Vec<u8>> {
        ["one", "two"]
            .into_iter()
            .map(|title| {
                let tags: g2g_core::TagList =
                    [g2g_core::Tag::Title(title.into())].into_iter().collect();
                crate::id3::write_id3v2(&tags, 4)
            })
            .collect()
    }

    async fn ts_of_id3_tags() -> Vec<u8> {
        use g2g_core::MultiInputElement;
        const TAG_INTERVAL_NS: u64 = 1_000_000_000;
        let mut mux = crate::tsmuxn::TsMux::new(1);
        mux.configure_pipeline(0, &Caps::Id3).unwrap();
        let mut sink = CaptureSink::default();
        for (index, tag) in id3_tags().into_iter().enumerate() {
            let frame = Frame::from_system_bytes(
                tag,
                FrameTiming {
                    pts_ns: index as u64 * TAG_INTERVAL_NS,
                    keyframe: true,
                    ..FrameTiming::default()
                },
                index as u64,
            );
            mux.process(0, PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        sink.frames.concat()
    }

    async fn demux_id3(ts: &[u8]) -> CaptureSink {
        let mut d = TsDemux::new().with_stream(TsStream::Id3);
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, ts, &mut sink).await;
        sink
    }

    #[cfg(feature = "std")]
    #[tokio::test]
    #[ignore = "needs gst-launch-1.0 1.26 or later, writes temp files"]
    async fn gst_tsdemux_reads_our_id3_stream() {
        let dir = std::env::temp_dir().join("g2g-ts-id3-to-gst");
        std::fs::create_dir_all(&dir).unwrap();
        let ts = dir.join("g2g.ts");
        let out = dir.join("gst.id3");
        std::fs::write(&ts, ts_of_id3_tags().await).unwrap();
        let src = alloc::format!("location={}", ts.display());
        let sink = alloc::format!("location={}", out.display());
        crate::testutil::gst_launch(&[
            "-q",
            "filesrc",
            &src,
            "!",
            "tsdemux",
            "!",
            "meta/x-id3",
            "!",
            "filesink",
            &sink,
        ]);
        assert_eq!(std::fs::read(&out).unwrap(), id3_tags().concat());
    }

    #[cfg(feature = "std")]
    #[tokio::test]
    #[ignore = "needs gst-launch-1.0 1.26 or later, writes temp files"]
    async fn we_read_gst_mpegtsmux_id3() {
        let dir = std::env::temp_dir().join("g2g-ts-id3-from-gst");
        std::fs::create_dir_all(&dir).unwrap();
        let tags = id3_tags();
        let input = dir.join("in.id3");
        let ts = dir.join("gst.ts");
        std::fs::write(&input, tags.concat()).unwrap();
        let src = alloc::format!("location={}", input.display());
        let blocksize = alloc::format!("blocksize={}", tags[0].len());
        let sink = alloc::format!("location={}", ts.display());
        crate::testutil::gst_launch(&[
            "-q",
            "filesrc",
            &src,
            &blocksize,
            "do-timestamp=true",
            "!",
            "meta/x-id3,parsed=true",
            "!",
            "mpegtsmux",
            "!",
            "filesink",
            &sink,
        ]);
        let demuxed = demux_id3(&std::fs::read(&ts).unwrap()).await;
        assert_eq!(demuxed.caps, [Caps::Id3]);
        assert_eq!(demuxed.frames, tags);
    }

    #[tokio::test]
    async fn id3_round_trips_through_the_mux() {
        let demuxed = demux_id3(&ts_of_id3_tags().await).await;
        assert_eq!(demuxed.caps, [Caps::Id3]);
        assert_eq!(demuxed.frames, id3_tags());
    }

    #[cfg(feature = "std")]
    const GST_JPEG_XS_CAPS: &str = "image/x-jxsc,width=96,height=48,framerate=25/1,sampling=YCbCr-4:2:2,depth=8,interlace-mode=progressive";

    #[cfg(feature = "std")]
    #[tokio::test]
    #[ignore = "needs gst-launch-1.0 1.26 or later, writes temp files"]
    async fn gst_tsdemux_reads_our_jpeg_xs_stream() {
        let dir = std::env::temp_dir().join("g2g-ts-jpegxs-to-gst");
        std::fs::create_dir_all(&dir).unwrap();
        let ts = dir.join("g2g.ts");
        let out = dir.join("gst.jxs");
        std::fs::write(&ts, ts_of_jpeg_xs_frames().await).unwrap();
        let src = alloc::format!("location={}", ts.display());
        let sink = alloc::format!("location={}", out.display());
        crate::testutil::gst_launch(&[
            "-q",
            "filesrc",
            &src,
            "!",
            "tsdemux",
            "!",
            GST_JPEG_XS_CAPS,
            "!",
            "filesink",
            &sink,
        ]);
        assert_eq!(std::fs::read(&out).unwrap(), JPEG_XS_FIXTURE);
    }

    #[cfg(feature = "std")]
    #[tokio::test]
    #[ignore = "needs gst-launch-1.0 1.26 or later, writes temp files"]
    async fn we_read_gst_mpegtsmux_jpeg_xs() {
        let dir = std::env::temp_dir().join("g2g-ts-jpegxs-from-gst");
        std::fs::create_dir_all(&dir).unwrap();
        let fixture = dir.join("in.jxs");
        let ts = dir.join("gst.ts");
        std::fs::write(&fixture, JPEG_XS_FIXTURE).unwrap();
        let frames = jpeg_xs_frames();
        let src = alloc::format!("location={}", fixture.display());
        let blocksize = alloc::format!("blocksize={}", frames[0].len());
        let caps = alloc::format!(
            "{GST_JPEG_XS_CAPS},alignment=frame,codestream-length={}",
            frames[0].len()
        );
        let sink = alloc::format!("location={}", ts.display());
        crate::testutil::gst_launch(&[
            "-q",
            "filesrc",
            &src,
            &blocksize,
            "do-timestamp=true",
            "!",
            &caps,
            "!",
            "mpegtsmux",
            "!",
            "filesink",
            &sink,
        ]);
        let demuxed = demux_jpeg_xs(&std::fs::read(&ts).unwrap()).await;
        assert_eq!(demuxed.caps, [jpeg_xs_caps()]);
        assert_eq!(demuxed.frames, frames);
    }

    #[tokio::test]
    async fn st2038_selects_the_vanc_stream_beside_video() {
        const ANC: [u8; 6] = [0x00, 0x02, 0x40, 0x00, 0x18, 0x5A];
        let mut m =
            crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_PRIVATE_PES]);
        m.set_stream_st2038(1);
        let mut stream = m.push_au_on(0, &[0, 0, 0, 1, 0x65, 0x11], Some(900_000), None, true);
        stream.extend(m.push_au_on(1, &ANC, Some(900_000), None, false));

        assert_eq!(output_caps(TsStream::St2038), st2038_caps());
        let mut d = TsDemux::new().with_stream(TsStream::St2038);
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &stream, &mut sink).await;
        assert_eq!(sink.frames, alloc::vec![ANC.to_vec()]);
    }

    #[tokio::test]
    async fn an_unstamped_unit_has_no_pts() {
        const ANC: [u8; 6] = [0x00, 0x02, 0x40, 0x00, 0x18, 0x5A];
        const LATER_ANC: [u8; 6] = [0x00, 0x02, 0x40, 0x00, 0x18, 0x5B];
        let mut m =
            crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_PRIVATE_PES]);
        m.set_stream_st2038(1);
        let mut stream = m.push_au_on(1, &ANC, None, None, false);
        stream.extend(m.push_au_on(0, &[0, 0, 0, 1, 0x65, 0x11], Some(900_000), None, true));
        stream.extend(m.push_au_on(1, &LATER_ANC, None, None, false));

        let mut d = TsDemux::new().with_stream(TsStream::St2038);
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &stream, &mut sink).await;
        assert_eq!(
            sink.frames,
            [ANC.to_vec(), LATER_ANC.to_vec()],
            "the unit ahead of the first timestamp waits for it"
        );
        assert_eq!(sink.pts_ns, [FrameTiming::PTS_NONE, FrameTiming::PTS_NONE]);
        let delay = crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264]).decoder_delay_90khz();
        let video_pts_ns = ticks_90khz_to_ns(900_000 + delay);
        assert_eq!(
            sink.segments[0].start, video_pts_ns,
            "the held unit opens the segment where the stamp does"
        );
    }

    /// The one-port demuxer posts the tags a transport stream carries:
    /// the SDT service text once as a `Tag`, each PMT language as a `StreamTag` on
    /// its stream's collection id. Re-feeding the same stream posts nothing more.
    #[tokio::test]
    async fn posts_service_and_language_tags_on_the_bus() {
        use g2g_core::Bus;
        let mut m = crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264]);
        m.set_service("News One", "G2G Broadcasting");
        m.set_stream_language(0, "eng");
        let mut stream = m.push_au(&[0, 0, 0, 1, 0x65, 0x11], Some(900_000), None, false);
        stream.extend(m.push_au(&[0, 0, 0, 1, 0x41, 0x22], Some(903_000), None, false));

        let (bus, handle) = Bus::new(16);
        let mut d = TsDemux::new().with_bus(handle);
        d.configure_pipeline(&input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &stream, &mut sink).await;
        run_demux(&mut d, &stream, &mut sink).await; // the tables repeat, the tags do not
        assert_eq!(sink.frames.len(), 4, "both feeds' AUs still come out");

        let (mut global, mut per_stream) = (Vec::new(), Vec::new());
        while let Some(msg) = bus.try_recv() {
            match msg {
                BusMessage::Tag { tags, program } => global.push((program, tags)),
                BusMessage::StreamTag { stream_id, tags } => per_stream.push((stream_id, tags)),
                _ => {}
            }
        }
        assert_eq!(global.len(), 1, "the service text posts once");
        assert_eq!(global[0].0, Some(1), "scoped to the program it names");
        assert_eq!(
            global[0].1.tags(),
            &[
                Tag::Title("News One".into()),
                Tag::Other {
                    key: TAG_KEY_SERVICE_PROVIDER.into(),
                    value: "G2G Broadcasting".into()
                }
            ]
        );
        assert_eq!(per_stream.len(), 1, "one language, posted once");
        assert_eq!(per_stream[0].0, "mpegts-pid-256");
        assert_eq!(per_stream[0].1.tags(), &[Tag::Language("eng".into())]);
    }

    #[tokio::test]
    async fn selects_audio_or_video_from_a_multiplex() {
        let v_pid = 0x0100u16;
        let a_pid = 0x0101u16;
        // PAT, a 2-stream PMT (H.264 video + AAC audio), then interleaved access
        // units, each its own PES. The same bytes feed two demuxers that pick
        // apart the multiplex: one the video, one the audio.
        let v0 = [0u8, 0, 0, 1, 0x65, 0x11];
        let v1 = [0u8, 0, 0, 1, 0x41, 0x22];
        let a0 = [0xFFu8, 0xF1, 0x50, 0x80, 0x01, 0x23];
        let a1 = [0xFFu8, 0xF1, 0x50, 0x80, 0x02, 0x45];
        let mut stream = Vec::new();
        stream.extend_from_slice(&pat(0x1000));
        stream.extend_from_slice(&pmt2(v_pid, STREAM_TYPE_H264, a_pid, STREAM_TYPE_AAC));
        stream.extend_from_slice(&ts_packet(v_pid, true, &pes_id(0xE0, &v0)));
        stream.extend_from_slice(&ts_packet(a_pid, true, &pes_id(0xC0, &a0)));
        stream.extend_from_slice(&ts_packet(v_pid, true, &pes_id(0xE0, &v1)));
        stream.extend_from_slice(&ts_packet(a_pid, true, &pes_id(0xC0, &a1)));

        // Default selects H.264: only the two video AUs come out.
        let mut video = TsDemux::new();
        video.configure_pipeline(&input_caps()).unwrap();
        let mut vsink = CaptureSink::default();
        run_demux(&mut video, &stream, &mut vsink).await;
        assert_eq!(
            vsink.frames,
            alloc::vec![v0.to_vec(), v1.to_vec()],
            "video only"
        );

        // stream=aac selects AAC: only the two audio AUs come out (ADTS payload).
        let mut audio = TsDemux::new().with_stream(TsStream::Aac);
        audio.configure_pipeline(&input_caps()).unwrap();
        let mut asink = CaptureSink::default();
        run_demux(&mut audio, &stream, &mut asink).await;
        assert_eq!(
            asink.frames,
            alloc::vec![a0.to_vec(), a1.to_vec()],
            "audio only"
        );
    }

    #[test]
    fn program_number_property_round_trips() {
        let mut d = TsDemux::new();
        // The default is -1: the first program in PAT order.
        assert_eq!(d.get_property("program-number"), Some(PropValue::Int(-1)));
        d.set_property("program-number", PropValue::Int(2)).unwrap();
        assert_eq!(d.get_property("program-number"), Some(PropValue::Int(2)));
        // -1 resets to the first-program default.
        d.set_property("program-number", PropValue::Int(-1))
            .unwrap();
        assert_eq!(d.get_property("program-number"), Some(PropValue::Int(-1)));
        // A negative other than -1 is rejected (leaving the value unchanged).
        assert_eq!(
            d.set_property("program-number", PropValue::Int(-2)),
            Err(PropError::Value)
        );
        assert_eq!(d.get_property("program-number"), Some(PropValue::Int(-1)));
        // The builder round-trips too.
        let d2 = TsDemux::new().with_program_number(Some(5));
        assert_eq!(d2.get_property("program-number"), Some(PropValue::Int(5)));
    }

    #[test]
    fn output_caps_track_the_selection() {
        assert!(matches!(
            output_caps(TsStream::H264),
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            }
        ));
        assert!(matches!(
            output_caps(TsStream::H265),
            Caps::CompressedVideo {
                codec: VideoCodec::H265,
                ..
            }
        ));
        assert!(matches!(
            output_caps(TsStream::Aac),
            Caps::Audio {
                format: AudioFormat::Aac,
                ..
            }
        ));
    }

    #[test]
    fn stream_property_round_trips_and_drives_output() {
        let mut d = TsDemux::new();
        assert_eq!(
            d.get_property("stream"),
            Some(PropValue::Str("h264".into()))
        );

        d.set_property("stream", PropValue::Str("mp3".into()))
            .unwrap();
        assert_eq!(d.get_property("stream"), Some(PropValue::Str("mp2".into())));

        d.set_property("stream", PropValue::Str("aac".into()))
            .unwrap();
        assert_eq!(d.get_property("stream"), Some(PropValue::Str("aac".into())));

        // An unsupported codec name is rejected (leaving the selection unchanged).
        assert_eq!(
            d.set_property("stream", PropValue::Str("vp9".into())),
            Err(PropError::Value)
        );
        assert_eq!(d.get_property("stream"), Some(PropValue::Str("aac".into())));

        // DerivedOutput now maps the TS byte stream to AAC audio.
        let CapsConstraint::DerivedOutput(f) = d.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let out = f(&input_caps());
        assert!(matches!(
            out.alternatives(),
            [Caps::Audio {
                format: AudioFormat::Aac,
                ..
            }]
        ));
    }

    fn probed_video_caps(stream: &[u8]) -> Caps {
        let mut demux = TsDemuxer::new();
        TsPacketSplitter::new().push(stream, &mut demux);
        probe_streams(&mut demux)
            .forwardable
            .into_iter()
            .find(|info| info.video)
            .expect("a video stream")
            .caps
    }

    #[test]
    fn probing_reads_the_video_picture_size_from_its_sps() {
        const H264_FIXTURE_SIZE: (u32, u32) = (160, 120);
        const H265_FIXTURE_SIZE: (u32, u32) = (3840, 2160);
        for (stream, (width, height)) in [
            (
                include_bytes!("../tests/fixtures/av_h264_aac44100.ts").as_slice(),
                H264_FIXTURE_SIZE,
            ),
            (
                include_bytes!("../tests/fixtures/h265_3840x2160.ts").as_slice(),
                H265_FIXTURE_SIZE,
            ),
        ] {
            let caps = probed_video_caps(stream);
            let (probed_width, probed_height, _) = caps.dims().expect("video caps");
            assert_eq!(
                (probed_width, probed_height),
                (&Dim::Fixed(width), &Dim::Fixed(height))
            );
        }
    }

    #[test]
    fn probing_video_without_an_sps_keeps_the_placeholder_size() {
        let mut muxer = crate::mpegts::TsMuxer::with_streams(&[STREAM_TYPE_H264]);
        let mut stream = muxer.push_au(&[0, 0, 0, 1, 0x65, 0x11], None, None, true);
        stream.extend(muxer.push_au(&[0, 0, 0, 1, 0x01, 0x22], None, None, false));
        assert_eq!(probed_video_caps(&stream), output_caps(TsStream::H264));
    }
}
