// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! FLV demuxer element: `Caps::ByteStream{Flv}` in, one selected
//! elementary stream out. H.264 video leaves as `Caps::CompressedVideo` in
//! Annex-B framing with the `avcC` parameter sets prepended in-band to the first
//! access unit; AAC audio leaves as `Caps::Audio` in self-describing ADTS
//! frames built from the `AudioSpecificConfig`, with the concrete channel
//! layout / sample rate announced via `CapsChanged`, matching the MP4 demuxers.
//!
//! Wraps the pure [`crate::flv::FlvDemuxer`], the FLV sibling of
//! [`crate::tsdemux::TsDemux`]: incoming byte frames are fed to the parser, and
//! the access units of the selected stream ([`FlvStream`], default H.264) are
//! forwarded with their PTS/DTS, ready for the matching parser / decoder. CPU,
//! `no_std` baseline.
//!
//! ```text
//! filesrc(location=x.flv, caps=ByteStream{Flv}) ! flvdemux ! h264parse ! <decoder>
//! flvdemux stream=aac ! aacparse ! <audio>
//! ```
//!
//! One output pad carries one elementary stream; the [`FlvStream`] selection picks
//! which, so a second `flvdemux stream=aac` demuxes the audio. [`FlvDemuxN`] has a
//! port per stream, Enhanced RTMP audio tracks included. The choice is by
//! codec because the output caps are fixed at negotiation, before any tag is
//! parsed. Besides H.264 and AAC the legacy Flash codecs are carried too
//! (`stream=sorenson | vp6 | vp6a | mp3 | speex`), their frames forwarded as the
//! codec's own bitstream with the layout the tag flags declare announced via
//! `CapsChanged` (design/containers.md).

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use alloc::string::String;
use g2g_core::frame::Frame;

use g2g_core::runtime::{ElementSeekRoute, SeekController};
use g2g_core::{
    AsyncElement, AudioFormat, BusHandle, ByteStreamEncoding, Caps, CapsConstraint, CapsSet,
    ConfigureOutcome, ElementMetadata, FrameTiming, G2gError, MultiOutputElement, MultiOutputSink,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, Tag, TagList, TagScope, VideoCodec,
};

use crate::aacparse::{adts_from_asc, audio_specific_config_info, is_raw_aac_config};
use crate::annexb::{
    length_prefixed_nal_units, parse_avcc, parse_hvcc, prepend_param_sets, starts_with_param_set,
};
use crate::audioframe::{ac3_header, eac3_access_unit};
use crate::av1parse::{has_sequence_header, parse_av1c_config};
use crate::avidemux::{is_pcm, pcm_alternatives};
use crate::bereader::{take_be_u16, take_be_u32};
use crate::demuxseek::{
    decoder_preroll_ns, Admitted, DemuxSeek, SeekUnit, SharedSegment, TailRead,
};
use crate::flacparse::{native_header_from_streaminfo, parse_streaminfo};
use crate::flv::{
    tail_duration_ns, ConfiguredUnit, FlvCodec, FlvDemuxer, FlvTrack, FlvUnit, LEGACY_AUDIO_TRACK,
};
use crate::openingunits::{OpeningUnits, UnitPlace};
use crate::opusparse::{parse_opus_head, OPUS_RATE_HZ};
use crate::outputselector::push_to_every_port;
use crate::streamtags::{announced, send_held, HeldTags};
use crate::vp9parse::vpcc_colorimetry;

/// Which elementary stream an [`FlvDemux`] instance forwards. An FLV stream
/// interleaves one video and one audio track; this element has one output pad, so
/// it emits exactly one, chosen by codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlvStream {
    /// The H.264 (AVC) video track. The default.
    #[default]
    H264,
    /// The Sorenson Spark video track (FLV codec id 2).
    SorensonH263,
    /// The VP6 video track (FLV codec id 4).
    Vp6,
    /// The VP6-with-alpha video track (FLV codec id 5).
    Vp6Alpha,
    /// The AAC audio track.
    Aac,
    /// The MP3 audio track.
    Mp3,
    /// The Speex audio track.
    Speex,
    /// The 8-bit unsigned PCM audio track.
    PcmU8,
    /// The 16-bit little-endian PCM audio track.
    PcmS16Le,
    /// The G.711 A-law audio track.
    Alaw,
    /// The G.711 mu-law audio track.
    Mulaw,
    // the Enhanced RTMP `hvc1` video track
    H265,
    // the Enhanced RTMP `av01` video track
    Av1,
    // the Enhanced RTMP `vp09` video track
    Vp9,
    // the Enhanced RTMP `Opus` audio track
    Opus,
    // the Enhanced RTMP `fLaC` audio track
    Flac,
    // the Enhanced RTMP `ac-3` audio track
    Ac3,
    // the Enhanced RTMP `ec-3` audio track
    Eac3,
}

/// The video track's decoder config, parsed from the `avcC` side channel.
#[derive(Debug)]
struct VideoInit {
    /// SPS + PPS, prepended in-band ahead of the first access unit.
    param_sets: Vec<Vec<u8>>,
    /// The AVCC NAL length-prefix width the `avcC` declares (1, 2, or 4 bytes).
    length_size: usize,
}

// the parameter sets a video track's decoder config record holds, `None` for a codec with none to put in band
fn video_init(codec: FlvCodec, config: &[u8]) -> Option<VideoInit> {
    let record = match codec {
        FlvCodec::H264 => parse_avcc(config).ok()?,
        FlvCodec::H265 => parse_hvcc(config).ok()?,
        FlvCodec::Av1 => {
            return Some(VideoInit {
                param_sets: Vec::from([parse_av1c_config(config)?]),
                length_size: 0,
            })
        }
        _ => return None,
    };
    Some(VideoInit {
        param_sets: record.parameter_sets,
        length_size: record.nal_length_size,
    })
}

/// Demuxes an FLV byte stream into one selected elementary stream.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::flvdemux::{FlvDemux, FlvStream};
///
/// let demux = FlvDemux::new().with_stream(FlvStream::Aac);
/// ```
#[derive(Debug)]
pub struct FlvDemux {
    demux: FlvDemuxer,
    /// The elementary stream this instance forwards (the single output pad).
    stream: FlvStream,
    configured: bool,
    emitted: u64,
    bus: Option<BusHandle>,
    tags_posted: bool,
    held_tags: Vec<PipelinePacket>,
    emitter: StreamEmitter,
    /// Seek support: app time seeks drive an upstream byte-seek and a
    /// re-sync. Inert unless `with_seek` wired the controllers.
    opening: OpeningUnits<ConfiguredUnit>,
    seek: DemuxSeek<ConfiguredUnit>,
}

#[derive(Debug)]
struct StreamEmitter {
    stream: FlvStream,
    track_id: u8,
    /// Video decoder config from the AVC sequence-header tag, once seen.
    video_init: Option<VideoInit>,
    // the sequence start behind `video_init` and `audio_config`
    config: Option<Arc<[u8]>>,
    // the AAC `AudioSpecificConfig`, `OpusHead` or native `fLaC` header from the track's sequence start
    audio_config: Option<Vec<u8>>,
    /// Prepend the parameter sets to the next video access unit (the first, and
    /// the resume point after a flush, so a decoder can (re-)initialize).
    need_param_sets: bool,
    /// The concrete audio caps (from the ASC) are announced once, before the
    /// first audio frame.
    audio_caps_announced: bool,
    // the caps of a codec the tags chose, for the first unit to announce
    unannounced_caps: Option<Caps>,
}

#[derive(Debug, Default)]
struct EmittedUnit {
    caps: Option<Caps>,
    payloads: Vec<(Vec<u8>, FrameTiming)>,
}

impl StreamEmitter {
    fn new(stream: FlvStream, track_id: u8) -> Self {
        Self {
            stream,
            track_id,
            video_init: None,
            config: None,
            audio_config: None,
            need_param_sets: true,
            audio_caps_announced: false,
            unannounced_caps: None,
        }
    }

    fn carries(&self, unit: &FlvUnit) -> bool {
        unit.codec == FlvDemux::selected_codec(self.stream) && unit.track_id == self.track_id
    }

    fn adopt_config(&mut self, config: Option<Arc<[u8]>>) {
        let Some(config) = config.filter(|config| self.config.as_ref() != Some(config)) else {
            return;
        };
        let codec = FlvDemux::selected_codec(self.stream);
        match codec.track() {
            FlvTrack::Video => {
                self.video_init = video_init(codec, &config);
                self.need_param_sets = true;
                if codec == FlvCodec::Vp9 {
                    if let Some(stated) = vpcc_colorimetry(&config) {
                        let mut caps = FlvDemux::output_caps(self.stream);
                        if let Caps::CompressedVideo { colorimetry, .. } = &mut caps {
                            *colorimetry = stated;
                        }
                        self.unannounced_caps = Some(caps);
                    }
                }
            }
            FlvTrack::Audio => {
                // FLV carries FLAC's STREAMINFO body, and the decoders take the native header
                self.audio_config = match codec {
                    FlvCodec::Flac => native_header_from_streaminfo(&config),
                    _ => Some(config.to_vec()),
                };
                self.audio_caps_announced = false;
            }
        }
        self.config = Some(config);
    }

    /// Convert one AVCC video access unit to Annex-B (honouring the `avcC`'s NAL
    /// length-prefix width) and prepend the parameter sets at the (re-)start, so
    /// the elementary stream is what the g2g pipeline assumes: start-coded, with
    /// in-band SPS/PPS a decoder can initialize from. An empty result
    /// means malformed AVCC lengths.
    fn video_annexb(&mut self, codec: VideoCodec, data: Vec<u8>) -> Vec<u8> {
        // FLV AVC packets are always length-prefixed: a 4-byte length of 256 to
        // 511 starts with `00 00 01`, so sniffing for a start code misreads them.
        let len_size = self.video_init.as_ref().map_or(4, |i| i.length_size);
        let mut out = Vec::with_capacity(data.len() + 16);
        for nal in length_prefixed_nal_units(&data, len_size) {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
        }
        if out.is_empty() {
            return out;
        }
        if self.need_param_sets {
            if let Some(init) = &self.video_init {
                if !starts_with_param_set(&out, codec) {
                    out = prepend_param_sets(&out, &init.param_sets, codec);
                }
            }
            self.need_param_sets = false;
        }
        out
    }

    // the stream's AV1 OBUs, the config OBUs of the `av1C` leading them at the (re-)start
    fn av1_obus(&mut self, data: Vec<u8>) -> Vec<u8> {
        if !core::mem::take(&mut self.need_param_sets) || has_sequence_header(&data) {
            return data;
        }
        match &self.video_init {
            Some(init) => prepend_param_sets(&data, &init.param_sets, VideoCodec::Av1),
            None => data,
        }
    }

    // the caps refinement and payloads one unit of this stream becomes
    fn convert(&mut self, demux: &FlvDemuxer, configured: ConfiguredUnit) -> EmittedUnit {
        let ConfiguredUnit { unit, config } = configured;
        self.adopt_config(config);
        let timing = FrameTiming {
            pts_ns: unit.pts_ns(),
            dts_ns: unit.dts_ns(),
            keyframe: unit.keyframe,
            ..FrameTiming::default()
        };
        let mut emitted = EmittedUnit {
            caps: self.unannounced_caps.take(),
            ..EmittedUnit::default()
        };
        let data = match unit.codec {
            FlvCodec::H264 | FlvCodec::H265 => {
                let codec = if unit.codec == FlvCodec::H264 {
                    VideoCodec::H264
                } else {
                    VideoCodec::H265
                };
                let annexb = self.video_annexb(codec, unit.data);
                if annexb.is_empty() {
                    return emitted; // malformed AVCC lengths: nothing decodable
                }
                annexb
            }
            FlvCodec::Av1 => self.av1_obus(unit.data),
            FlvCodec::Vp9 => unit.data,
            // Sorenson frames are already the codec's own bitstream, and VP6
            // frames keep their leading dimension byte for the decoder.
            FlvCodec::SorensonH263 | FlvCodec::Vp6 | FlvCodec::Vp6Alpha => unit.data,
            FlvCodec::Aac
            | FlvCodec::Mp3
            | FlvCodec::Speex
            | FlvCodec::PcmU8
            | FlvCodec::PcmS16Le
            | FlvCodec::Alaw
            | FlvCodec::Mulaw
            | FlvCodec::Opus
            | FlvCodec::Flac
            | FlvCodec::Ac3
            | FlvCodec::Eac3 => {
                // Announce the concrete channel layout / sample rate once,
                // refining the sentinel negotiation caps, before the first
                // audio frame (the MP4-demuxer pattern). AAC, Opus and FLAC
                // state theirs in the config, AC-3 and E-AC-3 in each frame, and the legacy
                // codecs in the audio tag flags.
                if !self.audio_caps_announced {
                    self.audio_caps_announced = true;
                    let config = self.audio_config.as_deref();
                    let params = match unit.codec {
                        FlvCodec::Aac => config
                            .and_then(audio_specific_config_info)
                            .map(|info| (info.channels, info.sample_rate)),
                        FlvCodec::Opus => config
                            .and_then(parse_opus_head)
                            .map(|(channels, _)| (channels, OPUS_RATE_HZ)),
                        FlvCodec::Flac => config
                            .and_then(parse_streaminfo)
                            .map(|info| (info.channels, info.sample_rate)),
                        FlvCodec::Ac3 => ac3_header(&unit.data)
                            .map(|header| (header.channels(), header.sample_rate)),
                        FlvCodec::Eac3 => eac3_access_unit(&unit.data)
                            .map(|unit| (unit.channels(), unit.sample_rate)),
                        _ => demux
                            .audio_params()
                            .filter(|_| self.track_id == LEGACY_AUDIO_TRACK),
                    };
                    if let (Caps::Audio { format, .. }, Some((channels, sample_rate))) =
                        (FlvDemux::output_caps(self.stream), params)
                    {
                        emitted.caps = Some(Caps::Audio {
                            format,
                            channels,
                            sample_rate,
                            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
                        });
                    }
                    // ADTS cannot carry ER AAC, ELD or USAC, so their config
                    // leads the raw units as a frame of its own, as an Opus or
                    // FLAC stream's header always does.
                    let leads_stream = |config: &&Vec<u8>| match unit.codec {
                        FlvCodec::Aac => is_raw_aac_config(config),
                        FlvCodec::Opus | FlvCodec::Flac => true,
                        _ => false,
                    };
                    if let Some(config) = self.audio_config.as_ref().filter(leads_stream) {
                        emitted
                            .payloads
                            .push((config.clone(), FrameTiming::default()));
                    }
                }
                if unit.codec != FlvCodec::Aac {
                    unit.data
                } else {
                    // ADTS-frame each raw AAC access unit so the elementary
                    // stream is self-describing; forwarded raw without an ASC.
                    match self
                        .audio_config
                        .as_deref()
                        .and_then(|asc| adts_from_asc(asc, &unit.data))
                    {
                        Some(framed) => framed,
                        None => unit.data,
                    }
                }
            }
        };
        emitted.payloads.push((data, timing));
        emitted
    }
}

impl Default for FlvDemux {
    fn default() -> Self {
        Self::new()
    }
}

impl FlvDemux {
    pub fn new() -> Self {
        Self {
            demux: FlvDemuxer::new(),
            stream: FlvStream::H264,
            configured: false,
            emitted: 0,
            bus: None,
            tags_posted: false,
            held_tags: Vec::new(),
            emitter: StreamEmitter::new(FlvStream::H264, LEGACY_AUDIO_TRACK),
            opening: OpeningUnits::default(),
            seek: DemuxSeek::default(),
        }
    }

    /// Select which elementary stream to forward (default [`FlvStream::H264`]).
    pub fn with_stream(mut self, stream: FlvStream) -> Self {
        self.select(stream);
        self
    }

    fn select(&mut self, stream: FlvStream) {
        self.stream = stream;
        self.emitter = StreamEmitter::new(stream, LEGACY_AUDIO_TRACK);
    }

    /// Make the demuxer seekable: `app` carries app time seeks; `upstream`
    /// is the byte source's (`FileSrc`) byte-seek controller.
    /// On a time seek the demuxer rewinds the source and re-syncs from the
    /// keyframe at/before the target.
    pub fn with_seek(mut self, app: SeekController, upstream: SeekController) -> Self {
        AsyncElement::set_seek(&mut self, app, upstream);
        self
    }

    /// Reset the parser for a discontinuity (a `Flush` / seek): drop the FLV
    /// demuxer's tag-stream state, which the re-read stream re-establishes from
    /// its FLV header. The captured decoder configs stay (same stream), but the
    /// parameter sets are re-prepended so the resume point is decodable.
    fn reset_parser(&mut self) {
        self.demux = FlvDemuxer::new();
        self.emitter.need_param_sets = true;
    }

    /// Attach the pipeline bus so the FLV `onMetaData` metadata posts as a
    /// [`BusMessage::Tag`](g2g_core::BusMessage::Tag) once the script tag is parsed.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    fn announce_tags(&mut self) {
        self.held_tags.extend(opening_tags(
            &self.demux,
            &mut self.tags_posted,
            self.bus.as_ref(),
        ));
    }

    /// The elementary stream this instance forwards.
    pub fn stream(&self) -> FlvStream {
        self.stream
    }

    /// Count of frames forwarded.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// The input this element accepts: an FLV byte stream.
    fn input_caps() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Flv,
        }
    }

    pub(crate) fn is_video(stream: FlvStream) -> bool {
        Self::selected_codec(stream).track() == FlvTrack::Video
    }

    /// The output caps for the selected elementary stream. Video geometry is
    /// unknown until the bitstream parser reads the SPS, so H.264 advertises a
    /// fixatable placeholder `Range` refined downstream via `CapsChanged`. AAC
    /// advertises the sentinel channels/rate 0 that `aacparse` accepts
    /// pre-header; the concrete layout is announced at runtime from the ASC.
    pub(crate) fn output_caps(stream: FlvStream) -> Caps {
        let video = crate::typefind::container_video_caps;
        // The audio layout is refined at runtime, from the AAC AudioSpecificConfig
        // or the tag flags of the other codecs.
        let audio = |format| Caps::Audio {
            format,
            channels: 0,
            sample_rate: 0,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        match stream {
            FlvStream::H264 => video(VideoCodec::H264),
            FlvStream::SorensonH263 => video(VideoCodec::SorensonH263),
            FlvStream::Vp6 => video(VideoCodec::Vp6 { alpha: false }),
            FlvStream::Vp6Alpha => video(VideoCodec::Vp6 { alpha: true }),
            FlvStream::Aac => audio(AudioFormat::Aac),
            FlvStream::Mp3 => audio(AudioFormat::Mp3),
            FlvStream::Speex => audio(AudioFormat::Speex),
            FlvStream::PcmU8 => audio(AudioFormat::PcmU8),
            FlvStream::PcmS16Le => audio(AudioFormat::PcmS16Le),
            FlvStream::Alaw => audio(AudioFormat::Alaw),
            FlvStream::Mulaw => audio(AudioFormat::Mulaw),
            FlvStream::H265 => video(VideoCodec::H265),
            FlvStream::Av1 => video(VideoCodec::Av1),
            FlvStream::Vp9 => video(VideoCodec::Vp9),
            FlvStream::Opus => audio(AudioFormat::Opus),
            FlvStream::Flac => audio(AudioFormat::Flac),
            FlvStream::Ac3 => audio(AudioFormat::Ac3),
            FlvStream::Eac3 => audio(AudioFormat::Eac3),
        }
    }

    /// The FLV codec this instance's selected stream corresponds to.
    fn selected_codec(stream: FlvStream) -> FlvCodec {
        match stream {
            FlvStream::H264 => FlvCodec::H264,
            FlvStream::SorensonH263 => FlvCodec::SorensonH263,
            FlvStream::Vp6 => FlvCodec::Vp6,
            FlvStream::Vp6Alpha => FlvCodec::Vp6Alpha,
            FlvStream::Aac => FlvCodec::Aac,
            FlvStream::Mp3 => FlvCodec::Mp3,
            FlvStream::Speex => FlvCodec::Speex,
            FlvStream::PcmU8 => FlvCodec::PcmU8,
            FlvStream::PcmS16Le => FlvCodec::PcmS16Le,
            FlvStream::Alaw => FlvCodec::Alaw,
            FlvStream::Mulaw => FlvCodec::Mulaw,
            FlvStream::H265 => FlvCodec::H265,
            FlvStream::Av1 => FlvCodec::Av1,
            FlvStream::Vp9 => FlvCodec::Vp9,
            FlvStream::Opus => FlvCodec::Opus,
            FlvStream::Flac => FlvCodec::Flac,
            FlvStream::Ac3 => FlvCodec::Ac3,
            FlvStream::Eac3 => FlvCodec::Eac3,
        }
    }

    /// Emit each access unit of the selected track as a frame, carrying its
    /// PTS/DTS (the FLV millisecond timestamps converted to nanoseconds).
    async fn emit_units(
        &mut self,
        units: Vec<ConfiguredUnit>,
        ended: bool,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let places = opening_places(&units, core::slice::from_ref(&self.emitter));
        for configured in self.opening.pass(units, &[0], places, ended) {
            let u = &configured.unit;
            self.seek.note_track_unit(u.track() as u64, u.pts_ns());
            if !self.emitter.carries(u) {
                continue;
            }
            let preroll_ns = decoder_preroll_ns(&FlvDemux::output_caps(self.emitter.stream));
            self.seek.set_preroll_ns(0, preroll_ns);
            // M362 seek: hold units from the keyframe at/before the target (the
            // FLV frame-type flag) until the target, then a fresh segment and them.
            let admitted =
                self.seek
                    .admit_reordered(0, u.pts_ns(), u.dts_ns(), u.keyframe, configured);
            self.send_admitted(admitted, out).await?;
        }
        Ok(())
    }

    async fn send_admitted(
        &mut self,
        admitted: Admitted<ConfiguredUnit>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seg) = admitted.segment {
            out.push(PipelinePacket::Segment(seg)).await?;
        }
        for configured in admitted {
            let pts_ns = configured.unit.pts_ns();
            // Stream start: map the first emitted timestamp to running time 0,
            // as every demuxer opens its stream. A unit presenting earlier than
            // the stream start lowers it.
            let opening = self
                .seek
                .opening_segment(self.opening.segment_start_ns(pts_ns));
            if let Some(seg) = self.seek.lowered_segment(pts_ns).or(opening) {
                out.push(PipelinePacket::Segment(seg)).await?;
            }
            let emitted = self.emitter.convert(&self.demux, configured);
            if let Some(caps) = emitted.caps {
                out.push(PipelinePacket::CapsChanged(caps)).await?;
            }
            send_held(&mut self.held_tags, out).await?;
            for (payload, timing) in emitted.payloads {
                let frame = Frame::from_system_bytes(payload, timing, self.emitted);
                self.emitted += 1;
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
        }
        Ok(())
    }
}

impl AsyncElement for FlvDemux {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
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

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "FLV demuxer",
            "Codec/Demuxer",
            "Demuxes a Flash Video stream into one selected elementary stream",
            crate::AARON_BOXER,
        )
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
        upstream_caps.intersect(&Self::input_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let stream = self.stream;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Flv,
            } => match Self::output_caps(stream) {
                // a lone rate and channel wildcard cannot fixate
                Caps::Audio { format, .. } if is_pcm(format) => {
                    CapsSet::from_alternatives(pcm_alternatives(format))
                }
                caps => CapsSet::one(caps),
            },
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !matches!(
            absolute_caps,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Flv
            }
        ) {
            return Err(G2gError::CapsMismatch);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            // M362: a pending app seek triggers an upstream byte-seek; until its
            // `Flush` returns, drop input so no stale pre-seek units are emitted.
            self.seek.hold_at_segment_end().await;
            self.seek.poll_request();
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.demux.push_data(slice);
                    self.announce_tags();
                    let units = self.demux.take_configured_units();
                    self.emit_units(units, false, out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                // The upstream byte-seek's flush: reset the parser, then re-sync
                // from the re-read stream. Forward it downstream unless the seek
                // was non-flushing.
                PipelinePacket::Flush => {
                    let forward = self.seek.on_flush();
                    self.opening.flush();
                    self.reset_parser();
                    if forward {
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Eos => {
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input())
                        .await?
                    {
                        return Ok(());
                    }
                    // Emit any final access units. The runner's transform arm
                    // forwards the EOS itself, so pushing it here would double it
                    // (the second hits a closed sink under a full link).
                    self.announce_tags();
                    let units = self.demux.take_configured_units();
                    self.emit_units(units, true, out).await?;
                    let last = self.seek.admit_end(0);
                    self.send_admitted(last, out).await?;
                    self.seek.end_and_wait_for_seek(out).await?;
                }
                // ByteStream caps don't carry geometry; nothing to forward.
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        FLVDEMUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "stream" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.select(flv_stream_from_str(s).ok_or(PropError::Value)?);
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "stream" => Some(PropValue::Str(flv_stream_to_str(self.stream).into())),
            _ => None,
        }
    }
}

// the `onMetaData` tags, the first time they are there
fn opening_tags(
    demux: &FlvDemuxer,
    tags_posted: &mut bool,
    bus: Option<&BusHandle>,
) -> Option<PipelinePacket> {
    if *tags_posted {
        return None;
    }
    let metadata = demux.metadata()?;
    *tags_posted = true;
    announced(parse_on_metadata(metadata), TagScope::Global, bus)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlvPort {
    pub stream: FlvStream,
    // the Enhanced RTMP track, `LEGACY_AUDIO_TRACK` for legacy tags
    pub track_id: u8,
    // the channels and sample rate the probed legacy audio tags declare
    pub legacy_audio_layout: Option<(u8, u32)>,
}

impl FlvPort {
    pub(crate) fn caps(&self) -> Caps {
        match (FlvDemux::output_caps(self.stream), self.legacy_audio_layout) {
            // PCM takes the probed layout, since its wildcard rate cannot fixate
            (
                Caps::Audio {
                    format,
                    channel_layout,
                    ..
                },
                Some((channels, sample_rate)),
            ) if g2g_core::pcm_formats().contains(&format) => Caps::Audio {
                format,
                channels,
                sample_rate,
                channel_layout,
            },
            (caps, _) => caps,
        }
    }
}

// the ports the units in an FLV prefix fill, video first, then audio by track id
pub fn forwardable_ports(prefix: &[u8]) -> Vec<FlvPort> {
    let mut demux = FlvDemuxer::new();
    demux.push_data(prefix);
    let mut ports: Vec<FlvPort> = Vec::new();
    for unit in demux.take_units() {
        let port = FlvPort {
            stream: stream_of_codec(unit.codec),
            track_id: unit.track_id,
            legacy_audio_layout: demux.audio_params().filter(|_| {
                unit.track_id == LEGACY_AUDIO_TRACK
                    && !FlvDemux::is_video(stream_of_codec(unit.codec))
            }),
        };
        if !ports.contains(&port) {
            ports.push(port);
        }
    }
    ports.sort_by_key(|port| (!FlvDemux::is_video(port.stream), port.track_id));
    ports
}

// splits an FLV byte stream into one port per stream, so `d.audio_1` reads Enhanced RTMP audio track 1
#[derive(Debug)]
pub struct FlvDemuxN {
    demux: FlvDemuxer,
    emitters: Vec<StreamEmitter>,
    port_caps: Vec<Caps>,
    // whether port `i` takes the codec of its track's tags
    takes_any_codec: Vec<bool>,
    segment: SharedSegment,
    emitted: u64,
    opening: OpeningUnits<ConfiguredUnit>,
    seek: DemuxSeek<ConfiguredUnit>,
    metadata_duration_ns: Option<u64>,
    tail_duration_ns: Option<u64>,
    tail: TailRead,
    bus: Option<BusHandle>,
    tags_posted: bool,
    held_tags: HeldTags,
}

impl FlvDemuxN {
    pub fn new(ports: &[FlvPort]) -> Self {
        assert!(
            !ports.is_empty(),
            "FlvDemuxN needs at least one output port"
        );
        let seek = DemuxSeek::for_ports(ports.len());
        Self {
            demux: FlvDemuxer::new(),
            emitters: ports
                .iter()
                .map(|port| StreamEmitter::new(port.stream, port.track_id))
                .collect(),
            port_caps: ports.iter().map(FlvPort::caps).collect(),
            takes_any_codec: alloc::vec![false; ports.len()],
            segment: SharedSegment::new(ports.len()),
            emitted: 0,
            opening: OpeningUnits::default(),
            seek,
            metadata_duration_ns: None,
            tail_duration_ns: None,
            tail: TailRead::default(),
            bus: None,
            tags_posted: false,
            held_tags: HeldTags::new(ports.len()),
        }
    }

    // `port` keeps the kind and the track of its `FlvPort`, and takes the codec of that track's tags
    #[cfg(feature = "std")]
    pub(crate) fn with_any_codec(mut self, port: usize) -> Self {
        self.takes_any_codec[port] = true;
        self
    }

    fn take_codec_from_tag(&mut self, unit: &FlvUnit) {
        let stream = stream_of_codec(unit.codec);
        for (emitter, takes_any_codec) in self.emitters.iter_mut().zip(&self.takes_any_codec) {
            if *takes_any_codec
                && emitter.track_id == unit.track_id
                && emitter.stream != stream
                && FlvDemux::is_video(emitter.stream) == FlvDemux::is_video(stream)
            {
                *emitter = StreamEmitter::new(stream, unit.track_id);
                emitter.unannounced_caps = Some(FlvDemux::output_caps(stream));
            }
        }
    }

    async fn route_units(
        &mut self,
        units: Vec<ConfiguredUnit>,
        ended: bool,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let ports: Vec<u64> = (0..self.emitters.len() as u64).collect();
        let places = opening_places(&units, &self.emitters);
        for configured in self.opening.pass(units, &ports, places, ended) {
            let unit = &configured.unit;
            self.seek
                .note_track_unit(unit.track() as u64, unit.pts_ns());
            self.take_codec_from_tag(unit);
            let Some(port) = self.emitters.iter().position(|e| e.carries(unit)) else {
                continue;
            };
            let preroll_ns = decoder_preroll_ns(&FlvDemux::output_caps(self.emitters[port].stream));
            self.seek.set_preroll_ns(port, preroll_ns);
            let admitted = self.seek.admit_reordered(
                port,
                unit.pts_ns(),
                unit.dts_ns(),
                unit.keyframe,
                configured,
            );
            self.send_admitted(port, admitted, out).await?;
        }
        Ok(())
    }

    async fn send_admitted(
        &mut self,
        port: usize,
        admitted: Admitted<ConfiguredUnit>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seek_segment) = admitted.segment {
            self.segment.restart_at(seek_segment);
        }
        for configured in admitted {
            self.emit_unit(port, configured, out).await?;
        }
        Ok(())
    }

    async fn emit_unit(
        &mut self,
        port: usize,
        configured: ConfiguredUnit,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let pts_ns = configured.unit.pts_ns();
        self.segment
            .send_before_unit(
                port,
                self.opening.segment_start_ns(pts_ns),
                Some(pts_ns),
                0,
                out,
            )
            .await?;
        let emitted = self.emitters[port].convert(&self.demux, configured);
        if let Some(caps) = emitted.caps {
            out.push_to(port, PipelinePacket::CapsChanged(caps)).await?;
        }
        self.held_tags.send(port, out).await?;
        for (payload, timing) in emitted.payloads {
            let frame = Frame::from_system_bytes(payload, timing, self.emitted);
            self.emitted += 1;
            out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl MultiOutputElement for FlvDemuxN {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&FlvDemux::input_caps())
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(FlvDemux::input_caps()))
    }

    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        self.port_caps.get(port).cloned()
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        absolute_caps
            .intersect(&FlvDemux::input_caps())
            .map(|_| ConfigureOutcome::Accepted)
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
        self.metadata_duration_ns.or(self.tail_duration_ns)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            self.seek.hold_at_segment_end().await;
            if !self.tail.in_flight() {
                self.seek.poll_request();
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self.tail.in_flight() && self.tail.takes_bytes(&self.seek, slice) {
                        return Ok(());
                    }
                    self.demux.push_data(slice);
                    if self.metadata_duration_ns.is_none() {
                        self.metadata_duration_ns =
                            self.demux.metadata().and_then(on_metadata_duration_ns);
                        self.seek.set_duration(self.query_duration());
                    }
                    let units = self.demux.take_configured_units();
                    // The opening tags usually carry duration before the first media unit.
                    if self.metadata_duration_ns.is_none()
                        && !units.is_empty()
                        && self.tail.takes_bytes(&self.seek, &[])
                    {
                        self.demux = FlvDemuxer::new();
                        return Ok(());
                    }
                    let tags = opening_tags(&self.demux, &mut self.tags_posted, self.bus.as_ref());
                    self.held_tags.hold_for_every_port(tags);
                    self.route_units(units, false, out).await?;
                }
                PipelinePacket::Flush if self.tail.takes_flush() => {}
                PipelinePacket::Flush => {
                    let forward = self.seek.on_flush();
                    self.opening.flush();
                    self.demux = FlvDemuxer::new();
                    if !forward {
                        return Ok(());
                    }
                    for port in 0..self.emitters.len() {
                        self.emitters[port].need_param_sets = true;
                        out.push_to(port, PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Segment(seg) if !self.tail.in_flight() => {
                    for port in 0..self.emitters.len() {
                        out.push_to(port, PipelinePacket::Segment(seg)).await?;
                    }
                }
                // the runner sends the merged Eos to every port
                PipelinePacket::Eos => {
                    if let Some(tail) = self.tail.take_tail(&self.seek) {
                        self.tail_duration_ns = tail_duration_ns(&tail);
                        self.seek.set_duration(self.query_duration());
                        return Ok(());
                    }
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input() || self.tail.in_flight())
                        .await?
                    {
                        return Ok(());
                    }
                    let units = self.demux.take_configured_units();
                    self.route_units(units, true, out).await?;
                    for port in 0..self.emitters.len() {
                        let last = self.seek.admit_end(port);
                        self.send_admitted(port, last, out).await?;
                    }
                    self.seek
                        .end_ports_and_wait_for_seek(self.emitters.len(), out)
                        .await?;
                    self.seek.poll_request();
                }
                tags @ PipelinePacket::Tags { .. } => push_to_every_port(tags, out).await?,
                _ => {}
            }
            Ok(())
        })
    }
}

impl SeekUnit for ConfiguredUnit {
    fn duration_ns(&self) -> u64 {
        0
    }
}

// a unit's track is the place of its emitter
fn opening_places(units: &[ConfiguredUnit], emitters: &[StreamEmitter]) -> Vec<UnitPlace> {
    let place = |configured: &ConfiguredUnit| {
        let unit = &configured.unit;
        let track = emitters.iter().position(|emitter| emitter.carries(unit));
        UnitPlace {
            track: track.map(|track| track as u64),
            pts_ns: unit.pts_ns(),
            dts_ns: unit.dts_ns(),
        }
    };
    units.iter().map(place).collect()
}

/// `FlvDemux`'s settable properties.
static FLVDEMUX_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "stream",
    PropKind::Str,
    "elementary stream to emit: h264 | h265 | av1 | vp9 | sorenson | vp6 | vp6a | aac | mp3 | opus | flac | ac3 | eac3 | speex | pcm-u8 | pcm-s16le | alaw | mulaw",
)];

/// The stream each codec an FLV tag names is forwarded on, the inverse of
/// [`FlvDemux::selected_codec`].
fn stream_of_codec(codec: FlvCodec) -> FlvStream {
    match codec {
        FlvCodec::H264 => FlvStream::H264,
        FlvCodec::SorensonH263 => FlvStream::SorensonH263,
        FlvCodec::Vp6 => FlvStream::Vp6,
        FlvCodec::Vp6Alpha => FlvStream::Vp6Alpha,
        FlvCodec::Aac => FlvStream::Aac,
        FlvCodec::Mp3 => FlvStream::Mp3,
        FlvCodec::Speex => FlvStream::Speex,
        FlvCodec::PcmU8 => FlvStream::PcmU8,
        FlvCodec::PcmS16Le => FlvStream::PcmS16Le,
        FlvCodec::Alaw => FlvStream::Alaw,
        FlvCodec::Mulaw => FlvStream::Mulaw,
        FlvCodec::H265 => FlvStream::H265,
        FlvCodec::Av1 => FlvStream::Av1,
        FlvCodec::Vp9 => FlvStream::Vp9,
        FlvCodec::Opus => FlvStream::Opus,
        FlvCodec::Flac => FlvStream::Flac,
        FlvCodec::Ac3 => FlvStream::Ac3,
        FlvCodec::Eac3 => FlvStream::Eac3,
    }
}

/// The streams the tags in an FLV `prefix` carry, video first, each with the
/// caps [`FlvDemux`] emits for it. Empty when the prefix holds no audio or
/// video tag g2g reads.
pub fn forwardable_streams(prefix: &[u8]) -> Vec<(FlvStream, Caps)> {
    let mut streams: Vec<(FlvStream, Caps)> = Vec::new();
    for port in forwardable_ports(prefix) {
        if !streams.iter().any(|(stream, _)| *stream == port.stream) {
            streams.push((port.stream, port.caps()));
        }
    }
    streams
}

/// Parse a `stream` property string to an [`FlvStream`].
fn flv_stream_from_str(s: &str) -> Option<FlvStream> {
    match s {
        "h264" => Some(FlvStream::H264),
        "sorenson" => Some(FlvStream::SorensonH263),
        "vp6" => Some(FlvStream::Vp6),
        "vp6a" => Some(FlvStream::Vp6Alpha),
        "aac" => Some(FlvStream::Aac),
        "mp3" => Some(FlvStream::Mp3),
        "speex" => Some(FlvStream::Speex),
        "pcm-u8" => Some(FlvStream::PcmU8),
        "pcm-s16le" => Some(FlvStream::PcmS16Le),
        "alaw" => Some(FlvStream::Alaw),
        "mulaw" => Some(FlvStream::Mulaw),
        "h265" => Some(FlvStream::H265),
        "av1" => Some(FlvStream::Av1),
        "vp9" => Some(FlvStream::Vp9),
        "opus" => Some(FlvStream::Opus),
        "flac" => Some(FlvStream::Flac),
        "ac3" => Some(FlvStream::Ac3),
        "eac3" => Some(FlvStream::Eac3),
        _ => None,
    }
}

/// The `stream` property string for an [`FlvStream`].
pub(crate) fn flv_stream_to_str(stream: FlvStream) -> &'static str {
    match stream {
        FlvStream::H264 => "h264",
        FlvStream::SorensonH263 => "sorenson",
        FlvStream::Vp6 => "vp6",
        FlvStream::Vp6Alpha => "vp6a",
        FlvStream::Aac => "aac",
        FlvStream::Mp3 => "mp3",
        FlvStream::Speex => "speex",
        FlvStream::PcmU8 => "pcm-u8",
        FlvStream::PcmS16Le => "pcm-s16le",
        FlvStream::Alaw => "alaw",
        FlvStream::Mulaw => "mulaw",
        FlvStream::H265 => "h265",
        FlvStream::Av1 => "av1",
        FlvStream::Vp9 => "vp9",
        FlvStream::Opus => "opus",
        FlvStream::Flac => "flac",
        FlvStream::Ac3 => "ac3",
        FlvStream::Eac3 => "eac3",
    }
}

// H.264 first: the auto-plugger prefers the leading alternative, and it is the codec a
// modern FLV carries
const FLV_STREAMS: [FlvStream; 18] = [
    FlvStream::H264,
    FlvStream::Aac,
    FlvStream::H265,
    FlvStream::Av1,
    FlvStream::Vp9,
    FlvStream::SorensonH263,
    FlvStream::Vp6,
    FlvStream::Vp6Alpha,
    FlvStream::Mp3,
    FlvStream::Speex,
    FlvStream::PcmU8,
    FlvStream::PcmS16Le,
    FlvStream::Alaw,
    FlvStream::Mulaw,
    FlvStream::Opus,
    FlvStream::Flac,
    FlvStream::Ac3,
    FlvStream::Eac3,
];

#[cfg(feature = "std")]
pub(crate) fn stream_carrying(
    accepted: Option<&CapsSet>,
    pad: g2g_core::runtime::PadKind,
) -> Option<FlvStream> {
    let streams = FLV_STREAMS.map(|stream| (stream, FlvDemux::output_caps(stream)));
    crate::demuxstream::stream_for_pad(streams, accepted, pad)
}

#[cfg(feature = "std")]
pub(crate) fn stream_for_consumer(accepted: &CapsSet) -> Option<alloc::string::String> {
    crate::demuxstream::stream_for_consumer(
        &CapsSet::one(FlvDemux::output_caps(FlvStream::default())),
        FLV_STREAMS.map(|stream| (stream, FlvDemux::output_caps(stream))),
        accepted,
    )
    .map(|stream| alloc::string::String::from(flv_stream_to_str(stream)))
}

impl PadTemplates for FlvDemux {
    fn pad_templates() -> Vec<PadTemplate> {
        let source =
            CapsSet::from_alternatives(FLV_STREAMS.into_iter().map(Self::output_caps).collect());
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(source),
        ])
    }
}

// AMF0 markers (the FLV `onMetaData` serialization uses this subset).
mod amf0 {
    pub(super) const NUMBER: u8 = 0x00;
    pub(super) const BOOLEAN: u8 = 0x01;
    pub(super) const STRING: u8 = 0x02;
    pub(super) const OBJECT: u8 = 0x03;
    pub(super) const NULL: u8 = 0x05;
    pub(super) const UNDEFINED: u8 = 0x06;
    pub(super) const ECMA_ARRAY: u8 = 0x08;
    pub(super) const OBJECT_END: u8 = 0x09;
    pub(super) const STRICT_ARRAY: u8 = 0x0A;
    pub(super) const DATE: u8 = 0x0B;
    pub(super) const LONG_STRING: u8 = 0x0C;
}

#[derive(Debug, Clone, PartialEq)]
enum Amf0Value {
    String(String),
    Number(f64),
    // a value walked past to stay aligned
    Other,
}

/// The top-level properties of an FLV `onMetaData` script body (AMF0): the
/// event-name string (`onMetaData`) followed by an ECMA array / object of
/// properties. A malformed / truncated body yields whatever parsed before the
/// error.
fn on_metadata_properties(body: &[u8]) -> Vec<(String, Amf0Value)> {
    let mut properties = Vec::new();
    let mut pos = 0usize;
    // The first value is the event name; bail unless it is "onMetaData".
    if !matches!(read_amf0_value(body, &mut pos, 0), Some(Amf0Value::String(name)) if name == "onMetaData")
    {
        return properties;
    }
    // The second value holds the properties: an ECMA array or an anonymous object.
    let Some(marker) = body.get(pos).copied() else {
        return properties;
    };
    pos += 1;
    let _ = match marker {
        amf0::ECMA_ARRAY => {
            let _count = take_be_u32(body, &mut pos);
            read_amf0_object(body, &mut pos, Some(&mut properties), 0)
        }
        amf0::OBJECT => read_amf0_object(body, &mut pos, Some(&mut properties), 0),
        _ => Some(()),
    };
    properties
}

// the string-valued properties
fn parse_on_metadata(body: &[u8]) -> TagList {
    let mut list = TagList::new();
    for (key, value) in on_metadata_properties(body) {
        if let Amf0Value::String(value) = value {
            list.push(Tag::from_key_value(&key, &value));
        }
    }
    list
}

const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

// `duration` is in seconds, as gst's flvdemux and ffmpeg read it
fn on_metadata_duration_ns(body: &[u8]) -> Option<u64> {
    on_metadata_properties(body)
        .into_iter()
        .find_map(|(key, value)| match value {
            Amf0Value::Number(seconds) if key == "duration" => Some(seconds),
            _ => None,
        })
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        .map(|seconds| (seconds * NANOS_PER_SECOND) as u64)
}

/// Cap AMF0 nesting so a crafted onMetaData (each level costs ~4 bytes, the body
/// is up to 16 MB) cannot recurse deep enough to overflow the stack. Real
/// metadata is only a level or two deep.
const MAX_AMF0_DEPTH: u32 = 32;

/// Read an AMF0 value at `*pos`, advancing past it. `None` on a parse error /
/// unknown marker / excessive nesting.
fn read_amf0_value(b: &[u8], pos: &mut usize, depth: u32) -> Option<Amf0Value> {
    if depth >= MAX_AMF0_DEPTH {
        return None;
    }
    let marker = *b.get(*pos)?;
    *pos += 1;
    match marker {
        amf0::NUMBER => {
            let bits = b.get(*pos..*pos + 8)?;
            *pos += 8;
            Some(Amf0Value::Number(f64::from_be_bytes(bits.try_into().ok()?)))
        }
        amf0::BOOLEAN => advance(b, pos, 1).map(|_| Amf0Value::Other),
        amf0::STRING => {
            let len = take_be_u16(b, pos)? as usize;
            Some(Amf0Value::String(read_amf0_str(b, pos, len)?))
        }
        amf0::OBJECT => read_amf0_object(b, pos, None, depth + 1).map(|_| Amf0Value::Other),
        amf0::ECMA_ARRAY => {
            let _count = take_be_u32(b, pos)?;
            read_amf0_object(b, pos, None, depth + 1).map(|_| Amf0Value::Other)
        }
        amf0::NULL | amf0::UNDEFINED => Some(Amf0Value::Other),
        amf0::STRICT_ARRAY => {
            let count = take_be_u32(b, pos)?;
            for _ in 0..count {
                read_amf0_value(b, pos, depth + 1)?;
            }
            Some(Amf0Value::Other)
        }
        amf0::DATE => advance(b, pos, 10).map(|_| Amf0Value::Other), // f64 + s16 timezone
        amf0::LONG_STRING => {
            let len = take_be_u32(b, pos)? as usize;
            advance(b, pos, len).map(|_| Amf0Value::Other)
        }
        _ => None,
    }
}

/// Read AMF0 `(key, value)` property pairs until the object-end marker, adding
/// each to `collect` when it is set.
fn read_amf0_object(
    b: &[u8],
    pos: &mut usize,
    mut collect: Option<&mut Vec<(String, Amf0Value)>>,
    depth: u32,
) -> Option<()> {
    if depth >= MAX_AMF0_DEPTH {
        return None;
    }
    loop {
        let key_len = take_be_u16(b, pos)? as usize;
        if key_len == 0 {
            // An empty key precedes the object-end marker.
            return if *b.get(*pos)? == amf0::OBJECT_END {
                *pos += 1;
                Some(())
            } else {
                None
            };
        }
        let key = read_amf0_str(b, pos, key_len)?;
        let value = read_amf0_value(b, pos, depth + 1)?;
        if let Some(properties) = collect.as_deref_mut() {
            properties.push((key, value));
        }
    }
}

fn advance(b: &[u8], pos: &mut usize, n: usize) -> Option<()> {
    let new = pos.checked_add(n)?;
    if new > b.len() {
        return None;
    }
    *pos = new;
    Some(())
}

/// Read `len` bytes as a UTF-8 string (AMF0 object keys / string values are raw,
/// not marker-prefixed).
fn read_amf0_str(b: &[u8], pos: &mut usize, len: usize) -> Option<String> {
    let s = b.get(*pos..*pos + len)?;
    *pos += len;
    core::str::from_utf8(s).ok().map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::{Dim, PushOutcome, Rate, RawVideoFormat};

    fn push_u24(out: &mut Vec<u8>, v: u32) {
        out.push((v >> 16) as u8);
        out.push((v >> 8) as u8);
        out.push(v as u8);
    }

    fn tag(tag_type: u8, timestamp: u32, body: &[u8]) -> Vec<u8> {
        let mut t = alloc::vec![tag_type];
        push_u24(&mut t, body.len() as u32);
        push_u24(&mut t, timestamp & 0x00FF_FFFF);
        t.push((timestamp >> 24) as u8);
        push_u24(&mut t, 0);
        t.extend_from_slice(body);
        t
    }

    fn avc_nalu(au: &[u8]) -> Vec<u8> {
        let mut b = alloc::vec![0x17, 0x01, 0x00, 0x00, 0x00];
        b.extend_from_slice(au);
        b
    }

    fn aac_raw(frame: &[u8]) -> Vec<u8> {
        let mut b = alloc::vec![0xAF, 0x01];
        b.extend_from_slice(frame);
        b
    }

    fn flv_stream(tags: &[Vec<u8>]) -> Vec<u8> {
        let mut s = b"FLV".to_vec();
        s.push(1);
        s.push(0x05);
        s.extend_from_slice(&9u32.to_be_bytes());
        let mut prev = 0u32;
        for t in tags {
            s.extend_from_slice(&prev.to_be_bytes());
            s.extend_from_slice(t);
            prev = t.len() as u32;
        }
        s
    }

    #[derive(Default)]
    struct CaptureSink {
        frames: Vec<Vec<u8>>,
        pts: Vec<u64>,
        caps: Vec<Caps>,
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
                        self.pts.push(f.timing.pts_ns);
                    }
                    PipelinePacket::CapsChanged(c) => self.caps.push(c),
                    _ => {}
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    async fn run_demux(d: &mut FlvDemux, stream: &[u8], sink: &mut CaptureSink) {
        let frame = Frame::from_system_bytes(stream.to_vec(), FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), sink)
            .await
            .unwrap();
        d.process(PipelinePacket::Eos, sink).await.unwrap();
    }

    #[test]
    fn caps_byte_stream_in_h264_out() {
        let d = FlvDemux::new();
        assert!(d.intercept_caps(&FlvDemux::input_caps()).is_ok());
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
        // The Matroska byte stream is the wrong container.
        let mkv = Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        };
        assert!(d.intercept_caps(&mkv).is_err());
    }

    #[tokio::test]
    async fn selects_video_or_audio_from_a_stream() {
        // Valid AVCC payloads (4-byte length prefix per NAL); the element
        // re-frames them Annex-B on the way out (M662).
        let v0 = [0u8, 0, 0, 2, 0x65, 0x11];
        let v1 = [0u8, 0, 0, 2, 0x41, 0x22];
        let a0 = [0x33u8, 0x44];
        let a1 = [0x55u8, 0x66];
        let stream = flv_stream(&[
            tag(9, 0, &avc_nalu(&v0)),
            tag(8, 0, &aac_raw(&a0)),
            tag(9, 40, &avc_nalu(&v1)),
            tag(8, 40, &aac_raw(&a1)),
        ]);

        // Default selects H.264: only the two video AUs come out, PTS in ns.
        let mut video = FlvDemux::new();
        video.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut vsink = CaptureSink::default();
        run_demux(&mut video, &stream, &mut vsink).await;
        let v0_annexb = alloc::vec![0u8, 0, 0, 1, 0x65, 0x11];
        let v1_annexb = alloc::vec![0u8, 0, 0, 1, 0x41, 0x22];
        assert_eq!(
            vsink.frames,
            alloc::vec![v0_annexb, v1_annexb],
            "video only, Annex-B framed"
        );
        assert_eq!(vsink.pts, alloc::vec![0, 40_000_000], "ms timestamps to ns");
        assert_eq!(video.emitted(), 2);

        // stream=aac selects AAC: only the two audio frames come out (raw,
        // there is no ASC in this stream to ADTS-frame from).
        let mut audio = FlvDemux::new().with_stream(FlvStream::Aac);
        audio.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut asink = CaptureSink::default();
        run_demux(&mut audio, &stream, &mut asink).await;
        assert_eq!(
            asink.frames,
            alloc::vec![a0.to_vec(), a1.to_vec()],
            "audio only"
        );
    }

    #[tokio::test]
    async fn converts_avcc_whose_length_prefix_looks_like_a_start_code() {
        use crate::annexb::{ANNEX_B_START_CODE, AVCC_LENGTH_SIZE, START_CODE_PREFIX};
        // the shortest NAL whose 4-byte length prefix begins `00 00 01`
        let mut length_prefix = [0u8; AVCC_LENGTH_SIZE];
        length_prefix[..START_CODE_PREFIX.len()].copy_from_slice(&START_CODE_PREFIX);
        let mut slice = alloc::vec![0x22u8; u32::from_be_bytes(length_prefix) as usize];
        slice[0] = 0x41;
        let mut au = length_prefix.to_vec();
        au.extend_from_slice(&slice);
        let stream = flv_stream(&[tag(9, 0, &avc_nalu(&au))]);

        let mut video = FlvDemux::new();
        video.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut vsink = CaptureSink::default();
        run_demux(&mut video, &stream, &mut vsink).await;
        let mut expected = ANNEX_B_START_CODE.to_vec();
        expected.extend_from_slice(&slice);
        assert_eq!(
            vsink.frames,
            alloc::vec![expected],
            "length prefix replaced by a start code"
        );
    }

    #[tokio::test]
    async fn prepends_param_sets_and_adts_frames_from_configs() {
        // A stream opening with the avcC / ASC sequence headers: the video AUs
        // convert to Annex-B with SPS/PPS prepended to the first; the audio AUs
        // come out ADTS-framed with concrete caps announced (M662).
        let sps = [0x67u8, 0x42, 0x00, 0x1E];
        let pps = [0x68u8, 0xCE, 0x3C, 0x80];
        let avcc = crate::annexb::avcc_record(&[&sps, &pps]);
        let mut video_config_body = alloc::vec![0x17u8, 0x00, 0, 0, 0];
        video_config_body.extend_from_slice(&avcc);
        // 48 kHz (index 3) stereo AAC-LC ASC.
        let mut audio_config_body = alloc::vec![0xAFu8, 0x00];
        audio_config_body.extend_from_slice(&[0x11, 0x90]);
        let idr = [0u8, 0, 0, 2, 0x65, 0x11];
        let p = [0u8, 0, 0, 2, 0x41, 0x22];
        let stream = flv_stream(&[
            tag(9, 0, &video_config_body),
            tag(8, 0, &audio_config_body),
            tag(9, 0, &avc_nalu(&idr)),
            tag(8, 0, &aac_raw(&[0xAB, 0xCD])),
            tag(9, 40, &avc_nalu(&p)),
        ]);

        let mut video = FlvDemux::new();
        video.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut vsink = CaptureSink::default();
        run_demux(&mut video, &stream, &mut vsink).await;
        let mut first = Vec::new();
        for nal in [&sps[..], &pps[..], &[0x65, 0x11][..]] {
            first.extend_from_slice(&[0, 0, 0, 1]);
            first.extend_from_slice(nal);
        }
        assert_eq!(
            vsink.frames[0], first,
            "SPS/PPS from the avcC lead the first AU"
        );
        assert_eq!(
            vsink.frames[1],
            alloc::vec![0, 0, 0, 1, 0x41, 0x22],
            "later AUs unprefixed"
        );

        let mut audio = FlvDemux::new().with_stream(FlvStream::Aac);
        audio.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut asink = CaptureSink::default();
        run_demux(&mut audio, &stream, &mut asink).await;
        // 7-byte ADTS header (48 kHz stereo LC) then the raw frame.
        assert_eq!(asink.frames[0].len(), 9, "ADTS framed");
        assert_eq!(&asink.frames[0][..2], &[0xFF, 0xF1], "ADTS syncword");
        assert_eq!(
            &asink.frames[0][7..],
            &[0xAB, 0xCD],
            "payload after the header"
        );
        assert_eq!(
            asink.caps,
            alloc::vec![Caps::Audio {
                format: AudioFormat::Aac,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED
            }],
            "concrete audio caps announced from the ASC"
        );
    }

    #[tokio::test]
    async fn sends_an_eld_config_ahead_of_raw_units() {
        // AAC-ELD 48 kHz stereo, an object type ADTS has no profile for
        let eld_config = [0xF8u8, 0xE6, 0x40, 0x00];
        let units = [[0x7Eu8, 0x89, 0xB4], [0x56, 0x78, 0x9A]];
        let mut audio_config_body = alloc::vec![0xAFu8, 0x00];
        audio_config_body.extend_from_slice(&eld_config);
        let stream = flv_stream(&[
            tag(8, 0, &audio_config_body),
            tag(8, 0, &aac_raw(&units[0])),
            tag(8, 10, &aac_raw(&units[1])),
        ]);

        let mut audio = FlvDemux::new().with_stream(FlvStream::Aac);
        audio.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut asink = CaptureSink::default();
        run_demux(&mut audio, &stream, &mut asink).await;
        assert_eq!(
            asink.frames,
            alloc::vec![eld_config.to_vec(), units[0].to_vec(), units[1].to_vec()],
            "the config leads, then each unit unframed"
        );
        assert_eq!(
            asink.caps,
            alloc::vec![Caps::Audio {
                format: AudioFormat::Aac,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED
            }],
            "caps read past the escaped object type"
        );
    }

    #[tokio::test]
    async fn sends_a_core_rate_sbr_config_ahead_of_raw_units() {
        // fate-suite aac/al_sbr_sr_48_2_fsaac48.mp4: AAC-LC at 48 kHz, then SBR announced at 48 kHz
        let sbr_config = [0x11u8, 0x90, 0x56, 0xE5, 0x98];
        let units = [[0x21u8, 0x10, 0x04], [0x60, 0x8C, 0x1A]];
        let mut audio_config_body = alloc::vec![0xAFu8, 0x00];
        audio_config_body.extend_from_slice(&sbr_config);
        let stream = flv_stream(&[
            tag(8, 0, &audio_config_body),
            tag(8, 0, &aac_raw(&units[0])),
            tag(8, 10, &aac_raw(&units[1])),
        ]);

        let mut audio = FlvDemux::new().with_stream(FlvStream::Aac);
        audio.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut asink = CaptureSink::default();
        run_demux(&mut audio, &stream, &mut asink).await;
        assert_eq!(
            asink.frames,
            alloc::vec![sbr_config.to_vec(), units[0].to_vec(), units[1].to_vec()],
            "ADTS would make a decoder double the core rate"
        );
    }

    fn amf0_string(s: &str) -> Vec<u8> {
        let mut v = alloc::vec![0x02u8]; // STRING marker
        v.extend_from_slice(&(s.len() as u16).to_be_bytes());
        v.extend_from_slice(s.as_bytes());
        v
    }

    fn amf0_number(n: f64) -> Vec<u8> {
        let mut v = alloc::vec![0x00u8]; // NUMBER marker
        v.extend_from_slice(&n.to_be_bytes());
        v
    }

    /// An `onMetaData` script body: the event name + an ECMA array of `props`
    /// (each value already AMF0-encoded with its marker).
    fn on_metadata(props: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut b = amf0_string("onMetaData");
        b.push(0x08); // ECMA_ARRAY
        b.extend_from_slice(&(props.len() as u32).to_be_bytes());
        for (k, v) in props {
            b.extend_from_slice(&(k.len() as u16).to_be_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(v);
        }
        b.extend_from_slice(&0u16.to_be_bytes()); // empty key
        b.push(0x09); // OBJECT_END
        b
    }

    #[test]
    fn parse_on_metadata_extracts_string_tags() {
        let body = on_metadata(&[
            ("width", amf0_number(1280.0)),
            ("encoder", amf0_string("Lavf58.76.100")),
            ("title", amf0_string("Clip")),
        ]);
        let tags = parse_on_metadata(&body);
        // The number is walked past; the two string fields become typed tags.
        assert_eq!(
            tags.tags(),
            &[
                Tag::Encoder("Lavf58.76.100".into()),
                Tag::Title("Clip".into())
            ]
        );
        // A body that is not onMetaData yields nothing.
        assert!(parse_on_metadata(&amf0_string("onCuePoint")).is_empty());
    }

    #[test]
    fn parse_on_metadata_bounds_nesting_depth() {
        // A pathologically nested object must not overflow the stack: parsing
        // bails at the depth cap and returns gracefully.
        let mut body = amf0_string("onMetaData");
        body.push(0x03); // OBJECT
                         // Many levels of `{"a": {` opened and never closed.
        for _ in 0..10_000 {
            body.extend_from_slice(&(1u16).to_be_bytes());
            body.push(b'a');
            body.push(0x03); // nested OBJECT value
        }
        assert!(parse_on_metadata(&body).is_empty());
    }

    #[tokio::test]
    async fn posts_on_metadata_tags_on_the_bus() {
        use g2g_core::{Bus, BusMessage};
        let (bus, handle) = Bus::new(8);
        let meta = on_metadata(&[
            ("width", amf0_number(640.0)),
            ("encoder", amf0_string("g2g")),
        ]);
        let stream = flv_stream(&[
            tag(18, 0, &meta),
            tag(9, 0, &avc_nalu(&[0, 0, 0, 2, 0x65, 0xAA])),
        ]);

        let mut d = FlvDemux::new().with_bus(handle);
        d.configure_pipeline(&FlvDemux::input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        run_demux(&mut d, &stream, &mut sink).await;

        assert_eq!(
            sink.frames,
            alloc::vec![alloc::vec![0, 0, 0, 1, 0x65, 0xAA]],
            "the video AU still flows, Annex-B framed"
        );
        let mut posted = None;
        while let Some(m) = bus.try_recv() {
            if let BusMessage::Tag { tags: t, .. } = m {
                posted = Some(t);
            }
        }
        assert_eq!(
            posted.expect("a Tag message was posted").tags(),
            &[Tag::Encoder("g2g".into())]
        );
    }

    #[test]
    fn output_caps_track_the_selection() {
        assert!(matches!(
            FlvDemux::output_caps(FlvStream::H264),
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                alignment: g2g_core::BitstreamAlignment::AccessUnit,
                ..
            }
        ));
        assert!(matches!(
            FlvDemux::output_caps(FlvStream::Aac),
            Caps::Audio {
                format: AudioFormat::Aac,
                ..
            }
        ));
    }

    #[test]
    fn stream_property_round_trips_and_drives_output() {
        let mut d = FlvDemux::new();
        assert_eq!(
            d.get_property("stream"),
            Some(PropValue::Str("h264".into()))
        );

        d.set_property("stream", PropValue::Str("aac".into()))
            .unwrap();
        assert_eq!(d.stream(), FlvStream::Aac);

        // An unsupported codec name is rejected, leaving the selection unchanged.
        assert_eq!(
            d.set_property("stream", PropValue::Str("theora".into())),
            Err(PropError::Value)
        );
        assert_eq!(d.stream(), FlvStream::Aac);

        let CapsConstraint::DerivedOutput(f) = d.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let out = f(&FlvDemux::input_caps());
        assert!(matches!(
            out.alternatives(),
            [Caps::Audio {
                format: AudioFormat::Aac,
                ..
            }]
        ));
    }
}
