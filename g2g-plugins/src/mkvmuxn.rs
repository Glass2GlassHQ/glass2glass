// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Matroska / WebM multiplexer element: N elementary streams in
//! (H.264 / H.265 video + AAC audio), one Matroska byte stream out, so a muxed
//! recording carries video and audio together:
//!
//! ```text
//! videotestsrc ! x264enc ! matroskamux name=m
//! audiotestsrc ! avenc_aac ! m.
//! m. ! filesink location=av.mkv
//! ```
//!
//! A [`MultiInputElement`] (input pad order = track order = Matroska TrackNumber):
//! each pad takes one elementary stream, and access units interleave by
//! presentation timestamp via the [`InputAggregator`] merge before being
//! written to their track's SimpleBlocks. The Tracks element (one TrackEntry per
//! stream) is built once every track has its `CodecPrivate`, which arrives in-band:
//! a video track's avcC / hvcC record is synthesised from the parameter sets in
//! the first IDR, an audio track's AudioSpecificConfig from the first ADTS header
//! (the AAC bytes are written de-ADTS'd, and video NALUs AVCC length-prefixed, the
//! framing the Matroska codec mappings expect).
//!
//! Reachable from the `gst-launch` fan-in syntax: registered as the `matroskamux`
//! muxer in `default_registry`, so any number of input links builds this element,
//! the way gst's request sink pads do. Video is H.264/H.265 (avcC/hvcC + AVCC samples), VP8/VP9 (raw
//! frames, no CodecPrivate), AV1 (`V_AV1`, av1C `CodecPrivate` from the
//! sequence header, temporal delimiters stripped), AV2 (`V_AV2`, the same with an
//! av2C), MPEG-2 and MPEG-4 Part 2
//! (the start-code headers ahead of the first GOP or picture as `CodecPrivate`),
//! Theora (the in-band headers Xiph-laced), ProRes (the profile fourcc, each
//! frame without its `icpf` header), I420, YUY2 and UYVY raw video
//! (`V_UNCOMPRESSED` with a `ColourSpace` fourcc) or a tagged long-tail codec
//! (`V_MS/VFW/FOURCC` or `V_QUICKTIME` behind its in-band container header);
//! audio is AAC (ASC),
//! Opus (an in-band `OpusHead` verbatim, else a synthesised one, plus the
//! `CodecDelay` / `SeekPreRoll` its mapping needs), Vorbis (the in-band
//! identification, comment and setup headers Xiph-laced), FLAC (the in-band
//! `fLaC` header), MP2, MP3, AC-3, E-AC-3, PCM (`A_PCM/*` with its `BitDepth`), or
//! A-law, mu-law, IMA ADPCM and RIFF-tagged audio (`A_MS/ACM` behind a WAVEFORMATEX), so VP9 + Opus
//! muxes a WebM. A `Caps::Text{Utf8}` pad adds a subtitle track: one cue per frame,
//! written as a `BlockGroup` whose `BlockDuration` is the cue's display window, in
//! the `S_TEXT/*` syntax the `subtitle-format` property picks. A `Caps::SubPicture`
//! pad adds a bitmap subtitle track: `S_VOBSUB` or `S_DVBSUB` by the pad's
//! format, with the out-of-band configuration each needs (the `.idx` text, the
//! page ids) taken from the config blob the stream carries ahead of its first cue
//! and written as the track's `CodecPrivate`. Every A/V input pad must carry a
//! stream (a pad that ends without an access unit stalls the build).

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_period_ns;
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, Target};
#[cfg(feature = "metadata")]
use g2g_core::meta::CropMeta;
use g2g_core::meta::CropRectangle;

use g2g_core::{
    g2g_error, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, Chapter, CodecTag,
    Colorimetry, ConfigureOutcome, ElementMetadata, FrameTiming, G2gError, InputAggregator,
    MultiInputElement, OutputSink, PipelinePacket, PixelAspect, PropError, PropKind, PropValue,
    PropertySpec, Rate, RawVideoFormat, SubPictureFormat, TagList, TagNamespace, TextFormat,
    VideoCodec,
};

use crate::aacparse::{is_leading_aac_config, muxer_access_unit};
use crate::compositiondelay::{EarlyFrames, SharedCompositionDelay};
use crate::dolbyvision::{DolbyVisionConfig, DolbyVisionSignalling, PROFILE_OF_ANOTHER_CODEC};
use crate::dvbsub::DEFAULT_PAGE_ID;
use crate::fmp4mux::{avcc_record, hvcc_record, video_sample, VideoGeometry};
use crate::livemux::{wall_clock_ns, LiveMuxDeadline, LIVE_MUX_LATENCY_PROPERTY};
use crate::matroska::{
    default_page_blob, finalize_seekable, prores_frame_without_header, subpicture_block,
    subpicture_config, subpicture_mkv_codec, subtitle_format_from_str, subtitle_format_str,
    text_codec_private, xiph_codec_private, MatroskaMuxer, MkvCodec, MkvTrackConfig, MkvTrackSpec,
};
use crate::mp4muxn::frame_period_ns;
use crate::mux::{
    aac_track_init, audio_header_config, audio_layout_changed, audio_track_params,
    every_track_header_ready, is_audio_config_packet, keyframe_codec_config, opus_head_track_init,
    push_muxed_bytes, refused_input, refused_input_because, require_header_config_at_end,
    video_header_config, vorbis_headers, xiph_header, AudioTrackInit, AudioTrackParams,
    InputPriming, CODEC_CONFIG,
};
use crate::ogg::{is_theora_header, THEORA_HEADER_TYPES, THEORA_MAGIC};
use crate::streamtags::MuxerTags;
use crate::subparse::frame_subtitle_block;
use crate::tagproperty::TagsProperty;
use crate::uncompressedvideo::raw_video_fourcc;
use crate::waveformat::wave_format_ex;

/// The properties the Matroska muxer exposes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MkvMuxSettings {
    /// Live / streamable mode (the gst `streamable` property): suppress the `Cues`
    /// seek index normally appended at EOS. The Cues let a read-to-end file seek,
    /// but a live consumer (a pipe, an HTTP push) cannot seek and the muxer would
    /// have to hold the cluster positions to the end; `streamable` drops it (and
    /// the positions it would have collected) so the output is a pure forward
    /// stream: an unknown-size Segment and unknown-size Clusters, nothing patched
    /// at EOS. Off by default (a recording stays seekable).
    pub(crate) streamable: bool,
    /// Two-pass / seekable-finalize mode: buffer the whole file and emit
    /// it once at EOS with a front `SeekHead` indexing Info / Tracks / Cues, so
    /// the file seeks from byte 0 without reading past the Clusters, and with a
    /// real `Info` `Duration`, which only a caller holding the whole file
    /// can fill in. Costs one file-sized buffer; mutually exclusive with
    /// `streamable`, whose live stream has no length to declare.
    pub(crate) seekable: bool,
    /// The on-disk syntax a `Caps::Text` pad's cues are written in: the
    /// `S_TEXT/*` CodecID and the block framing that goes with it. The pad always
    /// carries plain cue text; this only picks how it is stored.
    pub(crate) subtitle_format: TextFormat,
    /// The `dvbsub-page-id` property: the composition and ancillary page an
    /// `S_DVBSUB` track's `CodecPrivate` names when the stream carries no page-id
    /// config blob of its own.
    pub(crate) dvbsub_page_id: u16,
    pub(crate) dolby_vision: DolbyVisionSignalling,
}

impl Default for MkvMuxSettings {
    fn default() -> Self {
        Self {
            streamable: false,
            seekable: false,
            subtitle_format: TextFormat::Utf8,
            dvbsub_page_id: DEFAULT_PAGE_ID,
            dolby_vision: DolbyVisionSignalling::default(),
        }
    }
}

pub(crate) const MKV_MUX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "streamable",
        PropKind::Bool,
        "live mode: omit the seekable Cues index written at EOS",
    )
    .with_default("false"),
    PropertySpec::new(
        "seekable",
        PropKind::Bool,
        "two-pass mode: buffer the file and finalize with a front SeekHead",
    )
    .with_default("false"),
    PropertySpec::new(
        "subtitle-format",
        PropKind::Str,
        "storage syntax for a text input: utf8 (S_TEXT/UTF8) | ass (S_TEXT/ASS)",
    )
    .with_default("utf8"),
    PropertySpec::new(
        "dvbsub-page-id",
        PropKind::Uint,
        "composition and ancillary page an S_DVBSUB track declares when the stream carries no page-id config",
    )
    .with_default("1"),
    DolbyVisionSignalling::SPEC,
    TagsProperty::SPEC,
    LIVE_MUX_LATENCY_PROPERTY,
];

impl MkvMuxSettings {
    pub(crate) fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            // streamable (pure forward stream) and seekable (whole-file buffer)
            // are opposites; setting both is a configuration error.
            "streamable" => {
                let v = value.as_bool().ok_or(PropError::Type)?;
                if v && self.seekable {
                    return Err(PropError::Type);
                }
                self.streamable = v;
            }
            "seekable" => {
                let v = value.as_bool().ok_or(PropError::Type)?;
                if v && self.streamable {
                    return Err(PropError::Type);
                }
                self.seekable = v;
            }
            "subtitle-format" => {
                let v = value.as_str().ok_or(PropError::Type)?;
                self.subtitle_format = subtitle_format_from_str(v).ok_or(PropError::Value)?;
            }
            "dvbsub-page-id" => {
                self.dvbsub_page_id = u16::try_from(value.as_uint().ok_or(PropError::Type)?)
                    .map_err(|_| PropError::Value)?;
            }
            "dolby-vision-profile" => {
                self.dolby_vision = DolbyVisionSignalling::from_property(&value)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "streamable" => Some(PropValue::Bool(self.streamable)),
            "seekable" => Some(PropValue::Bool(self.seekable)),
            "subtitle-format" => Some(PropValue::Str(
                subtitle_format_str(self.subtitle_format)
                    .unwrap_or("utf8")
                    .into(),
            )),
            "dvbsub-page-id" => Some(PropValue::Uint(self.dvbsub_page_id as u64)),
            "dolby-vision-profile" => Some(PropValue::Str(self.dolby_vision.name())),
            _ => None,
        }
    }

    /// The `S_TEXT/*` syntax a text pad's cues are written in: [`TextFormat::Utf8`]
    /// (the default, `S_TEXT/UTF8`, which ffmpeg reports as `subrip`) or
    /// [`TextFormat::Ssa`] (`S_TEXT/ASS`, cues framed as `Dialogue` fields behind
    /// an ASS script header `CodecPrivate`). Any other value leaves the default.
    pub(crate) fn set_subtitle_format(&mut self, format: TextFormat) {
        if subtitle_format_str(format).is_some() {
            self.subtitle_format = format;
        }
    }

    /// One text cue as a block in the track's `S_TEXT/*` syntax. `read_order` is
    /// the pad's ASS event counter, advanced here.
    pub(crate) fn text_block(&self, cue: &[u8], read_order: &mut u64) -> Vec<u8> {
        let seq = *read_order;
        *read_order = seq.saturating_add(1);
        let text = alloc::string::String::from_utf8_lossy(cue);
        frame_subtitle_block(&text, self.subtitle_format, seq).into_bytes()
    }
}

/// What an input pad carries, learned from its negotiated caps at configure.
#[derive(Debug, Clone, Copy)]
enum PadKind {
    Video(VideoCodec),
    RawVideo(RawVideoFormat),
    Audio {
        format: AudioFormat,
        channels: u8,
        rate: u32,
    },
    /// A timed-text subtitle pad: the pad carries one plain-UTF-8 cue per
    /// frame, timed by the frame's PTS + duration. The on-disk `S_TEXT/*` syntax
    /// is the muxer's `subtitle-format`, not the pad's.
    Text,
    /// A bitmap subtitle pad: each frame is one cue (a VobSub subpicture
    /// unit, a DVB display set), and the out-of-band configuration each format
    /// needs arrives in band ahead of the first cue, the way both demuxers and
    /// `vobsubsrc` send it.
    SubPicture(SubPictureFormat),
}

/// A track's init data, captured from its first access unit. `param_sets` is the
/// H.26x SPS/PPS the avcC/hvcC `CodecPrivate` needs (empty for VP8/VP9, which
/// carry none); `config` is the audio `CodecPrivate` (AAC AudioSpecificConfig or
/// Opus `OpusHead`).
#[derive(Debug, Clone)]
enum TrackInit {
    Video {
        codec: VideoCodec,
        geometry: VideoGeometry,
        param_sets: Vec<Vec<u8>>,
    },
    RawVideo {
        format: RawVideoFormat,
        geometry: VideoGeometry,
    },
    Audio(AudioTrackInit),
    /// A subtitle track: it needs nothing from the stream, so it is ready at
    /// configure. The on-disk syntax comes from the muxer's `subtitle-format`.
    Text,
    /// A bitmap subtitle track: `codec_private` is the `.idx` text (`S_VOBSUB`)
    /// or the page-id blob (`S_DVBSUB`). Like a text track it is ready at
    /// configure, so a stream whose first cue is minutes in does not hold the
    /// Tracks element back; an in-band config blob replaces the bytes while the
    /// element is still unwritten.
    SubPicture {
        format: SubPictureFormat,
        codec_private: Vec<u8>,
    },
}

/// Muxes N elementary streams into one Matroska byte stream, PTS-ordered.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::mkvmuxn::MkvMuxN;
///
/// let element = MkvMuxN::new(2).with_streamable(true);
/// ```
#[derive(Debug)]
pub struct MkvMuxN {
    inputs: usize,
    /// Per-pad stream kind, learned at configure (the Tracks element needs all).
    kinds: Vec<Option<PadKind>>,
    /// Per-pad track init, captured from the first AU. Geometry comes from the
    /// caps; video parameter sets / audio ASC come in-band from the first AU.
    inits: Vec<Option<TrackInit>>,
    /// Per-pad video caps geometry, recorded at configure.
    geometry: Vec<VideoGeometry>,
    colorimetry: Vec<Colorimetry>,
    frame_ns: Vec<u64>,
    // per input, the picture period its caps declare, 0 without one
    default_durations_ns: Vec<u64>,
    // per input, from its first frame
    clean_apertures: Vec<Option<CropRectangle>>,
    // per input, from the video keyframe its CodecPrivate came from
    dolby_vision: Vec<Option<DolbyVisionConfig>>,
    agg: InputAggregator<Frame>,
    composition_delay: SharedCompositionDelay,
    deadline: LiveMuxDeadline,
    /// Built lazily once every track has its init (the Tracks element needs all).
    mux: Option<MatroskaMuxer>,
    emitted: u64,
    /// Set once the EOS `Cues` index has been flushed, so it is emitted only once.
    cues_emitted: bool,
    settings: MkvMuxSettings,
    /// The buffered file bytes in `seekable` mode.
    pending: Vec<u8>,
    /// Whole-file metadata, written as an untargeted `Tag`.
    tags: TagsProperty,
    /// Per-input metadata, written as `Targets`-scoped `Tag`s in the same `Tags`
    /// element. One (possibly empty) list per input pad.
    track_tags: Vec<TagList>,
    stream_tags: MuxerTags,
    /// The table of contents, written as a `Chapters` element.
    chapters: Vec<Chapter>,
    /// Per-pad ASS event counter: the `ReadOrder` field leading each block.
    text_seq: Vec<u64>,
    priming: InputPriming,
    // per input, the `CodecDelay` in the track entry
    codec_delays_ns: Vec<u64>,
    // the Vorbis or Theora header packets each pad sent before the ones its CodecPrivate needs were all in
    xiph_headers: Vec<Vec<Vec<u8>>>,
}

impl MkvMuxN {
    pub fn new(inputs: usize) -> Self {
        assert!(inputs > 0, "MkvMuxN needs at least one input");
        Self {
            inputs,
            kinds: alloc::vec![None; inputs],
            inits: alloc::vec![None; inputs],
            geometry: alloc::vec![VideoGeometry::default(); inputs],
            colorimetry: alloc::vec![Colorimetry::UNKNOWN; inputs],
            frame_ns: alloc::vec![0; inputs],
            default_durations_ns: alloc::vec![0; inputs],
            clean_apertures: alloc::vec![None; inputs],
            dolby_vision: alloc::vec![None; inputs],
            agg: InputAggregator::new(inputs),
            deadline: LiveMuxDeadline::default(),
            mux: None,
            emitted: 0,
            cues_emitted: false,
            settings: MkvMuxSettings::default(),
            pending: Vec::new(),
            tags: TagsProperty::default(),
            track_tags: alloc::vec![TagList::new(); inputs],
            stream_tags: MuxerTags::new(inputs),
            chapters: Vec::new(),
            text_seq: alloc::vec![0; inputs],
            priming: InputPriming::new(inputs),
            codec_delays_ns: alloc::vec![0; inputs],
            composition_delay: SharedCompositionDelay::new(inputs, EarlyFrames::Dropped),
            xiph_headers: alloc::vec![Vec::new(); inputs],
        }
    }

    /// Attach whole-file metadata, written as a `Tags` element in the header.
    pub fn with_tags(mut self, tags: TagList) -> Self {
        self.tags.set_list(tags);
        self
    }

    /// Attach metadata scoped to one input pad's track: written as a `Tag` whose
    /// `Targets` names that track's `TagTrackUID`, so a reader (ffmpeg, the g2g
    /// demuxer) reports it on that elementary stream rather than the file. Out-of
    /// range inputs are ignored.
    ///
    /// A tag every input carries identically moves up to the untargeted
    /// whole-file `Tag` instead (`g2g_core::split_tags`), and a tag also set by
    /// [`with_tags`](Self::with_tags) is not repeated per track unless the value
    /// differs, in which case the track's value stands for that track.
    pub fn with_track_tags(mut self, input: usize, tags: TagList) -> Self {
        if input < self.inputs {
            self.track_tags[input] = tags;
        }
        self
    }

    /// Attach the table of contents, written as a `Chapters` element in the
    /// header. Chapter times are stream-time nanoseconds. Builder only: a
    /// launch line has no syntax for a nested chapter list.
    pub fn with_chapters(mut self, chapters: Vec<Chapter>) -> Self {
        self.chapters = chapters;
        self
    }

    /// Live mode: suppress the EOS `Cues` index (see `streamable`).
    pub fn with_streamable(mut self, streamable: bool) -> Self {
        self.settings.streamable = streamable;
        self
    }

    /// Two-pass mode: buffer the file and finalize it at EOS with a front
    /// `SeekHead` (see the field note).
    pub fn with_seekable(mut self, seekable: bool) -> Self {
        self.settings.seekable = seekable;
        self
    }

    /// The `S_TEXT/*` syntax a text pad's cues are written in: [`TextFormat::Utf8`]
    /// (the default, `S_TEXT/UTF8`, which ffmpeg reports as `subrip`) or
    /// [`TextFormat::Ssa`] (`S_TEXT/ASS`, cues framed as `Dialogue` fields behind
    /// an ASS script header `CodecPrivate`). Any other value leaves the default:
    /// the pad always carries plain cue text, this only picks how it is stored.
    pub fn with_subtitle_format(mut self, format: TextFormat) -> Self {
        self.settings.set_subtitle_format(format);
        self
    }

    /// The composition and ancillary page an `S_DVBSUB` track's `CodecPrivate`
    /// names for a stream that carries no page-id config blob of its own. A blob
    /// wins over this.
    pub fn with_dvbsub_page_id(mut self, page_id: u16) -> Self {
        self.settings.dvbsub_page_id = page_id;
        self
    }

    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn output_caps_value() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        }
    }

    fn mkv_audio_codec(format: AudioFormat) -> Option<MkvCodec> {
        Some(match format {
            AudioFormat::Aac => MkvCodec::Aac,
            AudioFormat::Opus => MkvCodec::Opus,
            AudioFormat::Vorbis => MkvCodec::Vorbis,
            AudioFormat::Flac => MkvCodec::Flac,
            AudioFormat::Mp2 => MkvCodec::Mp2,
            AudioFormat::Mp3 => MkvCodec::Mp3,
            AudioFormat::Ac3 => MkvCodec::Ac3,
            AudioFormat::Eac3 => MkvCodec::Eac3,
            AudioFormat::Dts => MkvCodec::Dts,
            AudioFormat::Wavpack => MkvCodec::Wavpack,
            AudioFormat::Alaw | AudioFormat::Mulaw | AudioFormat::ImaAdpcm => {
                MkvCodec::AcmAudio(format)
            }
            // a MOV sample entry has no Matroska audio codec ID ffmpeg or gst reads
            AudioFormat::Tagged(tag) if tag.namespace == TagNamespace::Riff => {
                MkvCodec::TaggedAudio(tag)
            }
            _ if g2g_core::pcm_formats().contains(&format) => MkvCodec::Pcm {
                format,
                big_endian: false,
            },
            _ => return None,
        })
    }

    fn pad_kind_for(caps: &Caps) -> Option<PadKind> {
        match caps {
            Caps::CompressedVideo {
                codec:
                    c @ (VideoCodec::H264
                    | VideoCodec::H265
                    | VideoCodec::H266
                    | VideoCodec::Vp8
                    | VideoCodec::Vp9
                    | VideoCodec::Av1
                    | VideoCodec::Av2
                    | VideoCodec::Mjpeg
                    | VideoCodec::Mpeg2
                    | VideoCodec::Mpeg4Part2
                    | VideoCodec::Theora
                    | VideoCodec::ProRes { .. }
                    | VideoCodec::Tagged(_)),
                ..
            } => Some(PadKind::Video(*c)),
            // ffmpeg reads v210 only from a `V_MS/VFW/FOURCC` track
            Caps::RawVideo { format, .. }
                if *format != RawVideoFormat::V210 && raw_video_fourcc(*format).is_some() =>
            {
                Some(PadKind::RawVideo(*format))
            }
            Caps::Audio {
                format,
                channels,
                sample_rate,
                ..
            } if Self::mkv_audio_codec(*format).is_some() => Some(PadKind::Audio {
                format: *format,
                channels: *channels,
                rate: *sample_rate,
            }),
            // Only the elementary cue form: a `Text` pad of a document format
            // (`Srt` / `Ssa` / `Ttml`) carries whole-file bytes, not timed cues.
            Caps::Text {
                format: TextFormat::Utf8,
            } => Some(PadKind::Text),
            // Only a format with a Matroska codec mapping: an `S_HDMV/PGS` track
            // is not one this muxer writes.
            Caps::SubPicture { format } if subpicture_mkv_codec(*format).is_some() => {
                Some(PadKind::SubPicture(*format))
            }
            _ => None,
        }
    }

    fn audio_format(&self, input: usize) -> Option<AudioFormat> {
        match self.kinds[input] {
            Some(PadKind::Audio { format, .. }) => Some(format),
            _ => None,
        }
    }

    // the AudioSpecificConfig captured for an AAC pad, None before its first frame
    fn aac_config(&self, input: usize) -> Option<&[u8]> {
        match &self.inits[input] {
            Some(TrackInit::Audio(audio)) => audio.aac_config(),
            _ => None,
        }
    }

    // what the pad's track header waits for from its stream
    fn header_config(&self, input: usize) -> &'static str {
        match self.kinds[input] {
            Some(PadKind::Video(codec)) => video_header_config(codec),
            Some(PadKind::Audio { format, .. }) => audio_header_config(format),
            _ => CODEC_CONFIG,
        }
    }

    // the Matroska track a pad writes, counting only the pads that carry a track
    fn track_index(&self, input: usize) -> usize {
        self.inits[..input].iter().flatten().count()
    }

    /// Capture a pad's track init from its first access unit, if not already set.
    fn capture_init(&mut self, input: usize, au: &[u8]) -> Result<(), G2gError> {
        if self.inits[input].is_some() {
            return Ok(());
        }
        match self.kinds[input] {
            Some(PadKind::Video(codec)) => {
                let geometry = self.geometry[input];
                match codec {
                    // the parameter sets, sequence header or start-code headers ride the keyframe
                    VideoCodec::H264
                    | VideoCodec::H265
                    | VideoCodec::H266
                    | VideoCodec::Av1
                    | VideoCodec::Av2
                    | VideoCodec::Mpeg2
                    | VideoCodec::Mpeg4Part2 => {
                        if let Some(param_sets) = keyframe_codec_config(codec, au) {
                            self.dolby_vision[input] = self.settings.dolby_vision.stream_config(
                                codec,
                                au,
                                &geometry,
                                self.frame_ns[input],
                            );
                            let is_enhancement = self.dolby_vision[input]
                                .is_some_and(|config| config.is_enhancement_track());
                            if is_enhancement {
                                g2g_error!(
                                    Target::category(short_type_name::<Self>()),
                                    "input {input} is a Dolby Vision enhancement layer, which Matroska has no track for"
                                );
                                return Err(G2gError::CapsMismatch);
                            }
                            self.inits[input] = Some(TrackInit::Video {
                                codec,
                                geometry,
                                param_sets,
                            });
                        }
                    }
                    // the container header leads a tagged stream in band
                    VideoCodec::Tagged(_) => {
                        self.inits[input] = Some(TrackInit::Video {
                            codec,
                            geometry,
                            param_sets: alloc::vec![au.to_vec()],
                        });
                    }
                    // the identification, comment and setup headers lead the frames in band
                    VideoCodec::Theora => {
                        if !is_theora_header(au) {
                            return Ok(());
                        }
                        self.xiph_headers[input].push(au.to_vec());
                        let headers = &self.xiph_headers[input];
                        let [ident, comment, setup] = THEORA_HEADER_TYPES
                            .map(|kind| xiph_header(headers, kind, THEORA_MAGIC));
                        let (Some(ident), Some(comment), Some(setup)) = (ident, comment, setup)
                        else {
                            return Ok(());
                        };
                        let config = xiph_codec_private(&[ident, comment, setup]);
                        self.inits[input] = Some(TrackInit::Video {
                            codec,
                            geometry,
                            param_sets: alloc::vec![config],
                        });
                    }
                    // VP8/VP9 carry no out-of-band parameter sets; the track is
                    // ready at the first frame (its CodecPrivate stays empty).
                    _ => {
                        self.inits[input] = Some(TrackInit::Video {
                            codec,
                            geometry,
                            param_sets: Vec::new(),
                        });
                    }
                }
            }
            Some(PadKind::Audio {
                format,
                channels,
                rate,
            }) => match format {
                // AAC's AudioSpecificConfig is synthesised from the first ADTS
                // header, or is the frame leading a raw stream.
                AudioFormat::Aac => {
                    self.inits[input] =
                        aac_track_init(short_type_name::<Self>(), channels, rate, au)?
                            .map(TrackInit::Audio);
                }
                // An Opus stream out of a container leads with its `OpusHead`
                // (M791's in-band convention), which becomes the `CodecPrivate`
                // verbatim so the source's real pre-skip survives; a freshly
                // encoded one has none, so the header is synthesized with
                // libopus' lookahead (M792).
                AudioFormat::Opus => {
                    let Some(init) =
                        opus_head_track_init(short_type_name::<Self>(), channels, rate, au)?
                    else {
                        return Ok(());
                    };
                    self.inits[input] = Some(TrackInit::Audio(init));
                }
                // Remux only: without the codebooks there is no decodable stream
                // to write, so the identification and setup headers must arrive in band.
                AudioFormat::Vorbis => {
                    if !is_audio_config_packet(format, au) {
                        return Ok(());
                    }
                    self.xiph_headers[input].push(au.to_vec());
                    let Some(headers) = vorbis_headers(&self.xiph_headers[input]) else {
                        return Ok(());
                    };
                    let params = audio_track_params(
                        short_type_name::<Self>(),
                        format,
                        channels,
                        rate,
                        headers.identification,
                    )?;
                    let config = xiph_codec_private(&[
                        headers.identification,
                        &headers.comment,
                        headers.setup,
                    ]);
                    self.inits[input] = Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params,
                        config,
                    }));
                }
                // the WAVEFORMATEX leads a tagged stream in band
                AudioFormat::Tagged(_) => {
                    let params =
                        audio_track_params(short_type_name::<Self>(), format, channels, rate, &[])?;
                    self.inits[input] = Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params,
                        config: au.to_vec(),
                    }));
                }
                AudioFormat::Flac => {
                    if !is_audio_config_packet(format, au) {
                        return Ok(());
                    }
                    let params =
                        audio_track_params(short_type_name::<Self>(), format, channels, rate, au)?;
                    self.inits[input] = Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params,
                        config: au.to_vec(),
                    }));
                }
                _ => {
                    let params =
                        audio_track_params(short_type_name::<Self>(), format, channels, rate, &[])?;
                    let config = match Self::mkv_audio_codec(format) {
                        // caps carry no ADPCM block size, so `adpcmdec`'s default stands
                        Some(MkvCodec::AcmAudio(_)) => {
                            let (wave_format, extension) = wave_format_ex(
                                format,
                                u16::from(params.channels),
                                params.sample_rate,
                                crate::adpcm::DEFAULT_BLOCK_ALIGN,
                            )
                            .ok_or_else(|| {
                                refused_input(
                                    short_type_name::<Self>(),
                                    &Caps::Audio {
                                        format,
                                        channels: params.channels,
                                        sample_rate: params.sample_rate,
                                        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
                                    },
                                )
                            })?;
                            wave_format.to_bytes(Some(&extension))
                        }
                        Some(MkvCodec::Wavpack) => crate::wavpackparse::matroska_codec_private(au)
                            .ok_or_else(not_a_wavpack_frame)?,
                        _ => Vec::new(),
                    };
                    self.inits[input] = Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params,
                        config,
                    }));
                }
            },
            // A raw video, text or bitmap subtitle track's init is fixed at configure; the
            // bitmap one's `CodecPrivate` is refined by an in-band config blob
            // instead (see `adopt_subpicture_config`).
            Some(PadKind::RawVideo(_))
            | Some(PadKind::Text)
            | Some(PadKind::SubPicture(_))
            | None => {}
        }
        Ok(())
    }

    fn queue_frame(&mut self, input: usize, mut frame: Frame, now_ns: Option<u64>) {
        if self
            .priming
            .timeline(input)
            .is_ahead_of_later_segment(&frame.timing)
        {
            return;
        }
        #[cfg(feature = "metadata")]
        if !self.priming.has_frame(input) {
            self.clean_apertures[input] = frame.meta.get::<CropMeta>().map(|crop| crop.rectangle);
        }
        let timing = &mut frame.timing;
        let past_stop_ns = self
            .priming
            .end_clip_ns(input, timing.pts_ns, timing.duration_ns);
        // a frame running past the segment stop or carrying an end discard is written short, which the muxer turns into DiscardPadding
        timing.duration_ns = timing
            .duration_ns
            .saturating_sub(past_stop_ns.max(u64::from(timing.end_discard_ns)));
        // Matroska blocks have no decode time
        timing.dts_ns = FrameTiming::DTS_NONE;
        self.priming.move_to_track_time(input, timing);
        self.deadline.note_arrival(input, &frame, now_ns);
        self.composition_delay.push(input, frame);
    }

    /// The SimpleBlock payload for a track and whether it is a keyframe. H.26x is
    /// AVCC length-prefixed (keyframe from the NAL types); VP8/VP9 frames are
    /// stored verbatim (keyframe from the frame header). AAC strips its ADTS
    /// header or is stored raw behind its config; Opus packets are stored raw.
    /// Audio frames are always sync samples. A text cue is framed in the track's
    /// `S_TEXT/*` syntax.
    fn sample_for(&mut self, input: usize, au: &[u8]) -> Result<(Vec<u8>, bool), G2gError> {
        if let Some(config) = self.aac_config(input) {
            return Ok((muxer_access_unit(config, au).to_vec(), true));
        }
        Ok(match self.kinds[input] {
            Some(PadKind::Video(VideoCodec::ProRes { .. })) => {
                (prores_frame_without_header(au).to_vec(), true)
            }
            // the colour and any new sequence header stay in the block, which has no other place for them
            Some(PadKind::Video(VideoCodec::Av2)) => (
                crate::av2obu::without_delimiter(au).to_vec(),
                crate::av2obu::is_sync_unit(au),
            ),
            Some(PadKind::Video(codec)) => video_sample(codec, au),
            Some(PadKind::Text) => (
                self.settings.text_block(au, &mut self.text_seq[input]),
                true,
            ),
            Some(PadKind::SubPicture(format)) => (subpicture_block(format, au), true),
            Some(PadKind::Audio {
                format: AudioFormat::Wavpack,
                ..
            }) => {
                let block =
                    crate::wavpackparse::matroska_block(au).ok_or_else(not_a_wavpack_frame)?;
                (block, true)
            }
            _ => (au.to_vec(), true),
        })
    }

    /// Take an in-band config blob as the pad's `CodecPrivate`. `true` when the
    /// frame was one, so it is config rather than a cue and is never written as a
    /// block. Bytes arriving after the Tracks element is written are still
    /// dropped: the track already declared its configuration.
    fn adopt_subpicture_config(&mut self, input: usize, data: &[u8]) -> bool {
        let Some(PadKind::SubPicture(format)) = self.kinds[input] else {
            return false;
        };
        let Some(config) = subpicture_config(format, data) else {
            return false;
        };
        if self.mux.is_none() {
            self.inits[input] = Some(TrackInit::SubPicture {
                format,
                codec_private: config,
            });
        }
        true
    }

    /// Emit one access unit as its track's SimpleBlock (the muxer prepends the
    /// header + Tracks on the first call, and opens Clusters as time advances).
    async fn emit_au(
        &mut self,
        input: usize,
        frame: Frame,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let slice = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        let pts_ns = frame.timing.pts_ns;
        let (sample, is_key) = self.sample_for(input, slice)?;
        let track = self.track_index(input);
        let mux = self.mux.as_mut().ok_or(G2gError::NotConfigured)?;
        let bytes = mux.push_frame_on(track, &sample, pts_ns, is_key, frame.timing.duration_ns);

        // Seekable (two-pass) mode: hold the whole file until every input drains.
        if self.settings.seekable {
            self.pending.extend_from_slice(&bytes);
            return Ok(());
        }
        push_muxed_bytes(
            out,
            bytes,
            FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            },
            &mut self.emitted,
        )
        .await?;
        Ok(())
    }
}

fn declared_period_ns(framerate: &Rate) -> u64 {
    // a stream whose rate is never read keeps the lowest rate of the placeholder
    const FIXATED_PLACEHOLDER_Q16: u32 = 1 << 16;
    match framerate {
        Rate::Fixed(q16) if *q16 != FIXATED_PLACEHOLDER_Q16 => {
            framerate_q16_period_ns(*q16).unwrap_or(0)
        }
        _ => 0,
    }
}

fn not_a_wavpack_frame() -> G2gError {
    refused_input_because(
        short_type_name::<MkvMuxN>(),
        &crate::typefind::elementary_audio_caps(AudioFormat::Wavpack),
        "a buffer is not one whole WavPack frame, which wavpackparse makes",
    )
}

/// The muxer track config (spec + `CodecPrivate`) for a captured init: the avcC /
/// hvcC record for H.26x video (none for VP8/VP9), the AudioSpecificConfig for AAC
/// or the `OpusHead` for Opus. A text track's `CodecPrivate` is the ASS script
/// header when it is stored as `S_TEXT/ASS`, and nothing otherwise.
fn track_config(init: &TrackInit, subtitle_format: TextFormat) -> MkvTrackConfig {
    match init {
        TrackInit::Video {
            codec,
            geometry,
            param_sets,
        } => {
            let refs: Vec<&[u8]> = param_sets.iter().map(|v| v.as_slice()).collect();
            let (mkv_codec, codec_private) = match codec {
                VideoCodec::H265 => (MkvCodec::H265, hvcc_record(&refs)),
                VideoCodec::H266 => (MkvCodec::H266, crate::h266parse::vvcc_record(&refs)),
                VideoCodec::Vp8 => (MkvCodec::Vp8, Vec::new()),
                VideoCodec::Vp9 => (MkvCodec::Vp9, Vec::new()),
                VideoCodec::Mjpeg => (MkvCodec::Mjpeg, Vec::new()),
                VideoCodec::ProRes { variant } => {
                    (MkvCodec::ProRes(*variant), variant.fourcc().to_vec())
                }
                VideoCodec::Tagged(tag) => tagged_video_config(
                    *tag,
                    geometry,
                    refs.first()
                        .expect("capture_init stores the container header"),
                ),
                VideoCodec::Theora => (
                    MkvCodec::Theora,
                    refs.first()
                        .expect("capture_init stores the laced headers")
                        .to_vec(),
                ),
                VideoCodec::Mpeg2 | VideoCodec::Mpeg4Part2 => (
                    if *codec == VideoCodec::Mpeg2 {
                        MkvCodec::Mpeg2
                    } else {
                        MkvCodec::Mpeg4Part2
                    },
                    refs.first()
                        .expect("capture_init stores the start-code headers")
                        .to_vec(),
                ),
                // The captured init is the sequence-header OBU; its parse
                // succeeded at capture, so the re-parse here cannot fail.
                VideoCodec::Av1 => {
                    let obu = refs.first().copied().unwrap_or(&[]);
                    let record = crate::fmp4mux::av1c_record(obu).unwrap_or_default();
                    (MkvCodec::Av1, record)
                }
                VideoCodec::Av2 => (
                    MkvCodec::Av2,
                    refs.first()
                        .expect("capture_init stores the av2C body")
                        .to_vec(),
                ),
                _ => (MkvCodec::H264, avcc_record(&refs)),
            };
            MkvTrackConfig {
                spec: MkvTrackSpec {
                    codec: mkv_codec,
                    width: geometry.width,
                    height: geometry.height,
                    pixel_aspect: geometry.pixel_aspect,
                    channels: 0,
                    sample_rate: 0,
                },
                codec_private,
            }
        }
        TrackInit::Audio(AudioTrackInit {
            format,
            params,
            config,
        }) => {
            let mkv_codec = MkvMuxN::mkv_audio_codec(*format)
                .expect("pad_kind_for admits only audio formats with a Matroska mapping");
            MkvTrackConfig {
                spec: MkvTrackSpec {
                    codec: mkv_codec,
                    width: 0,
                    height: 0,
                    pixel_aspect: PixelAspect::Any,
                    channels: params.channels,
                    sample_rate: params.sample_rate,
                },
                codec_private: config.clone(),
            }
        }
        TrackInit::RawVideo { format, geometry } => MkvTrackConfig {
            spec: MkvTrackSpec {
                codec: MkvCodec::RawVideo(*format),
                width: geometry.width,
                height: geometry.height,
                pixel_aspect: geometry.pixel_aspect,
                channels: 0,
                sample_rate: 0,
            },
            codec_private: Vec::new(),
        },
        TrackInit::Text => MkvTrackConfig {
            spec: MkvTrackSpec::subtitle(MkvCodec::Subtitle(subtitle_format)),
            codec_private: text_codec_private(subtitle_format),
        },
        TrackInit::SubPicture {
            format,
            codec_private,
        } => MkvTrackConfig {
            // Gated at `pad_kind_for`, so the mapping is always there.
            spec: MkvTrackSpec::subtitle(subpicture_mkv_codec(*format).unwrap_or(MkvCodec::Other)),
            codec_private: codec_private.clone(),
        },
    }
}

fn tagged_video_config(
    tag: CodecTag,
    _geometry: &VideoGeometry,
    header: &[u8],
) -> (MkvCodec, Vec<u8>) {
    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg-long-tail"
    ))]
    if let Some(riff) = crate::ffmpegtagged::mov_dv_to_riff(tag) {
        return (
            MkvCodec::TaggedVideo(riff),
            crate::avi::bitmap_info_header(
                riff.tag.to_le_bytes(),
                _geometry.width,
                _geometry.height,
                &[],
            ),
        );
    }
    (MkvCodec::TaggedVideo(tag), header.to_vec())
}

impl MultiInputElement for MkvMuxN {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so every pad takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.inputs
    }

    /// Named request pads: a container mux's inputs are caps-typed slots, so
    /// `video_%u` / `audio_%u` / `sink_%u` each claim the next positional slot (the
    /// track type is read from the input's caps, not its index), so a launch line
    /// can name the pads (`m.video_0` / `m.audio_0`) in any order.
    fn input_pad_index(
        &self,
        _req: &g2g_core::runtime::PadRequest,
        ordinal: usize,
    ) -> Option<usize> {
        (ordinal < self.inputs).then_some(ordinal)
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if Self::pad_kind_for(upstream_caps).is_some() {
            Ok(upstream_caps.clone())
        } else {
            Err(G2gError::CapsMismatch)
        }
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn caps_constraint_for_output(&self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(
            Self::output_caps_value(),
        )))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let kind = Self::pad_kind_for(absolute_caps)
            .ok_or_else(|| refused_input(short_type_name::<Self>(), absolute_caps))?;
        let geometry = VideoGeometry::from_caps(absolute_caps);
        let track_header_written = self.mux.is_some() && self.inits[input].is_some();
        if track_header_written {
            let resized = geometry.is_some_and(|geometry| geometry != self.geometry[input]);
            let header_still_describes_track = match (self.kinds[input], kind) {
                // h.264, h.265 and h.266 samples carry their parameter sets in band
                (Some(PadKind::Video(old)), PadKind::Video(new)) => {
                    old == new
                        && (!resized
                            || matches!(
                                new,
                                VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266
                            ))
                }
                (Some(PadKind::RawVideo(old)), PadKind::RawVideo(new)) => old == new && !resized,
                (
                    Some(PadKind::Audio {
                        format: old_format,
                        channels: old_channels,
                        rate: old_rate,
                    }),
                    PadKind::Audio {
                        format,
                        channels,
                        rate,
                    },
                ) => {
                    let old_layout = AudioTrackParams {
                        channels: old_channels,
                        sample_rate: old_rate,
                    };
                    let layout = AudioTrackParams {
                        channels,
                        sample_rate: rate,
                    };
                    old_format == format && !audio_layout_changed(old_layout, layout)
                }
                (Some(PadKind::Text), PadKind::Text) => true,
                (Some(PadKind::SubPicture(old)), PadKind::SubPicture(new)) => old == new,
                _ => false,
            };
            if !header_still_describes_track {
                return Err(refused_input_because(
                    short_type_name::<Self>(),
                    absolute_caps,
                    "a Matroska track keeps the caps its header was written with",
                ));
            }
        }
        if let PadKind::Video(codec) = kind {
            if !self.settings.dolby_vision.fits(codec) {
                return Err(refused_input_because(
                    short_type_name::<Self>(),
                    absolute_caps,
                    PROFILE_OF_ANOTHER_CODEC,
                ));
            }
        }
        if let Some(geometry) = geometry {
            self.geometry[input] = geometry;
            self.colorimetry[input] = absolute_caps.colorimetry();
            self.frame_ns[input] = frame_period_ns(&absolute_caps.framerate());
            self.default_durations_ns[input] = declared_period_ns(&absolute_caps.framerate());
        }
        // A text track's `TrackEntry` needs nothing from the stream, so it is
        // ready now: the first cue can be many seconds in, and the Tracks element
        // (which waits on every track) would hold the A/V until then.
        if matches!(kind, PadKind::Text) {
            self.inits[input] = Some(TrackInit::Text);
        }
        if let PadKind::RawVideo(format) = kind {
            self.inits[input] = Some(TrackInit::RawVideo {
                format,
                geometry: self.geometry[input],
            });
        }
        // Same for a bitmap subtitle track, whose configuration arrives in band:
        // it starts on what the muxer knows (nothing for VobSub, the
        // `dvbsub-page-id` pages for DVB) and the config blob replaces it.
        if let PadKind::SubPicture(format) = kind {
            self.inits[input] = Some(TrackInit::SubPicture {
                format,
                codec_private: match format {
                    SubPictureFormat::DvbSub => default_page_blob(self.settings.dvbsub_page_id),
                    _ => Vec::new(),
                },
            });
        }
        self.kinds[input] = Some(kind);
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Self::output_caps_value())
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Matroska muxer",
            "Codec/Muxer",
            "Muxes video, audio and subtitle tracks into a Matroska / WebM file",
            crate::AARON_BOXER,
        )
    }

    fn configure_liveness(&mut self, live: bool) {
        self.deadline.configure_liveness(live);
    }

    fn tick_interval_ns(&self) -> Option<u64> {
        self.deadline.tick_interval_ns()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        MKV_MUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if self.deadline.get_property(name).is_some() {
            return self.deadline.set_property(name, value);
        }
        if name == TagsProperty::SPEC.name {
            return self.tags.set(value.as_str().ok_or(PropError::Type)?);
        }
        let stale = default_page_blob(self.settings.dvbsub_page_id);
        self.settings.set_property(name, value)?;
        if name != "dvbsub-page-id" {
            return Ok(());
        }
        let fresh = default_page_blob(self.settings.dvbsub_page_id);
        // Re-stamp a pad configured before this call, unless its stream has
        // already named its own pages.
        for init in self.inits.iter_mut() {
            if let Some(TrackInit::SubPicture {
                format: SubPictureFormat::DvbSub,
                codec_private,
            }) = init
            {
                if *codec_private == stale {
                    *codec_private = fresh.clone();
                }
            }
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if name == TagsProperty::SPEC.name {
            return self.tags.value();
        }
        self.settings
            .get_property(name)
            .or_else(|| self.deadline.get_property(name))
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let now_ns = wall_clock_ns();
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    // Capture this track's init from its first AU before queueing.
                    if let Some(s) = frame.domain.as_system_slice() {
                        let tagged_header = self.inits[input].is_none()
                            && matches!(
                                self.kinds[input],
                                Some(PadKind::Video(VideoCodec::Tagged(_)))
                                    | Some(PadKind::Audio {
                                        format: AudioFormat::Tagged(_),
                                        ..
                                    })
                            );
                        self.capture_init(input, s)?;
                        // An in-band Opus, Vorbis or FLAC header or a raw AAC
                        // stream's config is codec config, not audio: it became the
                        // `CodecPrivate` above and must never be written as a Block (M792).
                        let header_packet = self
                            .audio_format(input)
                            .is_some_and(|format| is_audio_config_packet(format, s))
                            || (matches!(
                                self.kinds[input],
                                Some(PadKind::Video(VideoCodec::Theora))
                            ) && is_theora_header(s));
                        let aac_config = self
                            .aac_config(input)
                            .is_some_and(|config| is_leading_aac_config(config, s));
                        if header_packet || aac_config || tagged_header {
                            return Ok(());
                        }
                        // A bitmap subtitle pad opens on its config blob (the
                        // `.idx` text, the page ids), which becomes the track's
                        // `CodecPrivate` and is never a cue to write.
                        if self.adopt_subpicture_config(input, s) {
                            return Ok(());
                        }
                    }
                    if self.audio_format(input) == Some(AudioFormat::Opus) {
                        for packet in self.priming.time_opus_packet(input, frame) {
                            self.queue_frame(input, packet, now_ns);
                        }
                    } else {
                        self.queue_frame(input, frame, now_ns);
                    }
                }
                PipelinePacket::Eos => {
                    require_header_config_at_end(
                        short_type_name::<Self>(),
                        input,
                        &self.inits,
                        self.agg.queued(input) + self.composition_delay.waiting(input),
                        self.header_config(input),
                    )?;
                    for packet in self.priming.release_untimed_opus(input) {
                        self.queue_frame(input, packet, now_ns);
                    }
                    self.composition_delay.mark_ended(input);
                    self.agg.mark_ended(input)
                }
                // CapsChanged is consumed by the runner's muxer arm; the Tracks
                // element is fixed from the first AU's in-band init.
                PipelinePacket::CapsChanged(_) => return Ok(()),
                // A per-input `Segment` maps that stream to running time; a muxed
                // container carries its own timestamps, so it is consumed rather
                // than forwarded into the byte stream. One starting past an audio
                // track's first frame becomes the track's `CodecDelay`, and its stop
                // trims the frame it falls in.
                PipelinePacket::Segment(seg) => {
                    self.priming.note_segment(input, seg);
                    return Ok(());
                }
                PipelinePacket::Tick => {}
                PipelinePacket::Tags { tags, scope } => {
                    self.stream_tags.note(input, &tags, scope);
                    return Ok(());
                }
                other => {
                    out.push(other).await?;
                    return Ok(());
                }
            }

            // Hold every AU until all tracks have their init (the Tracks element,
            // and the track numbering it pins, needs them all).
            if !every_track_header_ready(&self.inits, &self.agg) {
                return Ok(());
            }
            // a raw video track is ready at configure, and its clean aperture comes with the first frame
            #[cfg(feature = "metadata")]
            if self.mux.is_none()
                && (0..self.inputs).any(|input| {
                    matches!(self.kinds[input], Some(PadKind::RawVideo(_)))
                        && !self.priming.has_frame(input)
                        && !self.agg.is_ended(input)
                })
            {
                return Ok(());
            }
            if self.mux.is_none() && self.inits.iter().any(Option::is_some) {
                let subtitle_format = self.settings.subtitle_format;
                let configs: Vec<MkvTrackConfig> = self
                    .inits
                    .iter()
                    .flatten()
                    .map(|init| track_config(init, subtitle_format))
                    .collect();
                let (global, per_track) =
                    self.stream_tags.split(self.tags.tags(), &self.track_tags);
                let mut mux = MatroskaMuxer::new_multi(configs)
                    .with_tags(global)
                    .with_chapters(self.chapters.clone());
                for (input, tags) in per_track.into_iter().enumerate() {
                    if !tags.is_empty() && self.inits[input].is_some() {
                        mux = mux.with_track_tags(self.track_index(input), tags);
                    }
                }
                for input in 0..self.inputs {
                    if let Some(shown) = self.clean_apertures[input] {
                        mux = mux.with_clean_aperture(self.track_index(input), shown);
                    }
                    if self.inits[input].is_some() {
                        let colorimetry = self.colorimetry[input];
                        mux = mux.with_colorimetry(self.track_index(input), colorimetry);
                    }
                    if self.default_durations_ns[input] > 0 {
                        let duration_ns = self.default_durations_ns[input];
                        mux = mux.with_default_duration(self.track_index(input), duration_ns);
                    }
                    if let Some(config) = &self.dolby_vision[input] {
                        mux = mux.with_dolby_vision(self.track_index(input), config);
                    }
                    if matches!(self.inits[input], Some(TrackInit::Audio(_))) {
                        let delay_ns = self.priming.priming_ns(input);
                        mux = mux.with_codec_delay(self.track_index(input), delay_ns);
                        self.codec_delays_ns[input] = delay_ns;
                    }
                }
                if self.settings.seekable {
                    mux = mux.with_two_pass();
                }
                if self.settings.streamable {
                    mux = mux.without_cues();
                }
                self.mux = Some(mux);
            }
            self.composition_delay.release_into(
                &mut self.agg,
                |input| {
                    // players take the track's `CodecDelay` off its block times
                    let codec_delay_ns = i128::from(self.codec_delays_ns[input]);
                    let lead_ns = self.priming.segment_lead_ns(input)?;
                    Some(lead_ns - codec_delay_ns)
                },
                |f| self.deadline.is_due(f, now_ns),
            );
            // Release AUs now safe to emit, in global PTS order.
            while let Some((track, frame)) = self
                .agg
                .take_earliest_or_due_by(|f| f.timing.pts_ns, |f| self.deadline.is_due(f, now_ns))
            {
                self.emit_au(track, frame, out).await?;
            }
            // Once every track has ended and drained, flush the Cues index after
            // the last Cluster so the stream is seekable on a read-to-end (M375).
            // In `streamable` (live) mode the index is suppressed. Seekable
            // (two-pass) mode instead finalizes the buffered file: the Cues are
            // appended and the front SeekHead's placeholder patched to their
            // position (M770), then the whole file emits at once.
            if self.agg.is_drained() && !self.cues_emitted {
                if self.settings.seekable {
                    if let Some(mux) = self.mux.as_ref() {
                        finalize_seekable(mux, &mut self.pending);
                    }
                    if !self.pending.is_empty() {
                        let file = core::mem::take(&mut self.pending);
                        push_muxed_bytes(out, file, FrameTiming::default(), &mut self.emitted)
                            .await?;
                    }
                } else if let Some(mux) = self.mux.as_ref().filter(|_| !self.settings.streamable) {
                    let cues = mux.finish();
                    if !cues.is_empty() {
                        push_muxed_bytes(out, cues, FrameTiming::default(), &mut self.emitted)
                            .await?;
                    }
                }
                self.cues_emitted = true;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fmp4mux::{vp8_keyframe, vp9_keyframe};
    use crate::matroska::MatroskaDemuxer;
    use g2g_core::Dim;

    /// A minimal Annex-B H.264 IDR access unit: SPS (type 7), PPS (type 8), IDR
    /// (type 5), each behind a 4-byte start code. The SPS carries 3 bytes after
    /// its header so avcC can copy profile/compat/level.
    fn h264_idr() -> Vec<u8> {
        let mut au = Vec::new();
        for nal in [
            alloc::vec![0x67, 0x42, 0x00, 0x1E],
            alloc::vec![0x68, 0xCE, 0x3C, 0x80],
            alloc::vec![0x65, 0x88, 0x84],
        ] {
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(&nal);
        }
        au
    }

    /// A 7-byte ADTS AAC frame header (LC, 48 kHz, stereo) + 2 payload bytes.
    fn aac_adts() -> Vec<u8> {
        alloc::vec![0xFF, 0xF1, 0x4C, 0x80, 0x00, 0x1F, 0xFC, 0xAB, 0xCD]
    }

    fn video_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(320),
            height: Dim::Fixed(240),
            framerate: g2g_core::Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn audio_caps() -> Caps {
        Caps::Audio {
            format: AudioFormat::Aac,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    fn frame(data: Vec<u8>, pts_ns: u64) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            data,
            FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            },
            0,
        ))
    }

    #[derive(Default)]
    struct CaptureSink {
        bytes: Vec<u8>,
    }
    impl OutputSink for CaptureSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                if let PipelinePacket::DataFrame(f) = packet {
                    if let Some(s) = f.domain.as_system_slice() {
                        self.bytes.extend_from_slice(s);
                    }
                }
                Ok(g2g_core::PushOutcome::Accepted)
            })
        }
    }

    #[tokio::test]
    async fn av_streams_mux_into_two_matroska_tracks() {
        let mut mux = MkvMuxN::new(2);
        mux.configure_pipeline(0, &video_caps()).unwrap();
        mux.configure_pipeline(1, &audio_caps()).unwrap();

        let mut sink = CaptureSink::default();
        // Interleave a video IDR and an audio frame; the merge needs both inputs
        // to have queued before it releases, so push both then a second each.
        mux.process(0, frame(h264_idr(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(aac_adts(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(0, frame(h264_idr(), 33_000_000), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(aac_adts(), 21_000_000), &mut sink)
            .await
            .unwrap();
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        mux.process(1, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        // Demux the produced Matroska back: two tracks (H.264 video + AAC audio).
        let mut d = MatroskaDemuxer::new();
        d.push_data(&sink.bytes);
        let tracks = d.tracks();
        assert_eq!(tracks.len(), 2, "video + audio tracks announced");
        assert_eq!(tracks[0].number, 1);
        assert_eq!(tracks[0].codec, MkvCodec::H264);
        assert_eq!(tracks[1].number, 2);
        assert_eq!(tracks[1].codec, MkvCodec::Aac);
        assert_eq!(tracks[1].channels, 2);
        assert_eq!(tracks[1].sample_rate, 48_000);

        // A Cues index is written at EOS, indexing the video keyframes (track 1),
        // so the muxed A/V stream is seekable (M375).
        assert!(
            !d.cues().is_empty(),
            "Cues index written for the video keyframes"
        );

        // CodecPrivate is present for both tracks (avcC record, AAC ASC): the
        // bytes carry the avcC config-version byte and the A_AAC CodecID.
        assert!(
            sink.bytes.windows(5).any(|w| w == b"A_AAC"),
            "AAC CodecID written"
        );
        assert!(
            sink.bytes
                .windows(4)
                .any(|w| w == b"\x63\xA2\x00\x00" || w[0] == 0x63 && w[1] == 0xA2),
            "CodecPrivate element present"
        );
        assert!(mux.emitted() >= 4, "all four access units muxed");
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg-long-tail"
    ))]
    #[tokio::test]
    async fn mov_dv_muxes_with_a_vfw_header() {
        for (mov, riff) in [(b"dvc ", b"dvc "), (b"dvcp", b"dvsd")] {
            let mut caps = video_caps();
            let Caps::CompressedVideo { codec, .. } = &mut caps else {
                unreachable!();
            };
            *codec = VideoCodec::Tagged(CodecTag {
                namespace: TagNamespace::Mov,
                tag: u32::from_le_bytes(*mov),
            });
            let mut mux = MkvMuxN::new(1);
            mux.configure_pipeline(0, &caps).unwrap();
            let mut sink = CaptureSink::default();
            let mut entry = Vec::from(86u32.to_be_bytes());
            entry.extend_from_slice(mov);
            entry.resize(86, 0);
            mux.process(0, frame(entry, 0), &mut sink).await.unwrap();
            let sample = alloc::vec![0x1f, 0x07, 0x00, 0x3f];
            mux.process(0, frame(sample.clone(), 0), &mut sink)
                .await
                .unwrap();
            mux.process(0, PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();

            let mut demux = MatroskaDemuxer::new();
            demux.push_data(&sink.bytes);
            assert_eq!(
                demux.tracks()[0].codec,
                MkvCodec::TaggedVideo(CodecTag {
                    namespace: TagNamespace::Riff,
                    tag: u32::from_le_bytes(*riff),
                })
            );
            let header = demux.codec_private(1).unwrap();
            assert_eq!(
                &header[0..12],
                &[
                    40u32.to_le_bytes(),
                    320u32.to_le_bytes(),
                    240u32.to_le_bytes()
                ]
                .concat()
            );
            assert_eq!(&header[16..20], riff);
            let frames = demux.take_frames();
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].data, sample);
        }
    }

    /// The `streamable` knob is honored on the fan-in muxer (the `name=m` shape),
    /// so no `Cues` seek index is appended at
    /// EOS. Set via `set_property`, the path `parse_launch` uses.
    #[tokio::test]
    async fn streamable_property_omits_cues_on_the_fan_in_muxer() {
        let mut mux = MkvMuxN::new(2);
        mux.set_property("streamable", PropValue::Bool(true))
            .unwrap();
        assert_eq!(mux.get_property("streamable"), Some(PropValue::Bool(true)));
        mux.configure_pipeline(0, &video_caps()).unwrap();
        mux.configure_pipeline(1, &audio_caps()).unwrap();

        let mut sink = CaptureSink::default();
        mux.process(0, frame(h264_idr(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(aac_adts(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(0, frame(h264_idr(), 33_000_000), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(aac_adts(), 21_000_000), &mut sink)
            .await
            .unwrap();
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        mux.process(1, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        // Cues element id is 0x1C53BB6B; it must not appear in streamable mode.
        assert!(
            !sink.bytes.windows(4).any(|w| w == [0x1C, 0x53, 0xBB, 0x6B]),
            "no Cues index written in streamable mode"
        );

        // A non-streamable mux of the same input does write the Cues index.
        let mut plain = MkvMuxN::new(2);
        plain.configure_pipeline(0, &video_caps()).unwrap();
        plain.configure_pipeline(1, &audio_caps()).unwrap();
        let mut sink2 = CaptureSink::default();
        plain
            .process(0, frame(h264_idr(), 0), &mut sink2)
            .await
            .unwrap();
        plain
            .process(1, frame(aac_adts(), 0), &mut sink2)
            .await
            .unwrap();
        plain
            .process(0, frame(h264_idr(), 33_000_000), &mut sink2)
            .await
            .unwrap();
        plain
            .process(1, frame(aac_adts(), 21_000_000), &mut sink2)
            .await
            .unwrap();
        plain
            .process(0, PipelinePacket::Eos, &mut sink2)
            .await
            .unwrap();
        plain
            .process(1, PipelinePacket::Eos, &mut sink2)
            .await
            .unwrap();
        assert!(
            sink2
                .bytes
                .windows(4)
                .any(|w| w == [0x1C, 0x53, 0xBB, 0x6B]),
            "default mode writes the Cues index"
        );
    }

    #[test]
    fn rejects_unsupported_caps() {
        let mux = MkvMuxN::new(1);
        let raw = Caps::RawVideo {
            format: g2g_core::RawVideoFormat::Rgba8,
            width: Dim::Fixed(2),
            height: Dim::Fixed(2),
            framerate: g2g_core::Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert!(mux.intercept_caps(0, &raw).is_err());
        assert!(mux.intercept_caps(0, &video_caps()).is_ok());
        assert!(mux.intercept_caps(0, &audio_caps()).is_ok());
    }

    fn resized(caps: Caps, new_width: u32, new_height: u32) -> Caps {
        match caps {
            Caps::CompressedVideo {
                codec,
                framerate,
                colorimetry,
                pixel_aspect,
                alignment,
                ..
            } => Caps::CompressedVideo {
                codec,
                width: Dim::Fixed(new_width),
                height: Dim::Fixed(new_height),
                framerate,
                colorimetry,
                pixel_aspect,
                alignment,
            },
            other => panic!("not compressed video: {other:?}"),
        }
    }

    fn aac_caps(channels: u8, sample_rate: u32) -> Caps {
        Caps::Audio {
            format: AudioFormat::Aac,
            channels,
            sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    async fn reconfigure_after_the_header(
        first: Caps,
        first_frame: Vec<u8>,
        second: Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let mut mux = MkvMuxN::new(1);
        mux.configure_pipeline(0, &first).unwrap();
        let mut sink = CaptureSink::default();
        mux.process(0, frame(first_frame, 0), &mut sink)
            .await
            .unwrap();
        mux.configure_pipeline(0, &second)
    }

    #[tokio::test]
    async fn caps_changes_after_the_header_keep_only_what_the_track_header_still_describes() {
        let h264_resize =
            reconfigure_after_the_header(video_caps(), h264_idr(), resized(video_caps(), 640, 480));
        assert!(h264_resize.await.is_ok());
        let vp9_resize =
            reconfigure_after_the_header(vp9_caps(), vp9_key(), resized(vp9_caps(), 640, 480));
        assert!(matches!(vp9_resize.await, Err(G2gError::CapsMismatch)));
        let rate_change =
            reconfigure_after_the_header(aac_caps(2, 48_000), aac_adts(), aac_caps(2, 44_100));
        assert!(matches!(rate_change.await, Err(G2gError::CapsMismatch)));
        let rate_filled_in = reconfigure_after_the_header(
            aac_caps(g2g_core::ANY_CHANNELS, g2g_core::ANY_SAMPLE_RATE),
            aac_adts(),
            aac_caps(2, 48_000),
        );
        assert!(rate_filled_in.await.is_ok());
    }

    fn vp9_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
            width: Dim::Fixed(320),
            height: Dim::Fixed(240),
            framerate: g2g_core::Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn opus_caps() -> Caps {
        Caps::Audio {
            format: AudioFormat::Opus,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    /// A VP9 frame whose uncompressed header byte marks it a key frame (marker
    /// 0b10, profile 0, show_existing 0, frame_type 0), then arbitrary payload.
    fn vp9_key() -> Vec<u8> {
        alloc::vec![0x80, 0x49, 0x83, 0x42, 0x00, 0x11, 0x22]
    }

    #[test]
    fn vp9_and_vp8_keyframe_detection() {
        // VP9: 0x80 -> key (frame_type bit 0), 0x84 -> non-key (frame_type bit 1).
        assert!(vp9_keyframe(&[0x80]));
        assert!(!vp9_keyframe(&[0x84]));
        assert!(!vp9_keyframe(&[0x00]), "bad frame marker is not a keyframe");
        // VP8: frame tag bit 0 clear = key frame.
        assert!(vp8_keyframe(&[0x10]));
        assert!(!vp8_keyframe(&[0x11]));
    }

    #[tokio::test]
    async fn mjpeg_frames_mux_as_keyframes_of_a_v_mjpeg_track() {
        let mjpeg = Caps::CompressedVideo {
            codec: VideoCodec::Mjpeg,
            width: Dim::Fixed(320),
            height: Dim::Fixed(240),
            framerate: g2g_core::Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        // a JPEG start-of-image marker, then arbitrary payload
        let jpeg: Vec<u8> = alloc::vec![0xFF, 0xD8, 0xFF, 0xE0, 0x12, 0x34];
        let mut mux = MkvMuxN::new(1);
        mux.configure_pipeline(0, &mjpeg).unwrap();
        let mut sink = CaptureSink::default();
        for pts_ns in [0, 33_333_333] {
            mux.process(0, frame(jpeg.clone(), pts_ns), &mut sink)
                .await
                .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        let mut demuxer = MatroskaDemuxer::new();
        demuxer.push_data(&sink.bytes);
        assert_eq!(demuxer.tracks()[0].codec, MkvCodec::Mjpeg);
        let frames = demuxer.take_frames();
        assert_eq!(frames.len(), 2);
        assert!(frames
            .iter()
            .all(|frame| frame.keyframe && frame.data == jpeg));
    }

    #[tokio::test]
    async fn vp9_opus_streams_mux_into_a_webm() {
        let mut mux = MkvMuxN::new(2);
        mux.configure_pipeline(0, &vp9_caps()).unwrap();
        mux.configure_pipeline(1, &opus_caps()).unwrap();

        // Opus packets are stored raw; a recognizable payload to recover.
        let opus0: Vec<u8> = alloc::vec![0xFC, 0xDE, 0xAD];
        let opus1: Vec<u8> = alloc::vec![0xFC, 0xBE, 0xEF];

        let mut sink = CaptureSink::default();
        mux.process(0, frame(vp9_key(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(opus0.clone(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(0, frame(vp9_key(), 20_000_000), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(opus1.clone(), 20_000_000), &mut sink)
            .await
            .unwrap();
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        mux.process(1, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        // VP9 + Opus are both WebM-subset codecs, so the DocType is `webm`, and the
        // Opus track carries an `OpusHead` CodecPrivate.
        assert!(
            sink.bytes.windows(4).any(|w| w == b"webm"),
            "WebM DocType for VP9 + Opus"
        );
        assert!(
            sink.bytes.windows(8).any(|w| w == b"OpusHead"),
            "Opus CodecPrivate written"
        );

        let mut d = MatroskaDemuxer::new();
        d.push_data(&sink.bytes);
        let tracks = d.tracks();
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].codec, MkvCodec::Vp9);
        assert_eq!((tracks[0].width, tracks[0].height), (320, 240));
        assert_eq!(tracks[1].codec, MkvCodec::Opus);
        assert_eq!(tracks[1].channels, 2);

        let frames = d.take_frames();
        let video: Vec<_> = frames.iter().filter(|f| f.track == 1).collect();
        let audio: Vec<_> = frames.iter().filter(|f| f.track == 2).collect();
        assert_eq!(video.len(), 2, "two VP9 frames");
        assert_eq!(
            video[0].data,
            vp9_key(),
            "VP9 frame stored verbatim (not reframed)"
        );
        assert!(video[0].keyframe, "the key frame is flagged");
        assert_eq!(audio.len(), 2, "two Opus packets");
        assert_eq!(audio[0].data, opus0, "Opus packet stored raw");
    }

    #[tokio::test]
    async fn an_aac_pad_without_rate_or_channels_takes_them_from_its_adts_header() {
        let open_caps = Caps::Audio {
            format: AudioFormat::Aac,
            channels: g2g_core::ANY_CHANNELS,
            sample_rate: g2g_core::ANY_SAMPLE_RATE,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let mut mux = MkvMuxN::new(1);
        mux.configure_pipeline(0, &open_caps).unwrap();
        let mut sink = CaptureSink::default();
        mux.process(0, frame(aac_adts(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        let asc = crate::aacparse::asc_from_adts(&aac_adts()).expect("an ADTS header");
        let stated = crate::aacparse::audio_specific_config_info(&asc).expect("a valid config");
        let mut d = MatroskaDemuxer::new();
        d.push_data(&sink.bytes);
        let tracks = d.tracks();
        assert_eq!(tracks[0].channels, stated.channels);
        assert_eq!(tracks[0].sample_rate, stated.sample_rate);
    }

    #[tokio::test]
    async fn an_opus_pad_with_no_channel_count_and_no_opus_head_fails() {
        let open_caps = Caps::Audio {
            format: AudioFormat::Opus,
            channels: g2g_core::ANY_CHANNELS,
            sample_rate: g2g_core::ANY_SAMPLE_RATE,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let mut mux = MkvMuxN::new(1);
        mux.configure_pipeline(0, &open_caps).unwrap();
        let mut sink = CaptureSink::default();
        let result = mux
            .process(0, frame(alloc::vec![0xFC, 0xDE, 0xAD], 0), &mut sink)
            .await;
        assert_eq!(result, Err(G2gError::CapsMismatch));
        assert!(sink.bytes.is_empty(), "no header is written");
    }

    const AV2_SIZE: (u32, u32) = (66, 70);

    fn demux_av2(file: &[u8]) -> Vec<Frame> {
        let container = Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        };
        let mut demux = crate::mkvdemux::MkvDemux::new();
        let packets = crate::testutil::run(&mut demux, &container, &[file]).packets;
        let announced = crate::testutil::first_caps(&packets);
        assert!(
            matches!(
                announced,
                Some(Caps::CompressedVideo {
                    codec: VideoCodec::Av2,
                    width: Dim::Fixed(66),
                    height: Dim::Fixed(70),
                    ..
                })
            ),
            "{announced:?}"
        );
        packets
            .into_iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => Some(frame),
                _ => None,
            })
            .collect()
    }

    const BLOCK_TICK_NS: u64 = 1_000_000;

    fn assert_is_av2_stream(frames: &[Frame], most_error_ns: u64, first_group_error_ns: u64) {
        // pictures 8, 4, 2 and 1
        const FIRST_GROUP: core::ops::RangeInclusive<usize> = 1..=4;
        let bytes: Vec<&[u8]> = frames
            .iter()
            .map(|frame| frame.domain.as_system_slice().unwrap())
            .collect();
        assert_eq!(bytes.concat(), crate::testutil::AV2_STREAM);
        let expected = crate::testutil::av2_unit_frames();
        assert_eq!(frames.len(), expected.len());
        for (number, (frame, unit)) in frames.iter().zip(&expected).enumerate() {
            let (timing, original) = (frame.timing, unit.timing);
            let most_error_ns = if FIRST_GROUP.contains(&number) {
                first_group_error_ns
            } else {
                most_error_ns
            };
            assert!(timing.pts_ns.abs_diff(original.pts_ns) <= most_error_ns);
            assert!(timing.dts_ns.abs_diff(original.dts_ns) <= BLOCK_TICK_NS);
            assert!(timing.dts_ns <= timing.pts_ns);
        }
    }

    #[test]
    fn av2_comes_back_from_matroska_with_its_decode_order() {
        let mut caps = video_caps();
        if let Caps::CompressedVideo {
            codec,
            width,
            height,
            ..
        } = &mut caps
        {
            (*codec, *width, *height) = (
                VideoCodec::Av2,
                Dim::Fixed(AV2_SIZE.0),
                Dim::Fixed(AV2_SIZE.1),
            );
        }
        let units = crate::testutil::av2_unit_frames();
        let unit_count = units.len();
        let mut mux = MkvMuxN::new(1);
        mux.configure_pipeline(0, &caps).unwrap();
        let mut sink = CaptureSink::default();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        for packet in units
            .into_iter()
            .map(PipelinePacket::DataFrame)
            .chain([PipelinePacket::Eos])
        {
            runtime.block_on(mux.process(0, packet, &mut sink)).unwrap();
        }

        // the stream opens with a two byte temporal delimiter, then the sequence header and its size
        let sequence_header = &crate::testutil::AV2_STREAM[2..24];
        let mut parser = MatroskaDemuxer::new();
        parser.push_data(&sink.bytes);
        assert_eq!(
            parser.codec_private(1),
            Some([&[0, 0], sequence_header].concat().as_slice())
        );
        parser.finish();
        let keyframes: Vec<bool> = parser
            .take_frames()
            .iter()
            .map(|frame| frame.keyframe)
            .collect();
        assert_eq!(keyframes.len(), unit_count);
        assert!(keyframes[0] && !keyframes[1..].contains(&true));

        assert_is_av2_stream(&demux_av2(&sink.bytes), BLOCK_TICK_NS, BLOCK_TICK_NS);
    }

    #[test]
    fn av2_blocks_of_several_units_are_split() {
        // SVT-AV2 and libavm streams have the sequence header in band, and libavm writes a record of another format
        let libavm_record = alloc::vec![0x81, 0, 0, 0];
        let sequence_header = &crate::testutil::AV2_STREAM[2..24];
        let av2c_record = [&[0, 0], sequence_header].concat();
        for (codec_private, is_header_in_band) in [(libavm_record, true), (av2c_record, false)] {
            let mut muxer = MatroskaMuxer::new_multi(alloc::vec![MkvTrackConfig {
                spec: MkvTrackSpec {
                    codec: MkvCodec::Av2,
                    width: AV2_SIZE.0,
                    height: AV2_SIZE.1,
                    pixel_aspect: PixelAspect::Any,
                    channels: 0,
                    sample_rate: 0,
                },
                codec_private,
            }]);
            let mut file = Vec::new();
            for (number, packet) in crate::testutil::av2_packets().iter().enumerate() {
                let is_first = number == 0;
                let mut block = crate::av2obu::without_delimiter(packet.bytes);
                if is_first && !is_header_in_band {
                    block = &block[sequence_header.len()..];
                }
                let pts_ns = packet.last_picture * crate::testutil::AV2_FRAME_NS;
                file.extend(muxer.push_frame(block, pts_ns, is_first));
            }
            file.extend(muxer.finish());
            // the muxer cuts a timestamp to a whole tick, and picture 8 is seven measured intervals after its block's
            assert_is_av2_stream(&demux_av2(&file), 2 * BLOCK_TICK_NS, 8 * BLOCK_TICK_NS);
        }
    }
}
