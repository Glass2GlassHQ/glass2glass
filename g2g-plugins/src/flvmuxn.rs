// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! FLV multiplexer element: a video and an audio elementary stream
//! in, either one optional (`Caps::CompressedVideo{H264}` Annex-B, `Caps::Audio{Aac}`
//! ADTS, or one of the legacy Flash codecs: Sorenson, VP6, VP6-alpha, MP3, Speex,
//! U8 or S16LE PCM, A-law, mu-law),
//! one FLV byte stream out:
//!
//! ```text
//! ... ! h264parse ! flvmux ! filesink location=out.flv
//! videotestsrc ! x264enc ! flvmux name=m
//! audiotestsrc ! avenc_aac ! m.
//! m. ! filesink location=av.flv
//! ```
//!
//! A [`MultiInputElement`]: each pad takes one elementary stream (FLV implies the
//! track by tag type, so the muxer routes by pad codec, not pad index), and access
//! units interleave by decode timestamp via the [`InputAggregator`]
//! merge before being written as FLV tags. The sequence-header tags a player needs
//! are written up front, captured in-band from the first access unit: the video
//! track's `avcC` record from the parameter sets in the first IDR, the audio
//! track's `AudioSpecificConfig` from the first ADTS header (the AAC bytes are
//! written de-ADTS'd, video NALUs AVCC length-prefixed). The header flags name only
//! the tracks the pads carry, and an `onMetaData` script tag is written when
//! metadata is attached via [`FlvMuxN::with_tags`].
//!
//! Reachable from the `gst-launch` fan-in syntax: registered only as the `flvmux`
//! muxer in `default_registry`, so any number of input links builds this element.
//! Scope: FLV's one-video + one-audio model; a second pad of either kind is
//! rejected, except under `eflvmux`, where each `audio_N` pad is Enhanced RTMP
//! multitrack audio track N and each `video_N` pad video track N. `eflvmux`
//! also writes H.265, AV1 and VP9 (std builds only) as Enhanced RTMP video, and
//! Opus, FLAC and AC-3 as Enhanced RTMP audio. The
//! legacy Flash codecs have no sequence header, so their tracks are ready to
//! write from the first access unit.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::Target;
use g2g_core::{
    g2g_error, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, InputAggregator, MultiInputElement, OutputSink,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, TagList, VideoCodec,
};

use crate::aacparse::{is_leading_aac_config, muxer_access_unit, muxer_audio_specific_config};
use crate::annexb::{au_is_keyframe, avcc_record, avcc_sample, split_annexb};
use crate::compositiondelay::{EarlyFrames, SharedCompositionDelay};
use crate::flacparse::streaminfo_body;
use crate::flv::{
    tag_flags_declare, EnhancedTrack, FlvCodec, FlvMuxer, FlvTrack, LEGACY_AUDIO_TRACK,
};
#[cfg(feature = "std")]
use crate::fmp4mux::{
    av1c_record, hvcc_record, video_sample, vp9_vpcc_record, vpcc_record_in_colour,
};
use crate::livemux::{wall_clock_ns, LiveMuxDeadline, LIVE_MUX_LATENCY_PROPERTY, LIVE_MUX_PROPS};
use crate::mux::{
    audio_header_config, audio_track_params, every_track_header_ready, is_audio_config_packet,
    keyframe_codec_config, opus_head_track_init, push_muxed_bytes, push_muxed_overwrite,
    refused_input, refused_input_because, require_header_config_at_end, video_header_config,
    ConfigChanges, InputPriming, CODEC_CONFIG,
};
use crate::streamtags::MuxerTags;
use g2g_core::log::short_type_name;

/// A track's init, captured from its first access unit: the parameter sets
/// (video) or AudioSpecificConfig (audio) the FLV sequence header needs. The
/// legacy Flash codecs have no sequence header, so theirs is empty and ready
/// immediately.
#[derive(Debug, Clone, PartialEq)]
enum TrackInit {
    Video {
        // the `avcC`, `hvcC`, `av1C` or `vpcC` record the sequence header carries
        record: Vec<u8>,
    },
    Audio {
        // the AAC `AudioSpecificConfig`, the `OpusHead` or the FLAC STREAMINFO
        config: Vec<u8>,
    },
    /// A codec with no sequence header to wait for.
    None,
}

impl TrackInit {
    fn audio_config(&self) -> Option<&[u8]> {
        match self {
            TrackInit::Audio { config } => Some(config),
            _ => None,
        }
    }
}

// the video codec an Enhanced RTMP video fourcc names, `None` for the legacy Flash codecs
fn fourcc_video_codec(codec: FlvCodec) -> Option<VideoCodec> {
    match codec {
        FlvCodec::H264 => Some(VideoCodec::H264),
        FlvCodec::H265 => Some(VideoCodec::H265),
        FlvCodec::Av1 => Some(VideoCodec::Av1),
        FlvCodec::Vp9 => Some(VideoCodec::Vp9),
        _ => None,
    }
}

// an access unit as FLV stores it and whether it is a keyframe, `None` for the legacy Flash codecs
fn stored_video_sample(codec: FlvCodec, au: &[u8]) -> Option<(Vec<u8>, bool)> {
    match codec {
        FlvCodec::H264 => Some((
            avcc_sample(&split_annexb(au)),
            au_is_keyframe(VideoCodec::H264, au),
        )),
        #[cfg(feature = "std")]
        FlvCodec::H265 | FlvCodec::Av1 | FlvCodec::Vp9 => {
            Some(video_sample(fourcc_video_codec(codec)?, au))
        }
        _ => None,
    }
}

// gst's `flv-track-mode` on `eflvmux`'s `audio` and `video` pads
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlvTrackMode {
    // one-track multitrack tags with track id 0
    Multitrack,
    // Enhanced RTMP tags with no track id
    NonMultitrack,
    // legacy tags, and for a codec with no legacy id the tags `NonMultitrack` writes
    Legacy,
}

const FLV_TRACK_MODES: [(FlvTrackMode, &str); 3] = [
    (FlvTrackMode::Multitrack, "multitrack"),
    (FlvTrackMode::NonMultitrack, "non-multitrack"),
    (FlvTrackMode::Legacy, "legacy"),
];

impl FlvTrackMode {
    fn from_nick(nick: &str) -> Option<Self> {
        FLV_TRACK_MODES
            .iter()
            .find(|(_, name)| *name == nick)
            .map(|(mode, _)| *mode)
    }

    fn nick(self) -> &'static str {
        FLV_TRACK_MODES
            .iter()
            .find(|(mode, _)| *mode == self)
            .map(|(_, name)| *name)
            .expect("every mode has a nick")
    }
}

// gst's `audio::flv-track-mode` and `video::flv-track-mode` pad properties, flattened into the element's
const AUDIO_TRACK_MODE: &str = "audio-flv-track-mode";
const VIDEO_TRACK_MODE: &str = "video-flv-track-mode";

static EFLVMUX_PROPS: &[PropertySpec] = &[
    LIVE_MUX_LATENCY_PROPERTY,
    PropertySpec::new(
        AUDIO_TRACK_MODE,
        PropKind::Str,
        "how the audio pad's tags name its track: Enhanced RTMP multitrack with track id 0, Enhanced RTMP with no track id, or legacy FLV",
    )
    .with_enum_values("multitrack | non-multitrack | legacy")
    .with_default("legacy"),
    PropertySpec::new(
        VIDEO_TRACK_MODE,
        PropKind::Str,
        "how the video pad's tags name its track: Enhanced RTMP multitrack with track id 0, Enhanced RTMP with no track id, or legacy FLV",
    )
    .with_enum_values("multitrack | non-multitrack | legacy")
    .with_default("legacy"),
];

/// Muxes a video and an audio stream, either one optional, into one FLV byte
/// stream, in decode order.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::flvmuxn::FlvMuxN;
///
/// let mux = FlvMuxN::new(2);
/// assert_eq!(mux.emitted(), 0);
/// ```
#[derive(Debug)]
pub struct FlvMuxN {
    inputs: usize,
    /// Per-pad codec, learned at configure.
    kinds: Vec<Option<FlvCodec>>,
    // `eflvmux`: input N is audio track N, so several audio pads mux as Enhanced RTMP tracks
    multitrack: bool,
    audio_track_mode: FlvTrackMode,
    video_track_mode: FlvTrackMode,
    // the legacy audio pad's negotiated layout, which MP3's tag flags declare
    audio_params: Option<(u8, u32)>,
    /// Per-pad track init, captured from the first AU.
    inits: Vec<Option<TrackInit>>,
    agg: InputAggregator<Frame>,
    composition_delay: SharedCompositionDelay,
    priming: InputPriming,
    // FLV timestamps count from the first frame written, as in gst's flvmux
    first_tag_ns: Option<u64>,
    /// Built lazily once every track has its init (the sequence headers need it).
    mux: Option<FlvMuxer>,
    tags: TagList,
    stream_tags: MuxerTags,
    emitted: u64,
    // the first presentation time and the latest end of the frames written, which span the duration
    written_span_ns: Option<(u64, u64)>,
    // the timestamp of the last tag written, which a frame with no timestamp reuses as gst's flvmux does
    last_tag_ms: u32,
    deadline: LiveMuxDeadline,
    configured_caps: Vec<Option<Caps>>,
    config_changes: ConfigChanges<TrackInit>,
}

impl FlvMuxN {
    pub fn new(inputs: usize) -> Self {
        Self::with_inputs(inputs, false)
    }

    pub fn multitrack(inputs: usize) -> Self {
        Self::with_inputs(inputs, true)
    }

    fn with_inputs(inputs: usize, multitrack: bool) -> Self {
        assert!(inputs > 0, "FlvMuxN needs at least one input");
        Self {
            inputs,
            kinds: alloc::vec![None; inputs],
            multitrack,
            audio_track_mode: FlvTrackMode::Legacy,
            video_track_mode: FlvTrackMode::Legacy,
            audio_params: None,
            inits: alloc::vec![None; inputs],
            agg: InputAggregator::new(inputs),
            composition_delay: SharedCompositionDelay::new(inputs, EarlyFrames::WrittenAtZero),
            priming: InputPriming::new(inputs),
            first_tag_ns: None,
            mux: None,
            tags: TagList::new(),
            stream_tags: MuxerTags::new(inputs),
            emitted: 0,
            written_span_ns: None,
            last_tag_ms: 0,
            deadline: LiveMuxDeadline::default(),
            configured_caps: alloc::vec![None; inputs],
            config_changes: ConfigChanges::new(inputs),
        }
    }

    /// Attach stream metadata, written as an `onMetaData` script tag in the header.
    pub fn with_tags(mut self, tags: TagList) -> Self {
        self.tags = tags;
        self
    }

    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn output_caps_value() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Flv,
        }
    }

    /// The FLV codec an input pad's caps carries, or `None` if FLV cannot carry it.
    fn pad_kind_for(caps: &Caps) -> Option<FlvCodec> {
        match caps {
            Caps::CompressedVideo { codec, .. } => match codec {
                VideoCodec::H264 => Some(FlvCodec::H264),
                #[cfg(feature = "std")]
                VideoCodec::H265 => Some(FlvCodec::H265),
                #[cfg(feature = "std")]
                VideoCodec::Av1 => Some(FlvCodec::Av1),
                #[cfg(feature = "std")]
                VideoCodec::Vp9 => Some(FlvCodec::Vp9),
                VideoCodec::SorensonH263 => Some(FlvCodec::SorensonH263),
                VideoCodec::Vp6 { alpha: false } => Some(FlvCodec::Vp6),
                VideoCodec::Vp6 { alpha: true } => Some(FlvCodec::Vp6Alpha),
                _ => None,
            },
            Caps::Audio { format, .. } => match format {
                AudioFormat::Aac => Some(FlvCodec::Aac),
                AudioFormat::Mp3 => Some(FlvCodec::Mp3),
                AudioFormat::Speex => Some(FlvCodec::Speex),
                AudioFormat::PcmU8 => Some(FlvCodec::PcmU8),
                AudioFormat::PcmS16Le => Some(FlvCodec::PcmS16Le),
                AudioFormat::Alaw => Some(FlvCodec::Alaw),
                AudioFormat::Mulaw => Some(FlvCodec::Mulaw),
                AudioFormat::Opus => Some(FlvCodec::Opus),
                AudioFormat::Flac => Some(FlvCodec::Flac),
                AudioFormat::Ac3 => Some(FlvCodec::Ac3),
                AudioFormat::Eac3 => Some(FlvCodec::Eac3),
                _ => None,
            },
            _ => None,
        }
    }

    // what the pad's sequence header waits for from its stream
    fn header_config(&self, input: usize) -> &'static str {
        match self.kinds[input] {
            Some(FlvCodec::Aac) => audio_header_config(AudioFormat::Aac),
            Some(FlvCodec::Flac) => audio_header_config(AudioFormat::Flac),
            Some(codec) => fourcc_video_codec(codec).map_or(CODEC_CONFIG, video_header_config),
            None => CODEC_CONFIG,
        }
    }

    fn parse_init(&self, input: usize, au: &[u8]) -> Result<Option<TrackInit>, G2gError> {
        Ok(match self.kinds[input] {
            Some(FlvCodec::H264) => keyframe_codec_config(VideoCodec::H264, au).map(|sets| {
                let refs: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
                TrackInit::Video {
                    record: avcc_record(&refs),
                }
            }),
            #[cfg(feature = "std")]
            Some(FlvCodec::H265) => keyframe_codec_config(VideoCodec::H265, au).map(|sets| {
                let refs: Vec<&[u8]> = sets.iter().map(Vec::as_slice).collect();
                TrackInit::Video {
                    record: hvcc_record(&refs),
                }
            }),
            #[cfg(feature = "std")]
            Some(FlvCodec::Av1) => crate::av1parse::seq_header_obu(au)
                .and_then(|(_, obu)| av1c_record(obu))
                .map(|record| TrackInit::Video { record }),
            // VP9's vpcC describes the keyframe's colour config, so wait for one
            #[cfg(feature = "std")]
            Some(FlvCodec::Vp9) => match crate::vp9parse::keyframe_color_config(au) {
                // FLV carries the whole `vpcC` box payload: version 1, no flags, the record, and no codec initialization data
                Some(color) => {
                    let colorimetry = self.configured_caps[input]
                        .as_ref()
                        .map_or(g2g_core::Colorimetry::UNKNOWN, Caps::colorimetry);
                    let record = vpcc_record_in_colour(vp9_vpcc_record(color)?, colorimetry);
                    Some(TrackInit::Video {
                        record: [&[1, 0, 0, 0], &record[..], &[0, 0]].concat(),
                    })
                }
                None => None,
            },
            Some(FlvCodec::Aac) => muxer_audio_specific_config(au, short_type_name::<Self>())?
                .map(|config| TrackInit::Audio { config }),
            Some(FlvCodec::Opus) => {
                let Some(Caps::Audio {
                    channels,
                    sample_rate,
                    ..
                }) = self.configured_caps[input]
                else {
                    return Err(G2gError::NotConfigured);
                };
                opus_head_track_init(short_type_name::<Self>(), channels, sample_rate, au)?.map(
                    |init| TrackInit::Audio {
                        config: init.config,
                    },
                )
            }
            // FLV carries the STREAMINFO body without the native header around it
            Some(FlvCodec::Flac) => streaminfo_body(au).map(|streaminfo| TrackInit::Audio {
                config: streaminfo.to_vec(),
            }),
            Some(_) => Some(TrackInit::None),
            None => None,
        })
    }

    fn capture_init(&mut self, input: usize, au: &[u8]) -> Result<(), G2gError> {
        if self.inits[input].is_some() && !self.config_changes.is_awaiting_config(input) {
            return Ok(());
        }
        let Some(init) = self.parse_init(input, au)? else {
            return Ok(());
        };
        match &self.inits[input] {
            None => self.inits[input] = Some(init),
            Some(current) => self.config_changes.offer(input, current, init),
        }
        Ok(())
    }

    // `eflvmux` puts `video` last and `video_N` before it, so a video input's track is the count of video inputs after it
    fn video_track_id(&self, input: usize) -> Result<u8, G2gError> {
        let later_video = self.kinds[input + 1..]
            .iter()
            .filter(|kind| kind.is_some_and(|kind| kind.track() == FlvTrack::Video))
            .count();
        u8::try_from(later_video).map_err(|_| G2gError::CapsMismatch)
    }

    // the Enhanced RTMP track an audio pad writes
    fn audio_track_id(&self, input: usize) -> u8 {
        if self.multitrack {
            u8::try_from(input).expect("configure refuses inputs past the last track id")
        } else {
            LEGACY_AUDIO_TRACK
        }
    }

    // how a pad's tags name its track, `None` for legacy tags: `audio_N` and `video_N` are multitrack, and `audio` and `video` follow their `flv-track-mode`
    fn enhanced_track(
        &self,
        input: usize,
        codec: FlvCodec,
    ) -> Result<Option<EnhancedTrack>, G2gError> {
        let (track_id, mode) = match codec.track() {
            FlvTrack::Video => (self.video_track_id(input)?, self.video_track_mode),
            FlvTrack::Audio => (self.audio_track_id(input), self.audio_track_mode),
        };
        if track_id != LEGACY_AUDIO_TRACK {
            return Ok(Some(EnhancedTrack::Multitrack(track_id)));
        }
        Ok(match mode {
            FlvTrackMode::Legacy if codec.has_legacy_id() => None,
            FlvTrackMode::Legacy | FlvTrackMode::NonMultitrack => Some(EnhancedTrack::SingleTrack),
            FlvTrackMode::Multitrack => Some(EnhancedTrack::Multitrack(track_id)),
        })
    }

    /// Build the A/V muxer from the captured inits (video `avcC` record + AAC ASC).
    fn build_mux(&self) -> Result<FlvMuxer, G2gError> {
        let mut video = None;
        let mut video_config = Vec::new();
        let mut audio = None;
        let mut audio_config = Vec::new();
        let mut enhanced_audio = Vec::new();
        let mut enhanced_video = Vec::new();
        // a pad that ended with no frames has no init and writes no track
        let written = self
            .kinds
            .iter()
            .zip(&self.inits)
            .enumerate()
            .filter_map(|(input, (kind, init))| Some((input, (*kind)?, init.as_ref()?)));
        for (input, codec, init) in written {
            let config = match init {
                TrackInit::Video { record } => record.clone(),
                TrackInit::Audio { config } => config.clone(),
                TrackInit::None => Vec::new(),
            };
            let enhanced = self.enhanced_track(input, codec)?;
            if enhanced.is_some() && codec.fourcc().is_none() {
                g2g_error!(
                    Target::category(short_type_name::<Self>()),
                    "Enhanced RTMP tags carry H.264, H.265, AV1, VP9, AAC, MP3, Opus, FLAC or AC-3, not {codec:?}"
                );
                return Err(G2gError::CapsMismatch);
            }
            match (enhanced, codec.track()) {
                (Some(track), FlvTrack::Video) => enhanced_video.push((track, codec, config)),
                (Some(track), FlvTrack::Audio) => enhanced_audio.push((track, codec, config)),
                (None, FlvTrack::Video) => {
                    video = Some(codec);
                    video_config = config;
                }
                (None, FlvTrack::Audio) => {
                    audio = Some(codec);
                    audio_config = config;
                }
            }
        }
        let mut mux = FlvMuxer::new_av(video, video_config, audio, audio_config)
            .with_tags(self.stream_tags.merged(&self.tags));
        for (track, codec, config) in enhanced_audio {
            mux.add_enhanced_audio(track, codec, config);
        }
        for (track, codec, config) in enhanced_video {
            mux.add_enhanced_video(track, codec, config);
        }
        if let Some((channels, sample_rate)) = self.audio_params {
            // an MP3 tag's flags declare the rate and channel count
            if audio == Some(FlvCodec::Mp3) {
                audio_track_params(
                    short_type_name::<Self>(),
                    AudioFormat::Mp3,
                    channels,
                    sample_rate,
                    &[],
                )?;
            }
            if let Some(codec) =
                audio.filter(|&codec| !tag_flags_declare(codec, channels, sample_rate))
            {
                g2g_error!(
                    Target::category(short_type_name::<Self>()),
                    "FLV declares PCM at 5512, 11025, 22050 or 44100 Hz and G.711 at 8000 Hz, mono or stereo, not {codec:?} at {sample_rate} Hz with {channels} channels"
                );
                return Err(G2gError::CapsMismatch);
            }
            mux.set_audio_params(channels, sample_rate);
        }
        Ok(mux)
    }

    /// Emit one access unit as its track's FLV tag.
    async fn emit_au(
        &mut self,
        input: usize,
        frame: Frame,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let slice = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        let (dts_ms, cts_ms, pts_ms) = match frame.timing.pts() {
            Some(pts_ns) => {
                let first_tag_ns = *self
                    .first_tag_ns
                    .get_or_insert(frame.timing.dts().unwrap_or(pts_ns));
                let mut tag_timing = frame.timing;
                tag_timing.pts_ns = pts_ns.saturating_sub(first_tag_ns);
                tag_timing.map_dts(|dts_ns| dts_ns.saturating_sub(first_tag_ns));
                let (dts_ms, cts_ms) = FlvMuxer::video_tag_timing(&tag_timing);
                (dts_ms, cts_ms, (tag_timing.pts_ns / 1_000_000) as u32)
            }
            None => (self.last_tag_ms, 0, self.last_tag_ms),
        };
        let codec = self.kinds[input].ok_or(G2gError::NotConfigured)?;
        let enhanced = self.enhanced_track(input, codec)?;
        let track_id = enhanced.map_or(LEGACY_AUDIO_TRACK, EnhancedTrack::track_id);
        let mux = self.mux.as_mut().ok_or(G2gError::NotConfigured)?;
        let mut bytes = Vec::new();
        if let Some(init) = self.config_changes.take_starting_at_next_written(input) {
            bytes = match &init {
                TrackInit::Video { record } => {
                    mux.change_video_config(track_id, record.clone(), dts_ms)
                }
                TrackInit::Audio { config } => {
                    mux.change_audio_config(track_id, config.clone(), pts_ms)
                }
                TrackInit::None => Vec::new(),
            };
            self.inits[input] = Some(init);
        }
        let media = match stored_video_sample(codec, slice) {
            Some((sample, keyframe)) => match enhanced {
                Some(_) => mux.push_enhanced_video(track_id, &sample, dts_ms, cts_ms, keyframe),
                None => mux.push_video(&sample, dts_ms, cts_ms, keyframe),
            },
            // The legacy Flash video codecs go into a tag as they arrive, their
            // keyframe flag coming from the producer rather than the bitstream.
            None if codec.track() == FlvTrack::Video => {
                mux.push_video(slice, dts_ms, cts_ms, frame.timing.keyframe)
            }
            // AAC access units are raw frames once any ADTS header is stripped;
            // the other audio codecs' frames need no unwrapping.
            _ => {
                let aac_config = self.inits[input]
                    .as_ref()
                    .and_then(TrackInit::audio_config)
                    .filter(|_| codec == FlvCodec::Aac);
                let au = match aac_config {
                    Some(config) => muxer_access_unit(config, slice),
                    None => slice,
                };
                match enhanced {
                    Some(_) => mux.push_enhanced_audio(track_id, au, pts_ms),
                    None => mux.push_audio(au, pts_ms),
                }
            }
        };
        bytes.extend_from_slice(&media);

        self.last_tag_ms = match self.kinds[input] {
            Some(c) if c.track() == FlvTrack::Video => dts_ms,
            _ => pts_ms,
        };
        if let Some(start_ns) = frame.timing.pts() {
            let end_ns = start_ns.saturating_add(frame.timing.duration_ns);
            self.written_span_ns = Some(match self.written_span_ns {
                None => (start_ns, end_ns),
                Some((first, last)) => (first.min(start_ns), last.max(end_ns)),
            });
        }
        push_muxed_bytes(
            out,
            bytes,
            FrameTiming {
                pts_ns: frame.timing.pts_ns,
                ..FrameTiming::default()
            },
            &mut self.emitted,
        )
        .await?;
        Ok(())
    }

    // a seekable sink writes the real duration over the header's 0, as gst's flvmux seeks back to do
    async fn overwrite_duration(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let (Some(mux), Some((first_ns, end_ns))) = (self.mux.as_ref(), self.written_span_ns)
        else {
            return Ok(());
        };
        let Some((offset, bytes)) = mux.duration_overwrite(end_ns - first_ns) else {
            return Ok(());
        };
        push_muxed_overwrite(out, offset, bytes.to_vec(), self.emitted).await
    }

    fn queue_frame(&mut self, input: usize, mut frame: Frame, now_ns: Option<u64>) {
        self.config_changes.note_received(input);
        let timeline = self.priming.timeline(input);
        timeline.move_to_first_segment(&mut frame.timing);
        timeline.hold_behind_earlier_segments(&mut frame.timing);
        self.priming.count_from_track_zero(input, &mut frame.timing);
        self.deadline.note_arrival(input, &frame, now_ns);
        self.composition_delay.push(input, frame);
    }

    async fn process_at(
        &mut self,
        input: usize,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
        now_ns: Option<u64>,
    ) -> Result<(), G2gError> {
        match packet {
            PipelinePacket::DataFrame(frame) => {
                if let Some(s) = frame.domain.as_system_slice() {
                    self.capture_init(input, s)?;
                    // a raw AAC stream's config became the sequence header above
                    let latest_init = self
                        .config_changes
                        .latest_pending(input)
                        .or(self.inits[input].as_ref());
                    let aac_config = latest_init
                        .and_then(TrackInit::audio_config)
                        .is_some_and(|config| is_leading_aac_config(config, s));
                    // an in-band `OpusHead`, `OpusTags` or `fLaC` header is codec config, not audio
                    let header_packet = match self.kinds[input] {
                        Some(FlvCodec::Opus) => is_audio_config_packet(AudioFormat::Opus, s),
                        Some(FlvCodec::Flac) => is_audio_config_packet(AudioFormat::Flac, s),
                        _ => false,
                    };
                    if aac_config || header_packet {
                        return Ok(());
                    }
                }
                if self.kinds[input] == Some(FlvCodec::Opus) {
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
                self.agg.mark_ended(input);
            }
            // CapsChanged is consumed by the runner's muxer arm; the sequence
            // headers are fixed from the first AU's in-band init.
            PipelinePacket::CapsChanged(_) => return Ok(()),
            // A per-input `Segment` maps that stream to running time; a muxed
            // container carries its own timestamps, so it is consumed rather
            // than forwarded into the byte stream.
            PipelinePacket::Segment(segment) => {
                self.priming.note_segment(input, segment);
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

        // Hold every AU until all tracks have their init (the sequence headers
        // are written before any media frame).
        if !every_track_header_ready(&self.inits, &self.agg) {
            return Ok(());
        }
        if self.mux.is_none() {
            self.mux = Some(self.build_mux()?);
        }
        self.composition_delay.release_into(
            &mut self.agg,
            |input| self.priming.segment_lead_ns(input),
            |f| self.deadline.is_due(f, now_ns),
        );
        // FLV tag timestamps are decode times, and `None` sorts first, so a frame with no timestamp is muxed as soon as it reaches the head
        while let Some((track, frame)) = self.agg.take_earliest_or_due_by(
            |f| f.timing.dts().or(f.timing.pts()),
            |f| self.deadline.is_due(f, now_ns),
        ) {
            self.emit_au(track, frame, out).await?;
        }
        if self.agg.is_drained() {
            self.overwrite_duration(out).await?;
        }
        Ok(())
    }
}

impl MultiInputElement for FlvMuxN {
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
        req: &g2g_core::runtime::PadRequest,
        ordinal: usize,
    ) -> Option<usize> {
        use g2g_core::runtime::PadKind;
        // `eflvmux` reads the track id from an audio pad's name, and puts `video` last with `video_N` N inputs before it
        let input = match (self.multitrack, req.kind) {
            (true, PadKind::Audio) => req.index,
            (true, PadKind::Video) => self.inputs.checked_sub(1 + req.index)?,
            _ => ordinal,
        };
        (input < self.inputs).then_some(input)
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
        // FLV carries one video track, and legacy FLV one audio track
        let duplicates_a_track = |track: FlvTrack| {
            self.kinds
                .iter()
                .enumerate()
                .any(|(i, k)| i != input && k.is_some_and(|k| k.track() == track))
        };
        if !self.multitrack && duplicates_a_track(kind.track()) {
            return Err(refused_input_because(
                short_type_name::<Self>(),
                absolute_caps,
                "FLV holds one video and one audio track",
            ));
        }
        if !self.multitrack && !kind.has_legacy_id() {
            return Err(refused_input_because(
                short_type_name::<Self>(),
                absolute_caps,
                "legacy FLV has no H.265, AV1, VP9, Opus, FLAC or AC-3, which eflvmux writes",
            ));
        }
        let multitrack_audio = kind.track() == FlvTrack::Audio
            && self.multitrack
            && input != usize::from(LEGACY_AUDIO_TRACK);
        if multitrack_audio && (kind.fourcc().is_none() || u8::try_from(input).is_err()) {
            return Err(refused_input_because(
                short_type_name::<Self>(),
                absolute_caps,
                "Enhanced RTMP audio tracks 1 to 255 carry AAC, MP3, Opus, FLAC or AC-3",
            ));
        }
        if let Caps::Audio {
            channels,
            sample_rate,
            ..
        } = absolute_caps
        {
            if !multitrack_audio {
                self.audio_params = Some((*channels, *sample_rate));
            }
        }
        let caps_changed = self.configured_caps[input]
            .as_ref()
            .is_some_and(|configured| configured != absolute_caps);
        if caps_changed && self.inits[input].is_some() {
            self.config_changes.await_config(input);
        }
        self.configured_caps[input] = Some(absolute_caps.clone());
        self.kinds[input] = Some(kind);
        self.composition_delay.configure(input, absolute_caps);
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Self::output_caps_value())
    }

    fn configure_liveness(&mut self, live: bool) {
        self.deadline.configure_liveness(live);
    }

    fn tick_interval_ns(&self) -> Option<u64> {
        self.deadline.tick_interval_ns()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        if self.multitrack {
            EFLVMUX_PROPS
        } else {
            LIVE_MUX_PROPS
        }
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let mode = match name {
            AUDIO_TRACK_MODE if self.multitrack => &mut self.audio_track_mode,
            VIDEO_TRACK_MODE if self.multitrack => &mut self.video_track_mode,
            _ => return self.deadline.set_property(name, value),
        };
        *mode = FlvTrackMode::from_nick(value.as_str().ok_or(PropError::Type)?)
            .ok_or(PropError::Value)?;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let mode = match name {
            AUDIO_TRACK_MODE if self.multitrack => self.audio_track_mode,
            VIDEO_TRACK_MODE if self.multitrack => self.video_track_mode,
            _ => return self.deadline.get_property(name),
        };
        Some(PropValue::Str(mode.nick().into()))
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "FLV muxer",
            "Codec/Muxer",
            "Muxes a video and an audio stream into a Flash Video stream",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(self.process_at(input, packet, out, wall_clock_ns()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flv::{FlvDemuxer, FlvTrack as DemuxTrack, FLV_FLAG_AUDIO, FLV_FLAG_VIDEO};
    use crate::flv::{TAG_AUDIO, TAG_VIDEO};
    use crate::flvdemux::{FlvDemux, FlvStream};
    use g2g_core::{AsyncElement, AudioFormat, Dim};

    const SPS: &[u8] = &[0x67, 0x42, 0x00, 0x1E];
    const PPS: &[u8] = &[0x68, 0xCE, 0x3C, 0x80];
    // the byte after the `FLV` signature and version
    const HEADER_FLAGS_AT: usize = 4;

    // an Annex-B access unit from raw NAL payloads, with 4-byte start codes
    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        let mut au = Vec::new();
        for nal in nals {
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(nal);
        }
        au
    }

    fn h264_idr() -> Vec<u8> {
        annexb(&[SPS, PPS, &[0x65, 0x88, 0x84]])
    }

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
        frames: Vec<Vec<u8>>,
    }
    impl OutputSink for CaptureSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                match packet {
                    PipelinePacket::DataFrame(f) => {
                        if let Some(s) = f.domain.as_system_slice() {
                            self.bytes.extend_from_slice(s);
                            self.frames.push(s.to_vec());
                        }
                    }
                    // what a seekable sink does with it
                    PipelinePacket::Overwrite { offset, frame } => {
                        let s = frame.domain.as_system_slice().expect("system bytes");
                        let at = offset as usize;
                        self.bytes[at..at + s.len()].copy_from_slice(s);
                    }
                    _ => {}
                }
                Ok(g2g_core::PushOutcome::Accepted)
            })
        }
    }

    // mux `aus` through a one-pad muxer configured with `caps`
    async fn mux_one_pad(mux: FlvMuxN, caps: &Caps, aus: &[Vec<u8>]) -> (FlvMuxN, Vec<u8>) {
        let mut mux = mux;
        mux.configure_pipeline(0, caps).unwrap();
        let mut sink = CaptureSink::default();
        for (index, au) in aus.iter().enumerate() {
            mux.process(0, frame(au.clone(), index as u64 * 33_000_000), &mut sink)
                .await
                .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        (mux, sink.bytes)
    }

    // the access units `FlvDemux` recovers from `flv`, with what it posted on the bus
    async fn flvdemux_units(flv: Vec<u8>) -> (Vec<Vec<u8>>, Option<TagList>) {
        use g2g_core::{Bus, BusMessage};
        let (bus, handle) = Bus::new(8);
        let mut demux = FlvDemux::new()
            .with_stream(FlvStream::H264)
            .with_bus(handle);
        demux
            .configure_pipeline(&FlvMuxN::output_caps_value())
            .unwrap();
        let mut sink = CaptureSink::default();
        let flv_frame = Frame::from_system_bytes(flv, FrameTiming::default(), 0);
        demux
            .process(PipelinePacket::DataFrame(flv_frame), &mut sink)
            .await
            .unwrap();
        let mut posted = None;
        while let Some(message) = bus.try_recv() {
            if let BusMessage::Tag { tags, .. } = message {
                posted = Some(tags);
            }
        }
        (sink.frames, posted)
    }

    #[tokio::test]
    async fn the_metadata_duration_spans_the_written_frames() {
        const FRAME_STEP_NS: u64 = 33_000_000;
        let aus = [h264_idr(), h264_idr(), h264_idr(), h264_idr()];
        let (_, flv) = mux_one_pad(FlvMuxN::new(1), &video_caps(), &aus).await;
        let key = b"duration";
        let at = flv
            .windows(key.len())
            .position(|window| window == key)
            .expect("onMetaData carries a duration");
        let number_at = at + key.len() + 1;
        let duration = f64::from_be_bytes(flv[number_at..number_at + 8].try_into().unwrap());
        let span_ns = (aus.len() as u64 - 1) * FRAME_STEP_NS;
        assert_eq!(duration, span_ns as f64 / 1e9);
    }

    // video keeps coming while audio stalls without Eos, then the runner ticks past the deadline
    async fn frames_muxed_after_audio_stalls(live: bool) -> u64 {
        const VIDEO_STEP_NS: u64 = 1_000_000;
        const LATENCY_NS: u64 = 10_000_000;
        let mut mux = FlvMuxN::new(2);
        mux.configure_liveness(live);
        mux.set_property("latency", PropValue::Uint(LATENCY_NS))
            .unwrap();
        mux.configure_pipeline(0, &video_caps()).unwrap();
        mux.configure_pipeline(1, &audio_caps()).unwrap();
        let mut sink = CaptureSink::default();
        mux.process_at(0, frame(h264_idr(), 0), &mut sink, Some(0))
            .await
            .unwrap();
        mux.process_at(1, frame(aac_adts(), 0), &mut sink, Some(0))
            .await
            .unwrap();
        const VIDEO_FRAMES_BEHIND_AUDIO: u64 = 2;
        for step in 1..=VIDEO_FRAMES_BEHIND_AUDIO {
            let pts_ns = step * VIDEO_STEP_NS;
            mux.process_at(0, frame(h264_idr(), pts_ns), &mut sink, Some(pts_ns))
                .await
                .unwrap();
        }
        let before_tick = mux.emitted();
        let last_deadline_ns = VIDEO_FRAMES_BEHIND_AUDIO * VIDEO_STEP_NS + LATENCY_NS;
        mux.process_at(0, PipelinePacket::Tick, &mut sink, Some(last_deadline_ns))
            .await
            .unwrap();
        mux.emitted() - before_tick
    }

    #[tokio::test]
    async fn a_live_mux_stops_waiting_on_a_stalled_input_at_the_deadline() {
        assert_eq!(
            frames_muxed_after_audio_stalls(true).await,
            2,
            "both video frames queued behind the stalled audio"
        );
        assert_eq!(frames_muxed_after_audio_stalls(false).await, 0);
    }

    #[tokio::test]
    async fn av_streams_mux_into_one_flv_with_sequence_headers() {
        let mut mux = FlvMuxN::new(2);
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

        // The byte stream is FLV with both tracks present (flags bit0|bit2 = 0x05).
        assert_eq!(&sink.bytes[0..3], b"FLV");
        assert_eq!(sink.bytes[4], 0x05, "audio + video present flag");
        assert!(mux.emitted() >= 4, "all four media frames muxed");

        // The demuxer recovers the media access units (it skips the sequence
        // headers); two video + two audio, the audio de-ADTS'd to its 2 bytes.
        let mut d = FlvDemuxer::new();
        d.push_data(&sink.bytes);
        let units = d.take_units();
        let video: Vec<_> = units
            .iter()
            .filter(|u| u.track() == DemuxTrack::Video)
            .collect();
        let audio: Vec<_> = units
            .iter()
            .filter(|u| u.track() == DemuxTrack::Audio)
            .collect();
        assert_eq!(
            video.len(),
            2,
            "two video media frames (sequence header skipped)"
        );
        assert_eq!(audio.len(), 2, "two audio media frames");
        assert_eq!(
            audio[0].data,
            alloc::vec![0xAB, 0xCD],
            "AAC payload, ADTS stripped"
        );
        // The recovered video AU is AVCC (length-prefixed), so it carries no
        // Annex-B start code.
        assert!(
            !video[0].data.windows(4).any(|w| w == [0, 0, 0, 1]),
            "AVCC framing"
        );
    }

    // every tag's type and timestamp, header tags included
    fn tag_timestamps(flv: &[u8]) -> Vec<(u8, u32)> {
        let mut at = crate::flv::file_header_len(flv).expect("FLV file header");
        let mut tags = Vec::new();
        while let Some((tag, body)) = crate::flv::tag_at(flv, at) {
            tags.push((tag.tag_type, tag.timestamp_ms));
            at = body.end;
        }
        tags
    }

    fn video_tag_frame_and_packet_types(flv: &[u8]) -> Vec<[u8; 2]> {
        let mut at = crate::flv::file_header_len(flv).expect("FLV file header");
        let mut types = Vec::new();
        while let Some((tag, body)) = crate::flv::tag_at(flv, at) {
            if tag.tag_type == TAG_VIDEO {
                types.push([flv[body.start], flv[body.start + 1]]);
            }
            at = body.end;
        }
        types
    }

    fn sequence_header_bodies(flv: &[u8], tag_type: u8) -> Vec<Vec<u8>> {
        const SEQUENCE_HEADER_PACKET: u8 = 0;
        let mut at = crate::flv::file_header_len(flv).expect("FLV file header");
        let mut bodies = Vec::new();
        while let Some((tag, body)) = crate::flv::tag_at(flv, at) {
            if tag.tag_type == tag_type && flv[body.start + 1] == SEQUENCE_HEADER_PACKET {
                bodies.push(flv[body.clone()].to_vec());
            }
            at = body.end;
        }
        bodies
    }

    async fn mux_with_caps_change(
        first: (Caps, [Vec<u8>; 2]),
        second: (Caps, [Vec<u8>; 2]),
    ) -> Vec<u8> {
        let mut mux = FlvMuxN::new(1);
        let mut sink = CaptureSink::default();
        let mut pts_ns = 0;
        for (caps, aus) in [first, second] {
            mux.configure_pipeline(0, &caps).unwrap();
            mux.process(0, PipelinePacket::CapsChanged(caps), &mut sink)
                .await
                .unwrap();
            for au in aus {
                mux.process(0, frame(au, pts_ns), &mut sink).await.unwrap();
                pts_ns += 33_000_000;
            }
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        sink.bytes
    }

    #[tokio::test]
    async fn a_resolution_change_writes_a_new_video_sequence_header_at_the_keyframe() {
        let new_sps: &[u8] = &[0x67, 0x42, 0x00, 0x1f, 0x88];
        let inter = || annexb(&[&[0x41, 0x9a, 0x00]]);
        let larger = match video_caps() {
            Caps::CompressedVideo {
                codec,
                framerate,
                colorimetry,
                pixel_aspect,
                alignment,
                ..
            } => Caps::CompressedVideo {
                codec,
                width: Dim::Fixed(640),
                height: Dim::Fixed(480),
                framerate,
                colorimetry,
                pixel_aspect,
                alignment,
            },
            _ => unreachable!(),
        };
        let new_idr = annexb(&[new_sps, PPS, &[0x65, 0x88, 0x84]]);
        let flv = mux_with_caps_change(
            (video_caps(), [h264_idr(), inter()]),
            (larger, [new_idr, inter()]),
        )
        .await;
        const KEYFRAME_AVC: u8 = 0x17;
        const INTERFRAME_AVC: u8 = 0x27;
        assert_eq!(
            video_tag_frame_and_packet_types(&flv),
            [
                [KEYFRAME_AVC, 0],
                [KEYFRAME_AVC, 1],
                [INTERFRAME_AVC, 1],
                [KEYFRAME_AVC, 0],
                [KEYFRAME_AVC, 1],
                [INTERFRAME_AVC, 1],
            ]
        );
        let headers = sequence_header_bodies(&flv, TAG_VIDEO);
        assert!(headers[1]
            .windows(new_sps.len())
            .any(|window| window == new_sps));
    }

    #[tokio::test]
    async fn an_audio_layout_change_writes_a_new_audio_sequence_header() {
        const AAC_LC_PROFILE: u8 = 1;
        const SAMPLING_FREQUENCY_INDEX_44100: u8 = 4;
        let mono_44100 = || {
            crate::aacparse::adts_frame(AAC_LC_PROFILE, SAMPLING_FREQUENCY_INDEX_44100, 1, &[0xAB])
                .unwrap()
        };
        let mono_caps = Caps::Audio {
            format: AudioFormat::Aac,
            channels: 1,
            sample_rate: 44_100,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let flv = mux_with_caps_change(
            (audio_caps(), [aac_adts(), aac_adts()]),
            (mono_caps, [mono_44100(), mono_44100()]),
        )
        .await;
        let headers = sequence_header_bodies(&flv, TAG_AUDIO);
        let new_config = crate::aacparse::asc_from_adts(&mono_44100()).unwrap();
        assert_eq!(headers.len(), 2);
        assert_eq!(headers[1][2..], new_config[..]);
    }

    #[tokio::test]
    async fn tags_count_from_the_first_frame() {
        const TEN_HOURS_NS: u64 = 10 * 3600 * 1_000_000_000;
        let mut mux = FlvMuxN::new(1);
        mux.configure_pipeline(0, &video_caps()).unwrap();
        let mut sink = CaptureSink::default();
        mux.process(0, frame(h264_idr(), TEN_HOURS_NS), &mut sink)
            .await
            .unwrap();
        let tags = tag_timestamps(&sink.bytes);
        // onMetaData, the AVC sequence header, then the IDR
        assert_eq!(tags.len(), 3);
        assert!(tags.iter().all(|&(_, timestamp_ms)| timestamp_ms == 0));
    }

    #[tokio::test]
    async fn a_frame_with_no_timestamp_is_muxed_at_once_with_the_last_timestamp() {
        let mut mux = FlvMuxN::new(2);
        mux.configure_pipeline(0, &video_caps()).unwrap();
        mux.configure_pipeline(1, &audio_caps()).unwrap();
        let mut sink = CaptureSink::default();
        mux.process(0, frame(h264_idr(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(aac_adts(), 0), &mut sink)
            .await
            .unwrap();
        mux.process(0, frame(h264_idr(), FrameTiming::PTS_NONE), &mut sink)
            .await
            .unwrap();
        mux.process(1, frame(aac_adts(), 21_000_000), &mut sink)
            .await
            .unwrap();

        let mut demux = FlvDemuxer::new();
        demux.push_data(&sink.bytes);
        let video_pts_ms: Vec<u32> = demux
            .take_units()
            .iter()
            .filter(|u| u.track() == DemuxTrack::Video)
            .map(|u| u.pts_ms)
            .collect();
        assert_eq!(video_pts_ms, [0, 0], "the unstamped frame was not held");
    }

    #[test]
    fn rejects_duplicate_track_kind_and_unsupported_caps() {
        let mut mux = FlvMuxN::new(2);
        mux.configure_pipeline(0, &video_caps()).unwrap();
        // A second video pad is invalid for FLV's one-video model.
        assert!(mux.configure_pipeline(1, &video_caps()).is_err());
        // Audio is fine alongside the video.
        assert!(mux.configure_pipeline(1, &audio_caps()).is_ok());
        // Raw video is not a muxable FLV codec.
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
    }

    #[test]
    fn produces_an_flv_byte_stream() {
        let mux = FlvMuxN::new(1);
        assert!(mux.intercept_caps(0, &video_caps()).is_ok());
        let Ok(CapsConstraint::Produces(set)) = mux.caps_constraint_for_output() else {
            panic!("expected Produces");
        };
        assert!(matches!(
            set.alternatives(),
            [Caps::ByteStream {
                encoding: ByteStreamEncoding::Flv
            }]
        ));
    }

    #[tokio::test]
    async fn one_pad_round_trips_through_flvdemux() {
        let au0 = annexb(&[SPS, PPS, &[0x65, 0xAA, 0xBB]]);
        let au1 = annexb(&[&[0x41, 0xCC]]);
        let (mux, flv) =
            mux_one_pad(FlvMuxN::new(1), &video_caps(), &[au0.clone(), au1.clone()]).await;
        assert_eq!(mux.emitted(), 2);
        assert_eq!(
            flv[HEADER_FLAGS_AT], FLV_FLAG_VIDEO,
            "a video-only file declares no audio track"
        );
        let (units, _) = flvdemux_units(flv).await;
        assert_eq!(
            units,
            alloc::vec![au0, au1],
            "AUs recovered through mux + demux"
        );
    }

    #[tokio::test]
    async fn one_pad_round_trips_tags_through_flvdemux() {
        use g2g_core::Tag;
        let tags: TagList = [Tag::Title("My Clip".into()), Tag::Encoder("g2g".into())]
            .into_iter()
            .collect();
        let au = annexb(&[SPS, PPS, &[0x65, 0xAA]]);
        let (_, flv) = mux_one_pad(
            FlvMuxN::new(1).with_tags(tags.clone()),
            &video_caps(),
            core::slice::from_ref(&au),
        )
        .await;
        let (units, posted) = flvdemux_units(flv).await;
        assert_eq!(posted.expect("a Tag message").tags(), tags.tags());
        assert_eq!(units, alloc::vec![au], "the AU still demuxes");
    }

    #[tokio::test]
    async fn one_pad_writes_the_sequence_header_from_the_first_idr() {
        let (_, flv) = mux_one_pad(FlvMuxN::new(1), &video_caps(), &[h264_idr()]).await;
        let mut d = FlvDemuxer::new();
        d.push_data(&flv);
        assert_eq!(
            d.video_config(LEGACY_AUDIO_TRACK),
            Some(&avcc_record(&[SPS, PPS])[..]),
            "the avcC sequence header rides ahead of the media tag"
        );
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert!(units[0].keyframe, "the IDR NAL flags the FLV keyframe type");
    }

    #[tokio::test]
    async fn one_pad_writes_the_audio_sequence_header_from_adts() {
        // 48 kHz (index 3) stereo AAC-LC ADTS frame; the muxer derives the ASC.
        let (_, flv) = mux_one_pad(FlvMuxN::new(1), &audio_caps(), &[aac_adts()]).await;
        assert_eq!(
            flv[HEADER_FLAGS_AT], FLV_FLAG_AUDIO,
            "an audio-only file declares no video track"
        );
        let mut d = FlvDemuxer::new();
        d.push_data(&flv);
        assert_eq!(
            d.audio_config(crate::flv::LEGACY_AUDIO_TRACK),
            Some(&[0x11u8, 0x90][..]),
            "ASC from the ADTS header"
        );
        let units = d.take_units();
        assert_eq!(
            units[0].data,
            alloc::vec![0xAB, 0xCD],
            "media tag carries the raw AAC frame"
        );
    }
}
