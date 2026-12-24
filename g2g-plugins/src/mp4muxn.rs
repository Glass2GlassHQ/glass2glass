// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Fragmented-MP4 multiplexer element: N elementary streams in
//! (H.264 / H.265 video + AAC audio), one ISO-BMFF byte stream out, so a muxed
//! recording carries video and audio together:
//!
//! ```text
//! videotestsrc ! x264enc ! mp4mux name=m
//! audiotestsrc ! avenc_aac ! m.
//! m. ! filesink location=av.mp4
//! ```
//!
//! A [`MultiInputElement`] (input pad order = track order = `track_ID`): each pad
//! takes one elementary stream, and access units interleave by presentation
//! timestamp via the [`InputAggregator`] merge before being written to their
//! track. The `moov` (one `trak` per stream) is built once every track has its
//! init data, which arrives in-band: a video track's parameter sets ride the
//! first IDR, an AAC track's AudioSpecificConfig is synthesised from the first
//! ADTS header (the AAC bytes are written de-ADTS'd into the `mdat`), an Opus
//! track's `dOps` comes from a leading `OpusHead` when one arrives. After the
//! init segment, one `moof`+`mdat` fragment per access unit, each `traf`
//! referencing its track with a per-track `tfdt` in that track's timescale.
//!
//! Reachable from the `gst-launch` fan-in syntax: registered as the `mp4mux`
//! muxer in `default_registry`, so any number of input links builds this element,
//! the way gst's request sink pads do. Video is H.264/H.265 (avc1/hvc1), VP8/VP9
//! (vp08/vp09 + vpcC), AV1 (av01 + av1C from the sequence header), AV2 (av02 +
//! av2C) or MPEG-4 Part 2 (mp4v/esds); audio is AAC, MP2 or MP3 (mp4a/esds), Opus (Opus/dOps),
//! AC-3 (ac-3/dac3), E-AC-3 (ec-3/dec3), AC-4 (ac-4/dac4), ALAC (alac/alac) or FLAC (fLaC/dfLa), sync-sample audio. A
//! `Caps::Text{Utf8}` pad adds a `tx3g` timed-text track (ffmpeg's
//! `mov_text`), or a `wvtt` WebVTT track with `cmaf`, and a `Caps::Text{Ttml}`
//! pad of per-cue documents (`ttmlenc`) an `stpp` TTML track: one cue per
//! sample, with the runs between cues filled by empty samples, since a text
//! sample presents where the durations before it end.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, Target};

#[cfg(feature = "metadata")]
use g2g_core::meta::CropMeta;
use g2g_core::meta::CropRectangle;
use g2g_core::TransferCharacteristics;
use g2g_core::{
    g2g_error, resolve_tags, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet,
    Chapter, ClosedCaptionFormat, CodecTag, Colorimetry, ConfigureOutcome, ElementMetadata,
    FrameTiming, G2gError, InputAggregator, MultiInputElement, OutputSink, PipelinePacket,
    PixelAspect, PropError, PropKind, PropValue, PropertySpec, Rate, Tag, TagList, TextFormat,
    VideoCodec,
};

use g2g_core::caps::framerate_q16_period_ns;
use g2g_core::time::{ns_to_ticks, ticks_to_ns};

use crate::aacparse::{is_leading_aac_config, muxer_access_unit};
use crate::ac4::{ac4_specific_box, Ac4Header, Ac4TrackConfig};
use crate::annexb::prepend_param_sets;
use crate::annexb::{h265_nal_type, split_annexb, BitReader};
use crate::audioframe::SyncFrameHeader;
use crate::av2container::DecoderConfig;
#[cfg(feature = "speke")]
use crate::awscredentials::CredentialSource;
use crate::cea::{build_cdp, parse_cc_data, CcTriple};
#[cfg(feature = "mp4-cenc")]
use crate::cenc::{
    parse_key_list, parse_pssh_boxes, CencEncryptor, EncryptionScheme, KeyWithId, ProtectedTrack,
    SliceParameterSets, SubsampleRule, SystemPssh, COMMON_SYSTEM_ID,
};
use crate::cenc::{sinf_box, CencDefaults, SampleEncryption};
use crate::compositiondelay::{CompositionDelay, OpeningFrames, StreamReorder};
use crate::dolbyvision::keyframe_colorimetry;
use crate::dolbyvision::{
    DolbyVisionConfig, DolbyVisionSignalling, ENHANCEMENT_LAYER_NEEDS_A_BASE,
    PROFILE_OF_ANOTHER_CODEC,
};
use crate::flacparse::{
    native_header_from_streaminfo, parse_frame_header, parse_streaminfo, streaminfo_body,
};
use crate::flactag::FLAC_MARKER;
use crate::fmp4::{MPEG1_AUDIO_OBJECT_TYPE, MPEG4_VISUAL_OBJECT_TYPE, TRUN_COMPOSITION_OFFSET};
use crate::fmp4mux::{
    av1c_record, av2_config_boxes, h26x_sample_config, known_colr, video_sample,
    visual_sample_entry, vp9_vpcc_record, vpcc_record_in_colour, VideoGeometry, VP8_VPCC_RECORD,
    VPCC_RECORD_LEN,
};
use crate::h265parse::{
    read_h265_slice_segment_start, H265SliceParameterSets, H265TileGrid, H265TileRegion,
};
use crate::h265tilesplit::LAST_VCL_TYPE;
use crate::heif::ImageInput;
use crate::livemux::{wall_clock_ns, LiveMuxDeadline, LIVE_MUX_LATENCY_PROPERTY};
use crate::mp4audiosink::{esds, AAC_OBJECT_TYPE, AUDIO_STREAM_TYPE, VISUAL_STREAM_TYPE};
use crate::mp4box::{
    audio_sample_entry, be32, boxes_at, find_entry_child, ftyp, ftyp_3gpp, ftyp_cmaf, full_box,
    mp4_box, orientation_matrix, packed_mdhd_language, prft, put_box_header, styp_cmaf,
    udta_with_tags, AUDIO_SAMPLE_ENTRY_LEN, BOX_HEADER_LEN, ISO_AUDIO_SAMPLE_SIZE, MATRIX,
    UNDETERMINED_MDHD_LANGUAGE,
};
use crate::mux::{
    aac_track_init, audio_header_config, audio_layout_changed, audio_track_params,
    every_track_header_ready, is_audio_config_packet, keyframe_codec_config, opus_track_init,
    property_named, push_muxed_bytes, push_muxed_overwrite, refused_input, refused_input_because,
    require_header_config_at_end, video_header_config, AudioTrackInit, AudioTrackParams,
    ConfigChanges, InputPriming, CODEC_CONFIG,
};
use crate::opusparse::{
    dops_from_opus_head, packet_duration_ns, parse_opus_head, synth_opus_head,
    OPUS_ENCODER_PRE_SKIP,
};
#[cfg(feature = "mp4-cenc")]
use crate::padprop::split_pad_name;
use crate::rtcp;
use crate::sei::MotionConstrainedTiles;
#[cfg(feature = "speke")]
use crate::speke::{
    parse_headers, parse_usage_rules, usage_rules_text, KeyFetcher, KeyServerSettings,
    PeriodOrigin, TrackProperties,
};
use crate::streamtags::MuxerTags;
use crate::subparse::ttml_document;
use crate::syncframeparser::AudioFrameHeader;
use crate::tagproperty::TagsProperty;
use crate::typefind::{AMR_NB_TAG, AMR_WB_TAG};
use crate::uncv::{self, UncvSampleEntry};

/// Video tracks use a 90 kHz media timescale; audio tracks use the sample rate.
pub(crate) const VIDEO_TIMESCALE: u32 = 90_000;
/// Timed-text tracks use a 1 kHz media timescale (ffmpeg's for `mov_text`), so a
/// cue's millisecond timing lands on a tick exactly.
const TEXT_TIMESCALE: u32 = 1_000;
/// The `mvhd` timescale, so movie-level durations are milliseconds.
const MOVIE_TIMESCALE: u32 = 1000;
const DEFAULT_VIDEO_DURATION_NS: u64 = 33_333_333;
const TRUN_FLAGS: u32 = 0x000701;

/// What an input pad carries, learned from its negotiated caps at configure.
#[derive(Debug, Clone, Copy)]
enum PadKind {
    Video {
        codec: VideoCodec,
        /// One frame's duration from the caps framerate, the fallback for a
        /// sample upstream did not time (an encoder's first frame).
        frame_ns: u64,
    },
    Audio {
        format: AudioFormat,
        channels: u8,
        rate: u32,
    },
    /// A raw closed-caption track: the pad carries `cc_data` triples, which
    /// go into `c608` / `c708` samples.
    ClosedCaption(ClosedCaptionFormat),
    /// A timed-text subtitle track: the pad carries one plain-UTF-8 cue per
    /// frame, which goes into a `tx3g` (3GPP timed text, ffmpeg's `mov_text`)
    /// sample, or a `wvtt` one with `cmaf`, or one TTML document per frame,
    /// which goes into an `stpp` sample.
    Text(TextFormat),
    // raw video frames, or raw frames a lossless compressor wrapped, stored whole as ISO/IEC 23001-17 samples
    Uncompressed {
        frame_ns: u64,
    },
}

/// A track's `moov` init data, captured from its first access unit.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TrackInit {
    Video {
        codec: VideoCodec,
        geometry: VideoGeometry,
        param_sets: Vec<Vec<u8>>,
        colorimetry: Colorimetry,
        dolby_vision: Option<DolbyVisionConfig>,
    },
    /// The config is the AAC AudioSpecificConfig synthesised from the first
    /// ADTS header, or an in-band Opus `OpusHead`. Empty when the stream
    /// carried none, in which case the sample entry falls back to the caps.
    Audio(AudioTrackInit),
    ClosedCaption {
        format: ClosedCaptionFormat,
    },
    /// A subtitle track needs nothing from the stream, so it is ready at configure.
    Text(TextSampleEntry),
    Uncompressed {
        geometry: VideoGeometry,
        entry: UncvSampleEntry,
    },
    H265Tile {
        geometry: VideoGeometry,
        region: TileRegionEntry,
    },
}

// a tile track's ISO/IEC 14496-15 trif entry, read from the tile base's PPS and the tile's first slice
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TileRegionEntry {
    region: H265TileRegion,
    loop_filter_across_tiles: bool,
    motion_constrained: bool,
}

fn tile_region_entry(
    base_parameter_sets: &[Vec<u8>],
    motion_constrained_tiles: &MotionConstrainedTiles,
    tile_access_unit: &[u8],
) -> Option<TileRegionEntry> {
    let mut sets = H265SliceParameterSets::default();
    for nal in base_parameter_sets {
        sets.remember(nal)?;
    }
    let slice = split_annexb(tile_access_unit)
        .into_iter()
        .find(|nal| h265_nal_type(nal).is_some_and(|nal_type| nal_type <= LAST_VCL_TYPE))?;
    let mut reader = BitReader::skipping_emulation_prevention(slice.get(2..)?);
    let start = read_h265_slice_segment_start(&mut reader, h265_nal_type(slice)?, &sets)?;
    let grid = H265TileGrid::new(start.sps, start.pps)?;
    let tile = grid.tile_of(start.slice_segment_address);
    let region = grid.region(tile);
    // trif positions and sizes are 16 bits
    let fits = |end: u32| end <= u32::from(u16::MAX);
    (fits(region.x + region.width) && fits(region.y + region.height)).then_some(TileRegionEntry {
        region,
        loop_filter_across_tiles: start.pps.loop_filter_across_tiles_enabled_flag,
        motion_constrained: motion_constrained_tiles.contains(tile as u32),
    })
}

impl TrackInit {
    fn timescale(&self) -> u32 {
        match self {
            TrackInit::Video { .. }
            | TrackInit::ClosedCaption { .. }
            | TrackInit::Uncompressed { .. }
            | TrackInit::H265Tile { .. } => VIDEO_TIMESCALE,
            TrackInit::Audio(audio) => audio
                .ac4_frame_time()
                .map_or(audio.params.sample_rate, |time| time.timescale),
            TrackInit::Text(_) => TEXT_TIMESCALE,
        }
    }

    fn dolby_vision(&self) -> Option<&DolbyVisionConfig> {
        match self {
            TrackInit::Video { dolby_vision, .. } => dolby_vision.as_ref(),
            _ => None,
        }
    }

    // an enhancement layer's level comes from its base layer, whose size arrives on another input
    fn at_level_of(&self, base: &DolbyVisionBase) -> Self {
        match self {
            TrackInit::Video {
                codec,
                geometry,
                param_sets,
                colorimetry,
                dolby_vision: Some(dolby_vision),
            } => TrackInit::Video {
                codec: *codec,
                geometry: *geometry,
                param_sets: param_sets.clone(),
                colorimetry: *colorimetry,
                dolby_vision: Some(dolby_vision.at_level_of(&base.geometry, base.frame_ns)),
            },
            _ => self.clone(),
        }
    }

    fn dolby_vision_brands(&self, cmaf: bool) -> Vec<&'static [u8; 4]> {
        let TrackInit::Video {
            codec,
            param_sets,
            dolby_vision: Some(dolby_vision),
            ..
        } = self
        else {
            return Vec::new();
        };
        dolby_vision.brands(parameter_set_transfer(*codec, param_sets), cmaf)
    }

    // a stream that names no transfer in its caps or its parameter sets is SDR
    #[cfg(feature = "speke")]
    fn transfer(&self, caps_colorimetry: Colorimetry) -> TransferCharacteristics {
        let TrackInit::Video {
            codec,
            param_sets,
            dolby_vision,
            ..
        } = self
        else {
            return caps_colorimetry.transfer;
        };
        if let Some(dolby_vision) = dolby_vision {
            return dolby_vision.transfer();
        }
        if caps_colorimetry.transfer != TransferCharacteristics::Unknown {
            return caps_colorimetry.transfer;
        }
        parameter_set_transfer(*codec, param_sets)
    }
}

fn parameter_set_transfer(codec: VideoCodec, param_sets: &[Vec<u8>]) -> TransferCharacteristics {
    let keyframe_head = prepend_param_sets(&[], param_sets, codec);
    keyframe_colorimetry(codec, &keyframe_head)
        .map_or(TransferCharacteristics::Unknown, |found| found.transfer)
}

/// Muxes N elementary streams into one ISO-BMFF byte stream, PTS-ordered.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::mp4muxn::Mp4MuxN;
///
/// let mux = Mp4MuxN::new(2)
///     .with_fragmented(true)
///     .with_fragment_duration_ms(2000);
/// ```
#[derive(Debug)]
pub struct Mp4MuxN {
    inputs: usize,
    /// Per-pad stream kind, learned at configure (the moov needs every track).
    kinds: Vec<Option<PadKind>>,
    /// Per-pad track init, captured from the first AU. Geometry comes from the
    /// caps; the codec config comes in-band from the first AU.
    inits: Vec<Option<TrackInit>>,
    /// Per-pad video caps geometry, recorded at configure.
    geometry: Vec<VideoGeometry>,
    colorimetry: Vec<Colorimetry>,
    #[cfg(feature = "speke")]
    // None until the caps have a frame rate
    framerates_q16: Vec<Option<u32>>,
    /// The first frame's clean aperture for each video pad.
    clean_apertures: Vec<Option<CropRectangle>>,
    agg: InputAggregator<Frame>,
    deadline: LiveMuxDeadline,
    /// Per-track accumulated decode time in that track's timescale (`tfdt`).
    decode_time: Vec<u64>,
    // where each fragmented track's last frame stops presenting, in media ticks
    presentation_end: Vec<u64>,
    /// Per-track previous decode time (ns), for the sample-duration delta.
    prev_dts_ns: Vec<Option<u64>>,
    // ticks where the last sample upstream gave a duration for ends
    prev_end_ticks: Vec<Option<u64>>,
    /// Per-track last sample, whose duration the next sample's decode time
    /// replaces when it is an estimate or ends elsewhere.
    last_durations: Vec<Option<LastDuration>>,
    /// Per-track priming the presentation skips (an AAC encoder delay, set by a
    /// demuxer from its source's edit list), written back as an `elst`.
    priming: InputPriming,
    opening_frames: Vec<OpeningFrames>,
    // `None` until every fragmented track knows the decode times of its opening frames
    composition_delays: Option<Vec<CompositionDelay>>,
    /// Per-track CDP sequence counter, for a `c708` track's caption packets.
    cdp_seq: Vec<u16>,
    /// Per-track end (ns) of the last text cue written, so the run before the next
    /// one can be filled with an empty sample (see the gap note in `emit_au`).
    text_end_ns: Vec<u64>,
    // the lateness every track shares, which the file leaves out, `None` before the first sample
    shared_lateness_ns: Option<u64>,
    // the input timestamp at each track's decode time 0
    media_zero_ns: Vec<u64>,
    // where each track's first sample presents, `None` until it is written
    track_delay_ns: Vec<Option<u64>>,
    header_written: bool,
    /// Global moof sequence number (1-based, increasing across the movie).
    sequence: u64,
    emitted: u64,
    /// Target fragment duration in milliseconds (`0` = one `moof`+`mdat` fragment
    /// per access unit, the default). Batches a track's access units into a
    /// multi-sample fragment closed at the next sync sample once the target is
    /// reached.
    fragment_duration_ms: u64,
    /// Per-track fragment being accumulated in batched mode (empty in per-AU mode).
    pending: Vec<PendingFragment>,
    // a 3GPP file: its own brand, and only the codecs and layouts gst's 3gppmux has
    three_gpp: bool,
    /// Whether to write the fragmented layout (`moof`+`mdat` per fragment, the
    /// default and the only streamable one). `false` selects the progressive
    /// layout: see [`with_fragmented`](Self::with_fragmented).
    fragmented: bool,
    /// Whether the progressive layout puts its `moov` ahead of the `mdat`;
    /// see [`with_faststart`](Self::with_faststart).
    faststart: bool,
    /// CMAF conformance mode; see [`with_cmaf`](Self::with_cmaf).
    cmaf: bool,
    /// Target CMAF chunk duration in milliseconds (`0` = no chunking); see
    /// [`with_chunk_duration_ms`](Self::with_chunk_duration_ms).
    chunk_duration_ms: u64,
    /// Whether each fragment is preceded by a `prft`; see
    /// [`with_prft`](Self::with_prft).
    write_prft: bool,
    /// Progressive mode's buffered samples, in the global PTS-merged order they
    /// were released (which is also the `mdat` byte order). Empty in the
    /// fragmented default.
    samples: Vec<ProgSample>,
    /// Whole-file metadata, written as the `moov`'s `udta/meta/ilst`.
    tags: TagsProperty,
    /// Per-input metadata, written as that `trak`'s own `udta/meta/ilst`.
    /// One (possibly empty) list per input pad.
    track_tags: Vec<TagList>,
    stream_tags: MuxerTags,
    /// The table of contents, written as the `moov`'s `udta/chpl`.
    chapters: Vec<Chapter>,
    dolby_vision: DolbyVisionSignalling,
    sample_entry_changes: ConfigChanges<TrackInit>,
    later_sample_entries: Vec<Vec<TrackInit>>,
    // of the H.265 tile base's first keyframe
    motion_constrained_tiles: MotionConstrainedTiles,
    leading_moov: Option<LeadingMoov>,
    image_sequence: bool,
    // the first access unit of an image sequence, written again as the primary image item
    primary_picture: Option<Vec<u8>>,
    #[cfg(feature = "mp4-cenc")]
    encryption_settings: EncryptionSettings,
    // built at the first configure, so the IV state survives a caps change
    #[cfg(feature = "mp4-cenc")]
    encryptor: Option<CencEncryptor>,
    #[cfg(feature = "mp4-cenc")]
    protected_tracks: Vec<Option<ProtectedTrack>>,
    #[cfg(feature = "speke")]
    key_fetcher: Option<KeyFetcher>,
}

#[cfg(feature = "mp4-cenc")]
#[derive(Default)]
struct EncryptionSettings {
    scheme: Option<EncryptionSchemeName>,
    // encryption-kid and encryption-key, the key of every track without its own
    element_key: KeySetting,
    // sinkN-encryption-kid and sinkN-encryption-key, one per input pad
    track_keys: Vec<KeySetting>,
    iv: Option<Vec<u8>>,
    system_pssh: Vec<SystemPssh>,
    rotation_keys: Vec<KeyWithId>,
    crypto_period_ms: u64,
    #[cfg(feature = "speke")]
    key_server: KeyServerSettings,
}

#[cfg(feature = "mp4-cenc")]
impl core::fmt::Debug for EncryptionSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EncryptionSettings")
            .field("scheme", &self.scheme)
            .field("kid", &self.element_key.kid)
            .field("rotation_keys", &self.rotation_keys)
            .field("crypto_period_ms", &self.crypto_period_ms)
            .finish_non_exhaustive()
    }
}

// a kid and key property pair, each settable on its own
#[cfg(feature = "mp4-cenc")]
#[derive(Default, Clone, Copy)]
struct KeySetting {
    kid: Option<[u8; 16]>,
    key: Option<[u8; 16]>,
}

#[cfg(feature = "mp4-cenc")]
impl KeySetting {
    fn is_set(&self) -> bool {
        self.kid.is_some() || self.key.is_some()
    }

    fn key_with_id(&self) -> Result<Option<KeyWithId>, &'static str> {
        match (self.kid, self.key) {
            (Some(kid), Some(key)) => Ok(Some(KeyWithId { kid, key })),
            (None, None) => Ok(None),
            (Some(_), None) => Err("an encryption key id is set without its key"),
            (None, Some(_)) => Err("an encryption key is set without its key id"),
        }
    }
}

// the encryption-scheme property values
#[cfg(feature = "mp4-cenc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncryptionSchemeName {
    Cenc,
    Cbcs,
}

#[cfg(feature = "mp4-cenc")]
impl EncryptionSchemeName {
    fn as_str(self) -> &'static str {
        match self {
            EncryptionSchemeName::Cenc => "cenc",
            EncryptionSchemeName::Cbcs => "cbcs",
        }
    }
}

#[cfg(feature = "mp4-cenc")]
const CENC_IV_LEN: usize = 8;
#[cfg(feature = "mp4-cenc")]
const CBCS_IV_LEN: usize = 16;

#[cfg(feature = "mp4-cenc")]
impl EncryptionSettings {
    fn encryptor(&self, scheme: EncryptionSchemeName) -> Result<CencEncryptor, &'static str> {
        let keys = self.keys()?;
        let iv_len = match scheme {
            EncryptionSchemeName::Cenc => CENC_IV_LEN,
            EncryptionSchemeName::Cbcs => CBCS_IV_LEN,
        };
        let iv = match &self.iv {
            Some(iv) if iv.len() == iv_len => iv.clone(),
            Some(_) => return Err("encryption-iv is 16 hex digits for cenc and 32 for cbcs"),
            None => {
                // Shaka Packager also draws a random IV when none is given
                let mut iv = alloc::vec![0u8; iv_len];
                getrandom::getrandom(&mut iv).map_err(|_| "the system random source failed")?;
                iv
            }
        };
        #[cfg(feature = "speke")]
        let repeats_counter_blocks = scheme == EncryptionSchemeName::Cenc
            && self.iv.is_some()
            && !self.key_server.url.is_empty();
        #[cfg(feature = "speke")]
        if repeats_counter_blocks {
            return Err("a key server returns the same key after a restart, so cenc takes a random IV and not encryption-iv");
        }
        let scheme = match scheme {
            EncryptionSchemeName::Cenc => EncryptionScheme::Cenc {
                next_iv: u64::from_be_bytes(iv.try_into().expect("8 bytes")),
            },
            EncryptionSchemeName::Cbcs => EncryptionScheme::Cbcs {
                constant_iv: iv.try_into().expect("16 bytes"),
            },
        };
        let rotating = self.crypto_period_ms > 0;
        let track_keys = self
            .track_keys
            .iter()
            .map(KeySetting::key_with_id)
            .collect::<Result<Vec<_>, _>>()?;
        if rotating && track_keys.iter().any(Option::is_some) {
            return Err(
                "key rotation takes one encryption-keys list for every track, not sinkN keys",
            );
        }
        let every_key: Vec<KeyWithId> = keys
            .iter()
            .copied()
            .chain(track_keys.into_iter().flatten())
            .collect();
        let same_kid_other_key =
            |a: &KeyWithId| every_key.iter().any(|b| a.kid == b.kid && a.key != b.key);
        if every_key.iter().any(same_kid_other_key) {
            return Err("two encryption keys share a key id");
        }
        for system in &self.system_pssh {
            if system.system_id == COMMON_SYSTEM_ID {
                return Err("encryption-pssh repeats the common system pssh mp4mux writes");
            }
            if rotating && system.kids.is_empty() {
                return Err("key rotation matches encryption-pssh boxes to keys by the KID list of version 1 boxes, and a box is version 0");
            }
            if !system.kids.is_empty()
                && !every_key.iter().any(|key| system.kids.contains(&key.kid))
            {
                return Err("a version 1 encryption-pssh box lists none of the encryption key ids");
            }
        }
        #[cfg(feature = "speke")]
        let keys_per_period = self.key_server.keys_per_period();
        #[cfg(not(feature = "speke"))]
        let keys_per_period = 1;
        #[cfg(feature = "speke")]
        let period_clock_start_ms = match self.key_server.period_origin {
            PeriodOrigin::Stream => 0,
            PeriodOrigin::UnixEpoch if self.key_server.url.is_empty() || !rotating => {
                return Err("crypto-period-origin takes key-server-url and crypto-period-duration");
            }
            PeriodOrigin::UnixEpoch => {
                u64::try_from(g2g_core::metrics::unix_time_ns() / 1_000_000).unwrap_or(0)
            }
        };
        #[cfg(not(feature = "speke"))]
        let period_clock_start_ms = 0;
        Ok(CencEncryptor {
            scheme,
            keys,
            keys_per_period,
            period_clock_start_ms,
            crypto_period_ms: self.crypto_period_ms,
            system_pssh: self.system_pssh.clone(),
            #[cfg(feature = "speke")]
            key_server_pssh: Vec::new(),
        })
    }

    fn keys(&self) -> Result<Vec<KeyWithId>, &'static str> {
        let rotating = self.crypto_period_ms > 0;
        let single_key = self.element_key.is_set();
        #[cfg(feature = "speke")]
        if !self.key_server.url.is_empty() {
            if single_key
                || self.track_keys.iter().any(KeySetting::is_set)
                || !self.rotation_keys.is_empty()
                || !self.system_pssh.is_empty()
            {
                return Err("key-server-url replaces encryption-key, encryption-kid, encryption-keys, encryption-pssh and the sinkN keys");
            }
            return Ok(Vec::new());
        }
        if single_key && !self.rotation_keys.is_empty() {
            return Err(
                "encryption-keys replaces encryption-key and encryption-kid, set one or the other",
            );
        }
        if rotating != !self.rotation_keys.is_empty() {
            return Err("key rotation takes both crypto-period-duration and encryption-keys");
        }
        if rotating {
            return Ok(self.rotation_keys.clone());
        }
        Ok(self.element_key.key_with_id()?.into_iter().collect())
    }

    // the input's own key, else the element's, None when the key comes from rotation or a key server
    fn track_key(
        &self,
        input: usize,
        encryptor: &CencEncryptor,
    ) -> Result<Option<KeyWithId>, &'static str> {
        if encryptor.rotates_keys() {
            return Ok(None);
        }
        #[cfg(feature = "speke")]
        if !self.key_server.url.is_empty() {
            return Ok(None);
        }
        let own = self.track_keys[input].key_with_id()?;
        own.or(encryptor.keys.first().copied())
            .map(Some)
            .ok_or("the track has no key: set encryption-kid and encryption-key, or its sinkN pair")
    }
}

fn decode_time_ns(timing: &FrameTiming) -> u64 {
    // `ctts` version 0 cannot say a DTS past the PTS, so such a sample decodes when it presents
    timing
        .dts()
        .filter(|&dts_ns| dts_ns <= timing.pts_ns)
        .unwrap_or(timing.pts_ns)
}

#[derive(Debug, Clone, Copy)]
struct LastDuration {
    dts_ns: u64,
    ticks: u32,
    is_estimate: bool,
}

#[derive(Debug)]
struct LeadingMoov {
    offset: u64,
    metadata: MoovMetadata,
    media_starts: Vec<u64>,
}

impl LeadingMoov {
    fn build(
        &self,
        inits: &[Option<TrackInit>],
        segment_duration: impl Fn(usize) -> u64,
    ) -> Vec<u8> {
        let edits: Vec<TrackEdit> = self
            .media_starts
            .iter()
            .enumerate()
            .map(|(input, &media_time)| TrackEdit {
                // a fragmented track's first tfdt has its delay
                delay: 0,
                media_time,
                segment_duration: segment_duration(input),
            })
            .collect();
        av_moov(inits, None, &self.metadata, &edits)
    }
}

/// One buffered sample of the progressive (moov-at-end) layout: its `mdat`
/// bytes plus everything the sample tables need. Times are in the track's own
/// media timescale.
#[derive(Debug, Clone)]
struct ProgSample {
    input: usize,
    bytes: Vec<u8>,
    duration: u32,
    is_sync: bool,
    dts: u64,
    /// `pts - dts`, converted from the nanosecond difference rather than from
    /// two independently rounded tick values, so a constant reorder delay stays
    /// constant instead of dithering by a tick.
    composition_offset: u32,
    sample_description_index: u32,
    encryption: Option<SampleEncryption>,
}

/// One buffered sample of an in-progress fragment (batched mode).
#[derive(Debug, Clone)]
pub(crate) struct PendingSample {
    pub(crate) bytes: Vec<u8>,
    /// Sample duration in the track's timescale.
    pub(crate) duration: u32,
    pub(crate) is_sync: bool,
    /// `pts - dts` in the track's timescale (0 without reordering).
    pub(crate) composition_offset: u32,
    pub(crate) encryption: Option<SampleEncryption>,
}

impl PendingSample {
    pub(crate) fn as_fragment_sample(&self) -> FragmentSample<'_> {
        FragmentSample {
            bytes: &self.bytes,
            duration: self.duration,
            is_sync: self.is_sync,
            composition_offset: self.composition_offset,
            encryption: self.encryption.as_ref(),
        }
    }
}

/// One sample as a `moof`+`mdat` fragment writes it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FragmentSample<'a> {
    pub(crate) bytes: &'a [u8],
    /// Sample duration in the track's timescale.
    pub(crate) duration: u32,
    pub(crate) is_sync: bool,
    /// `pts - dts` in the track's timescale, written to the `trun` when any
    /// sample of the fragment has one (B-frame reorder).
    pub(crate) composition_offset: u32,
    pub(crate) encryption: Option<&'a SampleEncryption>,
}

/// One finished sample on its way into the file: its bytes and the timing the
/// sample tables (or the fragment's `trun`) record for it. `duration` is in the
/// track's media timescale.
#[derive(Debug, Clone)]
struct TimedSample {
    bytes: Vec<u8>,
    is_sync: bool,
    pts_ns: u64,
    dts_ns: u64,
    duration: u32,
}

/// A track's in-progress `moof`+`mdat` fragment: the samples buffered so far, the
/// decode time at the fragment's first sample (its `tfdt`), and the accumulated
/// media duration (track timescale) used to decide when the target is reached.
/// With chunking on the buffered samples and the `tfdt` are the open
/// chunk's, while `accum_ticks` still measures the whole fragment.
#[derive(Debug, Clone, Default)]
struct PendingFragment {
    samples: Vec<PendingSample>,
    base_decode_time: u64,
    /// PTS (ns) of the fragment's first sample, carried on the emitted byte frame.
    base_pts_ns: u64,
    accum_ticks: u64,
    /// Media duration of the open chunk only (track timescale).
    chunk_ticks: u64,
    /// Whether a chunk of this fragment has already been emitted, i.e. its `styp`
    /// and `prft` are written and the next chunk continues it.
    started: bool,
    /// Producer wall clock (NTP) sampled at the fragment's first sample, written
    /// in its `prft`.
    ntp: u64,
    // the encryption key of the fragment, an index into the encryptor's keys
    #[cfg(feature = "mp4-cenc")]
    key_index: usize,
}

pub(crate) fn frame_period_ns(framerate: &Rate) -> u64 {
    match framerate {
        Rate::Fixed(q16) => framerate_q16_period_ns(*q16).unwrap_or(DEFAULT_VIDEO_DURATION_NS),
        _ => DEFAULT_VIDEO_DURATION_NS,
    }
}

impl Mp4MuxN {
    pub fn new(inputs: usize) -> Self {
        assert!(inputs > 0, "Mp4MuxN needs at least one input");
        Self {
            inputs,
            kinds: alloc::vec![None; inputs],
            inits: alloc::vec![None; inputs],
            geometry: alloc::vec![VideoGeometry::default(); inputs],
            colorimetry: alloc::vec![Colorimetry::UNKNOWN; inputs],
            #[cfg(feature = "speke")]
            framerates_q16: alloc::vec![None; inputs],
            clean_apertures: if cfg!(feature = "metadata") {
                alloc::vec![None; inputs]
            } else {
                Vec::new()
            },
            agg: InputAggregator::new(inputs),
            deadline: LiveMuxDeadline::default(),
            decode_time: alloc::vec![0; inputs],
            presentation_end: alloc::vec![0; inputs],
            prev_dts_ns: alloc::vec![None; inputs],
            prev_end_ticks: alloc::vec![None; inputs],
            last_durations: alloc::vec![None; inputs],
            media_zero_ns: alloc::vec![0; inputs],
            priming: InputPriming::new(inputs),
            opening_frames: alloc::vec![OpeningFrames::default(); inputs],
            composition_delays: None,
            cdp_seq: alloc::vec![0; inputs],
            text_end_ns: alloc::vec![0; inputs],
            shared_lateness_ns: None,
            track_delay_ns: alloc::vec![None; inputs],
            header_written: false,
            sequence: 0,
            emitted: 0,
            fragment_duration_ms: 0,
            pending: alloc::vec![PendingFragment::default(); inputs],
            three_gpp: false,
            fragmented: true,
            faststart: false,
            cmaf: false,
            chunk_duration_ms: 0,
            write_prft: false,
            samples: Vec::new(),
            tags: TagsProperty::default(),
            track_tags: alloc::vec![TagList::new(); inputs],
            stream_tags: MuxerTags::new(inputs),
            chapters: Vec::new(),
            dolby_vision: DolbyVisionSignalling::default(),
            sample_entry_changes: ConfigChanges::new(inputs),
            later_sample_entries: alloc::vec![Vec::new(); inputs],
            motion_constrained_tiles: MotionConstrainedTiles::default(),
            leading_moov: None,
            image_sequence: false,
            primary_picture: None,
            #[cfg(feature = "mp4-cenc")]
            encryption_settings: EncryptionSettings {
                track_keys: alloc::vec![KeySetting::default(); inputs],
                ..EncryptionSettings::default()
            },
            #[cfg(feature = "mp4-cenc")]
            encryptor: None,
            #[cfg(feature = "mp4-cenc")]
            protected_tracks: (0..inputs).map(|_| None).collect(),
            #[cfg(feature = "speke")]
            key_fetcher: None,
        }
    }

    pub fn three_gpp(inputs: usize) -> Self {
        Self {
            three_gpp: true,
            fragmented: false,
            ..Self::new(inputs)
        }
    }

    /// Attach whole-file metadata, written as the `moov`'s own
    /// `udta/meta/ilst`.
    pub fn with_tags(mut self, tags: TagList) -> Self {
        self.tags.set_list(tags);
        self
    }

    /// Attach metadata scoped to one input pad's track, written as that `trak`'s
    /// own `udta/meta/ilst`, which ffmpeg and the g2g demuxer report on the
    /// elementary stream rather than the file. Out-of-range inputs are ignored.
    ///
    /// A tag every input carries identically moves up to the file level instead
    /// (`g2g_core::split_tags`), and a tag also set by [`with_tags`](Self::with_tags)
    /// is not repeated per track unless the value differs, in which case the
    /// track's value stands for that track.
    pub fn with_track_tags(mut self, input: usize, tags: TagList) -> Self {
        if input < self.inputs {
            self.track_tags[input] = tags;
        }
        self
    }

    /// Attach the table of contents, written as the `moov`'s
    /// `udta/chpl` Nero chapter list. Chapter times are stream-time
    /// nanoseconds. Builder only: a launch line has no syntax for a chapter
    /// list.
    pub fn with_chapters(mut self, chapters: Vec<Chapter>) -> Self {
        self.chapters = chapters;
        self
    }

    /// The metadata the `moov` writes, with tags split by the shared global /
    /// per-stream merge policy into the file's own list and one list per pad slot.
    fn moov_metadata(&self) -> Result<MoovMetadata, G2gError> {
        let (global, per_track) = self.stream_tags.split(self.tags.tags(), &self.track_tags);
        Ok(MoovMetadata {
            global,
            per_track,
            chapters: self.chapters.clone(),
            clean_apertures: self.clean_apertures.clone(),
            #[cfg(feature = "mp4-cenc")]
            protections: self
                .protected_tracks
                .iter()
                .map(|track| Some(self.encryptor.as_ref()?.track_defaults(track.as_ref()?)))
                .collect(),
            #[cfg(not(feature = "mp4-cenc"))]
            protections: Vec::new(),
            #[cfg(feature = "mp4-cenc")]
            pssh: self.movie_pssh(),
            #[cfg(not(feature = "mp4-cenc"))]
            pssh: None,
            tile_base: self.has_tiles().then(|| self.tile_base().ok()).flatten(),
            image_sequence: self.image_sequence,
            dolby_vision_base: self.dolby_vision_base()?,
        })
    }

    // CMAF (ISO/IEC 23000-19) allows WebVTT and IMSC1 text tracks, not tx3g
    fn text_sample_entry(&self, format: TextFormat) -> TextSampleEntry {
        match (format, self.cmaf) {
            (TextFormat::Ttml, _) => TextSampleEntry::Stpp,
            (_, true) => TextSampleEntry::WebVtt,
            (_, false) => TextSampleEntry::Tx3g,
        }
    }

    #[cfg(feature = "mp4-cenc")]
    fn configure_encryption(
        &mut self,
        input: usize,
        kind: PadKind,
        caps: &Caps,
    ) -> Result<(), G2gError> {
        let Some(scheme) = self.encryption_settings.scheme else {
            return Ok(());
        };
        let refuse = |reason| refused_input_because(short_type_name::<Self>(), caps, reason);
        if !self.fragmented && self.encryption_settings.crypto_period_ms > 0 {
            return Err(refuse("key rotation writes the fragmented layout only"));
        }
        let rule = match kind {
            PadKind::Video {
                codec: VideoCodec::H264,
                ..
            } => SubsampleRule::Nal(SliceParameterSets::H264 {
                sps: Vec::new(),
                pps: Vec::new(),
            }),
            PadKind::Video {
                codec: VideoCodec::H265,
                ..
            } => SubsampleRule::Nal(SliceParameterSets::H265(Default::default())),
            PadKind::Video {
                codec: VideoCodec::Av1,
                ..
            } => SubsampleRule::Av1(Box::default()),
            PadKind::Video {
                codec: VideoCodec::Vp8,
                ..
            } => SubsampleRule::Vp8,
            PadKind::Video {
                codec: VideoCodec::Vp9,
                ..
            } => SubsampleRule::Vp9(Default::default()),
            PadKind::Audio {
                format: AudioFormat::Aac | AudioFormat::Opus | AudioFormat::Ac3 | AudioFormat::Eac3,
                ..
            } => SubsampleRule::WholeSample,
            _ => return Err(refuse(
                "encryption covers H.264, H.265, AV1, VP8, VP9, AAC, Opus, AC-3 and E-AC-3 only",
            )),
        };
        let encryptor = match self.encryptor.take() {
            Some(encryptor) => encryptor,
            None => {
                let encryptor = self.encryption_settings.encryptor(scheme).map_err(refuse)?;
                #[cfg(feature = "speke")]
                if !self.encryption_settings.key_server.url.is_empty() {
                    let settings = &self.encryption_settings;
                    let fetcher = KeyFetcher::new(
                        &settings.key_server,
                        scheme.as_str(),
                        settings.crypto_period_ms,
                        encryptor.first_period(),
                    );
                    self.key_fetcher = Some(fetcher.map_err(refuse)?);
                }
                encryptor
            }
        };
        let encryptor = self.encryptor.insert(encryptor);
        let same_video_codec = matches!(
            (self.kinds[input], kind),
            (Some(PadKind::Video { codec: old, .. }), PadKind::Video { codec: new, .. }) if old == new
        );
        match &mut self.protected_tracks[input] {
            Some(_) if same_video_codec => {}
            Some(track) => track.rule = rule,
            None => {
                let key = self
                    .encryption_settings
                    .track_key(input, encryptor)
                    .map_err(refuse)?;
                self.protected_tracks[input] = Some(ProtectedTrack {
                    rule,
                    key,
                    key_in_period: None,
                });
            }
        }
        Ok(())
    }

    // a sinkN-encryption-kid or -key property, None for any other name
    #[cfg(feature = "mp4-cenc")]
    fn set_track_key(&mut self, name: &str, value: &PropValue) -> Option<Result<(), PropError>> {
        let (input, knob) = split_pad_name(name)?;
        let Some(setting) = self.encryption_settings.track_keys.get_mut(input) else {
            return Some(Err(PropError::Value));
        };
        Some(match knob {
            "encryption-kid" => {
                crate::textencoding::hex_bytes(value).map(|kid| setting.kid = Some(kid))
            }
            "encryption-key" => {
                crate::textencoding::hex_bytes(value).map(|key| setting.key = Some(key))
            }
            _ => Err(PropError::Unknown),
        })
    }

    // the moov's pssh: every track's key, the first crypto period's under rotation
    #[cfg(feature = "mp4-cenc")]
    fn movie_pssh(&self) -> Option<Vec<u8>> {
        let encryptor = self.encryptor.as_ref()?;
        let mut kids: Vec<[u8; 16]> = Vec::new();
        for track in self.protected_tracks.iter().flatten() {
            let shared = track.key_in_period.unwrap_or_default();
            let kid = track.key.unwrap_or_else(|| encryptor.keys[shared]).kid;
            if !kids.contains(&kid) {
                kids.push(kid);
            }
        }
        Some(encryptor.pssh(&kids))
    }

    /// Batch access units into fragments of at least `ms` milliseconds (`0` keeps
    /// one fragment per AU); see `fragment_duration_ms`.
    pub fn with_fragment_duration_ms(mut self, ms: u64) -> Self {
        self.fragment_duration_ms = ms;
        self
    }

    /// Split each fragment into CMAF chunks of at least `ms` milliseconds,
    /// each its own `moof`+`mdat` emitted the moment it fills, so a low-latency
    /// player receives part of a fragment before the fragment is complete. `0`
    /// (the default) writes one `moof`+`mdat` per fragment. Inert unless the
    /// muxer batches (`fragment-duration` set, or `cmaf`), since per-AU mode has
    /// no fragment to subdivide.
    pub fn with_chunk_duration_ms(mut self, ms: u64) -> Self {
        self.chunk_duration_ms = ms;
        self
    }

    /// Write a `prft` ahead of each fragment mapping the fragment's first
    /// decode time to the producer's wall clock (NTP), which is what lets a
    /// player measure its end-to-end latency against a chunked live stream. The
    /// box names the fragment's own track.
    pub fn with_prft(mut self, write_prft: bool) -> Self {
        self.write_prft = write_prft;
        self
    }

    /// Choose the output layout. `true` (the default) is the fragmented
    /// one: `ftyp`+`moov` up front, then a `moof`+`mdat` per fragment, which
    /// streams and survives truncation. `false` is the progressive one: `ftyp`,
    /// one `mdat` holding every sample, then a `moov` with real sample tables
    /// (`stts` / `stsz` / `stsc` / `stco` / `stss` / `ctts`) and real
    /// `mvhd`/`tkhd`/`mdhd` durations, which is what a reader needs to report an
    /// exact duration (`ffprobe` derives a fragmented file's from the sample
    /// durations it sums, so an edit list's trim never shows there).
    ///
    /// Progressive is a two-pass mode like `matroskamux`'s `seekable`: the
    /// `moov` cannot be written until every sample's size is known, so the whole
    /// file is held in memory and emitted at EOS. Memory grows with the
    /// recording; a live or long capture wants the fragmented default.
    pub fn with_fragmented(mut self, fragmented: bool) -> Self {
        self.fragmented = fragmented;
        self
    }

    /// Put the `moov` ahead of the media data, the `qtmux faststart`
    /// layout: a reader has the whole index before it has read a byte of `mdat`,
    /// so playback over a network starts without seeking to the end of the file.
    ///
    /// Only the progressive layout has anything to move: a fragmented file
    /// already writes its `moov` before the first fragment. It costs no extra
    /// buffering either, since progressive already holds the movie until EOS;
    /// the `moov` is simply written first, with the chunk offsets shifted by its
    /// own size.
    pub fn with_faststart(mut self, faststart: bool) -> Self {
        self.faststart = faststart;
        self
    }

    /// Write a CMAF (ISO/IEC 23000-19) track file: the `ftyp` carries the
    /// `cmfc` structural brand, each fragment opens a CMAF segment with its own
    /// `styp`, its `tfhd` states the sample description rather than inheriting it,
    /// and a fragment starts only at a sync sample, so `fragment-duration = 0`
    /// means one fragment per GOP rather than one per access unit.
    ///
    /// CMAF puts one media stream in a track file, so this muxer only accepts it
    /// with a single input pad, and only in the fragmented layout; either
    /// combination fails at `configure_pipeline` rather than writing a file that
    /// claims a conformance it does not have.
    pub fn with_cmaf(mut self, cmaf: bool) -> Self {
        self.cmaf = cmaf;
        self
    }

    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn output_caps_value() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        }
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
                    | VideoCodec::Mpeg4Part2
                    | VideoCodec::H265Tile),
                framerate,
                ..
            } => Some(PadKind::Video {
                codec: *c,
                frame_ns: frame_period_ns(framerate),
            }),
            Caps::Audio {
                format:
                    format @ (AudioFormat::Aac
                    | AudioFormat::Opus
                    | AudioFormat::Mp2
                    | AudioFormat::Mp3
                    | AudioFormat::Ac3
                    | AudioFormat::Eac3
                    | AudioFormat::Ac4
                    | AudioFormat::Alac
                    | AudioFormat::Flac
                    | AudioFormat::Tagged(AMR_NB_TAG | AMR_WB_TAG)),
                channels,
                sample_rate,
                ..
            } => Some(PadKind::Audio {
                format: *format,
                channels: *channels,
                rate: *sample_rate,
            }),
            // Only the packed `cc_data` layouts: the caption sample entries are
            // framed from the triples, so a pad already in the CDP / ST 334-1 /
            // bare-pair layout is declined rather than mis-framed (`ccconverter`
            // converts it).
            Caps::ClosedCaption {
                format: format @ (ClosedCaptionFormat::Cea608 | ClosedCaptionFormat::Cea708),
            } => Some(PadKind::ClosedCaption(*format)),
            // Only the elementary cue form and per-sample TTML documents: a `Text` pad of
            // another document format (`Srt` / `Ssa`) carries whole-file bytes, not timed cues.
            Caps::Text {
                format: format @ (TextFormat::Utf8 | TextFormat::Ttml),
            } => Some(PadKind::Text(*format)),
            caps => {
                uncv::sample_entry(caps)?;
                let Caps::RawVideo { framerate, .. } = uncv::original_caps(caps) else {
                    return None;
                };
                Some(PadKind::Uncompressed {
                    frame_ns: frame_period_ns(framerate),
                })
            }
        }
    }

    /// Adopt a concrete channel count / sample rate from a runtime
    /// `CapsChanged`, which is how a demuxer delivers them (its negotiation caps
    /// carry the `0/0` sentinel, so without this the audio `trak` would declare
    /// a zero `mdhd` timescale and no reader could time the track). Only fills
    /// in a field the pad does not have yet, and only while the `moov` is still
    /// unwritten; a mid-stream format change cannot be expressed in a `moov`
    /// already on the wire.
    fn refine_audio_caps(&mut self, input: usize, caps: &Caps) {
        let Some(PadKind::Audio {
            channels: new_channels,
            rate: new_rate,
            ..
        }) = Self::pad_kind_for(caps)
        else {
            return;
        };
        if self.header_written {
            return;
        }
        let fill = |channels: &mut u8, rate: &mut u32| {
            if *channels == 0 {
                *channels = new_channels;
            }
            if *rate == 0 {
                *rate = new_rate;
            }
        };
        if let Some(PadKind::Audio { channels, rate, .. }) = &mut self.kinds[input] {
            fill(channels, rate);
        }
    }

    /// Whether the pad carries Opus, whose in-band headers are dropped rather
    /// than muxed as samples.
    /// Per pad slot, where its presentation starts in its media timeline
    /// (timescale ticks), for the `elst`: an Opus track's pre-skip from its
    /// `OpusHead`, else how far the input's `Segment` starts past its first
    /// sample (the priming a demuxer read from its source's edit list).
    fn media_starts(&self) -> Vec<u64> {
        (0..self.inputs)
            .map(|input| {
                let Some(init) = self.inits[input].as_ref() else {
                    return 0;
                };
                if self.is_opus_pad(input) {
                    return u64::from(track_pre_skip(init));
                }
                let start_ns = self.priming.priming_ns(input) + self.composition_delay_ns(input);
                ns_to_ticks(start_ns, init.timescale())
            })
            .collect()
    }

    fn composition_delay_ns(&self, input: usize) -> u64 {
        self.composition_delays
            .as_ref()
            .map_or(0, |delays| delays[input].delay_ns)
    }

    fn shared_lateness_ns(&self) -> u64 {
        if self.cmaf {
            // the other tracks of a CMAF presentation come from other muxers
            return 0;
        }
        (0..self.inputs)
            .filter(|&input| !matches!(self.kinds[input], Some(PadKind::Text(_))))
            .filter_map(|input| self.priming.lateness_ns(input))
            .min()
            .unwrap_or(0)
    }

    fn start_track(&mut self, input: usize, first_dts_ns: u64) {
        let lateness_ns = self.shared_lateness_ns();
        let zero_ns = self
            .priming
            .media_zero_ns(input)
            .saturating_add(*self.shared_lateness_ns.get_or_insert(lateness_ns));
        if matches!(self.kinds[input], Some(PadKind::Text(_))) {
            // an empty sample fills the time ahead of the first cue
            self.text_end_ns[input] = zero_ns;
            self.track_delay_ns[input] = Some(0);
            return;
        }
        let delay_ns = first_dts_ns.saturating_sub(zero_ns);
        self.track_delay_ns[input] = Some(delay_ns);
        self.media_zero_ns[input] = zero_ns;
        self.decode_time[input] = ns_to_ticks(delay_ns, self.timescale(input));
    }

    // `None` while a reordered track's opening frames wait for the first decode time behind them
    fn settled_composition_delays(&self) -> Option<Vec<CompositionDelay>> {
        if !self.fragmented {
            // the progressive layout sorts out decode times with the whole track in hand
            return Some(alloc::vec![CompositionDelay::default(); self.inputs]);
        }
        (0..self.inputs)
            .map(|input| {
                let opening = &self.opening_frames[input];
                match self.stream_reorder(input) {
                    None => Some(CompositionDelay::default()),
                    Some(reorder)
                        if opening.may_still_be_timed(reorder) && !self.agg.is_ended(input) =>
                    {
                        None
                    }
                    Some(reorder) => Some(opening.composition_delay(reorder)),
                }
            })
            .collect()
    }

    fn stream_reorder(&self, input: usize) -> Option<StreamReorder> {
        let parameter_set_input = match self.kinds[input] {
            Some(PadKind::Video {
                codec: VideoCodec::H265Tile,
                ..
            }) => self.tile_base().ok()?,
            _ => input,
        };
        let Some(TrackInit::Video {
            codec, param_sets, ..
        }) = &self.inits[parameter_set_input]
        else {
            return None;
        };
        let parameter_sets: Vec<&[u8]> = param_sets.iter().map(Vec::as_slice).collect();
        StreamReorder::of(*codec, &parameter_sets)
    }

    fn is_opus_pad(&self, input: usize) -> bool {
        matches!(
            self.kinds[input],
            Some(PadKind::Audio {
                format: AudioFormat::Opus,
                ..
            })
        )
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
            Some(PadKind::Video { codec, .. }) => video_header_config(codec),
            Some(PadKind::Audio { format, .. }) => audio_header_config(format),
            _ => CODEC_CONFIG,
        }
    }

    // the H.265 input an enhancement layer input completes, `None` when no input is one
    fn dolby_vision_base(&self) -> Result<Option<DolbyVisionBase>, G2gError> {
        let mut layers = (0..self.inputs).filter(|&input| {
            self.inits[input]
                .as_ref()
                .and_then(TrackInit::dolby_vision)
                .is_some_and(DolbyVisionConfig::is_enhancement_track)
        });
        let Some(enhancement_input) = layers.next() else {
            return Ok(None);
        };
        let mut bases = (0..self.inputs).filter_map(|input| {
            match (self.kinds[input], self.inits[input].as_ref()?) {
                (
                    Some(PadKind::Video { frame_ns, .. }),
                    TrackInit::Video {
                        codec: VideoCodec::H265,
                        geometry,
                        dolby_vision: None,
                        ..
                    },
                ) => Some(DolbyVisionBase {
                    enhancement_input,
                    input,
                    geometry: *geometry,
                    frame_ns,
                }),
                _ => None,
            }
        });
        match (layers.next(), bases.next(), bases.next()) {
            (None, Some(base), None) => Ok(Some(base)),
            _ => {
                g2g_error!(
                    Target::category(short_type_name::<Self>()),
                    "{ENHANCEMENT_LAYER_NEEDS_A_BASE}"
                );
                Err(G2gError::CapsMismatch)
            }
        }
    }

    fn has_tiles(&self) -> bool {
        self.kinds.iter().any(|kind| {
            matches!(
                kind,
                Some(PadKind::Video {
                    codec: VideoCodec::H265Tile,
                    ..
                })
            )
        })
    }

    // the one H.265 input beside the tile inputs, which the tiles decode against
    fn tile_base(&self) -> Result<usize, G2gError> {
        let mut bases = (0..self.inputs).filter(|&input| {
            matches!(
                self.kinds[input],
                Some(PadKind::Video {
                    codec: VideoCodec::H265,
                    ..
                })
            )
        });
        match (bases.next(), bases.next()) {
            (Some(base), None) => Ok(base),
            _ => {
                g2g_error!(
                    Target::category(short_type_name::<Self>()),
                    "H.265 tiles need exactly one H.265 tile base input"
                );
                Err(G2gError::CapsMismatch)
            }
        }
    }

    fn parse_init(&self, input: usize, au: &[u8]) -> Result<Option<TrackInit>, G2gError> {
        match self.kinds[input] {
            Some(PadKind::Video { codec, frame_ns }) => {
                let geometry = self.geometry[input];
                let colorimetry = self.colorimetry[input];
                match codec {
                    // the parameter sets, sequence header or VOS/VO/VOL headers ride the keyframe
                    VideoCodec::H264
                    | VideoCodec::H265
                    | VideoCodec::H266
                    | VideoCodec::Av1
                    | VideoCodec::Mpeg4Part2 => {
                        if let Some(param_sets) = keyframe_codec_config(codec, au) {
                            return Ok(Some(TrackInit::Video {
                                codec,
                                geometry,
                                param_sets,
                                colorimetry,
                                dolby_vision: self
                                    .dolby_vision
                                    .stream_config(codec, au, &geometry, frame_ns),
                            }));
                        }
                    }
                    VideoCodec::H265Tile => {
                        let base = self.tile_base()?;
                        let Some(TrackInit::Video { param_sets, .. }) = &self.inits[base] else {
                            return Ok(None);
                        };
                        let region = tile_region_entry(
                            param_sets,
                            &self.motion_constrained_tiles,
                            au,
                        )
                        .ok_or_else(|| {
                            g2g_error!(
                                Target::category(short_type_name::<Self>()),
                                "tile on input {input} has no slice that the tile base's parameter sets place"
                            );
                            G2gError::CapsMismatch
                        })?;
                        return Ok(Some(TrackInit::H265Tile { geometry, region }));
                    }
                    VideoCodec::Av2 => {
                        if let Some(config) = DecoderConfig::from_keyframe(au) {
                            let boxes = av2_config_boxes(&config, colorimetry);
                            return Ok(Some(TrackInit::Video {
                                codec,
                                geometry,
                                param_sets: alloc::vec![boxes],
                                colorimetry,
                                dolby_vision: None,
                            }));
                        }
                    }
                    // VP9's vpcC describes the keyframe's colour config, so wait for one
                    VideoCodec::Vp9 => {
                        if let Some(color) = crate::vp9parse::keyframe_color_config(au) {
                            let record =
                                vpcc_record_in_colour(vp9_vpcc_record(color)?, colorimetry);
                            return Ok(Some(TrackInit::Video {
                                codec,
                                geometry,
                                param_sets: alloc::vec![record.to_vec()],
                                colorimetry,
                                dolby_vision: None,
                            }));
                        }
                    }
                    // VP8 describes no colour in its frames, so its vpcC takes the caps' own
                    VideoCodec::Vp8 => {
                        let record = vpcc_record_in_colour(VP8_VPCC_RECORD, colorimetry);
                        return Ok(Some(TrackInit::Video {
                            codec,
                            geometry,
                            param_sets: alloc::vec![record.to_vec()],
                            colorimetry,
                            dolby_vision: None,
                        }));
                    }
                    _ => {
                        return Ok(Some(TrackInit::Video {
                            codec,
                            geometry,
                            param_sets: Vec::new(),
                            colorimetry,
                            dolby_vision: None,
                        }));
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
                    return Ok(
                        aac_track_init(short_type_name::<Self>(), channels, rate, au)?
                            .map(TrackInit::Audio),
                    );
                }
                // An Opus stream leads with its `OpusHead` when it came from a
                // container (M791), and the `dOps` is built from it; a freshly
                // encoded one has none, so the track is ready at the first packet
                // and the `dOps` falls back to the caps + libopus' lookahead.
                AudioFormat::Opus => {
                    return Ok(
                        opus_track_init(short_type_name::<Self>(), channels, rate, au)?
                            .map(TrackInit::Audio),
                    );
                }
                // the `alac` atom leading the stream is the sample entry's child box verbatim
                AudioFormat::Alac => {
                    if !is_audio_config_packet(format, au) {
                        return Ok(None);
                    }
                    let alac = crate::alac::alac_config(au)?;
                    return Ok(Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params: AudioTrackParams {
                            channels: alac.channels,
                            sample_rate: alac.sample_rate,
                        },
                        config: au.to_vec(),
                    })));
                }
                AudioFormat::Flac => {
                    let Some(info) = parse_streaminfo(au) else {
                        return Ok(None);
                    };
                    // comments and pictures reach the muxer as tags, and ffmpeg writes STREAMINFO alone too
                    let config = streaminfo_body(au)
                        .and_then(native_header_from_streaminfo)
                        .expect("its STREAMINFO was just read");
                    return Ok(Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params: AudioTrackParams {
                            channels: info.channels,
                            sample_rate: info.sample_rate,
                        },
                        config,
                    })));
                }
                AudioFormat::Ac4 => {
                    let Some(config) = ac4_specific_box(au) else {
                        return Ok(None);
                    };
                    let track =
                        Ac4TrackConfig::from_specific_box(&config).expect("it was just written");
                    return Ok(Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params: AudioTrackParams {
                            channels: track.channels.unwrap_or(channels),
                            sample_rate: track.sample_rate,
                        },
                        config,
                    })));
                }
                // MP2 and MP3 frames describe themselves, and an AC-3 or E-AC-3 frame's headers fill the `dac3` or `dec3`
                _ => {
                    let config = match format {
                        AudioFormat::Ac3 => match crate::audioframe::ac3_specific_box(au) {
                            Some(record) => record,
                            None => return Ok(None),
                        },
                        AudioFormat::Eac3 => match crate::audioframe::eac3_specific_box(au) {
                            Some(record) => record,
                            None => return Ok(None),
                        },
                        AudioFormat::Tagged(tag) => amr_specific_box(tag, au),
                        _ => Vec::new(),
                    };
                    let params =
                        audio_track_params(short_type_name::<Self>(), format, channels, rate, &[])?;
                    return Ok(Some(TrackInit::Audio(AudioTrackInit {
                        format,
                        params,
                        config,
                    })));
                }
            },
            // A caption track needs no out-of-band config: it is ready at its
            // first sample.
            Some(PadKind::ClosedCaption(format)) => {
                return Ok(Some(TrackInit::ClosedCaption { format }));
            }
            // A text or uncompressed track's init was fixed at configure, nothing rides the samples.
            Some(PadKind::Text(_)) | Some(PadKind::Uncompressed { .. }) | None => {}
        }
        Ok(None)
    }

    fn capture_init(&mut self, input: usize, au: &[u8]) -> Result<(), G2gError> {
        // AV2 samples have no sequence header, so a new one always starts a sample entry
        let is_av2 = matches!(
            self.kinds[input],
            Some(PadKind::Video {
                codec: VideoCodec::Av2,
                ..
            })
        );
        let awaiting = is_av2 || self.sample_entry_changes.is_awaiting_config(input);
        if self.inits[input].is_some() && !awaiting {
            return Ok(());
        }
        let Some(init) = self.parse_init(input, au)? else {
            return Ok(());
        };
        if self.has_tiles() && self.tile_base() == Ok(input) {
            self.motion_constrained_tiles = MotionConstrainedTiles::of_access_unit(au);
        }
        let current = self.later_sample_entries[input]
            .last()
            .or(self.inits[input].as_ref());
        match current {
            None => self.inits[input] = Some(init),
            Some(current) => self.sample_entry_changes.offer(input, current, init),
        }
        Ok(())
    }

    /// The mdat sample bytes for a track: AVCC length-prefixed NALUs for video,
    /// the raw AAC for audio, and the caption atoms (`cdat` / `cdt2` for
    /// 608, `ccdp` for 708) for a raw-caption track. Also returns whether it is a
    /// sync sample.
    fn sample_for(&mut self, input: usize, au: &[u8]) -> Result<(Vec<u8>, bool), G2gError> {
        // Audio access units are always sync samples, AC-4's aside. AAC strips
        // its ADTS header; Opus packets are stored raw.
        if let Some(config) = self.aac_config(input) {
            return Ok((muxer_access_unit(config, au).to_vec(), true));
        }
        Ok(match self.kinds[input] {
            Some(PadKind::Audio {
                format: AudioFormat::Ac4,
                ..
            }) => {
                let Some(header) = Ac4Header::parse(au).filter(|h| h.coded_bytes() == au.len())
                else {
                    g2g_error!(
                        Target::category(short_type_name::<Self>()),
                        "input {input}: a buffer is not one AC-4 sync frame, which ac4parse makes them"
                    );
                    return Err(G2gError::CapsMismatch);
                };
                let raw_frame = header.raw_frame(au).expect("the frame fills the buffer");
                (raw_frame.to_vec(), header.is_keyframe())
            }
            Some(PadKind::Video { codec, .. }) => video_sample(codec, au),
            // A caption frame is a cc_data triple stream; re-frame it into the
            // sample atoms the QuickTime caption entry defines.
            Some(PadKind::ClosedCaption(format)) => {
                let seq = self.cdp_seq[input];
                self.cdp_seq[input] = seq.wrapping_add(1);
                (cc_sample(au, format, seq), true)
            }
            Some(PadKind::Text(format)) => (self.text_sample_entry(format).sample(au), true),
            _ => (au.to_vec(), true),
        })
    }

    async fn change_sample_entry(
        &mut self,
        input: usize,
        init: TrackInit,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if !self.fragmented {
            self.later_sample_entries[input].push(init);
            return Ok(());
        }
        // fragmented mp4 readers take every sample entry from the moov ahead of the fragments
        self.flush_all(out).await?;
        if let Some(previous) = &self.inits[input] {
            let decode_time_ns = ticks_to_ns(self.decode_time[input], previous.timescale());
            self.decode_time[input] = ns_to_ticks(decode_time_ns, init.timescale());
        }
        self.inits[input] = Some(init);
        self.header_written = false;
        Ok(())
    }

    /// Replace the last sample's duration with the time from it to the next
    /// sample, when it is an estimate or upstream's puts the next sample at another
    /// time than its own. A sample that already left in a fragment keeps its
    /// duration, and only the next fragment's decode time is corrected.
    fn measure_last_duration(&mut self, input: usize, next_dts_ns: u64) {
        let Some(last) = self.last_durations[input].take() else {
            return;
        };
        if next_dts_ns <= last.dts_ns {
            return;
        }
        let timescale = self.timescale(input);
        let decode_time = self.decode_time[input];
        let measured = if last.is_estimate {
            ns_to_ticks(next_dts_ns, timescale) - ns_to_ticks(last.dts_ns, timescale)
        } else {
            // Matroska and FLV timestamps are whole milliseconds, so frames that follow each other can be this far off
            const TIMESTAMP_GRAIN_NS: u64 = 1_000_000;
            let next_ticks = ns_to_ticks(
                next_dts_ns.saturating_sub(self.media_zero_ns[input]),
                timescale,
            );
            if decode_time.abs_diff(next_ticks) <= ns_to_ticks(TIMESTAMP_GRAIN_NS, timescale) {
                return;
            }
            let last_starts = decode_time - u64::from(last.ticks);
            next_ticks.saturating_sub(last_starts).max(1)
        };
        let corrected = |ticks: u64| ticks - u64::from(last.ticks) + measured;
        self.decode_time[input] = corrected(decode_time);
        let measured = measured as u32;
        if !self.fragmented {
            if let Some(last) = self.samples.iter_mut().rfind(|s| s.input == input) {
                last.duration = measured;
            }
            return;
        }
        let pend = &mut self.pending[input];
        if let Some(last) = pend.samples.last_mut() {
            last.duration = measured;
        }
        if pend.started || !pend.samples.is_empty() {
            pend.accum_ticks = corrected(pend.accum_ticks);
        }
    }

    // a text track shows one sample at a time, so the next cue ends the last one, as in ffmpeg
    fn cut_last_cue(&mut self, input: usize, end_ns: u64, next_pts_ns: u64) -> bool {
        let timescale = self.timescale(input);
        let cut_ticks =
            ns_to_ticks(end_ns, timescale).saturating_sub(ns_to_ticks(next_pts_ns, timescale));
        let last_duration = if self.fragmented {
            let samples = &mut self.pending[input].samples;
            samples.last_mut().map(|sample| &mut sample.duration)
        } else {
            let last = self.samples.iter_mut().rfind(|s| s.input == input);
            last.map(|sample| &mut sample.duration)
        };
        // a cue that has left, or that starts with the next one, stays whole
        let Some(duration) = last_duration.filter(|duration| u64::from(**duration) > cut_ticks)
        else {
            return false;
        };
        *duration -= cut_ticks as u32;
        self.decode_time[input] -= cut_ticks;
        if self.fragmented {
            let pend = &mut self.pending[input];
            pend.accum_ticks -= cut_ticks;
            pend.chunk_ticks -= cut_ticks;
            self.presentation_end[input] = self.decode_time[input];
        }
        true
    }

    fn timescale(&self, input: usize) -> u32 {
        self.inits[input]
            .as_ref()
            .map_or(VIDEO_TIMESCALE, TrackInit::timescale)
    }

    fn queue_frame(&mut self, input: usize, mut frame: Frame, now_ns: Option<u64>) {
        let timeline = self.priming.timeline(input);
        if timeline.is_ahead_of_later_segment(&frame.timing) {
            return;
        }
        timeline.move_to_first_segment(&mut frame.timing);
        timeline.hold_behind_earlier_segments(&mut frame.timing);
        self.deadline.note_arrival(input, &frame, now_ns);
        #[cfg(feature = "metadata")]
        if matches!(
            self.kinds[input],
            Some(PadKind::Video { .. } | PadKind::Uncompressed { .. })
        ) && !self.priming.has_frame(input)
        {
            self.clean_apertures[input] = frame.meta.get::<CropMeta>().map(|crop| crop.rectangle);
        }
        self.priming
            .note_frame(input, decode_time_ns(&frame.timing));
        self.opening_frames[input].note_frame(&frame.timing);
        self.sample_entry_changes.note_received(input);
        self.agg.push(input, frame);
    }

    /// Buffer one access unit for its track. In per-AU mode (`fragment-duration`
    /// = 0) it is flushed immediately as its own `moof`+`mdat` fragment; in
    /// batched mode it accumulates into the track's pending fragment, which is
    /// closed at the next sync sample once the target duration is reached.
    async fn emit_au(
        &mut self,
        input: usize,
        mut frame: Frame,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if let Some(delays) = &mut self.composition_delays {
            delays[input].apply(&mut frame.timing);
        }
        let pts_ns = frame.timing.pts_ns;
        let dts_ns = decode_time_ns(&frame.timing);
        if self.track_delay_ns[input].is_none() {
            self.start_track(input, dts_ns);
        }
        self.measure_last_duration(input, dts_ns);
        if let Some(init) = self
            .sample_entry_changes
            .take_starting_at_next_written(input)
        {
            self.change_sample_entry(input, init, out).await?;
        }
        let au = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        if self.image_sequence && self.primary_picture.is_none() {
            self.primary_picture = Some(au.to_vec());
        }
        let (sample, is_sync) = self.sample_for(input, au)?;
        // tile base samples hold no slice to read a sync point from
        let is_sync = if self.has_tiles() && self.tile_base() == Ok(input) {
            frame.timing.keyframe
        } else {
            is_sync
        };

        let timescale = self.timescale(input);
        // each packet of these codecs includes its length
        let packet_ns = match self.kinds[input] {
            Some(PadKind::Audio {
                format: AudioFormat::Opus,
                ..
            }) => Some(packet_duration_ns(au)),
            Some(PadKind::Audio {
                format: AudioFormat::Flac,
                ..
            }) => parse_frame_header(au)
                .map(|header| ticks_to_ns(header.block_size.into(), timescale)),
            _ => None,
        };
        let default_dur_ns = match self.kinds[input] {
            Some(PadKind::Audio {
                format: AudioFormat::Ac4,
                ..
            }) => match &self.inits[input] {
                Some(TrackInit::Audio(audio)) => audio.ac4_frame_time(),
                _ => None,
            }
            .map_or(0, |time| ticks_to_ns(time.ticks.into(), time.timescale)),
            Some(PadKind::Audio { rate, .. }) => 1024 * 1_000_000_000 / rate.max(1) as u64,
            Some(PadKind::Video { frame_ns, .. }) | Some(PadKind::Uncompressed { frame_ns }) => {
                frame_ns
            }
            _ => DEFAULT_VIDEO_DURATION_NS,
        };
        // The frame's own duration when upstream timed it (a demuxer knows the
        // container's end-of-stream trim, which no timestamp delta shows), else the
        // packet's, else the decode-time delta from the previous sample, which a
        // reordered stream's PTS deltas are not, else the codec's nominal frame
        // length. The last two are estimates until `measure_last_duration` has the
        // next sample.
        let known_ns = Some(frame.timing.duration_ns)
            .filter(|duration_ns| *duration_ns > 0)
            .or(packet_ns);
        let dur_ns = match (known_ns, self.prev_dts_ns[input]) {
            (Some(known_ns), _) => known_ns,
            (None, Some(prev)) if dts_ns > prev => dts_ns - prev,
            _ => default_dur_ns,
        };
        let dur_ns = dur_ns.saturating_sub(u64::from(frame.timing.end_discard_ns));
        self.prev_dts_ns[input] = Some(dts_ns);
        let is_estimate = known_ns.is_none();
        // text gaps are filled with empty samples, and a chunk leaves before its last duration is known
        let next_dts_replaces_it = if is_estimate {
            self.chunk_duration_ms == 0
        } else {
            // without decode times a reordered picture takes its presentation time
            !self.fragmented
                || frame.timing.dts().is_some()
                || !matches!(self.kinds[input], Some(PadKind::Video { .. }))
        } && !matches!(self.kinds[input], Some(PadKind::Text(_)));
        // The difference of the rounded end and start, not the rounded length:
        // a 1024-sample AAC frame is 21333333.33 ns, and converting each length
        // on its own loses a tick a frame that piles up as A/V drift.
        let end_ticks = ns_to_ticks(dts_ns.saturating_add(dur_ns), timescale);
        let dts_ticks = ns_to_ticks(dts_ns, timescale);
        // a duration cut to whole ns can end one tick before the next sample starts, a loss that also piles up
        let start_ticks = self.prev_end_ticks[input]
            .filter(|end| end.abs_diff(dts_ticks) <= 1)
            .unwrap_or(dts_ticks);
        self.prev_end_ticks[input] = (!is_estimate).then_some(end_ticks);
        let duration = end_ticks.saturating_sub(start_ticks) as u32;
        self.last_durations[input] = next_dts_replaces_it.then_some(LastDuration {
            dts_ns,
            ticks: duration,
            is_estimate,
        });

        // A text track has no per-sample timestamp on disk: a cue presents where
        // the durations before it end, so the run between two cues (and any before
        // the first) must be filled with an empty sample, or every cue after a gap
        // shows early. This is what "no subtitle on screen" is in a tx3g track, and
        // what ffmpeg writes. A wvtt track writes an empty vtte box there, an stpp
        // track a TTML document with no paragraph.
        if let Some(PadKind::Text(format)) = self.kinds[input] {
            let mut end_ns = self.text_end_ns[input];
            if pts_ns < end_ns && self.cut_last_cue(input, end_ns, pts_ns) {
                end_ns = pts_ns;
            }
            let gap = ns_to_ticks(pts_ns.saturating_sub(end_ns), timescale) as u32;
            if gap > 0 {
                let filler = TimedSample {
                    bytes: self.text_sample_entry(format).sample(&[]),
                    is_sync: true,
                    pts_ns: end_ns,
                    dts_ns: end_ns,
                    duration: gap,
                };
                self.push_sample(input, filler, timescale, out).await?;
            }
            self.text_end_ns[input] = pts_ns.max(end_ns).saturating_add(dur_ns);
        }

        let timed = TimedSample {
            bytes: sample,
            is_sync,
            pts_ns,
            dts_ns,
            duration,
        };
        self.push_sample(input, timed, timescale, out).await
    }

    /// Buffer one finished sample for its track: into the progressive file's
    /// sample list, or into the fragmented layout's pending fragment (flushed
    /// immediately in per-AU mode). Times are the sample's own, so a synthesised
    /// one (a text gap) goes in the same way a real access unit does.
    async fn push_sample(
        &mut self,
        input: usize,
        sample: TimedSample,
        timescale: u32,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        #[cfg_attr(not(feature = "mp4-cenc"), allow(unused_mut))]
        let TimedSample {
            bytes: mut sample,
            is_sync,
            pts_ns,
            dts_ns,
            duration,
        } = sample;
        // Progressive mode: hold every sample until EOS, where the `mdat` and the
        // sample tables are written together. A frame with no decode timestamp of
        // its own (or one past its PTS, which `ctts` version 0 cannot express)
        // decodes when it presents, the common no-reorder case.
        let decode_time = self.decode_time[input];
        self.decode_time[input] += u64::from(duration);
        if !self.fragmented {
            #[cfg(feature = "mp4-cenc")]
            let encryption = self
                .encrypt(input, &mut sample, decode_time, timescale)
                .await?;
            #[cfg(not(feature = "mp4-cenc"))]
            let encryption = None;
            self.samples.push(ProgSample {
                input,
                bytes: sample,
                duration,
                is_sync,
                dts: ns_to_ticks(dts_ns, timescale),
                composition_offset: ns_to_ticks(pts_ns - dts_ns, timescale) as u32,
                sample_description_index: self.later_sample_entries[input].len() as u32 + 1,
                encryption,
            });
            return Ok(());
        }

        // Batched mode closes the open fragment before starting a new one at a sync
        // sample once the target duration is reached, so every fragment begins on a
        // keyframe (audio access units but AC-4's are all sync, so they close on the target).
        // CMAF mode batches even with no target, because a fragment there may only
        // start at a sync sample.
        let target = self.frag_target_ticks(input, timescale);
        // With chunking on the buffered samples are only the open chunk, so a
        // fragment is open while any of its chunks has been emitted too.
        let open = self.pending[input].started || !self.pending[input].samples.is_empty();
        if (target > 0 || self.cmaf) && is_sync && open && self.pending[input].accum_ticks >= target
        {
            self.flush_track(input, out).await?;
            self.close_fragment(input);
        }

        let write_prft = self.write_prft;
        #[cfg(feature = "mp4-cenc")]
        let encryption = self
            .encrypt(input, &mut sample, decode_time, timescale)
            .await?;
        #[cfg(not(feature = "mp4-cenc"))]
        let encryption = None;
        let pend = &mut self.pending[input];
        if pend.samples.is_empty() {
            pend.base_decode_time = decode_time;
            pend.base_pts_ns = pts_ns;
            if !pend.started {
                // the producer's wall clock at the fragment's first sample is what
                // its prft maps to that sample's decode time.
                pend.ntp = if write_prft { rtcp::ntp_now() } else { 0 };
            }
        }
        let composition_offset = ns_to_ticks(pts_ns - dts_ns, timescale) as u32;
        pend.samples.push(PendingSample {
            bytes: sample,
            duration,
            is_sync,
            composition_offset,
            encryption,
        });
        self.presentation_end[input] = self.presentation_end[input]
            .max(decode_time + u64::from(composition_offset) + u64::from(duration));
        pend.accum_ticks += duration as u64;
        pend.chunk_ticks += duration as u64;

        // Per-AU mode (target 0): flush immediately, one fragment per access unit.
        if target == 0 && !self.cmaf {
            self.flush_track(input, out).await?;
            self.close_fragment(input);
            return Ok(());
        }
        // Close the chunk as soon as it reaches its target: the point of chunking
        // is that these bytes leave now rather than at the end of the fragment.
        let chunk_target = self.chunk_target_ticks(timescale);
        if chunk_target > 0 && self.pending[input].chunk_ticks >= chunk_target {
            self.flush_track(input, out).await?;
        }
        Ok(())
    }

    // the moov names every track's key, so each track gets one before the first sample is written
    #[cfg(feature = "speke")]
    fn assign_period_keys(&mut self) -> Result<(), G2gError> {
        for (input, track) in self.protected_tracks.iter_mut().enumerate() {
            let Some(track) = track.as_mut().filter(|track| track.key_in_period.is_none()) else {
                continue;
            };
            let Some(init) = &self.inits[input] else {
                continue;
            };
            let properties = match self.kinds[input] {
                Some(PadKind::Audio { channels, .. }) => TrackProperties::Audio {
                    channels: channels.into(),
                },
                _ => {
                    let geometry = self.geometry[input];
                    TrackProperties::Video {
                        pixels: u64::from(geometry.width) * u64::from(geometry.height),
                        framerate_q16: self.framerates_q16[input],
                        hdr: matches!(
                            init.transfer(self.colorimetry[input]),
                            TransferCharacteristics::Pq | TransferCharacteristics::Hlg
                        ),
                    }
                }
            };
            let key_server = &self.encryption_settings.key_server;
            track.key_in_period = Some(key_server.key_of_track(properties).map_err(|reason| {
                g2g_core::g2g_error!(
                    g2g_core::log::Target::category(short_type_name::<Self>()),
                    "input {input}, {properties:?}: {reason}"
                );
                G2gError::CapsMismatch
            })?);
        }
        Ok(())
    }

    // a fragment keeps the key of the crypto period it opens in
    #[cfg(feature = "mp4-cenc")]
    async fn encrypt(
        &mut self,
        input: usize,
        sample: &mut [u8],
        decode_time: u64,
        timescale: u32,
    ) -> Result<Option<SampleEncryption>, G2gError> {
        let opens_fragment = self.pending[input].samples.is_empty() && !self.pending[input].started;
        let decode_ms = decode_time.saturating_mul(1000) / u64::from(timescale);
        #[cfg(feature = "speke")]
        self.assign_period_keys()?;
        #[cfg(feature = "speke")]
        if let (true, Some(fetcher), Some(encryptor)) =
            (opens_fragment, &mut self.key_fetcher, &mut self.encryptor)
        {
            while encryptor.first_key_index_at(decode_ms).is_none() {
                for fetched in fetcher.next_keys().await? {
                    encryptor.keys.push(fetched.key);
                    encryptor.key_server_pssh.push(fetched.pssh);
                }
            }
        }
        let (Some(encryptor), Some(track)) =
            (&mut self.encryptor, &mut self.protected_tracks[input])
        else {
            return Ok(None);
        };
        let pend = &mut self.pending[input];
        if opens_fragment && track.key.is_none() {
            let first_key = encryptor.first_key_index_at(decode_ms).ok_or_else(|| {
                g2g_core::g2g_error!(
                    g2g_core::log::Target::category(short_type_name::<Self>()),
                    "encryption-keys has no key for the crypto period at {decode_ms} ms"
                );
                G2gError::CapsMismatch
            })?;
            pend.key_index = first_key + track.key_in_period.unwrap_or_default();
        }
        encryptor.encrypt(track, sample, pend.key_index).map(Some)
    }

    /// The fragment-duration target in a track's timescale (`0` = per-AU mode).
    fn frag_target_ticks(&self, _input: usize, timescale: u32) -> u64 {
        if self.fragment_duration_ms == 0 {
            return 0;
        }
        ns_to_ticks(
            self.fragment_duration_ms.saturating_mul(1_000_000),
            timescale,
        )
    }

    /// The chunk-duration target in a track's timescale (`0` = no chunking).
    fn chunk_target_ticks(&self, timescale: u32) -> u64 {
        if self.chunk_duration_ms == 0 {
            return 0;
        }
        ns_to_ticks(self.chunk_duration_ms.saturating_mul(1_000_000), timescale)
    }

    /// End the open fragment on a track: the next chunk written there opens a new
    /// one, with its own `styp` and `prft`.
    fn close_fragment(&mut self, input: usize) {
        let pend = &mut self.pending[input];
        pend.accum_ticks = 0;
        pend.started = false;
    }

    fn fragmented_header(&mut self) -> Result<Vec<u8>, G2gError> {
        let mut bytes = self.file_type();
        let moov = LeadingMoov {
            offset: bytes.len() as u64,
            metadata: self.moov_metadata()?,
            media_starts: self.media_starts(),
        };
        bytes.extend_from_slice(&moov.build(&self.inits, |_| 0));
        // fragments follow the first moov, so the offset of any later one is not known here
        self.leading_moov = (self.sequence == 0).then_some(moov);
        self.header_written = true;
        Ok(bytes)
    }

    fn has_only_text_tracks(&self) -> bool {
        self.kinds
            .iter()
            .all(|kind| matches!(kind, Some(PadKind::Text(_))))
    }

    /// Write a track's buffered samples as one `moof`+`mdat` (a multi-sample
    /// `trun`), prepending the `ftyp`+`moov` init segment on the first fragment.
    /// That is the whole fragment unless chunking is on, in which case it is the
    /// open chunk and only the one that opens a fragment carries its `styp` and
    /// `prft`. A no-op when the track has no buffered samples.
    async fn flush_track(
        &mut self,
        input: usize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.pending[input].samples.is_empty() {
            return Ok(());
        }
        let samples = core::mem::take(&mut self.pending[input].samples);
        let pend = &mut self.pending[input];
        let (base_decode_time, base_pts_ns, opens_fragment, ntp) = (
            pend.base_decode_time,
            pend.base_pts_ns,
            !pend.started,
            pend.ntp,
        );
        #[cfg(feature = "mp4-cenc")]
        let key_index = pend.key_index;
        pend.chunk_ticks = 0;
        pend.started = true;

        // track_ID is the 1-based pad index; PTS of the first buffered sample.
        let track_id = (input + 1) as u32;
        let mut bytes = Vec::new();
        if !self.header_written {
            bytes = self.fragmented_header()?;
        }
        if opens_fragment {
            if self.cmaf {
                // this fragment is a CMAF segment, of chunks when chunking is on
                bytes.extend_from_slice(&styp_cmaf(self.chunk_duration_ms > 0));
            }
            if self.write_prft {
                bytes.extend_from_slice(&prft(track_id, ntp, base_decode_time));
            }
        }

        self.sequence += 1;
        let fragment_samples: Vec<FragmentSample<'_>> = samples
            .iter()
            .map(PendingSample::as_fragment_sample)
            .collect();
        #[cfg(feature = "mp4-cenc")]
        let key_group = self
            .encryptor
            .as_ref()
            .filter(|encryptor| encryptor.rotates_keys())
            .zip(self.protected_tracks[input].as_ref())
            .map(|(encryptor, track)| FragmentKeyGroup {
                seig_entry: encryptor.seig_entry(track, key_index),
                pssh: encryptor.pssh(&[encryptor.keys[key_index].kid]),
            });
        #[cfg(not(feature = "mp4-cenc"))]
        let key_group = None;
        av_fragment(
            &mut bytes,
            track_id,
            self.sequence,
            base_decode_time,
            self.cmaf,
            &fragment_samples,
            key_group.as_ref(),
        );

        push_muxed_bytes(
            out,
            bytes,
            FrameTiming {
                pts_ns: base_pts_ns - self.composition_delay_ns(input),
                ..FrameTiming::default()
            },
            &mut self.emitted,
        )
        .await?;
        Ok(())
    }

    async fn overwrite_moov_durations(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let Some(moov) = self.leading_moov.take() else {
            return Ok(());
        };
        if moov.media_starts.iter().all(|&media_time| media_time == 0) {
            return Ok(());
        }
        let bytes = moov.build(&self.inits, |input| {
            presentation_duration(
                self.presentation_end[input],
                moov.media_starts[input],
                self.timescale(input),
            )
        });
        push_muxed_overwrite(out, moov.offset, bytes, self.emitted).await
    }

    /// Flush every track's pending fragment (batched mode, at EOS), in track order.
    async fn flush_all(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        for input in 0..self.inputs {
            self.flush_track(input, out).await?;
            self.close_fragment(input);
        }
        Ok(())
    }

    fn file_type(&self) -> Vec<u8> {
        let generic_compression = self.inits.iter().flatten().any(
            |init| matches!(init, TrackInit::Uncompressed { entry, .. } if entry.is_compressed()),
        );
        let has_av2 = self.inits.iter().flatten().any(|init| {
            matches!(
                init,
                TrackInit::Video {
                    codec: VideoCodec::Av2,
                    ..
                }
            )
        });
        let text_entry = self.inits.iter().flatten().find_map(|init| match init {
            TrackInit::Text(entry) => Some(*entry),
            _ => None,
        });
        let mut track_brands: Vec<&[u8; 4]> = Vec::new();
        if self.cmaf {
            // cwvt and im1t: the CMAF WebVTT and IMSC1 text media profile brands
            match (has_av2, text_entry) {
                (true, _) => track_brands.push(b"av02"),
                (false, Some(TextSampleEntry::Stpp)) => track_brands.push(b"im1t"),
                (false, Some(_)) => track_brands.push(b"cwvt"),
                (false, None) => {}
            }
        } else {
            match (generic_compression, has_av2) {
                // gcmm marks ISO/IEC 23001-17 generically compressed samples, which GStreamer pairs with iso6
                (true, _) => track_brands.extend([b"gcmm", b"iso6"]),
                (false, true) => track_brands.push(b"av02"),
                (false, false) => {}
            }
        }
        for init in self.inits.iter().flatten() {
            for brand in init.dolby_vision_brands(self.cmaf) {
                if !track_brands.contains(&brand) {
                    track_brands.push(brand);
                }
            }
        }
        if self.three_gpp {
            return ftyp_3gpp(self.fragmented);
        }
        if self.cmaf {
            return ftyp_cmaf(&track_brands);
        }
        ftyp(&track_brands)
    }

    fn image_sequence_head(&self) -> Result<Vec<u8>, G2gError> {
        let Some(PadKind::Video { codec, .. }) = self.kinds[0] else {
            return Err(G2gError::NotConfigured);
        };
        // AVIF allows one sample description in an image sequence track
        if !self.later_sample_entries[0].is_empty() {
            g2g_error!(
                Target::category("mp4mux"),
                "an image sequence keeps one picture size and codec configuration"
            );
            return Err(G2gError::CapsMismatch);
        }
        let picture = self
            .primary_picture
            .as_deref()
            .ok_or(G2gError::NotConfigured)?;
        let geometry = self.geometry[0];
        let input = ImageInput {
            codec,
            width: geometry.width,
            height: geometry.height,
            colorimetry: self.colorimetry[0],
            pixel_aspect: geometry.pixel_aspect,
        };
        crate::heif::image_sequence_head(&input, picture)
    }

    // the presentation delay the rebuilt decode times add, 0 when the track's own decode times stand
    fn restore_decode_order(samples: &mut [ProgSample], input: usize) -> u64 {
        let track: Vec<usize> = (0..samples.len())
            .filter(|&i| samples[i].input == input)
            .collect();
        // frames arrive in decode order, and a reordered stream with no DTS took its PTS as decode times
        let decodes_backwards = track
            .windows(2)
            .any(|pair| samples[pair[1]].dts < samples[pair[0]].dts);
        if !decodes_backwards {
            return 0;
        }
        let presentation_times: Vec<u64> = track
            .iter()
            .map(|&i| samples[i].dts + u64::from(samples[i].composition_offset))
            .collect();
        let mut decode_times = presentation_times.clone();
        decode_times.sort_unstable();
        // ctts version 0 cannot present a frame before it decodes
        let delay = presentation_times
            .iter()
            .zip(&decode_times)
            .map(|(presentation, decode)| decode.saturating_sub(*presentation))
            .max()
            .unwrap_or(0);
        for (n, &i) in track.iter().enumerate() {
            let sample = &mut samples[i];
            sample.dts = decode_times[n];
            sample.composition_offset = (presentation_times[n] + delay - decode_times[n]) as u32;
            if let Some(next) = decode_times.get(n + 1) {
                sample.duration = (next - decode_times[n]) as u32;
            }
        }
        delay
    }

    /// Progressive mode's finalize: write `ftyp` + one `mdat` holding
    /// every buffered sample + a `moov` whose sample tables index them, and emit
    /// the whole file as one frame. With `faststart` the `moov` goes
    /// between the `ftyp` and the `mdat` instead. A no-op when nothing was
    /// buffered.
    async fn finish_progressive(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.samples.is_empty() {
            return Ok(());
        }
        let mut samples = core::mem::take(&mut self.samples);
        let mut media_times = self.media_starts();
        let mut track_delays_ns = Vec::with_capacity(self.inputs);
        for (input, media_time) in media_times.iter_mut().enumerate() {
            *media_time += Self::restore_decode_order(&mut samples, input);
            let track = || samples.iter().filter(|sample| sample.input == input);
            let first_decoded = track().map(|sample| sample.dts).min();
            let first_presented = track()
                .map(|sample| sample.dts + u64::from(sample.composition_offset))
                .min();
            let (Some(first_decoded), Some(first_presented)) = (first_decoded, first_presented)
            else {
                track_delays_ns.push(None);
                continue;
            };
            // ffmpeg skips the time between the start of an edit and its first frame
            let skipped = (first_presented - first_decoded).saturating_sub(*media_time);
            *media_time += skipped;
            let delay_ns = self.track_delay_ns[input].unwrap_or(0);
            track_delays_ns.push(Some(delay_ns + ticks_to_ns(skipped, self.timescale(input))));
        }
        let shared_delay_ns = track_delays_ns.iter().flatten().min().copied().unwrap_or(0);
        let head = if self.image_sequence {
            self.image_sequence_head()?
        } else {
            self.file_type()
        };

        // The mdat payload is the samples in the order they were released, so
        // each sample's offset inside the mdat is known once its header size is.
        let payload: usize = samples.iter().map(|s| s.bytes.len()).sum();
        // 32-bit box size unless the payload needs the 64-bit `largesize` form.
        let mdat_header = if payload.saturating_add(8) > u32::MAX as usize {
            16
        } else {
            8
        };
        let mut within = Vec::with_capacity(samples.len());
        let mut mdat_len = mdat_header as u64;
        for s in &samples {
            within.push(mdat_len);
            mdat_len = mdat_len.saturating_add(s.bytes.len() as u64);
        }

        let metadata = self.moov_metadata()?;
        let head_len = head.len() as u64;
        // The sample tables address the mdat by absolute file offset, so the
        // moov's contents depend on where the mdat lands. `force_co64` pins the
        // chunk-offset entry width, which is the only thing that can change the
        // moov's own size once the sample count is fixed.
        let moov_at = |mdat_start: u64, force_co64: bool| -> Vec<u8> {
            let offsets: Vec<u64> = within
                .iter()
                .map(|w| mdat_start.saturating_add(*w))
                .collect();
            let mut tables: Vec<Option<TrackTables>> = (0..self.inputs)
                .map(|input| {
                    self.inits[input].as_ref().map(|init| TrackTables {
                        later_sample_entries: self.later_sample_entries[input].clone(),
                        ..track_tables(
                            input,
                            init,
                            &samples,
                            &offsets,
                            force_co64,
                            media_times[input],
                        )
                    })
                })
                .collect();
            let edits: Vec<TrackEdit> = media_times
                .iter()
                .zip(&tables)
                .zip(&track_delays_ns)
                .map(|((&media_time, tables), delay_ns)| TrackEdit {
                    delay: ns_to_ticks(
                        delay_ns.map_or(0, |delay_ns| delay_ns - shared_delay_ns),
                        MOVIE_TIMESCALE,
                    ),
                    media_time,
                    segment_duration: tables.as_ref().map_or(0, |t| t.track_duration),
                })
                .collect();
            for (table, edit) in tables.iter_mut().zip(&edits) {
                if let Some(table) = table {
                    table.track_duration += edit.delay;
                }
            }
            let mut moov = av_moov(&self.inits, Some(&tables), &metadata, &edits);
            let moov_start = if self.faststart {
                head_len
            } else {
                mdat_start.saturating_add(mdat_len)
            };
            patch_stbl_aux_offsets(&mut moov, moov_start);
            moov
        };

        let (moov, mdat_start) = if self.faststart {
            // moov first: its size shifts the mdat, which changes the offsets the
            // moov itself stores. Pin the entry width from an upper bound on the
            // final offsets (the moov measured with the wider `co64` form is at
            // least as long as the real one), after which the moov built against
            // any mdat start has the size the real one will have.
            let widest = moov_at(0, true).len() as u64;
            let last_offset = head_len.saturating_add(widest).saturating_add(mdat_len);
            let force_co64 = last_offset > u64::from(u32::MAX);
            let moov_len = moov_at(0, force_co64).len() as u64;
            let start = head_len.saturating_add(moov_len);
            (moov_at(start, force_co64), start)
        } else {
            (moov_at(head_len, false), head_len)
        };

        let mut lead = Vec::with_capacity(head.len() + moov.len() + mdat_header);
        lead.extend_from_slice(&head);
        if self.faststart {
            lead.extend_from_slice(&moov);
        }
        debug_assert_eq!(
            lead.len() as u64,
            mdat_start,
            "the mdat lands where the sample tables address it"
        );
        if mdat_header == 16 {
            lead.extend_from_slice(&1u32.to_be_bytes()); // size 1: largesize follows
            lead.extend_from_slice(b"mdat");
            lead.extend_from_slice(&((payload + 16) as u64).to_be_bytes());
        } else {
            lead.extend_from_slice(&((payload + 8) as u32).to_be_bytes());
            lead.extend_from_slice(b"mdat");
        }
        // Each sample goes out as its own frame so the file is never held twice.
        push_muxed_bytes(out, lead, FrameTiming::default(), &mut self.emitted).await?;
        for sample in samples {
            push_muxed_bytes(out, sample.bytes, FrameTiming::default(), &mut self.emitted).await?;
        }
        if !self.faststart {
            push_muxed_bytes(out, moov, FrameTiming::default(), &mut self.emitted).await?;
        }
        Ok(())
    }
}

macro_rules! mp4mux_props {
    ([$($i:literal)*]) => {
        &[
            PropertySpec::new(
                "fragment-duration",
                PropKind::Uint,
                "target fragment duration, milliseconds (0 = one fragment per access unit)",
            )
            .with_default("0"),
            // `fragmented` has no GStreamer counterpart: `mp4mux` switches layout
            // with `fragment-duration = 0`, which g2g already spends on "one
            // fragment per access unit" (the streaming default). Reusing it would
            // flip the default output, so the layout gets its own boolean.
            PropertySpec::new(
                "fragmented",
                PropKind::Bool,
                "moof/mdat fragments (streamable); false buffers the file and writes one mdat + a moov with real sample tables at EOS",
            )
            .with_default("true"),
            PropertySpec::new(
                "faststart",
                PropKind::Bool,
                "write the moov ahead of the mdat (progressive layout; a fragmented file's moov already leads)",
            )
            .with_default("false"),
            PropertySpec::new(
                "cmaf",
                PropKind::Bool,
                "write a CMAF track file: cmfc brands, a styp per segment, and fragments starting only at a sync sample (one input pad, fragmented layout)",
            )
            .with_default("false"),
            PropertySpec::new(
                "chunk-duration",
                PropKind::Uint,
                "target CMAF chunk duration, milliseconds (0 = one moof+mdat per fragment); a chunk is emitted as soon as it fills",
            )
            .with_default("0"),
            PropertySpec::new(
                "write-prft",
                PropKind::Bool,
                "write a producer reference time box (prft) ahead of each fragment, mapping its decode time to the wall clock",
            )
            .with_default("false"),
            PropertySpec::new(
                "image-sequence",
                PropKind::Bool,
                "write a HEIF or AVIF image sequence: a pict track, the hevc or avis brands, and the first picture as the primary image item (one H.265 or AV1 input, progressive layout)",
            )
            .with_default("false"),
            #[cfg(feature = "mp4-cenc")]
            PropertySpec::new(
                "encryption-scheme",
                PropKind::Str,
                "Common Encryption scheme: none, cenc (AES-CTR) or cbcs (AES-CBC, 1:9 video pattern)",
            )
            .with_default("none"),
            #[cfg(feature = "mp4-cenc")]
            PropertySpec::new(
                "encryption-key",
                PropKind::Str,
                "16-byte content key, 32 hex digits",
            ),
            #[cfg(feature = "mp4-cenc")]
            PropertySpec::new(
                "encryption-kid",
                PropKind::Str,
                "16-byte key id, 32 hex digits",
            ),
            #[cfg(feature = "mp4-cenc")]
            PropertySpec::new(
                "encryption-iv",
                PropKind::Str,
                "cenc: first 8-byte per-sample IV (16 hex digits), cbcs: 16-byte constant IV (32 hex digits); unset draws a random one",
            ),
            #[cfg(feature = "mp4-cenc")]
            PropertySpec::new(
                "encryption-pssh",
                PropKind::Str,
                "base64 of one or more whole pssh boxes from DRM key servers (Widevine, PlayReady, ...), written after the common system pssh; with key rotation, version 1 boxes, each written with the keys its KID list names",
            ),
            #[cfg(feature = "mp4-cenc")]
            PropertySpec::new(
                "encryption-keys",
                PropKind::Str,
                "key rotation: one kid:key pair (32 hex digits each) per crypto period, comma separated, in place of encryption-kid and encryption-key",
            ),
            #[cfg(feature = "mp4-cenc")]
            PropertySpec::new(
                "crypto-period-duration",
                PropKind::Uint,
                "key rotation: milliseconds each key of encryption-keys or key-server-url covers, the key changing at the first fragment of each period (0 = no rotation)",
            )
            .with_default("0"),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "key-server-url",
                PropKind::Str,
                "SPEKE v2 key server: each content key, one per crypto period under crypto-period-duration, is requested there by HTTP POST, in place of encryption-key, encryption-kid, encryption-keys and encryption-pssh",
            ),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "content-id",
                PropKind::Str,
                "key server: the CPIX contentId the keys are requested under",
            ),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "drm-system-ids",
                PropKind::Str,
                "key server: comma separated DRM system ids (UUIDs) whose pssh boxes are requested with each key and written after the common system pssh",
            ),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "key-usage-rules",
                PropKind::Str,
                "key server: one content key per rule instead of one for every track, as track-type:video or track-type:audio with optional :minPixels=, :maxPixels=, :minFps= (exclusive), :maxFps=, :hdr=true|false, :minChannels= and :maxChannels= limits, comma separated, for example SD:video:maxPixels=589824,HD:video:minPixels=589825,AUDIO:audio. A rule joins several filters with +, one per + in its track type, as HDR+HFR:video:hdr=true+video:minFps=30",
            ),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "key-server-headers",
                PropKind::Str,
                "key server: HTTP headers sent with each key request, for example an API key, one `Name: value` per line",
            ),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "key-server-pem",
                PropKind::Str,
                "key server: PEM file with an X.509 certificate and its RSA PKCS#8 private key; content keys are then requested encrypted for the certificate, and a plain key is refused",
            ),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "key-server-aws-region",
                PropKind::Str,
                "key server: AWS region of an API Gateway key server that authenticates by SigV4, signed with the credentials key-server-aws-credentials names",
            ),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "key-server-aws-credentials",
                PropKind::Str,
                "key server: where the SigV4 credentials come from, environment (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN), profile or profile:NAME (access keys in the shared credentials and config files), or instance-role (the EC2 instance metadata service)",
            )
            .with_default("environment"),
            #[cfg(feature = "speke")]
            PropertySpec::new(
                "crypto-period-origin",
                PropKind::Str,
                "key server: where crypto period 0 starts, stream (the first sample) or unix-epoch (1970, so an encoder restarted within a period requests the same key again)",
            )
            .with_default("stream"),
            DolbyVisionSignalling::SPEC,
            LIVE_MUX_LATENCY_PROPERTY,
            TagsProperty::SPEC,
            $(
                #[cfg(feature = "mp4-cenc")]
                PropertySpec::new(
                    concat!("sink", $i, "-encryption-kid"),
                    PropKind::Str,
                    concat!("input ", $i, ": key id of the track's own key (32 hex digits), in place of encryption-kid"),
                ),
                #[cfg(feature = "mp4-cenc")]
                PropertySpec::new(
                    concat!("sink", $i, "-encryption-key"),
                    PropKind::Str,
                    concat!("input ", $i, ": the track's own content key (32 hex digits), in place of encryption-key"),
                ),
            )*
        ]
    };
}

static MP4MUX_PROPS: &[PropertySpec] = mp4mux_props!([0 1 2 3 4 5 6 7]);

static THREE_GPP_PROPS: &[PropertySpec] = &[
    property_named(MP4MUX_PROPS, "fragment-duration"),
    property_named(MP4MUX_PROPS, "fragmented").with_default("false"),
    property_named(MP4MUX_PROPS, "faststart"),
    LIVE_MUX_LATENCY_PROPERTY,
    TagsProperty::SPEC,
];

// 3GPP TS 26.244 6.7: the decoder settings of an AMR track, from its sample entry when `packet` is one
fn amr_specific_box(tag: CodecTag, packet: &[u8]) -> Vec<u8> {
    const VENDOR: [u8; 4] = [0; 4];
    const DECODER_VERSION: u8 = 0;
    // every speech mode, the comfort noise frame above them, and frame type 15 for no data
    const NARROWBAND_MODES: u16 = 0x81FF;
    const WIDEBAND_MODES: u16 = 0x83FF;
    const ANY_MODE_CHANGE: u8 = 0;
    const FRAMES_PER_SAMPLE: u8 = 1;
    let stated = is_audio_config_packet(AudioFormat::Tagged(tag), packet)
        .then(|| packet.get(BOX_HEADER_LEN + AUDIO_SAMPLE_ENTRY_LEN..))
        .flatten()
        .and_then(|children| find_entry_child(children, b"damr"));
    if let Some(stated) = stated {
        return stated.to_vec();
    }
    let modes = match tag {
        AMR_WB_TAG => WIDEBAND_MODES,
        _ => NARROWBAND_MODES,
    };
    let mut record = Vec::from(VENDOR);
    record.push(DECODER_VERSION);
    record.extend_from_slice(&modes.to_be_bytes());
    record.extend_from_slice(&[ANY_MODE_CHANGE, FRAMES_PER_SAMPLE]);
    record
}

fn is_amr(kind: PadKind) -> bool {
    matches!(
        kind,
        PadKind::Audio {
            format: AudioFormat::Tagged(AMR_NB_TAG | AMR_WB_TAG),
            ..
        }
    )
}

fn in_3gpp_file(kind: PadKind) -> bool {
    matches!(
        kind,
        PadKind::Video {
            codec: VideoCodec::H264 | VideoCodec::Mpeg4Part2,
            ..
        } | PadKind::Audio {
            format: AudioFormat::Aac | AudioFormat::Mp3 | AudioFormat::Ac3,
            ..
        } | PadKind::Text(TextFormat::Utf8)
    ) || is_amr(kind)
}

impl MultiInputElement for Mp4MuxN {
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
        // CMAF puts exactly one media stream in a track file, in the fragmented
        // layout. Refuse rather than write a file that claims a brand it breaks.
        if self.cmaf && (self.inputs > 1 || !self.fragmented) {
            return Err(refused_input_because(
                short_type_name::<Self>(),
                absolute_caps,
                "a CMAF track file holds one stream, fragmented",
            ));
        }
        let kind = Self::pad_kind_for(absolute_caps)
            .ok_or_else(|| refused_input(short_type_name::<Self>(), absolute_caps))?;
        if self.three_gpp && !in_3gpp_file(kind) {
            return Err(refused_input_because(
                short_type_name::<Self>(),
                absolute_caps,
                "a 3GPP file has H.264, MPEG-4, AAC, MP3, AC-3, AMR and plain text tracks",
            ));
        }
        if !self.three_gpp && is_amr(kind) {
            return Err(refused_input_because(
                short_type_name::<Self>(),
                absolute_caps,
                "AMR goes in a 3GPP file, which 3gppmux writes",
            ));
        }
        if let PadKind::Video { codec, .. } = kind {
            if !self.dolby_vision.fits(codec) {
                return Err(refused_input_because(
                    short_type_name::<Self>(),
                    absolute_caps,
                    PROFILE_OF_ANOTHER_CODEC,
                ));
            }
        }
        let image_sequence_codec = matches!(
            kind,
            PadKind::Video {
                codec: VideoCodec::H265 | VideoCodec::Av1,
                ..
            }
        );
        if self.image_sequence && (self.inputs > 1 || self.fragmented || !image_sequence_codec) {
            return Err(refused_input_because(
                short_type_name::<Self>(),
                absolute_caps,
                "an image sequence holds one H.265 or AV1 stream, progressive",
            ));
        }
        let audio_layout_changed = match (self.kinds[input], kind) {
            (
                Some(PadKind::Audio {
                    channels: old_channels,
                    rate: old_rate,
                    ..
                }),
                PadKind::Audio { channels, rate, .. },
            ) => audio_layout_changed(
                AudioTrackParams {
                    channels: old_channels,
                    sample_rate: old_rate,
                },
                AudioTrackParams {
                    channels,
                    sample_rate: rate,
                },
            ),
            _ => false,
        };
        if audio_layout_changed && self.inits[input].is_some() {
            if !self.fragmented {
                return Err(refused_input_because(
                    short_type_name::<Self>(),
                    absolute_caps,
                    "a progressive MP4 audio track keeps its first sample rate and channel count",
                ));
            }
            self.sample_entry_changes.await_config(input);
        }
        #[cfg(feature = "speke")]
        if let Caps::CompressedVideo { framerate, .. } = absolute_caps {
            self.framerates_q16[input] = match framerate {
                Rate::Fixed(q16) => Some(*q16),
                _ => None,
            };
        }
        if let Some(geometry) = VideoGeometry::from_caps(uncv::original_caps(absolute_caps)) {
            let colorimetry = absolute_caps.colorimetry();
            let described_anew =
                (self.geometry[input], self.colorimetry[input]) != (geometry, colorimetry);
            self.geometry[input] = geometry;
            self.colorimetry[input] = colorimetry;
            if described_anew
                && matches!(kind, PadKind::Video { .. })
                && self.inits[input].is_some()
            {
                self.sample_entry_changes.await_config(input);
            }
        }
        // A text track's `trak` needs nothing from the stream, so it is ready now:
        // the first cue can be many seconds in, and the `moov` (which waits on
        // every track) would hold the A/V until then.
        if let PadKind::Text(format) = kind {
            self.inits[input] = Some(TrackInit::Text(self.text_sample_entry(format)));
        }
        if let PadKind::Uncompressed { .. } = kind {
            let init = TrackInit::Uncompressed {
                geometry: self.geometry[input],
                entry: uncv::sample_entry(absolute_caps).expect("pad_kind_for built this entry"),
            };
            let current = self.later_sample_entries[input]
                .last()
                .or(self.inits[input].as_ref());
            match current {
                Some(current) if self.sample_entry_changes.has_received(input) => {
                    self.sample_entry_changes.offer(input, current, init);
                }
                _ => self.inits[input] = Some(init),
            }
        }
        #[cfg(feature = "mp4-cenc")]
        self.configure_encryption(input, kind, absolute_caps)?;
        self.kinds[input] = Some(kind);
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Self::output_caps_value())
    }

    fn metadata(&self) -> ElementMetadata {
        if self.three_gpp {
            return ElementMetadata::new(
                "3GPP muxer",
                "Codec/Muxer",
                "Muxes video, audio and text tracks into a 3GPP file",
                crate::AARON_BOXER,
            );
        }
        ElementMetadata::new(
            "MP4 muxer",
            "Codec/Muxer",
            "Muxes video, audio and text tracks into an MP4 / ISO base media file",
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
        match self.three_gpp {
            true => THREE_GPP_PROPS,
            false => MP4MUX_PROPS,
        }
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if self.three_gpp && !THREE_GPP_PROPS.iter().any(|spec| spec.name == name) {
            return Err(PropError::Unknown);
        }
        #[cfg(feature = "mp4-cenc")]
        if let Some(applied) = self.set_track_key(name, &value) {
            return applied;
        }
        match name {
            "fragment-duration" => {
                self.fragment_duration_ms = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            "fragmented" => {
                self.fragmented = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "faststart" => {
                self.faststart = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            // A CMAF track file holds one media stream, so refuse the mode on a
            // fan-in muxer at the point it is asked for.
            "cmaf" => {
                let on = value.as_bool().ok_or(PropError::Type)?;
                if on && self.inputs > 1 {
                    return Err(PropError::Value);
                }
                self.cmaf = on;
                Ok(())
            }
            "chunk-duration" => {
                self.chunk_duration_ms = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            "write-prft" => {
                self.write_prft = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "image-sequence" => {
                self.image_sequence = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "tags" => self.tags.set(value.as_str().ok_or(PropError::Type)?),
            "dolby-vision-profile" => {
                self.dolby_vision = DolbyVisionSignalling::from_property(&value)?;
                Ok(())
            }
            #[cfg(feature = "mp4-cenc")]
            "encryption-scheme" => {
                self.encryption_settings.scheme = match value.as_str().ok_or(PropError::Type)? {
                    "none" => None,
                    "cenc" => Some(EncryptionSchemeName::Cenc),
                    "cbcs" => Some(EncryptionSchemeName::Cbcs),
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            #[cfg(feature = "mp4-cenc")]
            "encryption-key" => {
                self.encryption_settings.element_key.key =
                    Some(crate::textencoding::hex_bytes(&value)?);
                Ok(())
            }
            #[cfg(feature = "mp4-cenc")]
            "encryption-kid" => {
                self.encryption_settings.element_key.kid =
                    Some(crate::textencoding::hex_bytes(&value)?);
                Ok(())
            }
            #[cfg(feature = "mp4-cenc")]
            "encryption-iv" => {
                let text = value.as_str().ok_or(PropError::Type)?;
                let iv = crate::textencoding::hex_decode(text).ok_or(PropError::Value)?;
                if iv.len() != CENC_IV_LEN && iv.len() != CBCS_IV_LEN {
                    return Err(PropError::Value);
                }
                self.encryption_settings.iv = Some(iv);
                Ok(())
            }
            #[cfg(feature = "mp4-cenc")]
            "encryption-keys" => {
                let text = value.as_str().ok_or(PropError::Type)?;
                self.encryption_settings.rotation_keys =
                    parse_key_list(text).ok_or(PropError::Value)?;
                Ok(())
            }
            #[cfg(feature = "mp4-cenc")]
            "crypto-period-duration" => {
                self.encryption_settings.crypto_period_ms =
                    value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            #[cfg(feature = "mp4-cenc")]
            "encryption-pssh" => {
                let text = value.as_str().ok_or(PropError::Type)?;
                let bytes = crate::textencoding::base64_decode(text).ok_or(PropError::Value)?;
                self.encryption_settings.system_pssh =
                    parse_pssh_boxes(&bytes).ok_or(PropError::Value)?;
                Ok(())
            }
            #[cfg(feature = "speke")]
            "key-server-url" => {
                self.encryption_settings.key_server.url =
                    value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            #[cfg(feature = "speke")]
            "content-id" => {
                self.encryption_settings.key_server.content_id =
                    value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            #[cfg(feature = "speke")]
            "drm-system-ids" => {
                let text = value.as_str().ok_or(PropError::Type)?;
                self.encryption_settings.key_server.system_ids = text
                    .split(',')
                    .filter(|id| !id.is_empty())
                    .map(crate::textencoding::uuid_bytes)
                    .collect::<Option<_>>()
                    .ok_or(PropError::Value)?;
                Ok(())
            }
            #[cfg(feature = "speke")]
            "key-usage-rules" => {
                self.encryption_settings.key_server.usage_rules =
                    parse_usage_rules(value.as_str().ok_or(PropError::Type)?)
                        .ok_or(PropError::Value)?;
                Ok(())
            }
            #[cfg(feature = "speke")]
            "key-server-headers" => {
                self.encryption_settings.key_server.headers =
                    parse_headers(value.as_str().ok_or(PropError::Type)?)
                        .ok_or(PropError::Value)?;
                Ok(())
            }
            #[cfg(feature = "speke")]
            "key-server-pem" => {
                self.encryption_settings.key_server.pem_path =
                    value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            #[cfg(feature = "speke")]
            "key-server-aws-region" => {
                self.encryption_settings.key_server.aws_region =
                    value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            #[cfg(feature = "speke")]
            "key-server-aws-credentials" => {
                self.encryption_settings.key_server.aws_credentials =
                    CredentialSource::parse(value.as_str().ok_or(PropError::Type)?)
                        .ok_or(PropError::Value)?;
                Ok(())
            }
            #[cfg(feature = "speke")]
            "crypto-period-origin" => {
                self.encryption_settings.key_server.period_origin =
                    PeriodOrigin::parse(value.as_str().ok_or(PropError::Type)?)
                        .ok_or(PropError::Value)?;
                Ok(())
            }
            _ => self.deadline.set_property(name, value),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        #[cfg(feature = "mp4-cenc")]
        if let Some((input, "encryption-kid")) = split_pad_name(name) {
            let kid = self.encryption_settings.track_keys.get(input)?.kid?;
            return Some(PropValue::Str(crate::textencoding::hex_encode(&kid)));
        }
        match name {
            "fragment-duration" => Some(PropValue::Uint(self.fragment_duration_ms)),
            "fragmented" => Some(PropValue::Bool(self.fragmented)),
            "faststart" => Some(PropValue::Bool(self.faststart)),
            "cmaf" => Some(PropValue::Bool(self.cmaf)),
            "chunk-duration" => Some(PropValue::Uint(self.chunk_duration_ms)),
            "write-prft" => Some(PropValue::Bool(self.write_prft)),
            "image-sequence" => Some(PropValue::Bool(self.image_sequence)),
            "tags" => self.tags.value(),
            "dolby-vision-profile" => Some(PropValue::Str(self.dolby_vision.name())),
            #[cfg(feature = "mp4-cenc")]
            "encryption-scheme" => Some(PropValue::Str(
                self.encryption_settings
                    .scheme
                    .map_or("none", EncryptionSchemeName::as_str)
                    .into(),
            )),
            #[cfg(feature = "mp4-cenc")]
            "encryption-kid" => self
                .encryption_settings
                .element_key
                .kid
                .map(|kid| PropValue::Str(crate::textencoding::hex_encode(&kid))),
            #[cfg(feature = "mp4-cenc")]
            "encryption-iv" => self
                .encryption_settings
                .iv
                .as_ref()
                .map(|iv| PropValue::Str(crate::textencoding::hex_encode(iv))),
            #[cfg(feature = "mp4-cenc")]
            "crypto-period-duration" => {
                Some(PropValue::Uint(self.encryption_settings.crypto_period_ms))
            }
            #[cfg(feature = "mp4-cenc")]
            "encryption-pssh" => {
                let boxes: Vec<u8> = self
                    .encryption_settings
                    .system_pssh
                    .iter()
                    .flat_map(|system| system.bytes.iter().copied())
                    .collect();
                Some(PropValue::Str(crate::textencoding::base64_encode(&boxes)))
            }
            #[cfg(feature = "speke")]
            "key-server-url" => Some(PropValue::Str(
                self.encryption_settings.key_server.url.clone(),
            )),
            #[cfg(feature = "speke")]
            "content-id" => Some(PropValue::Str(
                self.encryption_settings.key_server.content_id.clone(),
            )),
            #[cfg(feature = "speke")]
            "drm-system-ids" => {
                let ids: Vec<alloc::string::String> = self
                    .encryption_settings
                    .key_server
                    .system_ids
                    .iter()
                    .map(crate::textencoding::uuid_text)
                    .collect();
                Some(PropValue::Str(ids.join(",")))
            }
            #[cfg(feature = "speke")]
            "key-usage-rules" => Some(PropValue::Str(usage_rules_text(
                &self.encryption_settings.key_server.usage_rules,
            ))),
            #[cfg(feature = "speke")]
            "key-server-pem" => Some(PropValue::Str(
                self.encryption_settings.key_server.pem_path.clone(),
            )),
            #[cfg(feature = "speke")]
            "key-server-aws-region" => Some(PropValue::Str(
                self.encryption_settings.key_server.aws_region.clone(),
            )),
            #[cfg(feature = "speke")]
            "key-server-aws-credentials" => Some(PropValue::Str(
                self.encryption_settings.key_server.aws_credentials.text(),
            )),
            #[cfg(feature = "speke")]
            "crypto-period-origin" => Some(PropValue::Str(
                self.encryption_settings
                    .key_server
                    .period_origin
                    .name()
                    .into(),
            )),
            _ => self.deadline.get_property(name),
        }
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
                        self.capture_init(input, s)?;
                        // An in-band Opus or FLAC header, ALAC atom, AMR sample entry or a raw AAC stream's
                        // config is codec config, not audio: it built the sample
                        // entry above and must never reach the `mdat`.
                        let header_packet = match self.kinds[input] {
                            Some(PadKind::Audio { format, .. }) => {
                                is_audio_config_packet(format, s)
                            }
                            _ => false,
                        };
                        let aac_config = self
                            .aac_config(input)
                            .is_some_and(|config| is_leading_aac_config(config, s));
                        if header_packet || aac_config {
                            return Ok(());
                        }
                    }
                    if self.is_opus_pad(input) {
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
                        self.agg.queued(input),
                        self.header_config(input),
                    )?;
                    for packet in self.priming.release_untimed_opus(input) {
                        self.queue_frame(input, packet, now_ns);
                    }
                    self.agg.mark_ended(input)
                }
                // A demuxer negotiates compressed audio with the `0/0` "unknown
                // until parsed" caps and refines them at runtime, so the real
                // channel count / rate arrive here. Take them while the `moov`
                // can still change; otherwise the packet is the runner's to
                // consume (the moov is fixed from the first AU's in-band init).
                PipelinePacket::CapsChanged(caps) => {
                    self.refine_audio_caps(input, &caps);
                    return Ok(());
                }
                // A per-input `Segment` maps that stream to running time; a muxed
                // container carries its own timestamps, so it is consumed rather
                // than forwarded into the byte stream. Its start is kept: one past
                // the track's first sample becomes the track's edit list.
                PipelinePacket::Segment(seg) => {
                    self.priming.note_segment(input, seg);
                    // the first cue can be minutes away, and dashsink writes no MPD without the track's moov
                    if self.fragmented && !self.header_written && self.has_only_text_tracks() {
                        let header = self.fragmented_header()?;
                        let timing = FrameTiming {
                            pts_ns: seg.start,
                            ..FrameTiming::default()
                        };
                        push_muxed_bytes(out, header, timing, &mut self.emitted).await?;
                    }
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

            // Hold every AU until all tracks have their init (the moov needs them).
            if !every_track_header_ready(&self.inits, &self.agg) {
                return Ok(());
            }
            // Raw video has its sample entry at configure, but its crop comes
            // with the first frame. Wait for that frame before streaming a moov.
            #[cfg(feature = "metadata")]
            if self.fragmented
                && !self.header_written
                && self.kinds.iter().enumerate().any(|(input, kind)| {
                    matches!(kind, Some(PadKind::Uncompressed { .. }))
                        && !self.priming.has_frame(input)
                        && !self.agg.is_ended(input)
                })
            {
                return Ok(());
            }
            if self.composition_delays.is_none() {
                self.composition_delays = self.settled_composition_delays();
                if self.composition_delays.is_none() {
                    return Ok(());
                }
            }
            // Release AUs now safe to emit, in global PTS order.
            while let Some((track, frame)) = self
                .agg
                .take_earliest_or_due_by(|f| f.timing.pts_ns, |f| self.deadline.is_due(f, now_ns))
            {
                self.emit_au(track, frame, out).await?;
            }
            // At EOS (every input ended and drained), close any open batched
            // fragments so the last AUs are written; a no-op in per-AU mode.
            // Progressive mode instead writes the whole file now, since the
            // sample tables need every sample's size and offset.
            if self.agg.is_drained() {
                if self.fragmented {
                    self.flush_all(out).await?;
                    self.overwrite_moov_durations(out).await?;
                } else {
                    self.finish_progressive(out).await?;
                }
            }
            Ok(())
        })
    }
}

/// The metadata a `moov` carries: the file's own tags and one list per pad slot,
/// already split by the global / per-stream merge policy, plus the file's
/// table of contents and the video tracks' clean apertures.
#[derive(Debug, Default)]
pub(crate) struct MoovMetadata {
    pub(crate) global: TagList,
    pub(crate) per_track: Vec<TagList>,
    pub(crate) chapters: Vec<Chapter>,
    clean_apertures: Vec<Option<CropRectangle>>,
    // the tenc defaults of each encrypted pad slot
    protections: Vec<Option<CencDefaults>>,
    pssh: Option<Vec<u8>>,
    tile_base: Option<usize>,
    image_sequence: bool,
    dolby_vision_base: Option<DolbyVisionBase>,
}

#[derive(Debug, Clone, Copy)]
struct DolbyVisionBase {
    enhancement_input: usize,
    input: usize,
    geometry: VideoGeometry,
    frame_ns: u64,
}

impl MoovMetadata {
    fn base_of_enhancement(&self, input: usize) -> Option<&DolbyVisionBase> {
        self.dolby_vision_base
            .as_ref()
            .filter(|base| base.enhancement_input == input)
    }
}

/// Build a multi-track `moov`: `mvhd` + one `trak` per track + `mvex` (one
/// `trex` per track) + the file's `udta` metadata. `track_ID` is the 1-based pad
/// slot, so it matches the `track_ID` each fragment carries even when a pad slot
/// is empty (no AU yet).
///
/// `tables` is `None` for the fragmented layout (empty sample tables, durations
/// from the edits, `mvex` declares the movie extends into fragments) and `Some` for
/// the progressive one (real tables and durations, no `mvex`), one entry per
/// pad slot in the same order as `tracks`.
pub(crate) fn av_moov(
    tracks: &[Option<TrackInit>],
    tables: Option<&[Option<TrackTables>]>,
    metadata: &MoovMetadata,
    edits: &[TrackEdit],
) -> Vec<u8> {
    let table_of = |i: usize| tables.and_then(|t| t.get(i)).and_then(Option::as_ref);
    let next_track_id = (tracks.len() + 1) as u32;
    let track_edits: Vec<TrackEdit> = tracks
        .iter()
        .enumerate()
        .map(|(i, track)| {
            // A track's presentation start: what the muxer learned per input, or
            // the codec's own delay (Opus pre-skip) when it has nothing better.
            edits.get(i).copied().unwrap_or(TrackEdit {
                delay: 0,
                media_time: track
                    .as_ref()
                    .map_or(0, |track| u64::from(track_pre_skip(track))),
                segment_duration: 0,
            })
        })
        .collect();
    let track_duration =
        |i: usize| table_of(i).map_or(track_edits[i].segment_duration, |t| t.track_duration);
    // The movie lasts as long as its longest track's presentation.
    let movie_duration = if tables.is_some() {
        (0..tracks.len()).map(track_duration).max().unwrap_or(0)
    } else {
        // gst's qtdemux cuts the tracks of a fragmented movie that ends ahead of the media its edits skip into
        tracks
            .iter()
            .zip(&track_edits)
            .filter(|(_, edit)| edit.segment_duration > 0)
            .filter_map(|(track, edit)| Some((track.as_ref()?.timescale(), edit)))
            .map(|(timescale, edit)| {
                edit.segment_duration + presentation_duration(edit.media_time, 0, timescale)
            })
            .max()
            .unwrap_or(0)
    };
    let mvhd = {
        let mut p = Vec::new();
        p.extend_from_slice(&[0u8; 8]);
        p.extend_from_slice(&MOVIE_TIMESCALE.to_be_bytes());
        p.extend_from_slice(&(movie_duration as u32).to_be_bytes());
        p.extend_from_slice(&0x00010000u32.to_be_bytes()); // rate 1.0
        p.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
        p.extend_from_slice(&[0u8; 10]);
        for m in MATRIX {
            p.extend_from_slice(&m.to_be_bytes());
        }
        p.extend_from_slice(&[0u8; 24]);
        p.extend_from_slice(&next_track_id.to_be_bytes());
        full_box(b"mvhd", 0, 0, &p)
    };

    let tile_track_ids: Vec<u32> = (0..tracks.len())
        .filter(|&i| matches!(tracks[i], Some(TrackInit::H265Tile { .. })))
        .map(|i| i as u32 + 1)
        .collect();
    let mut body = mvhd;
    for (i, track) in tracks.iter().enumerate() {
        let Some(track) = track else { continue };
        let track_reference = match (track, metadata.tile_base) {
            (TrackInit::H265Tile { .. }, Some(base)) => {
                Some(track_reference_box(b"tbas", &[base as u32 + 1]))
            }
            (_, Some(base)) if base == i => Some(track_reference_box(b"sabt", &tile_track_ids)),
            _ => metadata
                .base_of_enhancement(i)
                .map(|base| track_reference_box(b"vdep", &[base.input as u32 + 1])),
        };
        body.extend_from_slice(&trak(
            i,
            track,
            table_of(i),
            metadata,
            track_edits[i],
            track_duration(i),
            track_reference,
        ));
    }
    if let Some(pssh) = &metadata.pssh {
        body.extend_from_slice(pssh);
    }
    // A progressive file has no fragments, so no `mvex` to announce them.
    if tables.is_none() {
        let mut p = Vec::new();
        for (i, track) in tracks.iter().enumerate() {
            if track.is_none() {
                continue;
            }
            let mut t = Vec::new();
            t.extend_from_slice(&(i as u32 + 1).to_be_bytes()); // track id
            t.extend_from_slice(&1u32.to_be_bytes()); // default sample description
            t.extend_from_slice(&[0u8; 12]); // default duration/size/flags
            p.extend_from_slice(&full_box(b"trex", 0, 0, &t));
        }
        body.extend_from_slice(&mp4_box(b"mvex", &p));
    }
    if let Some(udta) = udta_with_tags(&metadata.global, &metadata.chapters) {
        body.extend_from_slice(&udta);
    }
    mp4_box(b"moov", &body)
}

/// One progressive track's finished sample tables and the durations its headers
/// declare. Built by [`track_tables`] once every sample is buffered.
#[derive(Debug)]
pub(crate) struct TrackTables {
    /// `stts` + optional `ctts` + optional `stss` + `stsc` + `stsz` +
    /// `stco`/`co64`, in the order they go into the `stbl` after the `stsd`.
    tables: Vec<u8>,
    /// Total decode duration in the track's media timescale (`mdhd`).
    media_duration: u64,
    /// Presentation duration in the movie timescale (`tkhd`, and the edit list's
    /// `segment_duration`): the media duration less any codec delay trimmed by
    /// the edit.
    track_duration: u64,
    later_sample_entries: Vec<TrackInit>,
}

/// Build one progressive track's sample tables from the muxer's buffered
/// samples and their `mdat` file offsets (`offsets[i]` locates `samples[i]`).
///
/// Each sample is its own chunk, so `stsc` is a single entry and `stco` has one
/// offset per sample: the samples of the tracks interleave in the `mdat`, so
/// larger chunks would need a chunking policy, and the 4 bytes per sample are
/// nothing next to the sample bytes already held in memory. Tables are ordered
/// by decode timestamp (a stable sort, so a stream with no reorder keeps the
/// order it arrived in), and `ctts` carries `pts - dts` where they differ.
///
/// `force_co64` writes 64-bit chunk offsets even when the current ones fit in
/// 32 bits: the faststart layout sizes the `moov` before it knows the offsets it
/// will hold, so it needs the width pinned rather than derived.
fn track_tables(
    input: usize,
    init: &TrackInit,
    samples: &[ProgSample],
    offsets: &[u64],
    force_co64: bool,
    media_time: u64,
) -> TrackTables {
    let mut idx: Vec<usize> = (0..samples.len())
        .filter(|&i| samples[i].input == input)
        .collect();
    idx.sort_by_key(|&i| samples[i].dts);

    // stts: (count, delta) runs over the decode durations.
    let mut stts_runs: Vec<(u32, u32)> = Vec::new();
    let mut media_duration = 0u64;
    let mut presentation_end = 0u64;
    for &i in &idx {
        let d = samples[i].duration;
        let presents_at = media_duration + u64::from(samples[i].composition_offset);
        presentation_end = presentation_end.max(presents_at + u64::from(d));
        media_duration += u64::from(d);
        match stts_runs.last_mut() {
            Some((n, delta)) if *delta == d => *n += 1,
            _ => stts_runs.push((1, d)),
        }
    }
    let mut stts = Vec::new();
    stts.extend_from_slice(&(stts_runs.len() as u32).to_be_bytes());
    for (n, delta) in &stts_runs {
        stts.extend_from_slice(&n.to_be_bytes());
        stts.extend_from_slice(&delta.to_be_bytes());
    }

    // ctts: composition offsets, run-length encoded, omitted when every sample
    // presents when it decodes (version 0, unsigned, which is what ffmpeg
    // writes unless asked for negative offsets).
    let mut ctts_runs: Vec<(u32, u32)> = Vec::new();
    for &i in &idx {
        let off = samples[i].composition_offset;
        match ctts_runs.last_mut() {
            Some((n, o)) if *o == off => *n += 1,
            _ => ctts_runs.push((1, off)),
        }
    }
    let ctts = if ctts_runs.iter().all(|(_, o)| *o == 0) {
        Vec::new()
    } else {
        let mut p = Vec::new();
        p.extend_from_slice(&(ctts_runs.len() as u32).to_be_bytes());
        for (n, off) in &ctts_runs {
            p.extend_from_slice(&n.to_be_bytes());
            p.extend_from_slice(&off.to_be_bytes());
        }
        full_box(b"ctts", 0, 0, &p)
    };

    // stss: 1-based sync sample numbers, omitted when every sample is one
    // (audio, and video with no inter-coded frames), which is what its absence
    // means.
    let syncs: Vec<u32> = idx
        .iter()
        .enumerate()
        .filter(|(_, &i)| samples[i].is_sync)
        .map(|(n, _)| n as u32 + 1)
        .collect();
    let stss = if syncs.len() == idx.len() {
        Vec::new()
    } else {
        let mut p = Vec::new();
        p.extend_from_slice(&(syncs.len() as u32).to_be_bytes());
        for n in &syncs {
            p.extend_from_slice(&n.to_be_bytes());
        }
        full_box(b"stss", 0, 0, &p)
    };

    // stsc: one sample per chunk, so a new entry starts only where the sample description changes.
    let mut stsc_runs: Vec<(u32, u32)> = Vec::new();
    for (chunk, &i) in idx.iter().enumerate() {
        let description = samples[i].sample_description_index;
        if stsc_runs
            .last()
            .is_none_or(|&(_, last)| last != description)
        {
            stsc_runs.push((chunk as u32 + 1, description));
        }
    }
    let mut stsc = Vec::new();
    stsc.extend_from_slice(&(stsc_runs.len() as u32).to_be_bytes());
    for (first_chunk, description) in &stsc_runs {
        stsc.extend_from_slice(&first_chunk.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes()); // samples per chunk
        stsc.extend_from_slice(&description.to_be_bytes());
    }

    // stsz: explicit per-sample sizes (default_size 0).
    let mut stsz = Vec::new();
    stsz.extend_from_slice(&0u32.to_be_bytes()); // default sample size
    stsz.extend_from_slice(&(idx.len() as u32).to_be_bytes());
    for &i in &idx {
        stsz.extend_from_slice(&(samples[i].bytes.len() as u32).to_be_bytes());
    }

    // stco / co64: the chunk (= sample) file offsets, 64-bit only if one does
    // not fit in 32 or the caller pinned the width.
    let needs_co64 = force_co64 || idx.iter().any(|&i| offsets[i] > u64::from(u32::MAX));
    let mut chunks = Vec::new();
    chunks.extend_from_slice(&(idx.len() as u32).to_be_bytes());
    for &i in &idx {
        if needs_co64 {
            chunks.extend_from_slice(&offsets[i].to_be_bytes());
        } else {
            chunks.extend_from_slice(&(offsets[i] as u32).to_be_bytes());
        }
    }
    let chunk_box = full_box(if needs_co64 { b"co64" } else { b"stco" }, 0, 0, &chunks);

    let encryptions: Vec<&SampleEncryption> = idx
        .iter()
        .filter_map(|&i| samples[i].encryption.as_ref())
        .collect();
    let aux_boxes = sample_aux_boxes(&encryptions).map_or_else(Vec::new, |aux| {
        // saio version 1 holds a 64-bit offset, written by patch_stbl_aux_offsets
        let saio = full_box(
            b"saio",
            1,
            0,
            &[1u32.to_be_bytes(), [0; 4], [0; 4]].concat(),
        );
        [aux.saiz, saio, aux.senc].concat()
    });

    TrackTables {
        tables: [
            full_box(b"stts", 0, 0, &stts),
            ctts,
            stss,
            full_box(b"stsc", 0, 0, &stsc),
            full_box(b"stsz", 0, 0, &stsz),
            chunk_box,
            aux_boxes,
        ]
        .concat(),
        media_duration,
        track_duration: presentation_duration(presentation_end, media_time, init.timescale()),
        later_sample_entries: Vec::new(),
    }
}

// the absolute start of the first `kind` child in data[start..end], a box this muxer built
fn child_box_start(data: &[u8], start: usize, end: usize, kind: &[u8; 4]) -> Option<usize> {
    boxes_at(&data[start..end])
        .find(|(child, _, _)| *child == kind)
        .map(|(_, _, at)| start + at)
}

// saio's offset is absolute in a progressive file, so it is known only once the moov is placed
fn patch_stbl_aux_offsets(moov: &mut [u8], moov_file_offset: u64) {
    // saio version 1: version and flags, entry_count, then the 64-bit offset
    const SAIO_OFFSET_AT: usize = BOX_HEADER_LEN + 8;
    let box_end = |data: &[u8], at: usize| at + be32(data, at).expect("a built box") as usize;
    let mut trak_at = BOX_HEADER_LEN;
    while let Some(trak) = child_box_start(moov, trak_at, moov.len(), b"trak") {
        let trak_end = box_end(moov, trak);
        trak_at = trak_end;
        let stbl = [b"mdia", b"minf", b"stbl"]
            .iter()
            .try_fold(trak, |container, kind| {
                child_box_start(
                    moov,
                    container + BOX_HEADER_LEN,
                    box_end(moov, container),
                    kind,
                )
            });
        let Some(stbl) = stbl else {
            continue;
        };
        let stbl_end = box_end(moov, stbl);
        let (Some(saio), Some(senc)) = (
            child_box_start(moov, stbl + BOX_HEADER_LEN, stbl_end, b"saio"),
            child_box_start(moov, stbl + BOX_HEADER_LEN, stbl_end, b"senc"),
        ) else {
            continue;
        };
        let entries = moov_file_offset + (senc + SENC_ENTRIES_AT) as u64;
        moov[saio + SAIO_OFFSET_AT..saio + SAIO_OFFSET_AT + 8]
            .copy_from_slice(&entries.to_be_bytes());
    }
}

/// The media-specific boxes of a track (the part that differs between video and
/// audio); the surrounding `trak`/`mdia`/`minf` scaffolding is shared.
struct TrakMedia {
    handler: &'static [u8; 4],
    /// `vmhd` (video) or `smhd` (audio).
    media_header: Vec<u8>,
    sample_entry: Vec<u8>,
    timescale: u32,
    /// The `tkhd` width and height, 16.16 fixed point.
    presentation_size: (u32, u32),
    is_video: bool,
}

// ISO 14496-12 sizes a track header by its presentation, so gst and ffmpeg widen it by the pixel aspect
fn presentation_size(geometry: &VideoGeometry) -> (u32, u32) {
    let (numerator, denominator) = match geometry.pixel_aspect {
        PixelAspect::Any => (1, 1),
        PixelAspect::Exact(ratio) => (ratio.numerator(), ratio.denominator()),
    };
    let width =
        (u128::from(geometry.width) << 16) * u128::from(numerator) / u128::from(denominator);
    (
        u32::try_from(width).unwrap_or(u32::MAX),
        geometry.height << 16,
    )
}

fn trak_media(
    init: &TrackInit,
    clean_aperture: Option<CropRectangle>,
    spherical_video: &[u8],
) -> TrakMedia {
    match init {
        TrackInit::Video {
            codec,
            geometry,
            param_sets,
            colorimetry,
            dolby_vision,
        } => {
            let (fourcc, mut config): (&'static [u8; 4], Vec<u8>) = match codec {
                VideoCodec::Vp8 | VideoCodec::Vp9 => {
                    let record = param_sets
                        .first()
                        .and_then(|record| {
                            <[u8; VPCC_RECORD_LEN]>::try_from(record.as_slice()).ok()
                        })
                        .expect("capture_init stores the vpcC record");
                    let fourcc = match codec {
                        VideoCodec::Vp8 => b"vp08",
                        _ => b"vp09",
                    };
                    (fourcc, full_box(b"vpcC", 1, 0, &record))
                }
                VideoCodec::Av1 => {
                    // The captured init is the sequence-header OBU (see
                    // `capture_init`); its parse succeeded at capture.
                    let obu: &[u8] = param_sets.first().map(|v| v.as_slice()).unwrap_or(&[]);
                    let record = av1c_record(obu).unwrap_or_default();
                    (b"av01", mp4_box(b"av1C", &record))
                }
                VideoCodec::Av2 => {
                    let boxes = param_sets
                        .first()
                        .expect("capture_init stores the keyframe's config boxes");
                    (b"av02", boxes.clone())
                }
                VideoCodec::Mpeg4Part2 => {
                    let headers = param_sets
                        .first()
                        .expect("capture_init stores the VOL headers");
                    (
                        b"mp4v",
                        esds(MPEG4_VISUAL_OBJECT_TYPE, VISUAL_STREAM_TYPE, headers),
                    )
                }
                _ => {
                    let refs: Vec<&[u8]> = param_sets.iter().map(|v| v.as_slice()).collect();
                    h26x_sample_config(*codec, &refs)
                }
            };
            let fourcc = match dolby_vision {
                Some(dolby_vision) => {
                    config.extend_from_slice(&dolby_vision.config_box());
                    dolby_vision.sample_entry(fourcc)
                }
                None => fourcc,
            };
            // av2_config_boxes writes the colr an AV2 entry has to have
            if *codec != VideoCodec::Av2 {
                config.extend_from_slice(&known_colr(*colorimetry));
            }
            config.extend_from_slice(spherical_video);
            TrakMedia {
                handler: b"vide",
                media_header: full_box(b"vmhd", 0, 1, &[0u8; 8]),
                sample_entry: visual_sample_entry(fourcc, geometry, &config, clean_aperture),
                timescale: VIDEO_TIMESCALE,
                presentation_size: presentation_size(geometry),
                is_video: true,
            }
        }
        TrackInit::H265Tile { geometry, .. } => TrakMedia {
            handler: b"vide",
            media_header: full_box(b"vmhd", 0, 1, &[0u8; 8]),
            sample_entry: visual_sample_entry(b"hvt1", geometry, &[], clean_aperture),
            timescale: VIDEO_TIMESCALE,
            presentation_size: presentation_size(geometry),
            is_video: true,
        },
        TrackInit::Uncompressed { geometry, entry } => TrakMedia {
            handler: b"vide",
            media_header: full_box(b"vmhd", 0, 1, &[0u8; 8]),
            sample_entry: visual_sample_entry(
                &entry.fourcc,
                geometry,
                &[entry.boxes.as_slice(), spherical_video].concat(),
                clean_aperture,
            ),
            timescale: VIDEO_TIMESCALE,
            presentation_size: presentation_size(geometry),
            is_video: true,
        },
        TrackInit::ClosedCaption { format } => TrakMedia {
            handler: b"clcp",
            media_header: caption_media_header(),
            sample_entry: cc_sample_entry(*format),
            timescale: VIDEO_TIMESCALE,
            presentation_size: (0, 0),
            is_video: false,
        },
        TrackInit::Text(entry) => {
            let (handler, media_header, sample_entry) = match entry {
                // `sbtl` + `nmhd` is what ffmpeg writes for a `tx3g` track, and one of the
                // handlers the g2g demuxer reads a text sample entry under.
                TextSampleEntry::Tx3g => (b"sbtl", b"nmhd", tx3g_sample_entry()),
                // ISO/IEC 14496-30 puts WebVTT under the `text` handler, TTML under `subt` with an `sthd`
                TextSampleEntry::WebVtt => (b"text", b"nmhd", wvtt_sample_entry()),
                TextSampleEntry::Stpp => (b"subt", b"sthd", stpp_sample_entry()),
            };
            TrakMedia {
                handler,
                media_header: full_box(media_header, 0, 0, &[]),
                sample_entry,
                timescale: TEXT_TIMESCALE,
                presentation_size: (0, 0),
                is_video: false,
            }
        }
        TrackInit::Audio(AudioTrackInit {
            format,
            params:
                AudioTrackParams {
                    channels,
                    sample_rate: rate,
                },
            config,
        }) => {
            let (fourcc, sample_size, codec_box): (&[u8; 4], u16, Vec<u8>) = match format {
                AudioFormat::Opus => (
                    b"Opus",
                    ISO_AUDIO_SAMPLE_SIZE,
                    dops(*channels, *rate, config),
                ),
                AudioFormat::Mp2 | AudioFormat::Mp3 => (
                    b"mp4a",
                    ISO_AUDIO_SAMPLE_SIZE,
                    esds(MPEG1_AUDIO_OBJECT_TYPE, AUDIO_STREAM_TYPE, &[]),
                ),
                AudioFormat::Ac3 => (b"ac-3", ISO_AUDIO_SAMPLE_SIZE, mp4_box(b"dac3", config)),
                AudioFormat::Eac3 => (b"ec-3", ISO_AUDIO_SAMPLE_SIZE, mp4_box(b"dec3", config)),
                AudioFormat::Tagged(AMR_NB_TAG) => {
                    (b"samr", ISO_AUDIO_SAMPLE_SIZE, mp4_box(b"damr", config))
                }
                AudioFormat::Tagged(AMR_WB_TAG) => {
                    (b"sawb", ISO_AUDIO_SAMPLE_SIZE, mp4_box(b"damr", config))
                }
                AudioFormat::Ac4 => (b"ac-4", ISO_AUDIO_SAMPLE_SIZE, mp4_box(b"dac4", config)),
                // ffmpeg writes an ALAC entry's bit depth as its sample size
                AudioFormat::Alac => (
                    b"alac",
                    u16::from(
                        crate::alac::alac_config(config)
                            .expect("capture_init takes only an alac atom")
                            .bit_depth,
                    ),
                    config.clone(),
                ),
                AudioFormat::Flac => (
                    b"fLaC",
                    u16::from(
                        parse_streaminfo(config)
                            .expect("capture_init takes only a whole STREAMINFO")
                            .bits_per_sample,
                    ),
                    full_box(b"dfLa", 0, 0, &config[FLAC_MARKER.len()..]),
                ),
                _ => (
                    b"mp4a",
                    ISO_AUDIO_SAMPLE_SIZE,
                    esds(AAC_OBJECT_TYPE, AUDIO_STREAM_TYPE, config),
                ),
            };
            let sample_entry =
                audio_sample_entry(fourcc, *channels, sample_size, *rate, &codec_box);
            TrakMedia {
                handler: b"soun",
                media_header: full_box(b"smhd", 0, 0, &[0u8; 4]),
                sample_entry,
                timescale: init.timescale(),
                presentation_size: (0, 0),
                is_video: false,
            }
        }
    }
}

/// One raw-caption sample: the `cc_data` triples a
/// [`Caps::ClosedCaption`](g2g_core::Caps::ClosedCaption) frame carries, re-framed
/// into the atoms
/// the QuickTime caption sample entry defines. `c608` splits the triples by
/// line-21 field into a `cdat` (field 1) and a `cdt2` (field 2) atom, each holding
/// raw byte pairs; `c708` wraps them in a SMPTE ST 334-2 caption distribution
/// packet inside a `ccdp` atom. `seq` is the CDP sequence counter (608 ignores it).
fn cc_sample(cc_data: &[u8], format: ClosedCaptionFormat, seq: u16) -> Vec<u8> {
    let triples = parse_cc_data(cc_data);
    match format {
        ClosedCaptionFormat::Cea708 => {
            let dtvcc: Vec<CcTriple> = triples.iter().copied().filter(|t| t.cc_type >= 2).collect();
            if dtvcc.is_empty() {
                return Vec::new();
            }
            mp4_box(
                b"ccdp",
                &build_cdp(&dtvcc, crate::cea::CDP_FRAME_RATE_29_97, seq),
            )
        }
        // 608 (and any carriage this writer does not know, which the caps solver
        // never negotiates onto the pad).
        _ => {
            let mut out = Vec::new();
            for (cc_type, fourcc) in [(0u8, b"cdat"), (1u8, b"cdt2")] {
                let mut pairs = Vec::new();
                for t in triples.iter().filter(|t| t.cc_type == cc_type) {
                    pairs.push(t.b0);
                    pairs.push(t.b1);
                }
                if !pairs.is_empty() {
                    out.extend_from_slice(&mp4_box(fourcc, &pairs));
                }
            }
            out
        }
    }
}

/// A closed-caption sample entry (`c608` / `c708`): the plain `SampleEntry` fields
/// only (reserved + data reference index), no codec-configuration child.
fn cc_sample_entry(format: ClosedCaptionFormat) -> Vec<u8> {
    let fourcc: &[u8; 4] = match format {
        ClosedCaptionFormat::Cea708 => b"c708",
        _ => b"c608",
    };
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    mp4_box(fourcc, &p)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextSampleEntry {
    Tx3g,
    WebVtt,
    Stpp,
}

impl TextSampleEntry {
    fn sample(self, text: &[u8]) -> Vec<u8> {
        match self {
            TextSampleEntry::Tx3g => tx3g_sample(text),
            TextSampleEntry::WebVtt => wvtt_sample(text),
            TextSampleEntry::Stpp if text.is_empty() => ttml_document("").into_bytes(),
            TextSampleEntry::Stpp => text.to_vec(),
        }
    }
}

// ISO/IEC 14496-30 media type of an IMSC1 text profile document, whose codecs parameter names the profile
const IMSC1_TEXT_CONTENT_TYPE: &str = "application/ttml+xml;codecs=im1t";

// ISO/IEC 14496-12 XMLSubtitleSampleEntry: the SampleEntry header, then the null-terminated
// namespace, schema_location and auxiliary_mime_types, then a MIMEBox naming the profile
fn stpp_sample_entry() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    p.extend_from_slice(b"http://www.w3.org/ns/ttml\0\0\0");
    let mut mime = IMSC1_TEXT_CONTENT_TYPE.as_bytes().to_vec();
    mime.push(0);
    p.extend_from_slice(&full_box(b"mime", 0, 0, &mime));
    mp4_box(b"stpp", &p)
}

// ISO/IEC 14496-30: a cue is a vttc holding its text in payl, and the time between cues is an empty vtte
fn wvtt_sample(text: &[u8]) -> Vec<u8> {
    if text.is_empty() {
        return mp4_box(b"vtte", &[]);
    }
    mp4_box(b"vttc", &mp4_box(b"payl", text))
}

// ISO/IEC 14496-30 WVTTSampleEntry: the plain SampleEntry header, then a vttC holding the WebVTT file header
fn wvtt_sample_entry() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    p.extend_from_slice(&mp4_box(b"vttC", b"WEBVTT"));
    mp4_box(b"wvtt", &p)
}

/// One 3GPP timed-text (`tx3g`) sample: a 2-byte big-endian text length then that
/// many UTF-8 bytes (TS 26.245), the inverse of the demuxer's de-framing. No
/// style / modifier boxes follow, so the cue is drawn with the sample entry's
/// default style. An empty text is the "no subtitle on screen" sample that spans
/// the gap between cues. A cue past what the length field can count is truncated
/// (a reader would mis-frame the sample otherwise).
fn tx3g_sample(text: &[u8]) -> Vec<u8> {
    let len = text.len().min(u16::MAX as usize);
    let mut out = (len as u16).to_be_bytes().to_vec();
    out.extend_from_slice(&text[..len]);
    out
}

/// The 3GPP timed-text sample entry (`tx3g`, TS 26.245): the plain `SampleEntry`
/// header, then the display flags, justification, background colour, the default
/// text box and style record, and a font table naming the style's font. The
/// values are the neutral defaults ffmpeg writes (centered at the bottom, opaque
/// white, 18 point); the text box stays empty because a text pad carries no video
/// geometry to size it against, which leaves the placement to the player.
fn tx3g_sample_entry() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    p.extend_from_slice(&0u32.to_be_bytes()); // displayFlags
    p.push(0x01); // horizontal justification: centered
    p.push(0xFF); // vertical justification: bottom
    p.extend_from_slice(&[0, 0, 0, 0]); // background colour rgba
    p.extend_from_slice(&[0u8; 8]); // BoxRecord: top / left / bottom / right
    p.extend_from_slice(&0u16.to_be_bytes()); // style start char
    p.extend_from_slice(&0u16.to_be_bytes()); // style end char
    p.extend_from_slice(&1u16.to_be_bytes()); // font ID
    p.push(0); // face style flags
    p.push(18); // font size
    p.extend_from_slice(&[0xFF; 4]); // text colour rgba
    let mut ftab = 1u16.to_be_bytes().to_vec(); // font entry count
    ftab.extend_from_slice(&1u16.to_be_bytes()); // font ID
    ftab.push(5);
    ftab.extend_from_slice(b"Serif");
    p.extend_from_slice(&mp4_box(b"ftab", &ftab));
    mp4_box(b"tx3g", &p)
}

/// The `gmhd` base-media information a QuickTime caption track carries in place of
/// a `vmhd` / `smhd`: a `gmin` with the caption graphics mode and opcolor.
fn caption_media_header() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&0x0040u16.to_be_bytes()); // graphics mode
    p.extend_from_slice(&[0x80, 0x00, 0x80, 0x00, 0x80, 0x00]); // opcolor
    p.extend_from_slice(&0u16.to_be_bytes()); // balance
    p.extend_from_slice(&0u16.to_be_bytes()); // reserved
    mp4_box(b"gmhd", &full_box(b"gmin", 0, 0, &p))
}

// vpcC v1: profile, level, bitDepth(4) chromaSubsampling(3) videoFullRangeFlag(1),
// colour primaries, transfer, matrix, then a 2-byte codecInitializationDataSize of 0
/// The `dOps` OpusSpecificBox (RFC 8316): the Opus init data in an MP4 audio
/// sample entry. Fields are big-endian (unlike the little-endian Ogg/WebM
/// `OpusHead`). Built from the stream's own `OpusHead` when one arrived in band,
/// so a remux keeps the source's pre-skip, output gain and channel mapping;
/// otherwise the header `synth_opus_head` writes for the caps.
fn dops(channels: u8, rate: u32, head: &[u8]) -> Vec<u8> {
    let body = dops_from_opus_head(head)
        .or_else(|| dops_from_opus_head(&synth_opus_head(channels, rate, OPUS_ENCODER_PRE_SKIP)))
        .expect("a synthesized OpusHead converts to a dOps body");
    mp4_box(b"dOps", &body)
}

/// The pre-skip a track's `dOps` declares, which its edit list must skip. `0`
/// for a non-Opus track.
fn track_pre_skip(init: &TrackInit) -> u32 {
    match init {
        TrackInit::Audio(AudioTrackInit {
            format: AudioFormat::Opus,
            config,
            ..
        }) => parse_opus_head(config)
            .map(|(_, pre_skip)| u32::from(pre_skip))
            .unwrap_or(u32::from(OPUS_ENCODER_PRE_SKIP)),
        _ => 0,
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TrackEdit {
    // movie timescale, how long after the movie the track starts
    delay: u64,
    media_time: u64,
    // movie timescale, 0 means to the end of the media
    segment_duration: u64,
}

fn presentation_duration(presentation_end: u64, media_time: u64, timescale: u32) -> u64 {
    // rounded down it cuts up to a millisecond off the end of the track
    (presentation_end.saturating_sub(media_time) * u64::from(MOVIE_TIMESCALE))
        .div_ceil(u64::from(timescale.max(1)))
}

/// The `edts`/`elst` that trims a track's codec delay off the presentation
/// timeline (Opus-in-ISOBMFF): `media_time` is the pre-skip in media timescale
/// units, so playback starts at the first real sample instead of the decoder's
/// pre-roll. `segment_duration` is the presentation length, `0` in the
/// fragmented layout's `moov` until it is written again at EOS. Empty for a
/// track with no delay to trim.
fn edts(edit: TrackEdit) -> Vec<u8> {
    if edit.media_time == 0 && edit.delay == 0 {
        return Vec::new();
    }
    // media_time -1 marks an empty edit
    const EMPTY_EDIT: i32 = -1;
    let mut p = Vec::new();
    let entry_count = 1 + u32::from(edit.delay > 0);
    p.extend_from_slice(&entry_count.to_be_bytes());
    if edit.delay > 0 {
        p.extend_from_slice(&(edit.delay as u32).to_be_bytes());
        p.extend_from_slice(&EMPTY_EDIT.to_be_bytes());
        p.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // media rate 1.0
    }
    p.extend_from_slice(&(edit.segment_duration as u32).to_be_bytes());
    // elst v0 media_time is an i32.
    p.extend_from_slice(&(edit.media_time.min(i32::MAX as u64) as u32).to_be_bytes());
    p.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // media rate 1.0
    mp4_box(b"edts", &full_box(b"elst", 0, 0, &p))
}

// ISO/IEC 23001-7 8.2: encv / enca replaces the fourcc, which the sinf's frma keeps
fn protected_sample_entry(
    entry: &[u8],
    protected_format: &[u8; 4],
    defaults: &CencDefaults,
) -> Vec<u8> {
    let original_format = sample_entry_format(entry);
    let mut payload = entry[BOX_HEADER_LEN..].to_vec();
    payload.extend_from_slice(&sinf_box(&original_format, defaults));
    mp4_box(protected_format, &payload)
}

fn sample_entry_format(entry: &[u8]) -> [u8; 4] {
    entry[4..BOX_HEADER_LEN]
        .try_into()
        .expect("a sample entry starts with its box header")
}

fn sample_entry_with_child(entry: &[u8], child: &[u8]) -> Vec<u8> {
    mp4_box(
        &sample_entry_format(entry),
        &[&entry[BOX_HEADER_LEN..], child].concat(),
    )
}

fn coding_constraints() -> Vec<u8> {
    // ffmpeg's avif muxer values: inter prediction allowed, intra prediction used, up to 15 references
    const INTRA_PREDICTION_USED: u32 = 1 << 30;
    const MAX_REFERENCES_PER_PICTURE: u32 = 15 << 26;
    full_box(
        b"ccst",
        0,
        0,
        &(INTRA_PREDICTION_USED | MAX_REFERENCES_PER_PICTURE).to_be_bytes(),
    )
}

/// One `trak` for a track (`track_ID` 1-based). `tables` carries the
/// progressive layout's sample tables and durations; `None` writes the
/// fragmented form (empty tables, the fragments carry timing).
fn trak(
    index: usize,
    init: &TrackInit,
    tables: Option<&TrackTables>,
    metadata: &MoovMetadata,
    edit: TrackEdit,
    track_duration: u64,
    track_reference: Option<Vec<u8>>,
) -> Vec<u8> {
    let track_id = index as u32 + 1;
    let base = metadata.base_of_enhancement(index);
    let leveled =
        |init: &TrackInit| base.map_or_else(|| init.clone(), |base| init.at_level_of(base));
    let init = &leveled(init);
    let tags = metadata.per_track.get(index);
    // the mdhd language and tkhd matrix take a file-wide tag too, which split_tags moved off the track
    let header_tags = &resolve_tags(&metadata.global, tags.unwrap_or(&TagList::new()));
    let clean_aperture = metadata.clean_apertures.get(index).copied().flatten();
    let protection = metadata.protections.get(index).and_then(Option::as_ref);
    let spherical_video = crate::spherical::spherical_video_boxes(header_tags);
    let TrakMedia {
        handler,
        media_header: header,
        sample_entry,
        timescale,
        presentation_size,
        is_video,
    } = trak_media(init, clean_aperture, &spherical_video);
    let protected_format = if is_video { b"encv" } else { b"enca" };
    let mut sample_entry = match protection {
        Some(defaults) => protected_sample_entry(&sample_entry, protected_format, defaults),
        None => sample_entry,
    };
    // HEIF requires a CodingConstraintsBox in a pict track's sample entry
    let handler = if metadata.image_sequence {
        sample_entry = sample_entry_with_child(&sample_entry, &coding_constraints());
        b"pict"
    } else {
        handler
    };
    // ISO/IEC 14496-15 gives a tile base track hvc2, since its samples form a picture only with the tile tracks
    if metadata.tile_base == Some(index) {
        sample_entry[4..BOX_HEADER_LEN].copy_from_slice(b"hvc2");
    }
    let orientation = header_tags
        .tags()
        .iter()
        .find_map(|tag| match tag {
            Tag::ImageOrientation(orientation) => Some(*orientation),
            _ => None,
        })
        .filter(|_| is_video);
    let language = header_tags
        .tags()
        .iter()
        .find_map(|tag| match tag {
            Tag::Language(code) => packed_mdhd_language(code),
            _ => None,
        })
        .unwrap_or(UNDETERMINED_MDHD_LANGUAGE);
    let tkhd = {
        let mut p = Vec::new();
        p.extend_from_slice(&[0u8; 8]); // times
        p.extend_from_slice(&track_id.to_be_bytes());
        p.extend_from_slice(&[0u8; 4]); // reserved
        p.extend_from_slice(&(track_duration as u32).to_be_bytes()); // movie timescale
        p.extend_from_slice(&[0u8; 8]); // reserved
        p.extend_from_slice(&0u16.to_be_bytes()); // layer
        p.extend_from_slice(&0u16.to_be_bytes()); // alternate group
                                                  // audio tracks carry volume 1.0, video tracks 0.
        p.extend_from_slice(&(if is_video { 0u16 } else { 0x0100 }).to_be_bytes());
        p.extend_from_slice(&0u16.to_be_bytes()); // reserved
        for m in orientation.map_or(MATRIX, orientation_matrix) {
            p.extend_from_slice(&m.to_be_bytes());
        }
        p.extend_from_slice(&presentation_size.0.to_be_bytes()); // 16.16 width
        p.extend_from_slice(&presentation_size.1.to_be_bytes()); // 16.16 height
        full_box(b"tkhd", 0, 3, &p) // enabled | in_movie
    };

    let mdhd = {
        let mut p = Vec::new();
        p.extend_from_slice(&[0u8; 8]);
        p.extend_from_slice(&timescale.to_be_bytes());
        let media_duration = tables.map(|t| t.media_duration).unwrap_or(0);
        p.extend_from_slice(&(media_duration as u32).to_be_bytes());
        p.extend_from_slice(&language.to_be_bytes());
        p.extend_from_slice(&[0u8; 2]);
        full_box(b"mdhd", 0, 0, &p)
    };
    let hdlr = {
        let mut p = Vec::new();
        p.extend_from_slice(&[0u8; 4]);
        p.extend_from_slice(handler);
        p.extend_from_slice(&[0u8; 12]);
        p.extend_from_slice(b"g2g\0");
        full_box(b"hdlr", 0, 0, &p)
    };
    let stbl = {
        let stsd = {
            let later_sample_entries = tables.map_or(&[][..], |t| &t.later_sample_entries);
            let mut p = Vec::new();
            p.extend_from_slice(&(later_sample_entries.len() as u32 + 1).to_be_bytes());
            p.extend_from_slice(&sample_entry);
            for init in later_sample_entries {
                p.extend_from_slice(
                    &trak_media(&leveled(init), clean_aperture, &spherical_video).sample_entry,
                );
            }
            full_box(b"stsd", 0, 0, &p)
        };
        // A fragmented file's tables are empty (the `trun`s carry the samples);
        // a progressive one indexes every sample.
        let sample_tables = match tables {
            Some(t) => t.tables.clone(),
            None => {
                let empty4 = 0u32.to_be_bytes();
                [
                    full_box(b"stts", 0, 0, &empty4),
                    full_box(b"stsc", 0, 0, &empty4),
                    full_box(b"stsz", 0, 0, &[0u8; 8]),
                    full_box(b"stco", 0, 0, &empty4),
                ]
                .concat()
            }
        };
        let sample_groups = match init {
            TrackInit::H265Tile { region, .. } => tile_region_sample_group(track_id, region),
            _ => Vec::new(),
        };
        mp4_box(b"stbl", &[stsd, sample_tables, sample_groups].concat())
    };
    let dinf = {
        let url = full_box(b"url ", 0, 1, &[]);
        let mut p = Vec::new();
        p.extend_from_slice(&1u32.to_be_bytes());
        p.extend_from_slice(&url);
        let dref = full_box(b"dref", 0, 0, &p);
        mp4_box(b"dinf", &dref)
    };
    let minf = mp4_box(b"minf", &[header, dinf, stbl].concat());
    let mdia = mp4_box(b"mdia", &[mdhd, hdlr, minf].concat());
    // This track's own metadata, which a reader reports on the elementary stream
    // rather than the file (M838).
    let udta = tags
        .and_then(|t| udta_with_tags(t, &[]))
        .unwrap_or_default();
    let tref = track_reference
        .map(|reference| mp4_box(b"tref", &reference))
        .unwrap_or_default();
    mp4_box(b"trak", &[tkhd, tref, edts(edit), mdia, udta].concat())
}

fn track_reference_box(reference_type: &[u8; 4], track_ids: &[u32]) -> Vec<u8> {
    let ids: Vec<u8> = track_ids.iter().flat_map(|id| id.to_be_bytes()).collect();
    mp4_box(reference_type, &ids)
}

// ISO/IEC 14496-15 10.4.2 TileRegionGroupEntry, the default group of every sample through sgpd version 2
fn tile_region_sample_group(track_id: u32, entry: &TileRegionEntry) -> Vec<u8> {
    const TILE_REGION_FLAG: u8 = 0x80;
    // no coding dependency on other tiles of any picture
    const INDEPENDENT: u8 = 1 << 5;
    // no coding dependency on other tiles of the same picture, which holds for every HEVC tile
    const INDEPENDENT_WITHIN_PICTURE: u8 = 2 << 5;
    const FILTERING_DISABLED: u8 = 0x08;
    let region = entry.region;
    let independence = if entry.motion_constrained {
        INDEPENDENT
    } else {
        INDEPENDENT_WITHIN_PICTURE
    };
    let mut flags = TILE_REGION_FLAG | independence;
    if !entry.loop_filter_across_tiles {
        flags |= FILTERING_DISABLED;
    }
    let mut trif = (track_id as u16).to_be_bytes().to_vec();
    trif.push(flags);
    for value in [region.x, region.y, region.width, region.height] {
        trif.extend_from_slice(&(value as u16).to_be_bytes());
    }
    let mut payload = b"trif".to_vec();
    payload.extend_from_slice(&(trif.len() as u32).to_be_bytes()); // default_length
    payload.extend_from_slice(&1u32.to_be_bytes()); // default_group_description_index
    payload.extend_from_slice(&1u32.to_be_bytes()); // entry_count
    payload.extend_from_slice(&trif);
    full_box(b"sgpd", 2, 0, &payload)
}

/// A fragment's `tfhd`. Sample data always follows the `moof`
/// (`default-base-is-moof`, base_data_offset absent), which is what CMAF requires
/// of every track fragment. In CMAF mode the sample description index is stated
/// rather than inherited from the `trex`, so a fragment describes itself.
fn tfhd(track_id: u32, cmaf: bool) -> Vec<u8> {
    let mut p = track_id.to_be_bytes().to_vec();
    if !cmaf {
        return full_box(b"tfhd", 0, 0x020000, &p);
    }
    p.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index
    full_box(b"tfhd", 0, 0x020002, &p)
}

// a run of samples' saiz and senc, which a track whose samples carry no IV or subsample map goes without
struct SampleAuxBoxes {
    saiz: Vec<u8>,
    senc: Vec<u8>,
}

// senc's entries start past its header, version, flags and sample count
const SENC_ENTRIES_AT: usize = BOX_HEADER_LEN + 8;

pub(crate) fn aux_info_sizes_box(sizes: &[u8]) -> Vec<u8> {
    let sample_count = (sizes.len() as u32).to_be_bytes();
    let mut saiz = Vec::new();
    match sizes.first() {
        Some(&size) if sizes.iter().all(|&other| other == size) => {
            saiz.push(size);
            saiz.extend_from_slice(&sample_count);
        }
        _ => {
            // default_sample_info_size 0 means a size per sample follows
            saiz.push(0);
            saiz.extend_from_slice(&sample_count);
            saiz.extend_from_slice(sizes);
        }
    }
    full_box(b"saiz", 0, 0, &saiz)
}

fn sample_aux_boxes(entries: &[&SampleEncryption]) -> Option<SampleAuxBoxes> {
    let aux_info: Vec<Vec<u8>> = entries.iter().map(|entry| entry.aux_info()).collect();
    if aux_info.iter().all(Vec::is_empty) {
        return None;
    }
    let sample_count = (aux_info.len() as u32).to_be_bytes();
    let sizes: Vec<u8> = aux_info.iter().map(|aux| aux.len() as u8).collect();
    // senc flag 2 says every entry carries a subsample map
    let senc_flags = if entries.iter().any(|entry| entry.subsamples.is_some()) {
        2
    } else {
        0
    };
    let senc = full_box(
        b"senc",
        0,
        senc_flags,
        &[sample_count.to_vec(), aux_info.concat()].concat(),
    );
    Some(SampleAuxBoxes {
        saiz: aux_info_sizes_box(&sizes),
        senc,
    })
}

// under key rotation, the fragment's seig sample group entry and the pssh boxes for its key
#[cfg_attr(not(feature = "mp4-cenc"), allow(dead_code))]
pub(crate) struct FragmentKeyGroup {
    seig_entry: Vec<u8>,
    pssh: Vec<u8>,
}

// ISO/IEC 14496-12 8.9: every sample of the traf in the fragment-local seig entry 1
fn seig_group_boxes(group: &FragmentKeyGroup, sample_count: usize) -> Vec<u8> {
    const FIRST_FRAGMENT_LOCAL_ENTRY: u32 = 0x1_0001;
    let mut sbgp = b"seig".to_vec();
    sbgp.extend_from_slice(&1u32.to_be_bytes());
    sbgp.extend_from_slice(&(sample_count as u32).to_be_bytes());
    sbgp.extend_from_slice(&FIRST_FRAGMENT_LOCAL_ENTRY.to_be_bytes());
    // sgpd version 1 states the entry length
    let mut sgpd = b"seig".to_vec();
    sgpd.extend_from_slice(&(group.seig_entry.len() as u32).to_be_bytes());
    sgpd.extend_from_slice(&1u32.to_be_bytes());
    sgpd.extend_from_slice(&group.seig_entry);
    [
        full_box(b"sbgp", 0, 0, &sbgp),
        full_box(b"sgpd", 1, 0, &sgpd),
    ]
    .concat()
}

/// Append one `moof`+`mdat` fragment holding `samples` for `track_id`, with a
/// multi-sample `trun` (a single sample in the default per-AU mode). `tfdt` is the
/// track's decode time at the first sample.
pub(crate) fn av_fragment(
    out: &mut Vec<u8>,
    track_id: u32,
    sequence: u64,
    base_decode_time: u64,
    cmaf: bool,
    samples: &[FragmentSample<'_>],
    key_group: Option<&FragmentKeyGroup>,
) {
    let encryptions: Vec<&SampleEncryption> = samples.iter().filter_map(|s| s.encryption).collect();
    let aux = sample_aux_boxes(&encryptions);
    let moof_pssh = key_group.map_or(&[][..], |group| &group.pssh[..]);
    let build_moof = |data_offset: u32, aux_offset: u32| -> Vec<u8> {
        let mfhd = full_box(b"mfhd", 0, 0, &(sequence as u32).to_be_bytes());
        let tfhd = tfhd(track_id, cmaf);
        let tfdt = full_box(b"tfdt", 1, 0, &base_decode_time.to_be_bytes());
        let trun = {
            let mut p = Vec::new();
            p.extend_from_slice(&(samples.len() as u32).to_be_bytes()); // sample count
            p.extend_from_slice(&data_offset.to_be_bytes());
            let reordered = samples.iter().any(|s| s.composition_offset != 0);
            for s in samples {
                let flags: u32 = if s.is_sync { 0x0200_0000 } else { 0x0101_0000 };
                p.extend_from_slice(&s.duration.to_be_bytes());
                p.extend_from_slice(&(s.bytes.len() as u32).to_be_bytes());
                p.extend_from_slice(&flags.to_be_bytes());
                if reordered {
                    p.extend_from_slice(&s.composition_offset.to_be_bytes());
                }
            }
            // data-offset | duration | size | flags (per sample), plus the
            // composition offset only when a sample is reordered
            let trun_flags = TRUN_FLAGS
                | if reordered {
                    TRUN_COMPOSITION_OFFSET
                } else {
                    0
                };
            full_box(b"trun", 0, trun_flags, &p)
        };
        let mut traf = [tfhd, tfdt, trun].concat();
        if let Some(group) = key_group {
            traf.extend_from_slice(&seig_group_boxes(group, samples.len()));
        }
        if let Some(aux) = &aux {
            traf.extend_from_slice(&aux.saiz);
            traf.extend_from_slice(&full_box(
                b"saio",
                0,
                0,
                &[1u32, aux_offset].map(u32::to_be_bytes).concat(),
            ));
            traf.extend_from_slice(&aux.senc);
        }
        let traf = mp4_box(b"traf", &traf);
        mp4_box(b"moof", &[&mfhd[..], &traf, moof_pssh].concat())
    };
    let moof_len = build_moof(0, 0).len();
    // senc closes the traf and the moof's pssh boxes follow the traf, senc's entries start past its version, flags and sample count
    let aux_offset = aux.as_ref().map_or(0, |aux| {
        moof_len - moof_pssh.len() - aux.senc.len() + SENC_ENTRIES_AT
    });
    let payload_len: usize = samples.iter().map(|s| s.bytes.len()).sum();
    out.reserve(moof_len + BOX_HEADER_LEN + payload_len);
    out.extend_from_slice(&build_moof(
        (moof_len + BOX_HEADER_LEN) as u32,
        aux_offset as u32,
    ));
    put_box_header(out, b"mdat", payload_len);
    for s in samples {
        out.extend_from_slice(s.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aacparse::{asc_from_adts, strip_adts};
    use g2g_core::Dim;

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

    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        let mut v = Vec::new();
        for n in nals {
            v.extend_from_slice(&[0, 0, 0, 1]);
            v.extend_from_slice(n);
        }
        v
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

    fn h264_caps(w: u32, h: u32) -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: g2g_core::Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    #[cfg(feature = "metadata")]
    #[tokio::test]
    async fn fragmented_mp4_uses_each_raw_tracks_first_crop() {
        let caps = crate::uncompressedvideo::raw_video_caps(
            g2g_core::RawVideoFormat::Gray8,
            Dim::Fixed(16),
            Dim::Fixed(8),
            Rate::Any,
            PixelAspect::Any,
        );
        let mut mux = Mp4MuxN::new(2);
        mux.configure_liveness(true);
        for input in 0..2 {
            mux.configure_pipeline(input, &caps).unwrap();
        }
        let crops = [
            CropRectangle {
                left: 4,
                top: 1,
                width: 9,
                height: 6,
            },
            CropRectangle {
                left: 1,
                top: 3,
                width: 10,
                height: 3,
            },
        ];
        let cropped_frame = |rectangle| {
            let mut frame = crate::testutil::frame(alloc::vec![0; 16 * 8]);
            frame.timing.pts_ns = 0;
            frame.meta.attach(CropMeta { rectangle });
            PipelinePacket::DataFrame(frame)
        };
        let mut sink = CaptureSink::default();
        mux.process(0, cropped_frame(crops[0]), &mut sink)
            .await
            .unwrap();
        assert!(
            sink.bytes.is_empty(),
            "the second video track has yet to start"
        );
        mux.process(0, cropped_frame(crops[1]), &mut sink)
            .await
            .unwrap();
        mux.process(1, cropped_frame(crops[1]), &mut sink)
            .await
            .unwrap();
        let tracks = crate::fmp4::parse_all_tracks(&sink.bytes).unwrap();
        assert_eq!(tracks.len(), crops.len());
        for (track, crop) in tracks.iter().zip(crops) {
            assert_eq!(track.clean_aperture, Some(crop));
        }
    }

    /// Count `moof` fragment boxes and sum every `trun`'s sample count.
    fn moof_and_sample_count(bytes: &[u8]) -> (usize, u64) {
        let moofs = bytes.windows(4).filter(|w| *w == b"moof").count();
        let mut samples = 0u64;
        for (i, w) in bytes.windows(4).enumerate() {
            if w == b"trun" {
                let off = i + 8; // [..'trun'][version+flags:4][sample_count:4]
                if off + 4 <= bytes.len() {
                    samples += u32::from_be_bytes([
                        bytes[off],
                        bytes[off + 1],
                        bytes[off + 2],
                        bytes[off + 3],
                    ]) as u64;
                }
            }
        }
        (moofs, samples)
    }

    /// The `fragment-duration` knob is honored on the fan-in muxer (the `name=m`
    /// shape): access units batch into
    /// keyframe-aligned multi-sample fragments, versus one fragment per AU by
    /// default. Set via `set_property`, the path `parse_launch` uses.
    #[tokio::test]
    async fn fragment_duration_property_batches_on_the_fan_in_muxer() {
        let sps = [0x67u8, 0x42, 0x00, 0x1e, 0x88];
        let pps = [0x68u8, 0xce, 0x3c, 0x80];
        let idr = [0x65u8, 0x88, 0x84, 0x00];
        let key = annexb(&[&sps, &pps, &idr]);
        let inter = || annexb(&[&[0x41u8, 0x9a, 0x00]]);
        let aus = [key.clone(), inter(), inter(), inter(), inter(), key.clone()];

        // Batched: a 10 ms target (frames are ~33 ms) closes the fragment at the
        // next IDR, so AU0..AU4 form one fragment and AU5 the next (flushed at EOS).
        let mut mux = Mp4MuxN::new(1);
        mux.set_property("fragment-duration", PropValue::Uint(10))
            .unwrap();
        assert_eq!(
            mux.get_property("fragment-duration"),
            Some(PropValue::Uint(10))
        );
        mux.configure_pipeline(0, &h264_caps(320, 240)).unwrap();
        let mut sink = CaptureSink::default();
        for (i, au) in aus.iter().enumerate() {
            mux.process(0, frame(au.clone(), i as u64 * 33_333_333), &mut sink)
                .await
                .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        let (moofs, samples) = moof_and_sample_count(&sink.bytes);
        assert_eq!(
            moofs, 2,
            "six AUs batch into two keyframe-aligned fragments"
        );
        assert_eq!(samples, 6, "every access unit is preserved as a sample");

        // Default (per-AU): one fragment per access unit, byte-for-byte as before.
        let mut mux0 = Mp4MuxN::new(1);
        mux0.configure_pipeline(0, &h264_caps(320, 240)).unwrap();
        let mut sink0 = CaptureSink::default();
        for (i, au) in aus.iter().enumerate() {
            mux0.process(0, frame(au.clone(), i as u64 * 33_333_333), &mut sink0)
                .await
                .unwrap();
        }
        mux0.process(0, PipelinePacket::Eos, &mut sink0)
            .await
            .unwrap();
        let (moofs0, samples0) = moof_and_sample_count(&sink0.bytes);
        assert_eq!(moofs0, 6, "per-AU mode emits one fragment per access unit");
        assert_eq!(samples0, 6);
    }

    /// A fragment with a reordered sample writes the per-sample composition
    /// offset (and says so in the `trun` flags); one without stays offset-free.
    #[test]
    fn trun_carries_composition_offsets_only_for_reordered_samples() {
        use crate::fmp4::parse_trun;
        use crate::mp4box::find_box;
        let payload = [9u8, 9, 9, 9];
        let offsets_of = |composition_offsets: &[u32]| {
            let samples: Vec<FragmentSample<'_>> = composition_offsets
                .iter()
                .map(|&composition_offset| FragmentSample {
                    encryption: None,
                    bytes: &payload,
                    duration: 3000,
                    is_sync: false,
                    composition_offset,
                })
                .collect();
            let mut fragment = Vec::new();
            av_fragment(&mut fragment, 1, 1, 0, false, &samples, None);
            let moof_len = u32::from_be_bytes(fragment[..4].try_into().unwrap()) as usize;
            let moof = &fragment[BOX_HEADER_LEN..moof_len];
            let trun = find_box(find_box(moof, b"traf").unwrap(), b"trun").unwrap();
            let flags = u32::from_be_bytes(trun[..4].try_into().unwrap()) & 0x00FF_FFFF;
            let parsed: Vec<i64> =
                parse_trun(trun, crate::fmp4::SampleDefaults::default(), fragment.len())
                    .unwrap()
                    .iter()
                    .map(|s| s.composition_offset)
                    .collect();
            (flags, parsed)
        };
        assert_eq!(offsets_of(&[0, 0]), (TRUN_FLAGS, Vec::from([0, 0])));
        assert_eq!(
            offsets_of(&[6000, 0, 3000]),
            (
                TRUN_FLAGS | TRUN_COMPOSITION_OFFSET,
                Vec::from([6000, 0, 3000])
            )
        );
    }

    #[test]
    fn trun_data_offset_points_at_the_mdat_payload() {
        let payload = [9u8, 9, 9, 9];
        let sample = FragmentSample {
            encryption: None,
            bytes: &payload,
            duration: 3000,
            is_sync: true,
            composition_offset: 0,
        };
        let mut fragment = Vec::new();
        av_fragment(&mut fragment, 1, 1, 0, false, &[sample], None);
        let moof_len = u32::from_be_bytes(fragment[..4].try_into().unwrap()) as usize;
        let payload_at = moof_len + BOX_HEADER_LEN;
        assert_eq!(&fragment[payload_at..], &payload);
        // trun: [size][type][version+flags][sample_count][data_offset]
        let trun = fragment.windows(4).position(|w| w == b"trun").unwrap();
        let data_offset =
            u32::from_be_bytes(fragment[trun + 12..trun + 16].try_into().unwrap()) as usize;
        assert_eq!(data_offset, payload_at);
    }

    #[test]
    fn asc_from_adts_recovers_lc_params() {
        // 48 kHz (index 3), stereo (2), LC: byte2 = (1<<6)|(3<<2) = 0x4C, byte3 high
        // 2 bits = channel 2 -> 0x80.
        let adts = [0xFF, 0xF1, 0x4C, 0x80, 0x00, 0x00, 0x00, 0xDE, 0xAD];
        let asc = asc_from_adts(&adts).expect("valid adts");
        // ASC: AOT=2(00010), srIndex=3(0011), chan=2(0010), pad.
        // byte0 = (2<<3)|(3>>1) = 0x10|0x01 = 0x11; byte1 = ((3&1)<<7)|(2<<3) = 0x80|0x10 = 0x90.
        assert_eq!(asc, [0x11, 0x90]);
    }

    #[test]
    fn strip_adts_removes_7_byte_header() {
        let adts = [0xFF, 0xF1, 0x4C, 0x80, 0x00, 0x00, 0x00, 0xAA, 0xBB];
        assert_eq!(strip_adts(&adts), &[0xAA, 0xBB]);
        // a non-ADTS payload is returned unchanged
        assert_eq!(strip_adts(&[1, 2, 3]), &[1, 2, 3]);
    }

    #[test]
    fn moov_has_two_traks_and_two_trex() {
        let tracks = [
            Some(TrackInit::Video {
                codec: VideoCodec::H264,
                geometry: VideoGeometry {
                    width: 320,
                    height: 240,
                    pixel_aspect: PixelAspect::Any,
                },
                param_sets: alloc::vec![
                    alloc::vec![0x67, 0x42, 0x00, 0x1e],
                    alloc::vec![0x68, 0xce]
                ],
                colorimetry: Colorimetry::UNKNOWN,
                dolby_vision: None,
            }),
            Some(TrackInit::Audio(AudioTrackInit {
                format: AudioFormat::Aac,
                params: AudioTrackParams {
                    channels: 2,
                    sample_rate: 48000,
                },
                config: alloc::vec![0x11, 0x90],
            })),
        ];
        let moov = av_moov(&tracks, None, &MoovMetadata::default(), &[]);
        let count = |needle: &[u8]| moov.windows(4).filter(|w| *w == needle).count();
        assert_eq!(count(b"trak"), 2, "one trak per track");
        assert_eq!(count(b"trex"), 2, "one trex per track");
        assert_eq!(count(b"avcC"), 1, "video sample entry");
        assert_eq!(count(b"esds"), 1, "audio sample entry");
        assert_eq!(count(b"soun"), 1);
        assert_eq!(count(b"vide"), 1);
    }

    #[test]
    fn track_language_and_orientation_round_trip_through_the_track_headers() {
        use g2g_core::meta::Orientation;
        use g2g_core::Tag;
        let tracks = [
            Some(TrackInit::Video {
                codec: VideoCodec::H264,
                geometry: VideoGeometry {
                    width: 320,
                    height: 240,
                    pixel_aspect: PixelAspect::Any,
                },
                param_sets: alloc::vec![
                    alloc::vec![0x67, 0x42, 0x00, 0x1e],
                    alloc::vec![0x68, 0xce]
                ],
                colorimetry: Colorimetry::UNKNOWN,
                dolby_vision: None,
            }),
            Some(TrackInit::Audio(AudioTrackInit {
                format: AudioFormat::Aac,
                params: AudioTrackParams {
                    channels: 2,
                    sample_rate: 48000,
                },
                config: alloc::vec![0x11, 0x90],
            })),
        ];
        let metadata = MoovMetadata {
            global: [
                Tag::Language("deu".into()),
                Tag::ImageOrientation(Orientation::Rotate180),
            ]
            .into_iter()
            .collect(),
            per_track: alloc::vec![
                [
                    Tag::Language("fra".into()),
                    Tag::ImageOrientation(Orientation::Rotate90Cw),
                ]
                .into_iter()
                .collect(),
                TagList::new(),
            ],
            ..MoovMetadata::default()
        };
        let moov = av_moov(&tracks, None, &metadata, &[]);
        let parsed = crate::fmp4::parse_all_tracks(&moov).unwrap();
        let has = |track: usize, tag: &Tag| parsed[track].tags.tags().contains(tag);
        assert!(has(0, &Tag::Language("fra".into())));
        assert!(has(0, &Tag::ImageOrientation(Orientation::Rotate90Cw)));
        assert!(
            has(1, &Tag::Language("deu".into())),
            "the file-wide language fills a track that names none"
        );
        assert!(
            !parsed[1]
                .tags
                .tags()
                .iter()
                .any(|tag| matches!(tag, Tag::ImageOrientation(_))),
            "only video tracks turn"
        );
    }

    #[test]
    fn empty_leading_pad_keeps_track_id_aligned() {
        // Pad slot 0 produced no AU; the audio pad sits in slot 1, so its trak
        // and trex must carry track_ID 2 to match the fragments emit_au writes.
        let tracks = [
            None,
            Some(TrackInit::Audio(AudioTrackInit {
                format: AudioFormat::Aac,
                params: AudioTrackParams {
                    channels: 2,
                    sample_rate: 48000,
                },
                config: alloc::vec![0x11, 0x90],
            })),
        ];
        let moov = av_moov(&tracks, None, &MoovMetadata::default(), &[]);
        let count = |needle: &[u8]| moov.windows(4).filter(|w| *w == needle).count();
        assert_eq!(count(b"trak"), 1, "only the non-empty pad gets a trak");
        assert_eq!(count(b"trex"), 1);
        let trex = moov.windows(4).position(|w| w == b"trex").unwrap();
        let track_id = u32::from_be_bytes(moov[trex + 8..trex + 12].try_into().unwrap());
        assert_eq!(
            track_id, 2,
            "slot-1 pad keeps track_ID 2 despite the empty slot 0"
        );
    }

    #[test]
    fn opus_track_writes_an_opus_sample_entry_with_dops() {
        let tracks = [Some(TrackInit::Audio(AudioTrackInit {
            format: AudioFormat::Opus,
            params: AudioTrackParams {
                channels: 2,
                sample_rate: 48000,
            },
            config: Vec::new(),
        }))];
        let moov = av_moov(&tracks, None, &MoovMetadata::default(), &[]);
        let count = |needle: &[u8]| moov.windows(needle.len()).filter(|w| *w == needle).count();
        assert_eq!(count(b"Opus"), 1, "Opus sample entry");
        assert_eq!(count(b"dOps"), 1, "OpusSpecificBox");
        assert_eq!(count(b"esds"), 0, "no AAC descriptor for an Opus track");
        assert_eq!(count(b"soun"), 1, "sound handler");
        // With no in-band header the dOps declares libopus' lookahead, and the
        // edit list skips exactly that much media.
        let dops = moov.windows(4).position(|w| w == b"dOps").unwrap();
        assert_eq!(
            u16::from_be_bytes([moov[dops + 6], moov[dops + 7]]),
            OPUS_ENCODER_PRE_SKIP,
            "synthesized PreSkip"
        );
        assert_eq!(count(b"elst"), 1, "edit list on the Opus track");
        let elst = moov.windows(4).position(|w| w == b"elst").unwrap();
        assert_eq!(
            u32::from_be_bytes(moov[elst + 16..elst + 20].try_into().unwrap()),
            u32::from(OPUS_ENCODER_PRE_SKIP),
            "elst media_time is the pre-skip"
        );
    }

    /// An in-band `OpusHead` is the authority: its pre-skip reaches the `dOps`
    /// and the edit list instead of the synthesized fallback.
    #[test]
    fn an_in_band_opus_head_sets_the_dops_pre_skip() {
        let mut head = Vec::from(*b"OpusHead");
        head.extend_from_slice(&[1, 2]); // version, channels
        head.extend_from_slice(&666u16.to_le_bytes()); // pre-skip
        head.extend_from_slice(&48_000u32.to_le_bytes());
        head.extend_from_slice(&[0, 0, 0]); // output gain, mapping family
        let tracks = [Some(TrackInit::Audio(AudioTrackInit {
            format: AudioFormat::Opus,
            params: AudioTrackParams {
                channels: 2,
                sample_rate: 48000,
            },
            config: head,
        }))];
        let moov = av_moov(&tracks, None, &MoovMetadata::default(), &[]);
        let dops = moov.windows(4).position(|w| w == b"dOps").unwrap();
        assert_eq!(
            u16::from_be_bytes([moov[dops + 6], moov[dops + 7]]),
            666,
            "the header's pre-skip, not the fallback"
        );
        let elst = moov.windows(4).position(|w| w == b"elst").unwrap();
        assert_eq!(
            u32::from_be_bytes(moov[elst + 16..elst + 20].try_into().unwrap()),
            666,
            "the elst follows the header"
        );
    }

    #[test]
    fn vp9_track_writes_a_vp09_sample_entry_with_vpcc() {
        let tracks = [Some(TrackInit::Video {
            codec: VideoCodec::Vp9,
            geometry: VideoGeometry {
                width: 320,
                height: 240,
                pixel_aspect: PixelAspect::Any,
            },
            param_sets: alloc::vec![VP8_VPCC_RECORD.to_vec()],
            colorimetry: Colorimetry::UNKNOWN,
            dolby_vision: None,
        })];
        let moov = av_moov(&tracks, None, &MoovMetadata::default(), &[]);
        let count = |needle: &[u8]| moov.windows(needle.len()).filter(|w| *w == needle).count();
        assert_eq!(count(b"vp09"), 1, "VP9 sample entry");
        assert_eq!(count(b"vpcC"), 1, "VPCodecConfigurationBox");
        assert_eq!(count(b"avcC"), 0, "no avcC for a VP9 track");
        assert_eq!(count(b"vide"), 1, "video handler");
    }

    /// The top-level 4ccs of `file`, in order.
    fn top_level_boxes(file: &[u8]) -> Vec<[u8; 4]> {
        let mut out = Vec::new();
        let mut at = 0usize;
        while at + 8 <= file.len() {
            let size = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
            if size < 8 || at + size > file.len() {
                break;
            }
            out.push(file[at + 4..at + 8].try_into().unwrap());
            at += size;
        }
        out
    }

    /// The payload of the first box named `fourcc`, or `None`.
    fn box_payload<'a>(file: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
        let at = file.windows(4).position(|w| w == fourcc)?;
        let size = u32::from_be_bytes(file[at - 4..at].try_into().unwrap()) as usize;
        file.get(at + 4..at - 4 + size)
    }

    /// Six H.264 access units (two IDRs, four inter frames) through the muxer in
    /// the given layout.
    async fn mux_six_aus(fragmented: bool) -> Vec<u8> {
        mux_six_aus_faststart(fragmented, false).await
    }

    async fn mux_six_aus_faststart(fragmented: bool, faststart: bool) -> Vec<u8> {
        let sps = [0x67u8, 0x42, 0x00, 0x1e, 0x88];
        let pps = [0x68u8, 0xce, 0x3c, 0x80];
        let idr = [0x65u8, 0x88, 0x84, 0x00];
        let key = annexb(&[&sps, &pps, &idr]);
        let inter = || annexb(&[&[0x41u8, 0x9a, 0x00]]);
        let aus = [key.clone(), inter(), inter(), inter(), inter(), key];

        let mut mux = Mp4MuxN::new(1)
            .with_fragmented(fragmented)
            .with_faststart(faststart);
        mux.configure_pipeline(0, &h264_caps(320, 240)).unwrap();
        let mut sink = CaptureSink::default();
        for (i, au) in aus.iter().enumerate() {
            mux.process(0, frame(au.clone(), i as u64 * 33_333_333), &mut sink)
                .await
                .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        sink.bytes
    }

    async fn mux_h264_resized_mid_stream(fragmented: bool) -> Vec<u8> {
        let pps = [0x68u8, 0xce, 0x3c, 0x80];
        let idr = [0x65u8, 0x88, 0x84, 0x00];
        let inter = || annexb(&[&[0x41u8, 0x9a, 0x00]]);
        let mut mux = Mp4MuxN::new(1).with_fragmented(fragmented);
        let mut sink = CaptureSink::default();
        let mut pts_ns = 0;
        for (caps, sps) in [
            (h264_caps(320, 240), [0x67u8, 0x42, 0x00, 0x1e, 0x88]),
            (h264_caps(640, 480), [0x67u8, 0x42, 0x00, 0x1f, 0x88]),
        ] {
            mux.configure_pipeline(0, &caps).unwrap();
            mux.process(0, PipelinePacket::CapsChanged(caps), &mut sink)
                .await
                .unwrap();
            for au in [annexb(&[&sps, &pps, &idr]), inter()] {
                mux.process(0, frame(au, pts_ns), &mut sink).await.unwrap();
                pts_ns += 33_333_333;
            }
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        sink.bytes
    }

    fn visual_sample_entry_sizes(moov: &[u8]) -> Vec<(u16, u16)> {
        let stsd = crate::mp4box::find_path(moov, &[b"trak", b"mdia", b"minf", b"stbl", b"stsd"])
            .expect("the track has an stsd");
        let count = u32::from_be_bytes(stsd[4..8].try_into().unwrap());
        let mut at = 8;
        let mut sizes = Vec::new();
        for _ in 0..count {
            let entry_size = u32::from_be_bytes(stsd[at..at + 4].try_into().unwrap()) as usize;
            let width = u16::from_be_bytes(stsd[at + 32..at + 34].try_into().unwrap());
            let height = u16::from_be_bytes(stsd[at + 34..at + 36].try_into().unwrap());
            sizes.push((width, height));
            at += entry_size;
        }
        sizes
    }

    #[tokio::test]
    async fn a_progressive_file_switches_sample_entry_where_the_resolution_changes() {
        let file = mux_h264_resized_mid_stream(false).await;
        let moov = crate::mp4box::find_box(&file, b"moov").unwrap();
        assert_eq!(visual_sample_entry_sizes(moov), [(320, 240), (640, 480)]);
        let stsc =
            crate::mp4box::find_path(moov, &[b"trak", b"mdia", b"minf", b"stbl", b"stsc"]).unwrap();
        let entries: Vec<[u32; 3]> = stsc[8..]
            .as_chunks::<12>()
            .0
            .iter()
            .map(|entry| {
                core::array::from_fn(|field| {
                    u32::from_be_bytes(entry[field * 4..field * 4 + 4].try_into().unwrap())
                })
            })
            .collect();
        // first chunk, samples per chunk, sample description index
        assert_eq!(entries, [[1, 1, 1], [3, 1, 2]]);
    }

    #[tokio::test]
    async fn a_fragmented_stream_starts_a_new_init_segment_where_the_resolution_changes() {
        let file = mux_h264_resized_mid_stream(true).await;
        assert_eq!(
            top_level_boxes(&file),
            [
                *b"ftyp", *b"moov", *b"moof", *b"mdat", *b"moof", *b"mdat", *b"ftyp", *b"moov",
                *b"moof", *b"mdat", *b"moof", *b"mdat"
            ]
        );
        let moov_sizes: Vec<Vec<(u16, u16)>> = crate::mp4box::boxes(&file)
            .filter(|(kind, _)| *kind == b"moov")
            .map(|(_, moov)| visual_sample_entry_sizes(moov))
            .collect();
        assert_eq!(moov_sizes, [[(320, 240)], [(640, 480)]]);
    }

    async fn mux_aac_layout_change(fragmented: bool) -> Result<Vec<u8>, G2gError> {
        const AAC_LC_PROFILE: u8 = 1;
        let layouts = [(2u8, 48_000u32, 3u8), (1, 44_100, 4)];
        let mut mux = Mp4MuxN::new(1).with_fragmented(fragmented);
        let mut sink = CaptureSink::default();
        let mut pts_ns = 0;
        for (channels, sample_rate, sampling_frequency_index) in layouts {
            let caps = Caps::Audio {
                format: AudioFormat::Aac,
                channels,
                sample_rate,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            };
            mux.configure_pipeline(0, &caps)?;
            for _ in 0..2 {
                let frame_bytes = crate::aacparse::adts_frame(
                    AAC_LC_PROFILE,
                    sampling_frequency_index,
                    channels,
                    &[0x21, 0x10, 0x05],
                )
                .unwrap();
                mux.process(0, frame(frame_bytes, pts_ns), &mut sink)
                    .await?;
                pts_ns += 1024 * 1_000_000_000 / u64::from(sample_rate);
            }
        }
        mux.process(0, PipelinePacket::Eos, &mut sink).await?;
        Ok(sink.bytes)
    }

    #[tokio::test]
    async fn a_fragmented_stream_starts_a_new_init_segment_where_the_audio_layout_changes() {
        let file = mux_aac_layout_change(true).await.unwrap();
        let moovs: Vec<&[u8]> = crate::mp4box::boxes(&file)
            .filter(|(kind, _)| *kind == b"moov")
            .map(|(_, moov)| moov)
            .collect();
        let audio_layouts: Vec<(u16, u32)> = moovs
            .iter()
            .map(|moov| {
                let stsd =
                    crate::mp4box::find_path(moov, &[b"trak", b"mdia", b"minf", b"stbl", b"stsd"])
                        .unwrap();
                let entry = &stsd[8..];
                let channels = u16::from_be_bytes(entry[24..26].try_into().unwrap());
                let rate = u32::from(u16::from_be_bytes(entry[32..34].try_into().unwrap()));
                (channels, rate)
            })
            .collect();
        assert_eq!(audio_layouts, [(2, 48_000), (1, 44_100)]);
        // the first fragment after the change starts at two 48 kHz frames, in 44.1 kHz ticks
        let second_moov_at = file
            .windows(4)
            .enumerate()
            .filter(|(_, window)| *window == b"moov")
            .nth(1)
            .unwrap()
            .0;
        let tfdt_at = second_moov_at
            + file[second_moov_at..]
                .windows(4)
                .position(|window| window == b"tfdt")
                .unwrap();
        let version = file[tfdt_at + 4];
        assert_eq!(version, 1);
        let base_decode_time =
            u64::from_be_bytes(file[tfdt_at + 8..tfdt_at + 16].try_into().unwrap());
        let two_frames_ns = 2 * 1024 * 1_000_000_000 / 48_000;
        assert_eq!(base_decode_time, ns_to_ticks(two_frames_ns, 44_100));
    }

    #[tokio::test]
    async fn a_progressive_file_refuses_an_audio_layout_change() {
        assert!(matches!(
            mux_aac_layout_change(false).await,
            Err(G2gError::CapsMismatch)
        ));
    }

    #[tokio::test]
    async fn a_progressive_raw_track_switches_sample_entry_where_the_resolution_changes() {
        let raw_caps = |width| {
            crate::uncompressedvideo::raw_video_caps(
                g2g_core::RawVideoFormat::Gray8,
                Dim::Fixed(width),
                Dim::Fixed(8),
                Rate::Any,
                PixelAspect::Any,
            )
        };
        let mut mux = Mp4MuxN::new(1).with_fragmented(false);
        let mut sink = CaptureSink::default();
        let mut pts_ns = 0;
        for width in [16u32, 32] {
            mux.configure_pipeline(0, &raw_caps(width)).unwrap();
            for _ in 0..2 {
                let picture = alloc::vec![0; width as usize * 8];
                mux.process(0, frame(picture, pts_ns), &mut sink)
                    .await
                    .unwrap();
                pts_ns += 33_333_333;
            }
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        let moov = crate::mp4box::find_box(&sink.bytes, b"moov").unwrap();
        assert_eq!(visual_sample_entry_sizes(moov), [(16, 8), (32, 8)]);
    }

    #[cfg(feature = "std")]
    #[tokio::test]
    #[ignore = "needs gst-launch-1.0, writes temp files"]
    async fn gst_qtdemux_reads_our_language_and_orientation() {
        use g2g_core::meta::Orientation;
        use g2g_core::Tag;
        let sps = [0x67u8, 0x42, 0x00, 0x1e, 0x88];
        let pps = [0x68u8, 0xce, 0x3c, 0x80];
        let idr = [0x65u8, 0x88, 0x84, 0x00];
        let tags = [
            Tag::Language("fra".into()),
            Tag::ImageOrientation(Orientation::Rotate90Cw),
        ]
        .into_iter()
        .collect();
        let mut mux = Mp4MuxN::new(1)
            .with_fragmented(false)
            .with_track_tags(0, tags);
        mux.configure_pipeline(0, &h264_caps(320, 240)).unwrap();
        let mut sink = CaptureSink::default();
        mux.process(0, frame(annexb(&[&sps, &pps, &idr]), 0), &mut sink)
            .await
            .unwrap();
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        let dir = std::env::temp_dir().join("g2g-mp4-orientation-to-gst");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("g2g.mp4");
        std::fs::write(&file, &sink.bytes).unwrap();
        let src = alloc::format!("location={}", file.display());
        let printed =
            crate::testutil::gst_launch(&["-t", "filesrc", &src, "!", "qtdemux", "!", "fakesink"]);
        assert!(
            printed.contains("image orientation: rotate-90"),
            "{printed}"
        );
        // gst prints the ISO 639-1 form of the code
        assert!(printed.contains("language code: fr"), "{printed}");
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore = "needs gst-launch-1.0 with x264enc, writes temp files"]
    fn we_read_gst_qtmux_language_and_orientation() {
        use g2g_core::meta::Orientation;
        use g2g_core::Tag;
        let dir = std::env::temp_dir().join("g2g-mp4-orientation-from-gst");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("gst.mp4");
        let sink = alloc::format!("location={}", file.display());
        crate::testutil::gst_launch(&[
            "-q",
            "videotestsrc",
            "num-buffers=3",
            "!",
            "video/x-raw,width=64,height=48",
            "!",
            "x264enc",
            "!",
            "taginject",
            "tags=image-orientation=flip-rotate-90,language-code=fra",
            "!",
            "mp4mux",
            "!",
            "filesink",
            &sink,
        ]);
        let tracks = crate::fmp4::parse_all_tracks(&std::fs::read(&file).unwrap()).unwrap();
        let tags = tracks[0].tags.tags();
        assert!(tags.contains(&Tag::Language("fra".into())), "{tags:?}");
        assert!(
            tags.contains(&Tag::ImageOrientation(Orientation::Transverse)),
            "{tags:?}"
        );
    }

    /// The progressive layout is `ftyp` + one `mdat` + a `moov` with real sample
    /// tables and no `mvex`; the fragmented default is unchanged.
    #[tokio::test]
    async fn progressive_writes_ftyp_mdat_moov_with_real_sample_tables() {
        let file = mux_six_aus(false).await;
        let boxes = top_level_boxes(&file);
        assert_eq!(
            boxes,
            alloc::vec![*b"ftyp", *b"mdat", *b"moov"],
            "one mdat between the brands and the index"
        );
        let count = |needle: &[u8]| file.windows(needle.len()).filter(|w| *w == needle).count();
        assert_eq!(count(b"moof"), 0, "no fragments");
        assert_eq!(count(b"mvex"), 0, "and nothing announcing any");
        for table in [b"stts", b"stsc", b"stsz", b"stco", b"stss"] {
            assert_eq!(
                count(table),
                1,
                "one {} table",
                core::str::from_utf8(table).unwrap()
            );
        }
        assert_eq!(count(b"ctts"), 0, "pts == dts, so no composition offsets");

        // stsz: six samples, none empty.
        let stsz = box_payload(&file, b"stsz").expect("stsz");
        assert_eq!(
            u32::from_be_bytes(stsz[8..12].try_into().unwrap()),
            6,
            "every access unit is indexed"
        );
        // stss: the two IDRs are the sync samples (1-based).
        let stss = box_payload(&file, b"stss").expect("stss");
        assert_eq!(u32::from_be_bytes(stss[4..8].try_into().unwrap()), 2);
        assert_eq!(u32::from_be_bytes(stss[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_be_bytes(stss[12..16].try_into().unwrap()), 6);
        // The movie lasts six 33.3 ms frames: 3000 ticks each at 90 kHz, so
        // 200 ms in the 1 kHz movie timescale.
        let mvhd = box_payload(&file, b"mvhd").expect("mvhd");
        assert_eq!(u32::from_be_bytes(mvhd[16..20].try_into().unwrap()), 200);

        // Sample bytes really live where stco says they do: the first chunk
        // offset lands on the first sample's AVCC length prefix.
        let stco = box_payload(&file, b"stco").expect("stco");
        let first = u32::from_be_bytes(stco[8..12].try_into().unwrap()) as usize;
        let first_len = u32::from_be_bytes(stsz[12..16].try_into().unwrap()) as usize;
        assert_eq!(
            u32::from_be_bytes(file[first..first + 4].try_into().unwrap()) as usize,
            5,
            "the first sample starts with its SPS's 4-byte AVCC length"
        );
        assert!(first + first_len <= file.len(), "the sample is in the file");

        // The default is untouched.
        let frag = mux_six_aus(true).await;
        assert!(
            frag.windows(4).any(|w| w == b"moof"),
            "the fragmented default still writes fragments"
        );
        assert_eq!(
            top_level_boxes(&frag)[..2],
            [*b"ftyp", *b"moov"],
            "and still leads with the init segment"
        );
    }

    /// Faststart: the same progressive file with its `moov` ahead of the
    /// `mdat`, every chunk offset shifted by the `moov`'s own size so the sample
    /// bytes are still where `stco` points.
    #[tokio::test]
    async fn faststart_moves_the_moov_ahead_of_the_mdat() {
        let file = mux_six_aus_faststart(false, true).await;
        assert_eq!(
            top_level_boxes(&file),
            alloc::vec![*b"ftyp", *b"moov", *b"mdat"],
            "the index precedes the media"
        );

        let plain = mux_six_aus_faststart(false, false).await;
        assert_eq!(file.len(), plain.len(), "the same boxes, reordered");

        // Every sample really lives at its stco offset: the first one starts
        // with its SPS's 4-byte AVCC length, and the last ends the file.
        let stco = box_payload(&file, b"stco").expect("stco");
        let stsz = box_payload(&file, b"stsz").expect("stsz");
        let count = u32::from_be_bytes(stsz[8..12].try_into().unwrap()) as usize;
        assert_eq!(count, 6);
        let mut end = 0usize;
        for i in 0..count {
            let off = u32::from_be_bytes(stco[8 + i * 4..12 + i * 4].try_into().unwrap()) as usize;
            let len = u32::from_be_bytes(stsz[12 + i * 4..16 + i * 4].try_into().unwrap()) as usize;
            if i > 0 {
                assert_eq!(off, end, "samples are packed in mdat order");
            }
            end = off + len;
        }
        assert_eq!(end, file.len(), "the last sample ends the file");

        // The shift is exactly the moov's size: the moov-at-end file's first
        // offset plus the moov length is the faststart file's first offset.
        let first = u32::from_be_bytes(stco[8..12].try_into().unwrap());
        let plain_stco = box_payload(&plain, b"stco").expect("plain stco");
        let plain_first = u32::from_be_bytes(plain_stco[8..12].try_into().unwrap());
        let moov_len = box_payload(&file, b"moov").expect("moov").len() as u32 + 8;
        assert_eq!(first, plain_first + moov_len);
        assert_eq!(
            u32::from_be_bytes(file[first as usize..first as usize + 4].try_into().unwrap()),
            5,
            "the first sample starts with its SPS's 4-byte AVCC length"
        );

        // A fragmented file's moov already leads, so faststart changes nothing.
        assert_eq!(
            mux_six_aus_faststart(true, true).await,
            mux_six_aus_faststart(true, false).await,
            "the fragmented layout is untouched"
        );
    }

    /// A stream whose frames decode before they present gets a `ctts`, one
    /// run-length entry for the constant offset.
    #[tokio::test]
    async fn progressive_writes_ctts_when_decode_leads_presentation() {
        let idr = annexb(&[
            &[0x67u8, 0x42, 0x00, 0x1e, 0x88],
            &[0x68u8, 0xce],
            &[0x65u8, 0x88],
        ]);
        let mut mux = Mp4MuxN::new(1).with_fragmented(false);
        mux.configure_pipeline(0, &h264_caps(320, 240)).unwrap();
        let mut sink = CaptureSink::default();
        for i in 0..3u64 {
            let pts = 100_000_000 + i * 33_333_333;
            let packet = PipelinePacket::DataFrame(Frame::from_system_bytes(
                idr.clone(),
                FrameTiming {
                    pts_ns: pts,
                    // Two frames of reorder delay.
                    dts_ns: pts - 66_666_666,
                    ..FrameTiming::default()
                },
                0,
            ));
            mux.process(0, packet, &mut sink).await.unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        let ctts = box_payload(&sink.bytes, b"ctts").expect("ctts written");
        assert_eq!(ctts.first(), Some(&0), "version 0, unsigned offsets");
        assert_eq!(
            u32::from_be_bytes(ctts[4..8].try_into().unwrap()),
            1,
            "one run covers the constant offset"
        );
        assert_eq!(u32::from_be_bytes(ctts[8..12].try_into().unwrap()), 3);
        assert_eq!(
            u32::from_be_bytes(ctts[12..16].try_into().unwrap()),
            ns_to_ticks(66_666_666, VIDEO_TIMESCALE) as u32,
            "pts - dts in the video timescale"
        );
    }

    #[tokio::test]
    async fn a_reordered_stream_without_durations_steps_its_decode_times_evenly() {
        const FRAME_NS: u64 = 40_000_000;
        // I P B B P B B in decode order, presenting two frames after they decode
        let presentation_ranks = [0u64, 3, 1, 2, 6, 4, 5];
        let idr = annexb(&[
            &[0x67u8, 0x42, 0x00, 0x1e, 0x88],
            &[0x68u8, 0xce],
            &[0x65u8, 0x88],
        ]);
        let mut mux = Mp4MuxN::new(1).with_fragmented(false);
        mux.configure_pipeline(0, &h264_caps(320, 240)).unwrap();
        let mut sink = CaptureSink::default();
        for (decode_index, rank) in (0u64..).zip(presentation_ranks) {
            let packet = PipelinePacket::DataFrame(Frame::from_system_bytes(
                idr.clone(),
                FrameTiming {
                    pts_ns: (rank + 2) * FRAME_NS,
                    dts_ns: decode_index * FRAME_NS,
                    ..FrameTiming::default()
                },
                0,
            ));
            mux.process(0, packet, &mut sink).await.unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        let stts = box_payload(&sink.bytes, b"stts").expect("stts written");
        let (entries, _) = stts[8..].as_chunks::<8>();
        let runs: Vec<(u32, u32)> = entries
            .iter()
            .map(|entry| {
                let count = u32::from_be_bytes(entry[0..4].try_into().unwrap());
                (count, u32::from_be_bytes(entry[4..8].try_into().unwrap()))
            })
            .collect();
        let frame_ticks = ns_to_ticks(FRAME_NS, VIDEO_TIMESCALE) as u32;
        assert_eq!(runs, [(presentation_ranks.len() as u32, frame_ticks)]);
    }

    #[tokio::test]
    async fn a_gap_between_frames_stays_where_the_stream_has_it() {
        const FRAME_MS: u64 = 40;
        // the first gap is inside a fragment, the second ends at the keyframe that opens the next one
        let frames_ms = [
            (0, true),
            (40, false),
            (1540, false),
            (1580, false),
            (2000, true),
            (2040, false),
            (2080, true),
        ];
        let expected_durations_ms = [FRAME_MS, 1500, FRAME_MS, 420, FRAME_MS, FRAME_MS, FRAME_MS];
        let idr = annexb(&[
            &[0x67u8, 0x42, 0x00, 0x1e, 0x88],
            &[0x68u8, 0xce],
            &[0x65u8, 0x88],
        ]);
        let slice = annexb(&[&[0x41u8, 0x9a]]);
        let muxers = [
            ("progressive", Mp4MuxN::new(1).with_fragmented(false)),
            ("batched", Mp4MuxN::new(1).with_fragment_duration_ms(1000)),
            ("one fragment per frame", Mp4MuxN::new(1)),
        ];
        for (layout, mut mux) in muxers {
            mux.configure_pipeline(0, &h264_caps(320, 240)).unwrap();
            let mut sink = CaptureSink::default();
            for (pts_ms, keyframe) in frames_ms {
                let bytes = if keyframe { &idr } else { &slice };
                mux.process(0, frame(bytes.clone(), pts_ms * 1_000_000), &mut sink)
                    .await
                    .unwrap();
            }
            mux.process(0, PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();

            let samples = if layout == "progressive" {
                crate::fmp4::parse_progressive(&sink.bytes, VIDEO_TIMESCALE, VideoCodec::H264)
            } else {
                crate::fmp4::parse_fragments(
                    &sink.bytes,
                    crate::fmp4::parse_header(&sink.bytes)
                        .unwrap()
                        .fragment_track(),
                    0,
                    &mut crate::fmp4::FragmentStarts::default(),
                    None,
                )
            }
            .unwrap();
            let written_ms: Vec<(u64, u64)> = samples
                .iter()
                .map(|s| (s.dts_ns / 1_000_000, s.duration_ns / 1_000_000))
                .collect();
            let expected_ms: Vec<(u64, u64)> = frames_ms
                .iter()
                .zip(expected_durations_ms)
                .map(|(&(pts_ms, _), duration_ms)| (pts_ms, duration_ms))
                .collect();
            if layout == "one fragment per frame" {
                // a fragment leaves before the next frame shows how long its own lasts
                let starts = |times: &[(u64, u64)]| -> Vec<u64> {
                    times.iter().map(|(start_ms, _)| *start_ms).collect()
                };
                assert_eq!(starts(&written_ms), starts(&expected_ms), "{layout}");
            } else {
                assert_eq!(written_ms, expected_ms, "{layout}");
            }
        }
    }

    /// A demuxer negotiates compressed audio as `0/0` and refines at runtime;
    /// the muxer must take the refinement or write a zero `mdhd` timescale.
    #[tokio::test]
    async fn runtime_caps_refinement_sizes_the_audio_track() {
        let sentinel = Caps::Audio {
            format: AudioFormat::Opus,
            channels: 0,
            sample_rate: 0,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let refined = Caps::Audio {
            format: AudioFormat::Opus,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let mut mux = Mp4MuxN::new(1).with_fragmented(false);
        mux.configure_pipeline(0, &sentinel).unwrap();
        let mut sink = CaptureSink::default();
        mux.process(0, PipelinePacket::CapsChanged(refined), &mut sink)
            .await
            .unwrap();
        for i in 0..3u64 {
            mux.process(
                0,
                frame(alloc::vec![0xFC, i as u8, 1, 2], i * 20_000_000),
                &mut sink,
            )
            .await
            .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        let mdhd = box_payload(&sink.bytes, b"mdhd").expect("mdhd");
        assert_eq!(
            u32::from_be_bytes(mdhd[12..16].try_into().unwrap()),
            48_000,
            "the refined sample rate is the media timescale"
        );
        assert!(
            u32::from_be_bytes(mdhd[16..20].try_into().unwrap()) > 0,
            "and the track has a duration"
        );
    }

    async fn mux_av2(fragmented: bool) -> Vec<u8> {
        let caps = Caps::CompressedVideo {
            codec: VideoCodec::Av2,
            width: Dim::Fixed(66),
            height: Dim::Fixed(70),
            framerate: g2g_core::Rate::Fixed(30 << 16),
            colorimetry: Colorimetry::BT709,
            pixel_aspect: PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let mut mux = Mp4MuxN::new(1).with_fragmented(fragmented);
        mux.configure_pipeline(0, &caps).unwrap();
        let mut sink = CaptureSink::default();
        for unit in crate::testutil::av2_unit_frames() {
            mux.process(0, PipelinePacket::DataFrame(unit), &mut sink)
                .await
                .unwrap();
        }
        mux.process(0, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        sink.bytes
    }

    #[test]
    fn av2_comes_back_from_mp4_with_its_order_and_colour() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let expected = crate::testutil::av2_unit_frames();
        for fragmented in [false, true] {
            let file = runtime.block_on(mux_av2(fragmented));
            let container = Caps::ByteStream {
                encoding: ByteStreamEncoding::Mp4,
            };
            let mut demux = crate::mp4demux::Mp4Demux::new();
            let demuxed = crate::testutil::run(&mut demux, &container, &[&file]).packets;

            let announced = demuxed.iter().rev().find_map(|packet| match packet {
                PipelinePacket::CapsChanged(caps) => Some(caps.clone()),
                _ => None,
            });
            assert!(
                matches!(
                    announced,
                    Some(Caps::CompressedVideo {
                        codec: VideoCodec::Av2,
                        width: Dim::Fixed(66),
                        height: Dim::Fixed(70),
                        colorimetry: Colorimetry::BT709,
                        ..
                    })
                ),
                "{announced:?}"
            );
            assert_eq!(
                crate::testutil::data_bytes(&demuxed),
                crate::testutil::AV2_STREAM,
                "fragmented {fragmented}"
            );
            let timings: Vec<FrameTiming> = demuxed
                .iter()
                .filter_map(|packet| match packet {
                    PipelinePacket::DataFrame(frame) => Some(frame.timing),
                    _ => None,
                })
                .collect();
            assert_eq!(timings.len(), expected.len());
            let tick_ns = 1_000_000_000 / u64::from(VIDEO_TIMESCALE) + 1;
            for (timing, unit) in timings.iter().zip(&expected) {
                assert!(timing.pts_ns.abs_diff(unit.timing.pts_ns) <= tick_ns);
                assert!(timing.dts_ns <= timing.pts_ns);
            }
            let keyframes = timings.iter().filter(|timing| timing.keyframe).count();
            assert!(timings[0].keyframe && keyframes == 1);
        }
    }

    #[tokio::test]
    async fn an_av2_track_has_the_boxes_of_the_aom_draft() {
        let file = mux_av2(false).await;
        let brands = crate::mp4box::find_box(&file, b"ftyp").unwrap();
        assert!(brands[8..].as_chunks::<4>().0.contains(b"av02"));

        let moov = crate::mp4box::find_box(&file, b"moov").unwrap();
        let stbl = crate::mp4box::find_path(moov, &[b"trak", b"mdia", b"minf", b"stbl"]).unwrap();
        let stsd = crate::mp4box::find_box(stbl, b"stsd").unwrap();
        let entry = crate::mp4box::find_box(&stsd[8..], b"av02").unwrap();
        let child = |kind| crate::mp4box::find_box(&entry[78..], kind).unwrap();
        // the stream opens with a two byte temporal delimiter, then the sequence header and its size
        let sequence_header = &crate::testutil::AV2_STREAM[2..24];
        assert_eq!(child(b"av2C"), [&[0, 0], sequence_header].concat());
        // the bytes AOM's av2_mux writes for 8 bit 4:2:0
        assert_eq!(
            child(b"pixi"),
            [0, 0, 0, 1, 3, 8, 8, 8, 0x40, 0x62, 0x20, 0x82, 0x20]
        );
        assert_eq!(child(b"colr"), b"nclx\0\x01\0\x01\0\x01\0");
        assert_eq!(
            crate::mp4box::find_box(stbl, b"stss"),
            Some([0u32, 1, 1].map(u32::to_be_bytes).concat().as_slice())
        );

        let delimiters = crate::testutil::av2_unit_frames().len() * 2;
        let samples = crate::mp4box::find_box(&file, b"mdat").unwrap();
        let expected = crate::testutil::AV2_STREAM.len() - delimiters - sequence_header.len();
        assert_eq!(samples.len(), expected);
    }
}
