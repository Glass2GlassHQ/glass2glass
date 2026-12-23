// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! MPEG-2 Transport Stream demuxer: parse a TS byte stream into the
//! elementary-stream access units it carries (ISO/IEC 13818-1).
//!
//! Pure `no_std + alloc` parsing, like the `mp4box` precedent and `annexb`: this
//! module is just the state machine (sync to 188-byte packets, read the PAT to
//! find the PMT, read the PMT to find the elementary streams, reassemble PES
//! packets per PID and strip their headers). The [`crate::tsdemux::TsDemux`]
//! element wraps it; the split keeps the bit-twiddling testable without a runner.
//!
//! Scope: every program the PAT names (select one via
//! [`TsDemuxer::set_program_number`], default the first in PAT order); the first
//! PAT wins, and a PMT version change adds the PIDs it lists to the program's
//! streams, keeping the ones it drops. PSI sections and
//! PES payloads both reassemble across packets. The carried elementary
//! stream for H.264 / H.265 is already Annex-B, so a unit feeds `h264parse`
//! directly.

use alloc::borrow::Cow;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::{G2gError, VideoCodec};

use crate::atscpsip::{
    AtscSettings, ChannelElement, TableIdentity, VirtualChannel, MAX_MINOR_CHANNEL, PID_PSIP,
};
use crate::jpegxs::JxsVideoDescriptor;
use crate::klv::KLV_UL_PREFIX;
use crate::video_pts_synth::{backfill_leading_pts_of_codec_90khz, LeadingUnits, VideoPtsSynth};

/// MPEG-TS packet size in bytes (the standard 188). [`TsPacketSplitter`] also
/// reads the 192-byte M2TS and 204-byte DVB-ASI strides around it.
pub const TS_PACKET_LEN: usize = 188;
// a 4-byte arrival timestamp precedes each packet
pub(crate) const M2TS_PACKET_STRIDE: usize = 192;
// 16 parity bytes follow each packet
const DVB_ASI_PACKET_STRIDE: usize = 204;
const PACKET_STRIDES: [usize; 3] = [TS_PACKET_LEN, M2TS_PACKET_STRIDE, DVB_ASI_PACKET_STRIDE];
const STRIDE_LOCK_PACKETS: usize = 4;
pub(crate) const M2TS_TIMESTAMP_PREFIX_LEN: usize = M2TS_PACKET_STRIDE - TS_PACKET_LEN;

/// The byte every TS packet starts with, what a probe resyncs to.
pub const SYNC_BYTE: u8 = 0x47;
pub(crate) const PID_PAT: u16 = 0x0000;
/// The DVB SI PID the SDT rides (ETSI EN 300 468); shared with the BAT and the
/// other-TS SDT, which the `table_id` filter drops.
const PID_SDT: u16 = 0x0011;
/// SDT `table_id` for this transport stream (0x46 is the other-TS variant, which
/// describes services carried elsewhere and is ignored).
const TABLE_ID_SDT: u8 = 0x42;
/// The DVB SI PID the EIT rides (ETSI EN 300 468). It carries the present/following
/// tables and the much larger schedule tables.
const PID_EIT: u16 = 0x0012;
/// EIT `table_id` for the present/following events of this transport stream. 0x4F
/// is the other-TS variant (events of a service carried elsewhere) and is ignored.
const TABLE_ID_EIT_PRESENT_FOLLOWING: u8 = 0x4E;
/// EIT `table_id` range for the schedule events of this transport stream:
/// what a service shows over the coming days, segmented across many sections.
/// 0x60..=0x6F is the other-TS variant and is ignored like 0x4F.
const TABLE_ID_EIT_SCHEDULE: core::ops::RangeInclusive<u8> = 0x50..=0x5F;
/// DVB `short_event_descriptor` tag: a language code then the length-prefixed
/// event name and short description.
const DESC_TAG_SHORT_EVENT: u8 = 0x4D;
/// `registration_descriptor` tag: a 4-byte format_identifier naming what a
/// stream_type on its own does not say (which is every use of a private PES).
const DESC_TAG_REGISTRATION: u8 = 0x05;
const DESC_TAG_METADATA: u8 = 0x26;
/// DVB `AC-3_descriptor` tag, which marks a private PES as AC-3.
pub(crate) const DESC_TAG_AC3: u8 = 0x6A;
// DVB enhanced_AC-3_descriptor
pub(crate) const DESC_TAG_EAC3: u8 = 0x7A;
// DVB DTS_descriptor
pub(crate) const DESC_TAG_DTS: u8 = 0x7B;
// DVB extension_descriptor, whose extension tag 0x80 is the Opus channel code
const DESC_TAG_EXTENSION: u8 = 0x7F;
const DESC_EXT_TAG_OPUS: u8 = 0x80;
const DESC_EXT_TAG_AC4: u8 = 0x15;
// Dolby's DOVI_video_stream_descriptor
const DESC_TAG_DOLBY_VISION: u8 = 0xB0;
const DOLBY_VISION_REGISTRATION_ID: &[u8; 4] = b"DOVI";
const OPUS_REGISTRATION_ID: &[u8; 4] = b"Opus";
/// DVB `service_descriptor` tag: service_type, then the length-prefixed provider
/// and service name.
const DESC_TAG_SERVICE: u8 = 0x48;
/// `ISO_639_language_descriptor` tag: 4 bytes per language (a 3-letter code plus
/// an audio_type byte).
const DESC_TAG_ISO639: u8 = 0x0A;
/// DVB `subtitling_descriptor` tag (ETSI EN 300 468): 8 bytes per subtitle
/// stream, a 3-letter language code, a subtitling_type, then the composition and
/// ancillary page ids.
const DESC_TAG_SUBTITLING: u8 = 0x59;
/// DVB `teletext_descriptor` tag (ETSI EN 300 468): 5 bytes per teletext
/// service, a 3-letter language code then a packed teletext_type (5 bits) +
/// magazine number (3 bits) and the BCD page number. `VBI_teletext_descriptor`
/// (0x46) has the identical body and marks the same carriage, so both are read.
const DESC_TAG_TELETEXT: u8 = 0x56;
const DESC_TAG_VBI_TELETEXT: u8 = 0x46;
/// SDT `service_type` for digital television, and for digital radio (a program
/// with no video stream).
const SERVICE_TYPE_TV: u8 = 0x01;
const SERVICE_TYPE_RADIO: u8 = 0x02;

/// The [`g2g_core::Tag::Other`] key the SDT `service_provider_name` rides under.
/// `Tag` has no typed provider variant, so the key is ffprobe's own
/// (`service_provider`, what it reports for this field): a tag list built from one
/// tool's output means the same thing to the other. The service name has a typed
/// home, [`g2g_core::Tag::Title`].
pub const TAG_KEY_SERVICE_PROVIDER: &str = "service_provider";
/// The alternative key for the service name, accepted on the mux side next to
/// [`g2g_core::Tag::Title`] because it is what ffmpeg's `-metadata` takes and
/// ffprobe reports.
pub const TAG_KEY_SERVICE_NAME: &str = "service_name";

/// The [`g2g_core::Tag::Other`] keys the DVB EIT present/following event text
/// rides under, and the [`g2g_core::Tag::Number`] keys its start time
/// (Unix seconds, UTC) and duration (seconds) ride under. `Tag` has no
/// typed event variant, and the SDT service name already owns
/// [`g2g_core::Tag::Title`] for the same program, so the fields keep their own
/// keys: the event on air now, and the one after it.
pub const TAG_KEY_EVENT_NAME: &str = "event_name";
pub const TAG_KEY_EVENT_TEXT: &str = "event_text";
pub const TAG_KEY_EVENT_START: &str = "event_start";
pub const TAG_KEY_EVENT_DURATION: &str = "event_duration";
pub const TAG_KEY_NEXT_EVENT_NAME: &str = "next_event_name";
pub const TAG_KEY_NEXT_EVENT_TEXT: &str = "next_event_text";
pub const TAG_KEY_NEXT_EVENT_START: &str = "next_event_start";
pub const TAG_KEY_NEXT_EVENT_DURATION: &str = "next_event_duration";

/// The keys one EIT schedule event posts under. A schedule table names
/// far more than the two events present/following holds, so each event posts as
/// its own tag list (one [`g2g_core::BusMessage::Tag`] per event) and the keys do
/// not distinguish a slot: the event id, the name and short description, the
/// start time in Unix seconds (UTC) and the duration in seconds.
pub const TAG_KEY_SCHEDULE_EVENT_ID: &str = "schedule_event_id";
pub const TAG_KEY_SCHEDULE_EVENT_NAME: &str = "schedule_event_name";
pub const TAG_KEY_SCHEDULE_EVENT_TEXT: &str = "schedule_event_text";
pub const TAG_KEY_SCHEDULE_EVENT_START: &str = "schedule_event_start";
pub const TAG_KEY_SCHEDULE_EVENT_DURATION: &str = "schedule_event_duration";

/// Cap on a single reassembled PES payload. A video PES carries no declared
/// length and is delimited only by the next payload-unit-start, so a stream that
/// opens a PES and then sends an endless run of continuation packets (never
/// another start) would grow the buffer without bound. 16 MiB comfortably holds
/// a large intra access unit while bounding the memory an untrusted stream costs.
const MAX_PES_BYTES: usize = 16 * 1024 * 1024;
// 0.5 s of a 24 Mbit/s multiplex, the longest PAT/PMT gap ETSI TR 101 290 allows.
const MAX_PACKETS_BEFORE_PMT: usize = 8192;

/// PMT `stream_type` for H.264 (AVC) video.
pub const STREAM_TYPE_H264: u8 = 0x1B;
/// PMT `stream_type` for H.265 (HEVC) video.
pub const STREAM_TYPE_H265: u8 = 0x24;
pub const STREAM_TYPE_H266: u8 = 0x33;
pub const STREAM_TYPE_JPEG_XS: u8 = 0x32;
/// PMT `stream_type` for MPEG-4 Part 2 (Visual) video.
pub const STREAM_TYPE_MPEG4P2: u8 = 0x10;
/// PMT `stream_type` for MPEG-1 Video (ISO/IEC 11172-2).
pub const STREAM_TYPE_MPEG1_VIDEO: u8 = 0x01;
/// PMT `stream_type` for MPEG-2 Video (ISO/IEC 13818-2). One `VideoCodec::Mpeg2`
/// covers both this and 0x01, the MPEG2VIDEO decoder playing either.
pub const STREAM_TYPE_MPEG2_VIDEO: u8 = 0x02;
/// PMT `stream_type` for ADTS AAC audio.
pub const STREAM_TYPE_AAC: u8 = 0x0F;
// carries the AAC object types ADTS cannot signal (ER AAC, ELD, USAC)
pub const STREAM_TYPE_AAC_LATM: u8 = 0x11;
/// PMT `stream_type` for MPEG-1 Audio (Layer I/II/III, e.g. `mp2`).
pub const STREAM_TYPE_MPEG1_AUDIO: u8 = 0x03;
/// PMT `stream_type` for MPEG-2 Audio (the low-sample-rate extension of the above).
pub const STREAM_TYPE_MPEG2_AUDIO: u8 = 0x04;
/// PMT `stream_type` for a private PES stream (0x06). Opus, DVB AC-3 and DVB
/// subtitles all ride this, identified by their ES descriptors (an 'Opus'
/// registration for Opus, an AC-3 descriptor (tag 0x6A) for AC-3, a
/// subtitling_descriptor (tag 0x59) for subtitles).
pub const STREAM_TYPE_PRIVATE_PES: u8 = 0x06;
/// PMT `stream_type` for ATSC AC-3 audio (A/52). The ATSC carriage of Dolby
/// Digital; DVB instead uses a private PES (0x06) with an AC-3 descriptor.
pub const STREAM_TYPE_AC3: u8 = 0x81;
// ATSC E-AC-3 (A/52 annex G), the carriage HLS takes
pub const STREAM_TYPE_EAC3: u8 = 0x87;
// the DTS type gst writes and both gst and ffmpeg read
pub const STREAM_TYPE_DTS: u8 = 0x8A;
// Blu-ray's DTS type, which ffmpeg also writes outside Blu-ray
const STREAM_TYPE_BLU_RAY_DTS: u8 = 0x82;
const STREAM_TYPE_BLU_RAY_DTS_HD: u8 = 0x85;
const STREAM_TYPE_BLU_RAY_DTS_HD_MASTER: u8 = 0x86;
/// PMT `stream_type` for metadata carried in PES packets (0x15), the synchronous
/// KLV carriage of MISB ST 1402 / STANAG 4609. Asynchronous KLV instead rides a
/// private PES (0x06) with a 'KLVA' registration descriptor.
///
/// The mux wraps each KLV access unit in one ISO 13818-1 metadata AU cell, which
/// is both what ST 1402 calls for and what ffmpeg's demuxer assumes: it skips 5
/// bytes off every 0x15 PES payload on the metadata stream_id. The demux accepts
/// a bare payload too (see `unwrap_metadata_au_cells`).
pub const STREAM_TYPE_METADATA_PES: u8 = 0x15;
// ISO/IEC 23008-3 MPEG-H 3D Audio main stream in MHAS packets
pub const STREAM_TYPE_MPEGH_MHAS: u8 = 0x2D;
// SCTE 35 splice information, carried as sections rather than PES
pub const STREAM_TYPE_SCTE35: u8 = 0x86;
// Apple's HLS SAMPLE-AES stream types, each the encrypted form of one clear type
pub const STREAM_TYPE_SAMPLE_AES_H264: u8 = 0xDB;
pub const STREAM_TYPE_SAMPLE_AES_AAC: u8 = 0xCF;
pub const STREAM_TYPE_SAMPLE_AES_AC3: u8 = 0xC1;
pub const STREAM_TYPE_SAMPLE_AES_EAC3: u8 = 0xC2;

#[derive(Debug, Clone, Copy)]
struct SampleAesCarriage {
    clear: u8,
    encrypted: u8,
    private_data_indicator: [u8; 4],
    // the audio_setup_information audio_type of an audio stream
    audio_type: Option<[u8; 4]>,
}

// Apple "MPEG-2 Stream Encryption Format for HTTP Live Streaming" 2.3.2 and 3
const SAMPLE_AES_CARRIAGES: [SampleAesCarriage; 4] = [
    SampleAesCarriage {
        clear: STREAM_TYPE_H264,
        encrypted: STREAM_TYPE_SAMPLE_AES_H264,
        private_data_indicator: *b"zavc",
        audio_type: None,
    },
    SampleAesCarriage {
        clear: STREAM_TYPE_AAC,
        encrypted: STREAM_TYPE_SAMPLE_AES_AAC,
        private_data_indicator: *b"aacd",
        audio_type: Some(*b"zaac"),
    },
    SampleAesCarriage {
        clear: STREAM_TYPE_AC3,
        encrypted: STREAM_TYPE_SAMPLE_AES_AC3,
        private_data_indicator: *b"ac3d",
        audio_type: Some(*b"zac3"),
    },
    SampleAesCarriage {
        clear: STREAM_TYPE_EAC3,
        encrypted: STREAM_TYPE_SAMPLE_AES_EAC3,
        private_data_indicator: *b"ec3d",
        audio_type: Some(*b"zec3"),
    },
];
const DESC_TAG_PRIVATE_DATA_INDICATOR: u8 = 0x0F;
const VIDEO_STREAM_IDS: core::ops::RangeInclusive<u8> = 0xE0..=0xEF;
const AUDIO_SETUP_REGISTRATION_ID: &[u8; 4] = b"apad";
// audio_type, priming, version and setup_data_length ahead of the setup_data
const AUDIO_SETUP_HEADER_LEN: usize = 8;
const AUDIO_SETUP_VERSION: u8 = 1;

/// PMT ES-info for a synchronous-KLV (0x15) stream: a `metadata_descriptor`
/// (tag 0x26) naming 'KLVA' as both the application format and the metadata
/// format, then metadata_service_id 0 and a decoder_config_flags / DSM-CC_flag
/// byte of zero (reserved bits set). This is what identifies the stream as KLV:
/// a bare 0x15 with no descriptor reads as an unknown data stream (ffmpeg maps
/// 0x15 to KLV only through this descriptor's format identifier).
const KLV_METADATA_DESCRIPTOR: &[u8] = &metadata_descriptor(KLVA_REGISTRATION_ID);

const fn metadata_descriptor(format: &[u8; 4]) -> [u8; 15] {
    [
        DESC_TAG_METADATA,
        13,
        // metadata_application_format 0xFFFF, so its identifier follows
        0xFF,
        0xFF,
        format[0],
        format[1],
        format[2],
        format[3],
        // metadata_format 0xFF, so its identifier follows
        0xFF,
        format[0],
        format[1],
        format[2],
        format[3],
        // metadata_service_id
        0x00,
        // decoder_config_flags '000', DSM-CC_flag 0, reserved bits set
        0x0F,
    ]
}

// Apple's timed metadata format identifier, which gst writes and reads for meta/x-id3
const ID3_FORMAT_ID: &[u8; 4] = b"ID3 ";
const DESC_TAG_METADATA_POINTER: u8 = 0x25;

// the ES info gst's mpegtsmux writes for an ID3 stream, a metadata_descriptor then a registration
const ID3_ES_INFO: [u8; 21] = {
    let metadata = metadata_descriptor(ID3_FORMAT_ID);
    let mut info = [0; 21];
    let mut i = 0;
    while i < metadata.len() {
        info[i] = metadata[i];
        i += 1;
    }
    info[15] = DESC_TAG_REGISTRATION;
    info[16] = ID3_FORMAT_ID.len() as u8;
    info[17] = ID3_FORMAT_ID[0];
    info[18] = ID3_FORMAT_ID[1];
    info[19] = ID3_FORMAT_ID[2];
    info[20] = ID3_FORMAT_ID[3];
    info
};

// the program info gst's mpegtsmux writes per ID3 stream, pointing at it by program number
fn id3_metadata_pointer_descriptor(program_number: u16) -> [u8; 17] {
    let [number_high, number_low] = program_number.to_be_bytes();
    [
        DESC_TAG_METADATA_POINTER,
        15,
        0xFF,
        0xFF,
        ID3_FORMAT_ID[0],
        ID3_FORMAT_ID[1],
        ID3_FORMAT_ID[2],
        ID3_FORMAT_ID[3],
        0xFF,
        ID3_FORMAT_ID[0],
        ID3_FORMAT_ID[1],
        ID3_FORMAT_ID[2],
        ID3_FORMAT_ID[3],
        // metadata_service_id
        0x00,
        // metadata_locator_record_flag 0, MPEG_carriage_flags 0 (same transport stream), reserved bits set
        0x1F,
        number_high,
        number_low,
    ]
}

/// The MISB ST 1402 `registration_descriptor` marking a private PES (0x06) as
/// asynchronous KLV, which is how this muxer writes an unqualified private stream.
const KLVA_REGISTRATION_ID: &[u8; 4] = b"KLVA";
const KLVA_REGISTRATION: &[u8] = &registration_descriptor(KLVA_REGISTRATION_ID);
// ffmpeg and gst both mark an ATSC AC-3 (0x81) stream with this registration
const AC3_REGISTRATION_ID: &[u8; 4] = b"AC-3";
const AC3_REGISTRATION: &[u8] = &registration_descriptor(AC3_REGISTRATION_ID);
const EAC3_REGISTRATION_ID: &[u8; 4] = b"EAC3";
const EAC3_REGISTRATION: &[u8] = &registration_descriptor(EAC3_REGISTRATION_ID);
const AC4_REGISTRATION_ID: &[u8; 4] = b"AC-4";
// one per frame length: 512, 1024 and 2048 samples
const DTS_REGISTRATION_IDS: [&[u8; 4]; 3] = [b"DTS1", b"DTS2", b"DTS3"];
const BLU_RAY_REGISTRATION_ID: &[u8; 4] = b"HDMV";

const fn registration_descriptor(format: &[u8; 4]) -> [u8; 6] {
    [
        DESC_TAG_REGISTRATION,
        format.len() as u8,
        format[0],
        format[1],
        format[2],
        format[3],
    ]
}

/// The `registration_descriptor` format_identifier the AOM "Carriage of AV1 in
/// MPEG-2 TS" spec assigns AV1 on a private PES (0x06). AV1 has no `stream_type`
/// of its own, so this is what tells it apart from every other 0x06 use.
const AV1_REGISTRATION_ID: &[u8; 4] = b"AV01";
/// The format_identifier GStreamer's `tsdemux` / `mpegtsmux` actually read and
/// write for the same carriage. It predates the AOM spec (the muxer still calls
/// the mapping "custom", refusing it without `enable-custom-mappings`), and no
/// shipping demuxer accepts 'AV01': GStreamer's own `tsdemux` activates no program
/// for a stream carrying it, and ffmpeg's muxer writes AV1 with no descriptor at
/// all, a bare 0x06 nothing (its own demuxer included) can identify. Both are
/// accepted on the demux side; the mux writes this one so a real receiver plays
/// the result.
const AV1_REGISTRATION_ID_GSTREAMER: &[u8; 4] = b"AV1G";
// SMPTE ST 2038 marks its ancillary data private PES with this format_identifier
const VANC_REGISTRATION_ID: &[u8; 4] = b"VANC";
// ISO/IEC 13818-1 2.4.3.7: the PES flag byte bit ST 2038 requires set
const PES_DATA_ALIGNMENT_INDICATOR: u8 = 0x04;
const PES_FLAGS_OFFSET: usize = 6;

/// One elementary stream announced by the PMT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElementaryStream {
    pub pid: u16,
    pub stream_type: u8,
    /// Opus channel layout for a private (0x06) stream whose ES descriptors carry
    /// the 'Opus' registration + DVB extension descriptor. `Some` marks the stream
    /// as Opus (disambiguating the generic 0x06); `None` for any other 0x06 use.
    pub opus: Option<crate::opusparse::OpusChannelConfig>,
    /// True for a private (0x06) stream carrying an AC-3 descriptor (tag 0x6A), the
    /// DVB carriage of AC-3 (disambiguating the generic 0x06). ATSC AC-3 rides its
    /// own `stream_type` 0x81 and does not set this.
    pub ac3: bool,
    // a private (0x06) stream with the DVB AC-4_descriptor or an 'AC-4' registration
    pub ac4: bool,
    // the PID of the H.265 base layer a Dolby Vision enhancement layer completes
    pub dolby_vision_base_pid: Option<u16>,
    /// True for a KLV metadata stream (STANAG 4609 / MISB ST 1402): a private
    /// (0x06) stream carrying a 'KLVA' registration descriptor (asynchronous
    /// KLV), or any metadata-in-PES (0x15) stream (synchronous KLV).
    pub klv: bool,
    /// True for a private (0x06) stream carrying an AV1 `registration_descriptor`,
    /// the AOM carriage of AV1 (disambiguating the generic 0x06). The PES
    /// payload is then one AV1 temporal unit in the low-overhead OBU format, which
    /// is what [`crate::av1parse::Av1Parse`] and the AV1 decoders read.
    pub av1: bool,
    /// The 3-letter code of the ES-info `ISO_639_language_descriptor` (tag 0x0A),
    /// if it carried one. Read it as text with
    /// [`language_code`](Self::language_code).
    pub language: Option<[u8; 3]>,
    /// The first entry of a private (0x06) stream's DVB `subtitling_descriptor`
    /// (tag 0x59): `(subtitling_type, composition_page_id, ancillary_page_id)`.
    /// `Some` marks the stream as DVB subtitles (disambiguating the generic
    /// 0x06) and carries the page ids the decoder composes under.
    pub subtitling: Option<(u8, u16, u16)>,
    /// The teletext service a private (0x06) stream's DVB `teletext_descriptor`
    /// (tag 0x56 / 0x46) names. `Some` marks the stream as EBU teletext
    /// (disambiguating the generic 0x06) and carries the page a decoder should
    /// follow. The subtitle entry wins when the descriptor lists several.
    pub teletext: Option<TeletextService>,
    // a private (0x06) stream with a 'VANC' registration, SMPTE ST 2038 ancillary data
    pub st2038: bool,
    // the JXS_video_descriptor of a JPEG XS (0x32) stream, which states its geometry and rate
    pub jpeg_xs: Option<JxsVideoDescriptor>,
    // a metadata-in-PES (0x15) stream whose metadata_descriptor or registration names 'ID3 '
    pub id3: bool,
    // an HLS SAMPLE-AES stream, whose `stream_type` is the clear type its encrypted one stands for
    pub sample_aes: bool,
}

/// One entry of a DVB `teletext_descriptor`: which teletext page a stream
/// carries, in what language, and what it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeletextService {
    /// 3-letter ISO 639 language code.
    pub language: [u8; 3],
    /// EN 300 468 `teletext_type`: 0x01 initial page, 0x02 subtitle page, 0x03
    /// additional information, 0x04 programme schedule, 0x05 subtitle page for
    /// the hearing impaired.
    pub teletext_type: u8,
    /// Magazine 1..8 (the wire's 0 means 8), the hundreds digit of the page.
    pub magazine: u8,
    /// The two BCD digits of the page within its magazine.
    pub page: u8,
}

impl TeletextService {
    /// The page as a viewer reads it: magazine hundreds plus the two BCD digits
    /// (magazine 8, page 0x88 is page 888). A page byte whose nibbles are not
    /// decimal digits still yields a number, since the wire field is nominally
    /// BCD but nothing enforces it.
    pub fn page_number(&self) -> u16 {
        let mag = if self.magazine == 0 { 8 } else { self.magazine };
        let tens = (self.page >> 4) as u16;
        let units = (self.page & 0x0f) as u16;
        mag as u16 * 100 + tens * 10 + units
    }

    /// Whether this entry is a subtitle page (the two subtitle `teletext_type`s),
    /// the only kind a subtitle decoder composes.
    pub fn is_subtitle(&self) -> bool {
        matches!(self.teletext_type, 0x02 | 0x05)
    }
}

impl ElementaryStream {
    /// The PMT-declared language of this stream, if it carried an
    /// `ISO_639_language_descriptor`.
    pub fn language_code(&self) -> Option<&str> {
        self.language
            .as_ref()
            .and_then(|c| core::str::from_utf8(c).ok())
    }
}

/// The DVB `service_descriptor` text of one service (SDT): the two names a
/// transport stream carries for the program, which the demuxer surfaces as tags
/// and the muxer writes. Empty when the stream declared the field empty, or when
/// its DVB character table was one this parser will not decode (see `dvb_text`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServiceInfo {
    /// `service_name`, the program's own name.
    pub name: String,
    /// `service_provider_name`, the broadcaster.
    pub provider: String,
}

/// Which EIT table an event came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EitSlot {
    /// The event on air now: present/following, section 0.
    Present,
    /// The event after it: present/following, section 1.
    Following,
    /// An event of a schedule table (`table_id` 0x50..=0x5F), which announces
    /// what a service shows over the coming days.
    Schedule,
}

/// One DVB EIT event: what a service is showing now, what it shows next,
/// or an entry of its schedule. The text comes from the `short_event_descriptor`,
/// so an event announced without one is not reported at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EitEvent {
    /// The service the event belongs to. A `service_id` is a `program_number`,
    /// the same join the SDT uses.
    pub service_id: u16,
    pub event_id: u16,
    /// Which table the event came from.
    pub slot: EitSlot,
    /// `event_name_char`, empty when the field was empty or its DVB character
    /// table was one this parser will not decode (see `dvb_text`).
    pub name: String,
    /// `text_char`, the short description under the name; empty on the same terms.
    pub text: String,
    /// `start_time` as seconds since the Unix epoch, UTC. `None` when the
    /// stream declared the field undefined (all ones) or encoded it invalidly.
    pub start_unix_secs: Option<u64>,
    /// `duration` in seconds, 0 when the stream encoded it invalidly.
    pub duration_secs: u32,
}

/// Cap on the EIT present/following events held. Present/following is two
/// per service, so this holds a large multiplex; past it, later services go
/// unreported rather than growing the table on a stream that churns `service_id`s.
const MAX_EIT_EVENTS: usize = 64;

/// Cap on the queued EIT schedule events. A whole multiplex's 8-day EPG
/// runs to a few thousand events, so a consumer that drains between feeds sees a
/// full one; past it, later events are dropped rather than growing the queue
/// without bound on a stream that never stops announcing new ones.
pub const MAX_EIT_SCHEDULE_EVENTS: usize = 4096;

/// Cap on the `(service_id, table_id, section_number)` version slots tracked.
/// Present/following is two sections per service, but a schedule table
/// is segmented into up to 256 sections across 16 `table_id`s, so the version
/// bookkeeping needs far more room than the present/following table itself. Past
/// this a further section is ignored rather than growing the list.
const MAX_EIT_VERSION_SLOTS: usize = 4096;

/// MJD 40587 is 1970-01-01, so it is the Modified Julian Date of the Unix epoch
/// (EN 300 468 Annex C).
const MJD_UNIX_EPOCH: u16 = 40587;
const SECONDS_PER_DAY: u64 = 86_400;
const SECONDS_PER_HOUR: u64 = 3600;
const SECONDS_PER_MINUTE: u64 = 60;

/// Decode an EIT 5-byte `start_time` (EN 300 468 §5.2.4 and Annex C): a 16-bit
/// Modified Julian Date, then three BCD bytes of UTC hh:mm:ss. `None` for the
/// all-ones value the spec defines as undefined, for a date before the Unix
/// epoch, and for a byte that is not BCD.
fn mjd_bcd_to_unix_secs(field: [u8; 5]) -> Option<u64> {
    if field == [0xFF; 5] {
        return None;
    }
    let mjd = u16::from_be_bytes([field[0], field[1]]);
    let days = u64::from(mjd.checked_sub(MJD_UNIX_EPOCH)?);
    let time = bcd_hms_secs([field[2], field[3], field[4]])?;
    days.checked_mul(SECONDS_PER_DAY)?.checked_add(time)
}

/// Decode three BCD bytes of hh:mm:ss into seconds. `None` when a nibble is above
/// 9, which is not BCD.
fn bcd_hms_secs(field: [u8; 3]) -> Option<u64> {
    let hours = u64::from(bcd_byte(field[0])?);
    let minutes = u64::from(bcd_byte(field[1])?);
    let seconds = u64::from(bcd_byte(field[2])?);
    hours
        .checked_mul(SECONDS_PER_HOUR)?
        .checked_add(minutes.checked_mul(SECONDS_PER_MINUTE)?)?
        .checked_add(seconds)
}

/// One packed BCD byte as its decimal value, `None` when either nibble is above 9.
fn bcd_byte(byte: u8) -> Option<u8> {
    let tens = byte >> 4;
    let units = byte & 0x0F;
    (tens <= 9 && units <= 9).then_some(tens * 10 + units)
}

/// Cap on an EIT section being reassembled, the limit EN 300 468 sets on an EIT
/// section. The declared `section_length` cannot be trusted before the section is
/// whole, so the buffer is capped rather than sized from it.
const MAX_EIT_SECTION_BYTES: usize = 4096;
const MAX_PAT_PMT_SDT_SECTION_BYTES: usize = 1024;
pub(crate) const PSI_SECTION_HEADER_LEN: usize = 3;
pub(crate) const PSI_CRC_LEN: usize = 4;
const PSI_STUFFING_BYTE: u8 = 0xFF;

pub(crate) const PES_CLOCK_HZ: u32 = 90_000;
const PES_TIMESTAMP_CYCLE_90KHZ: u64 = 1 << 33;
// sparse streams such as subtitles can go minutes between stamps
const PES_TIMESTAMP_WRAP_TOLERANCE_90KHZ: u64 = 60 * 60 * PES_CLOCK_HZ as u64;

/// A reassembled PES payload: one access unit of an elementary stream.
#[derive(Debug, Clone, PartialEq)]
pub struct EsUnit {
    pub pid: u16,
    pub stream_type: u8,
    /// Presentation timestamp in 90 kHz units, if the PES carried one, extended
    /// past the 33-bit wrap so it keeps rising across it.
    pub pts_90khz: Option<u64>,
    /// Decode timestamp in 90 kHz units, if the PES carried a separate DTS
    /// (`PTS_DTS_flags == '11'`); `None` when the PES was PTS-only. Extended
    /// past the 33-bit wrap like the PTS.
    pub dts_90khz: Option<u64>,
    // the input byte offset at which an HLS SAMPLE-AES unit's PES starts, `None` for a clear unit
    pub sample_aes_at: Option<u64>,
    /// The elementary stream bytes (for H.264/H.265, Annex-B).
    pub data: Vec<u8>,
}

/// Cap on the per-PID [`VideoPtsSynth`] table. PIDs come from the PMT, so a real
/// multiplex has a handful; the cap keeps a stream that churns PMT video PIDs
/// from growing the table without bound. Past it, later PIDs go unsynthesized.
const MAX_VIDEO_PTS_STREAMS: usize = 16;

#[derive(Debug)]
struct VideoStreamTiming {
    pid: u16,
    synth: VideoPtsSynth,
    leading: LeadingUnits<EsUnit>,
}

pub(crate) fn video_codec(stream_type: u8) -> Option<VideoCodec> {
    match stream_type {
        STREAM_TYPE_H264 => Some(VideoCodec::H264),
        STREAM_TYPE_H265 => Some(VideoCodec::H265),
        STREAM_TYPE_H266 => Some(VideoCodec::H266),
        STREAM_TYPE_MPEG1_VIDEO | STREAM_TYPE_MPEG2_VIDEO => Some(VideoCodec::Mpeg2),
        _ => None,
    }
}

// the leading units take their pts from a fresh synthesis that also places the first stamped one
fn backfill_leading_video(codec: VideoCodec, leading: &mut [EsUnit], first_stamped: &EsUnit) {
    let Some(first_stamp_90khz) = first_stamped.pts_90khz else {
        return;
    };
    let leading_data: Vec<&[u8]> = leading.iter().map(|unit| unit.data.as_slice()).collect();
    let backfilled = backfill_leading_pts_of_codec_90khz(
        codec,
        &leading_data,
        &first_stamped.data,
        first_stamp_90khz,
    );
    for (unit, pts) in leading.iter_mut().zip(backfilled) {
        unit.pts_90khz = pts;
    }
}

/// A PES packet being reassembled across TS packets for one PID.
#[derive(Debug)]
struct PendingPes {
    pid: u16,
    stream_type: u8,
    pts_90khz: Option<u64>,
    dts_90khz: Option<u64>,
    sample_aes_at: Option<u64>,
    data: Vec<u8>,
    // muxers can stretch a PES header past the first TS packet with a long adaptation field
    header_read: bool,
    // of a subtitle PES, by its length field
    missing_bytes: Option<usize>,
}

// up to the end of the PES_packet_length field, which counts the bytes after it
const PES_LENGTH_END: usize = 6;

pub(crate) const CONTINUITY_COUNTER_MODULUS: u8 = 16;
const DISCONTINUITY_INDICATOR: u8 = 0x80;

#[derive(Debug, Clone, Copy)]
struct PidContinuity {
    pid: u16,
    counter: u8,
    duplicate_seen: bool,
    // a duplicate repeats its packet's payload, a spliced stream can repeat only the counter
    payload: [u8; TS_PACKET_LEN],
    payload_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Continuity {
    InSequence,
    Duplicate,
    Lost,
}

#[derive(Debug, Clone, Copy)]
enum PsiTable {
    Pat,
    Sdt,
    Eit,
    Pmt(usize),
    SpliceInfo,
}

/// One program declared by the PAT: its `program_number`, the PID its PMT rides
/// on, and the elementary streams that PMT names (empty until the PMT parses).
#[derive(Debug, Clone)]
struct TsProgram {
    number: u16,
    pmt_pid: u16,
    streams: Vec<ElementaryStream>,
    // `None` until the first PMT parses
    pmt_crc: Option<[u8; PSI_CRC_LEN]>,
    // a PMT later in one stream only adds PIDs, the first after a discontinuity lists them all
    next_pmt_replaces_streams: bool,
    pcr_pid: Option<u16>,
}

/// One program clock reference read off the active program's PCR PID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcrSample {
    pub pcr_27mhz: u64,
    pub discontinuity: bool,
}

#[derive(Debug)]
struct HeldPacket {
    input_offset: u64,
    bytes: [u8; TS_PACKET_LEN],
}

/// Incremental MPEG-TS demuxer: feed 188-byte packets, drain [`EsUnit`]s.
#[derive(Debug, Default)]
pub struct TsDemuxer {
    programs: Vec<TsProgram>,
    // `None` until the first PAT parses
    pat_version: Option<u8>,
    transport_stream_id: u16,
    /// Program to route (`None` = the first in PAT order). A set number with no
    /// matching program routes nothing (strict, no fallback to the first).
    selected_program: Option<u16>,
    /// SDT services as `(service_id, text)`, in section order. Kept apart
    /// from `programs` because the SDT may parse before the PAT; a service_id is a
    /// `program_number`, so [`service`](Self::service) joins the two.
    services: Vec<(u16, ServiceInfo)>,
    /// EIT present/following events, at most one per
    /// `(service_id, slot)`: a later section of the same slot replaces the
    /// earlier one, so this always holds what the services are showing.
    eit_events: Vec<EitEvent>,
    /// EIT schedule events, queued in arrival order for
    /// [`take_eit_schedule`](Self::take_eit_schedule) to drain. A schedule table
    /// names days of events rather than the two present/following holds, so they
    /// are handed over once instead of kept in a replace-in-place table.
    eit_schedule: Vec<EitEvent>,
    /// The `version_number` last accepted per
    /// `(service_id, table_id, section_number)`. A section repeating its version
    /// carries the events already reported, so it is dropped rather than
    /// re-reported.
    eit_versions: Vec<(u16, u8, u8, u8)>,
    /// Bumped whenever [`eit_events`](Self::eit_events) changes, so the element
    /// layer can re-post without diffing.
    eit_generation: u64,
    /// The PSI section being reassembled across TS packets on each table PID
    /// (PAT, PMT, SDT, EIT). An EIT section routinely outgrows one packet, and a
    /// PMT naming many streams does too.
    pending_sections: Vec<(u16, Vec<u8>)>,
    pending: Vec<PendingPes>,
    completed: Vec<EsUnit>,
    /// Video PTS synthesis state, one entry per video PID.
    video_pts: Vec<VideoStreamTiming>,
    // set by `flush`, so `take_units` lets go of units still waiting for a first stamp
    end_of_stream: bool,
    timestamps: TimestampExtender,
    latest_pcr_90khz: Option<u64>,
    continuity: Vec<PidContinuity>,
    // replayed once the active program's PMT parses
    packets_before_pmt: VecDeque<HeldPacket>,
    // the input read so far, the bytes the packet splitter dropped included
    input_bytes: u64,
    // reads only the tables and the PCR, for a reader that leaves the streams to tsdemux
    pcr_only: bool,
    pcr_samples: Vec<PcrSample>,
}

impl TsDemuxer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pcr_reader() -> Self {
        Self {
            pcr_only: true,
            ..Self::default()
        }
    }

    pub fn take_pcr_samples(&mut self) -> Vec<PcrSample> {
        core::mem::take(&mut self.pcr_samples)
    }

    // a PAT packet that lists the active program alone, `None` before the PAT parses
    pub(crate) fn single_program_pat(&self, continuity_counter: u8) -> Option<Vec<u8>> {
        let program = self.active_program()?;
        let version = self.pat_version?;
        let mut body = self.transport_stream_id.to_be_bytes().to_vec();
        body.extend_from_slice(&[PSI_CURRENT_NEXT_RESERVED | (version << 1), 0, 0]);
        body.extend_from_slice(&pat_entry(program.number, program.pmt_pid));
        let mut packet = Vec::with_capacity(TS_PACKET_LEN);
        psi_packet(PID_PAT, 0x00, &body, continuity_counter, &mut packet);
        Some(packet)
    }

    pub(crate) fn is_active_pcr_pid(&self, pid: u16) -> bool {
        self.active_program().and_then(|program| program.pcr_pid) == Some(pid)
    }

    pub(crate) fn active_program_carries(&self, pid: u16) -> bool {
        self.active_program().is_some_and(|program| {
            pid == program.pmt_pid
                || self.is_active_pcr_pid(pid)
                || program.streams.iter().any(|stream| stream.pid == pid)
        })
    }

    /// Select which PAT program to demux by `program_number` (`None` = the first
    /// in PAT order, the default). A number with no matching program routes
    /// nothing until such a program appears.
    pub fn set_program_number(&mut self, n: Option<u16>) {
        self.selected_program = n;
    }

    /// The active program: the one whose `program_number` matches the selection,
    /// or the first in PAT order when none is selected. `None` before the PAT
    /// parses, or when a selected number matches no program.
    fn active_program(&self) -> Option<&TsProgram> {
        match self.selected_program {
            Some(n) => self.programs.iter().find(|p| p.number == n),
            None => self.programs.first(),
        }
    }

    /// The elementary streams the active program's PMT announced (empty until that
    /// PMT is seen, or when the selected program has no match).
    pub fn streams(&self) -> &[ElementaryStream] {
        self.active_program().map_or(&[], |p| &p.streams)
    }

    /// Every parsed program as `(program_number, streams)`, in PAT order; each
    /// stream list is empty until that program's PMT parses. The multi-program
    /// introspection point for the element layer.
    pub fn programs(&self) -> impl Iterator<Item = (u16, &[ElementaryStream])> + '_ {
        self.programs
            .iter()
            .map(|p| (p.number, p.streams.as_slice()))
    }

    /// The active program's SDT service text, if an SDT named a service
    /// whose `service_id` matches that program's number. `None` for a stream with
    /// no SDT, or before both tables parse.
    pub fn service(&self) -> Option<&ServiceInfo> {
        let number = self.active_program()?.number;
        self.services
            .iter()
            .find(|(id, _)| *id == number)
            .map(|(_, s)| s)
    }

    /// Every service the SDT named, as `(program_number, text)` in section order:
    /// the SDT describes the whole transport stream, so a multi-program
    /// multiplex reports one entry per program regardless of which one is selected.
    /// Empty for a stream with no SDT.
    pub fn services(&self) -> impl Iterator<Item = (u16, &ServiceInfo)> + '_ {
        self.services.iter().map(|(id, s)| (*id, s))
    }

    /// Every EIT present/following event parsed so far, in arrival order.
    /// Empty for a stream with no EIT, or before the table parses.
    pub fn eit_events(&self) -> &[EitEvent] {
        &self.eit_events
    }

    /// Take every EIT schedule event parsed since the last call, in arrival order,
    /// leaving the queue empty. Empty for a stream carrying no schedule
    /// table, and for one whose schedule sections have all been read already.
    pub fn take_eit_schedule(&mut self) -> Vec<EitEvent> {
        core::mem::take(&mut self.eit_schedule)
    }

    /// A counter bumped every time [`eit_events`](Self::eit_events) changes. A
    /// caller that posts the events compares it with the value it last posted at,
    /// so a table repeating its `version_number` costs nothing.
    pub fn eit_generation(&self) -> u64 {
        self.eit_generation
    }

    // the media ahead comes from another muxer, whose timestamps and PIDs can be any
    pub fn start_discontinuity(&mut self) {
        // spliced muxers often reuse the same PAT and PMT versions
        self.pat_version = None;
        for program in &mut self.programs {
            program.pmt_crc = None;
            program.next_pmt_replaces_streams = true;
        }
        self.timestamps = TimestampExtender::default();
        self.latest_pcr_90khz = None;
    }

    pub(crate) fn awaits_pmt(&self) -> bool {
        self.active_program()
            .is_none_or(|program| program.pmt_crc.is_none())
    }

    /// Opus channel count for `pid`, if its PMT entry is a private (0x06) stream
    /// carrying the 'Opus' registration descriptor; `None` for any other stream.
    pub fn opus_channels(&self, pid: u16) -> Option<u8> {
        self.opus_config(pid).map(|config| config.channels)
    }

    pub fn opus_config(&self, pid: u16) -> Option<crate::opusparse::OpusChannelConfig> {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .and_then(|s| s.opus)
    }

    /// Whether `pid` is a private (0x06) stream carrying an AC-3 descriptor (the
    /// DVB AC-3 carriage); `false` for any other stream.
    pub fn is_dvb_ac3(&self, pid: u16) -> bool {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .is_some_and(|s| s.ac3)
    }

    pub(crate) fn is_enhancement_layer(&self, pid: u16) -> bool {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .is_some_and(|s| s.dolby_vision_base_pid.is_some())
    }

    pub fn is_ac4(&self, pid: u16) -> bool {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .is_some_and(|s| s.ac4)
    }

    /// Whether `pid` is a KLV metadata stream (a private 0x06 stream with a 'KLVA'
    /// registration, or a metadata-in-PES 0x15 stream whose metadata_descriptor
    /// names no other format); `false` for any other.
    pub fn is_klv(&self, pid: u16) -> bool {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .is_some_and(|s| s.klv)
    }

    pub fn jpeg_xs(&self, pid: u16) -> Option<JxsVideoDescriptor> {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .and_then(|s| s.jpeg_xs)
    }

    pub fn is_id3(&self, pid: u16) -> bool {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .is_some_and(|s| s.id3)
    }

    pub fn is_st2038(&self, pid: u16) -> bool {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .is_some_and(|s| s.st2038)
    }

    /// Whether `pid` is an AV1 video stream (a private 0x06 stream with an AV1
    /// registration descriptor); `false` for any other stream.
    pub fn is_av1(&self, pid: u16) -> bool {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .is_some_and(|s| s.av1)
    }

    /// The DVB `subtitling_descriptor` entry of `pid`, if its PMT entry is a
    /// private (0x06) stream carrying one; `None` for any other stream.
    pub fn subtitling(&self, pid: u16) -> Option<(u8, u16, u16)> {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .and_then(|s| s.subtitling)
    }

    /// The teletext service of `pid`, if its PMT entry is a private (0x06) stream
    /// carrying a `teletext_descriptor`; `None` for any other stream.
    pub fn teletext(&self, pid: u16) -> Option<TeletextService> {
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .and_then(|s| s.teletext)
    }

    // the latest PCR, on the timeline the unit stamps are extended to
    pub(crate) fn clock_90khz(&self) -> Option<u64> {
        let pcr = self.latest_pcr_90khz?;
        Some(
            self.timestamps
                .latest
                .map_or(pcr, |reference| extend_timestamp(pcr, reference)),
        )
    }

    /// The PID of the first video elementary stream (H.264 or H.265), if any.
    pub fn video_pid(&self) -> Option<u16> {
        self.streams()
            .iter()
            .find(|s| s.stream_type == STREAM_TYPE_H264 || s.stream_type == STREAM_TYPE_H265)
            .map(|s| s.pid)
    }

    /// Feed one TS packet (must be [`TS_PACKET_LEN`] bytes starting at the sync
    /// byte). Malformed or short packets are ignored, a packet repeating its
    /// PID's continuity counter and payload once is a duplicate and skipped, and
    /// a gap in the counter drops that PID's partial section, and its partial PES
    /// unless the packet starts the next one. Completed access units accumulate;
    /// drain them with [`take_units`](Self::take_units).
    pub fn push_packet(&mut self, pkt: &[u8]) {
        let input_offset = self.input_bytes;
        self.skip_input(pkt.len());
        if let Some(pkt) = pkt.first_chunk::<TS_PACKET_LEN>() {
            self.read_packet(input_offset, pkt);
        }
    }

    fn skip_input(&mut self, bytes: usize) {
        self.input_bytes = self.input_bytes.saturating_add(bytes as u64);
    }

    fn read_packet(&mut self, input_offset: u64, pkt: &[u8; TS_PACKET_LEN]) {
        if pkt[0] != SYNC_BYTE {
            return;
        }
        let pusi = pkt[1] & 0x40 != 0;
        let pid = packet_pid(pkt);
        let afc = (pkt[3] >> 4) & 0x03;
        let continuity_counter = pkt[3] & 0x0F;
        let has_adaptation_field = afc & 0x02 != 0;
        let discontinuity = adaptation_flag(pkt, DISCONTINUITY_INDICATOR);
        let table = self.psi_table_of(pid);
        let pcr = self
            .is_active_pcr_pid(pid)
            .then(|| packet_pcr(pkt))
            .flatten();
        if let Some(pcr) = pcr {
            self.latest_pcr_90khz = Some(pcr.pcr_27mhz / SYSTEM_CLOCK_TICKS_PER_90KHZ);
        }
        if self.pcr_only {
            self.pcr_samples.extend(pcr);
            if !matches!(table, Some(PsiTable::Pat | PsiTable::Pmt(_))) {
                return;
            }
        }
        let stream_type = self.stream_type_of(pid);
        if table.is_none() && stream_type.is_none() {
            self.hold_before_pmt(pid, input_offset, pkt);
            return;
        }
        if afc & 0x01 == 0 {
            if discontinuity {
                self.continuity.retain(|state| state.pid != pid);
            }
            return; // an adaptation-field-only packet does not advance the counter
        }

        // Locate the payload after any adaptation field.
        let mut off = 4;
        if has_adaptation_field {
            // adaptation field present: its length byte, then that many bytes.
            let af_len = pkt[4] as usize;
            off = 5 + af_len;
        }
        let payload = pkt.get(off..).unwrap_or_default();
        let continuity = self.check_continuity(pid, continuity_counter, discontinuity, payload);
        match continuity {
            Continuity::Duplicate => return,
            // a unit start after the gap ends the PES before it, which is whole at a splice of two muxers
            Continuity::Lost if pusi => self.discard_partial_section(pid),
            Continuity::Lost => self.discard_partial(pid),
            Continuity::InSequence => {}
        }
        // spliced muxers often reuse the same PAT and PMT versions
        if continuity == Continuity::Lost {
            match table {
                Some(PsiTable::Pat) => self.pat_version = None,
                Some(PsiTable::Pmt(_)) => {
                    for program in self.programs.iter_mut().filter(|p| p.pmt_pid == pid) {
                        program.pmt_crc = None;
                    }
                }
                _ => {}
            }
        }
        if payload.is_empty() {
            return; // no payload
        }

        if let Some(table) = table {
            let pmt_was_missing = self.streams().is_empty();
            for section in self.collect_sections(pid, table, payload, pusi) {
                match table {
                    PsiTable::Pat => self.parse_pat(&section),
                    PsiTable::Sdt => self.parse_sdt(&section),
                    PsiTable::Eit => self.parse_eit(&section),
                    PsiTable::Pmt(program_index) => self.parse_pmt(program_index, &section),
                    PsiTable::SpliceInfo => self.take_splice_info(pid, &section),
                }
            }
            if pmt_was_missing && !self.streams().is_empty() {
                for held in core::mem::take(&mut self.packets_before_pmt) {
                    self.read_packet(held.input_offset, &held.bytes);
                }
            }
        } else if let Some(stream_type) = stream_type {
            self.accumulate_pes(pid, stream_type, input_offset, payload, pusi);
        }
    }

    fn hold_before_pmt(&mut self, pid: u16, input_offset: u64, pkt: &[u8; TS_PACKET_LEN]) {
        if pid == PID_NULL || !self.streams().is_empty() {
            return;
        }
        if self.packets_before_pmt.len() == MAX_PACKETS_BEFORE_PMT {
            self.packets_before_pmt.pop_front();
        }
        self.packets_before_pmt.push_back(HeldPacket {
            input_offset,
            bytes: *pkt,
        });
    }

    fn check_continuity(
        &mut self,
        pid: u16,
        counter: u8,
        discontinuity: bool,
        payload: &[u8],
    ) -> Continuity {
        let mut current = PidContinuity {
            pid,
            counter,
            duplicate_seen: false,
            payload: [0; TS_PACKET_LEN],
            payload_len: payload.len(),
        };
        current.payload[..payload.len()].copy_from_slice(payload);
        let Some(state) = self.continuity.iter_mut().find(|state| state.pid == pid) else {
            self.continuity.push(current);
            return Continuity::InSequence;
        };
        let previous = core::mem::replace(state, current);
        if discontinuity || counter == (previous.counter + 1) % CONTINUITY_COUNTER_MODULUS {
            return Continuity::InSequence;
        }
        let repeats_payload = previous.payload[..previous.payload_len] == *payload;
        if counter == previous.counter && repeats_payload && !previous.duplicate_seen {
            state.duplicate_seen = true;
            return Continuity::Duplicate;
        }
        Continuity::Lost
    }

    fn discard_partial(&mut self, pid: u16) {
        self.pending.retain(|pes| pes.pid != pid);
        self.discard_partial_section(pid);
    }

    fn discard_partial_section(&mut self, pid: u16) {
        if let Some((_, section)) = self
            .pending_sections
            .iter_mut()
            .find(|(known, _)| *known == pid)
        {
            section.clear();
        }
    }

    fn psi_table_of(&self, pid: u16) -> Option<PsiTable> {
        match pid {
            PID_PAT => Some(PsiTable::Pat),
            PID_SDT => Some(PsiTable::Sdt),
            PID_EIT => Some(PsiTable::Eit),
            _ => self
                .programs
                .iter()
                .position(|p| p.pmt_pid == pid)
                .map(PsiTable::Pmt)
                .or_else(|| {
                    (self.stream_type_of(pid) == Some(STREAM_TYPE_SCTE35))
                        .then_some(PsiTable::SpliceInfo)
                }),
        }
    }

    // a well-formed splice_info_section joins the units in arrival order, untimed
    fn take_splice_info(&mut self, pid: u16, section: &[u8]) {
        let Some(section) = crate::scte35::shift_pts_adjustment(section, 0) else {
            return;
        };
        self.completed.push(EsUnit {
            pid,
            stream_type: STREAM_TYPE_SCTE35,
            pts_90khz: None,
            dts_90khz: None,
            sample_aes_at: None,
            data: section,
        });
    }

    fn collect_sections(
        &mut self,
        pid: u16,
        table: PsiTable,
        payload: &[u8],
        pusi: bool,
    ) -> Vec<Vec<u8>> {
        let max_section_bytes = match table {
            PsiTable::Eit => MAX_EIT_SECTION_BYTES,
            PsiTable::Pat | PsiTable::Sdt | PsiTable::Pmt(_) => MAX_PAT_PMT_SDT_SECTION_BYTES,
            PsiTable::SpliceInfo => crate::scte35::MAX_SPLICE_INFO_SECTION_BYTES,
        };
        let slot = match self
            .pending_sections
            .iter()
            .position(|(known, _)| *known == pid)
        {
            Some(slot) => slot,
            None => {
                self.pending_sections.push((pid, Vec::new()));
                self.pending_sections.len() - 1
            }
        };
        collect_sections(
            &mut self.pending_sections[slot].1,
            payload,
            pusi,
            max_section_bytes,
        )
    }

    /// Drain the access units completed so far, synthesizing a PTS for each
    /// unstamped video unit that qualifies (see `VideoPtsSynth`).
    pub fn take_units(&mut self) -> Vec<EsUnit> {
        let units = core::mem::take(&mut self.completed);
        let mut released = Vec::with_capacity(units.len());
        for mut unit in units {
            let Some((slot, codec)) = self.synthesize_video_pts(&mut unit) else {
                released.push(unit);
                continue;
            };
            let stamped = unit.pts_90khz.is_some();
            released.extend(self.video_pts[slot].leading.pass(
                unit,
                stamped,
                |leading, first_stamped| backfill_leading_video(codec, leading, first_stamped),
            ));
        }
        if self.end_of_stream {
            for stream in &mut self.video_pts {
                released.extend(stream.leading.release());
            }
        }
        released
    }

    /// Run one unit through its stream's [`VideoPtsSynth`], returning the
    /// stream's slot. A non-video unit, and any video PID past
    /// [`MAX_VIDEO_PTS_STREAMS`], passes through.
    fn synthesize_video_pts(&mut self, unit: &mut EsUnit) -> Option<(usize, VideoCodec)> {
        let codec = video_codec(unit.stream_type)?;
        let slot = match self
            .video_pts
            .iter()
            .position(|stream| stream.pid == unit.pid)
        {
            Some(slot) => slot,
            None if self.video_pts.len() < MAX_VIDEO_PTS_STREAMS => {
                self.video_pts.push(VideoStreamTiming {
                    pid: unit.pid,
                    synth: VideoPtsSynth::default(),
                    leading: LeadingUnits::default(),
                });
                self.video_pts.len() - 1
            }
            None => return None,
        };
        self.video_pts[slot].synth.stamp(
            codec,
            &unit.data,
            &mut unit.pts_90khz,
            &mut unit.dts_90khz,
        );
        Some((slot, codec))
    }

    /// Finalize any PES still being reassembled (call at end of stream). The
    /// units land in the queue drained by [`take_units`](Self::take_units).
    pub fn flush(&mut self) {
        self.finish_pending();
        self.end_of_stream = true;
    }

    pub(crate) fn finish_pending(&mut self) {
        for index in 0..self.pending.len() {
            self.read_pes_header(index);
        }
        for p in core::mem::take(&mut self.pending) {
            Self::finish(&mut self.completed, p);
        }
    }

    fn stream_type_of(&self, pid: u16) -> Option<u8> {
        // Route PES through the active program only (PIDs may recur across
        // programs; only the selected one's streams accumulate).
        self.streams()
            .iter()
            .find(|s| s.pid == pid)
            .map(|s| s.stream_type)
    }

    /// The PSI section payload bounds: bytes `[3 .. 3 + section_length - 4]`
    /// (after the table-id + length header, before the trailing 4-byte CRC).
    fn section_body(section: &[u8]) -> Option<&[u8]> {
        if section.len() < 3 {
            return None;
        }
        let section_length = (((section[1] & 0x0F) as usize) << 8) | section[2] as usize;
        let total = 3 + section_length;
        if section_length < 4 + 5 || total > section.len() {
            return None;
        }
        // Body excludes the 8-byte common header start we index from section[3],
        // and the 4-byte CRC at the end.
        section.get(..total - 4)
    }

    /// The section body of a section whose trailing MPEG-2 CRC-32 checks out (the
    /// CRC over a section including its own 4 CRC bytes is 0 when it matches),
    /// else `None`. Used for the SDT and the EIT: their PIDs carry several tables, a
    /// section can start mid-stream, and unlike a PAT/PMT PID nothing later
    /// cross-checks the text they carry, so a bad section must not become a tag.
    fn checked_section_body(section: &[u8]) -> Option<&[u8]> {
        let body = Self::section_body(section)?;
        let whole = section.get(..body.len() + 4)?;
        (mpeg_crc32(whole) == 0).then_some(body)
    }

    fn parse_pat(&mut self, section: &[u8]) {
        if section.first() != Some(&0x00) {
            return; // table_id 0x00 = PAT
        }
        // a repeat of the PAT in force carries nothing new, and a changed one must pass its CRC
        let body = match self.pat_version {
            None => Self::section_body(section),
            Some(_) => Self::checked_section_body(section),
        };
        let Some(body) = body else {
            return;
        };
        // current_next_indicator 0 marks a version not yet in force
        if self.pat_version.is_some() && body[5] & 0x01 == 0 {
            return;
        }
        let version = (body[5] >> 1) & 0x1F;
        if self.pat_version == Some(version) {
            return;
        }
        self.pat_version = Some(version);
        self.transport_stream_id = u16::from_be_bytes([body[3], body[4]]);
        let previous_programs = core::mem::take(&mut self.programs);
        // Program loop starts at section[8] (after the 8-byte PSI header). The
        // body is already CRC-bounded by section_body, so the walk is bounded.
        let mut i = 8;
        while i + 4 <= body.len() {
            let program_number = ((body[i] as u16) << 8) | body[i + 1] as u16;
            let pid = (((body[i + 2] & 0x1F) as u16) << 8) | body[i + 3] as u16;
            // program_number 0 is the NIT pointer, not a program: skip it.
            if program_number != 0 {
                let known = previous_programs
                    .iter()
                    .find(|p| p.number == program_number);
                self.programs.push(match known {
                    Some(known) if known.pmt_pid == pid => known.clone(),
                    // a PMT on a new PID is read whatever its version
                    Some(known) => TsProgram {
                        pmt_pid: pid,
                        pmt_crc: None,
                        ..known.clone()
                    },
                    None => TsProgram {
                        number: program_number,
                        pmt_pid: pid,
                        streams: Vec::new(),
                        pmt_crc: None,
                        next_pmt_replaces_streams: false,
                        pcr_pid: None,
                    },
                });
            }
            i += 4;
        }
    }

    /// Parse an SDT section (PID 0x11, `table_id` 0x42) into the per-service
    /// name / provider text: the service loop follows the 8-byte PSI header,
    /// `original_network_id` and a reserved byte, and each entry's descriptor loop
    /// carries the DVB `service_descriptor`. First SDT wins (no version
    /// handling). The CRC is verified
    /// ([`checked_section_body`](Self::checked_section_body)) and every length is
    /// bounds-checked, so a malformed or unrelated section on this PID is ignored
    /// rather than yielding garbled text.
    fn parse_sdt(&mut self, section: &[u8]) {
        if !self.services.is_empty() {
            return;
        }
        if section.first() != Some(&TABLE_ID_SDT) {
            return; // an other-TS SDT (0x46), a BAT or an EIT sharing the PID
        }
        let Some(body) = Self::checked_section_body(section) else {
            return;
        };
        let mut i = 11usize;
        while i + 5 <= body.len() {
            let service_id = ((body[i] as u16) << 8) | body[i + 1] as u16;
            let loop_len = (((body[i + 3] & 0x0F) as usize) << 8) | body[i + 4] as usize;
            // A descriptor loop declared past the section end abandons the walk:
            // the count is attacker-controlled.
            let Some(desc) = body.get(i + 5..i + 5 + loop_len) else {
                return;
            };
            if let Some(info) = parse_service_descriptor(desc) {
                self.services.push((service_id, info));
            }
            i = i.saturating_add(5).saturating_add(loop_len);
        }
    }

    /// Parse a DVB EIT section (PID 0x12) into the per-service event text, start
    /// time and duration. The event loop follows the 14-byte
    /// header, and each entry's descriptor loop carries the
    /// `short_event_descriptor`. `table_id` 0x4E is present/following, whose
    /// section 0 is the event on air and section 1 the one after it; 0x50..=0x5F
    /// are the schedule tables, which carry many events per section and are
    /// segmented, so any `section_number` is valid there.
    ///
    /// Unlike the SDT these tables update mid-stream, so rather than
    /// "first wins" a section is read when its `version_number` differs from the
    /// one last accepted for the same `(service_id, table_id, section_number)`.
    /// The CRC is verified ([`checked_section_body`](Self::checked_section_body))
    /// and every length is bounds-checked, so a malformed section is ignored
    /// rather than yielding garbled text.
    fn parse_eit(&mut self, section: &[u8]) {
        let Some(&table_id) = section.first() else {
            return;
        };
        if table_id != TABLE_ID_EIT_PRESENT_FOLLOWING && !TABLE_ID_EIT_SCHEDULE.contains(&table_id)
        {
            return; // an other-TS EIT
        }
        let Some(body) = Self::checked_section_body(section) else {
            return;
        };
        // The 14-byte EIT header: the 8-byte PSI common header, then
        // transport_stream_id, original_network_id, segment_last_section_number
        // and last_table_id.
        if body.len() < 14 {
            return;
        }
        let table_id = body[0];
        let service_id = ((body[3] as u16) << 8) | body[4] as u16;
        // current_next_indicator 0 marks a version not yet in force: its events
        // are not what the service is showing.
        if body[5] & 0x01 == 0 {
            return;
        }
        let version = (body[5] >> 1) & 0x1F;
        let section_number = body[6];
        let slot = if TABLE_ID_EIT_SCHEDULE.contains(&table_id) {
            EitSlot::Schedule
        } else if section_number == 0 {
            EitSlot::Present
        } else if section_number == 1 {
            EitSlot::Following
        } else {
            return; // present/following is sections 0 and 1 only
        };
        if !self.accept_eit_version(service_id, table_id, section_number, version) {
            return;
        }
        let mut i = 14usize;
        // Each event: event_id, a 5-byte start_time, a 3-byte duration, then
        // running_status / free_CA_mode / descriptors_loop_length.
        while i + 12 <= body.len() {
            let event_id = ((body[i] as u16) << 8) | body[i + 1] as u16;
            let start_unix_secs = mjd_bcd_to_unix_secs([
                body[i + 2],
                body[i + 3],
                body[i + 4],
                body[i + 5],
                body[i + 6],
            ]);
            let duration_secs =
                bcd_hms_secs([body[i + 7], body[i + 8], body[i + 9]]).unwrap_or(0) as u32;
            let loop_len = (((body[i + 10] & 0x0F) as usize) << 8) | body[i + 11] as usize;
            // A descriptor loop declared past the section end abandons the walk:
            // the count is attacker-controlled.
            let Some(desc) = body.get(i + 12..i + 12 + loop_len) else {
                return;
            };
            if let Some((name, text)) = parse_short_event_descriptor(desc) {
                self.record_eit_event(EitEvent {
                    service_id,
                    event_id,
                    slot,
                    name,
                    text,
                    start_unix_secs,
                    duration_secs,
                });
            }
            i = i.saturating_add(12).saturating_add(loop_len);
        }
    }

    /// Whether an EIT section carries a version not yet read, recording it when so.
    /// Past [`MAX_EIT_VERSION_SLOTS`] the list stops growing, so a stream churning
    /// `service_id`s cannot cost unbounded memory.
    fn accept_eit_version(
        &mut self,
        service_id: u16,
        table_id: u8,
        section_number: u8,
        version: u8,
    ) -> bool {
        if let Some(slot) = self
            .eit_versions
            .iter_mut()
            .find(|(id, table, section, _)| {
                *id == service_id && *table == table_id && *section == section_number
            })
        {
            if slot.3 == version {
                return false;
            }
            slot.3 = version;
            return true;
        }
        if self.eit_versions.len() >= MAX_EIT_VERSION_SLOTS {
            return false;
        }
        self.eit_versions
            .push((service_id, table_id, section_number, version));
        true
    }

    /// Record one event. A present/following event replaces whatever the same
    /// `(service_id, slot)` held and bumps the generation so the element layer
    /// re-posts; a schedule event joins the drain queue, and is dropped once that
    /// queue is full so the older events survive.
    fn record_eit_event(&mut self, event: EitEvent) {
        if event.slot == EitSlot::Schedule {
            if self.eit_schedule.len() < MAX_EIT_SCHEDULE_EVENTS {
                self.eit_schedule.push(event);
            }
            return;
        }
        let held = self
            .eit_events
            .iter()
            .position(|e| e.service_id == event.service_id && e.slot == event.slot);
        match held {
            Some(i) => self.eit_events[i] = event,
            None if self.eit_events.len() < MAX_EIT_EVENTS => self.eit_events.push(event),
            None => return,
        }
        self.eit_generation = self.eit_generation.saturating_add(1);
    }

    fn parse_pmt(&mut self, pmt_pid_program: usize, section: &[u8]) {
        if section.first() != Some(&0x02) {
            return; // table_id 0x02 = PMT
        }
        // programs can share one PMT PID, and the section's table_id_extension names its program
        let pmt_pid = self.programs[pmt_pid_program].pmt_pid;
        let Some(program_number) = section.get(3..5).map(|n| u16::from_be_bytes([n[0], n[1]]))
        else {
            return;
        };
        let Some(prog_idx) = self
            .programs
            .iter()
            .position(|p| p.pmt_pid == pmt_pid && p.number == program_number)
        else {
            return;
        };
        let known_crc = self.programs[prog_idx].pmt_crc;
        // a repeat of the PMT in force carries nothing new, and a changed one must pass its CRC
        let body = match known_crc {
            None => Self::section_body(section),
            Some(_) => Self::checked_section_body(section),
        };
        let Some(body) = body else {
            return;
        };
        if body.len() < 12 {
            return;
        }
        // current_next_indicator 0 marks a version not yet in force
        if known_crc.is_some() && body[5] & 0x01 == 0 {
            return;
        }
        // HLS packagers can keep the version where a clear lead ends and the types change to encrypted ones
        let crc = *section[body.len()..]
            .first_chunk()
            .expect("the section body ends ahead of its CRC");
        if known_crc == Some(crc) {
            return;
        }
        let program_info_length = (((body[10] & 0x0F) as usize) << 8) | body[11] as usize;
        let mut i = 12usize.saturating_add(program_info_length);
        // gst skips a PMT that lists no streams, some muxers send one ahead of the real PMT
        if i.saturating_add(5) > body.len() {
            return;
        }
        let program_descriptors = &body[12..i];
        self.programs[prog_idx].pmt_crc = Some(crc);
        let replaces_streams =
            core::mem::take(&mut self.programs[prog_idx].next_pmt_replaces_streams);
        if replaces_streams {
            self.programs[prog_idx].streams.clear();
        }
        self.programs[prog_idx].pcr_pid = Some((((body[8] & 0x1F) as u16) << 8) | body[9] as u16);
        while i + 5 <= body.len() {
            let sample_aes = SAMPLE_AES_CARRIAGES
                .iter()
                .find(|carriage| carriage.encrypted == body[i]);
            let stream_type = sample_aes.map_or(body[i], |carriage| carriage.clear);
            let pid = (((body[i + 1] & 0x1F) as u16) << 8) | body[i + 2] as u16;
            let es_info_length = (((body[i + 3] & 0x0F) as usize) << 8) | body[i + 4] as usize;
            // Bounds-check the descriptor slice: a bogus es_info_length must not
            // read past the section body (the count is attacker-controlled).
            let descriptors = body.get(i + 5..i + 5 + es_info_length);
            // Only a private (0x06) stream needs its descriptors inspected to tell
            // Opus / AC-3 / KLV apart from an unidentified private stream; the
            // language descriptor rides any stream type.
            let private = descriptors.filter(|_| stream_type == STREAM_TYPE_PRIVATE_PES);
            let opus = private.and_then(parse_opus_descriptors);
            let ac3 =
                private.is_some_and(|d| has_codec_descriptor(d, DESC_TAG_AC3, AC3_REGISTRATION_ID));
            // A metadata-in-PES (0x15) stream is KLV unless its metadata_descriptor
            // names another format, such as Apple's timed ID3; a private 0x06 needs
            // the 'KLVA' registration.
            let metadata = descriptors.filter(|_| stream_type == STREAM_TYPE_METADATA_PES);
            let metadata_format = metadata.and_then(declared_metadata_format);
            let id3 = metadata_format == Some(ID3_FORMAT_ID.as_slice())
                || metadata.is_some_and(|d| has_registration(d, &[ID3_FORMAT_ID]));
            let klv = (stream_type == STREAM_TYPE_METADATA_PES
                && !id3
                && metadata_format.is_none_or(|format| format == KLVA_REGISTRATION_ID))
                || private.is_some_and(|d| has_registration(d, &[KLVA_REGISTRATION_ID]));
            let dolby_vision_base_pid = descriptors
                .filter(|_| matches!(stream_type, STREAM_TYPE_PRIVATE_PES | STREAM_TYPE_H265))
                .and_then(dolby_vision_base_pid);
            // DVB E-AC-3, incompatible Dolby Vision and every DTS form go on under the codec's own type, so a reader has one type to match
            let stream_type = if private
                .is_some_and(|d| has_codec_descriptor(d, DESC_TAG_EAC3, EAC3_REGISTRATION_ID))
            {
                STREAM_TYPE_EAC3
            } else if private.is_some_and(carries_dolby_vision_hevc) {
                STREAM_TYPE_H265
            } else if is_dts(stream_type, descriptors.unwrap_or(&[]), program_descriptors) {
                STREAM_TYPE_DTS
            } else if dolby_vision_base_pid.is_some() {
                // whatever the PMT has, so an H.265 reader takes the base layer
                STREAM_TYPE_PRIVATE_PES
            } else {
                stream_type
            };
            let mut es = ElementaryStream {
                pid,
                stream_type,
                opus,
                ac3,
                ac4: private.is_some_and(has_ac4_descriptor),
                dolby_vision_base_pid,
                klv,
                av1: private.is_some_and(|d| {
                    has_registration(d, &[AV1_REGISTRATION_ID, AV1_REGISTRATION_ID_GSTREAMER])
                }),
                subtitling: private.and_then(parse_subtitling_descriptor),
                teletext: private.and_then(parse_teletext_descriptor),
                language: descriptors.and_then(parse_iso639_language),
                st2038: private.is_some_and(|d| has_registration(d, &[VANC_REGISTRATION_ID])),
                jpeg_xs: descriptors
                    .filter(|_| stream_type == STREAM_TYPE_JPEG_XS)
                    .and_then(parse_jxs_video_descriptor),
                id3,
                sample_aes: sample_aes.is_some(),
            };
            let streams = &mut self.programs[prog_idx].streams;
            // a PID listed twice takes its last entry's type, as ffmpeg does
            match streams.iter_mut().find(|listed| listed.pid == pid) {
                Some(listed) => {
                    es.language = es.language.or(listed.language);
                    *listed = es;
                }
                None => streams.push(es),
            }
            i = i.saturating_add(5).saturating_add(es_info_length);
        }
        if replaces_streams {
            let programs = &self.programs;
            self.video_pts.retain(|timing| {
                programs
                    .iter()
                    .any(|program| program.streams.iter().any(|es| es.pid == timing.pid))
            });
        }
    }

    fn accumulate_pes(
        &mut self,
        pid: u16,
        stream_type: u8,
        input_offset: u64,
        payload: &[u8],
        pusi: bool,
    ) {
        if pusi {
            // A new PES starts: finalize the previous one for this PID.
            if let Some(idx) = self.pending.iter().position(|p| p.pid == pid) {
                self.read_pes_header(idx);
                let prev = self.pending.swap_remove(idx);
                Self::finish(&mut self.completed, prev);
            }
            let sample_aes = self
                .streams()
                .iter()
                .any(|stream| stream.pid == pid && stream.sample_aes);
            let missing_bytes = self.missing_subtitle_bytes(pid, payload);
            self.pending.push(PendingPes {
                pid,
                stream_type,
                pts_90khz: None,
                dts_90khz: None,
                sample_aes_at: sample_aes.then_some(input_offset),
                data: payload.to_vec(),
                header_read: false,
                missing_bytes,
            });
            self.read_complete_pes_header(self.pending.len() - 1);
            self.finish_whole_subtitle(self.pending.len() - 1);
        } else if let Some(idx) = self.pending.iter().position(|p| p.pid == pid) {
            // Continuation of the current PES. Drop a PES that overruns the cap
            // rather than growing the buffer on an endless continuation run; the
            // next payload-unit-start resyncs a fresh PES on this PID.
            if self.pending[idx].data.len().saturating_add(payload.len()) > MAX_PES_BYTES {
                self.pending.swap_remove(idx);
            } else {
                self.pending[idx].data.extend_from_slice(payload);
                self.read_complete_pes_header(idx);
                if let Some(missing) = &mut self.pending[idx].missing_bytes {
                    *missing = missing.saturating_sub(payload.len());
                }
                self.finish_whole_subtitle(idx);
            }
        }
    }

    // the next subtitle can be minutes away, so one with a PES length does not wait for it
    fn missing_subtitle_bytes(&self, pid: u16, first_payload: &[u8]) -> Option<usize> {
        if self.subtitling(pid).is_none() && self.teletext(pid).is_none() {
            return None;
        }
        let length_field = first_payload.get(4..PES_LENGTH_END)?;
        match u16::from_be_bytes([length_field[0], length_field[1]]) {
            0 => None,
            length => {
                Some((PES_LENGTH_END + usize::from(length)).saturating_sub(first_payload.len()))
            }
        }
    }

    fn finish_whole_subtitle(&mut self, index: usize) {
        if self.pending[index].missing_bytes == Some(0) {
            self.read_pes_header(index);
            let whole = self.pending.swap_remove(index);
            Self::finish(&mut self.completed, whole);
        }
    }

    fn read_complete_pes_header(&mut self, index: usize) {
        if pes_header_complete(&self.pending[index].data) {
            self.read_pes_header(index);
        }
    }

    fn read_pes_header(&mut self, index: usize) {
        const MAX_PTS_DTS_GAP_90KHZ: u64 = 5 * PES_CLOCK_HZ as u64;
        let pending = &self.pending[index];
        if pending.header_read {
            return;
        }
        let (pts, dts, es) = parse_pes_header(&pending.data);
        let header_len = pending.data.len() - es.len();
        let pid = pending.pid;
        // ISO 13818-1 T-STD holds a PES stamp less than a second ahead of the PCR
        let (mut pts, dts) = self.timestamps.extend(pid, pts, dts, self.latest_pcr_90khz);
        // gst's tsdemux keeps only the DTS when the two are further apart than any reorder
        if let (Some(raw_pts), Some(raw_dts)) = (pts, dts) {
            if raw_pts.abs_diff(raw_dts) > MAX_PTS_DTS_GAP_90KHZ {
                pts = dts;
            }
        }
        let pending = &mut self.pending[index];
        pending.pts_90khz = pts;
        pending.dts_90khz = dts;
        pending.data.drain(..header_len);
        pending.header_read = true;
    }

    fn finish(completed: &mut Vec<EsUnit>, p: PendingPes) {
        if p.data.is_empty() {
            return;
        }
        completed.push(EsUnit {
            pid: p.pid,
            stream_type: p.stream_type,
            pts_90khz: p.pts_90khz,
            dts_90khz: p.dts_90khz,
            sample_aes_at: p.sample_aes_at,
            data: p.data,
        });
    }
}

fn collect_sections(
    pending: &mut Vec<u8>,
    payload: &[u8],
    pusi: bool,
    max_section_bytes: usize,
) -> Vec<Vec<u8>> {
    let mut sections = Vec::new();
    if !pusi {
        if pending.is_empty() {
            return sections; // no section open on this PID
        }
        pending.extend_from_slice(payload);
        drain_complete_sections(pending, max_section_bytes, &mut sections);
        return sections;
    }
    let pointer_and_rest = payload
        .split_first()
        .and_then(|(&pointer, rest)| rest.split_at_checked(usize::from(pointer)));
    let Some((previous_section_tail, new_sections)) = pointer_and_rest else {
        pending.clear();
        return sections;
    };
    if !pending.is_empty() {
        pending.extend_from_slice(previous_section_tail);
        drain_complete_sections(pending, max_section_bytes, &mut sections);
    }
    pending.clear();
    pending.extend_from_slice(new_sections);
    drain_complete_sections(pending, max_section_bytes, &mut sections);
    sections
}

fn drain_complete_sections(
    pending: &mut Vec<u8>,
    max_section_bytes: usize,
    sections: &mut Vec<Vec<u8>>,
) {
    loop {
        if pending.first() == Some(&PSI_STUFFING_BYTE) {
            pending.clear();
            return;
        }
        let Some(&[length_high, length_low]) = pending.get(1..PSI_SECTION_HEADER_LEN) else {
            return;
        };
        let section_length = (usize::from(length_high & 0x0F) << 8) | usize::from(length_low);
        let total = PSI_SECTION_HEADER_LEN + section_length;
        if total > max_section_bytes {
            pending.clear();
            return;
        }
        if pending.len() < total {
            return;
        }
        sections.push(pending.drain(..total).collect());
    }
}

pub fn ticks_90khz_to_ns(ticks: u64) -> u64 {
    (ticks as u128 * 1_000_000_000 / 90_000) as u64
}

pub(crate) fn packet_pid(pkt: &[u8; TS_PACKET_LEN]) -> u16 {
    (u16::from(pkt[1] & 0x1F) << 8) | u16::from(pkt[2])
}

fn adaptation_flag(pkt: &[u8; TS_PACKET_LEN], flag: u8) -> bool {
    let has_adaptation_field = (pkt[3] >> 4) & 0x02 != 0;
    has_adaptation_field && pkt[4] > 0 && pkt[5] & flag != 0
}

pub(crate) fn is_random_access_point(pkt: &[u8; TS_PACKET_LEN]) -> bool {
    adaptation_flag(pkt, AF_FLAG_RANDOM_ACCESS)
}

// ISO/IEC 13818-1 2.4.3.5: a 33-bit 90 kHz base then a 9-bit extension, after the adaptation flags
pub(crate) fn packet_pcr(pkt: &[u8; TS_PACKET_LEN]) -> Option<PcrSample> {
    if !adaptation_flag(pkt, AF_FLAG_PCR) || usize::from(pkt[4]) < 1 + PCR_FIELD_LEN {
        return None;
    }
    let field = &pkt[6..6 + PCR_FIELD_LEN];
    let base = (u64::from(field[0]) << 25)
        | (u64::from(field[1]) << 17)
        | (u64::from(field[2]) << 9)
        | (u64::from(field[3]) << 1)
        | (u64::from(field[4]) >> 7);
    let extension = (u64::from(field[4] & 0x01) << 8) | u64::from(field[5]);
    Some(PcrSample {
        pcr_27mhz: base * SYSTEM_CLOCK_TICKS_PER_90KHZ + extension,
        discontinuity: adaptation_flag(pkt, DISCONTINUITY_INDICATOR),
    })
}

/// Takes a transport stream in order, cut by [`TsPacketSplitter`].
pub trait TsPacketReader {
    /// Bytes that belong to no packet, a 192-byte stream's first timestamp among them.
    fn skipped(&mut self, bytes: &[u8]);

    /// One packet from its sync byte up to the next packet's, so 188, 192 or 204
    /// bytes, or fewer at the end of the stream.
    fn packet(&mut self, stride_bytes: &[u8]);
}

impl TsPacketReader for TsDemuxer {
    // counted, so a unit's offset still matches the byte stream
    fn skipped(&mut self, bytes: &[u8]) {
        self.skip_input(bytes.len());
    }

    fn packet(&mut self, stride_bytes: &[u8]) {
        self.push_packet(&stride_bytes[..TS_PACKET_LEN]);
        self.skip_input(stride_bytes.len() - TS_PACKET_LEN);
    }
}

#[derive(Debug, Default)]
pub struct TsPacketSplitter {
    buffer: Vec<u8>,
    locked_stride: Option<usize>,
    // the last stride a following sync byte confirmed, kept across a resync
    confirmed_stride: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
enum StrideProbe {
    Locked(usize),
    Tentative(usize),
    // nothing past this packet is buffered yet, so its sync byte is unconfirmed
    Unconfirmed,
    FalseSync,
}

impl TsPacketSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, bytes: &[u8], reader: &mut impl TsPacketReader) {
        self.buffer.extend_from_slice(bytes);
        self.split(reader, false);
    }

    pub fn finish(&mut self, reader: &mut impl TsPacketReader) {
        self.split(reader, true);
        self.buffer.clear();
    }

    pub fn clear(&mut self) {
        self.buffer.clear();
        self.locked_stride = None;
    }

    fn split(&mut self, reader: &mut impl TsPacketReader, end_of_stream: bool) {
        let mut start = 0;
        let mut read = 0;
        loop {
            let Some(skipped) = self.buffer[start..].iter().position(|&b| b == SYNC_BYTE) else {
                start = self.buffer.len();
                break;
            };
            if skipped > 0 {
                self.locked_stride = None;
            }
            start += skipped;
            let packet_start = &self.buffer[start..];
            if packet_start.len() < TS_PACKET_LEN {
                break;
            }
            let probe = self
                .locked_stride
                .map_or_else(|| probe_stride(packet_start), StrideProbe::Locked);
            let stride = match probe {
                StrideProbe::Locked(stride) => {
                    self.locked_stride = Some(stride);
                    self.confirmed_stride = Some(stride);
                    stride
                }
                StrideProbe::Tentative(stride) => {
                    self.confirmed_stride = Some(stride);
                    stride
                }
                // a sync byte inside an M2TS timestamp prefix passes for a packet until the next one shows
                StrideProbe::Unconfirmed
                    if !end_of_stream
                        && self
                            .confirmed_stride
                            .is_some_and(|stride| stride != TS_PACKET_LEN) =>
                {
                    break
                }
                StrideProbe::Unconfirmed => TS_PACKET_LEN,
                StrideProbe::FalseSync => {
                    start += 1;
                    continue;
                }
            };
            if packet_start.len() < stride && !end_of_stream {
                break;
            }
            let end = start + stride.min(packet_start.len());
            reader.skipped(&self.buffer[read..start]);
            reader.packet(&self.buffer[start..end]);
            read = end;
            start = end;
        }
        reader.skipped(&self.buffer[read..start]);
        self.buffer.drain(..start);
    }
}

fn probe_stride(packet_start: &[u8]) -> StrideProbe {
    for stride in PACKET_STRIDES {
        let Some(confirmed) = confirmed_syncs(packet_start, stride) else {
            continue;
        };
        return match confirmed {
            STRIDE_LOCK_PACKETS => StrideProbe::Locked(stride),
            0 => StrideProbe::Unconfirmed,
            _ => StrideProbe::Tentative(stride),
        };
    }
    StrideProbe::FalseSync
}

/// The packet stride whose sync bytes recur through every packet of `header`, or
/// `None` when no stride shows the sync byte at least twice.
pub(crate) fn sniff_packet_stride(header: &[u8]) -> Option<usize> {
    PACKET_STRIDES.into_iter().find(|&stride| {
        let first_sync = if stride == M2TS_PACKET_STRIDE {
            M2TS_TIMESTAMP_PREFIX_LEN
        } else {
            0
        };
        let mut sync_positions = (first_sync..header.len()).step_by(stride);
        let packets = sync_positions.clone().count();
        packets >= 2 && sync_positions.all(|position| header[position] == SYNC_BYTE)
    })
}

// the latest PES pts in a stretch of transport stream that may start mid-packet, such as the tail of a file
pub(crate) fn latest_pts_90khz(ts: &[u8]) -> Option<u64> {
    let (first_sync, stride) = (0..ts.len().min(DVB_ASI_PACKET_STRIDE)).find_map(|at| {
        let packet_start = &ts[at..];
        if packet_start[0] != SYNC_BYTE {
            return None;
        }
        PACKET_STRIDES
            .into_iter()
            .find(|&stride| confirmed_syncs(packet_start, stride) == Some(STRIDE_LOCK_PACKETS))
            .map(|stride| (at, stride))
    })?;
    ts[first_sync..]
        .chunks(stride)
        .filter_map(|packet| packet.first_chunk::<TS_PACKET_LEN>())
        .filter_map(pes_start_pts)
        .max()
}

pub(crate) fn pes_start_pts(packet: &[u8; TS_PACKET_LEN]) -> Option<u64> {
    if !starts_unit(packet) {
        return None;
    }
    parse_pes_header(packet_payload(packet)?).0
}

pub(crate) fn starts_unit(packet: &[u8; TS_PACKET_LEN]) -> bool {
    packet[1] & PUSI_FLAG != 0
}

// `None` for a packet without a payload or a sync byte
pub(crate) fn packet_payload(packet: &[u8; TS_PACKET_LEN]) -> Option<&[u8]> {
    let afc = (packet[3] >> 4) & 0x03;
    if packet[0] != SYNC_BYTE || afc & 0x01 == 0 {
        return None;
    }
    let payload_at = if afc & 0x02 != 0 {
        5 + usize::from(packet[4])
    } else {
        4
    };
    packet.get(payload_at..)
}

fn confirmed_syncs(packet_start: &[u8], stride: usize) -> Option<usize> {
    let mut confirmed = 0;
    for following in 1..=STRIDE_LOCK_PACKETS {
        match packet_start.get(following * stride) {
            None => break,
            Some(&SYNC_BYTE) => confirmed += 1,
            Some(_) => return None,
        }
    }
    Some(confirmed)
}

fn pes_header_complete(data: &[u8]) -> bool {
    let Some(&header_data_len) = data.get(8) else {
        return false;
    };
    let optional_header = data.starts_with(&[0, 0, 1]) && data[6] & 0xC0 == 0x80;
    !optional_header || data.len() >= 9 + usize::from(header_data_len)
}

/// Parse a PES packet header at the start of `payload`, returning the PTS and
/// DTS (each if present) and the elementary-stream bytes after the header. A DTS
/// only rides a PES that also carries a PTS (`PTS_DTS_flags == '11'`). If the
/// start code or optional header is malformed, returns the whole payload with no
/// timestamps (so a best-effort stream still flows).
pub(crate) fn parse_pes_header(payload: &[u8]) -> (Option<u64>, Option<u64>, &[u8]) {
    // PES: 00 00 01, stream_id, PES_packet_length(2), then for media stream_ids
    // an optional header: flags(2) + PES_header_data_length(1) + that many bytes.
    if payload.len() < 9 || payload[0] != 0x00 || payload[1] != 0x00 || payload[2] != 0x01 {
        return (None, None, payload);
    }
    // byte 6 must have the '10' marker bits for an optional PES header.
    if payload[6] & 0xC0 != 0x80 {
        return (None, None, &payload[6..]);
    }
    let pts_dts_flags = (payload[7] >> 6) & 0x03;
    let header_data_len = payload[8] as usize;
    let es_start = 9 + header_data_len;
    if es_start > payload.len() {
        return (None, None, payload);
    }
    let pts = if pts_dts_flags & 0x02 != 0 && header_data_len >= 5 {
        Some(decode_timestamp(&payload[9..14]))
    } else {
        None
    };
    // A DTS follows the PTS (bytes 14..19) only when both flags are set. Malformed
    // (too short) keeps the PTS-only best-effort behavior.
    let dts = if pts_dts_flags == 0b11 && header_data_len >= 10 {
        Some(decode_timestamp(&payload[14..19]))
    } else {
        None
    };
    (pts, dts, &payload[es_start..])
}

// places 33-bit stamps on a timeline that keeps rising over their wrap
#[derive(Debug, Default)]
pub(crate) struct TimestampExtender {
    last_of_stream: Vec<(u16, u64)>,
    latest: Option<u64>,
}

impl TimestampExtender {
    // `clock_90khz` places the first stamp of all
    pub(crate) fn extend(
        &mut self,
        stream: u16,
        pts: Option<u64>,
        dts: Option<u64>,
        clock_90khz: Option<u64>,
    ) -> (Option<u64>, Option<u64>) {
        let slot = self
            .last_of_stream
            .iter()
            .position(|(known, _)| *known == stream);
        let reference = slot
            .map(|index| self.last_of_stream[index].1)
            .or(self.latest)
            .or(clock_90khz)
            // the wrap can be between the two stamps of the first packet
            .or(dts);
        let extend = |raw: u64| reference.map_or(raw, |reference| extend_timestamp(raw, reference));
        let pts = pts.map(extend);
        let dts = dts.map(extend);
        let Some(latest) = dts.or(pts) else {
            return (pts, dts);
        };
        self.latest = Some(latest);
        match slot {
            Some(index) => self.last_of_stream[index].1 = latest,
            None => self.last_of_stream.push((stream, latest)),
        }
        (pts, dts)
    }
}

pub(crate) fn extend_timestamp(raw: u64, reference: u64) -> u64 {
    let cycle_start = reference - reference % PES_TIMESTAMP_CYCLE_90KHZ;
    let Some(same_cycle) = cycle_start.checked_add(raw) else {
        return raw;
    };
    let one_wrap_ahead = same_cycle.checked_add(PES_TIMESTAMP_CYCLE_90KHZ);
    let one_wrap_behind = same_cycle.checked_sub(PES_TIMESTAMP_CYCLE_90KHZ);
    [Some(same_cycle), one_wrap_ahead, one_wrap_behind]
        .into_iter()
        .flatten()
        .find(|candidate| candidate.abs_diff(reference) <= PES_TIMESTAMP_WRAP_TOLERANCE_90KHZ)
        .unwrap_or(raw)
}

/// Decode a 33-bit MPEG PTS/DTS from its 5-byte field (90 kHz units).
pub(crate) fn decode_timestamp(b: &[u8]) -> u64 {
    (((b[0] >> 1) & 0x07) as u64) << 30
        | (b[1] as u64) << 22
        | (((b[2] >> 1) & 0x7F) as u64) << 15
        | (b[3] as u64) << 7
        | ((b[4] >> 1) & 0x7F) as u64
}

/// Walk a PMT ES-info descriptor list for the Opus carriage (DVB/ETSI): an
/// `registration_descriptor` (tag 0x05) with format_identifier "Opus", plus a
/// DVB `extension_descriptor` (tag 0x7F) whose extension tag is 0x80 carrying the
/// `channel_config_code`. Returns the channel layout when the registration is
/// present (a missing extension defaults to stereo), else `None`. Every field is
/// bounds-checked so a malformed descriptor loop fails to `None`, never panics.
fn parse_opus_descriptors(mut desc: &[u8]) -> Option<crate::opusparse::OpusChannelConfig> {
    let mut is_opus = false;
    let mut config = Some(crate::opusparse::OpusChannelConfig::vorbis(2));
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        match tag {
            // registration_descriptor: format_identifier is the first 4 bytes.
            DESC_TAG_REGISTRATION if body.len() >= 4 && &body[..4] == OPUS_REGISTRATION_ID => {
                is_opus = true
            }
            // DVB extension_descriptor: ext tag 0x80 (provisional Opus) + code.
            DESC_TAG_EXTENSION if body.len() >= 2 && body[0] == DESC_EXT_TAG_OPUS => {
                config = opus_channel_config(body[1], &body[2..]);
            }
            _ => {}
        }
        desc = &desc[2 + len..];
    }
    if is_opus {
        config
    } else {
        None
    }
}

fn opus_channel_config(code: u8, extension: &[u8]) -> Option<crate::opusparse::OpusChannelConfig> {
    use crate::opusparse::OpusChannelConfig;
    // the channel_config_code forms gst's tsdemux reads, from ETSI TS 102 366 Annex I
    const DUAL_MONO_ONE_STREAM: u8 = 0x00;
    const DUAL_MONO_TWO_STREAMS: u8 = 0x80;
    const EXTENDED: u8 = 0x81;
    const MAPPING_FAMILY_UNDEFINED: u8 = 255;
    const STEREO: u8 = 2;
    let mut config = OpusChannelConfig::vorbis(STEREO);
    match code {
        DUAL_MONO_ONE_STREAM | DUAL_MONO_TWO_STREAMS => {
            config.mapping_family = MAPPING_FAMILY_UNDEFINED;
            (config.stream_count, config.coupled_count) = if code == DUAL_MONO_ONE_STREAM {
                (1, 1)
            } else {
                (2, 0)
            };
            config.mapping[..2].copy_from_slice(&[0, 1]);
        }
        1..=8 => config = OpusChannelConfig::vorbis(code),
        0x82..=0x88 => {
            config.channels = code & 0x0F;
            config.mapping_family = crate::opusparse::MAPPING_FAMILY_VORBIS;
            config.stream_count = config.channels;
            config.coupled_count = 0;
            for (slot, index) in config.mapping.iter_mut().zip(0..) {
                *slot = index;
            }
        }
        EXTENDED => {
            let (&channels, &mapping_family) = (extension.first()?, extension.get(1)?);
            if channels == 0 || usize::from(channels) > config.mapping.len() {
                return None;
            }
            if mapping_family == crate::opusparse::MAPPING_FAMILY_RTP && channels <= STEREO {
                return Some(OpusChannelConfig::vorbis(channels));
            }
            // each field is as wide as the bit length of its bound
            let bit_length = |bound: u32| u32::BITS - bound.leading_zeros();
            let mut br = crate::annexb::BitReader::new(&extension[2..]);
            let stream_count = br.read_bits(bit_length(u32::from(channels)))? + 1;
            let coupled_count = br.read_bits(bit_length(stream_count + 1))?;
            let entry_bits = bit_length(stream_count + coupled_count + 1);
            config.channels = channels;
            config.mapping_family = mapping_family;
            config.stream_count = u8::try_from(stream_count).ok()?;
            config.coupled_count = u8::try_from(coupled_count).ok()?;
            for slot in &mut config.mapping[..usize::from(channels)] {
                *slot = br.read_bits(entry_bits)? as u8;
            }
        }
        _ => return None,
    }
    Some(config)
}

fn is_dts(stream_type: u8, stream_descriptors: &[u8], program_descriptors: &[u8]) -> bool {
    let blu_ray = || has_registration(program_descriptors, &[BLU_RAY_REGISTRATION_ID]);
    let marked = || {
        DTS_REGISTRATION_IDS
            .iter()
            .any(|id| has_codec_descriptor(stream_descriptors, DESC_TAG_DTS, id))
    };
    match stream_type {
        STREAM_TYPE_DTS => true,
        // 0x82 is SCTE 27 subtitles in a registered cable program, ffmpeg registers nothing with its DTS
        STREAM_TYPE_BLU_RAY_DTS => {
            let registered = [program_descriptors, stream_descriptors]
                .into_iter()
                .any(|descriptors| registrations(descriptors).next().is_some());
            blu_ray() || marked() || !registered
        }
        // outside Blu-ray 0x86 is SCTE 35
        STREAM_TYPE_BLU_RAY_DTS_HD | STREAM_TYPE_BLU_RAY_DTS_HD_MASTER => blu_ray(),
        STREAM_TYPE_PRIVATE_PES => marked(),
        _ => false,
    }
}

/// Whether a PMT ES-info descriptor list carries a DVB AC-3, E-AC-3 or DTS descriptor
/// (`dvb_tag`) or a registration descriptor (tag 0x05) naming `registration`.
/// Every field is bounds-checked so a malformed loop returns `false`, never
/// panics.
fn has_codec_descriptor(mut desc: &[u8], dvb_tag: u8, registration: &[u8; 4]) -> bool {
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let Some(body) = desc.get(2..2 + len) else {
            return false;
        };
        match tag {
            tag if tag == dvb_tag => return true,
            DESC_TAG_REGISTRATION if body.len() >= 4 && &body[..4] == registration => return true,
            _ => {}
        }
        desc = &desc[2 + len..];
    }
    false
}

fn dolby_vision_descriptor(mut desc: &[u8]) -> Option<&[u8]> {
    while let [tag, len, rest @ ..] = desc {
        let (body, following) = rest.split_at_checked(usize::from(*len))?;
        if *tag == DESC_TAG_DOLBY_VISION {
            return Some(body);
        }
        desc = following;
    }
    None
}

const DOLBY_VISION_BASE_LAYER_FLAG: u8 = 1;
// the Dolby Vision profiles whose enhancement layer can be in a stream of its own
pub(crate) const DUAL_LAYER_SDR_PROFILE: u8 = 4;
pub(crate) const DUAL_LAYER_BLU_RAY_PROFILE: u8 = 7;
pub(crate) const DUAL_LAYER_PROFILES: [u8; 2] =
    [DUAL_LAYER_SDR_PROFILE, DUAL_LAYER_BLU_RAY_PROFILE];

// Dolby puts H.265 with no backward-compatible base layer in a private PES, so other decoders skip it
fn carries_dolby_vision_hevc(desc: &[u8]) -> bool {
    const HEVC_PROFILES: core::ops::RangeInclusive<u8> = 4..=8;
    let Some([_, _, profile_and_level, level_and_flags, ..]) = dolby_vision_descriptor(desc) else {
        return false;
    };
    has_registration(desc, &[DOLBY_VISION_REGISTRATION_ID])
        && level_and_flags & DOLBY_VISION_BASE_LAYER_FLAG != 0
        && HEVC_PROFILES.contains(&(profile_and_level >> 1))
}

fn dolby_vision_base_pid(desc: &[u8]) -> Option<u16> {
    let [_, _, profile_and_level, level_and_flags, pid_high, pid_low, ..] =
        dolby_vision_descriptor(desc)?
    else {
        return None;
    };
    let is_dual_layer = DUAL_LAYER_PROFILES.contains(&(profile_and_level >> 1));
    let has_base_layer = level_and_flags & DOLBY_VISION_BASE_LAYER_FLAG != 0;
    (is_dual_layer && !has_base_layer).then(|| u16::from_be_bytes([*pid_high, *pid_low]) >> 3)
}

fn has_ac4_descriptor(mut desc: &[u8]) -> bool {
    if has_registration(desc, &[AC4_REGISTRATION_ID]) {
        return true;
    }
    while let [tag, len, rest @ ..] = desc {
        let Some((body, following)) = rest.split_at_checked(usize::from(*len)) else {
            return false;
        };
        if *tag == DESC_TAG_EXTENSION && body.first() == Some(&DESC_EXT_TAG_AC4) {
            return true;
        }
        desc = following;
    }
    false
}

// the metadata_format of a metadata_descriptor: its identifier when the code is 0xFF, else the code
fn declared_metadata_format(mut desc: &[u8]) -> Option<&[u8]> {
    const IDENTIFIER_FOLLOWS_APPLICATION_FORMAT: u16 = 0xFFFF;
    const IDENTIFIER_FOLLOWS_FORMAT: u8 = 0xFF;
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        if tag == DESC_TAG_METADATA {
            let application_format = body.get(..2)?;
            let format_at = match u16::from_be_bytes([application_format[0], application_format[1]])
            {
                IDENTIFIER_FOLLOWS_APPLICATION_FORMAT => 6,
                _ => 2,
            };
            return match body.get(format_at) {
                // a truncated identifier names no format, so it reads as neither KLV nor ID3
                Some(&IDENTIFIER_FOLLOWS_FORMAT) => {
                    Some(body.get(format_at + 1..format_at + 5).unwrap_or_default())
                }
                Some(_) => body.get(format_at..format_at + 1),
                None => None,
            };
        }
        desc = &desc[2 + len..];
    }
    None
}

// whether a PMT ES-info descriptor loop has a registration_descriptor (tag 0x05) naming one of `ids`
fn parse_jxs_video_descriptor(mut desc: &[u8]) -> Option<JxsVideoDescriptor> {
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        if let Some(parsed) = JxsVideoDescriptor::is_extension_tag(tag)
            .then(|| JxsVideoDescriptor::parse(body))
            .flatten()
        {
            return Some(parsed);
        }
        desc = &desc[2 + len..];
    }
    None
}

fn has_registration(desc: &[u8], ids: &[&[u8; 4]]) -> bool {
    registrations(desc).any(|body| ids.iter().any(|id| body.starts_with(*id)))
}

// the body of each registration_descriptor, up to the first descriptor longer than the list
fn registrations(mut desc: &[u8]) -> impl Iterator<Item = &[u8]> {
    core::iter::from_fn(move || {
        while let [tag, len, rest @ ..] = desc {
            let (body, following) = rest.split_at_checked(usize::from(*len))?;
            desc = following;
            if *tag == DESC_TAG_REGISTRATION {
                return Some(body);
            }
        }
        None
    })
}

/// The name and short description of an EIT event's DVB `short_event_descriptor`
/// (tag 0x4D): a 3-letter language code, then the length-prefixed
/// `event_name_char` and `text_char`. `None` when the loop names no such
/// descriptor or a field runs past it; a field this parser will not decode comes
/// back empty rather than garbled (see [`dvb_text`]). Bounds-checked throughout.
fn parse_short_event_descriptor(mut desc: &[u8]) -> Option<(String, String)> {
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        if tag == DESC_TAG_SHORT_EVENT {
            let name_len = *body.get(3)? as usize;
            let name = body.get(4..4 + name_len)?;
            let text_len = *body.get(4 + name_len)? as usize;
            let text = body.get(5 + name_len..5 + name_len + text_len)?;
            return Some((
                dvb_text(name).unwrap_or_default(),
                dvb_text(text).unwrap_or_default(),
            ));
        }
        desc = &desc[2 + len..];
    }
    None
}

/// The first entry of a PMT ES-info DVB `subtitling_descriptor` (tag 0x59), the
/// marker for DVB subtitles on a private (0x06) stream: 8 bytes per subtitle
/// stream, a 3-letter language code, a subtitling_type, then the composition and
/// ancillary page ids. Only the first entry is kept, since one decoder composes
/// one page. Every field is bounds-checked so a malformed loop returns `None`,
/// never panics.
fn parse_subtitling_descriptor(mut desc: &[u8]) -> Option<(u8, u16, u16)> {
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        if tag == DESC_TAG_SUBTITLING && body.len() >= 8 {
            return Some((
                body[3],
                u16::from_be_bytes([body[4], body[5]]),
                u16::from_be_bytes([body[6], body[7]]),
            ));
        }
        desc = &desc[2 + len..];
    }
    None
}

/// The teletext service a PMT ES-info DVB `teletext_descriptor` (tag 0x56, or the
/// identical `VBI_teletext_descriptor` 0x46) names, the marker for EBU teletext on
/// a private (0x06) stream: 5 bytes per service, a 3-letter language code then a
/// packed teletext_type / magazine byte and the BCD page number. A descriptor
/// listing several services yields its first subtitle page, else its first entry,
/// since one decoder composes one page. Every field is bounds-checked so a
/// malformed loop returns `None`, never panics.
fn parse_teletext_descriptor(mut desc: &[u8]) -> Option<TeletextService> {
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        if tag == DESC_TAG_TELETEXT || tag == DESC_TAG_VBI_TELETEXT {
            let mut first = None;
            for entry in body.as_chunks::<5>().0 {
                let service = TeletextService {
                    language: [entry[0], entry[1], entry[2]],
                    teletext_type: entry[3] >> 3,
                    magazine: entry[3] & 0x07,
                    page: entry[4],
                };
                if service.is_subtitle() {
                    return Some(service);
                }
                first.get_or_insert(service);
            }
            if let Some(service) = first {
                return Some(service);
            }
        }
        desc = &desc[2 + len..];
    }
    None
}

/// The first language of a PMT ES-info `ISO_639_language_descriptor` (tag 0x0A):
/// 4 bytes per language, a 3-letter code then an audio_type byte. Only the first
/// is kept, since a [`g2g_core::Tag::Language`] holds one. `None` when the
/// descriptor is absent, truncated, or its code is not three ASCII letters. Every
/// field is bounds-checked so a malformed loop returns `None`, never panics.
fn parse_iso639_language(mut desc: &[u8]) -> Option<[u8; 3]> {
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        if tag == DESC_TAG_ISO639 && body.len() >= 3 {
            let code = [body[0], body[1], body[2]];
            if code.iter().all(u8::is_ascii_alphabetic) {
                return Some(code);
            }
        }
        desc = &desc[2 + len..];
    }
    None
}

/// The service text of an SDT service entry's descriptor loop: the DVB
/// `service_descriptor` (tag 0x48), a service_type byte then two length-prefixed
/// DVB text fields, provider first. `None` when the loop names no service
/// descriptor or a field runs past it; a field this parser will not decode comes
/// back empty rather than garbled (see [`dvb_text`]). Bounds-checked throughout.
fn parse_service_descriptor(mut desc: &[u8]) -> Option<ServiceInfo> {
    while desc.len() >= 2 {
        let tag = desc[0];
        let len = desc[1] as usize;
        let body = desc.get(2..2 + len)?;
        if tag == DESC_TAG_SERVICE {
            let provider_len = *body.get(1)? as usize;
            let provider = body.get(2..2 + provider_len)?;
            let name_len = *body.get(2 + provider_len)? as usize;
            let name = body.get(3 + provider_len..3 + provider_len + name_len)?;
            return Some(ServiceInfo {
                name: dvb_text(name).unwrap_or_default(),
                provider: dvb_text(provider).unwrap_or_default(),
            });
        }
        desc = &desc[2 + len..];
    }
    None
}

/// The character-table selection byte selecting UTF-8 for the rest of a DVB text
/// field (ETSI EN 300 468 table A.3).
const DVB_CHAR_TABLE_UTF8: u8 = 0x15;

/// Decode one DVB text field (ETSI EN 300 468 annex A). A field opening with the
/// UTF-8 selection byte is decoded as UTF-8, and one opening with any other
/// character-table selection byte (0x01..=0x1F) is rejected with `None`: those
/// tables are non-Latin single- or multi-byte, and reporting no name beats
/// reporting a mis-decoded one. The default table (ISO 6937) is read as Latin-1,
/// which agrees for the ASCII real service and event names use and leaves its
/// accent escapes uncomposed; control codes inside the text are dropped.
fn dvb_text(raw: &[u8]) -> Option<String> {
    if raw.first() == Some(&DVB_CHAR_TABLE_UTF8) {
        let text = core::str::from_utf8(raw.get(1..)?).ok()?;
        return Some(text.chars().filter(|c| !is_dvb_control(*c)).collect());
    }
    if raw.first().is_some_and(|&b| b < 0x20) {
        return None;
    }
    Some(
        raw.iter()
            .map(|&b| b as char)
            .filter(|c| !is_dvb_control(*c))
            .collect(),
    )
}

/// Whether a character is one of the DVB text control codes: C0 (below 0x20) or
/// C1 (0x80..=0x9F), both of which select formatting rather than carrying text.
fn is_dvb_control(c: char) -> bool {
    let code = c as u32;
    code < 0x20 || (0x80..=0x9F).contains(&code)
}

/// Unwrap the ISO 13818-1 metadata access-unit cells of one metadata-in-PES
/// (0x15) payload, returning the concatenated cell payloads, or `None` to say
/// "forward the payload unchanged". A cell is a 5-byte header
/// (metadata_service_id, sequence_number, flags, then a big-endian 16-bit
/// AU_cell_data_length) followed by that many bytes.
///
/// The unwrap is validation-gated because the flags-field semantics (which bits
/// mark a cell that starts / ends an AU) are unverified here: a payload that
/// already starts with a KLV key is forwarded raw (ffmpeg-authored streams look
/// like this), and a cell walk is only believed when the cells tile the payload
/// and every cell payload starts with a KLV key. A last cell declared past the
/// payload end is cut at the end, as gst's tsdemux does. Anything else forwards
/// raw, so a wrong guess cannot corrupt the output. Every length is
/// bounds-checked against the (attacker-controlled) payload before slicing.
pub(crate) fn unwrap_metadata_au_cells(payload: &[u8]) -> Option<Vec<u8>> {
    if payload.starts_with(&KLV_UL_PREFIX) {
        return None;
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < payload.len() {
        let header = payload.get(pos..pos.checked_add(5)?)?;
        let len = ((header[3] as usize) << 8) | header[4] as usize;
        let start = pos.checked_add(5)?;
        let end = start.checked_add(len)?.min(payload.len());
        let cell = &payload[start..end];
        if !cell.starts_with(&KLV_UL_PREFIX) {
            return None;
        }
        out.extend_from_slice(cell);
        pos = end;
    }
    (!out.is_empty()).then_some(out)
}

/// Unwrap the Opus-in-MPEG-TS control-header access units in one PES payload into
/// the raw Opus packets (Opus-in-TS spec / ETSI TS 103 420): each is prefixed by
/// an 11-bit `0x3FF` sync (`hdr & 0xFFE0 == 0x7FE0`), a flags byte
/// (start_trim / end_trim / control_extension), a variable-length `au_size` (a run
/// of `0xFF` plus a final byte), then optional 2-byte trim fields and a
/// control-extension blob, and finally `au_size` bytes of Opus packet. The trim
/// values are read past but not applied (the no-`OpusHead` path decodes untrimmed,
/// RTP-like). Walking stops at the first malformed / truncated header, so a partial
/// tail is dropped rather than over-read; `au_size` is bounds-checked against the
/// payload before slicing.
pub(crate) fn opus_ts_packets(buf: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 2 <= buf.len() {
        let hdr = ((buf[pos] as u16) << 8) | buf[pos + 1] as u16;
        if hdr & 0xFFE0 != 0x7FE0 {
            break; // not a control-header prefix
        }
        let flags = buf[pos + 1];
        let start_trim = (flags >> 4) & 1 == 1;
        let end_trim = (flags >> 3) & 1 == 1;
        let control_ext = (flags >> 2) & 1 == 1;
        let mut i = pos + 2;
        // au_size: sum of a 0xFF run then the final (< 0xFF) byte.
        let mut au_size: usize = 0;
        loop {
            let Some(&b) = buf.get(i) else { return out };
            i += 1;
            au_size = au_size.saturating_add(b as usize);
            if b != 0xFF {
                break;
            }
        }
        if start_trim {
            i = i.saturating_add(2);
        }
        if end_trim {
            i = i.saturating_add(2);
        }
        if control_ext {
            let Some(&ext_len) = buf.get(i) else {
                return out;
            };
            i = i.saturating_add(1).saturating_add(ext_len as usize);
        }
        match i.checked_add(au_size) {
            Some(end) if au_size > 0 && end <= buf.len() => {
                out.push(&buf[i..end]);
                pos = end;
            }
            _ => break, // truncated / overrun / empty au: drop the tail
        }
    }
    out
}

/// Wrap one Opus packet in the Opus-in-TS control header [`opus_ts_packets`]
/// strips: the `0x7FE0` sync with no trim or extension flags, then `au_size` as a
/// run of `0xFF` bytes plus a final byte under `0xFF`.
fn opus_ts_access_unit(au: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(au.len() + 2 + au.len() / 0xFF + 1);
    out.extend_from_slice(&[0x7F, 0xE0]);
    let mut size = au.len();
    while size >= 0xFF {
        out.push(0xFF);
        size -= 0xFF;
    }
    out.push(size as u8);
    out.extend_from_slice(au);
    out
}

// --- Muxing (M114): the inverse of the demuxer above. ---

/// Base PID layout for the mux: program `p`'s PMT rides `MUX_PMT_PID + p`, and
/// elementary stream `i` (global index) rides `MUX_ES_PID + i`. (The demuxer
/// discovers these from the tables, so any values pair.)
pub const MUX_PMT_PID: u16 = 0x1000;
pub const MUX_ES_PID: u16 = 0x0100;

// below 0x0010 is the PAT, CAT and other PSI, 0x1FFF is the null packet
pub const MUX_PID_RANGE: core::ops::RangeInclusive<u16> = 0x0010..=0x1FFE;
const PID_NULL: u16 = 0x1FFF;
const NULL_PAYLOAD_BYTE: u8 = 0xFF;
const AF_STUFFING_BYTE: u8 = 0xFF;

pub(crate) const VBR_DECODER_DELAY_90KHZ: u64 = 9_000;
// ffmpeg's default mux delay
const CBR_DECODER_DELAY_90KHZ: u64 = 63_000;

pub const DEFAULT_TABLE_INTERVAL_90KHZ: u64 = 9_000;
pub const DEFAULT_PCR_INTERVAL_90KHZ: u64 = 3_600;
pub const DEFAULT_TRANSPORT_STREAM_ID: u16 = 1;
pub const DEFAULT_ORIGINAL_NETWORK_ID: u16 = 1;
pub const MAX_TABLES_VERSION: u8 = 31;

pub const SYSTEM_CLOCK_TICKS_PER_90KHZ: u64 = 300;
pub(crate) const SYSTEM_CLOCK_HZ: u128 = 27_000_000;
const BITS_PER_BYTE: u128 = 8;
// the PCR value refers to the byte holding the last bit of its base
const PCR_BYTE_OFFSET: usize = 11;

const TS_HEADER_LEN: usize = 4;
const TS_PAYLOAD_MAX: usize = TS_PACKET_LEN - TS_HEADER_LEN;
// a packet whose adaptation field carries a PCR
const TS_PAYLOAD_MIN: usize = TS_PAYLOAD_MAX - AF_LENGTH_AND_FLAGS_LEN - PCR_FIELD_LEN;
const PUSI_FLAG: u8 = 0x40;
const AFC_PAYLOAD_ONLY: u8 = 0x10;
const AFC_ADAPTATION_ONLY: u8 = 0x20;
const AFC_ADAPTATION_AND_PAYLOAD: u8 = 0x30;
const AF_FLAG_RANDOM_ACCESS: u8 = 0x40;
const AF_FLAG_PCR: u8 = 0x10;
const AF_LENGTH_AND_FLAGS_LEN: usize = 2;
const PCR_FIELD_LEN: usize = 6;
// version_number shifts in above current_next_indicator
pub(crate) const PSI_CURRENT_NEXT_RESERVED: u8 = 0xC1;

/// One elementary stream in a [`TsMuxer`]: its PMT stream type, the TS PID it is
/// carried on, its PES `stream_id`, its running continuity counter, and the index
/// of the program whose PMT names it.
#[derive(Debug)]
struct MuxStream {
    stream_type: u8,
    pid: u16,
    stream_id: u8,
    es_cc: u8,
    program: usize,
    /// Running metadata AU cell sequence_number (metadata-in-PES streams only).
    meta_seq: u8,
    /// ES-info descriptor bytes for this stream's PMT entry (the 'KLVA'
    /// registration for asynchronous KLV, the metadata descriptor for
    /// synchronous KLV, an `ISO_639_language_descriptor` when
    /// [`TsMuxer::set_stream_language`] added one; empty otherwise).
    es_info: Vec<u8>,
    /// How many leading bytes of `es_info` are the private stream's identifying
    /// descriptor, so re-declaring the identity replaces exactly those and leaves
    /// any descriptor added separately (a language) in place.
    identity_len: usize,
    /// Set by [`TsMuxer::set_stream_subtitling`]: each access unit is a DVB
    /// display set, so it goes out wrapped in the PES data field EN 300 743
    /// carries it in rather than bare.
    dvb_subtitle: bool,
    // EN 300 472 forbids an adaptation field beside teletext payload
    teletext: bool,
    /// Set by [`TsMuxer::set_stream_opus`]: each access unit goes out behind the
    /// Opus-in-TS control header that [`opus_ts_packets`] strips.
    opus: bool,
    st2038: bool,
    id3: bool,
    overrun_warned: bool,
}

impl MuxStream {
    fn replace_identity(&mut self, descriptor: &[u8]) {
        self.es_info.drain(..self.identity_len);
        self.es_info.splice(0..0, descriptor.iter().copied());
        self.identity_len = descriptor.len();
    }
}

/// One program in a [`TsMuxer`]: its `program_number`, the PID its PMT rides on
/// with that PID's continuity counter, the stream its PCR rides (the PMT's
/// PCR_PID), and the 27 MHz value the last PCR carried.
#[derive(Debug)]
struct MuxProgram {
    number: u16,
    pmt_pid: u16,
    pmt_cc: u8,
    /// Global stream index carrying this program's PCR (its first stream).
    pcr_stream: usize,
    last_pcr_27mhz: Option<u64>,
    /// This program's own SDT service text, overriding the muxer-wide
    /// default set by [`TsMuxer::set_service`].
    service: Option<ServiceInfo>,
}

/// MPEG-TS multiplexer (multi-stream, multi-program):
/// wraps access units in PES packets and 188-byte TS packets, repeating the PAT
/// and PMTs on one cadence and the SDT on another. The inverse of [`TsDemuxer`];
/// the [`crate::tsmuxn::TsMux`] element wraps it. Each elementary stream (e.g.
/// H.264 video + AAC audio) rides its own PID, named by the PMT of the program it
/// belongs to.
///
/// Scope: one or more programs ([`with_programs`](Self::with_programs); the other
/// constructors put every stream in program 1). The PAT names every program, each
/// with its own PMT, and a PCR rides each program's first stream's PID (that PMT's
/// PCR_PID) on the [`pcr_interval_90khz`] cadence, in the PES's first packet when
/// the access unit is on that stream and in a PCR-only packet ahead of it
/// otherwise. Every written PTS / DTS is the input value plus
/// [`decoder_delay_90khz`](Self::decoder_delay_90khz). In variable-bitrate mode
/// (the default) the PCR is the input clock. With [`set_bitrate`](Self::set_bitrate)
/// the multiplex is constant-bitrate: the PCR comes from the byte position, and
/// null packets pad the gaps. The caller is expected to interleave access units in
/// timestamp order, which [`crate::tsmuxn::TsMux`] does. The PSI carries a real
/// MPEG-2 CRC-32, so the output is a valid TS.
///
/// [`pcr_interval_90khz`]: Self::set_pcr_interval_90khz
#[derive(Debug)]
pub struct TsMuxer {
    streams: Vec<MuxStream>,
    programs: Vec<MuxProgram>,
    pat_cc: u8,
    /// Continuity counter of the SDT PID, used only with a service set.
    sdt_cc: u8,
    /// The service text the SDT announces for every program that does not name
    /// its own. With this and every program's own service `None`, no SDT
    /// is written at all.
    default_service: Option<ServiceInfo>,
    tables_written: bool,
    /// PAT/PMT re-emission cadence in 90 kHz ticks (`0` = emit once up front,
    /// default 9000). The table pair is re-emitted before the first access unit
    /// at least this far past the last emission, so a decoder that joins
    /// mid-stream (a tuned-in multicast, an HLS/DASH segment boundary) finds the
    /// PSI without waiting for the start of the stream.
    table_interval_90khz: u64,
    si_interval_90khz: u64,
    last_tables_27mhz: Option<u64>,
    last_si_27mhz: Option<u64>,
    /// PCR insertion cadence in 90 kHz ticks (default 3600, matching GStreamer
    /// mpegtsmux). A program's PCR is due when the mux clock is at least this far
    /// past its last PCR (and always before its first access unit).
    pcr_interval_90khz: u64,
    // 0 is variable bitrate
    bitrate: u64,
    byte_clock_start_27mhz: Option<u64>,
    bytes_written: u64,
    transport_stream_id: u16,
    original_network_id: u16,
    tables_version: u8,
    // the first program's SCTE-35 PID and its continuity counter, `None` without one
    splice: Option<(u16, u8)>,
    splice_null_interval_90khz: u64,
    last_splice_27mhz: Option<u64>,
    // the PSIP tables replace the SDT, `None` for a stream that is not ATSC
    psip: Option<Psip>,
}

#[derive(Debug)]
struct Psip {
    settings: AtscSettings,
    // the time of day at the first tables, and the mux clock there
    start_unix_seconds: Option<u64>,
    start_27mhz: Option<u64>,
    continuity_counter: u8,
}

impl TsMuxer {
    /// A single-stream muxer for `stream_type` (e.g. [`STREAM_TYPE_H264`]).
    pub fn new(stream_type: u8) -> Self {
        Self::with_streams(&[stream_type])
    }

    /// A multi-stream muxer: one elementary stream per entry of `stream_types`,
    /// in input order, all in one program numbered 1. Stream `i` is carried on PID
    /// `MUX_ES_PID + i`; the PES `stream_id` is assigned per media kind (video
    /// `0xE0..`, audio `0xC0..`), distinct within each kind so several video or
    /// audio streams stay addressable. [`push_au_on`](Self::push_au_on) selects the
    /// stream by index.
    pub fn with_streams(stream_types: &[u8]) -> Self {
        let one_program: Vec<(u16, u8)> = stream_types.iter().map(|&t| (1, t)).collect();
        Self::with_programs(&one_program)
    }

    /// A multi-program muxer: entry `i` of `streams` is
    /// `(program_number, stream_type)` for elementary stream `i`. Streams keep
    /// their global index ([`push_au_on`](Self::push_au_on) still selects by it)
    /// and their PID `MUX_ES_PID + i`, so several programs can share the numbering.
    /// Programs enter the PAT in first-appearance order of their numbers; program
    /// `p` gets its own PMT on PID `MUX_PMT_PID + p`, naming only its own streams,
    /// with its first stream as PCR_PID. PES `stream_id`s restart per program.
    pub fn with_programs(streams: &[(u16, u8)]) -> Self {
        let mut programs: Vec<MuxProgram> = Vec::new();
        // per-program (video, audio) stream_id counters, indexed like `programs`.
        let mut ids: Vec<(u8, u8)> = Vec::new();
        let mut mux_streams = Vec::with_capacity(streams.len());
        for (i, &(number, stream_type)) in streams.iter().enumerate() {
            let program = match programs.iter().position(|p| p.number == number) {
                Some(p) => p,
                None => {
                    programs.push(MuxProgram {
                        number,
                        pmt_pid: MUX_PMT_PID + programs.len() as u16,
                        pmt_cc: 0,
                        pcr_stream: i,
                        last_pcr_27mhz: None,
                        service: None,
                    });
                    ids.push((0, 0));
                    programs.len() - 1
                }
            };
            let (video_n, audio_n) = &mut ids[program];
            // The mux's only private-PES (0x06) use is asynchronous KLV metadata
            // (MISB ST 1402): it rides private_stream_1 (0xBD) and its PMT entry
            // carries the 'KLVA' registration descriptor the demux side keys on.
            // Synchronous KLV rides metadata-in-PES (0x15) with the 13818-1
            // metadata stream_id (0xFC) and a metadata_descriptor instead.
            // ATSC A/52 puts AC-3 and E-AC-3 on private_stream_1 too, as ffmpeg writes it, and DTS.
            let stream_id = if matches!(
                stream_type,
                STREAM_TYPE_PRIVATE_PES | STREAM_TYPE_AC3 | STREAM_TYPE_EAC3 | STREAM_TYPE_DTS
            ) {
                0xBD
            } else if stream_type == STREAM_TYPE_METADATA_PES {
                0xFC
            } else if matches!(
                stream_type,
                STREAM_TYPE_AAC | STREAM_TYPE_MPEG1_AUDIO | STREAM_TYPE_MPEG2_AUDIO
            ) {
                let id = 0xC0 + *audio_n;
                *audio_n += 1;
                id
            } else {
                let id = VIDEO_STREAM_IDS.start() + *video_n;
                *video_n += 1;
                id
            };
            let es_info: &[u8] = match stream_type {
                STREAM_TYPE_PRIVATE_PES => KLVA_REGISTRATION,
                STREAM_TYPE_METADATA_PES => KLV_METADATA_DESCRIPTOR,
                STREAM_TYPE_AC3 => AC3_REGISTRATION,
                STREAM_TYPE_EAC3 => EAC3_REGISTRATION,
                _ => &[],
            };
            mux_streams.push(MuxStream {
                stream_type,
                pid: MUX_ES_PID + i as u16,
                stream_id,
                es_cc: 0,
                program,
                meta_seq: 0,
                es_info: es_info.to_vec(),
                identity_len: es_info.len(),
                dvb_subtitle: false,
                teletext: false,
                opus: false,
                st2038: false,
                id3: false,
                overrun_warned: false,
            });
        }
        Self {
            streams: mux_streams,
            programs,
            pat_cc: 0,
            sdt_cc: 0,
            default_service: None,
            tables_written: false,
            table_interval_90khz: DEFAULT_TABLE_INTERVAL_90KHZ,
            si_interval_90khz: DEFAULT_TABLE_INTERVAL_90KHZ,
            last_tables_27mhz: None,
            last_si_27mhz: None,
            pcr_interval_90khz: DEFAULT_PCR_INTERVAL_90KHZ,
            bitrate: 0,
            byte_clock_start_27mhz: None,
            bytes_written: 0,
            transport_stream_id: DEFAULT_TRANSPORT_STREAM_ID,
            original_network_id: DEFAULT_ORIGINAL_NETWORK_ID,
            tables_version: 0,
            splice: None,
            splice_null_interval_90khz: 0,
            last_splice_27mhz: None,
            psip: None,
        }
    }

    /// Name the service the SDT announces: the `service_name` and
    /// `service_provider_name` of a DVB `service_descriptor`. With this set the mux
    /// writes an SDT (PID 0x11, `table_id` 0x42) alongside the PAT/PMT, on the same
    /// cadence, so a reader (ffprobe, [`TsDemuxer::service`]) reports the program's
    /// text. This text names every program that has no service of its own
    /// ([`set_program_service`](Self::set_program_service)), whichever order the two
    /// are called in. A field longer than the single-byte DVB length allows is
    /// truncated at a char boundary. Call before the first access unit, since that
    /// is when the tables go out.
    pub fn set_service(&mut self, name: &str, provider: &str) {
        self.default_service = Some(ServiceInfo {
            name: String::from(name),
            provider: String::from(provider),
        });
    }

    /// Name one program's service, overriding
    /// [`set_service`](Self::set_service) for it: a multi-program multiplex gets
    /// one SDT entry per program, each with its own name / provider. `false` when
    /// no program carries `program_number` (nothing was recorded), so a caller
    /// never sets a service the SDT then omits.
    pub fn set_program_service(&mut self, program_number: u16, name: &str, provider: &str) -> bool {
        let Some(program) = self
            .programs
            .iter_mut()
            .find(|p| p.number == program_number)
        else {
            return false;
        };
        program.service = Some(ServiceInfo {
            name: String::from(name),
            provider: String::from(provider),
        });
        true
    }

    /// The service text of program `index` (into `programs`): its own, else the
    /// muxer-wide default.
    fn program_service(&self, index: usize) -> Option<&ServiceInfo> {
        self.programs[index]
            .service
            .as_ref()
            .or(self.default_service.as_ref())
    }

    /// Declare elementary stream `index`'s language in its PMT entry, as an
    /// `ISO_639_language_descriptor` (what ffmpeg writes for
    /// `-metadata:s:0 language=deu`). A code that is not three ASCII letters is
    /// ignored, since the descriptor's field is exactly three bytes, as is an
    /// out-of-range index. Call before the first access unit (the PMT goes out then).
    pub fn set_stream_language(&mut self, index: usize, code: &str) {
        let c = code.as_bytes();
        if c.len() != 3 || !c.iter().all(u8::is_ascii_alphabetic) {
            return;
        }
        if let Some(s) = self.streams.get_mut(index) {
            let mut at = 0;
            while let Some(&[tag, len]) = s.es_info.get(at..at + 2) {
                let end = at + 2 + usize::from(len);
                if tag == DESC_TAG_ISO639 {
                    s.es_info.drain(at..end);
                } else {
                    at = end;
                }
            }
            // audio_type 0 = undefined, what ffmpeg writes.
            s.es_info
                .extend_from_slice(&[DESC_TAG_ISO639, 4, c[0], c[1], c[2], 0x00]);
        }
    }

    /// Declare elementary stream `index` as EBU teletext in its PMT entry, as a
    /// DVB `teletext_descriptor` naming one service. Without this the
    /// stream is asynchronous KLV, the muxer's default reading of a private PES,
    /// which no receiver routes to a teletext decoder. An out-of-range index or a
    /// stream that is not a private PES is ignored. Call before the first access
    /// unit (the PMT goes out then).
    pub fn set_stream_teletext(&mut self, index: usize, service: TeletextService) {
        if let Some(s) = self
            .streams
            .get_mut(index)
            .filter(|s| s.stream_type == STREAM_TYPE_PRIVATE_PES)
        {
            s.teletext = true;
        }
        self.set_private_identity(
            index,
            &[
                DESC_TAG_TELETEXT,
                5,
                service.language[0],
                service.language[1],
                service.language[2],
                (service.teletext_type << 3) | (service.magazine & 0x07),
                service.page,
            ],
        );
    }

    /// Declare elementary stream `index` as DVB subtitles in its PMT entry, as a
    /// `subtitling_descriptor` naming one subtitle stream: the language,
    /// the `subtitling_type`, and the composition / ancillary page ids a decoder
    /// follows. This is also what marks the stream's access units as display
    /// sets, so each goes out in the PES data field EN 300 743 wraps them in.
    /// Without it the stream is asynchronous KLV, the muxer's default reading of
    /// a private PES. An out-of-range index or a stream that is not a private PES
    /// is ignored, as is a language code that is not three ASCII letters (the
    /// descriptor's field is exactly three bytes). Call before the first access
    /// unit (the PMT goes out then).
    pub fn set_stream_subtitling(
        &mut self,
        index: usize,
        language: &str,
        subtitling_type: u8,
        ids: crate::dvbsub::PageIds,
    ) {
        let l = language.as_bytes();
        if l.len() != 3 || !l.iter().all(u8::is_ascii_alphabetic) {
            return;
        }
        let c = ids.composition.to_be_bytes();
        let a = ids.ancillary.to_be_bytes();
        self.set_private_identity(
            index,
            &[
                DESC_TAG_SUBTITLING,
                8,
                l[0],
                l[1],
                l[2],
                subtitling_type,
                c[0],
                c[1],
                a[0],
                a[1],
            ],
        );
        if let Some(s) = self
            .streams
            .get_mut(index)
            .filter(|s| s.stream_type == STREAM_TYPE_PRIVATE_PES)
        {
            s.dvb_subtitle = true;
        }
    }

    /// Declare elementary stream `index` as AV1 video in its PMT entry,
    /// as the AOM carriage's `registration_descriptor`, with the format_identifier
    /// a live receiver reads (see `AV1_REGISTRATION_ID_GSTREAMER`). Without this
    /// the stream is asynchronous KLV, the muxer's default reading of a private
    /// PES. An out-of-range index or a stream that is not a private PES is
    /// ignored. Call before the first access unit (the PMT goes out then).
    pub fn set_stream_av1(&mut self, index: usize) {
        let mut descriptor = Vec::from([
            DESC_TAG_REGISTRATION,
            AV1_REGISTRATION_ID_GSTREAMER.len() as u8,
        ]);
        descriptor.extend_from_slice(AV1_REGISTRATION_ID_GSTREAMER);
        self.set_private_identity(index, &descriptor);
    }

    #[cfg(feature = "std")]
    pub(crate) fn set_stream_dolby_vision(
        &mut self,
        index: usize,
        config: &crate::dolbyvision::DolbyVisionConfig,
        // the stream with the base layer, for an enhancement layer in a stream of its own
        base: Option<usize>,
    ) {
        let base_pid = base.map(|base| self.streams[base].pid);
        let stream = &mut self.streams[index];
        let mut descriptors = Vec::new();
        if stream.stream_type == STREAM_TYPE_PRIVATE_PES {
            descriptors.extend(registration_descriptor(AV1_REGISTRATION_ID_GSTREAMER));
        } else if base.is_some() || !config.has_compatible_base_layer() {
            stream.stream_type = STREAM_TYPE_PRIVATE_PES;
        }
        if stream.stream_type == STREAM_TYPE_PRIVATE_PES {
            descriptors.extend(registration_descriptor(DOLBY_VISION_REGISTRATION_ID));
        }
        let fields = config.stream_descriptor_fields(base_pid);
        descriptors.extend([DESC_TAG_DOLBY_VISION, fields.len() as u8]);
        descriptors.extend(fields);
        stream.replace_identity(&descriptors);
    }

    // gst reads the DVB AC-4_descriptor, ffmpeg and GPAC the registration
    pub fn set_stream_ac4(&mut self, index: usize) {
        let mut descriptors = Vec::from(registration_descriptor(AC4_REGISTRATION_ID));
        // neither the ac4_config nor the TOC is repeated in the descriptor
        let flags = 0;
        descriptors.extend_from_slice(&[DESC_TAG_EXTENSION, 2, DESC_EXT_TAG_AC4, flags]);
        self.set_private_identity(index, &descriptors);
    }

    /// Declare elementary stream `index` as Opus audio in its PMT entry: the
    /// 'Opus' `registration_descriptor` plus the DVB `extension_descriptor`
    /// carrying the channel count, the pair `parse_opus_descriptors` reads and
    /// ffmpeg writes. Every access unit then goes out behind the control header
    /// `opus_ts_packets` strips. An out-of-range index or a stream that is not
    /// a private PES is ignored. Call before the first access unit.
    pub fn set_stream_opus(&mut self, index: usize, channels: u8) {
        let descriptor = [
            DESC_TAG_REGISTRATION,
            OPUS_REGISTRATION_ID.len() as u8,
            OPUS_REGISTRATION_ID[0],
            OPUS_REGISTRATION_ID[1],
            OPUS_REGISTRATION_ID[2],
            OPUS_REGISTRATION_ID[3],
            DESC_TAG_EXTENSION,
            2,
            DESC_EXT_TAG_OPUS,
            channels,
        ];
        self.set_private_identity(index, &descriptor);
        if let Some(s) = self.streams.get_mut(index) {
            s.opus = s.stream_type == STREAM_TYPE_PRIVATE_PES;
        }
    }

    // the PMT goes out with the first access unit, so this only takes effect before it
    pub fn set_stream_st2038(&mut self, index: usize) {
        let mut descriptor = Vec::from([DESC_TAG_REGISTRATION, VANC_REGISTRATION_ID.len() as u8]);
        descriptor.extend_from_slice(VANC_REGISTRATION_ID);
        self.set_private_identity(index, &descriptor);
        if let Some(s) = self.streams.get_mut(index) {
            s.st2038 = s.stream_type == STREAM_TYPE_PRIVATE_PES;
        }
    }

    // the PMT goes out with the first access unit, so this only takes effect before it
    pub fn set_stream_id3(&mut self, index: usize) {
        if let Some(s) = self
            .streams
            .get_mut(index)
            .filter(|s| s.stream_type == STREAM_TYPE_METADATA_PES)
        {
            // gst's mpegtsmux carries ID3 on private_stream_1, as Apple's timed metadata spec does
            s.stream_id = 0xBD;
            s.replace_identity(&ID3_ES_INFO);
            s.id3 = true;
        }
    }

    // the PMT goes out with the first access unit, so this only takes effect before it
    pub fn set_stream_latm(&mut self, index: usize) {
        if let Some(s) = self
            .streams
            .get_mut(index)
            .filter(|s| s.stream_type == STREAM_TYPE_AAC)
        {
            s.stream_type = STREAM_TYPE_AAC_LATM;
        }
    }

    // the PMT goes out with the first access unit, so this only takes effect before it
    pub fn set_stream_sample_aes(
        &mut self,
        index: usize,
        audio_setup_data: &[u8],
    ) -> Result<(), G2gError> {
        let stream = &mut self.streams[index];
        let carriage = SAMPLE_AES_CARRIAGES
            .iter()
            .find(|c| c.clear == stream.stream_type || c.encrypted == stream.stream_type)
            .ok_or(G2gError::CapsMismatch)?;
        let mut descriptors = Vec::from([
            DESC_TAG_PRIVATE_DATA_INDICATOR,
            carriage.private_data_indicator.len() as u8,
        ]);
        descriptors.extend_from_slice(&carriage.private_data_indicator);
        if let Some(audio_type) = carriage.audio_type {
            let setup_data_len =
                u8::try_from(audio_setup_data.len()).map_err(|_| G2gError::CapsMismatch)?;
            let registration_len = u8::try_from(
                AUDIO_SETUP_REGISTRATION_ID.len() + AUDIO_SETUP_HEADER_LEN + audio_setup_data.len(),
            )
            .map_err(|_| G2gError::CapsMismatch)?;
            descriptors.extend_from_slice(&[DESC_TAG_REGISTRATION, registration_len]);
            descriptors.extend_from_slice(AUDIO_SETUP_REGISTRATION_ID);
            descriptors.extend_from_slice(&audio_type);
            // Apple's spec has non-Apple encoders write priming 0
            let priming = [0, 0];
            descriptors.extend_from_slice(&priming);
            descriptors.extend_from_slice(&[AUDIO_SETUP_VERSION, setup_data_len]);
            descriptors.extend_from_slice(audio_setup_data);
        }
        stream.stream_type = carriage.encrypted;
        stream.replace_identity(&descriptors);
        Ok(())
    }

    /// Replace a private-PES stream's identifying descriptor. A bare 0x06 means
    /// nothing on its own, so this muxer writes the 'KLVA' registration by
    /// default; a stream that is teletext, DVB subtitles or AV1 instead says so
    /// with its own descriptor, which leads the ES-info loop. Descriptors added
    /// separately (a language) are kept whichever order the calls come in, and
    /// setting the identity twice replaces it rather than writing both.
    fn set_private_identity(&mut self, index: usize, descriptor: &[u8]) {
        if let Some(s) = self
            .streams
            .get_mut(index)
            .filter(|s| s.stream_type == STREAM_TYPE_PRIVATE_PES)
        {
            s.replace_identity(descriptor);
        }
    }

    // the PMT goes out with the first access unit, so this only takes effect before it
    pub fn set_stream_jpeg_xs(&mut self, index: usize, descriptor: &JxsVideoDescriptor) {
        if let Some(s) = self
            .streams
            .get_mut(index)
            .filter(|s| s.stream_type == STREAM_TYPE_JPEG_XS)
        {
            s.replace_identity(&descriptor.to_descriptor());
        }
    }

    /// Set the PAT/PMT re-emission cadence in 90 kHz ticks (`0` = once up front).
    /// See `table_interval_90khz`.
    pub fn set_table_interval_90khz(&mut self, ticks: u64) {
        self.table_interval_90khz = ticks;
    }

    // the next access unit opens with the tables whatever their cadence
    pub fn resend_tables(&mut self) {
        self.tables_written = false;
    }

    pub fn set_si_interval_90khz(&mut self, ticks: u64) {
        self.si_interval_90khz = ticks;
    }

    /// Set the PCR insertion cadence in 90 kHz ticks (default 3600).
    pub fn set_pcr_interval_90khz(&mut self, ticks: u64) {
        self.pcr_interval_90khz = ticks;
    }

    pub fn set_bitrate(&mut self, bits_per_second: u64) {
        self.bitrate = bits_per_second;
    }

    pub fn decoder_delay_90khz(&self) -> u64 {
        if self.constant_bitrate() {
            CBR_DECODER_DELAY_90KHZ
        } else {
            VBR_DECODER_DELAY_90KHZ
        }
    }

    pub fn set_transport_stream_id(&mut self, id: u16) {
        self.transport_stream_id = id;
    }

    pub fn set_original_network_id(&mut self, id: u16) {
        self.original_network_id = id;
    }

    pub fn set_tables_version(&mut self, version: u8) -> Result<(), G2gError> {
        if version > MAX_TABLES_VERSION {
            g2g_core::g2g_error!(
                self,
                "tables version {version} exceeds {MAX_TABLES_VERSION}"
            );
            return Err(G2gError::NotConfigured);
        }
        self.tables_version = version;
        Ok(())
    }

    pub fn set_pid_bases(&mut self, es_start: u16, pmt_start: u16) -> Result<(), G2gError> {
        let es_pids = pid_span(es_start, self.streams.len());
        let pmt_pids = pid_span(pmt_start, self.programs.len());
        let (Some(es_pids), Some(pmt_pids)) = (es_pids, pmt_pids) else {
            g2g_core::g2g_error!(
                self,
                "elementary stream or PMT PIDs run past {:#x}",
                MUX_PID_RANGE.end()
            );
            return Err(G2gError::NotConfigured);
        };
        let overlap = es_pids.clone().any(|pid| pmt_pids.contains(&pid));
        // the SDT and PSIP PIDs lie inside the allowed range
        let covers_tables = [PID_SDT, PID_PSIP]
            .iter()
            .any(|pid| es_pids.contains(pid) || pmt_pids.contains(pid));
        if overlap || covers_tables {
            g2g_core::g2g_error!(
                self,
                "elementary stream PIDs {es_pids:#x?} and PMT PIDs {pmt_pids:#x?} collide"
            );
            return Err(G2gError::NotConfigured);
        }
        for (s, pid) in self.streams.iter_mut().zip(es_pids) {
            s.pid = pid;
        }
        for (p, pid) in self.programs.iter_mut().zip(pmt_pids) {
            p.pmt_pid = pid;
        }
        Ok(())
    }

    // carry SCTE-35 in the first program on `pid`, called once the elementary stream PIDs are final
    pub fn add_splice_stream(&mut self, pid: u16) -> Result<(), G2gError> {
        let taken = [PID_PAT, PID_SDT, PID_PSIP].contains(&pid)
            || self.streams.iter().any(|s| s.pid == pid)
            || self.programs.iter().any(|p| p.pmt_pid == pid);
        if !MUX_PID_RANGE.contains(&pid) || taken {
            g2g_core::g2g_error!(
                self,
                "SCTE-35 PID {pid:#x} is outside {MUX_PID_RANGE:#x?} or taken"
            );
            return Err(G2gError::NotConfigured);
        }
        self.splice = Some((pid, 0));
        Ok(())
    }

    pub fn set_splice_null_interval_90khz(&mut self, ticks: u64) {
        self.splice_null_interval_90khz = ticks;
    }

    // a splice_info_section on the SCTE-35 PID, its splice times moved by the decoder delay every written PTS gets
    pub fn push_splice_info(
        &mut self,
        section: &[u8],
        pts_90khz: u64,
    ) -> Result<Vec<u8>, G2gError> {
        let Some((pid, cc)) = self.splice else {
            return Err(G2gError::NotConfigured);
        };
        let delay =
            i64::try_from(self.decoder_delay_90khz()).map_err(|_| G2gError::CapsMismatch)?;
        let Some(section) = crate::scte35::shift_pts_adjustment(section, delay) else {
            g2g_core::g2g_error!(self, "malformed SCTE-35 splice_info_section");
            return Err(G2gError::CapsMismatch);
        };
        let mut out = Vec::new();
        let now_27mhz = pts_90khz.saturating_mul(SYSTEM_CLOCK_TICKS_PER_90KHZ);
        if self.constant_bitrate() {
            self.byte_clock_start_27mhz.get_or_insert(now_27mhz);
            self.pad_until(now_27mhz, &mut out);
        } else {
            self.write_tables_if_due(Some(now_27mhz), &mut out);
        }
        self.splice = Some((pid, section_packets(pid, &section, cc, &mut out)));
        self.last_splice_27mhz = Some(now_27mhz);
        self.bytes_written = self.bytes_written.saturating_add(out.len() as u64);
        Ok(out)
    }

    fn write_splice_null_if_due(&mut self, now_27mhz: Option<u64>, out: &mut Vec<u8>) {
        let Some((pid, cc)) = self.splice else {
            return;
        };
        if !cadence_due(
            now_27mhz,
            self.last_splice_27mhz,
            self.splice_null_interval_90khz,
        ) {
            return;
        }
        self.splice = Some((
            pid,
            section_packets(pid, &crate::scte35::splice_null(), cc, out),
        ));
        self.last_splice_27mhz = now_27mhz;
    }

    fn constant_bitrate(&self) -> bool {
        self.bitrate > 0
    }

    /// Mux one access unit of stream 0 (the single-stream convenience). See
    /// [`push_au_on`](Self::push_au_on).
    pub fn push_au(
        &mut self,
        au: &[u8],
        pts_90khz: Option<u64>,
        dts_90khz: Option<u64>,
        keyframe: bool,
    ) -> Vec<u8> {
        self.push_au_on(0, au, pts_90khz, dts_90khz, keyframe)
    }

    /// Mux one access unit of elementary stream `stream_index` into TS bytes,
    /// preceded by the PAT + every program's PMT (+ the SDT, with a service set)
    /// whenever their cadence is due, and always on the very first call (any
    /// stream). `pts_90khz`, when present, is written into the PES header plus
    /// the decoder delay. A `dts_90khz` that differs from it adds a second (DTS)
    /// timestamp for reordered (B-frame) video. A `keyframe` access unit sets the
    /// random_access_indicator and, on a PCR_PID, carries a PCR.
    pub fn push_au_on(
        &mut self,
        stream_index: usize,
        au: &[u8],
        pts_90khz: Option<u64>,
        dts_90khz: Option<u64>,
        keyframe: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        // DTS is monotonic in decode order, so the cadences hold even for
        // reordered (B-frame) streams whose PTS is non-monotonic.
        let input_clock_27mhz = dts_90khz
            .or(pts_90khz)
            .map(|clock| clock.saturating_mul(SYSTEM_CLOCK_TICKS_PER_90KHZ));
        if self.constant_bitrate() {
            let start = *self
                .byte_clock_start_27mhz
                .get_or_insert(input_clock_27mhz.unwrap_or(0));
            let target = input_clock_27mhz.unwrap_or(start);
            self.pad_until(target, &mut out);
        } else {
            self.write_tables_if_due(input_clock_27mhz, &mut out);
        }
        self.write_splice_null_if_due(input_clock_27mhz, &mut out);

        let program_index = self.streams[stream_index].program;
        let on_pcr_stream = self.programs[program_index].pcr_stream == stream_index;
        let random_access = keyframe && !self.streams[stream_index].teletext;
        let force_pcr = random_access && on_pcr_stream;
        let mut first_packet_pcr = None;
        if let (false, Some(now)) = (self.constant_bitrate(), input_clock_27mhz) {
            let forced = force_pcr
                && self.programs[program_index]
                    .last_pcr_27mhz
                    .is_none_or(|last| now >= last);
            if forced || self.pcr_due(program_index, now) {
                self.programs[program_index].last_pcr_27mhz = Some(now);
                if on_pcr_stream {
                    first_packet_pcr = Some(now);
                } else {
                    self.pcr_only_packet(program_index, now, &mut out);
                }
            }
        }

        let delay = self.decoder_delay_90khz();
        let written_pts = pts_90khz.map(|pts| pts.saturating_add(delay));
        let written_dts = dts_90khz.map(|dts| dts.saturating_add(delay));
        let (pes_header, payload) = self.pes_for(stream_index, au, written_pts, written_dts);
        let pes_len = pes_header.len() + payload.len();
        out.reserve(pes_len.div_ceil(TS_PAYLOAD_MIN) * TS_PACKET_LEN);
        // The first packet's payload: the PES header, then the head of the AU.
        let mut first_payload = [0u8; TS_PAYLOAD_MAX];
        let mut off = 0;
        let mut first = true;
        while off < pes_len {
            let pcr = if self.constant_bitrate() {
                self.write_due_pcr_only_packets(Some(stream_index), &mut out);
                self.embedded_pcr(stream_index, first && force_pcr, &out)
            } else if first {
                first_packet_pcr
            } else {
                None
            };
            let adaptation = AdaptationField {
                pcr_27mhz: pcr,
                random_access: first && random_access,
            };
            let take = (pes_len - off).min(TS_PAYLOAD_MAX - adaptation.len());
            let packet_payload = if first {
                let (header_part, au_part) = first_payload[..take].split_at_mut(pes_header.len());
                header_part.copy_from_slice(&pes_header);
                au_part.copy_from_slice(&payload[..take - pes_header.len()]);
                &first_payload[..take]
            } else {
                let at = off - pes_header.len();
                &payload[at..at + take]
            };
            let s = &mut self.streams[stream_index];
            ts_packet(s.pid, first, s.es_cc, adaptation, packet_payload, &mut out);
            s.es_cc = advance_continuity_counter(s.es_cc);
            first = false;
            off += take;
        }

        if let Some(decode_time) = written_dts.or(written_pts) {
            self.warn_if_late(stream_index, decode_time, out.len());
        }
        self.bytes_written = self.bytes_written.saturating_add(out.len() as u64);
        out
    }

    fn warn_if_late(&mut self, stream_index: usize, decode_time_90khz: u64, pending: usize) {
        if !self.constant_bitrate() || self.streams[stream_index].overrun_warned {
            return;
        }
        let decode_time = decode_time_90khz.saturating_mul(SYSTEM_CLOCK_TICKS_PER_90KHZ);
        if self.byte_clock_27mhz(pending) <= decode_time {
            return;
        }
        self.streams[stream_index].overrun_warned = true;
        let pid = self.streams[stream_index].pid;
        g2g_core::g2g_warn!(
            self,
            "stream on PID {pid:#x} outruns bitrate {} b/s: data arrives after its decode time",
            self.bitrate
        );
    }

    /// The PES header for an access unit, and the payload it heads: the AU, or
    /// the AU wrapped in its stream's data field.
    fn pes_for<'a>(
        &mut self,
        stream_index: usize,
        au: &'a [u8],
        pts_90khz: Option<u64>,
        dts_90khz: Option<u64>,
    ) -> (Vec<u8>, Cow<'a, [u8]>) {
        let s = &mut self.streams[stream_index];
        // Synchronous KLV rides one metadata AU cell per access unit. An AU too
        // big for the cell's 16-bit length goes out bare (no ST 0601 local set
        // comes near 64 KiB, and a wrong length would be worse than a bare one).
        let cell = (s.stream_type == STREAM_TYPE_METADATA_PES && !s.id3 && au.len() <= 0xFFFF)
            .then(|| {
                let c = metadata_au_cell(s.meta_seq, au);
                s.meta_seq = s.meta_seq.wrapping_add(1);
                c
            });
        // A DVB subtitle access unit is a display set, which a transport stream
        // carries in a data field: the data_identifier ahead of the segments and
        // the end marker behind (EN 300 743 clause 7.1).
        let field = s
            .dvb_subtitle
            .then(|| crate::dvbsub::pes_data_field(au))
            .or_else(|| s.opus.then(|| opus_ts_access_unit(au)))
            .or(cell);
        let payload = field.map_or(Cow::Borrowed(au), Cow::Owned);
        let mut header = pes_header(s.stream_id, payload.len(), pts_90khz, dts_90khz);
        if s.st2038 || s.id3 {
            header[PES_FLAGS_OFFSET] |= PES_DATA_ALIGNMENT_INDICATOR;
        }
        (header, payload)
    }

    // pending is the byte count already in this call's output
    fn byte_clock_27mhz(&self, pending: usize) -> u64 {
        let start = self.byte_clock_start_27mhz.unwrap_or(0);
        if !self.constant_bitrate() {
            return start;
        }
        let bytes = u128::from(self.bytes_written) + pending as u128;
        let elapsed = bytes * BITS_PER_BYTE * SYSTEM_CLOCK_HZ / u128::from(self.bitrate);
        start.saturating_add(u64::try_from(elapsed).unwrap_or(u64::MAX))
    }

    fn pcr_due(&self, program_index: usize, now_27mhz: u64) -> bool {
        let interval = self
            .pcr_interval_90khz
            .saturating_mul(SYSTEM_CLOCK_TICKS_PER_90KHZ);
        self.programs[program_index]
            .last_pcr_27mhz
            .is_none_or(|last| now_27mhz >= last.saturating_add(interval))
    }

    fn pad_until(&mut self, target_27mhz: u64, out: &mut Vec<u8>) {
        loop {
            self.write_tables_if_due(Some(self.byte_clock_27mhz(out.len())), out);
            if self.byte_clock_27mhz(out.len()) >= target_27mhz {
                return;
            }
            if !self.write_due_pcr_only_packets(None, out) {
                null_packet(out);
            }
        }
    }

    // a PCR due on embedding_stream rides that stream's next packet instead
    fn write_due_pcr_only_packets(
        &mut self,
        embedding_stream: Option<usize>,
        out: &mut Vec<u8>,
    ) -> bool {
        let mut wrote = false;
        for program_index in 0..self.programs.len() {
            if Some(self.programs[program_index].pcr_stream) == embedding_stream {
                continue;
            }
            if !self.pcr_due(program_index, self.byte_clock_27mhz(out.len())) {
                continue;
            }
            let pcr = self.byte_clock_27mhz(out.len() + PCR_BYTE_OFFSET);
            self.programs[program_index].last_pcr_27mhz = Some(pcr);
            self.pcr_only_packet(program_index, pcr, out);
            wrote = true;
        }
        wrote
    }

    fn embedded_pcr(&mut self, stream_index: usize, forced: bool, out: &[u8]) -> Option<u64> {
        let program_index = self.streams[stream_index].program;
        if self.programs[program_index].pcr_stream != stream_index {
            return None;
        }
        if !forced && !self.pcr_due(program_index, self.byte_clock_27mhz(out.len())) {
            return None;
        }
        let pcr = self.byte_clock_27mhz(out.len() + PCR_BYTE_OFFSET);
        self.programs[program_index].last_pcr_27mhz = Some(pcr);
        Some(pcr)
    }

    fn pcr_only_packet(&mut self, program_index: usize, pcr_27mhz: u64, out: &mut Vec<u8>) {
        let s = &self.streams[self.programs[program_index].pcr_stream];
        // no payload, so the counter repeats (ISO/IEC 13818-1 2.4.3.3)
        let last_cc =
            s.es_cc.wrapping_add(CONTINUITY_COUNTER_MODULUS - 1) % CONTINUITY_COUNTER_MODULUS;
        let adaptation = AdaptationField {
            pcr_27mhz: Some(pcr_27mhz),
            random_access: false,
        };
        ts_packet(s.pid, false, last_cc, adaptation, &[], out);
    }

    fn write_tables_if_due(&mut self, now_27mhz: Option<u64>, out: &mut Vec<u8>) {
        let first = !self.tables_written;
        let tables_due =
            first || cadence_due(now_27mhz, self.last_tables_27mhz, self.table_interval_90khz);
        let si_due = first || cadence_due(now_27mhz, self.last_si_27mhz, self.si_interval_90khz);
        if tables_due {
            self.pat_packet(out);
            for p in 0..self.programs.len() {
                self.pmt_packet(p, out);
            }
            self.last_tables_27mhz = now_27mhz.or(self.last_tables_27mhz);
        }
        if si_due {
            if self.psip.is_some() {
                self.psip_packets(now_27mhz, out);
            } else {
                self.sdt_packet(out);
            }
            self.last_si_27mhz = now_27mhz.or(self.last_si_27mhz);
        }
        self.tables_written = true;
    }

    fn version_byte(&self) -> u8 {
        PSI_CURRENT_NEXT_RESERVED | (self.tables_version << 1)
    }

    fn pat_packet(&mut self, out: &mut Vec<u8>) {
        let mut body = Vec::with_capacity(5 + self.programs.len() * 4);
        body.extend_from_slice(&self.transport_stream_id.to_be_bytes());
        body.extend_from_slice(&[self.version_byte(), 0x00, 0x00]); // section_number, last_section_number
                                                                    // One entry per program: program_number then its PMT PID.
        for p in &self.programs {
            body.extend_from_slice(&pat_entry(p.number, p.pmt_pid));
        }
        self.pat_cc = psi_packet(PID_PAT, 0x00, &body, self.pat_cc, out);
    }

    /// Emit program `prog_idx`'s PMT: its own streams only, with its first stream
    /// as PCR_PID (no separate PCR stream).
    fn pmt_packet(&mut self, prog_idx: usize, out: &mut Vec<u8>) {
        let program_number = self.programs[prog_idx].number;
        let pmt_pid = self.programs[prog_idx].pmt_pid;
        let pcr_pid = self.streams[self.programs[prog_idx].pcr_stream].pid;
        let mut body = Vec::with_capacity(9 + self.streams.len() * 5);
        body.extend_from_slice(&[
            (program_number >> 8) as u8,
            program_number as u8,
            self.version_byte(),
            0x00,
            0x00, // section/last
            0xE0 | (pcr_pid >> 8) as u8 & 0x1F,
            pcr_pid as u8, // PCR_PID
        ]);
        let splice_pid = self.splice.filter(|_| prog_idx == 0).map(|(pid, _)| pid);
        let mut program_info = Vec::new();
        if splice_pid.is_some() {
            program_info.extend_from_slice(crate::scte35::CUEI_REGISTRATION);
        }
        for _ in self
            .streams
            .iter()
            .filter(|s| s.program == prog_idx && s.id3)
        {
            program_info.extend_from_slice(&id3_metadata_pointer_descriptor(program_number));
        }
        body.extend_from_slice(&[
            0xF0 | (program_info.len() >> 8) as u8 & 0x0F,
            program_info.len() as u8,
        ]);
        body.extend_from_slice(&program_info);
        // One ES loop entry per stream of this program: stream_type,
        // elementary_PID, ES_info_len, then any ES-info descriptors.
        for s in self.streams.iter().filter(|s| s.program == prog_idx) {
            body.extend_from_slice(&[
                s.stream_type,
                0xE0 | (s.pid >> 8) as u8 & 0x1F,
                s.pid as u8,
                0xF0 | (s.es_info.len() >> 8) as u8 & 0x0F,
                s.es_info.len() as u8,
            ]);
            body.extend_from_slice(&s.es_info);
        }
        if let Some(pid) = splice_pid {
            body.extend_from_slice(&[
                STREAM_TYPE_SCTE35,
                0xE0 | (pid >> 8) as u8 & 0x1F,
                pid as u8,
                0xF0,
                0x00,
            ]);
        }
        self.programs[prog_idx].pmt_cc =
            psi_packet(pmt_pid, 0x02, &body, self.programs[prog_idx].pmt_cc, out);
    }

    // called once the services and the PIDs are final
    pub(crate) fn set_atsc(&mut self, settings: AtscSettings) -> Result<(), G2gError> {
        let last_minor = usize::from(settings.minor_channel) + self.programs.len() - 1;
        if last_minor > usize::from(MAX_MINOR_CHANNEL) {
            g2g_core::g2g_error!(
                self,
                "{} programs from minor channel {} end at {last_minor}, past the limit of {MAX_MINOR_CHANNEL}",
                self.programs.len(),
                settings.minor_channel
            );
            return Err(G2gError::CapsMismatch);
        }
        self.psip = Some(Psip {
            settings,
            start_unix_seconds: crate::atscpsip::unix_seconds(),
            start_27mhz: None,
            continuity_counter: 0,
        });
        if self.channel_tables().is_none() {
            g2g_core::g2g_error!(self, "the ATSC channel table exceeds one section");
            return Err(G2gError::CapsMismatch);
        }
        Ok(())
    }

    fn channel_tables(&self) -> Option<[Vec<u8>; 2]> {
        let settings = &self.psip.as_ref()?.settings;
        let channels: Vec<VirtualChannel<'_>> = self
            .programs
            .iter()
            .enumerate()
            .map(|(index, program)| {
                let streams = || self.streams.iter().filter(move |s| s.program == index);
                VirtualChannel {
                    name: self
                        .program_service(index)
                        .map_or(settings.short_name.as_str(), |service| &service.name),
                    major: settings.major_channel,
                    minor: settings.minor_channel + index as u16,
                    program_number: program.number,
                    pcr_pid: self.streams[program.pcr_stream].pid,
                    has_video: streams().any(|s| mux_stream_type_is_video(s.stream_type)),
                    elements: streams()
                        .map(|s| ChannelElement {
                            stream_type: s.stream_type,
                            pid: s.pid,
                            language: parse_iso639_language(&s.es_info),
                        })
                        .collect(),
                }
            })
            .collect();
        let identity = TableIdentity {
            transport_stream_id: self.transport_stream_id,
            version: self.tables_version,
        };
        crate::atscpsip::channel_tables(&channels, identity)
    }

    fn psip_packets(&mut self, now_27mhz: Option<u64>, out: &mut Vec<u8>) {
        let channel_tables = self.channel_tables();
        let Some(psip) = self.psip.as_mut() else {
            return;
        };
        let now_27mhz = now_27mhz.unwrap_or(0);
        let start_27mhz = *psip.start_27mhz.get_or_insert(now_27mhz);
        let system_time = psip.start_unix_seconds.map(|start| {
            let elapsed_seconds = now_27mhz.saturating_sub(start_27mhz) / SYSTEM_CLOCK_HZ as u64;
            let now = start + elapsed_seconds;
            crate::atscpsip::system_time_table(now, psip.settings.time_zone.station_time(now))
        });
        for section in channel_tables.into_iter().flatten().chain(system_time) {
            psip.continuity_counter =
                section_packets(PID_PSIP, &section, psip.continuity_counter, out);
        }
    }

    // the PMT goes out with the first access unit, so this only takes effect before it
    pub(crate) fn append_stream_identity(&mut self, index: usize, descriptor: &[u8]) {
        let stream = &mut self.streams[index];
        let identity = [&stream.es_info[..stream.identity_len], descriptor].concat();
        stream.replace_identity(&identity);
    }

    /// Emit the SDT (PID 0x11, `table_id` 0x42), one service entry per program
    /// that names a service. A no-op when none does.
    fn sdt_packet(&mut self, out: &mut Vec<u8>) {
        let body = self.sdt_body();
        if body.is_empty() {
            return;
        }
        self.sdt_cc = psi_packet(PID_SDT, TABLE_ID_SDT, &body, self.sdt_cc, out);
    }

    /// The SDT section body (from section[3]): the PSI header tail,
    /// `original_network_id` and a reserved byte, then one service entry per
    /// program that names a service, carrying that program's own text.
    /// `service_type` says digital television for a program carrying video and
    /// digital radio for one that does not. Empty when no program names a service,
    /// which writes no SDT.
    fn sdt_body(&self) -> Vec<u8> {
        let mut body = Vec::new();
        for (idx, p) in self.programs.iter().enumerate() {
            let Some(service) = self.program_service(idx) else {
                continue;
            };
            if body.is_empty() {
                body.extend_from_slice(&self.transport_stream_id.to_be_bytes());
                body.extend_from_slice(&[self.version_byte(), 0x00, 0x00]); // section_number, last_section_number
                body.extend_from_slice(&self.original_network_id.to_be_bytes());
                body.push(0xFF); // reserved_future_use
            }
            let name = dvb_field(&service.name);
            let provider = dvb_field(&service.provider);
            // service_descriptor: tag, length, service_type, then the two fields.
            let desc_len = 3 + provider.len() + name.len();
            let loop_len = 2 + desc_len;
            let video = self
                .streams
                .iter()
                .any(|s| s.program == idx && VIDEO_STREAM_IDS.contains(&s.stream_id));
            body.extend_from_slice(&[
                (p.number >> 8) as u8,
                p.number as u8,
                0xFC, // reserved, EIT_schedule / EIT_present_following = 0
                // running_status '100' (running), free_CA 0, loop length.
                0x80 | ((loop_len >> 8) as u8 & 0x0F),
                loop_len as u8,
                DESC_TAG_SERVICE,
                desc_len as u8,
                if video {
                    SERVICE_TYPE_TV
                } else {
                    SERVICE_TYPE_RADIO
                },
                provider.len() as u8,
            ]);
            body.extend_from_slice(provider);
            body.push(name.len() as u8);
            body.extend_from_slice(name);
        }
        body
    }
}

impl g2g_core::log::LogSource for TsMuxer {
    fn log_category(&self) -> &'static str {
        "mpegtsmux"
    }
}

fn pid_span(start: u16, count: usize) -> Option<core::ops::RangeInclusive<u16>> {
    if !MUX_PID_RANGE.contains(&start) {
        return None;
    }
    let Some(last_offset) = count.checked_sub(1) else {
        return Some(start..=start.saturating_sub(1));
    };
    let end = start.checked_add(u16::try_from(last_offset).ok()?)?;
    MUX_PID_RANGE.contains(&end).then_some(start..=end)
}

// a 0 interval or a missing clock never repeats
pub(crate) fn cadence_due(
    now_27mhz: Option<u64>,
    last_27mhz: Option<u64>,
    interval_90khz: u64,
) -> bool {
    let Some(now) = now_27mhz else {
        return false;
    };
    if interval_90khz == 0 {
        return false;
    }
    let interval = interval_90khz.saturating_mul(SYSTEM_CLOCK_TICKS_PER_90KHZ);
    last_27mhz.is_none_or(|last| now >= last.saturating_add(interval))
}

fn advance_continuity_counter(cc: u8) -> u8 {
    cc.wrapping_add(1) % CONTINUITY_COUNTER_MODULUS
}

/// Whether a `stream_type` the mux writes is video, for the SDT `service_type`.
pub(crate) fn mux_stream_type_is_video(stream_type: u8) -> bool {
    matches!(
        stream_type,
        STREAM_TYPE_H264
            | STREAM_TYPE_H265
            | STREAM_TYPE_H266
            | STREAM_TYPE_MPEG4P2
            | STREAM_TYPE_MPEG2_VIDEO
            | STREAM_TYPE_JPEG_XS
            | STREAM_TYPE_SAMPLE_AES_H264
    )
}

/// The bytes of one DVB text field: the string truncated at a char boundary so
/// both fields plus the `service_descriptor` header fit its single length byte.
/// ASCII, which real service names are, rides unchanged.
fn dvb_field(s: &str) -> &[u8] {
    /// Room for two fields and the 3-byte descriptor header inside 255 bytes.
    const MAX: usize = 124;
    let end = s
        .char_indices()
        .map(|(i, c)| i + c.len_utf8())
        .take_while(|&e| e <= MAX)
        .last()
        .unwrap_or(0);
    &s.as_bytes()[..end]
}

/// Wrap one metadata access unit in a single ISO 13818-1 metadata AU cell
/// (section 2.12.4): metadata_service_id, sequence_number, a flags byte, then a
/// big-endian 16-bit AU_cell_data_length. The flags say the cell holds a complete
/// AU (cell_fragmentation_indication '11'), carries no decoder config and is a
/// random access point; both known readers (ffmpeg, [`unwrap_metadata_au_cells`])
/// skip the byte rather than interpret it.
fn metadata_au_cell(sequence_number: u8, au: &[u8]) -> Vec<u8> {
    let mut cell = Vec::with_capacity(5 + au.len());
    cell.push(0x00); // metadata_service_id
    cell.push(sequence_number);
    cell.push(0xDF); // '11' complete AU, config 0, random access 1, reserved
    cell.push((au.len() >> 8) as u8);
    cell.push(au.len() as u8);
    cell.extend_from_slice(au);
    cell
}

/// The PES header for a `payload_len` access unit (start code + stream_id +
/// length + an optional header carrying the PTS, plus a DTS for reordered
/// video), matching what [`parse_pes_header`] reads. A DTS is written (flags
/// '11', a 10-byte field pair) only when it is present and differs from the PTS;
/// otherwise PTS-only.
pub(crate) fn pes_header(
    stream_id: u8,
    payload_len: usize,
    pts_90khz: Option<u64>,
    dts_90khz: Option<u64>,
) -> Vec<u8> {
    let mut header = Vec::new();
    header.push(0x80); // marker '10'
    match (pts_90khz, dts_90khz) {
        (Some(pts), Some(dts)) if dts != pts => {
            header.push(0xC0); // PTS_DTS_flags = '11'
            header.push(10); // PES_header_data_length: two 5-byte fields
            encode_timestamp(0x3, pts, &mut header); // '0011' prefix for PTS (with DTS)
            encode_timestamp(0x1, dts, &mut header); // '0001' prefix for DTS
        }
        (Some(pts), _) => {
            header.push(0x80); // PTS_DTS_flags = '10'
            header.push(5); // PES_header_data_length
            encode_timestamp(0x2, pts, &mut header); // '0010' prefix for PTS-only
        }
        (None, _) => {
            header.push(0x00); // no PTS (and so no DTS)
            header.push(0);
        }
    }
    let pes_payload_len = header.len() + payload_len;
    let mut pes = alloc::vec![0x00, 0x00, 0x01, stream_id];
    // PES_packet_length: the real length when it fits, else 0 (unbounded, the
    // standard video case). The demuxer delimits by TS packet boundaries anyway.
    let len_field = u16::try_from(pes_payload_len).unwrap_or(0);
    pes.push((len_field >> 8) as u8);
    pes.push(len_field as u8);
    pes.extend_from_slice(&header);
    pes
}

/// Append a 5-byte PTS/DTS field in 90 kHz units, the inverse of
/// [`decode_timestamp`]. `prefix` is the 4-bit marker: `0010` for a lone PTS,
/// `0011` for a PTS paired with a DTS, `0001` for that DTS.
fn encode_timestamp(prefix: u8, ts: u64, out: &mut Vec<u8>) {
    out.push((prefix << 4) | (((ts >> 30) & 0x07) as u8) << 1 | 0x01);
    out.push(((ts >> 22) & 0xFF) as u8);
    out.push((((ts >> 15) & 0x7F) as u8) << 1 | 0x01);
    out.push(((ts >> 7) & 0xFF) as u8);
    out.push(((ts & 0x7F) as u8) << 1 | 0x01);
}

#[derive(Debug, Clone, Copy)]
struct AdaptationField {
    pcr_27mhz: Option<u64>,
    random_access: bool,
}

impl AdaptationField {
    const NONE: Self = Self {
        pcr_27mhz: None,
        random_access: false,
    };

    fn len(&self) -> usize {
        match (self.pcr_27mhz, self.random_access) {
            (Some(_), _) => AF_LENGTH_AND_FLAGS_LEN + PCR_FIELD_LEN,
            (None, true) => AF_LENGTH_AND_FLAGS_LEN,
            (None, false) => 0,
        }
    }

    fn flags(&self) -> u8 {
        let pcr = if self.pcr_27mhz.is_some() {
            AF_FLAG_PCR
        } else {
            0
        };
        let random_access = if self.random_access {
            AF_FLAG_RANDOM_ACCESS
        } else {
            0
        };
        pcr | random_access
    }
}

pub(crate) fn null_packet(out: &mut Vec<u8>) {
    ts_packet(
        PID_NULL,
        false,
        0,
        AdaptationField::NONE,
        &[NULL_PAYLOAD_BYTE; TS_PAYLOAD_MAX],
        out,
    );
}

/// Write one 188-byte TS packet to `out`: a payload of up to 184 bytes, padded
/// with an adaptation-field stuffing run when shorter (the last packet of a PES).
/// The `adaptation` flags (a PCR, the random_access_indicator) shrink the payload
/// room by [`AdaptationField::len`]. An empty payload makes an adaptation-only
/// packet.
fn ts_packet(
    pid: u16,
    pusi: bool,
    cc: u8,
    adaptation: AdaptationField,
    payload: &[u8],
    out: &mut Vec<u8>,
) {
    debug_assert!(payload.len() <= TS_PAYLOAD_MAX - adaptation.len());
    out.push(SYNC_BYTE);
    out.push((if pusi { PUSI_FLAG } else { 0 }) | ((pid >> 8) as u8 & 0x1F));
    out.push(pid as u8);
    let l = payload.len();
    let cc = cc % CONTINUITY_COUNTER_MODULUS;
    if adaptation.len() == 0 && l == TS_PAYLOAD_MAX {
        out.push(AFC_PAYLOAD_ONLY | cc);
        out.extend_from_slice(payload);
        return;
    }
    let control = if l == 0 {
        AFC_ADAPTATION_ONLY
    } else {
        AFC_ADAPTATION_AND_PAYLOAD
    };
    out.push(control | cc);
    let af_len = TS_PAYLOAD_MAX - 1 - l; // bytes after the AF length byte
    out.push(af_len as u8);
    if af_len == 0 {
        out.extend_from_slice(payload);
        return;
    }
    let af_end = out.len() + af_len;
    out.push(adaptation.flags());
    if let Some(pcr) = adaptation.pcr_27mhz {
        write_pcr(pcr, out);
    }
    out.resize(af_end, AF_STUFFING_BYTE);
    out.extend_from_slice(payload);
}

/// Encode the 48-bit PCR field from a 27 MHz value: the 33-bit base (90 kHz),
/// 6 reserved bits set to 1, and the 9-bit extension (the 27 MHz remainder).
fn write_pcr(pcr_27mhz: u64, out: &mut Vec<u8>) {
    let base = (pcr_27mhz / SYSTEM_CLOCK_TICKS_PER_90KHZ) & 0x1_FFFF_FFFF;
    let extension = (pcr_27mhz % SYSTEM_CLOCK_TICKS_PER_90KHZ) as u16;
    out.push((base >> 25) as u8);
    out.push((base >> 17) as u8);
    out.push((base >> 9) as u8);
    out.push((base >> 1) as u8);
    // low base bit, then the 6 reserved 1s and the top extension bit.
    out.push(((base as u8 & 0x1) << 7) | 0x7E | (extension >> 8) as u8);
    out.push(extension as u8);
}

/// Write a PSI section (pointer field + table + MPEG-2 CRC-32), spanning more
/// than one TS packet when the section exceeds a single 184-byte payload (e.g. a
/// PMT with more than ~33 streams). The first packet carries PUSI + the pointer
/// field; continuations carry PUSI=0 with no new pointer. Returns the continuity
/// counter for the next packet on this PID.
fn psi_packet(pid: u16, table_id: u8, body: &[u8], cc: u8, out: &mut Vec<u8>) -> u8 {
    let section_length = body.len() + 4; // body + 4-byte CRC
    let mut section = Vec::with_capacity(3 + section_length);
    section.push(table_id);
    section.push(0xB0 | ((section_length >> 8) as u8 & 0x0F)); // syntax=1, reserved, len hi
    section.push((section_length & 0xFF) as u8);
    section.extend_from_slice(body);
    let crc = mpeg_crc32(&section); // over table_id .. end of body
    section.extend_from_slice(&crc.to_be_bytes());
    section_packets(pid, &section, cc, out)
}

// a whole section as TS packets on `pid`, returning the PID's next continuity counter
fn section_packets(pid: u16, section: &[u8], cc: u8, out: &mut Vec<u8>) -> u8 {
    let mut payload = alloc::vec![0u8]; // pointer_field = 0 (first packet only)
    payload.extend_from_slice(section);
    unit_packets(pid, &payload, cc, out)
}

// one payload unit in as many packets as it takes, returning the next continuity counter
pub(crate) fn unit_packets(pid: u16, payload: &[u8], mut cc: u8, out: &mut Vec<u8>) -> u8 {
    const ROOM: usize = TS_PACKET_LEN - 4;
    let mut rest = payload;
    let mut pusi = true;
    loop {
        let n = rest.len().min(ROOM);
        ts_packet(pid, pusi, cc, AdaptationField::NONE, &rest[..n], out);
        cc = (cc + 1) & 0x0F;
        rest = &rest[n..];
        pusi = false;
        if rest.is_empty() {
            break;
        }
    }
    cc
}

fn pat_entry(program_number: u16, pmt_pid: u16) -> [u8; 4] {
    let [number_high, number_low] = program_number.to_be_bytes();
    let [pid_high, pid_low] = pmt_pid.to_be_bytes();
    [number_high, number_low, 0xE0 | pid_high & 0x1F, pid_low]
}

/// The MPEG-2 systems CRC-32 a PSI section ends with.
pub(crate) fn mpeg_crc32(data: &[u8]) -> u32 {
    crate::mpegcrc::crc32_mpeg2(crate::mpegcrc::PSI_SECTION_CRC_INIT, data)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    extern crate std;

    std::thread_local! {
        // clippy flags this already-const initializer on android targets only
        #[cfg_attr(target_os = "android", allow(clippy::missing_const_for_thread_local))]
        static NEXT_CONTINUITY_COUNTERS: core::cell::RefCell<Vec<(u16, u8)>> =
            const { core::cell::RefCell::new(Vec::new()) };
    }

    pub(crate) fn next_continuity_counter(pid: u16) -> u8 {
        NEXT_CONTINUITY_COUNTERS.with_borrow_mut(|counters| {
            let slot = match counters.iter().position(|(known, _)| *known == pid) {
                Some(slot) => slot,
                None => {
                    counters.push((pid, 0));
                    counters.len() - 1
                }
            };
            let counter = counters[slot].1;
            counters[slot].1 = (counter + 1) % CONTINUITY_COUNTER_MODULUS;
            counter
        })
    }

    /// Build a 188-byte TS packet with the given PID / PUSI / payload. A short
    /// payload is padded with adaptation-field stuffing (as real muxers do), so
    /// the carried payload is exactly `payload` with no trailing junk.
    fn ts_packet(pid: u16, pusi: bool, payload: &[u8]) -> Vec<u8> {
        const ROOM: usize = TS_PACKET_LEN - 4;
        assert!(payload.len() <= ROOM, "payload too big for one packet");
        let mut p = alloc::vec![0u8; TS_PACKET_LEN];
        p[0] = SYNC_BYTE;
        p[1] = if pusi { 0x40 } else { 0x00 } | ((pid >> 8) as u8 & 0x1F);
        p[2] = (pid & 0xFF) as u8;
        let continuity_counter = next_continuity_counter(pid);
        let l = payload.len();
        if l == ROOM {
            p[3] = 0x10 | continuity_counter; // payload only
            p[4..].copy_from_slice(payload);
        } else {
            p[3] = 0x30 | continuity_counter; // adaptation field + payload
            let af_len = ROOM - 1 - l; // bytes after the length byte
            p[4] = af_len as u8;
            if af_len >= 1 {
                p[5] = 0x00; // adaptation flags (none)
                for b in p.iter_mut().take(6 + (af_len - 1)).skip(6) {
                    *b = 0xFF; // stuffing
                }
            }
            p[5 + af_len..].copy_from_slice(payload);
        }
        p
    }

    /// A PSI section with a leading pointer_field (0), the given table_id and
    /// body, and a dummy 4-byte CRC. `body` is everything from section[3].
    fn psi_packet(pid: u16, table_id: u8, body: &[u8]) -> Vec<u8> {
        let section_length = body.len() + 4; // body + CRC
        let mut section = Vec::new();
        section.push(table_id);
        section.push(0xB0 | ((section_length >> 8) as u8 & 0x0F));
        section.push((section_length & 0xFF) as u8);
        section.extend_from_slice(body);
        section.extend_from_slice(&[0, 0, 0, 0]); // dummy CRC
        let mut payload = alloc::vec![0u8]; // pointer_field = 0
        payload.extend_from_slice(&section);
        ts_packet(pid, true, &payload)
    }

    /// PAT body (from section[3]) mapping one program to a PMT PID.
    fn pat_body(program: u16, pmt_pid: u16) -> Vec<u8> {
        alloc::vec![
            (program >> 8) as u8,
            program as u8, // transport_stream_id (reuse)
            0xC1,
            0x00,
            0x00, // version/current, section_number, last_section_number
            (program >> 8) as u8,
            program as u8,
            0xE0 | ((pmt_pid >> 8) as u8 & 0x1F),
            pmt_pid as u8,
        ]
    }

    /// PAT body (from section[3]) mapping several `(program_number, pmt_pid)`
    /// pairs, in order.
    fn pat_body_multi(programs: &[(u16, u16)]) -> Vec<u8> {
        let mut b = alloc::vec![
            0x00, 0x01, // transport_stream_id
            0xC1, 0x00, 0x00, // version/current, section_number, last_section_number
        ];
        for &(program, pmt_pid) in programs {
            b.push((program >> 8) as u8);
            b.push(program as u8);
            b.push(0xE0 | ((pmt_pid >> 8) as u8 & 0x1F));
            b.push(pmt_pid as u8);
        }
        b
    }

    /// PMT body (from section[3]) announcing one elementary stream.
    fn pmt_body(es_pid: u16, stream_type: u8) -> Vec<u8> {
        pmt_body_for(1, es_pid, stream_type)
    }

    fn pmt_body_for(program: u16, es_pid: u16, stream_type: u8) -> Vec<u8> {
        alloc::vec![
            (program >> 8) as u8,
            program as u8,
            0xC1,
            0x00,
            0x00, // version, section/last
            0xE0 | ((es_pid >> 8) as u8 & 0x1F),
            es_pid as u8, // PCR_PID
            0xF0,
            0x00, // program_info_length = 0
            stream_type,
            0xE0 | ((es_pid >> 8) as u8 & 0x1F),
            es_pid as u8, // elementary_PID
            0xF0,
            0x00, // ES_info_length = 0
        ]
    }

    /// A PES packet carrying `es` with an optional PTS.
    fn pes(pts_90khz: Option<u64>, es: &[u8]) -> Vec<u8> {
        let mut p = alloc::vec![0x00, 0x00, 0x01, 0xE0]; // start code + stream_id (video)
        let mut header = Vec::new();
        if let Some(pts) = pts_90khz {
            header.push(0x80); // marker '10'
            header.push(0x80); // PTS_DTS_flags = '10'
            header.push(5); // header_data_length
                            // 5-byte PTS field with '0010' prefix.
            header.push(0x21 | (((pts >> 30) & 0x07) as u8) << 1);
            header.push(((pts >> 22) & 0xFF) as u8);
            header.push(0x01 | (((pts >> 15) & 0x7F) as u8) << 1);
            header.push(((pts >> 7) & 0xFF) as u8);
            header.push(0x01 | ((pts & 0x7F) as u8) << 1);
        } else {
            header.push(0x80);
            header.push(0x00);
            header.push(0);
        }
        let pes_len = header.len() + es.len();
        p.push((pes_len >> 8) as u8);
        p.push((pes_len & 0xFF) as u8);
        p.extend_from_slice(&header);
        p.extend_from_slice(es);
        p
    }

    #[test]
    fn packets_before_the_pmt_keep_the_newest_within_the_bound() {
        let es_pid = 0x0100;
        let packets: Vec<Vec<u8>> = (0..=MAX_PACKETS_BEFORE_PMT)
            .map(|_| ts_packet(es_pid, false, &[0; TS_PACKET_LEN - 4]))
            .collect();
        let mut d = TsDemuxer::new();
        for packet in &packets {
            d.push_packet(packet);
        }
        assert_eq!(d.packets_before_pmt.len(), MAX_PACKETS_BEFORE_PMT);
        assert_eq!(
            d.packets_before_pmt
                .front()
                .map(|held| held.bytes.as_slice()),
            Some(packets[1].as_slice()),
            "the oldest packet is dropped"
        );
    }

    #[test]
    fn a_metadata_pes_stream_is_klv_unless_its_descriptors_name_id3_or_another_format() {
        const PMT_PID: u16 = 0x1000;
        const ES_PID: u16 = 0x0100;
        // metadata_application_format 0xFFFF 'ID3 ', metadata_format 0xFF 'ID3 ', service id 0, flags
        const ID3_METADATA_DESCRIPTOR: &[u8] = &[
            DESC_TAG_METADATA,
            13,
            0xFF,
            0xFF,
            b'I',
            b'D',
            b'3',
            b' ',
            0xFF,
            b'I',
            b'D',
            b'3',
            b' ',
            0x00,
            0x0F,
        ];
        const ID3_REGISTRATION: &[u8] = &[DESC_TAG_REGISTRATION, 4, b'I', b'D', b'3', b' '];
        // (klv, id3)
        let kind = |descriptor: &[u8]| {
            let mut body = pmt_body(ES_PID, STREAM_TYPE_METADATA_PES);
            let es_info_length_at = body.len() - 2;
            body[es_info_length_at + 1] = descriptor.len() as u8;
            body.extend_from_slice(descriptor);
            let mut d = TsDemuxer::new();
            d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, PMT_PID)));
            d.push_packet(&psi_packet(PMT_PID, 0x02, &body));
            (d.is_klv(ES_PID), d.is_id3(ES_PID))
        };
        assert_eq!(kind(&[]), (true, false), "no descriptor");
        assert_eq!(kind(KLV_METADATA_DESCRIPTOR), (true, false));
        assert_eq!(kind(ID3_METADATA_DESCRIPTOR), (false, true));
        assert_eq!(kind(ID3_REGISTRATION), (false, true));
        assert_eq!(
            &ID3_ES_INFO[..],
            [ID3_METADATA_DESCRIPTOR, ID3_REGISTRATION].concat()
        );
    }

    #[test]
    fn demuxes_pat_pmt_and_one_pes() {
        let pmt_pid = 0x1000;
        let es_pid = 0x0100;
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        assert_eq!(d.video_pid(), None, "no PMT yet");
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(es_pid, STREAM_TYPE_H264),
        ));
        assert_eq!(
            d.streams(),
            &[ElementaryStream {
                pid: es_pid,
                stream_type: STREAM_TYPE_H264,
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
            }]
        );
        assert_eq!(d.video_pid(), Some(es_pid));

        // One PES (Annex-B-ish payload) with a PTS, then a second PES start to
        // flush the first.
        let au = [0x00, 0x00, 0x00, 0x01, 0x65, 0xAA, 0xBB];
        d.push_packet(&ts_packet(es_pid, true, &pes(Some(900_000), &au)));
        assert!(
            d.take_units().is_empty(),
            "first PES not flushed until next PES start"
        );
        d.push_packet(&ts_packet(
            es_pid,
            true,
            &pes(Some(901_000), &[0x00, 0x00, 0x01, 0x41]),
        ));
        let units = d.take_units();
        assert_eq!(units.len(), 1, "first PES completed by the second's start");
        assert_eq!(units[0].pid, es_pid);
        assert_eq!(units[0].pts_90khz, Some(900_000));
        assert_eq!(units[0].data, au, "PES header stripped, ES bytes intact");
    }

    // the PMT of `pmt_body` at another version, with the CRC the muxer writes
    fn pmt_version_packet(pmt_pid: u16, es_pid: u16, version: u8, crc: bool) -> Vec<u8> {
        let mut body = pmt_body(es_pid, STREAM_TYPE_H264);
        body[2] = 0xC1 | (version << 1);
        let mut packet = Vec::new();
        super::psi_packet(pmt_pid, 0x02, &body, 1, &mut packet);
        if !crc {
            let last = packet.iter().rposition(|&b| b != 0xFF).expect("a section");
            packet[last] ^= 0xFF;
        }
        packet
    }

    #[test]
    fn a_pmt_version_change_adds_its_pids() {
        let pmt_pid = 0x1000;
        let (first_pid, added_pid) = (0x0100, 0x0200);
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(first_pid, STREAM_TYPE_H264),
        ));
        d.push_packet(&pmt_version_packet(pmt_pid, added_pid, 1, true));
        let pids: Vec<u16> = d.streams().iter().map(|es| es.pid).collect();
        assert_eq!(pids, [first_pid, added_pid]);
    }

    #[test]
    fn only_a_dual_layer_hevc_or_private_stream_is_an_enhancement_layer() {
        let (pmt_pid, es_pid, base_pid) = (0x1000, 0x0100, 0x0200u16);
        let dual_layer = DUAL_LAYER_PROFILES;
        for (stream_type, profile, base_layer_flag, expected) in [
            (STREAM_TYPE_PRIVATE_PES, dual_layer[0], 0, Some(base_pid)),
            (STREAM_TYPE_PRIVATE_PES, dual_layer[1], 0, Some(base_pid)),
            (STREAM_TYPE_H265, dual_layer[1], 0, Some(base_pid)),
            (STREAM_TYPE_H265, dual_layer[1], 1, None),
            (STREAM_TYPE_H265, 5, 0, None),
            (STREAM_TYPE_H265, 8, 0, None),
            (STREAM_TYPE_H264, dual_layer[1], 0, None),
        ] {
            let [pid_high, pid_low] = (base_pid << 3).to_be_bytes();
            let descriptor = [
                DESC_TAG_DOLBY_VISION,
                7,
                1,
                0,
                profile << 1,
                base_layer_flag,
                pid_high,
                pid_low,
                0,
            ];
            let mut body = pmt_body(es_pid, stream_type);
            *body.last_mut().expect("ES_info_length") = descriptor.len() as u8;
            body.extend(descriptor);
            let mut d = TsDemuxer::new();
            d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
            d.push_packet(&psi_packet(pmt_pid, 0x02, &body));
            let [stream] = d.streams() else {
                panic!("{:?}", d.streams());
            };
            let name = alloc::format!("type {stream_type:#x} profile {profile}");
            assert_eq!(stream.dolby_vision_base_pid, expected, "{name}");
            let kept_type = match expected {
                Some(_) => STREAM_TYPE_PRIVATE_PES,
                None => stream_type,
            };
            assert_eq!(stream.stream_type, kept_type, "{name}");
        }
    }

    // `pat_body_multi` at another version, with the CRC the muxer writes
    fn pat_version_packet(programs: &[(u16, u16)], version: u8) -> Vec<u8> {
        let mut body = pat_body_multi(programs);
        body[2] = 0xC1 | (version << 1);
        let mut packet = Vec::new();
        super::psi_packet(PID_PAT, 0x00, &body, 1, &mut packet);
        packet
    }

    #[test]
    fn a_pat_version_change_switches_to_its_program() {
        let (first_pmt_pid, second_pmt_pid) = (0x1000, 0x1001);
        let (first_pid, second_pid) = (0x0100, 0x0200);
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, first_pmt_pid)));
        d.push_packet(&psi_packet(
            first_pmt_pid,
            0x02,
            &pmt_body(first_pid, STREAM_TYPE_H264),
        ));
        d.push_packet(&pat_version_packet(&[(2, second_pmt_pid)], 1));
        d.push_packet(&psi_packet(
            second_pmt_pid,
            0x02,
            &pmt_body_for(2, second_pid, STREAM_TYPE_H264),
        ));
        let pids: Vec<u16> = d.streams().iter().map(|es| es.pid).collect();
        assert_eq!(pids, [second_pid]);
    }

    #[test]
    fn a_pat_version_change_moving_the_pmt_reads_the_new_pmt() {
        let (first_pmt_pid, moved_pmt_pid) = (0x1000, 0x1001);
        let (first_pid, added_pid) = (0x0100, 0x0200);
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, first_pmt_pid)));
        d.push_packet(&psi_packet(
            first_pmt_pid,
            0x02,
            &pmt_body(first_pid, STREAM_TYPE_H264),
        ));
        d.push_packet(&pat_version_packet(&[(1, moved_pmt_pid)], 1));
        d.push_packet(&psi_packet(
            moved_pmt_pid,
            0x02,
            &pmt_body(added_pid, STREAM_TYPE_H264),
        ));
        let pids: Vec<u16> = d.streams().iter().map(|es| es.pid).collect();
        assert_eq!(pids, [first_pid, added_pid]);
    }

    #[test]
    fn a_pmt_version_change_with_a_bad_crc_adds_nothing() {
        let pmt_pid = 0x1000;
        let first_pid = 0x0100;
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(first_pid, STREAM_TYPE_H264),
        ));
        d.push_packet(&pmt_version_packet(pmt_pid, 0x0200, 1, false));
        let pids: Vec<u16> = d.streams().iter().map(|es| es.pid).collect();
        assert_eq!(pids, [first_pid]);
    }

    #[test]
    fn pes_reassembles_across_packets() {
        let pmt_pid = 0x1000;
        let es_pid = 0x0100;
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(es_pid, STREAM_TYPE_H264),
        ));

        // A PES whose ES payload spans two TS packets.
        let part1: Vec<u8> = (0..150u8).collect();
        let part2: Vec<u8> = (0..150u8).map(|x| x ^ 0x55).collect();
        let mut whole = part1.clone();
        whole.extend_from_slice(&part2);
        let pes_bytes = pes(Some(12_345), &whole);
        // Split the PES across two TS packets: first carries the header + part1.
        let split = pes_bytes.len() - part2.len();
        d.push_packet(&ts_packet(es_pid, true, &pes_bytes[..split]));
        d.push_packet(&ts_packet(es_pid, false, &pes_bytes[split..]));
        d.flush();

        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].data, whole, "ES reassembled across TS packets");
        assert_eq!(units[0].pts_90khz, Some(12_345));
    }

    #[test]
    fn oversized_pes_continuation_is_dropped_not_unbounded() {
        // A video PES has no declared length and is delimited only by the next
        // payload-unit-start, so an endless continuation run must be bounded: a
        // continuation that would exceed the cap drops the pending PES rather
        // than growing its buffer without limit.
        let mut d = TsDemuxer::new();
        d.accumulate_pes(0x0100, STREAM_TYPE_H264, 0, &[0u8; 8], true); // open a PES
        assert_eq!(d.pending.len(), 1, "the PES is open");
        let huge = alloc::vec![0u8; MAX_PES_BYTES + 1];
        d.accumulate_pes(0x0100, STREAM_TYPE_H264, 0, &huge, false);
        assert!(
            d.pending.is_empty(),
            "the oversized PES is dropped, not buffered"
        );
    }

    #[test]
    fn ignores_non_sync_and_other_pids() {
        let mut d = TsDemuxer::new();
        d.push_packet(&[0u8; TS_PACKET_LEN]); // bad sync
        d.push_packet(&ts_packet(0x0123, true, &[1, 2, 3])); // unknown PID, no PMT
        assert!(d.take_units().is_empty());
        assert!(d.streams().is_empty());
    }

    #[test]
    fn multi_program_selection_routes_the_active_program() {
        let pmt1 = 0x1000u16;
        let pmt2 = 0x1001u16;
        let es1 = 0x0100u16; // program 1, H.264
        let es2 = 0x0200u16; // program 2, AAC
                             // PAT: a NIT pointer (program 0, skipped) plus programs 1 and 2 on
                             // distinct PMT PIDs, each PMT naming a distinct ES / codec.
        let pat = pat_body_multi(&[(0, 0x0010), (1, pmt1), (2, pmt2)]);
        let build = || {
            let mut d = TsDemuxer::new();
            d.push_packet(&psi_packet(PID_PAT, 0x00, &pat));
            d.push_packet(&psi_packet(pmt1, 0x02, &pmt_body(es1, STREAM_TYPE_H264)));
            d.push_packet(&psi_packet(
                pmt2,
                0x02,
                &pmt_body_for(2, es2, STREAM_TYPE_AAC),
            ));
            d
        };

        // Default: program 1 is active; only its ES shows, only its PES routes.
        let mut d = build();
        assert_eq!(d.streams().len(), 1, "active program's streams only");
        assert_eq!(d.streams()[0].pid, es1);
        assert_eq!(d.streams()[0].stream_type, STREAM_TYPE_H264);
        d.push_packet(&ts_packet(es2, true, &pes(Some(1), &[1, 2, 3]))); // program 2: ignored
        d.push_packet(&ts_packet(es1, true, &pes(Some(2), &[4, 5, 6]))); // program 1: routes
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 1, "only the active program's PES routes");
        assert_eq!(units[0].pid, es1);

        // Select program 2: its AAC ES becomes active and its PES routes.
        let mut d = build();
        d.set_program_number(Some(2));
        assert_eq!(d.streams().len(), 1);
        assert_eq!(d.streams()[0].pid, es2);
        assert_eq!(d.streams()[0].stream_type, STREAM_TYPE_AAC);
        d.push_packet(&ts_packet(es2, true, &pes(Some(1), &[7, 8])));
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].pid, es2);

        // An unknown program number routes nothing.
        let mut d = build();
        d.set_program_number(Some(99));
        assert!(d.streams().is_empty(), "no match = no active program");
        d.push_packet(&ts_packet(es1, true, &pes(Some(1), &[1])));
        d.push_packet(&ts_packet(es2, true, &pes(Some(1), &[2])));
        d.flush();
        assert!(d.take_units().is_empty());

        // programs() lists both real programs; the NIT (program 0) is skipped.
        let progs: Vec<u16> = build().programs().map(|(n, _)| n).collect();
        assert_eq!(progs, alloc::vec![1, 2]);
    }

    #[test]
    fn mux_demux_round_trip() {
        // Mux two H.264 access units with PTS, then demux the TS back to them.
        let au0 = [0u8, 0, 0, 1, 0x65, 0xAA, 0xBB];
        let au1 = [0u8, 0, 0, 1, 0x41, 0xCC];
        let mut mux = TsMuxer::new(STREAM_TYPE_H264);
        let delay = mux.decoder_delay_90khz();
        let mut bytes = mux.push_au(&au0, Some(900_000), None, false);
        bytes.extend(mux.push_au(&au1, Some(903_000), None, false));
        assert_eq!(bytes.len() % TS_PACKET_LEN, 0, "output is whole TS packets");

        let mut d = TsDemuxer::new();
        for pkt in bytes.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 2, "both AUs survive the round trip");
        assert_eq!(units[0].stream_type, STREAM_TYPE_H264);
        assert_eq!(units[0].data, au0, "AU bytes intact");
        assert_eq!(units[0].pts_90khz, Some(900_000 + delay));
        assert_eq!(units[1].data, au1);
        assert_eq!(units[1].pts_90khz, Some(903_000 + delay));
    }

    #[test]
    fn splice_sections_and_heartbeats_reach_the_demuxer() {
        const SPLICE_PID: u16 = 500;
        const HEARTBEAT_TICKS: u64 = 9_000;
        let au = [0u8, 0, 0, 1, 0x65, 0xAA];
        let mut mux = TsMuxer::new(STREAM_TYPE_H264);
        mux.add_splice_stream(SPLICE_PID).expect("a free PID");
        mux.set_splice_null_interval_90khz(HEARTBEAT_TICKS);
        let delay = mux.decoder_delay_90khz();
        let mut bytes = Vec::new();
        // heartbeats fall due at 0 and 9000
        for pts in [0, 4_500, 9_000, 13_500] {
            bytes.extend(mux.push_au(&au, Some(pts), None, false));
        }
        let cue = crate::scte35::splice_null();
        bytes.extend(mux.push_splice_info(&cue, 13_500).expect("a valid section"));

        let mut d = TsDemuxer::new();
        for pkt in bytes.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let sections: Vec<Vec<u8>> = d
            .take_units()
            .into_iter()
            .filter(|unit| unit.stream_type == STREAM_TYPE_SCTE35 && unit.pid == SPLICE_PID)
            .map(|unit| unit.data)
            .collect();
        let shifted_cue =
            crate::scte35::shift_pts_adjustment(&cue, delay as i64).expect("a valid section");
        assert_eq!(sections, [cue.clone(), cue, shifted_cue]);
    }

    #[test]
    fn a_splice_pid_already_in_use_is_refused() {
        let mut mux = TsMuxer::new(STREAM_TYPE_H264);
        assert!(mux.add_splice_stream(MUX_ES_PID).is_err());
        assert!(mux.add_splice_stream(PID_PAT).is_err());
    }

    /// A DVB `service_descriptor` over the given raw provider / name field bytes.
    fn service_desc(provider: &[u8], name: &[u8]) -> Vec<u8> {
        let mut d = alloc::vec![
            DESC_TAG_SERVICE,
            (3 + provider.len() + name.len()) as u8,
            SERVICE_TYPE_TV,
            provider.len() as u8,
        ];
        d.extend_from_slice(provider);
        d.push(name.len() as u8);
        d.extend_from_slice(name);
        d
    }

    /// A one-service SDT body (from section[3]) carrying `desc` as that service's
    /// descriptor loop. `loop_fudge` perturbs the declared loop length, so a test
    /// can declare it past the section end.
    fn sdt_body(desc: &[u8], loop_fudge: i32) -> Vec<u8> {
        let loop_len = (desc.len() as i32 + loop_fudge).max(0) as usize;
        let mut b = alloc::vec![
            0x00,
            0x01, // transport_stream_id
            0xC1,
            0x00,
            0x00, // version/current, section/last
            0x00,
            0x01, // original_network_id
            0xFF, // reserved
            0x00,
            0x01, // service_id = program 1
            0xFC, // reserved + EIT flags
            0x80 | ((loop_len >> 8) as u8 & 0x0F),
            loop_len as u8,
        ];
        b.extend_from_slice(desc);
        b
    }

    /// The service a demuxer reports after a PAT naming program 1 and `sdt`, which
    /// carries a real CRC (the mux's own section writer).
    fn service_of(body: &[u8], table_id: u8, corrupt_crc: bool) -> Option<ServiceInfo> {
        let mut sdt = Vec::new();
        super::psi_packet(PID_SDT, table_id, body, 0, &mut sdt);
        if corrupt_crc {
            // A short PSI payload sits at the tail of its packet (stuffing first),
            // so the section's last CRC byte is the packet's last byte.
            let last = sdt.len() - 1;
            sdt[last] ^= 0xFF;
        }
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, 0x1000)));
        for pkt in sdt.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.service().cloned()
    }

    /// The mux writes the SDT service text and per-stream language descriptors, and
    /// the demux reads both back on the streams they belong to.
    #[test]
    fn sdt_service_and_language_descriptors_round_trip() {
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_AAC]);
        m.set_service("News One", "G2G Broadcasting");
        m.set_stream_language(1, "deu");
        m.set_stream_language(0, "en"); // not three letters: no descriptor
        m.set_stream_language(9, "eng"); // out of range: ignored
        let mut ts = m.push_au_on(0, &[0, 0, 0, 1, 0x65, 0x11], Some(900_000), None, false);
        ts.extend(m.push_au_on(1, &[0xFF, 0xF1, 0x22], Some(901_000), None, false));

        let mut d = TsDemuxer::new();
        for pkt in ts.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        let service = d.service().expect("the SDT named program 1");
        assert_eq!(service.name, "News One");
        assert_eq!(service.provider, "G2G Broadcasting");
        assert_eq!(d.streams()[1].language_code(), Some("deu"));
        assert_eq!(
            d.streams()[0].language,
            None,
            "a two-letter code writes no descriptor"
        );

        // The extra descriptor bytes leave the PMT (and the PES flow) intact.
        d.flush();
        assert_eq!(d.take_units().len(), 2, "both AUs still demux");

        // A program carrying video is a television service; audio-only is radio.
        let sdt = psi_body_of(&ts, PID_SDT).expect("SDT emitted");
        assert_eq!(sdt[15], SERVICE_TYPE_TV, "service_type at the descriptor");
        let mut audio_only = TsMuxer::new(STREAM_TYPE_AAC);
        audio_only.set_service("Radio Two", "");
        let radio = audio_only.push_au(&[0xFF, 0xF1, 0x33], Some(0), None, false);
        let sdt = psi_body_of(&radio, PID_SDT).expect("SDT emitted");
        assert_eq!(sdt[15], SERVICE_TYPE_RADIO);
    }

    /// Each program of a multi-program mux carries its own SDT entry: the
    /// per-program text where it is set, the muxer-wide default elsewhere, and the
    /// demuxer reads every service the SDT names whichever program it routes.
    #[test]
    fn per_program_service_entries_round_trip() {
        let mut m = TsMuxer::with_programs(&[(1, STREAM_TYPE_H264), (2, STREAM_TYPE_AAC)]);
        m.set_service("Network", "G2G");
        assert!(m.set_program_service(2, "Radio Two", "G2G Radio"));
        assert!(
            !m.set_program_service(7, "Nobody", ""),
            "no program 7: the caller learns the service went nowhere"
        );
        let mut ts = m.push_au_on(0, &[0, 0, 0, 1, 0x65, 0x11], Some(900_000), None, false);
        ts.extend(m.push_au_on(1, &[0xFF, 0xF1, 0x22], Some(901_000), None, false));

        let mut d = TsDemuxer::new();
        for pkt in ts.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        let services: Vec<(u16, String, String)> = d
            .services()
            .map(|(n, s)| (n, s.name.clone(), s.provider.clone()))
            .collect();
        assert_eq!(
            services,
            alloc::vec![
                (1, String::from("Network"), String::from("G2G")),
                (2, String::from("Radio Two"), String::from("G2G Radio")),
            ],
            "program 1 takes the default, program 2 its own"
        );
        // Selecting program 2 changes which service is "the" active one, not the
        // set the SDT announced.
        d.set_program_number(Some(2));
        assert_eq!(d.service().map(|s| s.name.as_str()), Some("Radio Two"));
        assert_eq!(d.services().count(), 2);
    }

    /// Without a service the mux writes no SDT at all (nothing to say).
    #[test]
    fn no_service_writes_no_sdt() {
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        let ts = m.push_au(&[0, 0, 0, 1, 0x65, 0x88], Some(0), None, false);
        assert!(psi_body_of(&ts, PID_SDT).is_none());
    }

    /// Malformed or unrelated sections on the SDT PID stay quiet: a section whose
    /// CRC fails, one whose descriptor loop is declared past the section end, one
    /// whose text field runs past its descriptor, and the other-transport-stream
    /// table that shares the PID all report no service rather than garbled text or
    /// a panic. Each case carries a real CRC except the one that must not.
    #[test]
    fn malformed_sdt_sections_are_ignored() {
        let good = sdt_body(&service_desc(b"Prov", b"Name"), 0);
        assert_eq!(
            service_of(&good, TABLE_ID_SDT, false),
            Some(ServiceInfo {
                name: "Name".into(),
                provider: "Prov".into()
            }),
            "the well-formed section parses"
        );

        assert_eq!(
            service_of(&good, TABLE_ID_SDT, true),
            None,
            "a section whose CRC fails is dropped"
        );
        assert_eq!(
            service_of(&good, 0x46, false),
            None,
            "the other-TS SDT is not this stream's service"
        );
        assert_eq!(
            service_of(
                &sdt_body(&service_desc(b"Prov", b"Name"), 8),
                TABLE_ID_SDT,
                false
            ),
            None,
            "a descriptor loop declared past the section end abandons the walk"
        );

        // A provider length running past the descriptor body.
        let mut overrun = service_desc(b"Prov", b"Name");
        overrun[3] = 200;
        assert_eq!(
            service_of(&sdt_body(&overrun, 0), TABLE_ID_SDT, false),
            None
        );

        // A DVB character-table selection byte this parser will not decode: that
        // field comes back empty rather than mis-decoded, the other still decodes.
        let charset = service_of(
            &sdt_body(&service_desc(b"Prov", &[0x05, b'X', b'Y']), 0),
            TABLE_ID_SDT,
            false,
        )
        .expect("the section itself is well formed");
        assert_eq!(charset.provider, "Prov");
        assert!(charset.name.is_empty(), "the non-default table is skipped");

        // Degenerate descriptor loops return None rather than panicking.
        assert_eq!(parse_service_descriptor(&[]), None);
        assert_eq!(
            parse_service_descriptor(&[DESC_TAG_SERVICE, 40, 0x01]),
            None
        );
        assert_eq!(parse_iso639_language(&[DESC_TAG_ISO639, 40, b'e']), None);
        assert_eq!(
            parse_iso639_language(&[DESC_TAG_ISO639, 4, b'1', b'2', b'3', 0]),
            None,
            "a code that is not letters is not a language"
        );
    }

    #[test]
    fn large_psi_section_spans_multiple_packets() {
        // A section too big for one TS payload (e.g. a PMT with many streams)
        // must span whole packets, PUSI only on the first, rather than
        // underflowing the adaptation-field length.
        let body = alloc::vec![0xABu8; 400];
        let mut out = Vec::new();
        let next_cc = super::psi_packet(MUX_PMT_PID, 0x02, &body, 5, &mut out);
        assert_eq!(out.len() % TS_PACKET_LEN, 0, "emits whole packets");
        let packets = out.len() / TS_PACKET_LEN;
        assert!(
            packets >= 3,
            "400-byte body spans 3+ packets, got {packets}"
        );
        assert_eq!(out[1] & 0x40, 0x40, "first packet carries PUSI");
        assert_eq!(
            out[TS_PACKET_LEN + 1] & 0x40,
            0x00,
            "continuation clears PUSI"
        );
        assert_eq!(
            next_cc,
            (5 + packets as u8) & 0x0F,
            "cc advances per packet"
        );
    }

    #[test]
    fn pat_pmt_reemitted_on_interval() {
        // PAT TS packets in a byte stream (sync 0x47, PID == PID_PAT).
        fn pat_count(ts: &[u8]) -> usize {
            ts.chunks(TS_PACKET_LEN)
                .filter(|p| {
                    p.len() == TS_PACKET_LEN
                        && p[0] == 0x47
                        && (((p[1] as u16 & 0x1F) << 8) | p[2] as u16) == PID_PAT
                })
                .count()
        }
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        m.set_table_interval_90khz(90 * 100); // 100 ms cadence
        let au = alloc::vec![0u8, 0, 0, 1, 0x65, 0x88]; // a minimal IDR-ish AU

        let out0 = m.push_au(&au, Some(0), None, false);
        assert_eq!(pat_count(&out0), 1, "PAT emitted up front");
        let out1 = m.push_au(&au, Some(90 * 50), None, false); // +50 ms: under the interval
        assert_eq!(pat_count(&out1), 0, "no PAT before the interval elapses");
        let out2 = m.push_au(&au, Some(90 * 150), None, false); // 150 ms since last emit: due
        assert_eq!(pat_count(&out2), 1, "PAT re-emitted after the interval");
    }

    #[test]
    fn table_interval_zero_emits_tables_once() {
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        m.set_table_interval_90khz(0);
        let au = alloc::vec![0u8, 0, 0, 1, 0x65, 0x88];
        let _ = m.push_au(&au, Some(0), None, false);
        let later = m.push_au(&au, Some(90 * 10_000), None, false); // 10 s later
        let pats = later
            .chunks(TS_PACKET_LEN)
            .filter(|p| {
                p.len() == TS_PACKET_LEN && (((p[1] as u16 & 0x1F) << 8) | p[2] as u16) == PID_PAT
            })
            .count();
        assert_eq!(pats, 0, "a zero cadence emits the tables only once");
    }

    #[test]
    fn opus_descriptors_parse_and_reject_malformed() {
        // registration 'Opus' + extension channel code 1 (mono).
        let channels = |desc: &[u8]| parse_opus_descriptors(desc).map(|config| config.channels);
        let desc = [0x05, 4, b'O', b'p', b'u', b's', 0x7F, 2, 0x80, 1];
        assert_eq!(channels(&desc), Some(1));
        // registration alone defaults to stereo; dual-mono code 0 maps to 2.
        assert_eq!(channels(&[0x05, 4, b'O', b'p', b'u', b's']), Some(2));
        let dual = [0x05, 4, b'O', b'p', b'u', b's', 0x7F, 2, 0x80, 0];
        assert_eq!(channels(&dual), Some(2));
        // no 'Opus' registration: not Opus. Truncated descriptor: fails to None.
        assert_eq!(parse_opus_descriptors(&[0x7F, 2, 0x80, 2]), None);
        assert_eq!(parse_opus_descriptors(&[0x05, 40, b'O']), None);
    }

    #[test]
    fn opus_channel_config_codes_above_0x80_name_the_layout() {
        let layout = |code: u8, extension: &[u8]| {
            opus_channel_config(code, extension).map(|config| {
                (
                    config.channels,
                    config.mapping_family,
                    config.stream_count,
                    config.coupled_count,
                    config.mapping[..usize::from(config.channels)].to_vec(),
                )
            })
        };
        // dual mono as two uncoupled streams
        assert_eq!(layout(0x80, &[]), Some((2, 255, 2, 0, alloc::vec![0, 1])));
        // six channels, one uncoupled stream each
        assert_eq!(
            layout(0x86, &[]),
            Some((6, 1, 6, 0, alloc::vec![0, 1, 2, 3, 4, 5]))
        );
        // three channels in family 255: two streams, one coupled, mapping 2 0 1
        // packed in 2, 2 and 3 x 3 bits
        let extended = [3, 255, 0b0101_0100, 0b0000_1000];
        assert_eq!(
            layout(0x81, &extended),
            Some((3, 255, 2, 1, alloc::vec![2, 0, 1]))
        );
        assert_eq!(layout(0x81, &[0, 255]), None, "zero channels");
        assert_eq!(layout(0x89, &[]), None, "undefined code");
    }

    /// The muxer's Opus stream demuxes as Opus: the PMT entry carries the
    /// registration + channel descriptors and each packet comes back out of its
    /// control header intact.
    #[test]
    fn opus_mux_round_trips_descriptors_and_control_header() {
        let mut m = TsMuxer::new(STREAM_TYPE_PRIVATE_PES);
        m.set_stream_opus(0, 1);
        let packet: Vec<u8> = (0..300u32).map(|i| i as u8).collect(); // au_size over one 0xFF run
        let ts = m.push_au(&packet, Some(0), None, true);
        let mut d = TsDemuxer::new();
        for pkt in ts.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(d.opus_channels(units[0].pid), Some(1));
        assert_eq!(opus_ts_packets(&units[0].data), [packet.as_slice()]);
    }

    #[test]
    fn opus_ts_control_headers_unwrap_and_bound() {
        // Two AUs: sizes 3 and 2, no trim, no extension (header 0x7FE0).
        let pes = [0x7F, 0xE0, 3, 9, 9, 9, 0x7F, 0xE0, 2, 8, 8];
        let pkts = opus_ts_packets(&pes);
        assert_eq!(pkts.len(), 2);
        assert_eq!(pkts[0], &[9, 9, 9]);
        assert_eq!(pkts[1], &[8, 8]);
        // au_size overrunning the payload drops the tail, keeps the first AU.
        let overrun = [0x7F, 0xE0, 3, 9, 9, 9, 0x7F, 0xE0, 200, 1];
        assert_eq!(opus_ts_packets(&overrun).len(), 1);
        // a 0xFF size-run that never terminates must not loop or panic.
        assert!(opus_ts_packets(&[0x7F, 0xE0, 0xFF, 0xFF, 0xFF]).is_empty());
        // start/end trim fields are skipped to reach the AU.
        let trimmed = [0x7F, 0xF8, 2, 0, 10, 0, 20, 5, 5];
        let p = opus_ts_packets(&trimmed);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0], &[5, 5]);
    }

    /// Decode the PCR base (90 kHz) from the first TS packet on `pid` that carries
    /// one in its adaptation field, or `None` if none does.
    fn find_pcr(ts: &[u8], pid: u16) -> Option<u64> {
        for p in ts.chunks(TS_PACKET_LEN) {
            if p.len() != TS_PACKET_LEN || p[0] != SYNC_BYTE {
                continue;
            }
            let ppid = (((p[1] & 0x1F) as u16) << 8) | p[2] as u16;
            let afc = (p[3] >> 4) & 0x03;
            if ppid != pid || afc & 0x02 == 0 || p[4] == 0 || p[5] & 0x10 == 0 {
                continue;
            }
            return Some(
                ((p[6] as u64) << 25)
                    | ((p[7] as u64) << 17)
                    | ((p[8] as u64) << 9)
                    | ((p[9] as u64) << 1)
                    | ((p[10] as u64) >> 7),
            );
        }
        None
    }

    /// The PSI section body (from section[3], minus the trailing CRC) of the first
    /// section-start packet on `pid` in a muxed byte stream.
    fn psi_body_of(ts: &[u8], pid: u16) -> Option<Vec<u8>> {
        for p in ts.chunks(TS_PACKET_LEN) {
            if p.len() != TS_PACKET_LEN || p[0] != SYNC_BYTE || p[1] & 0x40 == 0 {
                continue;
            }
            if ((((p[1] & 0x1F) as u16) << 8) | p[2] as u16) != pid {
                continue;
            }
            let off = if (p[3] >> 4) & 0x02 != 0 {
                5 + p[4] as usize
            } else {
                4
            };
            let payload = &p[off..];
            let section = &payload[1 + payload[0] as usize..]; // skip pointer_field
            let section_length = (((section[1] & 0x0F) as usize) << 8) | section[2] as usize;
            return Some(section[3..3 + section_length - 4].to_vec());
        }
        None
    }

    /// The `(program_number, pmt_pid)` pairs a PAT body names.
    fn pat_programs(body: &[u8]) -> Vec<(u16, u16)> {
        body[5..]
            .chunks(4)
            .map(|c| {
                (
                    ((c[0] as u16) << 8) | c[1] as u16,
                    (((c[2] & 0x1F) as u16) << 8) | c[3] as u16,
                )
            })
            .collect()
    }

    /// A PMT body's program number, PCR_PID and `(stream_type, elementary_PID)`
    /// list. Assumes program_info_length 0 (what the muxer writes).
    fn pmt_entries(body: &[u8]) -> (u16, u16, Vec<(u8, u16)>) {
        let number = ((body[0] as u16) << 8) | body[1] as u16;
        let pcr_pid = (((body[5] & 0x1F) as u16) << 8) | body[6] as u16;
        let streams = body[9..]
            .chunks(5)
            .map(|c| (c[0], (((c[1] & 0x1F) as u16) << 8) | c[2] as u16))
            .collect();
        (number, pcr_pid, streams)
    }

    /// Every PID in a muxed byte stream paired with its continuity-counter run.
    fn cc_runs(ts: &[u8]) -> Vec<(u16, Vec<u8>)> {
        let mut runs: Vec<(u16, Vec<u8>)> = Vec::new();
        for p in ts.chunks(TS_PACKET_LEN) {
            let pid = (((p[1] & 0x1F) as u16) << 8) | p[2] as u16;
            let cc = p[3] & 0x0F;
            match runs.iter_mut().find(|(q, _)| *q == pid) {
                Some((_, v)) => v.push(cc),
                None => runs.push((pid, alloc::vec![cc])),
            }
        }
        runs
    }

    /// A two-program muxer: program 1 carries H.264 + AAC, program 2 a second
    /// H.264 stream. Access units are pushed by global stream index.
    fn two_program_ts() -> Vec<u8> {
        let mut m = TsMuxer::with_programs(&[
            (1, STREAM_TYPE_H264),
            (1, STREAM_TYPE_AAC),
            (2, STREAM_TYPE_H264),
        ]);
        let mut ts = m.push_au_on(0, &[0, 0, 0, 1, 0x65, 0x11], Some(900_000), None, false);
        ts.extend(m.push_au_on(1, &[0xFF, 0xF1, 0x22], Some(901_000), None, false));
        ts.extend(m.push_au_on(2, &[0, 0, 0, 1, 0x65, 0x33], Some(902_000), None, false));
        ts.extend(m.push_au_on(0, &[0, 0, 0, 1, 0x41, 0x44], Some(903_000), None, false));
        ts.extend(m.push_au_on(2, &[0, 0, 0, 1, 0x41, 0x55], Some(904_000), None, false));
        ts
    }

    #[test]
    fn multi_program_tables_name_each_program_separately() {
        let ts = two_program_ts();

        // The PAT names both programs, each on its own PMT PID.
        let pat = psi_body_of(&ts, PID_PAT).expect("PAT emitted");
        assert_eq!(
            pat_programs(&pat),
            alloc::vec![(1, MUX_PMT_PID), (2, MUX_PMT_PID + 1)]
        );

        // Each PMT lists only its own streams, with that program's first stream
        // as PCR_PID.
        let pmt1 = psi_body_of(&ts, MUX_PMT_PID).expect("program 1 PMT");
        assert_eq!(
            pmt_entries(&pmt1),
            (
                1,
                MUX_ES_PID,
                alloc::vec![
                    (STREAM_TYPE_H264, MUX_ES_PID),
                    (STREAM_TYPE_AAC, MUX_ES_PID + 1)
                ]
            )
        );
        let pmt2 = psi_body_of(&ts, MUX_PMT_PID + 1).expect("program 2 PMT");
        assert_eq!(
            pmt_entries(&pmt2),
            (
                2,
                MUX_ES_PID + 2,
                alloc::vec![(STREAM_TYPE_H264, MUX_ES_PID + 2)]
            )
        );

        // A PCR rides each program's PCR_PID, and no other stream.
        assert!(find_pcr(&ts, MUX_ES_PID).is_some(), "program 1 PCR");
        assert!(find_pcr(&ts, MUX_ES_PID + 2).is_some(), "program 2 PCR");
        assert!(
            find_pcr(&ts, MUX_ES_PID + 1).is_none(),
            "the audio stream is not a PCR_PID"
        );

        // Continuity counters run per PID, each starting at 0.
        for (pid, run) in cc_runs(&ts) {
            let want: Vec<u8> = (0..run.len() as u8).map(|i| i & 0x0F).collect();
            assert_eq!(run, want, "cc sequential on pid {pid:#x}");
        }
    }

    #[test]
    fn multi_program_mux_round_trips_per_program() {
        let ts = two_program_ts();
        let demux_program = |n: u16| {
            let mut d = TsDemuxer::new();
            d.set_program_number(Some(n));
            for pkt in ts.chunks(TS_PACKET_LEN) {
                d.push_packet(pkt);
            }
            d.flush();
            d.take_units()
        };

        // The AUs recovered on one PID, in stream order (units complete across
        // PIDs in reassembly order, so compare per PID).
        let on = |units: &[EsUnit], pid: u16| -> Vec<Vec<u8>> {
            units
                .iter()
                .filter(|u| u.pid == pid)
                .map(|u| u.data.clone())
                .collect()
        };

        // Program 1: both its streams, program 2's AUs filtered out.
        let p1 = demux_program(1);
        assert_eq!(p1.len(), 3, "program 1 carries three AUs");
        assert_eq!(
            on(&p1, MUX_ES_PID),
            alloc::vec![
                alloc::vec![0, 0, 0, 1, 0x65, 0x11],
                alloc::vec![0, 0, 0, 1, 0x41, 0x44]
            ]
        );
        assert_eq!(
            on(&p1, MUX_ES_PID + 1),
            alloc::vec![alloc::vec![0xFF, 0xF1, 0x22]]
        );

        // Program 2: only its own H.264 stream.
        let p2 = demux_program(2);
        assert_eq!(p2.len(), 2, "program 2 carries two AUs");
        assert_eq!(
            on(&p2, MUX_ES_PID + 2),
            alloc::vec![
                alloc::vec![0, 0, 0, 1, 0x65, 0x33],
                alloc::vec![0, 0, 0, 1, 0x41, 0x55]
            ]
        );
    }

    fn first_pts(ts: &[u8], pid: u16) -> Option<u64> {
        let mut d = TsDemuxer::new();
        for pkt in ts.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        d.take_units()
            .into_iter()
            .find(|u| u.pid == pid)
            .and_then(|u| u.pts_90khz)
    }

    #[test]
    fn written_pts_carries_the_decoder_delay_and_pcr_is_the_input_clock() {
        let au = alloc::vec![0u8, 0, 0, 1, 0x65, 0x88];
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        let delay = m.decoder_delay_90khz();
        let out = m.push_au(&au, Some(900_000), None, false);
        assert_eq!(
            out.len() % TS_PACKET_LEN,
            0,
            "PCR packet is still 188 bytes"
        );
        assert_eq!(
            find_pcr(&out, MUX_ES_PID),
            Some(900_000),
            "PCR is the input clock"
        );
        assert_eq!(first_pts(&out, MUX_ES_PID), Some(900_000 + delay));
        // A PTS under the delay no longer saturates the PCR at 0.
        let mut m2 = TsMuxer::new(STREAM_TYPE_H264);
        let out2 = m2.push_au(&au, Some(100), None, false);
        assert_eq!(find_pcr(&out2, MUX_ES_PID), Some(100));
        assert_eq!(first_pts(&out2, MUX_ES_PID), Some(100 + delay));
    }

    #[test]
    fn pcr_cadence_follows_the_interval() {
        let au = alloc::vec![0u8, 0, 0, 1, 0x65, 0x88];
        // Default interval (3600): AUs exactly 3600 ticks apart each carry a PCR.
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        assert!(find_pcr(&m.push_au(&au, Some(3600), None, false), MUX_ES_PID).is_some());
        assert!(find_pcr(&m.push_au(&au, Some(7200), None, false), MUX_ES_PID).is_some());

        // A huge interval: only the first PTS'd AU carries a PCR.
        let mut big = TsMuxer::new(STREAM_TYPE_H264);
        big.set_pcr_interval_90khz(u64::MAX);
        assert!(find_pcr(&big.push_au(&au, Some(0), None, false), MUX_ES_PID).is_some());
        assert!(find_pcr(&big.push_au(&au, Some(1_000_000), None, false), MUX_ES_PID).is_none());
    }

    #[test]
    fn audio_stream_never_carries_pcr() {
        // Stream 1 (audio) is not the PCR_PID, so its packets carry no PCR.
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_AAC]);
        let adts = alloc::vec![0xFFu8, 0xF1, 0x00, 0x00];
        let out = m.push_au_on(1, &adts, Some(900_000), None, false);
        assert!(find_pcr(&out, MUX_ES_PID + 1).is_none());
    }

    fn packet_pid(p: &[u8]) -> u16 {
        (((p[1] & 0x1F) as u16) << 8) | p[2] as u16
    }

    fn adaptation_flags(p: &[u8]) -> Option<u8> {
        let has_adaptation = p[3] & AFC_ADAPTATION_ONLY != 0;
        (has_adaptation && p[4] > 0).then_some(p[5])
    }

    fn packet_pcr_27mhz(p: &[u8]) -> Option<u64> {
        adaptation_flags(p).filter(|f| f & AF_FLAG_PCR != 0)?;
        let base = ((p[6] as u64) << 25)
            | ((p[7] as u64) << 17)
            | ((p[8] as u64) << 9)
            | ((p[9] as u64) << 1)
            | ((p[10] as u64) >> 7);
        let extension = (((p[10] & 0x01) as u64) << 8) | p[11] as u64;
        Some(base * SYSTEM_CLOCK_TICKS_PER_90KHZ + extension)
    }

    fn count_pid(ts: &[u8], pid: u16) -> usize {
        ts.chunks(TS_PACKET_LEN)
            .filter(|p| packet_pid(p) == pid)
            .count()
    }

    const TINY_IDR: [u8; 6] = [0, 0, 0, 1, 0x65, 0x88];
    const TINY_ADTS: [u8; 4] = [0xFF, 0xF1, 0x00, 0x00];
    const FRAME_PERIOD_90KHZ: u64 = 3_600;

    #[test]
    fn tables_repeat_on_the_default_100_ms_cadence() {
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        let half_cadence = DEFAULT_TABLE_INTERVAL_90KHZ / 2;
        let mut ts = Vec::new();
        for i in 0..5 {
            ts.extend(m.push_au(&TINY_IDR, Some(i * half_cadence), None, false));
        }
        assert_eq!(count_pid(&ts, PID_PAT), 3, "PAT at 0, 100 and 200 ms");
        assert_eq!(count_pid(&ts, MUX_PMT_PID), 3, "the PMT rides with it");
    }

    #[test]
    fn sdt_repeats_on_its_own_cadence() {
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        m.set_service("News One", "G2G");
        let table_interval = 9_000;
        m.set_table_interval_90khz(table_interval);
        m.set_si_interval_90khz(2 * table_interval);
        let mut ts = Vec::new();
        for i in 0..9 {
            ts.extend(m.push_au(&TINY_IDR, Some(i * table_interval / 2), None, false));
        }
        assert_eq!(count_pid(&ts, PID_PAT), 5, "PAT every table interval");
        assert_eq!(count_pid(&ts, PID_SDT), 3, "SDT every second one");
    }

    #[test]
    fn the_pcr_reader_reads_back_the_written_pcr() {
        const PCR_27MHZ: u64 = ((1 << 33) - 1) * SYSTEM_CLOCK_TICKS_PER_90KHZ + 299;
        let mut written = Vec::new();
        write_pcr(PCR_27MHZ, &mut written);
        let mut packet = [0xFFu8; TS_PACKET_LEN];
        packet[..4].copy_from_slice(&[SYNC_BYTE, 0x01, 0x00, AFC_ADAPTATION_ONLY]);
        packet[4] = (TS_PACKET_LEN - 5) as u8;
        packet[5] = AF_FLAG_PCR;
        packet[6..6 + PCR_FIELD_LEN].copy_from_slice(&written);
        assert_eq!(
            packet_pcr(&packet).map(|pcr| pcr.pcr_27mhz),
            Some(PCR_27MHZ)
        );
    }

    #[test]
    fn pcr_only_packet_leads_an_audio_pes_without_advancing_the_counter() {
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_AAC]);
        let ts = m.push_au_on(1, &TINY_ADTS, Some(0), None, false);
        let after_tables: Vec<&[u8]> = ts
            .chunks(TS_PACKET_LEN)
            .filter(|p| packet_pid(p) != PID_PAT && packet_pid(p) != MUX_PMT_PID)
            .collect();
        let pcr_only = after_tables[0];
        assert_eq!(packet_pid(pcr_only), MUX_ES_PID, "on the PCR_PID");
        assert_eq!(pcr_only[3] & 0x30, AFC_ADAPTATION_ONLY, "no payload");
        assert_eq!(
            pcr_only[4] as usize,
            TS_PAYLOAD_MAX - 1,
            "AF fills the packet"
        );
        assert_eq!(packet_pcr_27mhz(pcr_only), Some(0));
        assert_eq!(
            packet_pid(after_tables[1]),
            MUX_ES_PID + 1,
            "then the audio"
        );

        // Video first: the PCR-only packet repeats the video PID's counter, and
        // the next video payload continues from it.
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_AAC]);
        let mut ts = m.push_au_on(0, &TINY_IDR, Some(0), None, false);
        ts.extend(m.push_au_on(1, &TINY_ADTS, Some(FRAME_PERIOD_90KHZ), None, false));
        ts.extend(m.push_au_on(0, &TINY_IDR, Some(FRAME_PERIOD_90KHZ + 1), None, false));
        let video: Vec<&[u8]> = ts
            .chunks(TS_PACKET_LEN)
            .filter(|p| packet_pid(p) == MUX_ES_PID)
            .collect();
        assert_eq!(video.len(), 3);
        assert_eq!(video[1][3] & 0x30, AFC_ADAPTATION_ONLY);
        let counters: Vec<u8> = video.iter().map(|p| p[3] & 0x0F).collect();
        assert_eq!(counters, alloc::vec![0, 0, 1]);
    }

    #[test]
    fn random_access_indicator_marks_keyframes_only() {
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        let big_idr = alloc::vec![0x65u8; 2 * TS_PACKET_LEN];
        let key = m.push_au(&big_idr, Some(0), None, true);
        let key_es: Vec<&[u8]> = key
            .chunks(TS_PACKET_LEN)
            .filter(|p| packet_pid(p) == MUX_ES_PID)
            .collect();
        assert!(key_es.len() > 1);
        assert_eq!(
            adaptation_flags(key_es[0]).map(|f| f & AF_FLAG_RANDOM_ACCESS),
            Some(AF_FLAG_RANDOM_ACCESS)
        );
        assert!(key_es[1..]
            .iter()
            .all(|p| adaptation_flags(p).unwrap_or(0) & AF_FLAG_RANDOM_ACCESS == 0));

        let delta = m.push_au(&TINY_IDR, Some(10), None, false);
        assert!(delta
            .chunks(TS_PACKET_LEN)
            .all(|p| adaptation_flags(p).unwrap_or(0) & AF_FLAG_RANDOM_ACCESS == 0));
        assert!(find_pcr(&delta, MUX_ES_PID).is_none(), "PCR not due yet");
        // A keyframe on the PCR_PID carries a PCR whatever the cadence says.
        let keyframe = m.push_au(&TINY_IDR, Some(20), None, true);
        assert_eq!(find_pcr(&keyframe, MUX_ES_PID), Some(20));

        // Teletext packets never carry an adaptation field beside payload.
        let mut teletext = TsMuxer::with_streams(&[STREAM_TYPE_PRIVATE_PES]);
        teletext.set_stream_teletext(
            0,
            TeletextService {
                language: *b"eng",
                teletext_type: 0x02,
                magazine: 8,
                page: 0x88,
            },
        );
        let ts = teletext.push_au(&[0x10; TS_PAYLOAD_MAX], Some(0), None, true);
        assert!(ts
            .chunks(TS_PACKET_LEN)
            .all(|p| adaptation_flags(p).unwrap_or(0) & AF_FLAG_RANDOM_ACCESS == 0));
    }

    const TEST_BITRATE: u64 = 1_000_000;

    // also returns the byte offset of the last AU's first PES packet
    fn cbr_run() -> (TsMuxer, Vec<u8>, usize) {
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        m.set_bitrate(TEST_BITRATE);
        m.set_table_interval_90khz(0);
        m.set_si_interval_90khz(0);
        let mut ts = Vec::new();
        let mut last_pes = 0;
        for i in 0..=25 {
            let out = m.push_au(&TINY_IDR, Some(i * FRAME_PERIOD_90KHZ), None, false);
            let first_es = out
                .chunks(TS_PACKET_LEN)
                .position(|p| packet_pid(p) == MUX_ES_PID && p[1] & PUSI_FLAG != 0)
                .expect("the AU's PES");
            last_pes = ts.len() + first_es * TS_PACKET_LEN;
            ts.extend(out);
        }
        (m, ts, last_pes)
    }

    #[test]
    fn constant_bitrate_output_size_follows_the_bitrate() {
        let (m, ts, last_pes) = cbr_run();
        let duration_90khz = 25 * FRAME_PERIOD_90KHZ;
        let expected = (TEST_BITRATE * duration_90khz / 90_000 / 8) as usize;
        assert!(
            (expected..expected + TS_PACKET_LEN).contains(&last_pes),
            "{last_pes} bytes before the AU at {duration_90khz} ticks, expected {expected}"
        );
        assert!(count_pid(&ts, PID_NULL) > 0, "null packets pad the gaps");
        for null in ts
            .chunks(TS_PACKET_LEN)
            .filter(|p| packet_pid(p) == PID_NULL)
        {
            assert_eq!(null[3], AFC_PAYLOAD_ONLY, "payload only, counter 0");
            assert!(null[4..].iter().all(|&b| b == NULL_PAYLOAD_BYTE));
        }
        assert_eq!(m.decoder_delay_90khz(), CBR_DECODER_DELAY_90KHZ);
        assert_eq!(first_pts(&ts, MUX_ES_PID), Some(CBR_DECODER_DELAY_90KHZ));
    }

    #[test]
    fn constant_bitrate_pcr_follows_the_byte_clock() {
        let (_, ts, _) = cbr_run();
        let pcrs: Vec<(usize, u64)> = ts
            .chunks(TS_PACKET_LEN)
            .enumerate()
            .filter_map(|(i, p)| packet_pcr_27mhz(p).map(|pcr| (i * TS_PACKET_LEN, pcr)))
            .collect();
        let ticks_per_byte = |bytes: usize| {
            (bytes as u128 * BITS_PER_BYTE * SYSTEM_CLOCK_HZ / TEST_BITRATE as u128) as u64
        };
        let packet_ticks = ticks_per_byte(TS_PACKET_LEN);
        let interval = DEFAULT_PCR_INTERVAL_90KHZ * SYSTEM_CLOCK_TICKS_PER_90KHZ;
        assert!(pcrs.len() > 20, "{} PCRs", pcrs.len());
        assert_eq!(pcrs[0].1, ticks_per_byte(pcrs[0].0 + PCR_BYTE_OFFSET));
        for pair in pcrs.windows(2) {
            let ((first_at, first), (next_at, next)) = (pair[0], pair[1]);
            let by_bytes = ticks_per_byte(next_at - first_at);
            assert!(
                next.abs_diff(first + by_bytes) <= 1,
                "PCR {next} off the byte clock"
            );
            assert!(
                next - first <= interval + packet_ticks,
                "PCR gap {}",
                next - first
            );
        }
    }

    #[test]
    fn a_stream_over_the_bitrate_still_muxes() {
        const SLOW_BITRATE: u64 = 100_000;
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        m.set_bitrate(SLOW_BITRATE);
        let big = alloc::vec![0x41u8; 10_000];
        let mut ts = Vec::new();
        for i in 0..10 {
            ts.extend(m.push_au(&big, Some(i * FRAME_PERIOD_90KHZ), None, false));
        }
        assert_eq!(ts.len() % TS_PACKET_LEN, 0);
        let mut d = TsDemuxer::new();
        for pkt in ts.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 10, "every AU muxed");
        assert!(units.iter().all(|u| u.data == big));
        assert_eq!(
            units[9].pts_90khz,
            Some(9 * FRAME_PERIOD_90KHZ + CBR_DECODER_DELAY_90KHZ)
        );
    }

    #[test]
    fn identity_knobs_reach_the_written_tables() {
        const TRANSPORT_STREAM_ID: u16 = 0x1234;
        const ORIGINAL_NETWORK_ID: u16 = 0x5678;
        const VERSION: u8 = 7;
        const ES_START: u16 = 0x0200;
        const PMT_START: u16 = 0x0300;
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_AAC]);
        m.set_service("News One", "G2G");
        m.set_transport_stream_id(TRANSPORT_STREAM_ID);
        m.set_original_network_id(ORIGINAL_NETWORK_ID);
        m.set_tables_version(VERSION).unwrap();
        m.set_pid_bases(ES_START, PMT_START).unwrap();
        let ts = m.push_au(&TINY_IDR, Some(0), None, false);
        let version_byte = PSI_CURRENT_NEXT_RESERVED | (VERSION << 1);

        let pat = psi_body_of(&ts, PID_PAT).expect("PAT");
        assert_eq!(&pat[..2], &TRANSPORT_STREAM_ID.to_be_bytes());
        assert_eq!(pat[2], version_byte);
        assert_eq!(pat_programs(&pat), alloc::vec![(1, PMT_START)]);

        let pmt = psi_body_of(&ts, PMT_START).expect("PMT on the moved PID");
        assert_eq!(pmt[2], version_byte);
        assert_eq!(
            pmt_entries(&pmt),
            (
                1,
                ES_START,
                alloc::vec![
                    (STREAM_TYPE_H264, ES_START),
                    (STREAM_TYPE_AAC, ES_START + 1)
                ]
            )
        );

        let sdt = psi_body_of(&ts, PID_SDT).expect("SDT");
        assert_eq!(
            &sdt[..2],
            &TRANSPORT_STREAM_ID.to_be_bytes(),
            "matches the PAT"
        );
        assert_eq!(sdt[2], version_byte);
        assert_eq!(&sdt[5..7], &ORIGINAL_NETWORK_ID.to_be_bytes());
        assert_eq!(count_pid(&ts, ES_START), 1, "the PES rides the moved PID");
    }

    #[test]
    fn colliding_or_out_of_range_pids_are_rejected() {
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_AAC, STREAM_TYPE_AAC]);
        assert!(
            m.set_pid_bases(0x0100, 0x0102).is_err(),
            "ES 0x100..0x102 hits the PMT"
        );
        assert!(m.set_pid_bases(0x0100, 0x00FF).is_ok());
        assert!(m.set_pid_bases(0x1FFD, 0x1000).is_err(), "runs past 0x1FFE");
        assert!(
            m.set_pid_bases(0x000F, 0x1000).is_err(),
            "below the PSI range"
        );
        assert!(
            m.set_pid_bases(0x0010, 0x1000).is_err(),
            "covers the SDT PID"
        );
        assert!(m.set_tables_version(MAX_TABLES_VERSION + 1).is_err());
    }

    #[test]
    fn pes_header_pts_only_and_pts_dts_headers() {
        // PTS-only: optional-header marker '10', PTS_DTS_flags '10', one 5-byte field.
        let pts_only = pes_header(0xE0, 1, Some(6000), None);
        assert_eq!(pts_only[6] & 0xC0, 0x80, "optional-header marker '10'");
        assert_eq!(pts_only[7] >> 6, 0b10, "PTS_DTS_flags = '10'");
        assert_eq!(pts_only[8], 5, "one 5-byte timestamp field");
        // A DTS equal to the PTS adds nothing: still PTS-only.
        let equal = pes_header(0xE0, 1, Some(6000), Some(6000));
        assert_eq!(equal[7] >> 6, 0b10);
        assert_eq!(equal[8], 5);
        // A distinct DTS: flags '11', two 5-byte fields decoding to PTS then DTS.
        let both = pes_header(0xE0, 1, Some(6000), Some(3600));
        assert_eq!(both[7] >> 6, 0b11, "PTS_DTS_flags = '11'");
        assert_eq!(both[8], 10, "two 5-byte timestamp fields");
        assert_eq!(decode_timestamp(&both[9..14]), 6000);
        assert_eq!(decode_timestamp(&both[14..19]), 3600);
    }

    #[test]
    fn pes_timestamps_outside_the_header_length_are_not_read() {
        const ES: [u8; 10] = [0x21, 0, 1, 0, 1, 0x21, 0, 1, 0, 1];
        let mut pts_flag_no_field = alloc::vec![0x00, 0x00, 0x01, 0xE0, 0, 0, 0x80, 0x80, 0];
        pts_flag_no_field.extend_from_slice(&ES);
        assert_eq!(
            parse_pes_header(&pts_flag_no_field),
            (None, None, &ES[..]),
            "a PTS flag with an empty header"
        );

        let mut both_flags_one_field = pes_header(0xE0, ES.len(), Some(6000), None);
        both_flags_one_field[7] = 0xC0;
        both_flags_one_field.extend_from_slice(&ES);
        assert_eq!(
            parse_pes_header(&both_flags_one_field),
            (Some(6000), None, &ES[..]),
            "a DTS flag with only the PTS field in the header"
        );
    }

    #[test]
    fn pes_with_dts_round_trips_both_timestamps() {
        // A reordered (B-frame) AU: PTS ahead of DTS. Both survive mux -> demux.
        let au = alloc::vec![0u8, 0, 0, 1, 0x65, 0x11];
        let mut mux = TsMuxer::new(STREAM_TYPE_H264);
        let delay = mux.decoder_delay_90khz();
        let bytes = mux.push_au(&au, Some(6000), Some(3600), false);
        let mut d = TsDemuxer::new();
        for pkt in bytes.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].pts_90khz, Some(6000 + delay));
        assert_eq!(units[0].dts_90khz, Some(3600 + delay), "DTS recovered");

        // A PTS-only PES demuxes with no DTS.
        let mut mux2 = TsMuxer::new(STREAM_TYPE_H264);
        let bytes2 = mux2.push_au(&au, Some(9000), None, false);
        let mut d2 = TsDemuxer::new();
        for pkt in bytes2.chunks(TS_PACKET_LEN) {
            d2.push_packet(pkt);
        }
        d2.flush();
        let units2 = d2.take_units();
        assert_eq!(units2[0].pts_90khz, Some(9000 + delay));
        assert_eq!(units2[0].dts_90khz, None, "PTS-only stays PTS-only");
    }

    #[test]
    fn pcr_clocked_on_dts_holds_cadence_for_reordered_input() {
        // Decode order: DTS is monotonic (step = interval), PTS is reordered by
        // B-frames so it is non-monotonic. Clocking PCR on DTS keeps the cadence.
        let au = alloc::vec![0u8, 0, 0, 1, 0x65, 0x88];
        let interval = 3600u64;
        let frame_period = 3600u64;
        let base = 900_000u64; // keep DTS above the PCR lead (no saturation to 0)
        let pts_order = [3u64, 1, 2, 6, 4, 5];
        let mut m = TsMuxer::new(STREAM_TYPE_H264);
        let mut pcrs = Vec::new();
        for (i, &p) in pts_order.iter().enumerate() {
            let dts = base + i as u64 * frame_period;
            let pts = base + p * frame_period;
            let out = m.push_au(&au, Some(pts), Some(dts), false);
            if let Some(pcr) = find_pcr(&out, MUX_ES_PID) {
                pcrs.push(pcr);
            }
        }
        assert_eq!(pcrs.len(), pts_order.len(), "every AU carries a PCR");
        assert!(
            pcrs.windows(2).all(|w| w[1] > w[0]),
            "PCR strictly increases with DTS"
        );
        assert!(
            pcrs.windows(2)
                .all(|w| w[1] - w[0] <= interval + frame_period),
            "consecutive PCR gap stays within interval + one frame period"
        );
    }

    /// A synthetic KLV packet: a 16-byte SMPTE UL key, a 1-byte BER length and
    /// `n` body bytes.
    fn klv_packet(n: u8, fill: u8) -> Vec<u8> {
        let mut p = alloc::vec![
            0x06, 0x0E, 0x2B, 0x34, 0x02, 0x0B, 0x01, 0x01, 0x0E, 0x01, 0x03, 0x01, 0x01, 0x00,
            0x00, 0x00,
        ];
        p.push(n);
        p.extend(core::iter::repeat_n(fill, n as usize));
        p
    }

    /// Wrap each packet in a metadata AU cell (5-byte header, big-endian length).
    fn au_cell(seq: u8, payload: &[u8]) -> Vec<u8> {
        let mut c = alloc::vec![0x01, seq, 0x00];
        c.push((payload.len() >> 8) as u8);
        c.push(payload.len() as u8);
        c.extend_from_slice(payload);
        c
    }

    #[test]
    fn metadata_cells_unwrap_only_when_they_tile_and_carry_klv() {
        let a = klv_packet(4, 0xAA);
        let b = klv_packet(3, 0xBB);

        // Bare KLV (what ffmpeg writes) is forwarded unchanged.
        assert_eq!(unwrap_metadata_au_cells(&a), None);

        // Two cells tiling the payload unwrap to the packets they carry.
        let mut wrapped = au_cell(0, &a);
        wrapped.extend_from_slice(&au_cell(1, &b));
        let mut want = a.clone();
        want.extend_from_slice(&b);
        assert_eq!(unwrap_metadata_au_cells(&wrapped), Some(want));

        // A trailing byte past the last cell breaks the tiling: forward raw.
        let mut ragged = wrapped.clone();
        ragged.push(0x00);
        assert_eq!(unwrap_metadata_au_cells(&ragged), None);

        // A cell whose declared length runs past the payload unwraps to the bytes present.
        let mut truncated = au_cell(0, &a);
        truncated.truncate(truncated.len() - 1);
        assert_eq!(
            unwrap_metadata_au_cells(&truncated),
            Some(a[..a.len() - 1].to_vec())
        );

        // Cells that tile but do not carry KLV: forward raw.
        let junk = au_cell(0, &[0x11, 0x22, 0x33]);
        assert_eq!(unwrap_metadata_au_cells(&junk), None);

        // Degenerate inputs stay raw rather than panicking.
        assert_eq!(unwrap_metadata_au_cells(&[]), None);
        assert_eq!(unwrap_metadata_au_cells(&[0xFF; 3]), None);
        assert_eq!(
            unwrap_metadata_au_cells(&[0x01, 0x00, 0x00, 0xFF, 0xFF]),
            None
        );
    }

    #[test]
    fn sync_klv_stream_gets_the_metadata_stream_id_and_descriptor() {
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_METADATA_PES]);
        let delay = m.decoder_delay_90khz();
        let klv = klv_packet(2, 0xCD);
        let bytes = m.push_au(&klv, Some(9000), None, false);
        // PES start code + stream_id in the first payload byte run of the ES PID.
        assert!(
            bytes.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xFC]),
            "metadata PES uses stream_id 0xFC"
        );
        assert!(
            !bytes
                .windows(6)
                .any(|w| w == [0x05, 4, b'K', b'L', b'V', b'A']),
            "the KLVA registration descriptor stays on the async 0x06 path"
        );
        assert!(
            bytes
                .windows(KLV_METADATA_DESCRIPTOR.len())
                .any(|w| w == KLV_METADATA_DESCRIPTOR),
            "the PMT entry carries the metadata_descriptor"
        );
        let mut d = TsDemuxer::new();
        for pkt in bytes.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].stream_type, STREAM_TYPE_METADATA_PES);
        assert_eq!(
            units[0].pts_90khz,
            Some(9000 + delay),
            "sync KLV always carries a PTS"
        );
        assert_eq!(
            &units[0].data[..5],
            &[0x00, 0x00, 0xDF, 0x00, klv.len() as u8],
            "the KLV rides one metadata AU cell"
        );
        assert_eq!(
            unwrap_metadata_au_cells(&units[0].data),
            Some(klv),
            "and unwraps back to the packet"
        );
    }

    // gst's mpegtsmux writes ID3 this way: 0x15 on stream_id 0xBD, data aligned, no metadata AU cell
    #[test]
    fn id3_rides_an_aligned_private_stream_with_its_metadata_descriptors() {
        const PROGRAM_NUMBER: u16 = 1;
        // an ID3v2.4 header with an empty tag body
        let tag = [b'I', b'D', b'3', 4, 0, 0, 0, 0, 0, 0];
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_METADATA_PES]);
        m.set_stream_id3(0);
        let bytes = m.push_au(&tag, Some(9000), None, false);
        let pes = bytes
            .windows(4)
            .position(|w| w == [0x00, 0x00, 0x01, 0xBD])
            .expect("ID3 rides stream_id 0xBD");
        assert_ne!(
            bytes[pes + PES_FLAGS_OFFSET] & PES_DATA_ALIGNMENT_INDICATOR,
            0
        );
        let has = |needle: &[u8]| bytes.windows(needle.len()).any(|w| w == needle);
        assert!(has(&ID3_ES_INFO), "the ES info names 'ID3 '");
        assert!(
            has(&id3_metadata_pointer_descriptor(PROGRAM_NUMBER)),
            "the program info points at the ID3 stream"
        );
        let mut d = TsDemuxer::new();
        for pkt in bytes.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let pid = d.streams()[0].pid;
        assert!(d.is_id3(pid));
        assert!(!d.is_klv(pid));
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].data, tag, "the tag goes out bare");
    }

    // gst's mpegtsmux and tsdemux carry ST 2038 this way: 0x06, 'VANC', stream_id 0xBD, data aligned
    #[test]
    fn st2038_rides_an_aligned_private_pes_with_the_vanc_registration() {
        // six zero bits, then the start of a line 9 luma ANC header
        const ANC: [u8; 6] = [0x00, 0x02, 0x40, 0x00, 0x18, 0x5A];
        let mut m = TsMuxer::with_streams(&[STREAM_TYPE_PRIVATE_PES]);
        m.set_stream_st2038(0);
        let delay = m.decoder_delay_90khz();
        let bytes = m.push_au(&ANC, Some(9000), None, false);
        let pes_start = bytes
            .windows(4)
            .position(|w| w == [0x00, 0x00, 0x01, 0xBD])
            .expect("ST 2038 uses private_stream_1");
        assert_ne!(
            bytes[pes_start + PES_FLAGS_OFFSET] & PES_DATA_ALIGNMENT_INDICATOR,
            0,
            "the PES sets data_alignment_indicator"
        );
        let mut d = TsDemuxer::new();
        for pkt in bytes.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        let pid = d.streams()[0].pid;
        assert!(d.is_st2038(pid), "the 'VANC' registration marks the stream");
        assert!(
            !d.is_klv(pid),
            "and replaces the private PES default of KLV"
        );
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].pts_90khz, Some(9000 + delay));
        assert_eq!(units[0].data, ANC);
    }

    /// EN 300 468 Annex C's worked example: MJD 45218 is 1982-09-06, so with the
    /// BCD time 12:45:00 the field is 1982-09-06 12:45:00 UTC. The expected value
    /// is what `date -u -d @400164300` prints.
    #[test]
    fn eit_start_time_decodes_the_annex_c_example() {
        assert_eq!(
            mjd_bcd_to_unix_secs([0xB0, 0xA2, 0x12, 0x45, 0x00]),
            Some(400_164_300)
        );
    }

    /// The all-ones start_time the spec defines as undefined, a date before the
    /// Unix epoch, and a byte that is not BCD all report no time rather than a
    /// wrapped or garbled one.
    #[test]
    fn eit_start_time_declines_undefined_and_invalid_fields() {
        assert_eq!(mjd_bcd_to_unix_secs([0xFF; 5]), None, "undefined");
        let before_epoch = (MJD_UNIX_EPOCH - 1).to_be_bytes();
        assert_eq!(
            mjd_bcd_to_unix_secs([before_epoch[0], before_epoch[1], 0x00, 0x00, 0x00]),
            None,
            "1969 has no Unix seconds"
        );
        assert_eq!(
            mjd_bcd_to_unix_secs([0xB0, 0xA2, 0x1A, 0x45, 0x00]),
            None,
            "0xA is not a BCD nibble"
        );
    }

    /// The 3-byte BCD duration in seconds, and the same nibble check.
    #[test]
    fn eit_duration_decodes_bcd_hours_minutes_seconds() {
        assert_eq!(bcd_hms_secs([0x01, 0x30, 0x00]), Some(5400));
        assert_eq!(bcd_hms_secs([0x00, 0x00, 0x45]), Some(45));
        assert_eq!(bcd_hms_secs([0x0F, 0x00, 0x00]), None);
    }

    #[test]
    fn timestamp_extension_places_raw_values_across_the_wrap() {
        let cycle = PES_TIMESTAMP_CYCLE_90KHZ;
        let frame = 3000;
        assert_eq!(
            extend_timestamp(frame, cycle - frame),
            cycle + frame,
            "just past the wrap moves one cycle ahead"
        );
        assert_eq!(
            extend_timestamp(cycle - frame, cycle + frame),
            cycle - frame,
            "a reordered stamp just before the wrap stays one cycle behind"
        );
        assert_eq!(
            extend_timestamp(5 * frame, cycle + frame),
            cycle + 5 * frame,
            "a wrapped reference keeps later stamps in its cycle"
        );
        assert_eq!(
            extend_timestamp(cycle - frame, frame),
            cycle - frame,
            "an unwrapped reference has no earlier cycle to fall back to"
        );
        let jump = frame + 2 * PES_TIMESTAMP_WRAP_TOLERANCE_90KHZ;
        assert_eq!(
            extend_timestamp(jump, cycle + frame),
            jump,
            "a jump past the tolerance keeps the raw value"
        );
    }

    #[test]
    fn demuxer_extends_pes_timestamps_past_the_wrap() {
        let pmt_pid = 0x1000;
        let es_pid = 0x0100;
        let frame = 3000;
        let first = PES_TIMESTAMP_CYCLE_90KHZ - 2 * frame;
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(es_pid, STREAM_TYPE_H264),
        ));
        let au = [0x00, 0x00, 0x00, 0x01, 0x65, 0xAA];
        for index in 0..5 {
            let raw = (first + index * frame) % PES_TIMESTAMP_CYCLE_90KHZ;
            d.push_packet(&ts_packet(es_pid, true, &pes(Some(raw), &au)));
        }
        d.flush();
        let stamps: Vec<u64> = d
            .take_units()
            .iter()
            .filter_map(|unit| unit.pts_90khz)
            .collect();
        let expected: Vec<u64> = (0..5).map(|index| first + index * frame).collect();
        assert_eq!(stamps, expected);
    }

    fn demux_all(bytes: &[u8]) -> Vec<EsUnit> {
        let mut d = TsDemuxer::new();
        for pkt in bytes.chunks(TS_PACKET_LEN) {
            d.push_packet(pkt);
        }
        d.flush();
        d.take_units()
    }

    #[test]
    fn a_first_stamp_that_wraps_before_the_pcr_follows_the_pcr() {
        let au = [0u8, 0, 0, 1, 0x65, 0xAA];
        let mut mux = TsMuxer::new(STREAM_TYPE_H264);
        let delay = mux.decoder_delay_90khz();
        // the muxer writes the PCR at the given clock and the PTS a decoder delay after it
        let clock = PES_TIMESTAMP_CYCLE_90KHZ - delay / 2;
        let units = demux_all(&mux.push_au(&au, Some(clock), None, true));
        assert_eq!(units[0].pts_90khz, Some(clock + delay));
    }

    #[test]
    fn a_pids_first_stamp_joins_the_cycle_of_the_other_pids() {
        const FRAME: u64 = 3_000;
        let video = [0u8, 0, 0, 1, 0x65, 0xAA];
        let audio = [0xFFu8, 0xF1, 0x50, 0x80];
        let mut mux = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_AAC]);
        let delay = mux.decoder_delay_90khz();
        let first = PES_TIMESTAMP_CYCLE_90KHZ - 2 * FRAME;
        let mut bytes = Vec::new();
        // the video stamps and the PCR both wrap before the audio starts
        for index in 0..6 {
            bytes.extend(mux.push_au_on(0, &video, Some(first + index * FRAME), None, true));
        }
        let audio_clock = first + 6 * FRAME;
        bytes.extend(mux.push_au_on(1, &audio, Some(audio_clock), None, true));
        let units = demux_all(&bytes);
        let audio_unit = units
            .iter()
            .find(|unit| unit.stream_type == STREAM_TYPE_AAC)
            .expect("the audio unit");
        assert_eq!(audio_unit.pts_90khz, Some(audio_clock + delay));
    }

    fn section_of(table_id: u8, body_len: usize) -> Vec<u8> {
        let mut section = alloc::vec![
            table_id,
            0xB0 | (body_len >> 8) as u8 & 0x0F,
            body_len as u8
        ];
        section.extend((0..body_len).map(|index| index as u8 & 0x7F));
        section
    }

    #[test]
    fn psi_sections_complete_across_packets_and_stop_at_stuffing() {
        const PAYLOAD_ROOM: usize = TS_PACKET_LEN - 4;
        let spanning = section_of(0x02, 300);
        let packed = section_of(0x02, 20);
        let first_part = PAYLOAD_ROOM - 1;
        let mut pending = Vec::new();

        let mut first_payload = alloc::vec![0u8];
        first_payload.extend_from_slice(&spanning[..first_part]);
        let completed = collect_sections(
            &mut pending,
            &first_payload,
            true,
            MAX_PAT_PMT_SDT_SECTION_BYTES,
        );
        assert!(completed.is_empty(), "the section is still open");

        let tail = &spanning[first_part..];
        let mut second_payload = alloc::vec![tail.len() as u8];
        second_payload.extend_from_slice(tail);
        second_payload.extend_from_slice(&packed);
        second_payload.resize(PAYLOAD_ROOM, PSI_STUFFING_BYTE);
        let completed = collect_sections(
            &mut pending,
            &second_payload,
            true,
            MAX_PAT_PMT_SDT_SECTION_BYTES,
        );
        assert_eq!(completed, [spanning, packed]);
        assert!(pending.is_empty(), "stuffing after the sections is dropped");

        let completed = collect_sections(
            &mut pending,
            &[0u8; PAYLOAD_ROOM],
            false,
            MAX_PAT_PMT_SDT_SECTION_BYTES,
        );
        assert!(completed.is_empty(), "a continuation with no open section");
        assert!(pending.is_empty());
    }

    #[test]
    fn duplicate_and_adaptation_only_packets_leave_the_pes_intact() {
        const ADAPTATION_FIELD_ONLY: u8 = 0x20;
        let pmt_pid = 0x1000;
        let es_pid = 0x0100;
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(es_pid, STREAM_TYPE_H264),
        ));
        let first = [0x00, 0x00, 0x00, 0x01, 0x65, 0xAA];
        let continuation = [0xBB, 0xCC];
        d.push_packet(&ts_packet(es_pid, true, &pes(Some(0), &first)));
        let continuation_packet = ts_packet(es_pid, false, &continuation);
        d.push_packet(&continuation_packet);
        d.push_packet(&continuation_packet);
        let mut adaptation_only = continuation_packet.clone();
        adaptation_only[3] = ADAPTATION_FIELD_ONLY | (adaptation_only[3] & 0x0F);
        d.push_packet(&adaptation_only);
        d.push_packet(&ts_packet(es_pid, true, &pes(Some(3000), &first)));
        d.flush();
        let units = d.take_units();
        let mut expected = first.to_vec();
        expected.extend_from_slice(&continuation);
        assert_eq!(units.len(), 2);
        assert_eq!(units[0].data, expected, "the duplicate is not appended");
    }

    // two segments from different muxers joined as hlssrc emits them on a variant switch
    #[test]
    fn a_spliced_stream_keeps_the_access_units_on_both_sides() {
        let pmt_pid = 0x1000;
        let es_pid = 0x0100;
        let with_counter = |mut packet: Vec<u8>, counter: u8| {
            packet[3] = (packet[3] & 0xF0) | counter;
            packet
        };
        let old_tail = [0x00, 0x00, 0x00, 0x01, 0x41, 0xAA];
        let new_head = [0x00, 0x00, 0x00, 0x01, 0x67, 0xBB];
        let continuation = [0xCC, 0xDD];
        // the new muxer's counter repeats the old one's last, or skips ahead of it
        for new_counter in [6, 9] {
            let mut d = TsDemuxer::new();
            d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
            d.push_packet(&psi_packet(
                pmt_pid,
                0x02,
                &pmt_body(es_pid, STREAM_TYPE_H264),
            ));
            let old = ts_packet(es_pid, true, &pes(Some(0), &old_tail));
            d.push_packet(&with_counter(old, 6));
            let new = ts_packet(es_pid, true, &pes(Some(3000), &new_head));
            d.push_packet(&with_counter(new, new_counter));
            let next = ts_packet(es_pid, false, &continuation);
            d.push_packet(&with_counter(next, (new_counter + 1) % 16));
            d.flush();
            let units: Vec<Vec<u8>> = d.take_units().into_iter().map(|unit| unit.data).collect();
            let mut new_unit = new_head.to_vec();
            new_unit.extend_from_slice(&continuation);
            assert_eq!(
                units,
                [old_tail.to_vec(), new_unit],
                "counter {new_counter} after 6"
            );
        }
    }

    #[test]
    fn programs_sharing_a_pmt_pid_keep_their_own_streams_past_an_empty_pmt() {
        let shared_pmt_pid = 0x1000;
        let (es1, es2) = (0x0100, 0x0200);
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(
            PID_PAT,
            0x00,
            &pat_body_multi(&[(1, shared_pmt_pid), (2, shared_pmt_pid)]),
        ));
        let empty_pmt = pmt_body_for(1, es1, STREAM_TYPE_H264)[..9].to_vec();
        d.push_packet(&psi_packet(shared_pmt_pid, 0x02, &empty_pmt));
        d.push_packet(&psi_packet(
            shared_pmt_pid,
            0x02,
            &pmt_body_for(1, es1, STREAM_TYPE_H264),
        ));
        d.push_packet(&psi_packet(
            shared_pmt_pid,
            0x02,
            &pmt_body_for(2, es2, STREAM_TYPE_AAC),
        ));
        let programs: Vec<(u16, Vec<u16>)> = d
            .programs()
            .map(|(number, streams)| (number, streams.iter().map(|es| es.pid).collect()))
            .collect();
        assert_eq!(programs, [(1, alloc::vec![es1]), (2, alloc::vec![es2])]);
    }

    #[test]
    fn a_dts_far_from_its_pts_replaces_it() {
        const DTS_90KHZ: u64 = 90_000;
        const BOGUS_PTS_90KHZ: u64 = DTS_90KHZ + 6 * PES_CLOCK_HZ as u64;
        let pmt_pid = 0x1000;
        let es_pid = 0x0100;
        let es = [0, 0, 0, 1, 0x65];
        let mut pes_bytes = pes_header(0xE0, es.len(), Some(BOGUS_PTS_90KHZ), Some(DTS_90KHZ));
        pes_bytes.extend_from_slice(&es);
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(es_pid, STREAM_TYPE_H264),
        ));
        d.push_packet(&ts_packet(es_pid, true, &pes_bytes));
        d.flush();
        let units = d.take_units();
        assert_eq!(units[0].dts_90khz, Some(DTS_90KHZ));
        assert_eq!(units[0].pts_90khz, Some(DTS_90KHZ));
    }

    #[test]
    fn a_pes_header_split_across_packets_keeps_its_timestamp() {
        const PTS_90KHZ: u64 = 90_000;
        const FIRST_PACKET_PES_BYTES: usize = 12;
        let pmt_pid = 0x1000;
        let es_pid = 0x0100;
        let es = [0x00, 0x00, 0x00, 0x01, 0x65, 0xAA];
        let pes_bytes = pes(Some(PTS_90KHZ), &es);
        assert!(
            FIRST_PACKET_PES_BYTES < pes_bytes.len() - es.len(),
            "the split falls inside the header"
        );
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(es_pid, STREAM_TYPE_H264),
        ));
        d.push_packet(&ts_packet(
            es_pid,
            true,
            &pes_bytes[..FIRST_PACKET_PES_BYTES],
        ));
        d.push_packet(&ts_packet(
            es_pid,
            false,
            &pes_bytes[FIRST_PACKET_PES_BYTES..],
        ));
        d.flush();
        let units = d.take_units();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].pts_90khz, Some(PTS_90KHZ));
        assert_eq!(units[0].data, es);
    }

    #[test]
    fn a_splice_reusing_the_pmt_version_announces_the_new_streams() {
        let pmt_pid = 0x1000;
        let old_es_pid = 0x0100;
        let new_es_pid = 0x0101;
        let jump_counter = |mut packet: Vec<u8>| {
            packet[3] = (packet[3] & 0xF0) | ((packet[3] + 5) & 0x0F);
            packet
        };
        let mut d = TsDemuxer::new();
        d.push_packet(&psi_packet(PID_PAT, 0x00, &pat_body(1, pmt_pid)));
        d.push_packet(&psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(old_es_pid, STREAM_TYPE_H264),
        ));
        // the second muxer's tables carry version 0 again, on counters that do not follow on
        d.push_packet(&jump_counter(psi_packet(
            PID_PAT,
            0x00,
            &pat_body(1, pmt_pid),
        )));
        d.push_packet(&jump_counter(psi_packet(
            pmt_pid,
            0x02,
            &pmt_body(new_es_pid, STREAM_TYPE_H265),
        )));
        let new_stream = d.streams().iter().find(|es| es.pid == new_es_pid);
        assert_eq!(new_stream.map(|es| es.stream_type), Some(STREAM_TYPE_H265));
    }

    #[test]
    fn a_unit_is_encrypted_when_the_pmt_ahead_of_its_pes_says_so() {
        const PMT_PID: u16 = 0x1000;
        const ES_PID: u16 = 0x0100;
        // a stream joined mid-packet and an M2TS timestamp prefix, which belong to no packet
        const JOINED_TAIL: [u8; 100] = [0; 100];
        const TIMESTAMP_PREFIX: [u8; M2TS_TIMESTAMP_PREFIX_LEN] = [0; M2TS_TIMESTAMP_PREFIX_LEN];
        let pmt = |stream_type| {
            let mut packet = Vec::new();
            super::psi_packet(
                PMT_PID,
                0x02,
                &pmt_body(ES_PID, stream_type),
                0,
                &mut packet,
            );
            packet[3] = (packet[3] & 0xF0) | next_continuity_counter(PMT_PID);
            packet
        };
        let unit = || ts_packet(ES_PID, true, &pes(Some(0), &[0, 0, 0, 1, 0x65]));
        let mut input = JOINED_TAIL.to_vec();
        let mut pes_offsets = Vec::new();
        for packet in [
            psi_packet(PID_PAT, 0x00, &pat_body(1, PMT_PID)),
            unit(), // held until the PMT parses
            pmt(STREAM_TYPE_SAMPLE_AES_H264),
            unit(),
            pmt(STREAM_TYPE_H264),
            unit(),
            pmt(STREAM_TYPE_SAMPLE_AES_H264),
            unit(),
        ] {
            input.extend_from_slice(&TIMESTAMP_PREFIX);
            if u16::from_be_bytes([packet[1] & 0x1F, packet[2]]) == ES_PID {
                pes_offsets.push(input.len() as u64);
            }
            input.extend_from_slice(&packet);
        }
        for chunk_bytes in [1, 1000, input.len()] {
            let mut demuxer = TsDemuxer::new();
            let mut splitter = TsPacketSplitter::new();
            for chunk in input.chunks(chunk_bytes) {
                splitter.push(chunk, &mut demuxer);
            }
            splitter.finish(&mut demuxer);
            demuxer.flush();
            let encrypted_at: Vec<Option<u64>> = demuxer
                .take_units()
                .iter()
                .map(|unit| unit.sample_aes_at)
                .collect();
            assert_eq!(
                encrypted_at,
                [
                    Some(pes_offsets[0]),
                    Some(pes_offsets[1]),
                    None,
                    Some(pes_offsets[3])
                ],
                "in chunks of {chunk_bytes}"
            );
        }
    }

    #[test]
    fn psi_section_declared_past_the_cap_is_discarded() {
        let oversized = section_of(0x02, MAX_PAT_PMT_SDT_SECTION_BYTES);
        let mut payload = alloc::vec![0u8];
        payload.extend_from_slice(&oversized[..TS_PACKET_LEN - 5]);
        let mut pending = Vec::new();
        let completed =
            collect_sections(&mut pending, &payload, true, MAX_PAT_PMT_SDT_SECTION_BYTES);
        assert!(completed.is_empty());
        assert!(
            pending.is_empty(),
            "nothing buffered for an oversized section"
        );
    }
}
