// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared SEI message walk for the H.264 / H.265 elementary streams, plus the
//! HDR10 static-metadata payloads.
//!
//! An access unit's SEI NALs carry a run of `(payloadType, payloadSize, payload)`
//! messages whose framing is identical in both codecs; only the NAL header
//! differs. [`for_each_message`] does that walk once so every consumer (closed
//! captions in [`crate::cea`], the mastering-display / content-light-level
//! parsers here) reads the same bytes without re-scanning the NALs.
//!
//! **Never trust the stream.** Payload sizes and counts are attacker-controlled,
//! so every read is bounds-checked and a malformed message yields nothing rather
//! than panicking.

use alloc::vec::Vec;

use g2g_core::{SphericalMapping, SphericalProjection, VideoCodec};

#[cfg(feature = "metadata")]
use crate::annexb::BitReader;
use crate::annexb::{
    h264_nal_type, h265_nal_type, nal_units_any, read_ff_extended, strip_emulation_prevention,
};
#[cfg(feature = "metadata")]
use crate::bereader::{be_u16, be_u32};

/// `pic_timing`, which carries the H.264 SMPTE 12M clock timestamps.
pub const PAYLOAD_PIC_TIMING: usize = 1;
/// `user_data_registered_itu_t_t35`, the ATSC A/53 closed-caption carrier.
pub const PAYLOAD_USER_DATA_REGISTERED: usize = 4;
// ITU-T T.35 country code for the US and the ATSC provider code.
pub(crate) const ATSC_T35_HEADER: [u8; 3] = [0xB5, 0x00, 0x31];
pub const PAYLOAD_RECOVERY_POINT: usize = 6;
// `user_data_unregistered`: a 16-byte UUID, then the payload
pub const PAYLOAD_USER_DATA_UNREGISTERED: usize = 5;
/// `time_code`, the H.265 SMPTE 12M clock timestamps.
pub const PAYLOAD_TIME_CODE: usize = 136;
pub const PAYLOAD_MOTION_CONSTRAINED_TILE_SETS: usize = 134;
/// `mastering_display_colour_volume` (SMPTE ST 2086).
pub const PAYLOAD_MASTERING_DISPLAY: usize = 137;
/// `content_light_level_info` (CTA-861.3 MaxCLL / MaxFALL).
pub const PAYLOAD_CONTENT_LIGHT_LEVEL: usize = 144;
pub const PAYLOAD_EQUIRECTANGULAR_PROJECTION: usize = 150;
pub const PAYLOAD_CUBEMAP_PROJECTION: usize = 151;
pub const PAYLOAD_SPHERE_ROTATION: usize = 154;

/// Call `f(payload_type, payload)` for every SEI message in one access unit
/// (`au`, Annex-B or AVCC framed) of `codec`, in bitstream order. Messages after
/// a malformed one in the same NAL are skipped; the remaining NALs still parse.
pub fn for_each_message(au: &[u8], codec: VideoCodec, f: impl FnMut(usize, &[u8])) {
    for_each_message_in_nals(nal_units_any(au), codec, f);
}

// `None` for a NAL that is not an SEI
fn sei_header_bytes(nal: &[u8], codec: VideoCodec) -> Option<usize> {
    // SEI NAL header + RBSP offset differs by codec: H.264 SEI is NAL type 6
    // with a 1-byte header; H.265 prefix-SEI (39) / suffix-SEI (40) carry a
    // 2-byte header.
    match codec {
        VideoCodec::H265 => matches!(h265_nal_type(nal), Some(39 | 40)).then_some(2),
        VideoCodec::H266 => matches!(crate::annexb::h266_nal_type(nal), Some(23 | 24)).then_some(2),
        _ => (h264_nal_type(nal) == Some(6)).then_some(1),
    }
}

// the Annex-B `au` without the SEI messages `removed` picks, `None` when it has none of them
#[cfg(feature = "metadata")]
pub(crate) fn without_messages(
    au: &[u8],
    codec: VideoCodec,
    removed: impl Fn(usize, &[u8]) -> bool,
) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut copied = 0;
    let mut next = crate::annexb::next_start_code(au, 0);
    while let Some((start, begin)) = next {
        next = crate::annexb::next_start_code(au, begin);
        let nal = &au[begin..next.map_or(au.len(), |(following, _)| following)];
        let Some(header_bytes) = sei_header_bytes(nal, codec) else {
            continue;
        };
        let mut found = false;
        let mut kept = Vec::new();
        for_each_message_in_nals(core::iter::once(nal), codec, |payload_type, payload| {
            if removed(payload_type, payload) {
                found = true;
            } else {
                write_message(&mut kept, payload_type, payload);
            }
        });
        if !found {
            continue;
        }
        out.extend_from_slice(&au[copied..start]);
        copied = begin + nal.len();
        if !kept.is_empty() {
            kept.push(0x80); // rbsp_trailing_bits
            out.extend_from_slice(&au[start..begin + header_bytes]);
            out.extend_from_slice(&crate::annexb::add_emulation_prevention(&kept));
        }
    }
    if copied == 0 {
        return None;
    }
    out.extend_from_slice(&au[copied..]);
    Some(out)
}

fn write_message(rbsp: &mut Vec<u8>, payload_type: usize, payload: &[u8]) {
    write_ff_extended(rbsp, payload_type);
    write_ff_extended(rbsp, payload.len());
    rbsp.extend_from_slice(payload);
}

fn for_each_message_in_nals<'a>(
    nals: impl Iterator<Item = &'a [u8]>,
    codec: VideoCodec,
    mut f: impl FnMut(usize, &[u8]),
) {
    for nal in nals {
        let Some(rbsp_off) = sei_header_bytes(nal, codec) else {
            continue;
        };
        if nal.len() <= rbsp_off {
            continue;
        }
        let rbsp = strip_emulation_prevention(&nal[rbsp_off..]);
        let removed_emulation_bytes = nal.len() - rbsp_off - rbsp.len();
        let payload_limit = rbsp.len() - usize::from(rbsp.last() == Some(&0x80));
        let mut i = 0usize;
        // Stop once only the rbsp_trailing_bits (a lone 0x80) remain.
        while i + 1 < rbsp.len() {
            let Some((payload_type, n)) = read_ff_extended(&rbsp, i) else {
                break;
            };
            i = n;
            let Some((payload_size, n)) = read_ff_extended(&rbsp, i) else {
                break;
            };
            i = n;
            let Some(end) = i.checked_add(payload_size) else {
                break;
            };
            // some encoders count the emulation prevention bytes in payloadSize
            let end = if end <= rbsp.len() {
                end
            } else if end - payload_limit <= removed_emulation_bytes {
                payload_limit
            } else {
                break;
            };
            f(payload_type, &rbsp[i..end]);
            i = end;
        }
    }
}

// from H.265 temporal_motion_constrained_tile_sets, the tiles whose motion vectors stay inside the tile
#[cfg(feature = "std")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) enum MotionConstrainedTiles {
    #[default]
    None,
    All,
    // raster indexes
    Listed(Vec<u32>),
}

#[cfg(feature = "std")]
impl MotionConstrainedTiles {
    pub(crate) fn of_access_unit(au: &[u8]) -> Self {
        let mut tiles = Self::None;
        for_each_message(au, VideoCodec::H265, |payload_type, payload| {
            if payload_type == PAYLOAD_MOTION_CONSTRAINED_TILE_SETS {
                tiles = Self::parse(payload).unwrap_or_default();
            }
        });
        tiles
    }

    pub(crate) fn contains(&self, tile: u32) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Listed(tiles) => tiles.contains(&tile),
        }
    }

    // a set of several tiles leaves each of them open to motion from the others
    fn parse(payload: &[u8]) -> Option<Self> {
        let mut bits = crate::annexb::BitReader::new(payload);
        let every_set_is_exact = bits.read_bit()? == 1;
        // each_tile_one_tile_set_flag
        if bits.read_bit()? == 1 {
            return Some(Self::All);
        }
        let limits_display = bits.read_bit()? == 1;
        let mut tiles = Vec::new();
        for _ in 0..=bits.read_ue()? {
            bits.read_ue()?; // mcts_id
            if limits_display {
                bits.read_bit()?; // display_tile_set_flag
            }
            let rectangles_minus1 = bits.read_ue()?;
            for _ in 0..=rectangles_minus1 {
                let top_left = bits.read_ue()?;
                let bottom_right = bits.read_ue()?;
                if rectangles_minus1 == 0 && top_left == bottom_right {
                    tiles.push(top_left);
                }
            }
            if !every_set_is_exact {
                bits.read_bit()?; // mc_exact_sample_value_match_flag
            }
            // mcts_tier_level_idc_present_flag
            if bits.read_bit()? == 1 {
                bits.read_bits(9)?; // mcts_tier_flag, mcts_level_idc
            }
        }
        Some(Self::Listed(tiles))
    }
}

/// Parse a `mastering_display_colour_volume` payload (24 bytes, ST 2086).
/// Chromaticities are coded in increments of 0.00002, the peak luminance in
/// 0.0001 cd/m^2 and the black level likewise. The SEI orders the primaries
/// **G, B, R**; the result is in R, G, B order.
#[cfg(feature = "metadata")]
pub fn parse_mastering_display(p: &[u8]) -> Option<g2g_core::meta::MasteringDisplay> {
    use g2g_core::meta::{Chromaticity, MasteringDisplay};
    if p.len() < 24 {
        return None;
    }
    let chroma = |i: usize| -> Option<Chromaticity> {
        Some(Chromaticity {
            x: be_u16(p, i * 4)? as f32 / 50_000.0,
            y: be_u16(p, i * 4 + 2)? as f32 / 50_000.0,
        })
    };
    let (g, b, r) = (chroma(0)?, chroma(1)?, chroma(2)?);
    Some(MasteringDisplay {
        display_primaries: [r, g, b],
        white_point: chroma(3)?,
        // Both luminance fields are u32 in units of 0.0001 cd/m^2.
        max_luminance: be_u32(p, 16)? as f32 / 10_000.0,
        min_luminance: be_u32(p, 20)? as f32 / 10_000.0,
    })
}

/// Parse a `content_light_level_info` payload (4 bytes), returning
/// `(MaxCLL, MaxFALL)` in cd/m^2.
#[cfg(feature = "metadata")]
pub fn parse_content_light_level(p: &[u8]) -> Option<(u16, u16)> {
    if p.len() < 4 {
        return None;
    }
    Some((be_u16(p, 0)?, be_u16(p, 2)?))
}

/// What an H.264 `pic_timing` SEI needs from the SPS VUI to be parseable at all:
/// the message is not self-delimiting, its leading CPB/DPB delays are sized by
/// the HRD parameters and the clock timestamps are only present when the VUI
/// says so. H.265's `time_code` SEI carries all of this itself, so it needs no
/// context.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PicTimingContext {
    /// `CpbDpbDelaysPresentFlag`: either HRD block is present, so the message
    /// opens with the two delays.
    pub cpb_dpb_delays_present: bool,
    /// Bit widths of `cpb_removal_delay` / `dpb_output_delay`.
    pub cpb_removal_delay_length: u8,
    pub dpb_output_delay_length: u8,
    /// `pic_struct_present_flag`: without it the message carries no timestamps.
    pub pic_struct_present: bool,
    /// Bit width of each clock timestamp's `time_offset`.
    pub time_offset_length: u8,
}

/// Read the `hours / minutes / seconds` of one clock timestamp, whose nesting is
/// identical in H.264 and H.265: a full timestamp codes all three, otherwise
/// each coarser field is present only if the finer one was.
#[cfg(feature = "metadata")]
fn read_hms(br: &mut BitReader, full_timestamp: bool) -> Option<(u8, u8, u8)> {
    if full_timestamp {
        let s = br.read_bits(6)?;
        let m = br.read_bits(6)?;
        let h = br.read_bits(5)?;
        return Some((h as u8, m as u8, s as u8));
    }
    let (mut h, mut m, mut s) = (0u32, 0u32, 0u32);
    if br.read_bit()? == 1 {
        s = br.read_bits(6)?;
        if br.read_bit()? == 1 {
            m = br.read_bits(6)?;
            if br.read_bit()? == 1 {
                h = br.read_bits(5)?;
            }
        }
    }
    Some((h as u8, m as u8, s as u8))
}

/// Parse an H.265 `time_code` payload, returning the first clock timestamp it
/// codes. `None` when it codes none or the payload is malformed.
#[cfg(feature = "metadata")]
pub fn parse_time_code(p: &[u8]) -> Option<g2g_core::meta::TimecodeMeta> {
    let mut br = BitReader::new(p);
    let num_clock_ts = br.read_bits(2)?;
    for _ in 0..num_clock_ts {
        if br.read_bit()? != 1 {
            continue;
        }
        br.read_bit()?; // units_field_based_flag
        br.read_bits(5)?; // counting_type
        let full = br.read_bit()? == 1;
        br.read_bit()?; // discontinuity_flag
        let drop_frame = br.read_bit()? == 1;
        let n_frames = br.read_bits(9)? as u16;
        let (hours, minutes, seconds) = read_hms(&mut br, full)?;
        let time_offset_length = br.read_bits(5)?;
        br.skip_bits(time_offset_length as usize)?;
        return Some(g2g_core::meta::TimecodeMeta {
            hours,
            minutes,
            seconds,
            frames: n_frames,
            drop_frame,
            framerate_q16: None,
        });
    }
    None
}

/// Parse an H.264 `pic_timing` payload with the SPS VUI `ctx` it needs,
/// returning the first clock timestamp it codes.
#[cfg(feature = "metadata")]
pub fn parse_pic_timing(p: &[u8], ctx: PicTimingContext) -> Option<g2g_core::meta::TimecodeMeta> {
    if !ctx.pic_struct_present {
        return None;
    }
    let mut br = BitReader::new(p);
    if ctx.cpb_dpb_delays_present {
        br.skip_bits(ctx.cpb_removal_delay_length as usize)?;
        br.skip_bits(ctx.dpb_output_delay_length as usize)?;
    }
    // NumClockTS per pic_struct (H.264 table D-1).
    let num_clock_ts = match br.read_bits(4)? {
        0..=2 => 1,
        3 | 4 | 7 => 2,
        5 | 6 | 8 => 3,
        _ => return None,
    };
    for _ in 0..num_clock_ts {
        if br.read_bit()? != 1 {
            continue;
        }
        br.read_bits(2)?; // ct_type
        let nuit_field_based_flag = br.read_bits(1)? as u16;
        br.read_bits(5)?; // counting_type
        let full = br.read_bit()? == 1;
        br.read_bit()?; // discontinuity_flag
        let drop_frame = br.read_bit()? == 1;
        // H.264 D-1 steps n_frames by num_units_in_tick * (1 + nuit_field_based_flag), and a frame lasts two ticks
        let n_frames = br.read_bits(8)? as u16 * (1 + nuit_field_based_flag) / 2;
        let (hours, minutes, seconds) = read_hms(&mut br, full)?;
        br.skip_bits(ctx.time_offset_length as usize)?;
        return Some(g2g_core::meta::TimecodeMeta {
            hours,
            minutes,
            seconds,
            frames: n_frames,
            drop_frame,
            framerate_q16: None,
        });
    }
    None
}

/// Everything one access unit's SEI messages yield, from a single walk.
#[derive(Debug, Default)]
pub struct SeiInfo {
    /// ATSC A/53 closed-caption `cc_data` triples, in transmission order.
    pub captions: Vec<crate::cea::CcTriple>,
    /// AFD and bar data carried by this access unit.
    pub afd_bar: Option<crate::afd::AfdBar>,
    /// HDR10 static metadata, `None` when the AU carries neither payload.
    #[cfg(feature = "metadata")]
    pub hdr: Option<g2g_core::meta::HdrStaticMeta>,
    /// SMPTE 12M timecode, `None` when the AU codes none.
    #[cfg(feature = "metadata")]
    pub timecode: Option<g2g_core::meta::TimecodeMeta>,
    #[cfg(feature = "metadata")]
    pub hdr10_plus: Option<g2g_core::meta::Hdr10PlusMeta>,
    pub projection: Option<ProjectionUpdate>,
    #[cfg(feature = "std")]
    pub rotation: Option<crate::sphererotation::RotationUpdate>,
}

#[cfg(feature = "std")]
impl SeiInfo {
    pub(crate) fn with_mapping(self, mapping: SphericalMapping) -> Self {
        let pose = crate::sphererotation::SphericalPose::of(&mapping);
        Self {
            projection: Some(ProjectionUpdate::Projected(mapping)),
            rotation: Some(crate::sphererotation::RotationUpdate::Rotated(pose)),
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionUpdate {
    Projected(SphericalMapping),
    Cancelled,
}

// ITU-T T.35 United States country code, then the provider code ffmpeg names Samsung
#[cfg(feature = "metadata")]
pub(crate) const HDR10_PLUS_T35_HEADER: [u8; 3] = [0xB5, 0x00, 0x3C];
// SMPTE ST 2094-40 provider oriented code
#[cfg(feature = "metadata")]
const HDR10_PLUS_PROVIDER_ORIENTED_CODE: [u8; 2] = [0x00, 0x01];
// gst `GST_VIDEO_HDR10_PLUS_MAX_BYTES`, gst drops a payload this long or longer
#[cfg(feature = "metadata")]
const HDR10_PLUS_MAX_LEN: usize = 1024;

#[cfg(feature = "metadata")]
pub(crate) fn parse_hdr10_plus(t35: &[u8]) -> Option<g2g_core::meta::Hdr10PlusMeta> {
    let data = t35.strip_prefix(&HDR10_PLUS_T35_HEADER)?;
    if !data.starts_with(&HDR10_PLUS_PROVIDER_ORIENTED_CODE) || data.len() >= HDR10_PLUS_MAX_LEN {
        return None;
    }
    Some(g2g_core::meta::Hdr10PlusMeta {
        data: data.to_vec(),
    })
}

/// Walk one access unit's SEI messages once, collecting everything the parser
/// mines from them. `pic_timing` is the SPS VUI context an H.264 `pic_timing`
/// message needs (default for H.265, or when the caller has no SPS yet: the
/// timecode is then simply not recovered).
pub fn parse_au(au: &[u8], codec: VideoCodec, pic_timing: PicTimingContext) -> SeiInfo {
    parse_nals(nal_units_any(au), codec, pic_timing)
}

/// [`parse_au`] over an access unit already split into its NAL units.
fn projection_update(payload: &[u8], projection: SphericalProjection) -> Option<ProjectionUpdate> {
    // erp_cancel_flag and cmp_cancel_flag are the first bit of their messages
    const CANCEL_FLAG: u8 = 0x80;
    payload.first().map(|first| {
        if first & CANCEL_FLAG != 0 {
            ProjectionUpdate::Cancelled
        } else {
            ProjectionUpdate::Projected(SphericalMapping::unrotated(projection))
        }
    })
}

pub(crate) fn parse_nals<'a>(
    nals: impl Iterator<Item = &'a [u8]>,
    codec: VideoCodec,
    pic_timing: PicTimingContext,
) -> SeiInfo {
    let mut info = SeiInfo::default();
    #[cfg(feature = "metadata")]
    let mut hdr = g2g_core::meta::HdrStaticMeta::default();
    #[cfg(not(feature = "metadata"))]
    let _ = pic_timing;
    for_each_message_in_nals(nals, codec, |ty, payload| match ty {
        PAYLOAD_USER_DATA_REGISTERED => {
            crate::cea::parse_caption_payload(payload, &mut info.captions);
            if let Some(entry) = crate::afd::AfdBar::from_t35(payload) {
                let afd_bar = info.afd_bar.get_or_insert_default();
                afd_bar.active_format = entry.active_format.or(afd_bar.active_format);
                afd_bar.bars = entry.bars.or(afd_bar.bars);
            }
            #[cfg(feature = "metadata")]
            if let Some(hdr10_plus) = parse_hdr10_plus(payload) {
                info.hdr10_plus = Some(hdr10_plus);
            }
        }
        #[cfg(feature = "metadata")]
        PAYLOAD_PIC_TIMING => {
            if codec == VideoCodec::H264 {
                info.timecode = parse_pic_timing(payload, pic_timing);
            }
        }
        #[cfg(feature = "metadata")]
        PAYLOAD_TIME_CODE => {
            if codec == VideoCodec::H265 {
                info.timecode = parse_time_code(payload);
            }
        }
        #[cfg(feature = "metadata")]
        PAYLOAD_MASTERING_DISPLAY => {
            if let Some(m) = parse_mastering_display(payload) {
                hdr.mastering = Some(m);
            }
        }
        #[cfg(feature = "metadata")]
        PAYLOAD_CONTENT_LIGHT_LEVEL => {
            if let Some((cll, fall)) = parse_content_light_level(payload) {
                hdr.max_content_light_level = Some(cll);
                hdr.max_frame_average_light_level = Some(fall);
            }
        }
        PAYLOAD_EQUIRECTANGULAR_PROJECTION => {
            // the guard band widths after the flags have no spherical video v2 field
            info.projection =
                projection_update(payload, SphericalProjection::WHOLE_EQUIRECTANGULAR);
        }
        PAYLOAD_CUBEMAP_PROJECTION => {
            info.projection = projection_update(payload, SphericalProjection::OmafCubemap);
        }
        #[cfg(feature = "std")]
        PAYLOAD_SPHERE_ROTATION => {
            info.rotation = crate::sphererotation::parse_sphere_rotation(payload);
        }
        _ => {}
    });
    #[cfg(feature = "metadata")]
    {
        info.hdr = (!hdr.is_empty()).then_some(hdr);
    }
    info
}

// the projection and rotation messages in effect, which reach over access units until the next coded video sequence
#[derive(Debug, Default)]
pub(crate) struct SphericalLatch {
    projection: Option<SphericalMapping>,
    #[cfg(feature = "std")]
    pose: crate::sphererotation::SphericalPose,
    posted: Option<SphericalMapping>,
}

impl SphericalLatch {
    // the mapping in effect when this access unit's messages change it
    pub(crate) fn update(
        &mut self,
        info: &SeiInfo,
        starts_sequence: bool,
    ) -> Option<SphericalMapping> {
        #[cfg(feature = "std")]
        if starts_sequence && info.projection.is_some() {
            self.pose = Default::default();
        }
        #[cfg(not(feature = "std"))]
        let _ = starts_sequence;
        match info.projection {
            Some(ProjectionUpdate::Projected(mapping)) => self.projection = Some(mapping),
            Some(ProjectionUpdate::Cancelled) => *self = Self::default(),
            None => {}
        }
        let mapping = self.projection?;
        #[cfg(feature = "std")]
        let mapping = {
            use crate::sphererotation::RotationUpdate;
            match info.rotation {
                Some(RotationUpdate::Rotated(pose)) => self.pose = pose,
                Some(RotationUpdate::Cancelled) => self.pose = Default::default(),
                None => {}
            }
            self.pose.applied_to(mapping)
        };
        if self.posted == Some(mapping) {
            return None;
        }
        self.posted = Some(mapping);
        Some(mapping)
    }
}

#[cfg(feature = "metadata")]
#[derive(Debug, Default)]
pub(crate) struct BitstreamMetaLatch {
    hdr: Option<g2g_core::meta::HdrStaticMeta>,
}

#[cfg(feature = "metadata")]
impl BitstreamMetaLatch {
    pub(crate) fn end_sequence(&mut self) {
        self.hdr = None;
    }

    pub(crate) fn attach(&mut self, frame: &mut g2g_core::frame::Frame, info: SeiInfo) {
        if let Some(hdr) = info.hdr {
            self.hdr = Some(hdr);
        }
        if !info.captions.is_empty() {
            let mut meta = g2g_core::meta::CaptionMeta::new();
            for t in info.captions {
                meta.push(t.into());
            }
            frame.meta.attach(meta);
        }
        if let Some(hdr) = self.hdr {
            frame.meta.attach(hdr);
        }
        if let Some(tc) = info.timecode {
            frame.meta.attach(tc);
        }
        if let Some(hdr10_plus) = info.hdr10_plus {
            frame.meta.attach(hdr10_plus);
        }
        if let Some(afd_bar) = info.afd_bar {
            frame.meta.attach(crate::afd::AfdBarMeta {
                entries: Vec::from([afd_bar]),
            });
        }
    }
}

/// Wrap `payload` as an Annex-B SEI NAL of `payload_type` for `codec`, the
/// framing [`for_each_message`] reads back. Test / authoring helper: the caption
/// path has its own builder ([`crate::cea::build_cc_sei`]) that also writes the
/// ATSC header.
pub fn build_sei_nal(payload_type: usize, payload: &[u8], codec: VideoCodec) -> Vec<u8> {
    let mut rbsp = Vec::new();
    write_message(&mut rbsp, payload_type, payload);
    rbsp.push(0x80); // rbsp_trailing_bits

    let mut nal = alloc::vec![0x00, 0x00, 0x00, 0x01];
    match codec {
        // H.265 prefix-SEI: nal_unit_type 39, layer 0, tid 1.
        VideoCodec::H265 => nal.extend_from_slice(&[0x4E, 0x01]),
        _ => nal.push(0x06),
    }
    nal.extend_from_slice(&crate::annexb::add_emulation_prevention(&rbsp));
    nal
}

/// Write an SEI `0xFF`-extended value (the inverse of [`read_ff_extended`]): a
/// run of `0xFF` bytes each worth 255, then the remainder.
pub(crate) fn write_ff_extended(out: &mut Vec<u8>, mut value: usize) {
    while value >= 0xFF {
        out.push(0xFF);
        value -= 0xFF;
    }
    out.push(value as u8);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "metadata")]
    #[test]
    fn removing_a_message_keeps_the_rest_of_its_nal() {
        for (codec, sei_header, slice) in [
            (VideoCodec::H264, &[0x06][..], &[0, 0, 0, 1, 0x65, 0x88][..]),
            (
                VideoCodec::H265,
                &[0x4E, 0x01],
                &[0, 0, 0, 1, 0x26, 0x01, 0xAF],
            ),
        ] {
            let nal = |messages: &[(usize, &[u8])]| {
                let mut rbsp = Vec::new();
                for (payload_type, payload) in messages {
                    write_message(&mut rbsp, *payload_type, payload);
                }
                rbsp.push(0x80);
                [
                    &[0, 0, 0, 1],
                    sei_header,
                    &crate::annexb::add_emulation_prevention(&rbsp),
                ]
                .concat()
            };
            let kept: (usize, &[u8]) = (PAYLOAD_USER_DATA_UNREGISTERED, &[0, 0, 0, 1, 7]);
            let removed: (usize, &[u8]) = (PAYLOAD_USER_DATA_REGISTERED, &[0xB5, 0, 0x31]);
            let is_removed = |payload_type, _: &[u8]| payload_type == PAYLOAD_USER_DATA_REGISTERED;
            let au = [&nal(&[removed, kept])[..], &nal(&[removed]), slice].concat();
            assert_eq!(
                without_messages(&au, codec, is_removed),
                Some([&nal(&[kept]), slice].concat())
            );
            assert_eq!(without_messages(slice, codec, is_removed), None);
        }
    }

    #[test]
    fn payload_size_that_counts_emulation_prevention_bytes_still_parses() {
        let payload = [0, 0, 1, 0, 0, 2, 7, 7, 7, 7];
        let mut rbsp = alloc::vec![
            PAYLOAD_USER_DATA_UNREGISTERED as u8,
            payload.len() as u8 + 2
        ];
        rbsp.extend_from_slice(&payload);
        rbsp.push(0x80);
        let mut nal = alloc::vec![0, 0, 0, 1, 0x06];
        nal.extend_from_slice(&crate::annexb::add_emulation_prevention(&rbsp));
        assert_eq!(
            nal.len(),
            5 + rbsp.len() + 2,
            "precondition: two escape bytes"
        );

        let mut messages = Vec::new();
        for_each_message(&nal, VideoCodec::H264, |payload_type, body| {
            messages.push((payload_type, body.to_vec()))
        });
        assert_eq!(
            messages,
            [(PAYLOAD_USER_DATA_UNREGISTERED, payload.to_vec())]
        );

        rbsp[1] += 1;
        let mut nal = alloc::vec![0, 0, 0, 1, 0x06];
        nal.extend_from_slice(&crate::annexb::add_emulation_prevention(&rbsp));
        let mut count = 0;
        for_each_message(&nal, VideoCodec::H264, |_, _| count += 1);
        assert_eq!(count, 0, "an overrun past the escape bytes is malformed");
    }

    #[cfg(feature = "metadata")]
    fn mastering_payload() -> Vec<u8> {
        // BT.2020 primaries in SEI order (G, B, R), D65 white, 1000 / 0.005 nits.
        let mut p = Vec::new();
        for (x, y) in [
            (0.170, 0.797), // G
            (0.131, 0.046), // B
            (0.708, 0.292), // R
            (0.3127, 0.3290),
        ] {
            p.extend_from_slice(&(((x * 50_000.0) as u16).to_be_bytes()));
            p.extend_from_slice(&(((y * 50_000.0) as u16).to_be_bytes()));
        }
        p.extend_from_slice(&10_000_000u32.to_be_bytes()); // 1000 cd/m^2
        p.extend_from_slice(&50u32.to_be_bytes()); // 0.005 cd/m^2
        p
    }

    #[test]
    #[cfg(feature = "metadata")]
    fn parses_a_mastering_display_and_light_level_sei() {
        let mut au = alloc::vec![0x00, 0x00, 0x00, 0x01, 0x65, 0x88];
        let mut cll = Vec::new();
        cll.extend_from_slice(&1200u16.to_be_bytes());
        cll.extend_from_slice(&300u16.to_be_bytes());
        let mut stream = build_sei_nal(
            PAYLOAD_MASTERING_DISPLAY,
            &mastering_payload(),
            VideoCodec::H264,
        );
        stream.extend_from_slice(&build_sei_nal(
            PAYLOAD_CONTENT_LIGHT_LEVEL,
            &cll,
            VideoCodec::H264,
        ));
        stream.append(&mut au);

        let hdr = parse_au(&stream, VideoCodec::H264, PicTimingContext::default())
            .hdr
            .expect("HDR SEI parsed");
        let m = hdr.mastering.expect("mastering display present");
        // Primaries come back in R, G, B order.
        assert!((m.display_primaries[0].x - 0.708).abs() < 1e-4, "red x");
        assert!((m.display_primaries[1].y - 0.797).abs() < 1e-4, "green y");
        assert!((m.display_primaries[2].x - 0.131).abs() < 1e-4, "blue x");
        assert!((m.white_point.x - 0.3127).abs() < 1e-4);
        assert!((m.max_luminance - 1000.0).abs() < 1e-3);
        assert!((m.min_luminance - 0.005).abs() < 1e-6);
        assert_eq!(hdr.max_content_light_level, Some(1200));
        assert_eq!(hdr.max_frame_average_light_level, Some(300));
    }

    #[test]
    #[cfg(feature = "metadata")]
    fn a_truncated_mastering_sei_yields_no_metadata() {
        // A short payload must be rejected, not read past its end.
        let payload = mastering_payload();
        for cut in [0usize, 1, 12, 23] {
            let nal = build_sei_nal(PAYLOAD_MASTERING_DISPLAY, &payload[..cut], VideoCodec::H264);
            assert!(
                parse_au(&nal, VideoCodec::H264, PicTimingContext::default())
                    .hdr
                    .is_none(),
                "truncated to {cut} bytes must not parse"
            );
        }
    }

    #[test]
    #[cfg(feature = "metadata")]
    fn a_stream_without_hdr_sei_has_no_metadata() {
        let au = alloc::vec![0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00];
        assert!(parse_au(&au, VideoCodec::H264, PicTimingContext::default())
            .hdr
            .is_none());
    }

    #[test]
    #[cfg(feature = "metadata")]
    fn parses_an_h265_time_code() {
        use crate::annexb::BitWriter;
        let mut w = BitWriter::default();
        w.write_bits(1, 2); // num_clock_ts
        w.write_bit(1); // clock_timestamp_flag
        w.write_bit(0); // units_field_based_flag
        w.write_bits(0, 5); // counting_type
        w.write_bit(1); // full_timestamp_flag
        w.write_bit(0); // discontinuity_flag
        w.write_bit(1); // cnt_dropped_flag (drop frame)
                        // H.265 codes n_frames in 9 bits, so counts past 255 occur at high frame rates
        w.write_bits(300, 9); // n_frames
        w.write_bits(58, 6); // seconds_value
        w.write_bits(59, 6); // minutes_value
        w.write_bits(10, 5); // hours_value
        w.write_bits(0, 5); // time_offset_length
        w.align_to_byte();

        let tc = parse_time_code(&w.into_bytes()).expect("time_code parsed");
        assert_eq!(
            (tc.hours, tc.minutes, tc.seconds, tc.frames),
            (10, 59, 58, 300)
        );
        assert!(tc.drop_frame);
    }

    #[test]
    #[cfg(feature = "metadata")]
    fn parses_an_h264_pic_timing_with_hrd_delays() {
        use crate::annexb::BitWriter;
        let ctx = PicTimingContext {
            cpb_dpb_delays_present: true,
            cpb_removal_delay_length: 24,
            dpb_output_delay_length: 24,
            pic_struct_present: true,
            time_offset_length: 0,
        };
        let pic_timing = |nuit_field_based_flag: u32| {
            let mut w = BitWriter::default();
            w.write_bits(0, 24); // cpb_removal_delay
            w.write_bits(0, 24); // dpb_output_delay
            w.write_bits(0, 4); // pic_struct: one clock timestamp
            w.write_bit(1); // clock_timestamp_flag
            w.write_bits(0, 2); // ct_type
            w.write_bit(nuit_field_based_flag);
            w.write_bits(0, 5); // counting_type
            w.write_bit(1); // full_timestamp_flag
            w.write_bit(0); // discontinuity_flag
            w.write_bit(0); // cnt_dropped_flag
            w.write_bits(12, 8); // n_frames
            w.write_bits(34, 6); // seconds_value
            w.write_bits(56, 6); // minutes_value
            w.write_bits(7, 5); // hours_value
            w.align_to_byte();
            w.into_bytes()
        };
        let payload = pic_timing(1);

        let tc = parse_pic_timing(&payload, ctx).expect("pic_timing parsed");
        assert_eq!(
            (tc.hours, tc.minutes, tc.seconds, tc.frames),
            (7, 56, 34, 12)
        );
        assert!(!tc.drop_frame);
        let field_units = parse_pic_timing(&pic_timing(0), ctx).expect("pic_timing parsed");
        assert_eq!(field_units.frames, 6, "n_frames counts fields");

        // Without the VUI flag the message carries no timestamps at all, so the
        // same bytes must not be mined for one.
        let no_pic_struct = PicTimingContext {
            pic_struct_present: false,
            ..ctx
        };
        assert!(parse_pic_timing(&payload, no_pic_struct).is_none());
        // Mis-sized delays walk off the end rather than inventing a timecode.
        let truncated = PicTimingContext {
            cpb_removal_delay_length: 255,
            ..ctx
        };
        assert!(parse_pic_timing(&payload, truncated).is_none());
    }

    #[test]
    fn walks_h265_prefix_sei_messages() {
        let nal = build_sei_nal(PAYLOAD_CONTENT_LIGHT_LEVEL, &[0, 1, 0, 2], VideoCodec::H265);
        let mut seen = Vec::new();
        for_each_message(&nal, VideoCodec::H265, |ty, p| seen.push((ty, p.to_vec())));
        assert_eq!(seen, alloc::vec![(144usize, alloc::vec![0, 1, 0, 2])]);
    }
}
