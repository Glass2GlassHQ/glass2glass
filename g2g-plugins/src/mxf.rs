// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::{AudioFormat, CodecTag, ProResVariant, RawVideoFormat, TagNamespace, VideoCodec};

use crate::bereader::{be_u16, be_u32, be_u64};

pub(crate) type Label = [u8; 16];

// smpte labels differ in their registry version byte between writers
const LABEL_VERSION_BYTE: usize = 7;

fn label_starts_with(label: &[u8], prefix: &[u8]) -> bool {
    label.len() >= prefix.len()
        && label
            .iter()
            .zip(prefix)
            .enumerate()
            .all(|(at, (a, b))| at == LABEL_VERSION_BYTE || a == b)
}

pub(crate) const PARTITION_PACK: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01,
];
pub(crate) const PRIMER_PACK_KIND: u8 = 0x05;
pub(crate) const INDEX_SEGMENT_KIND: u8 = 0x10;
pub(crate) const RANDOM_INDEX_PACK_KIND: u8 = 0x11;
pub(crate) const INDEX_SEGMENT: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01,
];
pub(crate) const HEADER_SET: [u8; 14] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0d, 0x01, 0x01, 0x01, 0x01, 0x01,
];
pub(crate) const FILL: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x10, 0x01, 0x00, 0x00, 0x00,
];
pub(crate) const ESSENCE_ELEMENT: [u8; 12] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01,
];
const ENCRYPTED_TRIPLET: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x04, 0x01, 0x07, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x7e, 0x01, 0x00,
];
// the first byte of every key, smpte's object identifier
const KEY_START: u8 = 0x06;
// avid's private sets are keyed by uuids with swapped halves, which start with the rfc 4122 variant bits 10
const SWAPPED_UUID_FIRST_BYTES: core::ops::RangeInclusive<u8> = 0x80..=0xbf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartitionKind {
    Header,
    Body,
    Footer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeyKind {
    Partition(PartitionKind),
    Primer,
    HeaderSet(u8),
    IndexSegment,
    RandomIndexPack,
    Fill,
    Essence { track_number: u32 },
    EncryptedEssence,
    Other,
}

pub(crate) fn key_kind(key: &Label) -> KeyKind {
    if label_starts_with(key, &PARTITION_PACK) {
        return match key[13] {
            0x02 => KeyKind::Partition(PartitionKind::Header),
            0x03 => KeyKind::Partition(PartitionKind::Body),
            0x04 => KeyKind::Partition(PartitionKind::Footer),
            PRIMER_PACK_KIND => KeyKind::Primer,
            RANDOM_INDEX_PACK_KIND => KeyKind::RandomIndexPack,
            _ => KeyKind::Other,
        };
    }
    if label_starts_with(key, &INDEX_SEGMENT) && key[13] == INDEX_SEGMENT_KIND {
        return KeyKind::IndexSegment;
    }
    if label_starts_with(key, &HEADER_SET) {
        return KeyKind::HeaderSet(key[14]);
    }
    if label_starts_with(key, &FILL) {
        return KeyKind::Fill;
    }
    if label_starts_with(key, &ENCRYPTED_TRIPLET) {
        return KeyKind::EncryptedEssence;
    }
    if label_starts_with(key, &ESSENCE_ELEMENT) {
        let track_number = u32::from_be_bytes([key[12], key[13], key[14], key[15]]);
        return KeyKind::Essence { track_number };
    }
    KeyKind::Other
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Klv {
    pub key: Label,
    pub header_len: usize,
    pub value_len: u64,
}

impl Klv {
    pub(crate) fn total_len(&self) -> Option<u64> {
        self.value_len.checked_add(self.header_len as u64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KlvError {
    Truncated,
    Malformed,
}

const KEY_LEN: usize = 16;
// ber lengths past eight bytes overflow a u64
const MAX_BER_LENGTH_BYTES: usize = 8;

pub(crate) fn read_klv(data: &[u8]) -> Result<Klv, KlvError> {
    let key: Label = data
        .get(..KEY_LEN)
        .ok_or(KlvError::Truncated)?
        .try_into()
        .map_err(|_| KlvError::Truncated)?;
    if key[0] != KEY_START && !SWAPPED_UUID_FIRST_BYTES.contains(&key[0]) {
        return Err(KlvError::Malformed);
    }
    let first = *data.get(KEY_LEN).ok_or(KlvError::Truncated)?;
    if first < 0x80 {
        return Ok(Klv {
            key,
            header_len: KEY_LEN + 1,
            value_len: u64::from(first),
        });
    }
    let length_bytes = usize::from(first & 0x7f);
    if length_bytes == 0 || length_bytes > MAX_BER_LENGTH_BYTES {
        return Err(KlvError::Malformed);
    }
    let start = KEY_LEN + 1;
    let bytes = data
        .get(start..start + length_bytes)
        .ok_or(KlvError::Truncated)?;
    let value_len = bytes
        .iter()
        .fold(0u64, |length, byte| (length << 8) | u64::from(*byte));
    Ok(Klv {
        key,
        header_len: start + length_bytes,
        value_len,
    })
}

// a klv whose value lies wholly inside `data`, with that value
pub(crate) fn whole_klv(data: &[u8]) -> Result<(Klv, &[u8]), KlvError> {
    let klv = read_klv(data)?;
    let end = klv
        .total_len()
        .and_then(|end| usize::try_from(end).ok())
        .ok_or(KlvError::Malformed)?;
    let value = data.get(klv.header_len..end).ok_or(KlvError::Truncated)?;
    Ok((klv, value))
}

pub(crate) fn klvs(mut data: &[u8]) -> impl Iterator<Item = (Klv, &[u8])> {
    core::iter::from_fn(move || {
        let (klv, value) = whole_klv(data).ok()?;
        data = &data[klv.header_len + value.len()..];
        Some((klv, value))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PartitionPack {
    pub op_atom: bool,
    pub header_byte_count: u64,
    pub body_offset: u64,
    pub body_sid: u32,
}

const OPERATIONAL_PATTERN_AT: usize = 64;
const OP_ATOM: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x02, 0x0d, 0x01, 0x02, 0x01, 0x10,
];

pub(crate) fn partition_pack(value: &[u8]) -> Option<PartitionPack> {
    let operational_pattern = value.get(OPERATIONAL_PATTERN_AT..OPERATIONAL_PATTERN_AT + 16)?;
    Some(PartitionPack {
        op_atom: label_starts_with(operational_pattern, &OP_ATOM),
        header_byte_count: be_u64(value, 32)?,
        body_offset: be_u64(value, 52)?,
        body_sid: be_u32(value, 60)?,
    })
}

const RANDOM_INDEX_ENTRY_LEN: usize = 12;
const RANDOM_INDEX_LENGTH_FIELD: usize = 4;

// the byte offset of every partition, in file order
pub(crate) fn random_index_pack(value: &[u8]) -> Option<Vec<u64>> {
    let entries = value.len().checked_sub(RANDOM_INDEX_LENGTH_FIELD)?;
    if entries % RANDOM_INDEX_ENTRY_LEN != 0 {
        return None;
    }
    value[..entries]
        .as_chunks::<RANDOM_INDEX_ENTRY_LEN>()
        .0
        .iter()
        .map(|entry| be_u64(entry, 4))
        .collect()
}

// the overall length the random index pack ends with, which locates it from the end of the file
pub(crate) fn random_index_pack_len(file_tail: &[u8]) -> Option<u64> {
    let at = file_tail.len().checked_sub(RANDOM_INDEX_LENGTH_FIELD)?;
    be_u32(file_tail, at).map(u64::from)
}

// ---- header metadata ----

pub(crate) type InstanceUid = [u8; 16];

pub(crate) const INSTANCE_UID_TAG: u16 = 0x3c0a;

struct LocalSet<'a> {
    kind: u8,
    items: Vec<(u16, &'a [u8])>,
}

impl<'a> LocalSet<'a> {
    fn uid(&self) -> Option<InstanceUid> {
        self.reference(INSTANCE_UID_TAG)
    }

    fn item(&self, tag: u16) -> Option<&'a [u8]> {
        self.items
            .iter()
            .find(|(item_tag, _)| *item_tag == tag)
            .map(|(_, value)| *value)
    }

    fn u8(&self, tag: u16) -> Option<u8> {
        self.item(tag)?.first().copied()
    }

    fn u32(&self, tag: u16) -> Option<u32> {
        be_u32(self.item(tag)?, 0)
    }

    fn i64(&self, tag: u16) -> Option<i64> {
        be_u64(self.item(tag)?, 0).map(|value| value as i64)
    }

    fn label(&self, tag: u16) -> Option<Label> {
        self.item(tag)?.get(..16)?.try_into().ok()
    }

    fn rational(&self, tag: u16) -> Option<Rational> {
        let value = self.item(tag)?;
        Rational::new(be_u32(value, 0)?, be_u32(value, 4)?)
    }

    fn references(&self, tag: u16) -> Vec<InstanceUid> {
        self.item(tag).map(batch).unwrap_or_default()
    }

    fn reference(&self, tag: u16) -> Option<InstanceUid> {
        self.item(tag)?.get(..16)?.try_into().ok()
    }
}

const BATCH_HEADER_LEN: usize = 8;

// Sony MPEG-4 Visual decoder configuration is a private descriptor item.
const SONY_MPEG4_CONFIG: Label = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0e, 0x06, 0x06, 0x02, 0x02, 0x01, 0x00, 0x00,
];
pub(crate) const PRIMER_ENTRY_LEN: usize = 2 + core::mem::size_of::<Label>();

fn primer_tag(value: &[u8], label: &Label) -> Option<u16> {
    let count = usize::try_from(be_u32(value, 0)?).ok()?;
    if be_u32(value, 4)? != PRIMER_ENTRY_LEN as u32 {
        return None;
    }
    let records = value
        .get(BATCH_HEADER_LEN..)?
        .get(..count.checked_mul(PRIMER_ENTRY_LEN)?)?;
    let entry = records
        .as_chunks::<PRIMER_ENTRY_LEN>()
        .0
        .iter()
        .find(|entry| label_starts_with(&entry[2..], label))?;
    be_u16(entry, 0)
}

fn batch(value: &[u8]) -> Vec<InstanceUid> {
    let (Some(count), Some(item_len)) = (be_u32(value, 0), be_u32(value, 4)) else {
        return Vec::new();
    };
    if item_len != 16 {
        return Vec::new();
    }
    value
        .get(BATCH_HEADER_LEN..)
        .unwrap_or_default()
        .as_chunks::<16>()
        .0
        .iter()
        .take(count as usize)
        .copied()
        .collect()
}

fn local_set(kind: u8, value: &[u8]) -> Option<LocalSet<'_>> {
    let mut items = Vec::new();
    let mut at = 0;
    while at < value.len() {
        let tag = be_u16(value, at)?;
        let len = usize::from(be_u16(value, at + 2)?);
        let item = value.get(at + 4..at + 4 + len)?;
        items.push((tag, item));
        at += 4 + len;
    }
    Some(LocalSet { kind, items })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rational {
    pub numerator: u32,
    pub denominator: u32,
}

impl Rational {
    fn new(numerator: u32, denominator: u32) -> Option<Self> {
        // mxf rationals are signed, a negative or zero part is no rate
        let positive = |part: u32| part > 0 && part <= i32::MAX as u32;
        (positive(numerator) && positive(denominator)).then_some(Rational {
            numerator,
            denominator,
        })
    }

    // nanoseconds from the start to edit unit `units`, None past u64
    pub(crate) fn units_to_ns(self, units: u64) -> Option<u64> {
        let ns = u128::from(units) * u128::from(self.denominator) * 1_000_000_000
            / u128::from(self.numerator);
        u64::try_from(ns).ok()
    }

    // the edit unit that covers `ns`
    pub(crate) fn ns_to_units(self, ns: u64) -> u64 {
        let units = u128::from(ns) * u128::from(self.numerator)
            / (u128::from(self.denominator) * 1_000_000_000);
        u64::try_from(units).unwrap_or(u64::MAX)
    }
}

pub(crate) const SOURCE_PACKAGE: u8 = 0x37;
pub(crate) const TIMELINE_TRACK: u8 = 0x3b;
pub(crate) const SEQUENCE: u8 = 0x0f;
pub(crate) const ESSENCE_CONTAINER_DATA: u8 = 0x23;
pub(crate) const MULTIPLE_DESCRIPTOR: u8 = 0x44;
pub(crate) const CDCI_DESCRIPTOR: u8 = 0x28;
pub(crate) const RGBA_DESCRIPTOR: u8 = 0x29;
const PICTURE_DESCRIPTORS: [u8; 4] = [0x27, CDCI_DESCRIPTOR, RGBA_DESCRIPTOR, 0x51];
pub(crate) const GENERIC_SOUND_DESCRIPTOR: u8 = 0x42;
pub(crate) const AES3_DESCRIPTOR: u8 = 0x47;
pub(crate) const WAVE_DESCRIPTOR: u8 = 0x48;
const SOUND_DESCRIPTORS: [u8; 3] = [GENERIC_SOUND_DESCRIPTOR, AES3_DESCRIPTOR, WAVE_DESCRIPTOR];

pub(crate) const PACKAGE_UID_TAG: u16 = 0x4401;
pub(crate) const PACKAGE_TRACKS_TAG: u16 = 0x4403;
pub(crate) const PACKAGE_DESCRIPTOR_TAG: u16 = 0x4701;
pub(crate) const LINKED_PACKAGE_UID_TAG: u16 = 0x2701;
pub(crate) const TRACK_ID_TAG: u16 = 0x4801;
pub(crate) const TRACK_NUMBER_TAG: u16 = 0x4804;
pub(crate) const TRACK_SEQUENCE_TAG: u16 = 0x4803;
pub(crate) const EDIT_RATE_TAG: u16 = 0x4b01;
pub(crate) const COMPONENT_DURATION_TAG: u16 = 0x0202;
pub(crate) const SUB_DESCRIPTORS_TAG: u16 = 0x3f01;
pub(crate) const LINKED_TRACK_ID_TAG: u16 = 0x3006;
const CONTAINER_DURATION_TAG: u16 = 0x3002;
pub(crate) const ESSENCE_CONTAINER_TAG: u16 = 0x3004;
pub(crate) const STORED_WIDTH_TAG: u16 = 0x3203;
pub(crate) const STORED_HEIGHT_TAG: u16 = 0x3202;
pub(crate) const DISPLAY_WIDTH_TAG: u16 = 0x3209;
pub(crate) const DISPLAY_HEIGHT_TAG: u16 = 0x3208;
pub(crate) const FRAME_LAYOUT_TAG: u16 = 0x320c;
pub(crate) const PICTURE_CODING_TAG: u16 = 0x3201;
const IMAGE_START_OFFSET_TAG: u16 = 0x3213;
const IMAGE_END_OFFSET_TAG: u16 = 0x3214;
pub(crate) const COMPONENT_DEPTH_TAG: u16 = 0x3301;
pub(crate) const HORIZONTAL_SUBSAMPLING_TAG: u16 = 0x3302;
pub(crate) const VERTICAL_SUBSAMPLING_TAG: u16 = 0x3308;
const REVERSED_BYTE_ORDER_TAG: u16 = 0x330b;
pub(crate) const PIXEL_LAYOUT_TAG: u16 = 0x3401;
pub(crate) const AUDIO_SAMPLING_RATE_TAG: u16 = 0x3d03;
pub(crate) const CHANNEL_COUNT_TAG: u16 = 0x3d07;
pub(crate) const QUANTIZATION_BITS_TAG: u16 = 0x3d01;

// the fourcc avi and matroska give every dv stream
pub(crate) const DV_FOURCC: [u8; 4] = *b"dvsd";
pub(crate) const DV_CODEC: VideoCodec = VideoCodec::Tagged(CodecTag {
    namespace: TagNamespace::Riff,
    tag: u32::from_le_bytes(DV_FOURCC),
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Essence {
    Video {
        codec: VideoCodec,
        width: u32,
        height: u32,
    },
    RawVideo {
        format: RawVideoFormat,
        width: u32,
        height: u32,
        // bytes of each stored picture ahead of its pixels and behind them
        padding_before: u32,
        padding_after: u32,
    },
    Pcm {
        format: AudioFormat,
        channels: u8,
        sample_rate: u32,
        packing: PcmPacking,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PcmPacking {
    Packed,
    D10Aes3,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EssenceTrack {
    pub track_number: u32,
    pub edit_rate: Rational,
    pub duration: Option<u64>,
    pub essence: Essence,
    pub mpeg4_config: Option<Vec<u8>>,
    // one klv holds the whole track, which index offsets cut into edit units
    pub clip_wrapped: bool,
}

#[derive(Debug, Default)]
pub(crate) struct HeaderMetadata {
    pub tracks: Vec<EssenceTrack>,
    // tracks with an essence the demuxer has no caps for, by their essence container label
    pub unsupported: Vec<Label>,
    // bytes before the header partition, which partition and index offsets do not count
    pub run_in: usize,
}

pub(crate) fn header_metadata(data: &[u8], op_atom: bool) -> HeaderMetadata {
    let mut mpeg4_config_tag = None;
    let sets: Vec<LocalSet> = klvs(data)
        .filter_map(|(klv, value)| match key_kind(&klv.key) {
            KeyKind::HeaderSet(kind) => local_set(kind, value),
            KeyKind::Primer => {
                mpeg4_config_tag =
                    mpeg4_config_tag.or_else(|| primer_tag(value, &SONY_MPEG4_CONFIG));
                None
            }
            _ => None,
        })
        .collect();
    let by_uid = |uid: &InstanceUid| sets.iter().find(|set| set.uid() == Some(*uid));
    let mut metadata = HeaderMetadata::default();
    for package in file_packages(&sets) {
        let descriptor = package
            .reference(PACKAGE_DESCRIPTOR_TAG)
            .and_then(|uid| by_uid(&uid));
        let Some(descriptor) = descriptor else {
            continue;
        };
        let descriptors: Vec<&LocalSet> = match descriptor.kind {
            MULTIPLE_DESCRIPTOR => descriptor
                .references(SUB_DESCRIPTORS_TAG)
                .iter()
                .filter_map(&by_uid)
                .collect(),
            _ => Vec::from([descriptor]),
        };
        let tracks: Vec<&LocalSet> = package
            .references(PACKAGE_TRACKS_TAG)
            .iter()
            .filter_map(&by_uid)
            .filter(|track| track.kind == TIMELINE_TRACK)
            .filter(|track| {
                track
                    .u32(TRACK_NUMBER_TAG)
                    .is_some_and(|number| number != 0)
            })
            .collect();
        for track in &tracks {
            let track_id = track.u32(TRACK_ID_TAG);
            let linked = descriptors
                .iter()
                .find(|descriptor| descriptor.u32(LINKED_TRACK_ID_TAG) == track_id);
            let only = (descriptors.len() == 1 && tracks.len() == 1).then(|| &descriptors[0]);
            let Some(descriptor) = linked.or(only) else {
                continue;
            };
            let (Some(track_number), Some(edit_rate)) =
                (track.u32(TRACK_NUMBER_TAG), track.rational(EDIT_RATE_TAG))
            else {
                continue;
            };
            let Some(essence) = essence(descriptor) else {
                if let Some(label) = descriptor.label(ESSENCE_CONTAINER_TAG) {
                    metadata.unsupported.push(label);
                }
                continue;
            };
            let sequence_duration = track
                .reference(TRACK_SEQUENCE_TAG)
                .and_then(|uid| by_uid(&uid))
                .filter(|sequence| sequence.kind == SEQUENCE)
                .and_then(|sequence| sequence.i64(COMPONENT_DURATION_TAG));
            let duration = sequence_duration
                .or_else(|| descriptor.i64(CONTAINER_DURATION_TAG))
                .and_then(|duration| u64::try_from(duration).ok())
                .filter(|duration| *duration > 0);
            let clip_wrapped = !matches!(
                essence,
                Essence::Pcm {
                    packing: PcmPacking::D10Aes3,
                    ..
                }
            ) && (op_atom
                || descriptor
                    .label(ESSENCE_CONTAINER_TAG)
                    .is_some_and(|label| names_clip_wrapping(&label)));
            let mpeg4_config = match essence {
                Essence::Video {
                    codec: VideoCodec::Mpeg4Part2,
                    ..
                } => mpeg4_config_tag
                    .and_then(|tag| descriptor.item(tag))
                    .filter(|data| crate::mpeg4videoparse::has_vol_header(data))
                    .map(<[u8]>::to_vec),
                _ => None,
            };
            metadata.tracks.push(EssenceTrack {
                track_number,
                edit_rate,
                duration,
                essence,
                mpeg4_config,
                clip_wrapped,
            });
        }
    }
    metadata
}

// the source packages this file's essence belongs to, or every source package with a descriptor
// when no essence container data names them
fn file_packages<'a, 'b>(sets: &'b [LocalSet<'a>]) -> Vec<&'b LocalSet<'a>> {
    let linked: Vec<&[u8]> = sets
        .iter()
        .filter(|set| set.kind == ESSENCE_CONTAINER_DATA)
        .filter_map(|set| set.item(LINKED_PACKAGE_UID_TAG))
        .collect();
    let source_packages = sets.iter().filter(|set| set.kind == SOURCE_PACKAGE);
    let named: Vec<&LocalSet> = source_packages
        .clone()
        .filter(|package| {
            package
                .item(PACKAGE_UID_TAG)
                .is_some_and(|uid| linked.contains(&uid))
        })
        .collect();
    if !named.is_empty() {
        return named;
    }
    source_packages
        .filter(|package| package.item(PACKAGE_DESCRIPTOR_TAG).is_some())
        .collect()
}

// generic container mappings, smpte st 379-2, by byte 13 of the essence container label
pub(crate) const CONTAINER_LABEL: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02,
];
pub(crate) const D10_MAPPING: u8 = 0x01;
const DV_MAPPING: u8 = 0x02;
pub(crate) const MPEG_ES_MAPPING: u8 = 0x04;
pub(crate) const PCM_MAPPING: u8 = 0x06;
pub(crate) const ALAW_MAPPING: u8 = 0x0a;
pub(crate) const JPEG2000_MAPPING: u8 = 0x0c;
pub(crate) const AVC_MAPPING: u8 = 0x10;
pub(crate) const VC3_MAPPING: u8 = 0x11;
pub(crate) const PRORES_MAPPING: u8 = 0x1c;
const UNCOMPRESSED_MAPPING: u8 = 0x05;

pub(crate) fn essence_container_name(label: &Label) -> String {
    if *label == AVID_ESSENCE_CONTAINER {
        return String::from("Avid essence");
    }
    // one whose pixel layout has no raw video format here
    if label_starts_with(label, &CONTAINER_LABEL) && label[13] == UNCOMPRESSED_MAPPING {
        return String::from("uncompressed picture");
    }
    let hex: String = label.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("MXF essence container {hex}")
}

// byte 14 of the sound mappings: bwf and aes3, each frame then clip wrapped
const PCM_CLIP_WRAPPINGS: [u8; 2] = [0x02, 0x04];
const ALAW_CLIP_WRAPPING: u8 = 0x02;
// byte 15 of the dv and uncompressed picture mappings, smpte st 383 and 384
const PICTURE_CLIP_WRAPPING: u8 = 0x02;

fn names_clip_wrapping(container: &Label) -> bool {
    match container[13] {
        PCM_MAPPING => PCM_CLIP_WRAPPINGS.contains(&container[14]),
        ALAW_MAPPING => container[14] == ALAW_CLIP_WRAPPING,
        DV_MAPPING | UNCOMPRESSED_MAPPING => container[15] == PICTURE_CLIP_WRAPPING,
        _ => false,
    }
}

pub(crate) const PICTURE_CODING: [u8; 12] = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x04, 0x01, 0x02, 0x02,
];
// byte 12 then 13 of a picture coding label, the h.264 profiles under mpeg compression
const AVC_CODINGS: [[u8; 2]; 2] = [[0x01, 0x31], [0x01, 0x32]];
const MPEG4_VISUAL_CODING: [u8; 2] = [0x01, 0x20];
pub(crate) const PRORES_CODING: [u8; 2] = [0x03, 0x06];
const MAX_CHANNELS: u32 = u8::MAX as u32;
// avid media composer labels its op-atom essence with this private container label
const AVID_ESSENCE_CONTAINER: Label = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0xff, 0x4b, 0x46, 0x41, 0x41, 0x00, 0x0d, 0x4d, 0x4f,
];

fn essence(descriptor: &LocalSet) -> Option<Essence> {
    let container = descriptor.label(ESSENCE_CONTAINER_TAG)?;
    if container == AVID_ESSENCE_CONTAINER && descriptor.kind == WAVE_DESCRIPTOR {
        return pcm(descriptor, PcmPacking::Packed);
    }
    if !label_starts_with(&container, &CONTAINER_LABEL) {
        return None;
    }
    let mapping = container[13];
    if mapping == PCM_MAPPING {
        return pcm(descriptor, PcmPacking::Packed);
    }
    if mapping == ALAW_MAPPING {
        return sound(descriptor, AudioFormat::Alaw, PcmPacking::Packed);
    }
    if mapping == D10_MAPPING && SOUND_DESCRIPTORS.contains(&descriptor.kind) {
        return pcm(descriptor, PcmPacking::D10Aes3);
    }
    if mapping == UNCOMPRESSED_MAPPING {
        return uncompressed_picture(descriptor);
    }
    let coding = descriptor
        .label(PICTURE_CODING_TAG)
        .filter(|coding| label_starts_with(coding, &PICTURE_CODING));
    let coding_bytes = coding.map(|coding| [coding[12], coding[13]]);
    let codec = match mapping {
        D10_MAPPING => VideoCodec::Mpeg2,
        DV_MAPPING => DV_CODEC,
        MPEG_ES_MAPPING if coding_bytes.is_some_and(|bytes| AVC_CODINGS.contains(&bytes)) => {
            VideoCodec::H264
        }
        MPEG_ES_MAPPING if coding_bytes == Some(MPEG4_VISUAL_CODING) => VideoCodec::Mpeg4Part2,
        MPEG_ES_MAPPING => VideoCodec::Mpeg2,
        AVC_MAPPING => VideoCodec::H264,
        JPEG2000_MAPPING => VideoCodec::Jpeg2000,
        VC3_MAPPING => VideoCodec::DnxHd,
        PRORES_MAPPING => {
            let coding = coding.filter(|coding| coding[12..14] == PRORES_CODING)?;
            let variant = ProResVariant::ALL.get(usize::from(coding[14]).checked_sub(1)?)?;
            VideoCodec::ProRes { variant: *variant }
        }
        _ => return None,
    };
    if !PICTURE_DESCRIPTORS.contains(&descriptor.kind) {
        return None;
    }
    // stored sizes are padded to whole macroblocks
    let width = descriptor
        .u32(DISPLAY_WIDTH_TAG)
        .or_else(|| descriptor.u32(STORED_WIDTH_TAG))?;
    let field_height = descriptor
        .u32(DISPLAY_HEIGHT_TAG)
        .or_else(|| descriptor.u32(STORED_HEIGHT_TAG))?;
    let height = match descriptor.u8(FRAME_LAYOUT_TAG) {
        Some(SEPARATE_FIELDS | MIXED_FIELDS) => field_height.checked_mul(2)?,
        _ => field_height,
    };
    (width > 0 && height > 0).then_some(Essence::Video {
        codec,
        width,
        height,
    })
}

// an rgba descriptor's pixel layout: each component's letter then its bit depth
const PIXEL_LAYOUTS: [(&[u8], RawVideoFormat); 6] = [
    (b"R\x08G\x08B\x08", RawVideoFormat::Rgb8),
    (b"B\x08G\x08R\x08", RawVideoFormat::Bgr8),
    (b"R\x08G\x08B\x08A\x08", RawVideoFormat::Rgba8),
    (b"B\x08G\x08R\x08A\x08", RawVideoFormat::Bgra8),
    (b"A\x08R\x08G\x08B\x08", RawVideoFormat::Argb8),
    (b"B\x08G\x08R\x08F\x08", RawVideoFormat::Bgrx8),
];

const PACKED_422_FORMATS: [RawVideoFormat; 2] = [RawVideoFormat::Uyvy, RawVideoFormat::Yuyv];

pub(crate) fn uncompressed_formats() -> impl Iterator<Item = RawVideoFormat> {
    PIXEL_LAYOUTS
        .into_iter()
        .map(|(_, format)| format)
        .chain(PACKED_422_FORMATS)
}

fn uncompressed_picture(descriptor: &LocalSet) -> Option<Essence> {
    let format = match descriptor.kind {
        RGBA_DESCRIPTOR => {
            let layout = descriptor.item(PIXEL_LAYOUT_TAG)?;
            PIXEL_LAYOUTS
                .into_iter()
                .find(|(components, _)| {
                    layout
                        .strip_prefix(*components)
                        .is_some_and(|rest| rest.first().is_none_or(|&code| code == 0))
                })
                .map(|(_, format)| format)?
        }
        CDCI_DESCRIPTOR => packed_422(descriptor)?,
        _ => return None,
    };
    let stored_height = descriptor.u32(STORED_HEIGHT_TAG)?;
    let height = match descriptor.u8(FRAME_LAYOUT_TAG) {
        None | Some(FULL_FRAME) => stored_height,
        Some(MIXED_FIELDS) => stored_height.checked_mul(2)?,
        _ => return None,
    };
    let width = descriptor.u32(STORED_WIDTH_TAG)?;
    (width > 0 && height > 0).then(|| Essence::RawVideo {
        format,
        width,
        height,
        padding_before: descriptor.u32(IMAGE_START_OFFSET_TAG).unwrap_or(0),
        padding_after: descriptor.u32(IMAGE_END_OFFSET_TAG).unwrap_or(0),
    })
}

fn packed_422(descriptor: &LocalSet) -> Option<RawVideoFormat> {
    // gst's mxfmux writes a depth of 0
    let eight_bit = matches!(descriptor.u32(COMPONENT_DEPTH_TAG), None | Some(0 | 8));
    let subsampling = (
        descriptor.u32(HORIZONTAL_SUBSAMPLING_TAG)?,
        descriptor.u32(VERTICAL_SUBSAMPLING_TAG).unwrap_or(0),
    );
    // smpte st 377-1 divides the width by 2, gst's mxfmux writes the power of two
    if !eight_bit || !matches!(subsampling, (2, 0 | 1) | (1, 0)) {
        return None;
    }
    let [luma_second, luma_first] = PACKED_422_FORMATS;
    Some(match descriptor.u8(REVERSED_BYTE_ORDER_TAG) {
        None | Some(0) => luma_second,
        Some(_) => luma_first,
    })
}

const FULL_FRAME: u8 = 0;
// smpte st 377-1 frame layouts whose stored height is one field's
pub(crate) const SEPARATE_FIELDS: u8 = 1;
const MIXED_FIELDS: u8 = 3;

// the sample format of each quantization bit depth a sound descriptor can state
pub(crate) const QUANTIZATION_FORMATS: [(u32, AudioFormat); 3] = [
    (16, AudioFormat::PcmS16Le),
    (24, AudioFormat::PcmS24Le),
    (32, AudioFormat::PcmS32Le),
];

fn pcm(descriptor: &LocalSet, packing: PcmPacking) -> Option<Essence> {
    let bits = descriptor.u32(QUANTIZATION_BITS_TAG)?;
    let (_, format) = QUANTIZATION_FORMATS
        .into_iter()
        .find(|(depth, _)| *depth == bits)?;
    sound(descriptor, format, packing)
}

fn sound(descriptor: &LocalSet, format: AudioFormat, packing: PcmPacking) -> Option<Essence> {
    if !SOUND_DESCRIPTORS.contains(&descriptor.kind) {
        return None;
    }
    let channels = descriptor.u32(CHANNEL_COUNT_TAG)?;
    let max_channels = match packing {
        PcmPacking::Packed => MAX_CHANNELS,
        PcmPacking::D10Aes3 => D10_CHANNELS as u32,
    };
    if channels == 0 || channels > max_channels {
        return None;
    }
    let rate = descriptor.rational(AUDIO_SAMPLING_RATE_TAG)?;
    if rate.numerator % rate.denominator != 0 {
        return None;
    }
    let sample_rate = rate.numerator / rate.denominator;
    if packing == PcmPacking::D10Aes3
        && (sample_rate != D10_SAMPLE_RATE || format == AudioFormat::PcmS32Le)
    {
        return None;
    }
    Some(Essence::Pcm {
        format,
        channels: channels as u8,
        sample_rate,
        packing,
    })
}

pub(crate) const D10_CHANNELS: usize = 8;
const D10_SAMPLE_RATE: u32 = 48_000;
pub(crate) const D10_WORD_BYTES: usize = 4;
const D10_SAMPLE_ROW_BYTES: usize = D10_CHANNELS * D10_WORD_BYTES;
const D10_HEADER_BYTES: usize = 4;
pub(crate) const MAX_D10_SOUND_BYTES: u64 =
    (D10_HEADER_BYTES + u16::MAX as usize * D10_SAMPLE_ROW_BYTES) as u64;

/// Unpack the frame-wrapped PCM words of the SMPTE ST 331 eight-channel element.
pub(crate) fn d10_pcm(value: &[u8], format: AudioFormat, channels: u8) -> Option<(Vec<u8>, u64)> {
    let [flags, count_lo, count_hi, valid, words @ ..] = value else {
        return None;
    };
    let samples = usize::from(u16::from_le_bytes([*count_lo, *count_hi]));
    let channels = usize::from(channels);
    if words.len() != samples * D10_SAMPLE_ROW_BYTES || !(1..=D10_CHANNELS).contains(&channels) {
        return None;
    }
    let (bytes, shift) = match format {
        AudioFormat::PcmS16Le => (2, 12),
        AudioFormat::PcmS24Le => (3, 4),
        _ => return None,
    };
    const FVUCP_ACTIVE: u8 = 0x80;
    const AES3_INVALID_SAMPLE: u32 = 1 << 28;
    let mut pcm = Vec::with_capacity(samples * channels * bytes);
    let (rows, _) = words.as_chunks::<D10_SAMPLE_ROW_BYTES>();
    for row in rows {
        let (words, _) = row.as_chunks::<D10_WORD_BYTES>();
        for (channel, &word) in words.iter().take(channels).enumerate() {
            let word = u32::from_le_bytes(word);
            let invalid = valid & (1 << channel) == 0
                || flags & FVUCP_ACTIVE != 0 && word & AES3_INVALID_SAMPLE != 0;
            // Keep the descriptor's channel order and silence unused slots.
            let sample = if invalid { 0 } else { word >> shift };
            pcm.extend_from_slice(&sample.to_le_bytes()[..bytes]);
        }
    }
    Some((pcm, samples as u64))
}

// ---- index tables ----

pub(crate) const INDEX_EDIT_RATE_TAG: u16 = 0x3f0b;
pub(crate) const INDEX_START_TAG: u16 = 0x3f0c;
pub(crate) const INDEX_DURATION_TAG: u16 = 0x3f0d;
pub(crate) const EDIT_UNIT_BYTE_COUNT_TAG: u16 = 0x3f05;
pub(crate) const INDEX_BODY_SID_TAG: u16 = 0x3f07;
pub(crate) const INDEX_ENTRY_ARRAY_TAG: u16 = 0x3f0a;
// temporal offset, key frame offset, flags and stream offset
const INDEX_ENTRY_MIN_LEN: usize = 11;
pub(crate) const RANDOM_ACCESS_FLAG: u8 = 0x80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IndexEntry {
    pub temporal_offset: i8,
    pub key_frame_offset: i8,
    pub random_access: bool,
    pub stream_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexSegment {
    pub edit_rate: Rational,
    pub start: u64,
    pub duration: u64,
    pub edit_unit_byte_count: u32,
    pub body_sid: u32,
    pub entries: Vec<IndexEntry>,
}

pub(crate) fn index_segment(value: &[u8]) -> Option<IndexSegment> {
    let set = local_set(INDEX_SEGMENT_KIND, value)?;
    let entries = set
        .item(INDEX_ENTRY_ARRAY_TAG)
        .map(index_entries)
        .unwrap_or(Some(Vec::new()))?;
    let edit_unit_byte_count = set.u32(EDIT_UNIT_BYTE_COUNT_TAG).unwrap_or(0);
    let duration = set
        .i64(INDEX_DURATION_TAG)
        .and_then(|duration| u64::try_from(duration).ok())
        .unwrap_or(0);
    Some(IndexSegment {
        edit_rate: set.rational(INDEX_EDIT_RATE_TAG)?,
        start: u64::try_from(set.i64(INDEX_START_TAG)?).ok()?,
        // smpte st 377-1: a segment of constant-size edit units with duration 0 covers the whole essence
        duration: match (edit_unit_byte_count, duration) {
            (1.., 0) => u64::MAX,
            _ => duration,
        },
        edit_unit_byte_count,
        body_sid: set.u32(INDEX_BODY_SID_TAG).unwrap_or(0),
        entries,
    })
}

fn index_entries(value: &[u8]) -> Option<Vec<IndexEntry>> {
    let count = be_u32(value, 0)? as usize;
    let len = be_u32(value, 4)? as usize;
    if len < INDEX_ENTRY_MIN_LEN {
        return None;
    }
    let entries = value.get(BATCH_HEADER_LEN..)?;
    if entries.len() / len < count {
        return None;
    }
    entries
        .chunks_exact(len)
        .take(count)
        .map(|entry| {
            Some(IndexEntry {
                temporal_offset: entry[0] as i8,
                key_frame_offset: entry[1] as i8,
                random_access: entry[2] & RANDOM_ACCESS_FLAG != 0,
                stream_offset: be_u64(entry, 3)?,
            })
        })
        .collect()
}

fn skip_fill(file: &[u8], mut at: usize) -> Option<usize> {
    loop {
        let (klv, value) = whole_klv(file.get(at..)?).ok()?;
        if key_kind(&klv.key) != KeyKind::Fill {
            return Some(at);
        }
        at += klv.header_len + value.len();
    }
}

// smpte st 377-1 run-ins are under 64 KiB and never hold the first 11 bytes of a partition key
const MAX_RUN_IN: usize = 64 * 1024 - 1;

fn run_in_len(file: &[u8]) -> Option<usize> {
    let searched = &file[..file.len().min(MAX_RUN_IN + PARTITION_PACK.len())];
    searched
        .windows(PARTITION_PACK.len())
        .position(|window| label_starts_with(window, &PARTITION_PACK))
}

// the header partition's metadata after any run-in in `file`, None until all of it is in
pub(crate) fn header_partition_metadata(file: &[u8]) -> Option<HeaderMetadata> {
    let run_in = run_in_len(file)?;
    let file = &file[run_in..];
    let (klv, value) = whole_klv(file).ok()?;
    if !matches!(key_kind(&klv.key), KeyKind::Partition(_)) {
        return None;
    }
    let pack = partition_pack(value)?;
    // header byte count starts at the primer pack, after the fill that pads the partition pack
    let start = skip_fill(file, klv.header_len + value.len())?;
    let end = start.checked_add(usize::try_from(pack.header_byte_count).ok()?)?;
    Some(HeaderMetadata {
        run_in,
        ..header_metadata(file.get(start..end)?, pack.op_atom)
    })
}

pub(crate) fn opens_header_partition(file: &[u8]) -> bool {
    run_in_len(file).is_some_and(|run_in| {
        read_klv(&file[run_in..])
            .is_ok_and(|klv| key_kind(&klv.key) == KeyKind::Partition(PartitionKind::Header))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MPEG2_PCM: &[u8] = include_bytes!("../tests/fixtures/mxf_mpeg2_pcm.mxf");
    const IMF_PCM_CLIP: &[u8] = include_bytes!("../tests/fixtures/mxf_imf_pcm_clip.mxf");
    const PCM_OPATOM: &[u8] = include_bytes!("../tests/fixtures/mxf_pcm_opatom.mxf");
    const FRAME_RATE: Rational = Rational {
        numerator: 25,
        denominator: 1,
    };
    const FIXTURE_FRAMES: u64 = 10;

    fn video(file: &[u8]) -> Essence {
        let metadata = header_partition_metadata(file).unwrap();
        let [track] = metadata.tracks.as_slice() else {
            panic!("one track expected, got {:?}", metadata.tracks);
        };
        assert_eq!(track.edit_rate, FRAME_RATE);
        assert_eq!(track.duration, Some(FIXTURE_FRAMES));
        track.essence
    }

    #[test]
    fn op1a_header_metadata_names_a_picture_and_a_sound_track() {
        let metadata = header_partition_metadata(MPEG2_PCM).unwrap();
        let essences: Vec<Essence> = metadata.tracks.iter().map(|track| track.essence).collect();
        assert_eq!(
            essences,
            [
                Essence::Video {
                    codec: VideoCodec::Mpeg2,
                    width: 64,
                    height: 48,
                },
                Essence::Pcm {
                    format: AudioFormat::PcmS24Le,
                    channels: 2,
                    sample_rate: 48_000,
                    packing: PcmPacking::Packed,
                },
            ]
        );
        assert!(metadata
            .tracks
            .iter()
            .all(|track| track.edit_rate == FRAME_RATE && track.duration == Some(FIXTURE_FRAMES)));
    }

    #[test]
    fn each_picture_mapping_reads_as_its_codec() {
        let cases: [(&[u8], VideoCodec, u32, u32); 4] = [
            (
                include_bytes!("../tests/fixtures/mxf_h264.mxf"),
                VideoCodec::H264,
                64,
                48,
            ),
            (
                include_bytes!("../tests/fixtures/mxf_prores.mxf"),
                VideoCodec::ProRes {
                    variant: ProResVariant::Proxy,
                },
                64,
                48,
            ),
            (
                include_bytes!("../tests/fixtures/mxf_jpeg2000.mxf"),
                VideoCodec::Jpeg2000,
                64,
                48,
            ),
            (
                include_bytes!("../tests/fixtures/mxf_dnxhr.mxf"),
                VideoCodec::DnxHd,
                256,
                120,
            ),
        ];
        for (file, codec, width, height) in cases {
            assert_eq!(
                video(file),
                Essence::Video {
                    codec,
                    width,
                    height
                }
            );
        }
    }

    #[test]
    fn sound_files_name_their_layout() {
        let opatom = header_partition_metadata(PCM_OPATOM).unwrap();
        assert_eq!(
            opatom.tracks[0].essence,
            Essence::Pcm {
                format: AudioFormat::PcmS24Le,
                channels: 1,
                sample_rate: 48_000,
                packing: PcmPacking::Packed,
            }
        );
        let clip = header_partition_metadata(IMF_PCM_CLIP).unwrap();
        let [track] = clip.tracks.as_slice() else {
            panic!("one track expected, got {:?}", clip.tracks);
        };
        assert_eq!(
            track.essence,
            Essence::Pcm {
                format: AudioFormat::PcmS24Le,
                channels: 2,
                sample_rate: 48_000,
                packing: PcmPacking::Packed,
            }
        );
    }

    // every label in the file that starts with `prefix`, with `bytes` written from its byte `at`
    fn with_labels_rewritten(file: &[u8], prefix: &[u8], at: usize, bytes: &[u8]) -> Vec<u8> {
        let starts: Vec<usize> = file
            .windows(prefix.len())
            .enumerate()
            .filter(|(_, window)| label_starts_with(window, prefix))
            .map(|(start, _)| start)
            .collect();
        assert!(!starts.is_empty(), "the fixture holds the label");
        let mut rewritten = file.to_vec();
        for start in starts {
            rewritten[start + at..start + at + bytes.len()].copy_from_slice(bytes);
        }
        rewritten
    }

    #[test]
    fn swapped_uuid_keys_read_as_klvs_and_other_bytes_do_not() {
        let mut klv = [0u8; KEY_LEN + 1];
        klv[0] = 0x80;
        assert_eq!(
            read_klv(&klv).map(|klv| key_kind(&klv.key)),
            Ok(KeyKind::Other)
        );
        klv[0] = 0x00;
        assert_eq!(read_klv(&klv), Err(KlvError::Malformed));
    }

    #[test]
    fn avid_labelled_wave_descriptors_read_as_pcm() {
        let pcm_container = [CONTAINER_LABEL.as_slice(), &[PCM_MAPPING]].concat();
        let avid = with_labels_rewritten(PCM_OPATOM, &pcm_container, 0, &AVID_ESSENCE_CONTAINER);
        assert_eq!(
            header_partition_metadata(&avid).unwrap().tracks,
            header_partition_metadata(PCM_OPATOM).unwrap().tracks
        );
    }

    #[test]
    fn an_mpeg4_visual_coding_in_the_mpeg_mapping_reads_as_mpeg4() {
        let mpeg4 = with_labels_rewritten(MPEG2_PCM, &PICTURE_CODING, 12, &MPEG4_VISUAL_CODING);
        let metadata = header_partition_metadata(&mpeg4).unwrap();
        assert!(matches!(
            metadata.tracks[0].essence,
            Essence::Video {
                codec: VideoCodec::Mpeg4Part2,
                ..
            }
        ));
    }

    #[test]
    fn sony_decoder_config_uses_the_primer_assigned_tag() {
        let mut file = with_labels_rewritten(MPEG2_PCM, &PICTURE_CODING, 12, &MPEG4_VISUAL_CODING);
        // Reuse the descriptor's eight-byte aspect item to keep this test's KLV offsets fixed.
        let mapped_aspect = [
            0x32, 0x0e, 0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x01, 0x04, 0x01, 0x01, 0x01,
            0x01, 0, 0, 0,
        ];
        let aspect_item = [0x32, 0x0e, 0, 8, 0, 0, 0, 4, 0, 0, 0, 3];
        let configured_tag = [0x81, 0xfe];
        let config = [0, 0, 1, 0x20, 0x05, 0x10, 0x40, 0x06];
        let primer_entry = file
            .windows(mapped_aspect.len())
            .position(|bytes| bytes == mapped_aspect)
            .unwrap();
        let descriptor_item = file
            .windows(aspect_item.len())
            .position(|bytes| bytes == aspect_item)
            .unwrap();
        file[primer_entry..primer_entry + 2].copy_from_slice(&configured_tag);
        file[primer_entry + 2..primer_entry + PRIMER_ENTRY_LEN].copy_from_slice(&SONY_MPEG4_CONFIG);
        file[descriptor_item..descriptor_item + 2].copy_from_slice(&configured_tag);
        file[descriptor_item + 4..descriptor_item + aspect_item.len()].copy_from_slice(&config);

        let metadata = header_partition_metadata(&file).unwrap();
        assert_eq!(
            metadata.tracks[0].mpeg4_config.as_deref(),
            Some(config.as_slice())
        );
        assert!(metadata.tracks[1].mpeg4_config.is_none());

        file[primer_entry] ^= 1;
        let metadata = header_partition_metadata(&file).unwrap();
        assert!(metadata.tracks[0].mpeg4_config.is_none());
    }

    #[test]
    fn an_unread_mapping_is_named() {
        let mpeg_container = [CONTAINER_LABEL.as_slice(), &[MPEG_ES_MAPPING]].concat();
        let uncompressed =
            with_labels_rewritten(MPEG2_PCM, &mpeg_container, 13, &[UNCOMPRESSED_MAPPING]);
        let metadata = header_partition_metadata(&uncompressed).unwrap();
        let names: Vec<String> = metadata
            .unsupported
            .iter()
            .map(essence_container_name)
            .collect();
        assert_eq!(names, ["uncompressed picture"]);
    }

    #[test]
    fn d10_pcm_checks_the_sample_count_and_silences_invalid_slots() {
        // Two valid channels in the element mask. Channel 2's sample carries AES3 V.
        let mut value = [0u8; D10_HEADER_BYTES + D10_SAMPLE_ROW_BYTES];
        value[..D10_HEADER_BYTES].copy_from_slice(&[0x80, 1, 0, 0b11]);
        let words = [0x0f_ed_cb_a0u32, 0x11_23_45_61, 0x07_65_43_22];
        let (slots, _) = value[D10_HEADER_BYTES..].as_chunks_mut::<D10_WORD_BYTES>();
        for (slot, word) in slots.iter_mut().zip(words) {
            *slot = word.to_le_bytes();
        }
        assert_eq!(
            d10_pcm(&value, AudioFormat::PcmS24Le, 3),
            Some((Vec::from([0xba, 0xdc, 0xfe, 0, 0, 0, 0, 0, 0]), 1))
        );
        value[1] = 2;
        assert_eq!(d10_pcm(&value, AudioFormat::PcmS24Le, 3), None);
    }

    fn index_segments(file: &[u8]) -> Vec<IndexSegment> {
        let mut segments = Vec::new();
        let mut at = 0;
        while let Ok((klv, value)) = whole_klv(&file[at..]) {
            if key_kind(&klv.key) == KeyKind::IndexSegment {
                segments.push(index_segment(value).unwrap());
            }
            at += klv.header_len + value.len();
        }
        segments
    }

    #[test]
    fn index_entries_carry_the_reordering_and_the_seek_points() {
        let [segment] = index_segments(MPEG2_PCM).try_into().unwrap();
        assert_eq!(segment.edit_rate, FRAME_RATE);
        assert_eq!(segment.duration, FIXTURE_FRAMES);
        let temporal: Vec<i8> = segment
            .entries
            .iter()
            .map(|entry| entry.temporal_offset)
            .collect();
        assert_eq!(temporal, [0, 1, 1, -2, 1, 1, -2, 1, 1, -2]);
        assert!(segment.entries[0].random_access);
        assert_eq!(segment.entries[0].stream_offset, 0);
    }

    #[test]
    fn the_random_index_pack_lists_every_partition() {
        let rip_len = random_index_pack_len(IMF_PCM_CLIP).unwrap() as usize;
        let rip = &IMF_PCM_CLIP[IMF_PCM_CLIP.len() - rip_len..];
        let (klv, value) = whole_klv(rip).unwrap();
        assert_eq!(key_kind(&klv.key), KeyKind::RandomIndexPack);
        let partitions = random_index_pack(value).unwrap();
        for offset in &partitions {
            let (klv, _) = whole_klv(&IMF_PCM_CLIP[*offset as usize..]).unwrap();
            assert!(matches!(key_kind(&klv.key), KeyKind::Partition(_)));
        }
        assert_eq!(partitions.first(), Some(&0));
    }

    #[test]
    fn malformed_lengths_fail_instead_of_reading_past_the_value() {
        let mut long_ber = Vec::from(&MPEG2_PCM[..KEY_LEN]);
        long_ber.extend_from_slice(&[0x89, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(read_klv(&long_ber), Err(KlvError::Malformed));
        assert_eq!(read_klv(&MPEG2_PCM[..10]), Err(KlvError::Truncated));
        let item_past_the_end = [0x3c, 0x0a, 0x00, 0x20, 0x00];
        assert!(local_set(SOURCE_PACKAGE, &item_past_the_end).is_none());
        assert!(header_partition_metadata(&MPEG2_PCM[..4096]).is_none());
    }
}
