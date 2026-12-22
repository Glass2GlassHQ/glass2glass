// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! MPEG Common Encryption (ISO/IEC 23001-7), shared by the HLS fMP4 path
//! ([`Fmp4Demux`](crate::fmp4demux), `hls` feature) and the multi-track MP4
//! demuxer ([`Mp4DemuxN`](crate::mp4demuxn), `mp4-cenc` feature).
//!
//! Two halves. The box half (always compiled with `std`) reads the protection
//! metadata: the init segment's `sinf`/`schm`/`tenc` track defaults, and per
//! fragment the sample auxiliary information (`senc`, or `saiz`+`saio` when the
//! aux data is located out of line) plus the `seig` sample-group overrides that
//! can switch KID, IV size, pattern or protection on a run of samples (described
//! either in the `traf` or by the track's movie-level table). The
//! cipher half (behind `hls` / `mp4-cenc`) applies the scheme: `cbcs` (pattern
//! AES-CBC), `cbc1` (full AES-CBC), `cenc` (AES-CTR) and `cens` (pattern
//! AES-CTR).
//!
//! Everything here reads attacker-controlled bytes: counts, sizes and offsets
//! are bounds-checked with checked arithmetic and a malformed box fails the
//! parse (`CapsMismatch`) rather than panicking or decrypting garbage.

use alloc::vec::Vec;
use std::sync::{Arc, Mutex};

use g2g_core::G2gError;

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
use crate::aes_ctr::apply_aes128_ctr;
use crate::mp4box::{be32, be64, boxes, find_box, full_box, mp4_box};
#[cfg(feature = "dash")]
use crate::mp4box::{find_path, protected_entry_sinf, sample_entries};

/// The Common Encryption scheme a track's `schm` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CencScheme {
    /// AES-CTR, per-sample IV, keystream continuous over the protected bytes.
    Cenc,
    /// AES-CTR over a crypt:skip block pattern, per-sample IV. The keystream is
    /// continuous over the encrypted blocks only: a skipped block consumes none
    /// of it (ISO/IEC 23001-7 §9.6, §10.3).
    Cens,
    /// AES-CBC over whole blocks, IV reset per protected range, no pattern.
    Cbc1,
    /// AES-CBC over a crypt:skip block pattern, IV reset per protected range.
    Cbcs,
}

/// A track's protection metadata from the init segment: the `tenc` defaults plus
/// the movie-level `seig` table (the `sgpd` in the track's `stbl`), which a
/// fragment's `sbgp` addresses with a group description index below 0x10000.
#[derive(Debug, Clone)]
pub(crate) struct CencTrack {
    pub(crate) defaults: CencDefaults,
    /// Movie-level `seig` group entries in `sgpd` order, empty when the track
    /// carries no such table.
    pub(crate) movie_seig: Vec<CencDefaults>,
}

/// Protection defaults for a track (`tenc`) or for a `seig` sample group. The IV
/// is either per-sample (`per_sample_iv_size` bytes in the sample aux info) or
/// the `constant_iv` here (`per_sample_iv_size == 0`, the cbcs shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CencDefaults {
    pub(crate) scheme: CencScheme,
    pub(crate) is_protected: bool,
    pub(crate) crypt_byte_block: u8,
    pub(crate) skip_byte_block: u8,
    pub(crate) per_sample_iv_size: u8,
    pub(crate) constant_iv: Vec<u8>,
    /// Default key identifier: which content key decrypts this track / group.
    pub(crate) kid: [u8; 16],
}

/// One subsample range: `clear` bytes pass through, the next `protected` bytes
/// are encrypted (byte counts over the sample as stored).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Subsample {
    pub(crate) clear: u32,
    pub(crate) protected: u32,
}

/// The crypto in force for one sample, after folding the track defaults with any
/// `seig` group override and the sample's own auxiliary information.
// Read by the cipher half, which the decryption features gate.
#[cfg_attr(
    not(any(feature = "hls", feature = "mp4-cenc")),
    allow(dead_code, reason = "read only by the feature-gated decryptor")
)]
#[derive(Debug, Clone)]
pub(crate) struct SampleCrypt {
    pub(crate) kid: [u8; 16],
    pub(crate) scheme: CencScheme,
    pub(crate) crypt_byte_block: u8,
    pub(crate) skip_byte_block: u8,
    pub(crate) iv: [u8; 16],
    /// Empty means the whole sample is one protected range.
    pub(crate) subsamples: Vec<Subsample>,
    /// `false` for a sample a `seig` group (or the track) marks unprotected: it
    /// is already clear and must be passed through untouched.
    pub(crate) protected: bool,
}

impl SampleCrypt {
    /// A clear sample: no key needed, bytes pass through.
    fn clear() -> Self {
        Self {
            kid: [0; 16],
            scheme: CencScheme::Cbcs,
            crypt_byte_block: 0,
            skip_byte_block: 0,
            iv: [0; 16],
            subsamples: Vec::new(),
            protected: false,
        }
    }
}

/// Content keys available to a demuxer, filled by a key publisher
/// (`HlsSrc` fetching `#EXT-X-KEY` material, or an app clear
/// key) and read per sample.
///
/// A sample's key is resolved in this order: the key registered for the sample's
/// KID (CENC / EME clear-key semantics: the container names which key it needs),
/// then the rotation timeline (the key covering the sample's byte position in the
/// stream), then the current key. The timeline is what makes mid-stream
/// `#EXT-X-KEY` rotation exact: entries are keyed by the byte offset at which
/// their segment enters the stream, so a key never overtakes the segments the
/// previous key still governs, no matter how far the source runs ahead.
#[derive(Default)]
pub struct CencKeyStore {
    current: Option<ContentKey>,
    /// `(first stream byte offset the key governs, key)`, in ascending order.
    timeline: Vec<(u64, Option<ContentKey>)>,
    by_kid: Vec<([u8; 16], [u8; 16])>,
}

// Debug reports only how many keys are held: the KID map is raw key material, so
// no derived formatting may reach a log.
impl core::fmt::Debug for CencKeyStore {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CencKeyStore")
            .field("has_current", &self.current.is_some())
            .field("rotations", &self.timeline.len())
            .field("keys_by_kid", &self.by_kid.len())
            .finish()
    }
}

/// A rotation timeline this long covers minutes of per-segment rotation; the
/// oldest entries describe media the demuxer consumed long ago.
const MAX_TIMELINE: usize = 256;

/// A 16-byte AES content key plus the IV that goes with it (the HLS `#EXT-X-KEY`
/// pair). `tsdemux` reads the IV to decrypt SAMPLE-AES; the fMP4 CENC path
/// takes its IV from the sample aux info or the `tenc` constant IV instead.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ContentKey {
    pub key: [u8; 16],
    pub iv: [u8; 16],
}

// Redact the key/IV from Debug so secrets don't leak into logs.
impl core::fmt::Debug for ContentKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ContentKey").finish_non_exhaustive()
    }
}

impl CencKeyStore {
    /// Set the key in force with no stream position attached (the direct,
    /// non-rotating case).
    pub fn set_current(&mut self, key: ContentKey) {
        self.current = Some(key);
    }

    /// The key in force, ignoring the rotation timeline.
    pub fn current(&self) -> Option<ContentKey> {
        self.current
    }

    /// Publish `key` as governing the stream from byte `offset` on (the offset of
    /// the first byte of the segment it decrypts, in the byte stream the source
    /// emits). Also becomes the current key.
    pub fn publish_at(&mut self, offset: u64, key: ContentKey) {
        self.set_timeline_from(offset, Some(key));
        self.current = Some(key);
    }

    // the stream from byte `offset` on is under a key the publisher has no way to fetch
    #[cfg(feature = "hls")]
    pub(crate) fn publish_missing_at(&mut self, offset: u64) {
        self.set_timeline_from(offset, None);
    }

    fn set_timeline_from(&mut self, offset: u64, key: Option<ContentKey>) {
        // Re-publishing the same boundary (a re-emitted init on an ABR switch)
        // replaces rather than stacks.
        match self.timeline.last_mut() {
            Some((at, slot)) if *at == offset => *slot = key,
            _ => self.timeline.push((offset, key)),
        }
        if self.timeline.len() > MAX_TIMELINE {
            self.timeline.remove(0);
        }
    }

    /// The key governing stream byte `offset`: the last entry published at or
    /// before it, or the current key when none was published at any offset.
    pub fn key_at(&self, offset: u64) -> Option<ContentKey> {
        if self.timeline.is_empty() {
            return self.current;
        }
        let (_, key) = self.timeline.iter().rev().find(|(at, _)| *at <= offset)?;
        *key
    }

    /// Drop the rotation timeline at a flush: the byte coordinate restarts at
    /// zero on both sides of a seek, so stale boundaries must not linger. Keys
    /// registered by KID and the current key survive (they are position-free).
    pub fn reset_timeline(&mut self) {
        self.timeline.clear();
        if self.current.is_some() {
            // media queued ahead of the flush is still decrypted after this
            self.timeline.push((0, self.current));
        }
    }

    /// Register a content key for a key identifier (clear-key: the container's
    /// `tenc` / `seig` KID names which key a sample needs).
    pub fn insert_kid(&mut self, kid: [u8; 16], key: [u8; 16]) {
        match self.by_kid.iter_mut().find(|(k, _)| *k == kid) {
            Some((_, slot)) => *slot = key,
            None => self.by_kid.push((kid, key)),
        }
    }

    #[cfg(feature = "dash")]
    pub(crate) fn has_kid(&self, kid: &[u8; 16]) -> bool {
        self.by_kid.iter().any(|(known, _)| known == kid)
    }

    /// The key for a sample with `kid` at stream byte `offset`: KID first, then
    /// the rotation timeline, then the current key.
    #[cfg_attr(
        not(any(feature = "hls", feature = "mp4-cenc")),
        allow(dead_code, reason = "called only by the feature-gated decryptor")
    )]
    pub(crate) fn resolve(&self, kid: &[u8; 16], offset: u64) -> Option<[u8; 16]> {
        if let Some((_, key)) = self.by_kid.iter().find(|(k, _)| k == kid) {
            return Some(*key);
        }
        self.key_at(offset).map(|content| content.key)
    }
}

/// Shared key store a publisher fills and a demuxer reads.
pub type CencKeyHandle = Arc<Mutex<CencKeyStore>>;

/// A fresh, empty key store to wire a publisher and a demuxer together.
pub fn new_key_handle() -> CencKeyHandle {
    Arc::new(Mutex::new(CencKeyStore::default()))
}

// mp4mux encryption-keys and the demuxers' decryption-keys: kid:key pairs, comma separated
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
pub(crate) fn parse_key_list(text: &str) -> Option<Vec<KeyWithId>> {
    text.split(',')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (kid, key) = pair.split_once(':')?;
            Some(KeyWithId {
                kid: crate::textencoding::hex_array(kid)?,
                key: crate::textencoding::hex_array(key)?,
            })
        })
        .collect()
}

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
pub(crate) fn single_key_store(key: [u8; 16]) -> CencKeyHandle {
    let mut store = CencKeyStore::default();
    store.set_current(ContentKey { key, iv: [0; 16] });
    Arc::new(Mutex::new(store))
}

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
pub(crate) fn kid_key_store(keys: impl IntoIterator<Item = KeyWithId>) -> CencKeyHandle {
    let mut store = CencKeyStore::default();
    for KeyWithId { kid, key } in keys {
        store.insert_kid(kid, key);
    }
    Arc::new(Mutex::new(store))
}

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecryptionKeyProperty {
    DecryptionKey,
    DecryptionKeys,
}

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
#[derive(Debug, Default)]
pub(crate) struct DecryptionKeys {
    store: Option<CencKeyHandle>,
    set_by_property: Option<DecryptionKeyProperty>,
    // the keys a source in the same pipeline fetches
    from_source: Option<g2g_core::runtime::ContentKeyStore>,
}

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
pub(crate) fn source_key_handle(store: g2g_core::runtime::ContentKeyStore) -> CencKeyHandle {
    store
        .downcast()
        .expect("sources share their content keys in a CencKeyStore")
}

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
impl DecryptionKeys {
    pub(crate) const KEY_SPEC: g2g_core::PropertySpec = g2g_core::PropertySpec::new(
        "decryption-key",
        g2g_core::PropKind::Str,
        "16-byte content key for every key id, 32 hex digits, in place of decryption-keys",
    );
    pub(crate) const KEYS_SPEC: g2g_core::PropertySpec = g2g_core::PropertySpec::new(
        "decryption-keys",
        g2g_core::PropKind::Str,
        "content keys by the key id the tenc or seig box names: kid:key pairs (32 hex digits each), comma separated, as mp4mux encryption-keys takes them",
    );

    pub(crate) fn content_key_slot(&mut self) -> &mut Option<g2g_core::runtime::ContentKeyStore> {
        &mut self.from_source
    }

    // decrypts a sample under the key its KID or stream position names, `None` without any key store
    pub(crate) fn decryptor(
        &self,
    ) -> Option<impl FnMut(&SampleCrypt, u64, &mut [u8]) -> Result<(), G2gError>> {
        let stores: Vec<CencKeyHandle> = self
            .store
            .iter()
            .cloned()
            .chain(self.from_source.clone().map(source_key_handle))
            .collect();
        if stores.is_empty() {
            return None;
        }
        Some(move |crypt: &SampleCrypt, at: u64, buf: &mut [u8]| {
            let key = stores
                .iter()
                .find_map(|store| {
                    store
                        .lock()
                        .expect("key handle poisoned")
                        .resolve(&crypt.kid, at)
                })
                .ok_or_else(|| {
                    g2g_core::g2g_error!(
                        g2g_core::log::Target::category("cenc"),
                        "no content key for key id {}",
                        crate::textencoding::uuid_text(&crypt.kid)
                    );
                    G2gError::CapsMismatch
                })?;
            decrypt_sample(buf, crypt, &key)
        })
    }

    pub(crate) fn share(&mut self, store: CencKeyHandle) {
        assert!(
            self.set_by_property.is_none(),
            "decryption-key or decryption-keys already set the content keys"
        );
        self.store = Some(store);
    }

    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &g2g_core::PropValue,
    ) -> Result<(), g2g_core::PropError> {
        use g2g_core::PropError;
        let property = match name {
            "decryption-key" => DecryptionKeyProperty::DecryptionKey,
            "decryption-keys" => DecryptionKeyProperty::DecryptionKeys,
            _ => return Err(PropError::Unknown),
        };
        let given_another_way = self.store.is_some() && self.set_by_property != Some(property);
        if given_another_way {
            return Err(PropError::Value);
        }
        let text = value.as_str().ok_or(PropError::Type)?;
        let store = match property {
            DecryptionKeyProperty::DecryptionKey => {
                single_key_store(crate::textencoding::hex_array(text).ok_or(PropError::Value)?)
            }
            DecryptionKeyProperty::DecryptionKeys => kid_key_store(
                parse_key_list(text)
                    .filter(|keys| !keys.is_empty())
                    .ok_or(PropError::Value)?,
            ),
        };
        self.store = Some(store);
        self.set_by_property = Some(property);
        Ok(())
    }
}

// -- box parsing ------------------------------------------------------------

/// Read the protection defaults out of a `sinf`: `schm` names the scheme and
/// `schi/tenc` carries the pattern, per-sample IV size, default KID and (for a
/// constant-IV scheme) the constant IV. An unsupported scheme fails loud.
pub(crate) fn parse_sinf(sinf: &[u8]) -> Result<CencDefaults, G2gError> {
    let schm = find_box(sinf, b"schm").ok_or(G2gError::CapsMismatch)?;
    let scheme = match schm.get(4..8) {
        Some(b"cbcs") => CencScheme::Cbcs,
        Some(b"cbc1") => CencScheme::Cbc1,
        Some(b"cenc") => CencScheme::Cenc,
        Some(b"cens") => CencScheme::Cens,
        _ => return Err(G2gError::CapsMismatch),
    };
    let schi = find_box(sinf, b"schi").ok_or(G2gError::CapsMismatch)?;
    let tenc = find_box(schi, b"tenc").ok_or(G2gError::CapsMismatch)?;
    let version = *tenc.first().ok_or(G2gError::CapsMismatch)?;
    // tenc payload: version/flags(4), reserved(1), pattern(1, v1+), isProtected(1),
    // Per_Sample_IV_Size(1), KID(16), then the constant IV when there is one.
    let mut d = parse_protection_fields(tenc.get(4..).ok_or(G2gError::CapsMismatch)?, scheme)?;
    if version == 0 {
        // v0 has no pattern field: full-sample / full-block encryption.
        d.crypt_byte_block = 0;
        d.skip_byte_block = 0;
    }
    Ok(d)
}

/// The 20-byte protection record shared by `tenc` (after its version/flags) and a
/// `seig` sample group entry: reserved, crypt/skip pattern, isProtected,
/// Per_Sample_IV_Size, KID, and the constant IV when the IV is not per-sample.
fn parse_protection_fields(b: &[u8], scheme: CencScheme) -> Result<CencDefaults, G2gError> {
    // The first byte is reserved (0) in both boxes except that a multi-key `seig`
    // entry signals itself there, and the two descriptions of the multi-key layout
    // put the flag in different bits (the 2016 MPEG proposal in bit 7, GPAC's
    // on-disk key-info blob in bit 0). The record that follows a set flag is a
    // different shape, so any nonzero value is declined rather than read at what
    // would be the wrong offsets.
    if *b.first().ok_or(G2gError::CapsMismatch)? != 0 {
        return Err(G2gError::CapsMismatch);
    }
    let packed = *b.get(1).ok_or(G2gError::CapsMismatch)?;
    let is_protected = b.get(2) == Some(&1);
    let per_sample_iv_size = *b.get(3).ok_or(G2gError::CapsMismatch)?;
    if !matches!(per_sample_iv_size, 0 | 8 | 16) {
        return Err(G2gError::CapsMismatch);
    }
    let kid: [u8; 16] = b
        .get(4..20)
        .ok_or(G2gError::CapsMismatch)?
        .try_into()
        .expect("16 bytes");
    let constant_iv = if is_protected && per_sample_iv_size == 0 {
        let size = *b.get(20).ok_or(G2gError::CapsMismatch)? as usize;
        if size != 16 && size != 8 {
            return Err(G2gError::CapsMismatch);
        }
        b.get(21..21 + size).ok_or(G2gError::CapsMismatch)?.to_vec()
    } else {
        Vec::new()
    };
    Ok(CencDefaults {
        scheme,
        is_protected,
        crypt_byte_block: packed >> 4,
        skip_byte_block: packed & 0x0F,
        per_sample_iv_size,
        constant_iv,
        kid,
    })
}

/// Read the track's movie-level `seig` table out of its `stbl`: the `sgpd` whose
/// grouping type is `seig`, parsed with the track's scheme. A track without one
/// yields an empty table (only fragment-local groups can then apply).
pub(crate) fn parse_movie_seig(
    stbl: &[u8],
    scheme: CencScheme,
) -> Result<Vec<CencDefaults>, G2gError> {
    match find_grouping(stbl, b"sgpd", b"seig") {
        Some(sgpd) => parse_sgpd_entries(sgpd, scheme),
        None => Ok(Vec::new()),
    }
}

/// Resolve the per-sample crypto for one fragment's `sample_count` samples.
///
/// `from_moof` is the fragment bytes starting at the enclosing `moof` box header
/// (a `moof` immediately followed by its `mdat`, which is how CMAF stores them
/// and how the demuxers buffer them): `saio` offsets are anchored there, per
/// ISO/IEC 14496-12 for a `default-base-is-moof` fragment. An offset that lands
/// outside the fragment fails the parse.
///
/// The sample auxiliary information is taken from `saiz`+`saio` when both are
/// present (they locate it authoritatively, including a non-contiguous layout),
/// otherwise from the `senc` records. `seig` sample groups override the track
/// defaults over a run of samples, including marking samples clear.
pub(crate) fn fragment_sample_crypt(
    traf: &[u8],
    from_moof: &[u8],
    track: &CencTrack,
    sample_count: usize,
) -> Result<Vec<SampleCrypt>, G2gError> {
    let groups = parse_seig(traf, track, sample_count)?;
    let settings = sample_settings(&groups, track, sample_count);
    let aux = sample_aux_info(traf, from_moof, &settings)?;
    fold_aux_info(&settings, &aux)
}

// the bytes of a file read so far, from the one at `start` on
#[derive(Clone, Copy)]
pub(crate) struct FileWindow<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) start: u64,
}

impl<'a> FileWindow<'a> {
    fn get(&self, range: &core::ops::Range<u64>) -> Option<&'a [u8]> {
        let start = usize::try_from(range.start.checked_sub(self.start)?).ok()?;
        let end = usize::try_from(range.end.checked_sub(self.start)?).ok()?;
        self.bytes.get(start..end)
    }
}

// the crypto of a progressive track's samples, None when saio points outside the window
pub(crate) fn stored_sample_crypt(
    stbl: &[u8],
    file: FileWindow<'_>,
    chunk_sample_counts: &[usize],
    track: &CencTrack,
    sample_count: usize,
) -> Result<Option<Vec<SampleCrypt>>, G2gError> {
    let groups = parse_seig(stbl, track, sample_count)?;
    let settings = sample_settings(&groups, track, sample_count);
    let aux = match (find_box(stbl, b"senc"), find_aux_boxes(stbl)) {
        (Some(senc), _) => aux_from_senc(senc, &settings)?,
        (None, Some(aux_boxes)) => {
            let ranges = aux_boxes.ranges(chunk_sample_counts, sample_count)?;
            let Some(blobs) = ranges.iter().map(|range| file.get(range)).collect() else {
                return Ok(None);
            };
            blobs
        }
        (None, None) => Vec::new(),
    };
    fold_aux_info(&settings, &aux).map(Some)
}

fn sample_settings<'a>(
    groups: &'a [Option<CencDefaults>],
    track: &'a CencTrack,
    sample_count: usize,
) -> Vec<&'a CencDefaults> {
    (0..sample_count)
        .map(|i| match groups.get(i) {
            Some(Some(g)) => g,
            _ => &track.defaults,
        })
        .collect()
}

fn fold_aux_info(settings: &[&CencDefaults], aux: &[&[u8]]) -> Result<Vec<SampleCrypt>, G2gError> {
    let mut out = Vec::with_capacity(settings.len());
    for (i, d) in settings.iter().enumerate() {
        if !d.is_protected {
            out.push(SampleCrypt::clear());
            continue;
        }
        let blob = aux.get(i).copied().unwrap_or(&[]);
        out.push(sample_crypt_from_aux(blob, d)?);
    }
    Ok(out)
}

/// Fold one sample's auxiliary information (`[IV][subsample map]`) with the
/// protection settings in force for it.
fn sample_crypt_from_aux(blob: &[u8], d: &CencDefaults) -> Result<SampleCrypt, G2gError> {
    let iv_size = d.per_sample_iv_size as usize;
    let mut iv = [0u8; 16];
    if iv_size == 0 {
        // Constant IV: a short (8-byte) constant IV is used as the high half of
        // the 16-byte block, the low half zero.
        let civ = &d.constant_iv;
        if civ.is_empty() {
            return Err(G2gError::CapsMismatch);
        }
        iv[..civ.len()].copy_from_slice(civ);
    } else {
        let raw = blob.get(..iv_size).ok_or(G2gError::CapsMismatch)?;
        // A per-sample IV shorter than the block is the high half, zero-extended
        // (an 8-byte cenc IV is the counter's high 64 bits, block counter 0).
        iv[..iv_size].copy_from_slice(raw);
    }
    let mut subsamples = Vec::new();
    if blob.len() > iv_size {
        let rest = &blob[iv_size..];
        let count = u16::from_be_bytes(
            rest.get(0..2)
                .ok_or(G2gError::CapsMismatch)?
                .try_into()
                .expect("2 bytes"),
        ) as usize;
        // Each entry is 6 bytes; a count larger than the blob holds is a lie.
        if count
            .checked_mul(6)
            .is_none_or(|n| n > rest.len().saturating_sub(2))
        {
            return Err(G2gError::CapsMismatch);
        }
        subsamples.reserve(count);
        for e in 0..count {
            let at = 2 + e * 6;
            let clear = u16::from_be_bytes(
                rest.get(at..at + 2)
                    .ok_or(G2gError::CapsMismatch)?
                    .try_into()
                    .expect("2 bytes"),
            ) as u32;
            let protected = be32(rest, at + 2)?;
            subsamples.push(Subsample { clear, protected });
        }
    }
    Ok(SampleCrypt {
        kid: d.kid,
        scheme: d.scheme,
        crypt_byte_block: d.crypt_byte_block,
        skip_byte_block: d.skip_byte_block,
        iv,
        subsamples,
        protected: true,
    })
}

/// Locate each sample's auxiliary information blob: from `saiz`+`saio` when both
/// are present, else from the `senc` records. An absent aux info (a fragment that
/// relies on the `tenc` constant IV with no subsample map) yields no blobs, which
/// [`sample_crypt_from_aux`] reads as "whole sample protected".
fn sample_aux_info<'a>(
    traf: &'a [u8],
    from_moof: &'a [u8],
    settings: &[&CencDefaults],
) -> Result<Vec<&'a [u8]>, G2gError> {
    let senc = find_box(traf, b"senc");
    if moof_anchored(traf)? {
        if let Some(aux_boxes) = find_aux_boxes(traf) {
            let run_sample_counts = boxes(traf)
                .filter(|(kind, _)| *kind == b"trun")
                .map(|(_, trun)| Ok(be32(trun, 4)? as usize))
                .collect::<Result<Vec<_>, G2gError>>()?;
            let moof = FileWindow {
                bytes: from_moof,
                start: 0,
            };
            return aux_boxes
                .ranges(&run_sample_counts, settings.len())?
                .iter()
                .map(|range| moof.get(range).ok_or(G2gError::CapsMismatch))
                .collect();
        }
    }
    match senc {
        Some(senc) => aux_from_senc(senc, settings),
        None => Ok(Vec::new()),
    }
}

/// Whether this fragment addresses its data from the start of the enclosing
/// `moof`, which is what makes a `saio` offset resolvable here: the `tfhd`
/// declares `default-base-is-moof` (0x020000) and no explicit `base_data_offset`
/// (0x000001, an absolute file position a streamed fragment cannot resolve).
/// A fragment with no `tfhd` at all cannot be anchored either.
fn moof_anchored(traf: &[u8]) -> Result<bool, G2gError> {
    let Some(tfhd) = find_box(traf, b"tfhd") else {
        return Ok(false);
    };
    let flags = be32(tfhd, 0)? & 0x00FF_FFFF;
    Ok(flags & 0x02_0000 != 0 && flags & 0x1 == 0)
}

/// Skip a `saiz` / `saio` full box's optional `aux_info_type` +
/// `aux_info_type_parameter` pair (present when `flags & 1`), returning the
/// payload after the version/flags and that pair.
fn after_aux_info_type(b: &[u8]) -> Result<&[u8], G2gError> {
    let flags = be32(b, 0)? & 0x00FF_FFFF;
    let at = if flags & 1 != 0 { 12 } else { 4 };
    b.get(at..).ok_or(G2gError::CapsMismatch)
}

struct AuxInfoBoxes<'a> {
    saiz: &'a [u8],
    saio: &'a [u8],
}

fn find_aux_boxes(container: &[u8]) -> Option<AuxInfoBoxes<'_>> {
    let find = |wanted: &[u8; 4]| {
        boxes(container)
            .filter(|(kind, _)| *kind == wanted)
            .map(|(_, payload)| payload)
            .find(|payload| names_common_encryption(payload))
    };
    Some(AuxInfoBoxes {
        saiz: find(b"saiz")?,
        saio: find(b"saio")?,
    })
}

// ISO/IEC 14496-12 8.7.8: without an aux_info_type the boxes describe the protection scheme's info
fn names_common_encryption(payload: &[u8]) -> bool {
    let typed = payload.get(3).is_some_and(|flags| flags & 1 != 0);
    !typed
        || matches!(
            payload.get(4..8),
            Some(b"cenc" | b"cens" | b"cbc1" | b"cbcs")
        )
}

impl AuxInfoBoxes<'_> {
    // ISO/IEC 14496-12 8.7.9: one saio offset covers every sample, else each covers a chunk or track run
    fn ranges(
        &self,
        run_sample_counts: &[usize],
        sample_count: usize,
    ) -> Result<Vec<core::ops::Range<u64>>, G2gError> {
        let sizes = self.sizes(sample_count)?;
        let offsets = self.offsets()?;
        let runs = if offsets.len() == 1 {
            Vec::from([sizes.len()])
        } else if offsets.len() == run_sample_counts.len() {
            run_sample_counts.to_vec()
        } else if offsets.len() == sizes.len() {
            alloc::vec![1; sizes.len()]
        } else {
            return Err(G2gError::CapsMismatch);
        };
        let mut ranges = Vec::with_capacity(sizes.len());
        let mut remaining_sizes = sizes.iter();
        for (mut at, run) in offsets.into_iter().zip(runs) {
            for &size in remaining_sizes.by_ref().take(run) {
                let end = at
                    .checked_add(u64::from(size))
                    .ok_or(G2gError::CapsMismatch)?;
                ranges.push(at..end);
                at = end;
            }
        }
        if ranges.len() != sizes.len() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(ranges)
    }

    fn sizes(&self, sample_count: usize) -> Result<Vec<u8>, G2gError> {
        let b = after_aux_info_type(self.saiz)?;
        let default_size = *b.first().ok_or(G2gError::CapsMismatch)?;
        let count = be32(b, 1)? as usize;
        if count > sample_count {
            return Err(G2gError::CapsMismatch);
        }
        if default_size != 0 {
            return Ok(alloc::vec![default_size; count]);
        }
        let sizes = b.get(5..).and_then(|sizes| sizes.get(..count));
        Ok(sizes.ok_or(G2gError::CapsMismatch)?.to_vec())
    }

    fn offsets(&self) -> Result<Vec<u64>, G2gError> {
        let b = after_aux_info_type(self.saio)?;
        let version = *self.saio.first().ok_or(G2gError::CapsMismatch)?;
        let count = be32(b, 0)? as usize;
        let width = if version == 0 { 4 } else { 8 };
        if count
            .checked_mul(width)
            .is_none_or(|n| n > b.len().saturating_sub(4))
        {
            return Err(G2gError::CapsMismatch);
        }
        (0..count)
            .map(|i| {
                let at = 4 + i * width;
                if width == 4 {
                    be32(b, at).map(u64::from)
                } else {
                    be64(b, at)
                }
            })
            .collect()
    }
}

/// Per-sample aux blobs read straight out of a `senc`: version/flags, sample
/// count, then per sample the IV and (when `flags & 2`) the subsample map. The
/// IV size can differ per sample when a `seig` group overrides it, so the records
/// are walked with each sample's own settings.
fn aux_from_senc<'a>(
    senc: &'a [u8],
    settings: &[&CencDefaults],
) -> Result<Vec<&'a [u8]>, G2gError> {
    // A nonzero version carries the multi-key record layout (per-sample key
    // indices, an IV whose length comes from a key list in the `seig` entry, and
    // wider subsample counts). Only one implementation writes it and the `seig`
    // half of the layout could not be established, so reading it as version 0
    // would mis-slice every sample: decline.
    if senc.first() != Some(&0) {
        return Err(G2gError::CapsMismatch);
    }
    let flags = be32(senc, 0)? & 0x00FF_FFFF;
    let has_subsamples = flags & 0x2 != 0;
    let count = be32(senc, 4)? as usize;
    let mut at = 8usize;
    // A version-0 `senc` describes exactly the fragment's samples, and a record
    // can be empty (constant IV, no subsample map), so the byte length is no
    // bound at all: hold the count to the sample count instead.
    if count > settings.len() {
        return Err(G2gError::CapsMismatch);
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let iv_size = settings.get(i).map_or(0, |d| d.per_sample_iv_size as usize);
        let mut len = iv_size;
        if has_subsamples {
            let sub_count = u16::from_be_bytes(
                senc.get(at + len..at + len + 2)
                    .ok_or(G2gError::CapsMismatch)?
                    .try_into()
                    .expect("2 bytes"),
            ) as usize;
            let map = sub_count.checked_mul(6).ok_or(G2gError::CapsMismatch)?;
            len = len.checked_add(2 + map).ok_or(G2gError::CapsMismatch)?;
        }
        let end = at.checked_add(len).ok_or(G2gError::CapsMismatch)?;
        out.push(senc.get(at..end).ok_or(G2gError::CapsMismatch)?);
        at = end;
    }
    Ok(out)
}

/// Per-sample `seig` overrides: `sbgp` maps runs of samples to `sgpd` entries,
/// each a protection record that replaces the track defaults for those samples
/// (a different KID, IV size or pattern, or `isProtected = 0` for clear samples).
/// `None` for a sample means "use the track defaults". Absent boxes yield an
/// empty map.
///
/// Index 0 means the sample is in no group. Per ISO/IEC 14496-12 a
/// `group_description_index` of 0x10000 or more names an entry of the `traf`'s own
/// `sgpd` (local index = index - 0x10000), and a smaller one an entry of the
/// movie-level table in the track's `stbl`. An index whose table is absent fails
/// the parse: falling back to the other table, or to the track defaults, could
/// decrypt a sample the group left clear or key it wrongly.
fn parse_seig(
    traf: &[u8],
    track: &CencTrack,
    sample_count: usize,
) -> Result<Vec<Option<CencDefaults>>, G2gError> {
    let Some(sbgp) = find_grouping(traf, b"sbgp", b"seig") else {
        return Ok(Vec::new());
    };
    let local = match find_grouping(traf, b"sgpd", b"seig") {
        Some(sgpd) => parse_sgpd_entries(sgpd, track.defaults.scheme)?,
        None => Vec::new(),
    };

    let version = *sbgp.first().ok_or(G2gError::CapsMismatch)?;
    // payload: version/flags(4), grouping_type(4), grouping_type_parameter(4, v1),
    // entry_count(4), then (sample_count, group_description_index) pairs.
    let mut at = if version == 1 { 12 } else { 8 };
    let count = be32(sbgp, at)? as usize;
    at += 4;
    if count
        .checked_mul(8)
        .is_none_or(|n| n > sbgp.len().saturating_sub(at))
    {
        return Err(G2gError::CapsMismatch);
    }
    let mut out = Vec::new();
    for _ in 0..count {
        let run = be32(sbgp, at)? as usize;
        let index = be32(sbgp, at + 4)?;
        at += 8;
        // The runs describe this fragment's samples: mapping more than it has is
        // a lie, and one long enough would otherwise allocate on it. Fewer is
        // fine, the rest fall back to the track defaults.
        if run > sample_count.saturating_sub(out.len()) {
            return Err(G2gError::CapsMismatch);
        }
        let entry = match index {
            0 => None,
            i => {
                let (table, at) = if i >= 0x1_0000 {
                    (&local, i - 0x1_0000)
                } else {
                    (&track.movie_seig, i)
                };
                let e = table
                    .get((at as usize).checked_sub(1).ok_or(G2gError::CapsMismatch)?)
                    .ok_or(G2gError::CapsMismatch)?;
                Some(e.clone())
            }
        };
        out.extend(core::iter::repeat_n(entry, run));
    }
    Ok(out)
}

/// Find a sample-group box (`sbgp` / `sgpd`) whose `grouping_type` matches; a
/// `traf` (or `stbl`) can carry several for different grouping types.
fn find_grouping<'a>(container: &'a [u8], kind: &[u8; 4], grouping: &[u8; 4]) -> Option<&'a [u8]> {
    crate::mp4box::boxes(container)
        .filter(|(k, _)| *k == kind)
        .find(|(_, b)| b.get(4..8) == Some(&grouping[..]))
        .map(|(_, b)| b)
}

/// `sgpd` entries for grouping type `seig`: version/flags(4), grouping_type(4),
/// `default_length`(4, v1+), `default_sample_description_index`(4, v2+),
/// entry_count(4), then the entries (each preceded by its own length when v1
/// declares `default_length == 0`).
pub(crate) fn parse_sgpd_entries(
    sgpd: &[u8],
    scheme: CencScheme,
) -> Result<Vec<CencDefaults>, G2gError> {
    let version = *sgpd.first().ok_or(G2gError::CapsMismatch)?;
    if version > 1 {
        // v2 inserts a default sample description index, but the editions of
        // 14496-12 disagree on whether `default_length` and the per-entry lengths
        // survive alongside it (2015 has them only at v1, 2022 from v1 up), so the
        // two layouts differ in where the entries start. Decline rather than
        // mis-read: v1 is what CENC packagers write.
        return Err(G2gError::CapsMismatch);
    }
    let mut at = 8usize;
    let default_length = if version == 1 {
        let l = be32(sgpd, at)? as usize;
        at += 4;
        l
    } else {
        0
    };
    let count = be32(sgpd, at)? as usize;
    at += 4;
    // A seig entry is at least 20 bytes, so the count cannot exceed what remains.
    if count > sgpd.len().saturating_sub(at) / 20 {
        return Err(G2gError::CapsMismatch);
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = if version == 1 && default_length == 0 {
            let l = be32(sgpd, at)? as usize;
            at += 4;
            l
        } else if version == 1 {
            default_length
        } else {
            // v0 has no length: the rest of the box is one entry's worth.
            sgpd.len().saturating_sub(at)
        };
        let body = sgpd.get(at..at + len).ok_or(G2gError::CapsMismatch)?;
        // A seig entry has the same shape as a tenc's fields from its reserved
        // byte on: reserved, pattern, isProtected, IV size, KID, constant IV.
        out.push(parse_protection_fields(body, scheme)?);
        at += len;
    }
    Ok(out)
}

// -- decryption -------------------------------------------------------------

/// Decrypt one sample in place under `key`, following its resolved
/// [`SampleCrypt`]: an empty subsample map protects the whole sample, otherwise
/// each subsample's `protected` run is decrypted and its `clear` run passes
/// through. A clear sample is left untouched.
///
/// Errors when the subsample map describes more bytes than the sample holds: the
/// map then does not belong to this sample, and decrypting the part that fits
/// would emit the rest as if it were plaintext.
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
pub(crate) fn decrypt_sample(
    buf: &mut [u8],
    crypt: &SampleCrypt,
    key: &[u8; 16],
) -> Result<(), G2gError> {
    if !crypt.protected {
        return Ok(());
    }
    // `cenc` (AES-CTR) and `cbc1` (AES-CBC) both run one continuous cipher over
    // the sample's protected bytes, skipping the clear runs. `cens` does too, but
    // only over the pattern's encrypted blocks: its counter advances over those
    // alone. `cbcs` restarts from the IV at each protected range, so it works
    // range by range.
    let ranges = protected_ranges(buf.len(), &crypt.subsamples).ok_or(G2gError::CapsMismatch)?;
    let pattern = (crypt.crypt_byte_block, crypt.skip_byte_block);
    match crypt.scheme {
        CencScheme::Cenc => apply_aes128_ctr(buf, ranges, key, &crypt.iv),
        CencScheme::Cens => {
            // With no pattern `cens` is `cenc`: the whole protected range, trailing
            // partial block included.
            let blocks = match pattern {
                (0, _) | (_, 0) => ranges,
                (c, s) => pattern_blocks(&ranges, c, s),
            };
            apply_aes128_ctr(buf, blocks, key, &crypt.iv);
        }
        CencScheme::Cbc1 => gathered(buf, &ranges, |g| {
            cbc_decrypt_blocks(g, key, &crypt.iv, 0, 0);
        }),
        CencScheme::Cbcs => {
            for &(start, end) in &ranges {
                cbc_decrypt_blocks(
                    &mut buf[start..end],
                    key,
                    &crypt.iv,
                    crypt.crypt_byte_block,
                    crypt.skip_byte_block,
                );
            }
        }
    }
    Ok(())
}

/// The extents a crypt:skip block pattern encrypts within each protected range,
/// as absolute `(start, end)` pairs (one per pattern cycle's crypt span).
///
/// The pattern restarts at the head of every protected range, per ISO/IEC 23001-7
/// §9.6.1: only whole 16-byte blocks are encrypted, so a range's trailing partial
/// block stays clear even when the pattern would cover it. A final crypt span the
/// range truncates keeps the whole blocks it does hold (what GPAC and Shaka
/// Packager do; ffmpeg drops that span instead, a divergence conformant content
/// avoids because 23001-7 §10.3 requires 16-byte-aligned protected ranges).
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
fn pattern_blocks(ranges: &[(usize, usize)], crypt: u8, skip: u8) -> Vec<(usize, usize)> {
    let span = (crypt as usize + skip as usize) * 16;
    let crypt_len = crypt as usize * 16;
    let mut out = Vec::new();
    for &(start, end) in ranges {
        let mut at = start;
        while at < end {
            // Whole blocks only: truncate the crypt span to what the range holds.
            let take = crypt_len.min((end - at) / 16 * 16);
            if take == 0 {
                break;
            }
            out.push((at, at + take));
            at = at.saturating_add(span);
        }
    }
    out
}

/// Run `cipher` over the sample's protected bytes as one contiguous buffer, then
/// scatter them back: the `cbc1` chain carries across subsamples, so it needs the
/// protected bytes adjacent.
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
fn gathered(buf: &mut [u8], ranges: &[(usize, usize)], cipher: impl FnOnce(&mut [u8])) {
    let mut g: Vec<u8> = ranges
        .iter()
        .flat_map(|&(s, e)| buf[s..e].iter().copied())
        .collect();
    if g.is_empty() {
        return;
    }
    cipher(&mut g);
    let mut at = 0usize;
    for &(s, e) in ranges {
        let n = e - s;
        buf[s..e].copy_from_slice(&g[at..at + n]);
        at += n;
    }
}

/// The protected byte ranges of a sample. An empty subsample map means the whole
/// sample is protected. `None` when the map runs past the end of the sample: it
/// describes a different sample than the one in hand, so no part of this one can
/// be trusted to be where the map says.
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
fn protected_ranges(len: usize, subsamples: &[Subsample]) -> Option<Vec<(usize, usize)>> {
    if subsamples.is_empty() {
        return Some(Vec::from([(0, len)]));
    }
    let mut out = Vec::with_capacity(subsamples.len());
    let mut pos = 0usize;
    for s in subsamples {
        pos = pos.checked_add(s.clear as usize)?;
        let end = pos.checked_add(s.protected as usize)?;
        if end > len {
            return None;
        }
        if pos < end {
            out.push((pos, end));
        }
        pos = end;
    }
    Some(out)
}

// the whole 16-byte blocks of a run a crypt:skip pattern covers, every whole block under a zero pattern
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
fn cbc_pattern_ranges(len: usize, crypt: u8, skip: u8) -> Vec<(usize, usize)> {
    let patterned = crypt != 0 && skip != 0;
    let span = usize::from(crypt) + usize::from(skip);
    (0..len / 16)
        .filter(|block| !patterned || block % span < usize::from(crypt))
        .map(|block| (block * 16, block * 16 + 16))
        .collect()
}

/// AES-CBC over a protected run: with a `crypt`:`skip` pattern only the crypt
/// blocks of each span are deciphered (the `cbcs` shape), with a zero pattern
/// every whole block is. Chaining runs over the deciphered blocks only, from the
/// IV; a trailing partial block is left clear.
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
fn cbc_decrypt_blocks(run: &mut [u8], key: &[u8; 16], iv: &[u8; 16], crypt: u8, skip: u8) {
    use aes::cipher::{block_padding::NoPadding, BlockDecryptMut, KeyIvInit};
    type Dec = cbc::Decryptor<aes::Aes128>;

    let blocks = cbc_pattern_ranges(run.len(), crypt, skip);
    gathered(run, &blocks, |g| {
        Dec::new(&(*key).into(), &(*iv).into())
            .decrypt_padded_mut::<NoPadding>(g)
            .expect("gathered whole blocks");
    });
}

#[cfg(feature = "mp4-cenc")]
fn cbc_encrypt_blocks(run: &mut [u8], key: &[u8; 16], iv: &[u8; 16], crypt: u8, skip: u8) {
    use aes::cipher::{block_padding::NoPadding, BlockEncryptMut, KeyIvInit};
    type Enc = cbc::Encryptor<aes::Aes128>;

    let blocks = cbc_pattern_ranges(run.len(), crypt, skip);
    gathered(run, &blocks, |g| {
        let len = g.len();
        Enc::new(&(*key).into(), &(*iv).into())
            .encrypt_padded_mut::<NoPadding>(g, len)
            .expect("gathered whole blocks");
    });
}

// -- encryption -------------------------------------------------------------

// W3C "common" PSSH system id, which EME clear key players read key ids from
#[cfg(feature = "mp4-cenc")]
pub(crate) const COMMON_SYSTEM_ID: [u8; 16] = [
    0x10, 0x77, 0xef, 0xec, 0xc0, 0xb2, 0x4d, 0x02, 0xac, 0xe3, 0x3c, 0x1e, 0x52, 0xe2, 0xfb, 0x4b,
];
const SCHEME_VERSION: u32 = 0x0001_0000;
// Shaka Packager's cbcs pattern for video, audio is encrypted whole
#[cfg(feature = "mp4-cenc")]
const CBCS_VIDEO_PATTERN: (u8, u8) = (1, 9);
#[cfg(feature = "mp4-cenc")]
const CENC_IV_SIZE: u8 = 8;
// 23001-7 9.2: BytesOfClearData is 16 bits
#[cfg(feature = "mp4-cenc")]
const MAX_SUBSAMPLE_CLEAR_BYTES: usize = u16::MAX as usize;
#[cfg(feature = "mp4-cenc")]
const AVCC_LENGTH_SIZE: usize = 4;

impl CencScheme {
    // the schm scheme_type, also the DASH mp4protection value
    pub(crate) fn scheme_type(self) -> &'static str {
        match self {
            CencScheme::Cenc => "cenc",
            CencScheme::Cens => "cens",
            CencScheme::Cbc1 => "cbc1",
            CencScheme::Cbcs => "cbcs",
        }
    }
}

#[cfg_attr(
    not(feature = "mp4-cenc"),
    allow(dead_code, reason = "constructed only by the feature-gated encryptor")
)]
#[derive(Debug, Clone)]
pub(crate) struct SampleEncryption {
    pub(crate) iv: Vec<u8>,
    pub(crate) subsamples: Option<Vec<Subsample>>,
}

impl SampleEncryption {
    // the CencSampleAuxiliaryDataFormat bytes that saiz sizes and senc holds
    pub(crate) fn aux_info(&self) -> Vec<u8> {
        let mut out = self.iv.clone();
        if let Some(subsamples) = &self.subsamples {
            out.extend_from_slice(&(subsamples.len() as u16).to_be_bytes());
            for subsample in subsamples {
                out.extend_from_slice(&(subsample.clear as u16).to_be_bytes());
                out.extend_from_slice(&subsample.protected.to_be_bytes());
            }
        }
        out
    }
}

// the writer twin of parse_protection_fields
#[cfg_attr(not(feature = "mp4-cenc"), allow(dead_code))]
fn protection_fields(defaults: &CencDefaults) -> Vec<u8> {
    let has_pattern = defaults.scheme == CencScheme::Cbcs;
    let mut fields = alloc::vec![0u8];
    fields.push(if has_pattern {
        (defaults.crypt_byte_block << 4) | defaults.skip_byte_block
    } else {
        0
    });
    fields.push(u8::from(defaults.is_protected));
    fields.push(defaults.per_sample_iv_size);
    fields.extend_from_slice(&defaults.kid);
    if defaults.per_sample_iv_size == 0 {
        fields.push(defaults.constant_iv.len() as u8);
        fields.extend_from_slice(&defaults.constant_iv);
    }
    fields
}

#[cfg_attr(not(feature = "mp4-cenc"), allow(dead_code))]
pub(crate) fn sinf_box(original_format: &[u8; 4], defaults: &CencDefaults) -> Vec<u8> {
    let frma = mp4_box(b"frma", original_format);
    let mut schm_payload = defaults.scheme.scheme_type().as_bytes().to_vec();
    schm_payload.extend_from_slice(&SCHEME_VERSION.to_be_bytes());
    let schm = full_box(b"schm", 0, 0, &schm_payload);
    // tenc version 0 has no pattern byte
    let has_pattern = defaults.scheme == CencScheme::Cbcs;
    let tenc = full_box(
        b"tenc",
        u8::from(has_pattern),
        0,
        &protection_fields(defaults),
    );
    let schi = mp4_box(b"schi", &tenc);
    mp4_box(b"sinf", &[frma, schm, schi].concat())
}

#[cfg(feature = "mp4-cenc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncryptionScheme {
    Cenc { next_iv: u64 },
    Cbcs { constant_iv: [u8; 16] },
}

#[cfg(feature = "mp4-cenc")]
#[derive(Debug)]
pub(crate) struct ProtectedTrack {
    pub(crate) rule: SubsampleRule,
    // None when each fragment takes its key from the encryptor: key rotation or a key server
    pub(crate) key: Option<KeyWithId>,
    // which of a crypto period's keys the track takes, set before its first sample
    pub(crate) key_in_period: Option<usize>,
}

#[cfg(feature = "mp4-cenc")]
#[derive(Debug)]
pub(crate) enum SubsampleRule {
    Nal(SliceParameterSets),
    Av1(alloc::boxed::Box<Av1References>),
    Vp8,
    Vp9(crate::vp9parse::Vp9ReferenceSizes),
    WholeSample,
}

// what an AV1 frame header parse needs from the frames before it
#[cfg(feature = "mp4-cenc")]
#[derive(Debug, Default)]
pub(crate) struct Av1References {
    sequence_header: Option<crate::av1frameheader::Av1SequenceHeader>,
    frames: crate::av1frameheader::Av1RefFrames,
}

// an AV1 frame whose tile groups are still arriving
#[cfg(feature = "mp4-cenc")]
struct Av1PendingFrame<'s> {
    header: crate::av1frameheader::Av1FrameHeader,
    header_payload: &'s [u8],
    tile_groups: Vec<crate::av1frameheader::Av1TileGroupBytes<'s>>,
}

#[cfg(feature = "mp4-cenc")]
impl Av1References {
    // AV1-ISOBMFF 4: every decode_tile() is protected, every header and non-tile OBU stays clear
    fn tile_ranges(&mut self, sample: &[u8]) -> Result<Vec<(usize, usize)>, G2gError> {
        use crate::av1frameheader::{parse_av1_layer_frame_header, parse_av1_sequence_header};
        use crate::av1parse::{
            obu_extension, obu_ranges, OBU_FRAME, OBU_FRAME_HEADER, OBU_SEQUENCE_HEADER,
            OBU_TILE_GROUP,
        };
        let malformed = || G2gError::CapsMismatch;
        let mut tiles = Vec::new();
        let mut frame: Option<Av1PendingFrame<'_>> = None;
        for obu in obu_ranges(sample).ok_or_else(malformed)? {
            let payload = &sample[obu.payload..obu.end];
            match obu.obu_type {
                OBU_SEQUENCE_HEADER => {
                    self.sequence_header =
                        Some(parse_av1_sequence_header(payload).ok_or_else(malformed)?);
                }
                OBU_FRAME_HEADER | OBU_FRAME => {
                    // AV1 spec 7.5: a frame header repeated before the frame's tiles is a copy
                    let repeats_header = obu.obu_type == OBU_FRAME_HEADER
                        && frame.as_ref().is_some_and(|pending| {
                            pending.tile_groups.is_empty() || pending.header_payload == payload
                        });
                    if repeats_header {
                        continue;
                    }
                    self.finish_frame(frame.take(), &mut tiles)?;
                    let sequence_header = self.sequence_header.as_ref().ok_or_else(malformed)?;
                    let header = parse_av1_layer_frame_header(
                        payload,
                        obu_extension(sample, obu.start),
                        sequence_header,
                        &self.frames,
                    )
                    .ok_or_else(malformed)?;
                    if header.show_existing_frame {
                        self.frames
                            .show_existing(usize::from(header.frame_to_show_map_idx));
                        continue;
                    }
                    let mut tile_groups = Vec::new();
                    if obu.obu_type == OBU_FRAME {
                        tile_groups.push(crate::av1frameheader::Av1TileGroupBytes {
                            buffer_offset: obu.payload + header.header_byte_len,
                            bytes: payload
                                .get(header.header_byte_len..)
                                .ok_or_else(malformed)?,
                        });
                    }
                    frame = Some(Av1PendingFrame {
                        header,
                        header_payload: payload,
                        tile_groups,
                    });
                }
                OBU_TILE_GROUP => {
                    let pending = frame.as_mut().ok_or_else(malformed)?;
                    pending
                        .tile_groups
                        .push(crate::av1frameheader::Av1TileGroupBytes {
                            buffer_offset: obu.payload,
                            bytes: payload,
                        });
                }
                _ => {}
            }
        }
        self.finish_frame(frame, &mut tiles)?;
        let mut ranges = Vec::with_capacity(tiles.len() + 1);
        let mut tiles_end = 0usize;
        for (start, len) in tiles {
            ranges.push((start.checked_sub(tiles_end).ok_or_else(malformed)?, len));
            tiles_end = start + len;
        }
        ranges.push((sample.len() - tiles_end, 0));
        Ok(ranges)
    }

    // each tile's sample offset and length, then the reference update the decoded frame makes
    fn finish_frame(
        &mut self,
        frame: Option<Av1PendingFrame<'_>>,
        tiles: &mut Vec<(usize, usize)>,
    ) -> Result<(), G2gError> {
        let Some(frame) = frame else {
            return Ok(());
        };
        let (offsets, sizes) =
            crate::av1frameheader::av1_tile_layout(&frame.tile_groups, &frame.header.tile)
                .ok_or(G2gError::CapsMismatch)?;
        tiles.extend(
            offsets
                .into_iter()
                .zip(sizes)
                .map(|(offset, size)| (offset as usize, size as usize)),
        );
        self.frames.refresh(&frame.header);
        Ok(())
    }
}

// VP codec ISOBMFF binding: each frame's uncompressed header and the superframe index stay clear
#[cfg(feature = "mp4-cenc")]
fn vp9_frame_ranges(
    sample: &[u8],
    reference_sizes: &mut crate::vp9parse::Vp9ReferenceSizes,
) -> Result<Vec<(usize, usize)>, G2gError> {
    let mut ranges = Vec::new();
    let mut frames_len = 0usize;
    for frame in crate::vp9parse::superframe_frames(sample) {
        let header_len = crate::vp9parse::uncompressed_header_len(frame, reference_sizes)
            .ok_or(G2gError::CapsMismatch)?;
        ranges.push((header_len, frame.len() - header_len));
        frames_len += frame.len();
    }
    ranges.push((sample.len() - frames_len, 0));
    Ok(ranges)
}

#[cfg(feature = "mp4-cenc")]
#[derive(Debug)]
pub(crate) enum SliceParameterSets {
    H264 {
        sps: Vec<crate::h264parse::H264SpsHead>,
        pps: Vec<crate::h264parse::H264PpsHead>,
    },
    H265(crate::h265parse::H265SliceParameterSets),
}

// H.264 7.4.2.1.1
#[cfg(feature = "mp4-cenc")]
const H264_MAX_SPS_ID: u32 = 31;

#[cfg(feature = "mp4-cenc")]
impl SliceParameterSets {
    // the NAL header plus the slice header, or None for a NAL that is not a slice
    fn clear_header_len(
        &mut self,
        nal: &[u8],
        scheme: EncryptionScheme,
    ) -> Result<Option<usize>, G2gError> {
        use crate::annexb::{remember_parameter_set, strip_emulation_prevention};
        let malformed = || G2gError::CapsMismatch;
        match self {
            SliceParameterSets::H264 { sps, pps } => {
                let nal_unit_type = nal.first().ok_or_else(malformed)? & 0x1F;
                match nal_unit_type {
                    crate::h264parse::H264_NAL_SPS => {
                        let rbsp = strip_emulation_prevention(&nal[1..]);
                        let (head, _) = crate::h264parse::parse_h264_sps_head(&rbsp)
                            .filter(|(head, _)| head.seq_parameter_set_id <= H264_MAX_SPS_ID)
                            .ok_or_else(malformed)?;
                        remember_parameter_set(sps, head, |set| set.seq_parameter_set_id);
                        Ok(None)
                    }
                    crate::h264parse::H264_NAL_PPS => {
                        let rbsp = strip_emulation_prevention(&nal[1..]);
                        let (head, _) =
                            crate::h264parse::parse_h264_pps_head(&rbsp).ok_or_else(malformed)?;
                        remember_parameter_set(pps, head, |set| {
                            u32::from(set.poc.pic_parameter_set_id)
                        });
                        Ok(None)
                    }
                    1 | 5 => match scheme {
                        EncryptionScheme::Cenc { .. } => Ok(Some(1)),
                        EncryptionScheme::Cbcs { .. } => {
                            crate::h264parse::h264_slice_header_len(nal, sps, pps)
                                .map(Some)
                                .ok_or_else(malformed)
                        }
                    },
                    _ => Ok(None),
                }
            }
            SliceParameterSets::H265(sets) => {
                let nal_unit_type = (nal.first().ok_or_else(malformed)? >> 1) & 0x3F;
                match nal_unit_type {
                    crate::h265parse::SPS_NUT | crate::h265parse::PPS_NUT => {
                        sets.remember(nal).ok_or_else(malformed)?;
                        Ok(None)
                    }
                    // VCL types 10..=15 and 22..=31 are reserved and carry no slice
                    0..=9 | 16..=21 => match scheme {
                        EncryptionScheme::Cenc { .. } => Ok(Some(2)),
                        EncryptionScheme::Cbcs { .. } => {
                            crate::h265parse::h265_slice_header_len(nal, sets)
                                .map(Some)
                                .ok_or_else(malformed)
                        }
                    },
                    _ => Ok(None),
                }
            }
        }
    }
}

// splits a clear run past 16 bits into subsamples that protect nothing
#[cfg(feature = "mp4-cenc")]
fn push_subsample(subsamples: &mut Vec<Subsample>, mut clear: usize, protected: usize) {
    while clear > MAX_SUBSAMPLE_CLEAR_BYTES {
        subsamples.push(Subsample {
            clear: MAX_SUBSAMPLE_CLEAR_BYTES as u32,
            protected: 0,
        });
        clear -= MAX_SUBSAMPLE_CLEAR_BYTES;
    }
    subsamples.push(Subsample {
        clear: clear as u32,
        protected: protected as u32,
    });
}

// Shaka Packager's subsample merge: a clear run joins the next protected range, and an
// aligned protected range moves its partial block into the clear bytes before it
#[cfg(feature = "mp4-cenc")]
fn merged_subsamples(ranges: Vec<(usize, usize)>, align_to_blocks: bool) -> Vec<Subsample> {
    let mut subsamples = Vec::new();
    let mut clear = 0usize;
    for (range_clear, mut protected) in ranges {
        clear += range_clear;
        if align_to_blocks {
            clear += protected % 16;
            protected -= protected % 16;
        }
        if protected > 0 {
            push_subsample(&mut subsamples, clear, protected);
            clear = 0;
        }
    }
    if clear > 0 {
        push_subsample(&mut subsamples, clear, 0);
    }
    subsamples
}

// length prefix, NAL header, non-VCL NALs and (cbcs) the slice header stay clear
#[cfg(feature = "mp4-cenc")]
fn nal_ranges(
    sample: &[u8],
    parameter_sets: &mut SliceParameterSets,
    scheme: EncryptionScheme,
) -> Result<Vec<(usize, usize)>, G2gError> {
    let mut ranges = Vec::new();
    let mut at = 0usize;
    while at < sample.len() {
        let nal_len = be32(sample, at)? as usize;
        let nal_start = at + AVCC_LENGTH_SIZE;
        let nal_end = nal_start
            .checked_add(nal_len)
            .filter(|&end| end <= sample.len())
            .ok_or(G2gError::CapsMismatch)?;
        let nal = &sample[nal_start..nal_end];
        at = nal_end;
        let Some(header_len) = parameter_sets.clear_header_len(nal, scheme)? else {
            ranges.push((AVCC_LENGTH_SIZE + nal_len, 0));
            continue;
        };
        let protected = nal_len
            .checked_sub(header_len)
            .ok_or(G2gError::CapsMismatch)?;
        ranges.push((AVCC_LENGTH_SIZE + header_len, protected));
    }
    Ok(ranges)
}

#[cfg(feature = "mp4-cenc")]
impl SubsampleRule {
    fn pattern(&self, scheme: EncryptionScheme) -> (u8, u8) {
        match (self, scheme) {
            (SubsampleRule::WholeSample, _) | (_, EncryptionScheme::Cenc { .. }) => (0, 0),
            (_, EncryptionScheme::Cbcs { .. }) => CBCS_VIDEO_PATTERN,
        }
    }

    // the subsample split Shaka Packager writes, None for a sample protected whole
    fn subsamples(
        &mut self,
        sample: &[u8],
        scheme: EncryptionScheme,
    ) -> Result<Option<Vec<Subsample>>, G2gError> {
        let cenc_aligns = matches!(scheme, EncryptionScheme::Cenc { .. });
        let (ranges, align_to_blocks) = match self {
            SubsampleRule::Nal(parameter_sets) => {
                (nal_ranges(sample, parameter_sets, scheme)?, cenc_aligns)
            }
            SubsampleRule::Av1(references) => (references.tile_ranges(sample)?, cenc_aligns),
            // the VP binding block-aligns each frame under every scheme
            SubsampleRule::Vp8 => {
                let header_len = crate::vp8parse::uncompressed_chunk_len(sample)
                    .ok_or(G2gError::CapsMismatch)?;
                (Vec::from([(header_len, sample.len() - header_len)]), true)
            }
            SubsampleRule::Vp9(reference_sizes) => {
                (vp9_frame_ranges(sample, reference_sizes)?, true)
            }
            SubsampleRule::WholeSample => return Ok(None),
        };
        Ok(Some(merged_subsamples(ranges, align_to_blocks)))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SystemPssh {
    pub(crate) system_id: [u8; 16],
    // the key ids a version 1 pssh lists, empty for version 0
    pub(crate) kids: Vec<[u8; 16]>,
    // the system-specific Data field
    pub(crate) data: Vec<u8>,
    pub(crate) bytes: Vec<u8>,
}

#[cfg(any(feature = "mp4-cenc", all(feature = "hls", feature = "dash")))]
pub(crate) fn parse_pssh_boxes(data: &[u8]) -> Option<Vec<SystemPssh>> {
    let mut parsed = Vec::new();
    let mut at = 0usize;
    while at < data.len() {
        let size = usize::try_from(be32(data, at).ok()?).ok()?;
        let bytes = data.get(at..at.checked_add(size)?)?;
        if size < crate::mp4box::BOX_HEADER_LEN || &bytes[4..8] != b"pssh" {
            return None;
        }
        parsed.push(parse_pssh(bytes)?);
        at += size;
    }
    Some(parsed)
}

// Shaka Packager's in-band key rotation leaves the tenc KID zero, and each fragment's seig names the key
pub(crate) const ROTATING_DEFAULT_KID: [u8; 16] = [0; 16];

impl CencDefaults {
    pub(crate) fn rotates_keys(&self) -> bool {
        self.kid == ROTATING_DEFAULT_KID
    }
}

// the KID of a moof's first seig sample group entry, the key of a fragment under key rotation
pub(crate) fn fragment_seig_kid(moof: &[u8], scheme: CencScheme) -> Option<[u8; 16]> {
    let traf = find_box(moof, b"traf")?;
    let sgpd = find_grouping(traf, b"sgpd", b"seig")?;
    Some(parse_sgpd_entries(sgpd, scheme).ok()?.first()?.kid)
}

// every key id the tenc and seig boxes of an init segment or of whole fragments name
#[cfg(feature = "dash")]
pub(crate) fn sample_kids(bytes: &[u8]) -> Vec<[u8; 16]> {
    fn seig_entries(container: &[u8]) -> Vec<CencDefaults> {
        // seig entries have one layout under every scheme
        let any_scheme = CencScheme::Cenc;
        find_grouping(container, b"sgpd", b"seig")
            .and_then(|sgpd| parse_sgpd_entries(sgpd, any_scheme).ok())
            .unwrap_or_default()
    }

    let mut protections = Vec::new();
    for (kind, movie_or_fragment) in boxes(bytes) {
        for (track_kind, track) in boxes(movie_or_fragment) {
            match (kind, track_kind) {
                (b"moov", b"trak") => {
                    let tenc = sample_entries(track)
                        .and_then(protected_entry_sinf)
                        .and_then(|sinf| parse_sinf(sinf).ok());
                    protections.extend(tenc);
                    if let Some(stbl) = find_path(track, &[b"mdia", b"minf", b"stbl"]) {
                        protections.extend(seig_entries(stbl));
                    }
                }
                (b"moof", b"traf") => protections.extend(seig_entries(track)),
                _ => {}
            }
        }
    }
    protections
        .into_iter()
        .filter(|entry| entry.is_protected && !entry.rotates_keys())
        .map(|entry| entry.kid)
        .collect()
}

pub(crate) const WIDEVINE_SYSTEM_ID: [u8; 16] = [
    0xed, 0xef, 0x8b, 0xa9, 0x79, 0xd6, 0x4a, 0xce, 0xa3, 0xc8, 0x27, 0xdc, 0xd5, 0x1d, 0x21, 0xed,
];
pub(crate) const PLAYREADY_SYSTEM_ID: [u8; 16] = [
    0x9a, 0x04, 0xf0, 0x79, 0x98, 0x40, 0x42, 0x86, 0xab, 0x92, 0xe6, 0x5b, 0xe0, 0x88, 0x5f, 0x95,
];

// ISO/IEC 23001-7 8.1.2: version and flags, SystemID, a KID list in version 1, then the sized data
pub(crate) fn parse_pssh(bytes: &[u8]) -> Option<SystemPssh> {
    const KID_LIST_VERSION: u8 = 1;
    let payload = &bytes[crate::mp4box::BOX_HEADER_LEN..];
    let version = *payload.first()?;
    let system_id: [u8; 16] = payload.get(4..20)?.try_into().ok()?;
    let mut at = 20usize;
    let mut kids = Vec::new();
    match version {
        0 => {}
        KID_LIST_VERSION => {
            let count = usize::try_from(be32(payload, at).ok()?).ok()?;
            at += 4;
            let list = payload.get(at..at.checked_add(count.checked_mul(16)?)?)?;
            kids = list.as_chunks::<16>().0.to_vec();
            at += list.len();
        }
        _ => return None,
    }
    let data_size = usize::try_from(be32(payload, at).ok()?).ok()?;
    let data_start = at.checked_add(4)?;
    if data_start.checked_add(data_size)? != payload.len() {
        return None;
    }
    Some(SystemPssh {
        system_id,
        kids,
        data: payload[data_start..].to_vec(),
        bytes: bytes.to_vec(),
    })
}

#[cfg(any(feature = "hls", feature = "mp4-cenc", feature = "dash"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct KeyWithId {
    pub(crate) kid: [u8; 16],
    pub(crate) key: [u8; 16],
}

#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
impl core::fmt::Debug for KeyWithId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("KeyWithId")
            .field("kid", &self.kid)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "mp4-cenc")]
pub(crate) struct CencEncryptor {
    pub(crate) scheme: EncryptionScheme,
    // under key rotation one key per crypto period, else the key of every track without its own
    pub(crate) keys: Vec<KeyWithId>,
    // more than one when a key server returns a key per track type
    pub(crate) keys_per_period: usize,
    // the crypto period clock at decode time 0, so the first period can start part way through
    pub(crate) period_clock_start_ms: u64,
    // 0 encrypts each track under one key
    pub(crate) crypto_period_ms: u64,
    pub(crate) system_pssh: Vec<SystemPssh>,
    // the DRM pssh boxes a key server returned with each key, by key index
    #[cfg(feature = "speke")]
    pub(crate) key_server_pssh: Vec<Vec<u8>>,
}

#[cfg(feature = "mp4-cenc")]
impl core::fmt::Debug for CencEncryptor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CencEncryptor")
            .field("scheme", &self.scheme)
            .field("keys", &self.keys)
            .field("crypto_period_ms", &self.crypto_period_ms)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "mp4-cenc")]
impl CencEncryptor {
    pub(crate) fn rotates_keys(&self) -> bool {
        self.crypto_period_ms > 0
    }

    pub(crate) fn track_defaults(&self, track: &ProtectedTrack) -> CencDefaults {
        let kid = match track.key {
            Some(key) => key.kid,
            None if self.rotates_keys() => ROTATING_DEFAULT_KID,
            None => self.keys[track.key_in_period.unwrap_or_default()].kid,
        };
        self.defaults_with_kid(&track.rule, kid)
    }

    fn defaults_with_kid(&self, rule: &SubsampleRule, kid: [u8; 16]) -> CencDefaults {
        let (crypt_byte_block, skip_byte_block) = rule.pattern(self.scheme);
        let (scheme, per_sample_iv_size, constant_iv) = match self.scheme {
            EncryptionScheme::Cenc { .. } => (CencScheme::Cenc, CENC_IV_SIZE, Vec::new()),
            EncryptionScheme::Cbcs { constant_iv } => (CencScheme::Cbcs, 0, constant_iv.to_vec()),
        };
        CencDefaults {
            scheme,
            is_protected: true,
            crypt_byte_block,
            skip_byte_block,
            per_sample_iv_size,
            constant_iv,
            kid,
        }
    }

    // ISO/IEC 23001-7 6: a seig sample group entry, laid out as the tenc fields
    pub(crate) fn seig_entry(&self, track: &ProtectedTrack, key_index: usize) -> Vec<u8> {
        protection_fields(&self.defaults_with_kid(&track.rule, self.keys[key_index].kid))
    }

    pub(crate) fn first_period(&self) -> u64 {
        self.period_clock_start_ms
            .checked_div(self.crypto_period_ms)
            .unwrap_or(0)
    }

    // None once the stream passes the last crypto period the keys cover
    pub(crate) fn first_key_index_at(&self, decode_ms: u64) -> Option<usize> {
        let clock_ms = self.period_clock_start_ms.saturating_add(decode_ms);
        let period = clock_ms.checked_div(self.crypto_period_ms).unwrap_or(0);
        let periods_passed = period - self.first_period();
        let first = usize::try_from(periods_passed)
            .ok()?
            .checked_mul(self.keys_per_period)?;
        (first < self.keys.len()).then_some(first)
    }

    // the common system pssh listing the key ids, then the DRM systems' boxes for them
    pub(crate) fn pssh(&self, kids: &[[u8; 16]]) -> Vec<u8> {
        let mut payload = COMMON_SYSTEM_ID.to_vec();
        payload.extend_from_slice(&(kids.len() as u32).to_be_bytes());
        for kid in kids {
            payload.extend_from_slice(kid);
        }
        payload.extend_from_slice(&0u32.to_be_bytes()); // DataSize
        let mut boxes = full_box(b"pssh", 1, 0, &payload);
        let for_keys = self.system_pssh.iter().filter(|system| {
            !self.rotates_keys() || kids.iter().any(|kid| system.kids.contains(kid))
        });
        for system in for_keys {
            boxes.extend_from_slice(&system.bytes);
        }
        #[cfg(feature = "speke")]
        for (key, fetched) in self.keys.iter().zip(&self.key_server_pssh) {
            // a version 0 box can come back unchanged for several keys
            let written = boxes
                .windows(fetched.len().max(1))
                .any(|window| window == fetched);
            if kids.contains(&key.kid) && !written {
                boxes.extend_from_slice(fetched);
            }
        }
        boxes
    }

    pub(crate) fn encrypt(
        &mut self,
        track: &mut ProtectedTrack,
        sample: &mut [u8],
        key_index: usize,
    ) -> Result<SampleEncryption, G2gError> {
        let key = track.key.unwrap_or_else(|| self.keys[key_index]).key;
        let subsamples = track.rule.subsamples(sample, self.scheme)?;
        let ranges = protected_ranges(sample.len(), subsamples.as_deref().unwrap_or_default())
            .ok_or(G2gError::CapsMismatch)?;
        let (crypt, skip) = track.rule.pattern(self.scheme);
        let iv = match &mut self.scheme {
            EncryptionScheme::Cenc { next_iv } => {
                let iv = next_iv.to_be_bytes();
                // cenc counter blocks must never repeat under one key, across tracks too
                *next_iv = next_iv.wrapping_add(1);
                let mut counter_block = [0u8; 16];
                counter_block[..8].copy_from_slice(&iv);
                apply_aes128_ctr(sample, ranges, &key, &counter_block);
                iv.to_vec()
            }
            EncryptionScheme::Cbcs { constant_iv } => {
                for (start, end) in ranges {
                    cbc_encrypt_blocks(&mut sample[start..end], &key, constant_iv, crypt, skip);
                }
                Vec::new()
            }
        };
        let encryption = SampleEncryption { iv, subsamples };
        // saiz sizes each sample's aux info in 8 bits
        if encryption.aux_info().len() > usize::from(u8::MAX) {
            return Err(G2gError::CapsMismatch);
        }
        Ok(encryption)
    }
}

#[cfg(all(test, feature = "mp4-cenc"))]
mod tests {
    use super::*;
    use crate::annexb::{avcc_sample, nal_units, split_annexb};

    const KEY: [u8; 16] = [0x11; 16];
    const KID: [u8; 16] = [0x22; 16];
    const CBCS_IV: [u8; 16] = [0x33; 16];

    fn cbcs() -> EncryptionScheme {
        EncryptionScheme::Cbcs {
            constant_iv: CBCS_IV,
        }
    }

    fn h264_track() -> SliceParameterSets {
        SliceParameterSets::H264 {
            sps: Vec::new(),
            pps: Vec::new(),
        }
    }

    fn h265_track() -> SliceParameterSets {
        SliceParameterSets::H265(Default::default())
    }

    fn assert_slice_header_lengths(
        fixtures: &[(&[u8], &str)],
        new_track: fn() -> SliceParameterSets,
    ) {
        for (stream, expected) in fixtures {
            let mut parameter_sets = new_track();
            let lengths: Vec<usize> = nal_units(stream)
                .filter_map(|nal| parameter_sets.clear_header_len(nal, cbcs()).unwrap())
                .collect();
            let expected: Vec<usize> = expected.lines().map(|line| line.parse().unwrap()).collect();
            assert_eq!(lengths, expected);
        }
    }

    // tools/slice-header-fixture.py writes the expected lengths from ffmpeg's trace_headers
    #[test]
    fn h264_slice_header_lengths_match_ffmpeg() {
        assert_slice_header_lengths(
            &[
                (
                    include_bytes!("../tests/fixtures/h264_640x480_bframes.h264"),
                    include_str!(
                        "../tests/fixtures/h264_640x480_bframes.h264.slice_header_lengths"
                    ),
                ),
                (
                    include_bytes!("../tests/fixtures/h264_bpyramid_320x240.h264"),
                    include_str!(
                        "../tests/fixtures/h264_bpyramid_320x240.h264.slice_header_lengths"
                    ),
                ),
                (
                    include_bytes!("../tests/fixtures/h264_reconfig_profile_640x480.h264"),
                    include_str!(
                        "../tests/fixtures/h264_reconfig_profile_640x480.h264.slice_header_lengths"
                    ),
                ),
            ],
            h264_track,
        );
    }

    #[test]
    fn h265_slice_header_lengths_match_ffmpeg() {
        assert_slice_header_lengths(
            &[
                (
                    include_bytes!("../tests/fixtures/h265_640x480_bframes.h265"),
                    include_str!(
                        "../tests/fixtures/h265_640x480_bframes.h265.slice_header_lengths"
                    ),
                ),
                (
                    include_bytes!("../tests/fixtures/h265_320x192_main12.hevc"),
                    include_str!("../tests/fixtures/h265_320x192_main12.hevc.slice_header_lengths"),
                ),
                (
                    include_bytes!("../tests/fixtures/h265_640x480_opengop.hevc"),
                    include_str!(
                        "../tests/fixtures/h265_640x480_opengop.hevc.slice_header_lengths"
                    ),
                ),
            ],
            h265_track,
        );
    }

    #[test]
    fn the_sinf_reads_back_as_the_track_defaults() {
        let encryptors = [
            CencEncryptor {
                scheme: EncryptionScheme::Cenc { next_iv: 7 },
                keys: Vec::from([KeyWithId { kid: KID, key: KEY }]),
                keys_per_period: 1,
                period_clock_start_ms: 0,
                crypto_period_ms: 0,
                system_pssh: Vec::new(),
                #[cfg(feature = "speke")]
                key_server_pssh: Vec::new(),
            },
            CencEncryptor {
                scheme: cbcs(),
                keys: Vec::from([KeyWithId { kid: KID, key: KEY }]),
                keys_per_period: 1,
                period_clock_start_ms: 0,
                crypto_period_ms: 0,
                system_pssh: Vec::new(),
                #[cfg(feature = "speke")]
                key_server_pssh: Vec::new(),
            },
        ];
        for encryptor in &encryptors {
            for rule in [SubsampleRule::Nal(h264_track()), SubsampleRule::WholeSample] {
                let track = ProtectedTrack {
                    rule,
                    key: Some(KeyWithId { kid: KID, key: KEY }),
                    key_in_period: Some(0),
                };
                let defaults = encryptor.track_defaults(&track);
                let sinf = sinf_box(b"avc1", &defaults);
                let read = parse_sinf(&sinf[8..]).unwrap();
                assert_eq!(read.scheme, defaults.scheme);
                assert_eq!(read.kid, KID);
                assert_eq!(
                    (read.crypt_byte_block, read.skip_byte_block),
                    track.rule.pattern(encryptor.scheme)
                );
                assert_eq!(read.per_sample_iv_size, defaults.per_sample_iv_size);
                assert_eq!(read.constant_iv, defaults.constant_iv);
                let seig = encryptor.seig_entry(&track, 0);
                assert_eq!(
                    parse_protection_fields(&seig, defaults.scheme).unwrap(),
                    defaults
                );
            }
        }
    }

    #[test]
    fn video_subsamples_leave_lengths_headers_and_parameter_sets_clear() {
        let stream = include_bytes!("../tests/fixtures/h264_640x480_bframes.h264");
        let nals = split_annexb(stream);
        let sample = avcc_sample(&nals);
        let mut rule = SubsampleRule::Nal(h264_track());
        let subsamples = rule.subsamples(&sample, cbcs()).unwrap().unwrap();
        let mut header_track = h264_track();
        let mut protected_starts = Vec::new();
        let mut at = 0;
        for nal in &nals {
            if let Some(header_len) = header_track.clear_header_len(nal, cbcs()).unwrap() {
                protected_starts.push(at + AVCC_LENGTH_SIZE + header_len);
            }
            at += AVCC_LENGTH_SIZE + nal.len();
        }
        let mut position = 0;
        let mut starts = Vec::new();
        for subsample in &subsamples {
            position += subsample.clear as usize;
            if subsample.protected > 0 {
                starts.push(position);
            }
            position += subsample.protected as usize;
        }
        assert_eq!(position, sample.len());
        assert_eq!(starts, protected_starts);

        let mut rule = SubsampleRule::Nal(h264_track());
        let cenc = EncryptionScheme::Cenc { next_iv: 0 };
        let subsamples = rule.subsamples(&sample, cenc).unwrap().unwrap();
        assert!(subsamples.iter().all(|s| s.protected % 16 == 0));
        assert!(subsamples.iter().any(|s| s.protected > 0));
    }

    #[test]
    fn a_saio_offset_per_chunk_covers_that_chunks_samples() {
        const SIZES: [u8; 3] = [8, 14, 20];
        let mut saiz = alloc::vec![0u8; 5];
        saiz.extend_from_slice(&(SIZES.len() as u32).to_be_bytes());
        saiz.extend_from_slice(&SIZES);
        let saio_of = |offsets: &[u32]| {
            let mut saio = alloc::vec![0u8; 4];
            saio.extend_from_slice(&(offsets.len() as u32).to_be_bytes());
            saio.extend(offsets.iter().flat_map(|offset| offset.to_be_bytes()));
            saio
        };
        let ranges = |offsets: &[u32], chunk_sample_counts: &[usize]| {
            AuxInfoBoxes {
                saiz: &saiz,
                saio: &saio_of(offsets),
            }
            .ranges(chunk_sample_counts, SIZES.len())
        };
        assert_eq!(
            ranges(&[100, 900], &[2, 1]).unwrap(),
            [100..108, 108..122, 900..920]
        );
        assert_eq!(
            ranges(&[100], &[2, 1]).unwrap(),
            [100..108, 108..122, 122..142]
        );
        assert!(ranges(&[100, 900], &[1, 1]).is_err());
        assert!(ranges(&[100, 900], &[2, 1, 1]).is_err());
    }
}

#[cfg(all(test, feature = "hls"))]
mod key_store_tests {
    use super::*;

    #[test]
    fn a_stretch_without_its_key_does_not_fall_back_to_the_key_before_it() {
        const KID: [u8; 16] = [7; 16];
        let key = |byte: u8| ContentKey {
            key: [byte; 16],
            iv: [0; 16],
        };
        let mut store = CencKeyStore::default();
        store.publish_at(0, key(1));
        store.publish_missing_at(100);
        store.publish_at(200, key(2));
        assert_eq!(store.resolve(&KID, 99), Some([1; 16]));
        assert_eq!(store.resolve(&KID, 150), None);
        assert_eq!(store.resolve(&KID, 200), Some([2; 16]));
    }

    #[test]
    fn a_stretch_ahead_of_the_first_key_does_not_take_a_later_one() {
        let key = |byte: u8| ContentKey {
            key: [byte; 16],
            iv: [0; 16],
        };
        let mut store = CencKeyStore::default();
        store.publish_at(100, key(1));
        assert_eq!(store.key_at(99), None);
        assert_eq!(store.key_at(100), Some(key(1)));
        store.reset_timeline();
        store.publish_at(300, key(2));
        assert_eq!(store.key_at(299), Some(key(1)));
        assert_eq!(store.key_at(300), Some(key(2)));
    }
}
