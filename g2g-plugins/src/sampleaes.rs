// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use aes::cipher::{block_padding::NoPadding, BlockDecryptMut, BlockEncryptMut, KeyIvInit};

#[cfg(feature = "hls")]
use g2g_core::runtime::ContentKeyStore;
use g2g_core::{AudioFormat, Caps, PropError, PropKind, PropValue, PropertySpec, VideoCodec};

use crate::annexb::{add_emulation_prevention, next_start_code, strip_emulation_prevention};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SampleAesCodec {
    H264,
    Aac,
    Ac3,
    Eac3,
}

pub(crate) fn sample_aes_codec(caps: &Caps) -> Option<SampleAesCodec> {
    match caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            ..
        } => Some(SampleAesCodec::H264),
        Caps::Audio {
            format: AudioFormat::Aac,
            ..
        } => Some(SampleAesCodec::Aac),
        Caps::Audio {
            format: AudioFormat::Ac3,
            ..
        } => Some(SampleAesCodec::Ac3),
        Caps::Audio {
            format: AudioFormat::Eac3,
            ..
        } => Some(SampleAesCodec::Eac3),
        _ => None,
    }
}

#[derive(Default)]
pub(crate) struct SampleAesKeys {
    decryption_key: Option<[u8; 16]>,
    decryption_iv: Option<[u8; 16]>,
    // the keys the source in the same pipeline fetches
    #[cfg(feature = "hls")]
    from_source: Option<ContentKeyStore>,
}

impl core::fmt::Debug for SampleAesKeys {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SampleAesKeys")
            .field("has_decryption_key", &self.decryption_key.is_some())
            .finish_non_exhaustive()
    }
}

impl SampleAesKeys {
    pub(crate) const KEY_SPEC: PropertySpec = PropertySpec::new(
        "decryption-key",
        PropKind::Str,
        "HLS SAMPLE-AES content key, 32 hex digits, in place of the key hlssrc fetches",
    );
    pub(crate) const IV_SPEC: PropertySpec = PropertySpec::new(
        "decryption-iv",
        PropKind::Str,
        "IV that goes with decryption-key, 32 hex digits, as mpegtsmux encryption-iv takes it",
    );

    #[cfg(feature = "hls")]
    pub(crate) fn content_key_slot(&mut self) -> &mut Option<ContentKeyStore> {
        &mut self.from_source
    }

    pub(crate) fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        let setting = match name {
            "decryption-key" => &mut self.decryption_key,
            "decryption-iv" => &mut self.decryption_iv,
            _ => return Err(PropError::Unknown),
        };
        *setting = Some(crate::textencoding::hex_bytes(value)?);
        Ok(())
    }

    pub(crate) fn has_key_without_iv_or_iv_without_key(&self) -> bool {
        self.decryption_key.is_some() != self.decryption_iv.is_some()
    }

    // `None` without a key for the unit whose PES starts at `input_offset`
    pub(crate) fn decrypt(
        &self,
        codec: SampleAesCodec,
        access_unit: &[u8],
        input_offset: u64,
    ) -> Option<Vec<u8>> {
        let (key, iv) = self
            .decryption_key
            .zip(self.decryption_iv)
            .or_else(|| self.source_key_at(input_offset))?;
        Some(decrypt_access_unit(codec, access_unit, &key, &iv))
    }

    #[cfg(feature = "hls")]
    fn source_key_at(&self, input_offset: u64) -> Option<([u8; 16], [u8; 16])> {
        let keys = crate::cenc::source_key_handle(self.from_source.clone()?);
        let key = keys
            .lock()
            .expect("key handle poisoned")
            .key_at(input_offset)?;
        Some((key.key, key.iv))
    }

    #[cfg(not(feature = "hls"))]
    fn source_key_at(&self, _input_offset: u64) -> Option<([u8; 16], [u8; 16])> {
        None
    }
}

type BlockCipher = fn(&mut [u8], &[u8; 16], &[u8; 16]);

fn cbc_encrypt_blocks(buf: &mut [u8], key: &[u8; 16], iv: &[u8; 16]) {
    let len = buf.len();
    cbc::Encryptor::<aes::Aes128>::new(key.into(), iv.into())
        .encrypt_padded_mut::<NoPadding>(buf, len)
        .expect("SAMPLE-AES region is block-aligned");
}

fn cbc_decrypt_blocks(buf: &mut [u8], key: &[u8; 16], iv: &[u8; 16]) {
    cbc::Decryptor::<aes::Aes128>::new(key.into(), iv.into())
        .decrypt_padded_mut::<NoPadding>(buf)
        .expect("SAMPLE-AES region is block-aligned");
}

pub(crate) fn encrypt_access_unit(
    codec: SampleAesCodec,
    access_unit: &[u8],
    key: &[u8; 16],
    iv: &[u8; 16],
) -> Vec<u8> {
    cipher_access_unit(codec, access_unit, key, iv, cbc_encrypt_blocks)
}

fn decrypt_access_unit(
    codec: SampleAesCodec,
    access_unit: &[u8],
    key: &[u8; 16],
    iv: &[u8; 16],
) -> Vec<u8> {
    cipher_access_unit(codec, access_unit, key, iv, cbc_decrypt_blocks)
}

fn cipher_access_unit(
    codec: SampleAesCodec,
    access_unit: &[u8],
    key: &[u8; 16],
    iv: &[u8; 16],
    cipher: BlockCipher,
) -> Vec<u8> {
    match codec {
        SampleAesCodec::H264 => cipher_avc(access_unit, key, iv, cipher),
        SampleAesCodec::Aac => cipher_audio_frames(access_unit, adts_frame, key, iv, cipher),
        SampleAesCodec::Ac3 => cipher_audio_frames(access_unit, ac3_frame, key, iv, cipher),
        SampleAesCodec::Eac3 => cipher_eac3(access_unit, key, iv, cipher),
    }
}

/// Cipher the protected slice NALs of an Annex-B access unit, keeping the
/// original start codes and all non-slice / short NALs verbatim.
fn cipher_avc(au: &[u8], key: &[u8; 16], iv: &[u8; 16], cipher: BlockCipher) -> Vec<u8> {
    let mut out = Vec::with_capacity(au.len());
    let mut pos = 0;
    let mut found = false;
    while let Some((_, nal_start)) = next_start_code(au, pos) {
        found = true;
        // Copy any leading bytes plus the start code itself, unchanged.
        out.extend_from_slice(&au[pos..nal_start]);
        let nal_end = next_start_code(au, nal_start).map_or(au.len(), |(sc, _)| sc);
        out.extend_from_slice(&cipher_avc_nal(&au[nal_start..nal_end], key, iv, cipher));
        pos = nal_end;
    }
    if !found {
        return au.to_vec();
    }
    out
}

/// One NAL: protected only for slice types (1 non-IDR, 5 IDR) over 48 bytes.
fn cipher_avc_nal(nal: &[u8], key: &[u8; 16], iv: &[u8; 16], cipher: BlockCipher) -> Vec<u8> {
    let nal_type = nal.first().map_or(0, |b| b & 0x1F);
    if nal.len() <= 48 || (nal_type != 1 && nal_type != 5) {
        return nal.to_vec();
    }
    let mut rbsp = strip_emulation_prevention(nal);
    cipher_avc_pattern(&mut rbsp, key, iv, cipher);
    add_emulation_prevention(&rbsp)
}

/// Apply the 16-encrypted / 144-clear pattern from offset 32 of the de-escaped
/// NAL. CBC chains across the encrypted blocks only; the IV is the segment IV.
fn cipher_avc_pattern(buf: &mut [u8], key: &[u8; 16], iv: &[u8; 16], cipher: BlockCipher) {
    let mut blocks = Vec::new();
    let mut pos = 32;
    while buf.len().saturating_sub(pos) > 16 {
        blocks.push(pos..pos + 16);
        pos += 16;
        pos += core::cmp::min(144, buf.len() - pos);
    }
    cipher_chained(buf, &blocks, key, iv, cipher);
}

#[derive(Debug, Clone, Copy)]
struct AudioFrame {
    len: usize,
    clear_header_len: usize,
}

fn adts_frame(buf: &[u8]) -> Option<AudioFrame> {
    let header = crate::aacparse::adts_header(buf)?;
    Some(AudioFrame {
        len: header.frame_len,
        clear_header_len: header.header_len,
    })
}

fn ac3_frame(buf: &[u8]) -> Option<AudioFrame> {
    Some(AudioFrame {
        len: crate::audioframe::ac3_frame_len(buf)?,
        clear_header_len: 0,
    })
}

// Apple's spec 2.3.1.3: each syncframe has a clear leader, and CBC chains across the ones of an audio frame
fn cipher_eac3(buf: &[u8], key: &[u8; 16], iv: &[u8; 16], cipher: BlockCipher) -> Vec<u8> {
    let mut out = buf.to_vec();
    let mut unit_start = 0;
    while let Some(unit) = crate::audioframe::eac3_access_unit(&buf[unit_start..]) {
        let unit_end = unit_start + unit.len;
        let mut protected = Vec::new();
        let mut frame_start = unit_start;
        while let Some(header) = crate::audioframe::eac3_header(&buf[frame_start..unit_end]) {
            let start = frame_start + CLEAR_LEADER_LEN;
            frame_start += header.frame_len;
            let block_count = frame_start.saturating_sub(start) / 16;
            if block_count > 0 {
                protected.push(start..start + block_count * 16);
            }
        }
        cipher_chained(&mut out, &protected, key, iv, cipher);
        unit_start = unit_end;
    }
    out
}

// one CBC chain over the whole blocks of `ranges`
fn cipher_chained(
    buf: &mut [u8],
    ranges: &[core::ops::Range<usize>],
    key: &[u8; 16],
    iv: &[u8; 16],
    cipher: BlockCipher,
) {
    let mut gathered = Vec::new();
    for range in ranges {
        gathered.extend_from_slice(&buf[range.clone()]);
    }
    if gathered.is_empty() {
        return;
    }
    cipher(&mut gathered, key, iv);
    let mut at = 0;
    for range in ranges {
        buf[range.clone()].copy_from_slice(&gathered[at..at + range.len()]);
        at += range.len();
    }
}

// the clear bytes every audio frame opens with
const CLEAR_LEADER_LEN: usize = 16;

/// Cipher each audio frame of a buffer (a PES payload may carry several).
/// Bytes past the last whole frame pass through unchanged.
fn cipher_audio_frames(
    buf: &[u8],
    frame_at: fn(&[u8]) -> Option<AudioFrame>,
    key: &[u8; 16],
    iv: &[u8; 16],
    cipher: BlockCipher,
) -> Vec<u8> {
    let mut out = buf.to_vec();
    let mut pos = 0;
    while let Some(frame) = frame_at(&buf[pos..]) {
        let Some(frame_end) = pos.checked_add(frame.len).filter(|&end| end <= buf.len()) else {
            break;
        };
        let protected_start = pos + frame.clear_header_len + CLEAR_LEADER_LEN;
        let block_count = frame_end.saturating_sub(protected_start) / 16;
        if block_count > 0 {
            cipher(
                &mut out[protected_start..protected_start + block_count * 16],
                key,
                iv,
            );
        }
        pos = frame_end;
    }
    out
}

#[cfg(test)]
pub(crate) mod test_access_units {
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::annexb::add_emulation_prevention;

    /// Build a NAL of `nal_type` whose RBSP is `header_byte` + `len` payload
    /// bytes, escaped to a canonical bytestream NAL (so strip/add round-trips).
    pub(crate) fn make_nal(nal_type: u8, len: usize) -> Vec<u8> {
        let mut rbsp = vec![nal_type & 0x1F];
        // Seed some 0x00 0x00 runs in the clear leader so emulation-prevention
        // is exercised, then varied bytes for the encrypted region.
        rbsp.extend_from_slice(&[0, 0, 1, 0, 0, 2, 0, 0, 3]);
        rbsp.extend((0..len).map(|i| (i as u8).wrapping_mul(31).wrapping_add(7)));
        add_emulation_prevention(&rbsp)
    }

    pub(crate) fn annexb(nals: &[Vec<u8>]) -> Vec<u8> {
        let mut au = Vec::new();
        for nal in nals {
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(nal);
        }
        au
    }
}

#[cfg(test)]
mod tests {
    use super::test_access_units::{annexb, make_nal};
    use super::*;
    use alloc::vec;

    const KEY: [u8; 16] = *b"sample-aes-key!!";
    const IV: [u8; 16] = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6];

    #[test]
    fn avc_slices_roundtrip() {
        let cleartext = annexb(&[make_nal(5, 300), make_nal(1, 200)]);
        let ciphertext = encrypt_access_unit(SampleAesCodec::H264, &cleartext, &KEY, &IV);
        assert_ne!(ciphertext, cleartext, "encryption must change the bytes");
        let recovered = decrypt_access_unit(SampleAesCodec::H264, &ciphertext, &KEY, &IV);
        assert_eq!(recovered, cleartext, "decrypt recovers the cleartext AU");
    }

    #[test]
    fn avc_pattern_encrypts_only_the_spec_offsets() {
        // a 32-byte clear leader, then a 16-byte encrypted block every 160 bytes,
        // the trailing short run left clear: blocks at 32, 192 and 352 of 452 bytes
        let n = 452usize;
        let clear: Vec<u8> = (0..n)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(7))
            .collect();
        let mut buf = clear.clone();
        cipher_avc_pattern(&mut buf, &KEY, &IV, cbc_encrypt_blocks);

        const ENCRYPTED: [usize; 3] = [32, 192, 352];
        for off in 0..n {
            let in_block = ENCRYPTED.iter().any(|&b| off >= b && off < b + 16);
            if !in_block {
                assert_eq!(
                    buf[off], clear[off],
                    "byte {off} outside the pattern must stay clear"
                );
            }
        }
        for &b in &ENCRYPTED {
            assert_ne!(
                buf[b..b + 16],
                clear[b..b + 16],
                "the spec block at {b} must be encrypted"
            );
        }
    }

    #[test]
    fn avc_leaves_short_and_non_slice_nals_clear() {
        let au = annexb(&[make_nal(7, 300), make_nal(9, 100)]);
        assert_eq!(
            encrypt_access_unit(SampleAesCodec::H264, &au, &KEY, &IV),
            au,
            "non-slice NALs are never encrypted"
        );
        let short_slice = annexb(&[vec![0x65, 1, 2, 3]]);
        assert_eq!(
            encrypt_access_unit(SampleAesCodec::H264, &short_slice, &KEY, &IV),
            short_slice,
            "<=48-byte slice is clear"
        );
    }

    use crate::aacparse::test_frames::adts_au;

    #[test]
    fn aac_frames_roundtrip_with_the_iv_reset_per_frame() {
        let payload: Vec<u8> = (0..80u32).map(|i| (i % 251) as u8).collect();
        let frame = adts_au(&payload);
        let cleartext = [frame.clone(), frame.clone()].concat();
        let ciphertext = encrypt_access_unit(SampleAesCodec::Aac, &cleartext, &KEY, &IV);
        let header_and_leader = 7 + 16;
        assert_eq!(
            ciphertext[..header_and_leader],
            cleartext[..header_and_leader],
            "the ADTS header and the 16 leader bytes stay clear"
        );
        assert_ne!(ciphertext, cleartext, "encryption must change the bytes");
        assert_eq!(
            ciphertext[..frame.len()],
            ciphertext[frame.len()..],
            "two equal frames encrypt alike, so the IV is reset per frame"
        );
        assert_eq!(
            decrypt_access_unit(SampleAesCodec::Aac, &ciphertext, &KEY, &IV),
            cleartext
        );
    }

    #[test]
    fn aac_short_frame_is_left_clear() {
        let frame = adts_au(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            encrypt_access_unit(SampleAesCodec::Aac, &frame, &KEY, &IV),
            frame
        );
    }

    #[test]
    fn ac3_syncframe_keeps_16_leader_bytes_clear() {
        let frame = crate::audioframe::test_frames::ac3_frame(0x5A);
        let ciphertext = encrypt_access_unit(SampleAesCodec::Ac3, &frame, &KEY, &IV);
        assert_eq!(ciphertext[..16], frame[..16], "16 leader bytes stay clear");
        assert_ne!(ciphertext[16..], frame[16..]);
        assert_eq!(
            decrypt_access_unit(SampleAesCodec::Ac3, &ciphertext, &KEY, &IV),
            frame
        );
    }

    #[test]
    fn an_eac3_syncframe_shorter_than_its_clear_leader_stays_clear() {
        let syncframe = [0x0B, 0x77, 0x00, 0x03, 0x34, 0x80, 0x00, 0x00];
        assert!(syncframe.len() < CLEAR_LEADER_LEN);
        assert_eq!(
            decrypt_access_unit(SampleAesCodec::Eac3, &syncframe, &KEY, &IV),
            syncframe
        );
    }

    #[test]
    fn eac3_syncframes_of_one_access_unit_share_a_cbc_chain() {
        const FRAME_LEN: usize = 3000;
        let stream: &[u8] = include_bytes!("../tests/fixtures/eac3_two_blocks_32000.eac3");
        let ciphertext = encrypt_access_unit(SampleAesCodec::Eac3, stream, &KEY, &IV);
        let protected = |frame: usize| {
            let start = frame * FRAME_LEN + CLEAR_LEADER_LEN;
            start..start + (FRAME_LEN - CLEAR_LEADER_LEN) / 16 * 16
        };
        let expected = |frame: usize, iv: &[u8; 16]| {
            let mut blocks = stream[protected(frame)].to_vec();
            cbc_encrypt_blocks(&mut blocks, &KEY, iv);
            blocks
        };
        let first = expected(0, &IV);
        assert!(ciphertext[protected(0)] == first);
        let chained_iv = first.last_chunk().unwrap();
        assert!(ciphertext[protected(1)] == expected(1, chained_iv));
        assert!(
            ciphertext[protected(3)] == expected(3, &IV),
            "the second access unit starts from the IV"
        );
        let clear_from = protected(0).end;
        let clear = clear_from..FRAME_LEN + CLEAR_LEADER_LEN;
        assert_eq!(ciphertext[clear.clone()], stream[clear]);
    }
}
