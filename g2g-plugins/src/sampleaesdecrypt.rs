// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! HLS SAMPLE-AES sample decryptor (`hls` feature), the post-demux half of HLS
//! encryption. Unlike whole-segment AES-128 (decrypted by [`HlsSrc`](crate::hlssrc)
//! before the demuxer), SAMPLE-AES encrypts only the media samples *inside* the
//! container, leaving the PES / codec framing in the clear, so it must run after
//! the demuxer, per access unit: `tsdemux ! sampleaesdecrypt ! h264parse`.
//!
//! Scope: MPEG-2 TS H.264 (Annex-B), AAC (ADTS) and AC-3, per the Apple "MPEG-2 Stream
//! Encryption Format for HTTP Live Streaming" spec, cross-checked against hls.js
//! and FFmpeg. The key and IV are either configured on the element or read from
//! the shared store [`HlsSrc`](crate::hlssrc) publishes the playlist's
//! `#EXT-X-KEY` material into. This element reads the key in force, so
//! `HlsSrc` refuses an MPEG-TS playlist whose key changes; the fMP4 path resolves
//! a rotating key per fragment instead (see [`crate::cenc`]). A frame with no key
//! in force fails the run, never passing as clear.
//!
//! H.264: for each slice NAL (type 1 / 5) longer than 48 bytes, the
//! emulation-prevention bytes are stripped, the first 32 bytes stay clear, then a
//! 16-encrypted / 144-clear block pattern is AES-128-CBC decrypted (chaining over
//! the encrypted blocks only, IV reset per NAL), and the bytes are re-escaped.
//! AAC: per ADTS frame, the header plus 16 leader bytes stay clear and the whole
//! 16-byte blocks after them are CBC decrypted (IV reset per frame). AC-3: the
//! same per syncframe, with no header ahead of the leader.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::runtime::ContentKeyStore;
use g2g_core::{
    g2g_error, AsyncElement, AudioFormat, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, VideoCodec,
};

use crate::cenc::source_key_handle;
use crate::sampleaes::{decrypt_access_unit, sample_aes_codec, SampleAesCodec};
use crate::typefind::{container_video_caps, elementary_audio_caps};

const LOG: g2g_core::log::Target<'static> = g2g_core::log::Target {
    category: "sampleaesdecrypt",
    instance: None,
};

/// SAMPLE-AES key material: the 16-byte AES key (the one `#EXT-X-KEY` names) and
/// the constant segment IV, reset at each NAL unit / audio frame. The same key
/// type the fMP4 CENC path uses, so one store serves both.
pub use crate::cenc::ContentKey as SampleAesKey;

/// Shared key store a publisher ([`HlsSrc`](crate::hlssrc)) fills once it has
/// fetched the playlist `#EXT-X-KEY` material, and the decryptor reads. Empty
/// until the publisher fills it; this is the auto-wiring path that spares the
/// caller from configuring the key by hand.
pub use crate::cenc::{new_key_handle, CencKeyHandle as SampleAesKeyHandle};

/// # Example
///
/// ```no_run
/// use g2g_plugins::sampleaesdecrypt::SampleAesDecrypt;
///
/// let key = [0u8; 16];
/// let iv = [0u8; 16];
/// let decrypt = SampleAesDecrypt::new(key, iv);
/// ```
#[derive(Default)]
pub struct SampleAesDecrypt {
    /// Directly configured key (the [`new`](Self::new) path).
    key: Option<SampleAesKey>,
    decryption_key: Option<[u8; 16]>,
    decryption_iv: Option<[u8; 16]>,
    from_source: Option<ContentKeyStore>,
    /// Shared key source (the [`from_key_handle`](Self::from_key_handle) path);
    /// takes precedence when set.
    key_handle: Option<SampleAesKeyHandle>,
    codec: Option<SampleAesCodec>,
    configured: bool,
}

// Redact the key/IV from Debug so secrets don't leak into logs.
impl core::fmt::Debug for SampleAesDecrypt {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SampleAesDecrypt")
            .field("codec", &self.codec)
            .field("configured", &self.configured)
            .finish_non_exhaustive()
    }
}

impl SampleAesDecrypt {
    /// Decrypt with a key known up front.
    pub fn new(key: [u8; 16], iv: [u8; 16]) -> Self {
        Self {
            key: Some(SampleAesKey { key, iv }),
            ..Self::default()
        }
    }

    /// Decrypt with the key a publisher writes into the shared `handle` at
    /// runtime. A frame that arrives before the handle is filled fails (in the
    /// HLS chain `HlsSrc` fills it before pushing any bytes).
    pub fn from_key_handle(handle: SampleAesKeyHandle) -> Self {
        Self {
            key_handle: Some(handle),
            ..Self::default()
        }
    }

    /// The key in effect: the shared handle if wired, else the direct key, else
    /// the one the source upstream fetched.
    fn current_key(&self) -> Option<SampleAesKey> {
        let current = |handle: &SampleAesKeyHandle| {
            handle
                .lock()
                .expect("sample-aes key handle poisoned")
                .current()
        };
        match (&self.key_handle, self.key, &self.from_source) {
            (Some(handle), _, _) => current(handle),
            (None, Some(key), _) => Some(key),
            (None, None, Some(store)) => current(&source_key_handle(store.clone())),
            (None, None, None) => None,
        }
    }
}

impl AsyncElement for SampleAesDecrypt {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if sample_aes_codec(upstream_caps).is_none() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    // a caps set cannot say "AAC at any rate", so the predicate drives the pass-through
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| {
            let outputs = if sample_aes_codec(input).is_some() {
                alloc::vec![input.clone()]
            } else {
                Vec::new()
            };
            CapsSet::from_alternatives(outputs)
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.codec = Some(sample_aes_codec(absolute_caps).ok_or(G2gError::CapsMismatch)?);
        match (self.decryption_key, self.decryption_iv) {
            (Some(key), Some(iv)) => self.key = Some(SampleAesKey { key, iv }),
            (None, None) => {}
            _ => {
                g2g_error!(LOG, "decryption-key and decryption-iv go together");
                return Err(G2gError::CapsMismatch);
            }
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
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let Some(SampleAesKey { key, iv }) = self.current_key() else {
                        g2g_error!(LOG, "no content key for an encrypted sample");
                        return Err(G2gError::CapsMismatch);
                    };
                    let codec = self.codec.expect("set with configured");
                    let sample = frame.domain.require_system_slice("sampleaesdecrypt")?;
                    let bytes = decrypt_access_unit(codec, sample, &key, &iv);
                    let frame = Frame {
                        domain: MemoryDomain::System(SystemSlice::from_boxed(
                            bytes.into_boxed_slice(),
                        )),
                        ..frame
                    };
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::CapsChanged(c) => {
                    out.push(PipelinePacket::CapsChanged(c)).await?;
                }
                PipelinePacket::Flush => {
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(seg) => {
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                // EOS is forwarded by the runner's transform arm, not here.
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn content_key_slot(&mut self) -> Option<&mut Option<ContentKeyStore>> {
        Some(&mut self.from_source)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "HLS SAMPLE-AES decryptor",
            "Codec/Decryptor",
            "Decrypts the H.264, AAC and AC-3 samples of an HLS SAMPLE-AES MPEG-TS stream",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SAMPLE_AES_DECRYPT_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let setting = match name {
            "decryption-key" => &mut self.decryption_key,
            "decryption-iv" => &mut self.decryption_iv,
            _ => return Err(PropError::Unknown),
        };
        let text = value.as_str().ok_or(PropError::Type)?;
        *setting = Some(crate::textencoding::hex_array(text).ok_or(PropError::Value)?);
        Ok(())
    }
}

static SAMPLE_AES_DECRYPT_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "decryption-key",
        PropKind::Str,
        "16-byte content key, 32 hex digits, in place of the key hlssrc fetches",
    ),
    PropertySpec::new(
        "decryption-iv",
        PropKind::Str,
        "IV that goes with decryption-key, 32 hex digits, as mpegtsmux encryption-iv takes it",
    ),
];

impl PadTemplates for SampleAesDecrypt {
    fn pad_templates() -> Vec<PadTemplate> {
        let caps = CapsSet::from_alternatives(Vec::from([
            container_video_caps(VideoCodec::H264),
            elementary_audio_caps(AudioFormat::Aac),
            elementary_audio_caps(AudioFormat::Ac3),
        ]));
        Vec::from([PadTemplate::sink(caps.clone()), PadTemplate::source(caps)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampleaes::encrypt_access_unit;
    use crate::sampleaes::test_access_units::{annexb, make_nal};
    use crate::testutil::{data_bytes, CollectSink};

    const KEY: [u8; 16] = *b"sample-aes-key!!";
    const IV: [u8; 16] = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6];

    // -- element-level: drive process() like the chain would ----------------

    use g2g_core::frame::FrameTiming;
    use g2g_core::{Dim, Rate, VideoCodec};

    #[tokio::test]
    async fn element_decrypts_avc_data_frame() {
        let cleartext = annexb(&[make_nal(5, 256)]);
        let ciphertext = encrypt_access_unit(SampleAesCodec::H264, &cleartext, &KEY, &IV);

        let mut elem = SampleAesDecrypt::new(KEY, IV);
        elem.configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        })
        .unwrap();

        let frame = Frame::from_system_bytes(ciphertext, FrameTiming::default(), 0);
        let mut sink = CollectSink::default();
        elem.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
        assert_eq!(
            data_bytes(&sink.packets),
            cleartext,
            "element emits the decrypted access unit"
        );
    }

    #[tokio::test]
    async fn element_reads_key_from_shared_handle() {
        let cleartext = annexb(&[make_nal(5, 256)]);
        let ciphertext = encrypt_access_unit(SampleAesCodec::H264, &cleartext, &KEY, &IV);

        // Publisher fills the handle (as HlsSrc would) before the frame flows.
        let handle = new_key_handle();
        handle
            .lock()
            .unwrap()
            .set_current(SampleAesKey { key: KEY, iv: IV });

        let mut elem = SampleAesDecrypt::from_key_handle(handle);
        elem.configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        })
        .unwrap();

        let frame = Frame::from_system_bytes(ciphertext, FrameTiming::default(), 0);
        let mut sink = CollectSink::default();
        elem.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
        assert_eq!(
            data_bytes(&sink.packets),
            cleartext,
            "key from the shared handle decrypts the AU"
        );
    }

    #[tokio::test]
    async fn an_encrypted_sample_without_a_key_fails() {
        let bytes = annexb(&[make_nal(5, 256)]);
        let mut elem = SampleAesDecrypt::from_key_handle(new_key_handle());
        elem.configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        })
        .unwrap();
        let frame = Frame::from_system_bytes(bytes.clone(), FrameTiming::default(), 0);
        let mut sink = CollectSink::default();
        assert!(elem
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .is_err());
        assert!(sink.packets.is_empty(), "the ciphertext went no further");
    }

    #[test]
    fn rejects_non_h264_non_aac_caps() {
        let mut elem = SampleAesDecrypt::new(KEY, IV);
        let vp9 = Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert!(matches!(
            elem.configure_pipeline(&vp9),
            Err(G2gError::CapsMismatch)
        ));
    }
}
