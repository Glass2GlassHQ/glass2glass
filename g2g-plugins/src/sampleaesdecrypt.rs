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
//! `#EXT-X-KEY` material into. This element reads the key in force; the fMP4
//! path resolves a rotating key per fragment instead (see [`crate::cenc`]).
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
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, G2gError, MemoryDomain,
    OutputSink, PipelinePacket,
};

use crate::sampleaes::{decrypt_access_unit, sample_aes_codec, SampleAesCodec};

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
pub struct SampleAesDecrypt {
    /// Directly configured key (the [`new`](Self::new) path).
    key: Option<SampleAesKey>,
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
            key_handle: None,
            codec: None,
            configured: false,
        }
    }

    /// Decrypt with the key a publisher writes into the shared `handle` at
    /// runtime. A frame that arrives before the handle is filled passes through
    /// unchanged (in the HLS chain `HlsSrc` fills it before pushing any bytes).
    pub fn from_key_handle(handle: SampleAesKeyHandle) -> Self {
        Self {
            key: None,
            key_handle: Some(handle),
            codec: None,
            configured: false,
        }
    }

    /// The key in effect: the shared handle if wired, else the direct key.
    fn current_key(&self) -> Option<SampleAesKey> {
        match &self.key_handle {
            Some(handle) => handle
                .lock()
                .expect("sample-aes key handle poisoned")
                .current(),
            None => self.key,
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
                    let key = self.current_key();
                    let decrypted = match (&frame.domain, self.codec, key) {
                        (MemoryDomain::System(s), Some(codec), Some(k)) => {
                            Some(decrypt_access_unit(codec, s.as_slice(), &k.key, &k.iv))
                        }
                        // No key yet (or non-system domain): forward unchanged.
                        _ => None,
                    };
                    let frame = match decrypted {
                        Some(bytes) => Frame {
                            domain: MemoryDomain::System(SystemSlice::from_boxed(
                                bytes.into_boxed_slice(),
                            )),
                            ..frame
                        },
                        None => frame,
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
    async fn empty_handle_forwards_unchanged() {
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
        elem.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
        assert_eq!(
            data_bytes(&sink.packets),
            bytes,
            "no key in the handle: pass through untouched"
        );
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
