// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Windows AAC audio encode element wrapping the Media Foundation AAC
//! Encoder MFT. Consumes interleaved 16-bit PCM (`PcmS16Le`) `DataFrame`s and
//! produces ADTS-framed AAC-LC (`AudioFormat::Aac`, `MemoryDomain::System`,
//! one access unit per 1024-sample frame), the compressed-audio analog of
//! `MfEncode`.
//!
//! The AAC encoder has no fixed CLSID, so it is enumerated by output subtype
//! via `MFTEnumEx` (the MS AAC encoder is synchronous, so the same
//! `ProcessInput`/`ProcessOutput` drain loop as the H.264 encoder applies). The
//! AudioSpecificConfig the decoder/container needs is read from the negotiated
//! output type's `MF_MT_USER_DATA` and exposed via [`MfAacEncode::audio_specific_config`].
//!
//! Threading: COM is MTA, every call on the owning thread; `Send` is asserted
//! under the same documented contract as `MfEncode`.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use windows::Win32::Media::MediaFoundation::{
    IMFActivate, IMFTransform, MFAudioFormat_AAC, MFAudioFormat_PCM, MFCreateMediaType,
    MFMediaType_Audio, MFShutdown, MFStartup, MFTEnumEx, MFSTARTUP_FULL,
    MFT_CATEGORY_AUDIO_ENCODER, MFT_ENUM_FLAG_SORTANDFILTER, MFT_ENUM_FLAG_SYNCMFT,
    MFT_MESSAGE_COMMAND_FLUSH, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING,
    MFT_MESSAGE_NOTIFY_START_OF_STREAM, MFT_REGISTER_TYPE_INFO,
    MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, MF_MT_AAC_PAYLOAD_TYPE,
    MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
    MF_MT_USER_DATA, MF_VERSION,
};
use windows::Win32::System::Com::{
    CoInitializeEx, CoTaskMemFree, CoUninitialize, COINIT_MULTITHREADED,
};

use crate::audioinputspan::AudioInputSpan;
use crate::mfcommon::{
    feed_sample, make_input_sample, mf_err, output_provides_samples, process_output,
    read_sample_bytes, send_drain_command, OutputPull,
};
use g2g_core::element::BoxFuture;
use g2g_core::frame::Frame;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    pcm_caps_any_rate_and_channels, AsyncElement, AudioFormat, Caps, CapsConstraint, CapsSet,
    ConfigureOutcome, FrameTiming, G2gError, HardwareError, OutputSink, PadTemplate, PadTemplates,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

/// Samples per AAC-LC access unit.
const AAC_FRAME_SAMPLES: u64 = 1024;
/// 16-bit PCM input.
const PCM_BITS: u32 = 16;
/// AAC-LC profile-level indication.
const AAC_PROFILE_LC: u32 = 0x29;
/// HEAACWAVEINFO carries 12 bytes before the AudioSpecificConfig in the
/// output type's `MF_MT_USER_DATA` blob.
const HEAAC_INFO_BYTES: usize = 12;
/// Default output bitrate as bytes/sec (128 kbps). Must be one of the values
/// the MS AAC encoder accepts.
const DEFAULT_BYTES_PER_SEC: u32 = 16_000;
/// Bytes/sec values the MS AAC encoder advertises (96/128/160/192 kbps).
const VALID_BYTES_PER_SEC: [u32; 4] = [12_000, 16_000, 20_000, 24_000];

#[derive(Debug)]
struct EncoderState {
    transform: IMFTransform,
    out_size: u32,
    provides_samples: bool,
}

/// # Example
///
/// ```ignore
/// use g2g_plugins::mfaacencode::MfAacEncode;
///
/// // 160 kbps AAC-LC
/// let encode = MfAacEncode::new().with_bytes_per_second(20_000);
/// ```
#[derive(Debug)]
pub struct MfAacEncode {
    state: Option<EncoderState>,
    com_started: bool,
    configured: bool,
    channels: u8,
    sample_rate: u32,
    bytes_per_sec: u32,
    /// AudioSpecificConfig of the negotiated stream, read from the output type.
    asc: Option<Vec<u8>>,
    last_caps: Option<Caps>,
    // `None` until the encoder's first sample
    input: Option<AudioInputSpan>,
    units_since_first_pts: u64,
    emitted: u64,
}

// SAFETY: same contract as `MfEncode`: COM is MTA, the MFT is moved between
// threads but never aliased, and the runner drives it through `&mut self`.
unsafe impl Send for MfAacEncode {}

impl Default for MfAacEncode {
    fn default() -> Self {
        Self::new()
    }
}

impl MfAacEncode {
    pub fn new() -> Self {
        Self {
            state: None,
            com_started: false,
            configured: false,
            channels: 0,
            sample_rate: 0,
            bytes_per_sec: DEFAULT_BYTES_PER_SEC,
            asc: None,
            last_caps: None,
            input: None,
            units_since_first_pts: 0,
            emitted: 0,
        }
    }

    /// Override the AAC output bitrate, given as bytes/sec. Must be one of
    /// 12000/16000/20000/24000 (96/128/160/192 kbps); other values are rejected
    /// at `configure_pipeline`. Call before `configure_pipeline`.
    pub fn with_bytes_per_second(mut self, bytes_per_sec: u32) -> Self {
        self.bytes_per_sec = bytes_per_sec;
        self
    }

    /// The AudioSpecificConfig of the negotiated stream (available after
    /// `configure_pipeline`), needed to configure a decoder or an MP4 `esds`.
    pub fn audio_specific_config(&self) -> Option<&[u8]> {
        self.asc.as_deref()
    }

    /// Count of AAC access units pushed downstream. Useful in tests.
    pub fn encoded_count(&self) -> u64 {
        self.emitted
    }

    fn feed(
        &mut self,
        data: &[u8],
        pts_ns: u64,
        encoded: &mut Vec<Vec<u8>>,
    ) -> Result<(), G2gError> {
        let sample = make_input_sample(data, pts_ns)?;
        feed_sample(self, &sample, Self::transform, |element| {
            element.drain(encoded)
        })
    }

    fn transform(&self) -> Result<&IMFTransform, G2gError> {
        Ok(&self
            .state
            .as_ref()
            .ok_or(G2gError::NotConfigured)?
            .transform)
    }

    fn drain(&mut self, encoded: &mut Vec<Vec<u8>>) -> Result<(), G2gError> {
        loop {
            match self.process_output()? {
                Some(au) => encoded.push(au),
                None => return Ok(()),
            }
        }
    }

    fn drain_eos(&mut self, encoded: &mut Vec<Vec<u8>>) -> Result<(), G2gError> {
        send_drain_command(self.transform()?)?;
        self.drain(encoded)
    }

    /// One `ProcessOutput`; `Some(au)` on an emitted access unit, `None` when
    /// the MFT needs more input.
    fn process_output(&self) -> Result<Option<Vec<u8>>, G2gError> {
        let st = self.state.as_ref().ok_or(G2gError::NotConfigured)?;
        // The audio encoder never changes output type mid-stream.
        let OutputPull::Sample(sample) =
            process_output(&st.transform, st.provides_samples, st.out_size)?
        else {
            return Ok(None);
        };
        Ok(Some(read_sample_bytes(&sample, <[u8]>::to_vec)?))
    }

    async fn finish_stream(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.input.is_none() {
            return Ok(());
        }
        let mut encoded = Vec::new();
        self.drain_eos(&mut encoded)?;
        self.push_units(encoded, out).await?;
        self.reset_timeline();
        Ok(())
    }

    async fn push_units(
        &mut self,
        encoded: Vec<Vec<u8>>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let aac_caps = Caps::Audio {
            format: AudioFormat::Aac,
            channels: self.channels,
            sample_rate: self.sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        // Each access unit covers AAC_FRAME_SAMPLES; count pts from the first
        // input's, which a gap in the input starts over.
        let ns_per_frame = ticks_to_ns(AAC_FRAME_SAMPLES, self.sample_rate.max(1));
        let rate_index =
            crate::aacparse::sample_rate_index(self.sample_rate).ok_or(G2gError::CapsMismatch)?;
        let first_pts_ns = self.input.map_or(0, |input| input.first_pts_ns);
        for au in encoded {
            let au = crate::aacparse::adts_frame(
                crate::aacparse::ADTS_PROFILE_AAC_LC,
                rate_index,
                self.channels,
                &au,
            )
            .ok_or(G2gError::CapsMismatch)?;
            if self.last_caps.as_ref() != Some(&aac_caps) {
                out.push(PipelinePacket::CapsChanged(aac_caps.clone()))
                    .await?;
                self.last_caps = Some(aac_caps.clone());
            }
            let pts_ns = first_pts_ns + self.units_since_first_pts * ns_per_frame;
            let frame = Frame::from_system_bytes(
                au,
                FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns: ns_per_frame,
                    capture_ns: pts_ns,
                    ..FrameTiming::default()
                },
                self.emitted,
            );
            self.units_since_first_pts += 1;
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl AsyncElement for MfAacEncode {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::Audio {
                format: AudioFormat::PcmS16Le,
                ..
            } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    /// Native `DerivedOutput`: S16 PCM in maps to AAC at the same channels/rate.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels,
                sample_rate,
                ..
            } => CapsSet::one(Caps::Audio {
                format: AudioFormat::Aac,
                channels: *channels,
                sample_rate: *sample_rate,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            }),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn metadata(&self) -> g2g_core::ElementMetadata {
        g2g_core::ElementMetadata::new(
            "Media Foundation AAC encoder",
            "Codec/Encoder/Audio",
            "Encodes PcmS16Le to ADTS AAC-LC with the Media Foundation AAC encoder MFT",
            crate::AARON_BOXER,
        )
    }

    fn finish_timeline<'a>(
        &'a mut self,
        out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        Some(Box::pin(self.finish_stream(out)))
    }

    fn reset_timeline(&mut self) {
        self.input = None;
        self.units_since_first_pts = 0;
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[PropertySpec::new(
            "bitrate",
            PropKind::Uint,
            "target bitrate, bits/second: 96000, 128000, 160000 or 192000",
        )
        .with_default("128000")];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "bitrate" => {
                let bitrate = value.as_uint().ok_or(PropError::Type)?;
                let bytes_per_sec = u32::try_from(bitrate / 8).map_err(|_| PropError::Value)?;
                if bitrate % 8 != 0 || !VALID_BYTES_PER_SEC.contains(&bytes_per_sec) {
                    return Err(PropError::Value);
                }
                self.bytes_per_sec = bytes_per_sec;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "bitrate" => Some(PropValue::Uint(u64::from(self.bytes_per_sec) * 8)),
            _ => None,
        }
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let (channels, sample_rate) = match absolute_caps {
            Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels,
                sample_rate,
                ..
            } => (*channels, *sample_rate),
            _ => return Err(G2gError::CapsMismatch),
        };
        if channels == 0 || sample_rate == 0 || !VALID_BYTES_PER_SEC.contains(&self.bytes_per_sec) {
            return Err(G2gError::CapsMismatch);
        }
        if self.input.is_some() && (self.channels, self.sample_rate) == (channels, sample_rate) {
            return Ok(ConfigureOutcome::Accepted);
        }

        // SAFETY: COM/MF startup on the calling (owning) thread.
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            MFStartup(MF_VERSION, MFSTARTUP_FULL).map_err(mf_err)?;
        }
        self.com_started = true;

        let (state, asc) = init_encoder(channels, sample_rate, self.bytes_per_sec)?;
        self.state = Some(state);
        self.asc = Some(asc);
        self.channels = channels;
        self.sample_rate = sample_rate;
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
            let mut encoded = Vec::new();
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self
                        .input
                        .is_some_and(|input| input.breaks_at(&frame.timing))
                    {
                        self.finish_stream(out).await?;
                    }
                    if self.input.is_none() {
                        // SAFETY: flush message on the owning thread.
                        unsafe {
                            self.transform()?
                                .ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0)
                                .map_err(mf_err)?;
                        }
                    }
                    let samples = slice.len() / (size_of::<i16>() * usize::from(self.channels));
                    self.input
                        .get_or_insert(AudioInputSpan::new(
                            frame.timing.pts().unwrap_or(0),
                            self.sample_rate,
                        ))
                        .samples += samples as u64;
                    self.feed(slice, frame.timing.pts_ns, &mut encoded)?;
                }
                PipelinePacket::CapsChanged(c) => {
                    // Only the configured PCM format passes; a change is rejected.
                    // The runner's pre-fixed output caps (AAC) are forwarded, like vtenc.
                    match &c {
                        Caps::Audio {
                            format: AudioFormat::PcmS16Le,
                            channels,
                            sample_rate,
                            ..
                        } if *channels == self.channels && *sample_rate == self.sample_rate => {}
                        Caps::Audio {
                            format: AudioFormat::Aac,
                            ..
                        } => {
                            out.push(PipelinePacket::CapsChanged(c.clone())).await?;
                            self.last_caps = Some(c);
                        }
                        _ => return Err(G2gError::CapsMismatch),
                    }
                }
                PipelinePacket::Flush => {
                    self.last_caps = None;
                    out.push(PipelinePacket::Flush).await?;
                    return Ok(());
                }
                PipelinePacket::Eos => self.finish_stream(out).await?,
                gap @ PipelinePacket::Gap { .. } => {
                    self.finish_stream(out).await?;
                    out.push(gap).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }

            self.push_units(encoded, out).await
        })
    }
}

impl PadTemplates for MfAacEncode {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(pcm_caps_any_rate_and_channels(|format| {
                format == AudioFormat::PcmS16Le
            })),
            PadTemplate::source(CapsSet::one(crate::typefind::elementary_audio_caps(
                AudioFormat::Aac,
            ))),
        ])
    }
}

impl Drop for MfAacEncode {
    fn drop(&mut self) {
        self.state = None;
        if self.com_started {
            // SAFETY: paired with the startup in configure_pipeline, same thread.
            unsafe {
                let _ = MFShutdown();
                CoUninitialize();
            }
        }
    }
}

/// Create + configure the AAC encoder MFT and return its state plus the
/// negotiated AudioSpecificConfig.
fn init_encoder(
    channels: u8,
    sample_rate: u32,
    bytes_per_sec: u32,
) -> Result<(EncoderState, Vec<u8>), G2gError> {
    let transform = enumerate_aac_encoder()?;
    let block_align = 2 * channels as u32; // 16-bit PCM

    // SAFETY: media-type configuration on the owning thread.
    unsafe {
        let output = MFCreateMediaType().map_err(mf_err)?;
        output
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .map_err(mf_err)?;
        output
            .SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_AAC)
            .map_err(mf_err)?;
        output
            .SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, PCM_BITS)
            .map_err(mf_err)?;
        output
            .SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate)
            .map_err(mf_err)?;
        output
            .SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels as u32)
            .map_err(mf_err)?;
        output
            .SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, bytes_per_sec)
            .map_err(mf_err)?;
        output
            .SetUINT32(&MF_MT_AAC_PAYLOAD_TYPE, 0)
            .map_err(mf_err)?; // raw AAC
        output
            .SetUINT32(&MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, AAC_PROFILE_LC)
            .map_err(mf_err)?;
        transform.SetOutputType(0, &output, 0).map_err(mf_err)?;

        let input = MFCreateMediaType().map_err(mf_err)?;
        input
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .map_err(mf_err)?;
        input
            .SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_PCM)
            .map_err(mf_err)?;
        input
            .SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, PCM_BITS)
            .map_err(mf_err)?;
        input
            .SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate)
            .map_err(mf_err)?;
        input
            .SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels as u32)
            .map_err(mf_err)?;
        input
            .SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, block_align)
            .map_err(mf_err)?;
        input
            .SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, sample_rate * block_align)
            .map_err(mf_err)?;
        transform.SetInputType(0, &input, 0).map_err(mf_err)?;
    }

    let asc = read_audio_specific_config(&transform)?;
    let out_size = output_buffer_size(&transform)?;
    let provides_samples = output_provides_samples(&transform)?;

    // SAFETY: streaming-mode messages on the owning thread.
    unsafe {
        transform
            .ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)
            .map_err(mf_err)?;
        transform
            .ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)
            .map_err(mf_err)?;
    }

    Ok((
        EncoderState {
            transform,
            out_size,
            provides_samples,
        },
        asc,
    ))
}

/// Enumerate and activate the (synchronous) MS AAC encoder MFT.
fn enumerate_aac_encoder() -> Result<IMFTransform, G2gError> {
    let out_info = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Audio,
        guidSubtype: MFAudioFormat_AAC,
    };
    let flags = MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER;
    let mut activates: *mut Option<IMFActivate> = core::ptr::null_mut();
    let mut count = 0u32;
    // SAFETY: MFTEnumEx allocates a CoTaskMem array freed below.
    unsafe {
        MFTEnumEx(
            MFT_CATEGORY_AUDIO_ENCODER,
            flags,
            None,
            Some(&out_info),
            &mut activates,
            &mut count,
        )
        .map_err(mf_err)?;
    }
    let mut chosen: Option<Result<IMFTransform, G2gError>> = None;
    // SAFETY: take ownership of each entry (releasing on drop), activate the first.
    unsafe {
        for i in 0..count as usize {
            let entry = core::ptr::read(activates.add(i));
            if let Some(activate) = entry {
                if chosen.is_none() {
                    chosen = Some(activate.ActivateObject::<IMFTransform>().map_err(mf_err));
                }
            }
        }
        if !activates.is_null() {
            CoTaskMemFree(Some(activates.cast()));
        }
    }
    chosen.unwrap_or(Err(G2gError::Hardware(HardwareError::Other)))
}

/// Read the AudioSpecificConfig from the negotiated output type's
/// `MF_MT_USER_DATA` (HEAACWAVEINFO: 12 info bytes then the ASC).
fn read_audio_specific_config(transform: &IMFTransform) -> Result<Vec<u8>, G2gError> {
    // SAFETY: querying the current output type + its user-data blob.
    unsafe {
        let out_type = transform.GetOutputCurrentType(0).map_err(mf_err)?;
        let size = out_type.GetBlobSize(&MF_MT_USER_DATA).map_err(mf_err)? as usize;
        let mut buf = alloc::vec![0u8; size];
        out_type
            .GetBlob(&MF_MT_USER_DATA, &mut buf, None)
            .map_err(mf_err)?;
        if buf.len() > HEAAC_INFO_BYTES {
            Ok(buf[HEAAC_INFO_BYTES..].to_vec())
        } else {
            Ok(Vec::new())
        }
    }
}

fn output_buffer_size(transform: &IMFTransform) -> Result<u32, G2gError> {
    // SAFETY: stream-info query on the owning thread.
    let info = unsafe { transform.GetOutputStreamInfo(0) }.map_err(mf_err)?;
    // Floor at a generous AAC access-unit size so an early zero estimate never
    // under-allocates (a 1024-sample AU is well under 1 KiB at these bitrates).
    Ok(info.cbSize.max(8192))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intercept_accepts_s16_rejects_other() {
        let enc = MfAacEncode::new();
        let s16 = Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        assert_eq!(enc.intercept_caps(&s16), Ok(s16));
        let f32 = Caps::Audio {
            format: AudioFormat::PcmF32Le,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        assert_eq!(enc.intercept_caps(&f32), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn derived_output_maps_pcm_to_aac() {
        let enc = MfAacEncode::new();
        let CapsConstraint::DerivedOutput(f) = enc.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let out = f(&Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 1,
            sample_rate: 44_100,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        });
        assert_eq!(
            out.alternatives(),
            &[Caps::Audio {
                format: AudioFormat::Aac,
                channels: 1,
                sample_rate: 44_100,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            }]
        );
    }

    #[test]
    fn bitrate_defaults_and_validates() {
        assert_eq!(MfAacEncode::new().bytes_per_sec, DEFAULT_BYTES_PER_SEC);
        assert!(VALID_BYTES_PER_SEC.contains(&DEFAULT_BYTES_PER_SEC));
        // an invalid bitrate is rejected at configure (no MFT created).
        let mut enc = MfAacEncode::new().with_bytes_per_second(9_999);
        let caps = Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        assert!(matches!(
            enc.configure_pipeline(&caps),
            Err(G2gError::CapsMismatch)
        ));
    }
}
