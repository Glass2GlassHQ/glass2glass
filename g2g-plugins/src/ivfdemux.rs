// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! IVF demuxer: the simple raw container libvpx / libaom conformance vectors ship
//! in. A 32-byte `DKIF` header (FourCC codec + geometry + timebase), then before
//! each frame a 12-byte header (frame byte size + timestamp). One video elementary
//! stream out (VP8 / VP9 / AV1 / AV2), the codec read from the header FourCC and the
//! concrete geometry emitted via `CapsChanged`.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    Rate, VideoCodec,
};

use g2g_core::log::{short_type_name, Target};
use g2g_core::{g2g_error, PropError, PropKind, PropValue, PropertySpec};

use crate::av2obu::{PacketDemuxer, TimedUnit};
use crate::fifobuffer::FifoBuffer;

const FILE_HEADER_LEN: usize = 32;
const FRAME_HEADER_LEN: usize = 12;

struct IvfCodec {
    fourcc: &'static [u8; 4],
    codec: VideoCodec,
    stream_name: &'static str,
}

const IVF_CODECS: [IvfCodec; 4] = [
    IvfCodec {
        fourcc: b"VP80",
        codec: VideoCodec::Vp8,
        stream_name: "vp8",
    },
    IvfCodec {
        fourcc: b"VP90",
        codec: VideoCodec::Vp9,
        stream_name: "vp9",
    },
    IvfCodec {
        fourcc: b"AV01",
        codec: VideoCodec::Av1,
        stream_name: "av1",
    },
    IvfCodec {
        fourcc: b"AV02",
        codec: VideoCodec::Av2,
        stream_name: "av2",
    },
];

const ANY_CODEC: &str = "auto";

static IVFDEMUX_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "stream",
    PropKind::Str,
    "the codec the output negotiates as, which the file must hold: auto (whichever codec the file header has) | vp8 | vp9 | av1 | av2",
)
.with_default(ANY_CODEC)];

/// The 32-byte `DKIF` header's fixed fields.
#[derive(Debug, Clone, Copy)]
struct IvfHeader {
    codec: VideoCodec,
    width: u32,
    height: u32,
    /// The frame timebase is `scale / rate` seconds; a frame's timestamp is in
    /// these units, so `pts = ts * scale / rate`.
    rate: u32,
    scale: u32,
}

/// Demuxes an IVF byte stream into its single video elementary stream.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::ivfdemux::IvfDemux;
///
/// let demux = IvfDemux::new();
/// ```
#[derive(Debug, Default)]
pub struct IvfDemux {
    configured: bool,
    /// Bytes accumulated across input chunks, consumed as whole units: the file
    /// header first, then each 12-byte-prefixed frame. A frame split across chunks
    /// stays buffered until the rest arrives.
    buf: FifoBuffer<u8>,
    header: Option<IvfHeader>,
    caps_sent: bool,
    emitted: u64,
    av2_packets: PacketDemuxer,
    negotiated_codec: Option<VideoCodec>,
}

impl IvfDemux {
    pub fn new() -> Self {
        Self::default()
    }

    fn restart(&mut self) {
        *self = Self {
            configured: self.configured,
            negotiated_codec: self.negotiated_codec,
            emitted: self.emitted,
            ..Self::default()
        };
    }

    /// The input this element accepts: an IVF byte stream.
    fn input_caps() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Ivf,
        }
    }

    fn output_alternatives(negotiated_codec: Option<VideoCodec>) -> CapsSet {
        CapsSet::from_alternatives(
            IVF_CODECS
                .iter()
                .map(|known| known.codec)
                .filter(|codec| negotiated_codec.is_none_or(|negotiated| negotiated == *codec))
                .map(crate::typefind::elementary_video_caps)
                .collect(),
        )
    }

    // the `stream` value that negotiates the codec in the file header
    #[cfg(feature = "std")]
    pub(crate) fn stream_name(file_prefix: &[u8]) -> Option<&'static str> {
        let header = Self::parse_header(file_prefix)?;
        IVF_CODECS
            .iter()
            .find(|known| known.codec == header.codec)
            .map(|known| known.stream_name)
    }

    pub fn stream_caps(file_prefix: &[u8]) -> Option<Caps> {
        let header = Self::parse_header(file_prefix)?;
        let declared = crate::typefind::elementary_video_caps(header.codec);
        let header_size = Caps::CompressedVideo {
            codec: header.codec,
            width: Dim::Fixed(header.width),
            height: Dim::Fixed(header.height),
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        // a header size outside the declared range is not trusted
        Some(declared.intersect(&header_size).unwrap_or(declared))
    }

    fn parse_header(buf: &[u8]) -> Option<IvfHeader> {
        if buf.len() < FILE_HEADER_LEN || &buf[0..4] != b"DKIF" {
            return None;
        }
        let codec = IVF_CODECS
            .iter()
            .find(|known| known.fourcc[..] == buf[8..12])?
            .codec;
        let u16le = |o: usize| u16::from_le_bytes([buf[o], buf[o + 1]]) as u32;
        let u32le = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        Some(IvfHeader {
            codec,
            width: u16le(12),
            height: u16le(14),
            rate: u32le(16).max(1),
            scale: u32le(20).max(1),
        })
    }

    /// Parse the file header once (emitting the concrete output caps), then emit
    /// every complete frame currently buffered.
    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.header.is_none() {
            if self.buf.len() < FILE_HEADER_LEN {
                return Ok(());
            }
            let header = Self::parse_header(self.buf.as_slice()).ok_or(G2gError::CapsMismatch)?;
            if self
                .negotiated_codec
                .is_some_and(|negotiated| negotiated != header.codec)
            {
                g2g_error!(
                    Target::category(short_type_name::<Self>()),
                    "the file holds {:?}, not the codec the stream property selects",
                    header.codec
                );
                return Err(G2gError::CapsMismatch);
            }
            self.buf.discard(FILE_HEADER_LEN);
            self.header = Some(header);
        }
        let header = self.header.expect("parsed above");
        // tools that do not know the size write 0x0, which the bitstream parser downstream fills in
        let header_has_size = header.width > 0 && header.height > 0;
        if !self.caps_sent && header_has_size {
            // rate / scale is the timestamp timebase, not a frame rate
            out.push(PipelinePacket::CapsChanged(Caps::CompressedVideo {
                codec: header.codec,
                width: Dim::Fixed(header.width),
                height: Dim::Fixed(header.height),
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            }))
            .await?;
        }
        self.caps_sent = true;
        loop {
            let pending = self.buf.as_slice();
            if pending.len() < FRAME_HEADER_LEN {
                return Ok(());
            }
            let size =
                u32::from_le_bytes([pending[0], pending[1], pending[2], pending[3]]) as usize;
            let ts = u64::from_le_bytes([
                pending[4],
                pending[5],
                pending[6],
                pending[7],
                pending[8],
                pending[9],
                pending[10],
                pending[11],
            ]);
            let end = FRAME_HEADER_LEN.saturating_add(size);
            let Some(data) = pending.get(FRAME_HEADER_LEN..end) else {
                return Ok(()); // partial frame; wait for the next chunk
            };
            let data = data.to_vec();
            self.buf.discard(end);
            let pts_ns = (u128::from(ts) * u128::from(header.scale) * 1_000_000_000
                / u128::from(header.rate)) as u64;
            let units = if header.codec == VideoCodec::Av2 {
                self.av2_packets.demux(&data, pts_ns, 0)
            } else {
                Vec::from([TimedUnit {
                    data,
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns: 0,
                }])
            };
            self.emit(units, out).await?;
        }
    }

    async fn emit(
        &mut self,
        units: Vec<TimedUnit>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        for unit in units {
            let timing = FrameTiming {
                pts_ns: unit.pts_ns,
                dts_ns: unit.dts_ns,
                ..FrameTiming::default()
            };
            let frame = Frame::from_system_bytes(unit.data, timing, self.emitted);
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl AsyncElement for IvfDemux {
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "IVF demuxer",
            "Codec/Demuxer",
            "Demuxes an IVF file into its VP8 / VP9 / AV1 / AV2 frames",
            crate::AARON_BOXER,
        )
    }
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
        upstream_caps.intersect(&Self::input_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        // Without `stream` the codec is unknown until the DKIF header is read, so offer
        // every one an IVF file can carry and let `CapsChanged` fix it at runtime.
        let negotiated_codec = self.negotiated_codec;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Ivf,
            } => Self::output_alternatives(negotiated_codec),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !matches!(
            absolute_caps,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Ivf
            }
        ) {
            return Err(G2gError::CapsMismatch);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        IVFDEMUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name != "stream" {
            return Err(PropError::Unknown);
        }
        let stream_name = value.as_str().ok_or(PropError::Type)?;
        self.negotiated_codec = if stream_name == ANY_CODEC {
            None
        } else {
            let known = IVF_CODECS
                .iter()
                .find(|known| known.stream_name == stream_name)
                .ok_or(PropError::Value)?;
            Some(known.codec)
        };
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (name == "stream").then(|| {
            let stream_name = IVF_CODECS
                .iter()
                .find(|known| Some(known.codec) == self.negotiated_codec)
                .map_or(ANY_CODEC, |known| known.stream_name);
            PropValue::Str(String::from(stream_name))
        })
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
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.buf.extend_from_slice(slice);
                    self.drain(out).await?;
                }
                PipelinePacket::Eos => {
                    self.drain(out).await?;
                    let held = self.av2_packets.drain();
                    self.emit(held, out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                PipelinePacket::Flush => {
                    self.restart();
                    out.push(PipelinePacket::Flush).await?;
                }
                // ByteStream caps carry no geometry; the concrete caps are emitted
                // from the parsed header instead.
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for IvfDemux {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(Self::output_alternatives(None)),
        ])
    }
}

#[cfg(fuzzing)]
pub fn fuzz_parse(data: &[u8]) {
    let _ = IvfDemux::parse_header(data);

    let mut demux = IvfDemux::new();
    if demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Ivf,
        })
        .is_err()
    {
        return;
    }
    let frame = Frame::from_system_bytes(data.to_vec(), FrameTiming::default(), 0);
    let _ = crate::fuzz_process(&mut demux, PipelinePacket::DataFrame(frame));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::CollectSink;
    use alloc::vec;
    use g2g_core::FrameTiming;

    fn ivf_stream(fourcc: &[u8; 4], w: u16, h: u16, frames: &[&[u8]]) -> Vec<u8> {
        let timed: Vec<(u64, &[u8])> = (0..).zip(frames.iter().copied()).collect();
        timed_ivf_stream(fourcc, w, h, &timed)
    }

    fn timed_ivf_stream(fourcc: &[u8; 4], w: u16, h: u16, frames: &[(u64, &[u8])]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"DKIF");
        v.extend_from_slice(&0u16.to_le_bytes()); // version
        v.extend_from_slice(&32u16.to_le_bytes()); // header length
        v.extend_from_slice(fourcc);
        v.extend_from_slice(&w.to_le_bytes());
        v.extend_from_slice(&h.to_le_bytes());
        v.extend_from_slice(&30u32.to_le_bytes()); // timebase rate
        v.extend_from_slice(&1u32.to_le_bytes()); // timebase scale
        v.extend_from_slice(&(frames.len() as u32).to_le_bytes()); // frame count
        v.extend_from_slice(&0u32.to_le_bytes()); // unused
        for (timestamp, f) in frames {
            v.extend_from_slice(&(f.len() as u32).to_le_bytes());
            v.extend_from_slice(&timestamp.to_le_bytes());
            v.extend_from_slice(f);
        }
        v
    }

    fn data_frame(bytes: Vec<u8>) -> Frame {
        Frame::from_system_bytes(bytes, FrameTiming::default(), 0)
    }

    fn configured() -> IvfDemux {
        let mut demux = IvfDemux::new();
        demux
            .configure_pipeline(&Caps::ByteStream {
                encoding: ByteStreamEncoding::Ivf,
            })
            .unwrap();
        demux
    }

    fn payloads(packets: &[PipelinePacket]) -> Vec<&[u8]> {
        packets
            .iter()
            .filter_map(|p| match p {
                PipelinePacket::DataFrame(f) => f.domain.as_system_slice(),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn demuxes_ivf_into_codec_caps_then_frames() {
        let stream = ivf_stream(b"VP90", 176, 144, &[&[1, 2, 3], &[4, 5, 6, 7]]);
        let mut demux = configured();
        let mut sink = CollectSink::default();
        demux
            .process(PipelinePacket::DataFrame(data_frame(stream)), &mut sink)
            .await
            .unwrap();

        assert!(matches!(
            sink.packets[0],
            PipelinePacket::CapsChanged(Caps::CompressedVideo {
                codec: VideoCodec::Vp9,
                width: Dim::Fixed(176),
                height: Dim::Fixed(144),
                ..
            })
        ));
        assert_eq!(
            payloads(&sink.packets),
            vec![&[1u8, 2, 3][..], &[4, 5, 6, 7]]
        );
    }

    #[tokio::test]
    async fn a_header_without_a_size_announces_no_geometry() {
        let stream = ivf_stream(b"VP90", 0, 0, &[&[1, 2, 3]]);
        let mut demux = configured();
        let mut sink = CollectSink::default();
        demux
            .process(PipelinePacket::DataFrame(data_frame(stream)), &mut sink)
            .await
            .unwrap();
        assert!(!sink
            .packets
            .iter()
            .any(|packet| matches!(packet, PipelinePacket::CapsChanged(_))));
        assert_eq!(payloads(&sink.packets), vec![&[1u8, 2, 3][..]]);
    }

    #[tokio::test]
    async fn reads_the_codec_fourcc() {
        for (fourcc, want) in [
            (b"VP80", VideoCodec::Vp8),
            (b"VP90", VideoCodec::Vp9),
            (b"AV01", VideoCodec::Av1),
            (b"AV02", VideoCodec::Av2),
        ] {
            let stream = ivf_stream(fourcc, 64, 48, &[&[0xAB]]);
            let mut demux = configured();
            let mut sink = CollectSink::default();
            demux
                .process(PipelinePacket::DataFrame(data_frame(stream)), &mut sink)
                .await
                .unwrap();
            match &sink.packets[0] {
                PipelinePacket::CapsChanged(Caps::CompressedVideo { codec, .. }) => {
                    assert_eq!(*codec, want)
                }
                p => panic!("expected CapsChanged, got {p:?}"),
            }
        }
    }

    #[tokio::test]
    async fn reassembles_a_frame_split_across_chunks() {
        let stream = ivf_stream(b"AV01", 64, 48, &[&[9u8; 100]]);
        let mut demux = configured();
        let mut sink = CollectSink::default();
        let split = 40; // mid-frame: past the file header, inside the payload
        demux
            .process(
                PipelinePacket::DataFrame(data_frame(stream[..split].to_vec())),
                &mut sink,
            )
            .await
            .unwrap();
        demux
            .process(
                PipelinePacket::DataFrame(data_frame(stream[split..].to_vec())),
                &mut sink,
            )
            .await
            .unwrap();
        assert_eq!(payloads(&sink.packets), vec![&[9u8; 100][..]]);
    }

    #[tokio::test]
    async fn splits_av2_frames_into_units_at_their_display_times() {
        const FRAME_NS: f64 = 1_000_000_000.0 / 30.0;
        let packets = crate::testutil::av2_packets();
        let frames: Vec<(u64, &[u8])> = packets
            .iter()
            .map(|packet| (packet.last_picture, packet.bytes))
            .collect();
        let stream = timed_ivf_stream(b"AV02", 66, 70, &frames);
        let mut demux = configured();
        let mut sink = CollectSink::default();
        demux
            .process(PipelinePacket::DataFrame(data_frame(stream)), &mut sink)
            .await
            .unwrap();

        assert_eq!(
            payloads(&sink.packets).concat(),
            crate::testutil::AV2_STREAM
        );
        let timings = || {
            sink.packets.iter().filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => Some(frame.timing),
                _ => None,
            })
        };
        let shown: Vec<u64> = timings()
            .map(|timing| (timing.pts_ns as f64 / FRAME_NS).round() as u64)
            .collect();
        let expected: Vec<u64> = packets
            .into_iter()
            .flat_map(|packet| packet.pictures)
            .collect();
        assert_eq!(shown, expected);
        assert!(timings().all(|timing| timing.dts_ns <= timing.pts_ns));
        let decode_times: Vec<u64> = timings().map(|timing| timing.dts_ns).collect();
        assert!(decode_times.is_sorted_by(|earlier, later| earlier < later));
    }
}
