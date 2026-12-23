// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Still-image parsers (`jpegparse`, `pngparse`, `jpeg2000parse`): a byte stream in
//! (arbitrary chunks from `filesrc`, or one image per buffer from
//! `multifilesrc`), one whole image per buffer out with the geometry its own
//! header declares.
//!
//! This is what lets a still or an MJPEG dump reach a decoder at all: `MjpegDec`
//! and `PngDec` take one complete image per buffer, and a byte source hands over
//! whatever a read returned. The framing walks the format's own structure
//! (`stillframe`), so a file split across reads and several files joined
//! in one buffer both come out as whole images.
//!
//! The geometry comes from the image, not from negotiation, so a `CapsChanged`
//! carries it before the first buffer and again on any mid-stream size change (an
//! image sequence can change size). Timestamps come from the negotiated
//! framerate, since a byte stream carries none; an upstream buffer that does
//! carry a presentation time re-bases the counter onto it.
//!
//! A JPEG well short of the frame height upstream declares (a container
//! header's) is one field of an interlaced frame, as motion JPEG in AVI stores
//! it: the two fields go out as one buffer declared at twice the field height,
//! which `MjpegDec` weaves into one frame.

use core::future::Future;
use core::marker::PhantomData;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_warn, AsyncElement, BitstreamAlignment, Caps, CapsConstraint, CapsSet, Colorimetry,
    ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Rate, VideoCodec,
};

use crate::compositor::frame_period_ns;
use crate::frame_clock::ChunkStamps;
#[cfg(feature = "std")]
use crate::jpeg2000::{codestream_of, ImageSize, Jp2Header};
use crate::stillframe::{
    jpeg_frame_length, jpeg_geometry, png_frame_length, png_geometry, FrameLength, ImageAssembler,
    JPEG_SIGNATURE,
};
#[cfg(feature = "std")]
use crate::stillframe::{JP2_SIGNATURE, JPEG_2000_CODESTREAM_SIGNATURE};
#[cfg(feature = "std")]
use g2g_core::log::Target;

/// One still-image format's framing and header geometry, the two things the
/// parser needs and the only thing that differs between `jpegparse` and
/// `pngparse`.
pub trait StillImageFormat: Send {
    /// The codec the caps name.
    const CODEC: VideoCodec;
    /// Long name for `gst-inspect`.
    const LONG_NAME: &'static str;
    /// Length of the complete image at the start of a buffer.
    const FRAME_LENGTH: FrameLength;
    /// The bytes an image opens with, for a format whose streams carry padding
    /// between images that the parser skips. Empty fails the parse on any byte
    /// outside an image.
    const SIGNATURES_AFTER_PADDING: &'static [&'static [u8]];
    /// `(width, height)` from one whole image's header.
    fn geometry(image: &[u8]) -> Option<(u32, u32)>;
    // a container can store one interlaced frame as two half-height images, one per field
    const CARRIES_FIELD_PAIRS: bool;

    // the read-only properties that describe the last image, valued by `describe`
    const DESCRIPTION: &'static [PropertySpec] = &[];
    fn describe(_image: &[u8]) -> Vec<(&'static str, PropValue)> {
        Vec::new()
    }
    fn colorimetry(_image: &[u8], _upstream: Colorimetry) -> Colorimetry {
        Colorimetry::UNKNOWN
    }
    // the bitstream decoders take, out of the file the image arrived in
    fn bitstream(image: Vec<u8>) -> Option<Vec<u8>> {
        Some(image)
    }
}

/// JPEG framing: `SOI` to `EOI`, geometry from the frame header (`SOF`).
#[derive(Debug)]
pub struct Jpeg;

impl StillImageFormat for Jpeg {
    const CODEC: VideoCodec = VideoCodec::Mjpeg;
    const LONG_NAME: &'static str = "JPEG parser";
    const FRAME_LENGTH: FrameLength = jpeg_frame_length;
    // AVI pads each MJPEG chunk with FF bytes, and files carry trailers past EOI.
    const SIGNATURES_AFTER_PADDING: &'static [&'static [u8]] = &[&JPEG_SIGNATURE];
    // interlaced motion JPEG in AVI
    const CARRIES_FIELD_PAIRS: bool = true;

    fn geometry(image: &[u8]) -> Option<(u32, u32)> {
        jpeg_geometry(image)
    }
}

/// PNG framing: signature to `IEND`, geometry from `IHDR`.
#[derive(Debug)]
pub struct Png;

impl StillImageFormat for Png {
    const CODEC: VideoCodec = VideoCodec::Png;
    const LONG_NAME: &'static str = "PNG parser";
    const FRAME_LENGTH: FrameLength = png_frame_length;
    const SIGNATURES_AFTER_PADDING: &'static [&'static [u8]] = &[];
    const CARRIES_FIELD_PAIRS: bool = false;

    fn geometry(image: &[u8]) -> Option<(u32, u32)> {
        png_geometry(image)
    }
}

/// JPEG 2000 framing: a bare codestream, or a JP2 file reduced to its codestream.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct Jpeg2000;

#[cfg(feature = "std")]
impl StillImageFormat for Jpeg2000 {
    const CODEC: VideoCodec = VideoCodec::Jpeg2000;
    const LONG_NAME: &'static str = "JPEG 2000 parser";
    const FRAME_LENGTH: FrameLength = crate::jpeg2000::jpeg2000_frame_length;
    // JP2 files carry metadata boxes past the codestream
    const SIGNATURES_AFTER_PADDING: &'static [&'static [u8]] =
        &[&JPEG_2000_CODESTREAM_SIGNATURE, &JP2_SIGNATURE];
    const CARRIES_FIELD_PAIRS: bool = false;
    const DESCRIPTION: &'static [PropertySpec] = &[
        PropertySpec::new(
            "sampling",
            PropKind::Str,
            "component layout of the last picture, as gst's `sampling` caps field names it, or XYZ \
             for a digital cinema profile; empty before the first picture or for another layout",
        )
        .read_only(),
        PropertySpec::new(
            "num-components",
            PropKind::Uint,
            "components of the last picture",
        )
        .read_only(),
        PropertySpec::new(
            "bit-depth",
            PropKind::Uint,
            "bits per sample of the last picture's deepest component",
        )
        .read_only(),
        PropertySpec::new(
            "profile",
            PropKind::Uint,
            "the last picture's Rsiz field, gst's `profile` caps field",
        )
        .read_only(),
    ];

    fn geometry(image: &[u8]) -> Option<(u32, u32)> {
        let size = ImageSize::of_codestream(codestream_of(image)?)?;
        Some((size.width, size.height))
    }

    fn describe(image: &[u8]) -> Vec<(&'static str, PropValue)> {
        codestream_of(image)
            .and_then(ImageSize::of_codestream)
            .map(|size| size.describe(Jp2Header::of(image).colorimetry))
            .unwrap_or_default()
    }

    fn colorimetry(image: &[u8], upstream: Colorimetry) -> Colorimetry {
        match Jp2Header::of(image).colorimetry {
            Colorimetry::UNKNOWN => upstream,
            colorimetry => colorimetry,
        }
    }

    fn bitstream(image: Vec<u8>) -> Option<Vec<u8>> {
        if Jp2Header::of(&image).palette {
            g2g_warn!(
                Target::category("Jpeg2000Parse"),
                "the picture's palette is outside its codestream"
            );
            return None;
        }
        codestream_of(&image).map(<[u8]>::to_vec)
    }
}

/// Frames a still-image byte stream into whole images and refines their caps.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::stillparse::JpegParse;
///
/// // gst-launch equivalent: filesrc location=frame.jpg ! jpegparse ! mjpegdec ! ...
/// let parser = JpegParse::new();
/// assert_eq!(parser.images_emitted(), 0);
/// ```
#[derive(Debug)]
pub struct StillImageParse<F: StillImageFormat> {
    assembler: ImageAssembler,
    /// The framerate negotiation fixed, which the timestamps step by.
    framerate: Rate,
    /// The geometry, alignment and colorimetry last emitted, so caps are re-declared only on a
    /// real change.
    declared: Option<(u32, u32, BitstreamAlignment, Colorimetry)>,
    upstream_colorimetry: Colorimetry,
    description: Vec<(&'static str, PropValue)>,
    // the frame height upstream declares, a container header's
    container_height: Option<u32>,
    alignment: BitstreamAlignment,
    // the first field of an interlaced frame, held until the second arrives
    first_field: Option<Vec<u8>>,
    stamps: ChunkStamps,
    /// A presentation time from upstream, applied to the next image emitted.
    pending_pts: Option<u64>,
    base_ns: u64,
    /// Images emitted since the last time base, the presentation-time counter.
    since_base: u64,
    sequence: u64,
    configured: bool,
    log_name: LogName,
    format: PhantomData<F>,
}

/// `jpegparse`: a JPEG / MJPEG byte stream framed into access units.
pub type JpegParse = StillImageParse<Jpeg>;
/// `pngparse`: a PNG byte stream framed into whole images.
pub type PngParse = StillImageParse<Png>;
/// `jpeg2000parse`: a JPEG 2000 byte stream framed into codestreams.
#[cfg(feature = "std")]
pub type Jpeg2000Parse = StillImageParse<Jpeg2000>;

impl<F: StillImageFormat> Default for StillImageParse<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: StillImageFormat> StillImageParse<F> {
    pub fn new() -> Self {
        Self {
            assembler: ImageAssembler::default(),
            framerate: Rate::Any,
            declared: None,
            upstream_colorimetry: Colorimetry::UNKNOWN,
            description: Vec::new(),
            container_height: None,
            alignment: BitstreamAlignment::Unspecified,
            first_field: None,
            stamps: ChunkStamps::default(),
            pending_pts: None,
            base_ns: 0,
            since_base: 0,
            sequence: 0,
            configured: false,
            log_name: LogName::default(),
            format: PhantomData,
        }
    }

    /// Count of whole images emitted.
    pub fn images_emitted(&self) -> u64 {
        self.sequence
    }

    /// What the element accepts and produces: the format's codec at any
    /// geometry. The output is the same media type, framed, so the caps differ
    /// only once the header's geometry is known.
    fn stream_caps(
        width: Dim,
        height: Dim,
        framerate: Rate,
        alignment: BitstreamAlignment,
        colorimetry: Colorimetry,
    ) -> Caps {
        Caps::CompressedVideo {
            codec: F::CODEC,
            width,
            height,
            framerate,
            colorimetry,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment,
        }
    }

    fn adopt_upstream_caps(&mut self, caps: &Caps) {
        if let Caps::CompressedVideo {
            framerate,
            height,
            alignment,
            colorimetry,
            ..
        } = caps
        {
            self.framerate = framerate.clone();
            self.upstream_colorimetry = *colorimetry;
            let new_height = match height {
                Dim::Fixed(height) => Some(*height),
                _ => None,
            };
            if self.alignment != *alignment || self.container_height != new_height {
                self.drop_unpaired_field();
            }
            self.container_height = new_height;
            self.alignment = *alignment;
        }
    }

    // the threshold ffmpeg and GStreamer use: a field image is under three quarters of the frame height
    fn is_field(&self, image_height: u32) -> bool {
        F::CARRIES_FIELD_PAIRS
            && (self.alignment == BitstreamAlignment::FieldPair
                || self.container_height.is_some_and(|frame_height| {
                    u64::from(image_height) * 4 < u64::from(frame_height) * 3
                }))
    }

    // an image that is one field waits for the second, then both go out as one access unit
    async fn take_image(
        &mut self,
        image: Vec<u8>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let (width, height) = F::geometry(&image).ok_or(G2gError::CapsMismatch)?;
        self.description = F::describe(&image);
        let colorimetry = F::colorimetry(&image, self.upstream_colorimetry);
        let image = F::bitstream(image).ok_or(G2gError::CapsMismatch)?;
        if !self.is_field(height) {
            self.drop_unpaired_field();
            return self.emit(image, (width, height), colorimetry, out).await;
        }
        let Some(first_field) = self.first_field.take() else {
            self.first_field = Some(image);
            return Ok(());
        };
        if F::geometry(&first_field) != Some((width, height)) {
            return Err(G2gError::CapsMismatch);
        }
        let frame_height = height.checked_mul(2).ok_or(G2gError::CapsMismatch)?;
        self.emit(
            [first_field, image].concat(),
            (width, frame_height),
            colorimetry,
            out,
        )
        .await
    }

    fn drop_unpaired_field(&mut self) {
        if self.first_field.take().is_some() {
            g2g_warn!(self, "dropping a field with no second field to pair");
        }
    }

    /// Push one access unit, declaring its geometry first when it changed.
    async fn emit(
        &mut self,
        access_unit: Vec<u8>,
        (width, height): (u32, u32),
        colorimetry: Colorimetry,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let alignment = if self.alignment == BitstreamAlignment::FieldPair {
            self.alignment
        } else {
            BitstreamAlignment::Unspecified
        };
        let declared = Some((width, height, alignment, colorimetry));
        if self.declared != declared {
            out.push(PipelinePacket::CapsChanged(Self::stream_caps(
                Dim::Fixed(width),
                Dim::Fixed(height),
                self.framerate.clone(),
                alignment,
                colorimetry,
            )))
            .await?;
            self.declared = declared;
        }
        if let Some(pts) = self.pending_pts.take() {
            self.base_ns = pts;
            self.since_base = 0;
        }
        let period_ns = match self.framerate {
            Rate::Fixed(q16) => frame_period_ns(q16),
            // No rate to step by: every image carries the base time, which is
            // what a single still wants.
            _ => 0,
        };
        let pts_ns = self.base_ns + self.since_base.saturating_mul(period_ns);
        self.since_base += 1;
        let frame = Frame::from_system_bytes(
            access_unit,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: period_ns,
                // Every still decodes on its own.
                keyframe: true,
                ..FrameTiming::default()
            },
            self.sequence,
        );
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }
}

impl<F: StillImageFormat> AsyncElement for StillImageParse<F> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            F::LONG_NAME,
            "Codec/Parser/Video",
            "Frames a still-image byte stream into whole images and refines their caps",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        F::DESCRIPTION
    }

    fn set_property(&mut self, name: &str, _value: PropValue) -> Result<(), PropError> {
        match F::DESCRIPTION.iter().any(|spec| spec.name == name) {
            true => Err(PropError::ReadOnly),
            false => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let described = self.description.iter().find(|(known, _)| *known == name);
        if let Some((_, value)) = described {
            return Some(value.clone());
        }
        let spec = F::DESCRIPTION.iter().find(|spec| spec.name == name)?;
        Some(match spec.kind {
            PropKind::Str => PropValue::Str(String::new()),
            _ => PropValue::Uint(0),
        })
    }

    /// Reads host memory, so it takes system frames only.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&Self::stream_caps(
            Dim::Any,
            Dim::Any,
            Rate::Any,
            BitstreamAlignment::Unspecified,
            Colorimetry::UNKNOWN,
        ))
    }

    /// Pass-through identity: the media type is unchanged and the geometry is
    /// refined at runtime via `CapsChanged`, once the header is read.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::CompressedVideo { codec, .. } = absolute_caps else {
            return Err(G2gError::CapsMismatch);
        };
        if *codec != F::CODEC {
            return Err(G2gError::CapsMismatch);
        }
        self.adopt_upstream_caps(absolute_caps);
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
                    let slice = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    if let Some(pts) = self.stamps.take_pts(&frame.timing) {
                        self.pending_pts = Some(pts);
                    }
                    let images = match F::SIGNATURES_AFTER_PADDING {
                        [] => self.assembler.push(slice, F::FRAME_LENGTH)?,
                        signatures => self.assembler.push_skipping_padding(
                            slice,
                            F::FRAME_LENGTH,
                            signatures,
                        )?,
                    };
                    for image in images {
                        self.take_image(image, out).await?;
                    }
                }
                PipelinePacket::Eos => {
                    self.drop_unpaired_field();
                    let finished = match F::SIGNATURES_AFTER_PADDING {
                        [] => self.assembler.finish(),
                        signatures => self.assembler.finish_skipping_padding(signatures),
                    };
                    if let Err(e) = finished {
                        g2g_warn!(self, "stream ends inside an image");
                        return Err(e);
                    }
                }
                PipelinePacket::Flush => {
                    self.assembler.reset();
                    self.first_field = None;
                    self.stamps = ChunkStamps::default();
                    self.pending_pts = None;
                    self.base_ns = 0;
                    self.since_base = 0;
                    self.declared = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    self.stamps.note_segment(&segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                // The refined caps this element emits replace the upstream
                // declaration, whose geometry is a placeholder.
                PipelinePacket::CapsChanged(caps) => self.adopt_upstream_caps(&caps),
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }
}

impl<F: StillImageFormat> LogSource for StillImageParse<F> {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

impl<F: StillImageFormat> PadTemplates for StillImageParse<F> {
    fn pad_templates() -> Vec<PadTemplate> {
        // A still is a one-frame stream down to a single pixel; the geometry is
        // a fixable `Range` placeholder, refined from the header at runtime.
        let caps = CapsSet::one(crate::typefind::elementary_video_caps(F::CODEC));
        Vec::from([PadTemplate::sink(caps.clone()), PadTemplate::source(caps)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    use g2g_core::PushOutcome;

    /// The geometry the test images declare, and the rate negotiation fixes.
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 48;
    const FRAMERATE_FPS: u32 = 25;

    #[derive(Default)]
    struct RecordingSink {
        packets: Vec<PipelinePacket>,
    }

    impl OutputSink for RecordingSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            self.packets.push(packet);
            core::task::Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    impl RecordingSink {
        fn payloads(&self) -> Vec<Vec<u8>> {
            self.packets
                .iter()
                .filter_map(|p| match p {
                    PipelinePacket::DataFrame(f) => {
                        Some(f.domain.as_system_slice().expect("system").to_vec())
                    }
                    _ => None,
                })
                .collect()
        }

        fn caps(&self) -> Vec<Caps> {
            self.packets
                .iter()
                .filter_map(|p| match p {
                    PipelinePacket::CapsChanged(c) => Some(c.clone()),
                    _ => None,
                })
                .collect()
        }

        fn pts(&self) -> Vec<u64> {
            self.packets
                .iter()
                .filter_map(|p| match p {
                    PipelinePacket::DataFrame(f) => Some(f.timing.pts_ns),
                    _ => None,
                })
                .collect()
        }
    }

    /// A PNG shaped file declaring `width` x `height`, with `filler` bytes of
    /// image data so two of them differ in length.
    fn png_image(width: u32, height: u32, filler: usize) -> Vec<u8> {
        const IHDR_PAYLOAD: u32 = 13;
        let mut file = Vec::from([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        file.extend_from_slice(&IHDR_PAYLOAD.to_be_bytes());
        file.extend_from_slice(b"IHDR");
        file.extend_from_slice(&width.to_be_bytes());
        file.extend_from_slice(&height.to_be_bytes());
        file.extend_from_slice(&[8, 6, 0, 0, 0]);
        file.extend_from_slice(&[0u8; 4]);
        file.extend_from_slice(&(filler as u32).to_be_bytes());
        file.extend_from_slice(b"IDAT");
        file.extend_from_slice(&vec![0xAB; filler]);
        file.extend_from_slice(&[0u8; 4]);
        file.extend_from_slice(&0u32.to_be_bytes());
        file.extend_from_slice(b"IEND");
        file.extend_from_slice(&[0u8; 4]);
        file
    }

    fn png_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Png,
            width: Dim::Fixed(WIDTH),
            height: Dim::Fixed(HEIGHT),
            framerate: Rate::Fixed(FRAMERATE_FPS << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn jpeg_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Mjpeg,
            width: Dim::Fixed(WIDTH),
            height: Dim::Fixed(HEIGHT),
            framerate: Rate::Fixed(FRAMERATE_FPS << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn parser() -> PngParse {
        let mut parser = PngParse::new();
        parser
            .configure_pipeline(&png_caps())
            .expect("PNG at a fixed rate");
        parser
    }

    fn data_frame(bytes: &[u8], pts_ns: u64) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            bytes.to_vec(),
            FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            },
            0,
        ))
    }

    #[tokio::test]
    async fn rejoins_images_split_across_buffers() {
        let images = [png_image(WIDTH, HEIGHT, 30), png_image(WIDTH, HEIGHT, 41)];
        let stream: Vec<u8> = images.concat();
        let mut parser = parser();
        let mut sink = RecordingSink::default();
        // An odd chunk size, so both images straddle buffer boundaries.
        for piece in stream.chunks(17) {
            parser
                .process(data_frame(piece, 0), &mut sink)
                .await
                .expect("the chunk parses");
        }
        parser
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("the stream ends on an image boundary");
        assert_eq!(sink.payloads(), images.to_vec());
        assert_eq!(parser.images_emitted(), 2);
    }

    #[tokio::test]
    async fn declares_the_header_geometry_once_and_again_on_a_change() {
        let mut parser = parser();
        let mut sink = RecordingSink::default();
        for image in [
            png_image(WIDTH, HEIGHT, 8),
            png_image(WIDTH, HEIGHT, 8),
            png_image(WIDTH / 2, HEIGHT / 2, 8),
        ] {
            parser
                .process(data_frame(&image, 0), &mut sink)
                .await
                .expect("the image parses");
        }
        let rate = Rate::Fixed(FRAMERATE_FPS << 16);
        assert_eq!(
            sink.caps(),
            vec![
                StillImageParse::<Png>::stream_caps(
                    Dim::Fixed(WIDTH),
                    Dim::Fixed(HEIGHT),
                    rate.clone(),
                    BitstreamAlignment::Unspecified,
                    Colorimetry::UNKNOWN,
                ),
                StillImageParse::<Png>::stream_caps(
                    Dim::Fixed(WIDTH / 2),
                    Dim::Fixed(HEIGHT / 2),
                    rate,
                    BitstreamAlignment::Unspecified,
                    Colorimetry::UNKNOWN,
                ),
            ]
        );
    }

    #[tokio::test]
    async fn timestamps_step_by_the_negotiated_rate_and_rebase_on_upstream() {
        let image = png_image(WIDTH, HEIGHT, 8);
        let period_ns = 1_000_000_000 / u64::from(FRAMERATE_FPS);
        let mut parser = parser();
        let mut sink = RecordingSink::default();
        for _ in 0..3 {
            parser
                .process(data_frame(&image, 0), &mut sink)
                .await
                .expect("the image parses");
        }
        const DEMUXER_PTS_NS: u64 = 5_000_000_000;
        parser
            .process(data_frame(&image, DEMUXER_PTS_NS), &mut sink)
            .await
            .expect("the image parses");
        assert_eq!(
            sink.pts(),
            vec![0, period_ns, 2 * period_ns, DEMUXER_PTS_NS]
        );
    }

    #[tokio::test]
    async fn a_truncated_image_fails_the_stream() {
        let image = png_image(WIDTH, HEIGHT, 8);
        let mut parser = parser();
        let mut sink = RecordingSink::default();
        parser
            .process(data_frame(&image[..image.len() / 2], 0), &mut sink)
            .await
            .expect("a partial image is not an error yet");
        assert_eq!(
            parser.process(PipelinePacket::Eos, &mut sink).await.err(),
            Some(G2gError::CapsMismatch),
            "the half image is reported, not silently dropped"
        );
    }

    #[tokio::test]
    async fn a_jpeg_stream_frames_into_access_units() {
        // Two minimal baseline JPEGs back to back, the MJPEG dump case.
        let image = jpeg_image(WIDTH as u16, HEIGHT as u16);
        let mut parser = JpegParse::new();
        parser
            .configure_pipeline(&jpeg_caps())
            .expect("JPEG at a fixed rate");
        let mut sink = RecordingSink::default();
        let mut stream = image.clone();
        stream.extend_from_slice(&image);
        parser
            .process(data_frame(&stream, 0), &mut sink)
            .await
            .expect("the buffer parses");
        assert_eq!(sink.payloads(), vec![image.clone(), image]);
        assert_eq!(
            sink.caps(),
            vec![StillImageParse::<Jpeg>::stream_caps(
                Dim::Fixed(WIDTH),
                Dim::Fixed(HEIGHT),
                Rate::Fixed(FRAMERATE_FPS << 16),
                BitstreamAlignment::Unspecified,
                Colorimetry::UNKNOWN,
            )]
        );
    }

    #[tokio::test]
    async fn a_jpeg_stream_skips_padding_between_and_after_images() {
        // AVI's FF padding after each image, then a text trailer past the last EOI.
        const AVI_PADDING: [u8; 2] = [0xFF, 0xFF];
        const TRAILER: &[u8] = b"821242";
        let image = jpeg_image(WIDTH as u16, HEIGHT as u16);
        let mut stream = image.clone();
        stream.extend_from_slice(&AVI_PADDING);
        stream.extend_from_slice(&image);
        stream.extend_from_slice(&AVI_PADDING);
        stream.extend_from_slice(TRAILER);
        // Every split point, so a signature cut in half across buffers is kept.
        for cut in 0..stream.len() {
            let mut parser = JpegParse::new();
            parser
                .configure_pipeline(&jpeg_caps())
                .expect("JPEG at a fixed rate");
            let mut sink = RecordingSink::default();
            for piece in [&stream[..cut], &stream[cut..]] {
                parser
                    .process(data_frame(piece, 0), &mut sink)
                    .await
                    .expect("padding is skipped");
            }
            parser
                .process(PipelinePacket::Eos, &mut sink)
                .await
                .expect("a trailer is not an unfinished image");
            assert_eq!(
                sink.payloads(),
                vec![image.clone(), image.clone()],
                "cut at {cut}"
            );
        }
    }

    #[tokio::test]
    async fn jpeg_fields_pair_into_one_access_unit_at_the_frame_height() {
        let frame_height = HEIGHT * 2;
        let field = jpeg_image(WIDTH as u16, HEIGHT as u16);
        let container_caps = StillImageParse::<Jpeg>::stream_caps(
            Dim::Fixed(WIDTH),
            Dim::Fixed(frame_height),
            Rate::Fixed(FRAMERATE_FPS << 16),
            BitstreamAlignment::Unspecified,
            Colorimetry::UNKNOWN,
        );
        let mut parser = JpegParse::new();
        parser
            .configure_pipeline(&container_caps)
            .expect("JPEG at a fixed rate");
        let mut sink = RecordingSink::default();
        let avi_chunk = [field.clone(), field.clone()].concat();
        for _ in 0..2 {
            parser
                .process(data_frame(&avi_chunk, 0), &mut sink)
                .await
                .expect("the chunk parses");
        }
        assert_eq!(sink.payloads(), vec![avi_chunk.clone(), avi_chunk]);
        assert_eq!(
            sink.caps(),
            vec![StillImageParse::<Jpeg>::stream_caps(
                Dim::Fixed(WIDTH),
                Dim::Fixed(frame_height),
                Rate::Fixed(FRAMERATE_FPS << 16),
                BitstreamAlignment::Unspecified,
                Colorimetry::UNKNOWN,
            )]
        );
    }

    #[tokio::test]
    async fn a_multi_picture_jpeg_frames_as_one_image() {
        let second = jpeg_image(WIDTH as u16 / 2, HEIGHT as u16 / 2);
        let primary_without_index = jpeg_image(WIDTH as u16, HEIGHT as u16);
        // APP2: length, "MPF\0", big-endian TIFF header, one IFD entry, its two 16-byte image entries
        const INDEX_LEN: usize = 2 + 4 + 8 + 2 + 12 + 4 + 32;
        let index_at = 2 + 2 + 2 + 4;
        let primary_len = primary_without_index.len() + 2 + INDEX_LEN;
        let mut index = vec![0xFF, 0xE2];
        index.extend_from_slice(&(INDEX_LEN as u16).to_be_bytes());
        index.extend_from_slice(b"MPF\0MM\0*");
        index.extend_from_slice(&8u32.to_be_bytes());
        index.extend_from_slice(&1u16.to_be_bytes());
        index.extend_from_slice(&[0xB0, 0x02, 0x00, 0x07]);
        index.extend_from_slice(&32u32.to_be_bytes());
        index.extend_from_slice(&26u32.to_be_bytes());
        index.extend_from_slice(&0u32.to_be_bytes());
        for (size, offset) in [(primary_len, 0), (second.len(), primary_len - index_at)] {
            index.extend_from_slice(&0u32.to_be_bytes());
            index.extend_from_slice(&(size as u32).to_be_bytes());
            index.extend_from_slice(&(offset as u32).to_be_bytes());
            index.extend_from_slice(&0u32.to_be_bytes());
        }
        let mut file = primary_without_index[..2].to_vec();
        file.extend_from_slice(&index);
        file.extend_from_slice(&primary_without_index[2..]);
        assert_eq!(file.len(), primary_len);
        file.extend_from_slice(&second);

        let mut parser = JpegParse::new();
        parser.configure_pipeline(&jpeg_caps()).unwrap();
        let mut sink = RecordingSink::default();
        parser
            .process(data_frame(&file, 0), &mut sink)
            .await
            .unwrap();
        parser
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        assert_eq!(sink.payloads(), vec![file]);
    }

    #[test]
    fn a_frame_header_shorter_than_its_sides_declares_no_geometry() {
        let mut image = jpeg_image(WIDTH as u16, HEIGHT as u16);
        // SOF0 length 3: the precision byte only
        image[5] = 0x03;
        assert_eq!(Jpeg::geometry(&image), None);
    }

    /// A baseline-JPEG shaped file: `SOI`, `SOF0` at `width` x `height`, `SOS`
    /// with a few entropy bytes, `EOI`.
    fn jpeg_image(width: u16, height: u16) -> Vec<u8> {
        let mut file = vec![0xFF, 0xD8];
        file.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        file.extend_from_slice(&height.to_be_bytes());
        file.extend_from_slice(&width.to_be_bytes());
        file.extend_from_slice(&[0x01, 0x01, 0x11, 0x00]);
        file.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
        file.extend_from_slice(&[0x37; 12]);
        file.extend_from_slice(&[0xFF, 0xD9]);
        file
    }
}
