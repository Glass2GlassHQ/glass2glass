// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata,
    FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, VideoCodec,
};
use gif::streaming_decoder::{Block, Decoded, OutputBuffer, StreamingDecoder};
use gif::{AnyExtension, DisposalMethod, Extension};

use crate::gifenc::{gif_caps, DELAY_UNIT_NS};
use crate::stillframe::MAX_ENCODED_BYTES;
use crate::stillimage::{packed_byte_size, rgba_byte_size, StillImageOutput};
use crate::videofx::any_geometry;

const BYTES_PER_PIXEL: usize = 4;
const TRANSPARENT: [u8; BYTES_PER_PIXEL] = [0; BYTES_PER_PIXEL];

const MAX_ANIMATION_PICTURES: u32 = 100_000;

// browsers show a picture for 0.1 s when its delay is under 0.02 s
const SHORTEST_DELAY: u16 = 2;
const REPLACEMENT_DELAY: u16 = 10;

const LOOP_EXTENSION_NAME: &[u8] = b"NETSCAPE2.0";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GifLoop {
    ForceYes,
    ForceNo,
    Image,
}

const LOOP_NAMES: [(&str, GifLoop); 3] = [
    ("force-yes", GifLoop::ForceYes),
    ("force-no", GifLoop::ForceNo),
    ("image", GifLoop::Image),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plays {
    Forever,
    Times(u32),
}

struct Picture {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    duration_ns: u64,
}

enum Event {
    Picture(Picture),
    End,
}

struct Animation {
    decoder: StreamingDecoder,
    global_palette: Box<[u8]>,
    canvas: Vec<u8>,
    frame: gif::Frame<'static>,
    // color indices of the picture being read, in the order the file stores them
    indices: Vec<u8>,
    indices_read: usize,
    pictures: u32,
    plays: Plays,
    loop_count_follows: bool,
    has_begun: bool,
}

impl Animation {
    fn new() -> Self {
        Self {
            decoder: StreamingDecoder::new(),
            global_palette: Box::default(),
            canvas: Vec::new(),
            frame: gif::Frame::default(),
            indices: Vec::new(),
            indices_read: 0,
            pictures: 0,
            plays: Plays::Times(1),
            loop_count_follows: false,
            has_begun: false,
        }
    }

    // `None` once `input` is used up
    fn next_event(&mut self, input: &mut &[u8]) -> Result<Option<Event>, G2gError> {
        while !input.is_empty() {
            self.has_begun = true;
            let unread = &mut self.indices[self.indices_read..];
            let mut output = match unread.is_empty() {
                true => OutputBuffer::None,
                false => OutputBuffer::Slice(unread),
            };
            let (used, decoded) = self
                .decoder
                .update(input, &mut output)
                .map_err(|_| G2gError::CapsMismatch)?;
            *input = &input[used..];
            match decoded {
                Decoded::GlobalPalette(palette) => self.global_palette = palette,
                Decoded::SubBlock { ext, .. } => self.read_extension(ext),
                Decoded::FrameMetadata(_) => self.start_picture()?,
                Decoded::BytesDecoded(count) => {
                    self.indices_read += count.get();
                    if self.indices_read == self.indices.len() {
                        return Ok(Some(Event::Picture(self.finished_picture())));
                    }
                }
                // files with too little data for a picture show the rows they have
                Decoded::DataEnd if !self.indices.is_empty() => {
                    return Ok(Some(Event::Picture(self.finished_picture())));
                }
                Decoded::BlockStart(Block::Trailer) => return Ok(Some(Event::End)),
                _ => {}
            }
        }
        Ok(None)
    }

    fn read_extension(&mut self, extension: AnyExtension) {
        if extension.into_known() != Some(Extension::Application) {
            return;
        }
        let data = self.decoder.last_ext_sub_block();
        if let ([1, low, high], true) = (data, self.loop_count_follows) {
            self.plays = match u16::from_le_bytes([*low, *high]) {
                0 => Plays::Forever,
                repeats => Plays::Times(u32::from(repeats) + 1),
            };
        }
        self.loop_count_follows = data == LOOP_EXTENSION_NAME;
    }

    fn start_picture(&mut self) -> Result<(), G2gError> {
        if self.pictures == MAX_ANIMATION_PICTURES {
            return Err(G2gError::CapsMismatch);
        }
        let (width, height) = (self.decoder.width().into(), self.decoder.height().into());
        self.canvas.resize(rgba_byte_size(width, height)?, 0);
        self.frame = self.decoder.current_frame().clone();
        let frame = &self.frame;
        let pixels = packed_byte_size(frame.width.into(), frame.height.into(), 1)?;
        self.indices.clear();
        self.indices.resize(pixels, 0);
        self.indices_read = 0;
        Ok(())
    }

    fn finished_picture(&mut self) -> Picture {
        self.pictures += 1;
        let frame = &self.frame;
        let palette = frame.palette.as_deref().unwrap_or(&self.global_palette);
        let canvas_width = usize::from(self.decoder.width());
        let (left, top) = (usize::from(frame.left), usize::from(frame.top));
        let width = usize::from(frame.width);
        let visible_width = width.min(canvas_width.saturating_sub(left));
        let restored = (frame.dispose == DisposalMethod::Previous).then(|| self.canvas.clone());

        let rows = self.indices[..self.indices_read].chunks(width);
        let canvas_row = |stored_row| {
            let row = match frame.interlaced {
                true => interlaced_row(stored_row, usize::from(frame.height)),
                false => stored_row,
            };
            let start = ((top + row) * canvas_width + left) * BYTES_PER_PIXEL;
            start..start + visible_width * BYTES_PER_PIXEL
        };
        for (stored_row, indices) in rows.enumerate() {
            let Some(pixels) = self.canvas.get_mut(canvas_row(stored_row)) else {
                continue;
            };
            let pixels = pixels.as_chunks_mut::<BYTES_PER_PIXEL>().0;
            for (pixel, &index) in pixels.iter_mut().zip(indices) {
                let start = usize::from(index) * 3;
                let color = palette.get(start..start + 3);
                if let (Some([r, g, b]), true) = (color, frame.transparent != Some(index)) {
                    *pixel = [*r, *g, *b, u8::MAX];
                }
            }
        }

        let delay = match frame.delay {
            0..SHORTEST_DELAY => REPLACEMENT_DELAY,
            delay => delay,
        };
        let picture = Picture {
            pixels: self.canvas.clone(),
            width: self.decoder.width().into(),
            height: self.decoder.height().into(),
            duration_ns: u64::from(delay) * DELAY_UNIT_NS,
        };

        if let Some(canvas) = restored {
            self.canvas = canvas;
        } else if frame.dispose == DisposalMethod::Background {
            for stored_row in 0..usize::from(frame.height) {
                if let Some(pixels) = self.canvas.get_mut(canvas_row(stored_row)) {
                    pixels.as_chunks_mut().0.fill(TRANSPARENT);
                }
            }
        }
        self.indices.clear();
        self.indices_read = 0;
        picture
    }
}

// the GIF89a passes: rows 0, 8, .. then 4, 12, .. then 2, 6, .. then 1, 3, ..
fn interlaced_row(stored_row: usize, height: usize) -> usize {
    let mut before = 0;
    for (start, step) in [(0, 8), (4, 8), (2, 4)] {
        let rows = height.saturating_sub(start).div_ceil(step);
        if stored_row < before + rows {
            return start + (stored_row - before) * step;
        }
        before += rows;
    }
    1 + (stored_row - before) * 2
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::gifdec::{GifDec, GifLoop};
///
/// let once = GifDec::new().with_loop(GifLoop::ForceNo);
/// ```
pub struct GifDec {
    looping: GifLoop,
    animation: Animation,
    // the animation so far, kept to play it again
    encoded: Vec<u8>,
    framerate: Rate,
    // `None` until the next buffer states it
    next_pts_ns: Option<u64>,
    output: StillImageOutput,
    has_ended_one: bool,
    configured: bool,
}

impl core::fmt::Debug for GifDec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GifDec")
            .field("looping", &self.looping)
            .field("next_pts_ns", &self.next_pts_ns)
            .finish_non_exhaustive()
    }
}

impl Default for GifDec {
    fn default() -> Self {
        Self::new()
    }
}

impl GifDec {
    pub fn new() -> Self {
        Self {
            looping: GifLoop::Image,
            animation: Animation::new(),
            encoded: Vec::new(),
            framerate: Rate::Any,
            next_pts_ns: None,
            output: StillImageOutput::default(),
            has_ended_one: false,
            configured: false,
        }
    }

    pub fn with_loop(mut self, looping: GifLoop) -> Self {
        self.looping = looping;
        self
    }

    async fn show(&mut self, picture: Picture, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let pts_ns = self.next_pts_ns.unwrap_or(0);
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns: picture.duration_ns,
            keyframe: true,
            ..Default::default()
        };
        self.next_pts_ns = Some(pts_ns.saturating_add(picture.duration_ns));
        self.output
            .push_rgba(
                out,
                picture.pixels,
                picture.width,
                picture.height,
                &self.framerate,
                timing,
            )
            .await
    }

    async fn decode(&mut self, bytes: &[u8], out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let mut input = bytes;
        loop {
            if self.has_ended_one && !self.animation.has_begun {
                // some writers pad a file after its trailer
                let padding = input.iter().take_while(|&&byte| byte != b'G').count();
                input = &input[padding..];
            }
            let unread = input;
            let event = self.animation.next_event(&mut input)?;
            if self.looping != GifLoop::ForceNo {
                let used = &unread[..unread.len() - input.len()];
                if self.encoded.len() + used.len() > MAX_ENCODED_BYTES {
                    return Err(G2gError::CapsMismatch);
                }
                self.encoded.extend_from_slice(used);
            }
            match event {
                Some(Event::Picture(picture)) => self.show(picture, out).await?,
                Some(Event::End) => self.end_animation(out).await?,
                None => return Ok(()),
            }
        }
    }

    async fn end_animation(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let ended = core::mem::replace(&mut self.animation, Animation::new());
        let encoded = core::mem::take(&mut self.encoded);
        if ended.pictures == 0 {
            return Err(G2gError::CapsMismatch);
        }
        let plays = match self.looping {
            GifLoop::ForceYes => Plays::Forever,
            GifLoop::ForceNo => Plays::Times(1),
            GifLoop::Image => ended.plays,
        };
        self.has_ended_one = true;
        let mut played = 1;
        while plays == Plays::Forever || plays != Plays::Times(played) {
            let mut animation = Animation::new();
            let mut input = encoded.as_slice();
            while let Some(Event::Picture(picture)) = animation.next_event(&mut input)? {
                self.show(picture, out).await?;
            }
            played = played.wrapping_add(1);
        }
        Ok(())
    }
}

impl AsyncElement for GifDec {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Gif decoder",
            "Codec/Decoder/Image",
            "Decodes still and animated GIF images to RGBA",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&gif_caps(Dim::Any, Dim::Any, Rate::Any))
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::CompressedVideo {
                codec: VideoCodec::Gif,
                width,
                height,
                framerate,
                ..
            } => CapsSet::one(Caps::RawVideo {
                format: RawVideoFormat::Rgba8,
                width: width.clone(),
                height: height.clone(),
                framerate: framerate.clone(),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
            }),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::CompressedVideo {
            codec: VideoCodec::Gif,
            framerate,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        self.framerate = framerate.clone();
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn reset_timeline(&mut self) {
        self.animation = Animation::new();
        self.encoded = Vec::new();
        self.next_pts_ns = None;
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
                    let bytes = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self.next_pts_ns.is_none() {
                        self.next_pts_ns = frame.timing.pts();
                    }
                    self.decode(bytes, out).await?;
                }
                // a file cut short plays the pictures it has
                PipelinePacket::Eos if self.animation.has_begun => {
                    self.end_animation(out).await?;
                }
                PipelinePacket::Eos | PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    self.reset_timeline();
                    out.push(PipelinePacket::Flush).await?;
                }
                gap @ PipelinePacket::Gap { .. } => {
                    self.next_pts_ns = None;
                    out.push(gap).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        GIFDEC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "loop" => {
                let requested = value.as_str().ok_or(PropError::Type)?;
                self.looping = LOOP_NAMES
                    .into_iter()
                    .find_map(|(name, looping)| (name == requested).then_some(looping))
                    .ok_or(PropError::Value)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "loop" => LOOP_NAMES
                .into_iter()
                .find_map(|(name, looping)| (looping == self.looping).then_some(name))
                .map(|name| PropValue::Str(name.into())),
            _ => None,
        }
    }
}

static GIFDEC_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "loop",
    PropKind::Str,
    "repeat the animation: always, never, or as often as the image asks",
)
.with_enum_values("force-yes | force-no | image")
.with_default("image")];

impl PadTemplates for GifDec {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(gif_caps(Dim::Any, Dim::Any, Rate::Any))),
            PadTemplate::source(CapsSet::one(any_geometry(RawVideoFormat::Rgba8))),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interlaced_rows_follow_the_four_passes() {
        let order = |height| -> Vec<usize> {
            (0..height)
                .map(|stored_row| interlaced_row(stored_row, height))
                .collect()
        };
        assert_eq!(order(10), [0, 8, 4, 2, 6, 1, 3, 5, 7, 9]);
        assert_eq!(order(3), [0, 2, 1]);
        assert_eq!(order(1), [0]);
    }
}
