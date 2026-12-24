// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! FLAC tag writer element (`flactag`): a native `.flac` byte stream in, the
//! same stream with rewritten comments and optional cover art.
//!
//! A FLAC file opens with the `fLaC` marker and a run of metadata blocks, one of
//! which (type 4) holds the VorbisComment fields. This element sets fields in that
//! block, and replaces PICTURE blocks when the supplied tags include images.
//! STREAMINFO stays first, as the format requires, and the other blocks keep
//! their order behind it. The audio frames pass through untouched.
//!
//! A tag of the `tags` property ([`crate::tagproperty`]) wins, then one that
//! arrives with the stream (`PipelinePacket::Tags`), then the comment fields
//! already in the file's header. The fields no new tag sets keep their
//! name and value, and the vendor string stays.
//!
//! # Example
//!
//! ```no_run
//! use g2g_core::AsyncElement;
//! use g2g_core::PropValue;
//! use g2g_plugins::flactag::FlacTag;
//!
//! // gst-launch equivalent:
//! //   filesrc location=in.flac ! flactag tags="artist=Someone" ! filesink location=out.flac
//! let mut element = FlacTag::new();
//! element
//!     .set_property("tags", PropValue::Str("artist=Someone".into()))
//!     .unwrap();
//! ```

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::short_type_name;
use g2g_core::{
    resolve_tags, AsyncElement, AudioFormat, Caps, CapsConstraint, ConfigureOutcome,
    ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropValue, PropertySpec, Tag, TagList,
};

use crate::flacparse::complete_header_len;
use crate::streamtags::StreamTags;
use crate::tagproperty::TagsProperty;
use crate::vorbiscomment::{
    flac_picture_body, retagged_comment, FLAC_BLOCK_HEADER_LEN, FLAC_COMMENT_BLOCK_TYPE,
    FLAC_PICTURE_BLOCK_TYPE,
};

/// The 4 bytes a native FLAC stream opens with.
pub(crate) const FLAC_MARKER: &[u8; 4] = b"fLaC";
/// Metadata block header bit 7: this is the last block before the audio.
pub(crate) const FLAC_LAST_BLOCK: u8 = 0x80;
/// A metadata block's length field is 24 bits, so nothing longer can be written.
pub(crate) const MAX_FLAC_BLOCK_LEN: usize = (1 << 24) - 1;

/// # Example
///
/// ```no_run
/// use g2g_plugins::flactag::FlacTag;
///
/// let element = FlacTag::new();
/// ```
#[derive(Debug, Default)]
pub struct FlacTag {
    configured: bool,
    tags: TagsProperty,
    stream_tags: StreamTags,
    /// Bytes not yet forwarded: the header until it has all arrived.
    buf: Vec<u8>,
    header_scanned_to: usize,
    header_written: bool,
    // the length of the input's header, and how many bytes longer the rewritten one is
    header_len: u64,
    header_growth: i64,
    sequence: u64,
}

impl FlacTag {
    pub fn new() -> Self {
        Self::default()
    }

    /// The tags parsed from the `tags` property.
    pub fn tags(&self) -> &TagList {
        self.tags.tags()
    }

    // a tag of the `tags` property wins over the stream's
    fn written_tags(&self, header: &[u8]) -> Option<TagList> {
        let is_picture = |tag: &Tag| matches!(tag, Tag::Image { .. });
        let mut stream_tags = self.stream_tags.under(&TagList::new());
        // a FLAC picture block has a type and a description that `Tag::Image` lacks, so the header's own are kept
        if metadata_blocks(header)?
            .iter()
            .any(|block| block.kind == FLAC_PICTURE_BLOCK_TYPE)
        {
            stream_tags = stream_tags
                .tags()
                .iter()
                .filter(|tag| !is_picture(tag))
                .cloned()
                .collect();
        }
        Some(resolve_tags(&stream_tags, self.tags.tags()))
    }

    async fn emit(&mut self, data: Vec<u8>, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if data.is_empty() {
            return Ok(());
        }
        // Unstamped: a buffer here can carry bytes from two inputs, so neither
        // input's time describes it. The parser behind this stamps from the
        // frame headers.
        let frame = Frame::from_system_bytes(data, Default::default(), self.sequence);
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }

    /// Rewrite the header once it is whole, then forward the audio behind it.
    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if !self.header_written {
            let Some(header_len) = complete_header_len(&self.buf, &mut self.header_scanned_to)?
            else {
                return Ok(()); // header still arriving
            };
            let header: Vec<u8> = self.buf.drain(..header_len).collect();
            let rewritten = self
                .written_tags(&header)
                .and_then(|tags| rewrite_header(&header, &tags))
                .ok_or(G2gError::CapsMismatch)?;
            self.header_written = true;
            self.header_len = header_len as u64;
            self.header_growth = rewritten.len() as i64 - header_len as i64;
            self.emit(rewritten, out).await?;
        }
        let data: Vec<u8> = core::mem::take(&mut self.buf);
        self.emit(data, out).await
    }
}

/// One metadata block of a FLAC header, as it sits in the stream.
pub(crate) struct MetadataBlock<'a> {
    pub(crate) kind: u8,
    pub(crate) body: &'a [u8],
}

/// Split a complete FLAC header into its metadata blocks. `None` when a block
/// header or body runs past the buffer, which [`complete_header_len`] has
/// already ruled out for a header it accepted.
pub(crate) fn metadata_blocks(header: &[u8]) -> Option<Vec<MetadataBlock<'_>>> {
    if header.get(..FLAC_MARKER.len())? != FLAC_MARKER {
        return None;
    }
    let mut blocks = Vec::new();
    let mut at = FLAC_MARKER.len();
    loop {
        let head = header.get(at..at.checked_add(FLAC_BLOCK_HEADER_LEN)?)?;
        let last = head[0] & FLAC_LAST_BLOCK != 0;
        let kind = head[0] & !FLAC_LAST_BLOCK;
        let len = u32::from_be_bytes([0, head[1], head[2], head[3]]) as usize;
        let start = at.checked_add(FLAC_BLOCK_HEADER_LEN)?;
        let end = start.checked_add(len)?;
        blocks.push(MetadataBlock {
            kind,
            body: header.get(start..end)?,
        });
        if last {
            return Some(blocks);
        }
        at = end;
    }
}

/// The FLAC header with comments and supplied pictures behind STREAMINFO.
/// Other blocks retain their order, including any pictures when none are
/// supplied. `None` for a malformed header or an oversized metadata block.
fn rewrite_header(header: &[u8], tags: &TagList) -> Option<Vec<u8>> {
    let blocks = metadata_blocks(header)?;
    let comment_body = blocks
        .iter()
        .find(|b| b.kind == FLAC_COMMENT_BLOCK_TYPE)
        .map_or(&[][..], |b| b.body);
    let comment = retagged_comment(&[], comment_body, tags);
    let pictures: Vec<_> = tags
        .tags()
        .iter()
        .filter_map(|tag| {
            let Tag::Image { data, .. } = tag else {
                return None;
            };
            Some(flac_picture_body(tag.image_media_type()?, data))
        })
        .collect();

    // STREAMINFO must stay first; the comment goes right behind it, and the rest
    // keep the order they arrived in.
    let mut bodies: Vec<(u8, &[u8])> = Vec::new();
    for block in &blocks {
        if block.kind == FLAC_COMMENT_BLOCK_TYPE
            || (block.kind == FLAC_PICTURE_BLOCK_TYPE && !pictures.is_empty())
        {
            continue;
        }
        bodies.push((block.kind, block.body));
        if bodies.len() == 1 {
            bodies.push((FLAC_COMMENT_BLOCK_TYPE, &comment));
            bodies.extend(
                pictures
                    .iter()
                    .map(|body| (FLAC_PICTURE_BLOCK_TYPE, body.as_slice())),
            );
        }
    }
    native_header(&bodies)
}

// a native FLAC header of `(block type, body)` metadata blocks, `None` without a block or with one too long to write
pub(crate) fn native_header(blocks: &[(u8, &[u8])]) -> Option<Vec<u8>> {
    let mut out = Vec::from(*FLAC_MARKER);
    let last = blocks.len().checked_sub(1)?;
    for (i, (kind, body)) in blocks.iter().enumerate() {
        if body.len() > MAX_FLAC_BLOCK_LEN {
            return None;
        }
        let flag = if i == last { FLAC_LAST_BLOCK } else { 0 };
        out.push(flag | kind);
        out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        out.extend_from_slice(body);
    }
    Some(out)
}

const TAGGED_FORMATS: &[AudioFormat] = &[AudioFormat::Flac];

impl AsyncElement for FlacTag {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        crate::compressed_audio_passthrough::require_format(TAGGED_FORMATS, upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(crate::compressed_audio_passthrough::passthrough_caps(
            TAGGED_FORMATS,
        ))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        crate::compressed_audio_passthrough::require_format(TAGGED_FORMATS, absolute_caps)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "FLAC tag writer",
            "Formatter/Metadata",
            "Rewrites the comments and cover art of a native FLAC stream",
            crate::AARON_BOXER,
        )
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
                    self.buf.extend_from_slice(slice);
                    self.drain(out).await?;
                }
                PipelinePacket::Eos => self.drain(out).await?,
                PipelinePacket::Flush => {
                    self.buf.clear();
                    self.header_scanned_to = 0;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Tags { tags, scope } => {
                    self.stream_tags.note(&tags, scope);
                    out.push(PipelinePacket::Tags { tags, scope }).await?;
                }
                // STREAMINFO stays first in the rewritten header, so its offset stands
                PipelinePacket::Overwrite { offset, frame } if offset >= self.header_len => {
                    if let Some(offset) = offset.checked_add_signed(self.header_growth) {
                        out.push(PipelinePacket::Overwrite { offset, frame })
                            .await?;
                    }
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        FLACTAG_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "tags" => self.tags.set(value.as_str().ok_or(PropError::Type)?),
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "tags" => self.tags.value(),
            _ => None,
        }
    }
}

impl PadTemplates for FlacTag {
    fn pad_templates() -> Vec<PadTemplate> {
        crate::compressed_audio_passthrough::pad_templates(TAGGED_FORMATS)
    }
}

/// `FlacTag`'s settable properties, named as gst `flactag`.
static FLACTAG_PROPS: &[PropertySpec] = &[TagsProperty::SPEC];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{data_bytes, CollectSink};
    use g2g_core::Tag;

    use crate::flacparse::parse_streaminfo;
    use crate::vorbiscomment::{comment_body_vendor, parse_comment_body, vorbis_comment};

    use crate::testutil::{
        flac_block as block, flac_streaminfo as streaminfo, PADDING_TYPE, STREAMINFO_TYPE,
    };

    /// The vendor string the incoming header declares, which the rewrite keeps.
    const UPSTREAM_VENDOR: &[u8] = b"reference libFLAC 1.4.3";
    /// Audio bytes standing in for the frames behind the header.
    const AUDIO: &[u8] = b"\xff\xf8\x69\x18 frame bytes";

    fn flac_stream(comment_tags: &TagList) -> Vec<u8> {
        let mut stream = Vec::from(*FLAC_MARKER);
        stream.extend(block(STREAMINFO_TYPE, false, &streaminfo()));
        stream.extend(block(
            FLAC_COMMENT_BLOCK_TYPE,
            false,
            &vorbis_comment(&[], UPSTREAM_VENDOR, comment_tags),
        ));
        stream.extend(block(PADDING_TYPE, true, &[0u8; 16]));
        stream.extend_from_slice(AUDIO);
        stream
    }

    fn flac_caps() -> Caps {
        Caps::Audio {
            format: AudioFormat::Flac,
            channels: 2,
            sample_rate: 44_100,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    fn tags() -> TagList {
        [Tag::Title("Sine".into()), Tag::Artist("g2g".into())]
            .into_iter()
            .collect()
    }

    async fn run(input: &[u8], chunk: usize) -> Vec<u8> {
        run_with_tags(input, chunk, "title=Sine,artist=g2g").await
    }

    async fn run_with_tags(input: &[u8], chunk: usize, tags: &str) -> Vec<u8> {
        let mut element = FlacTag::new();
        element
            .set_property("tags", PropValue::Str(tags.into()))
            .expect("a valid taglist");
        element.configure_pipeline(&flac_caps()).expect("flac in");
        let mut out = CollectSink::default();
        for piece in input.chunks(chunk) {
            let frame = Frame::from_system_bytes(Vec::from(piece), Default::default(), 0);
            element
                .process(PipelinePacket::DataFrame(frame), &mut out)
                .await
                .expect("process");
        }
        element
            .process(PipelinePacket::Eos, &mut out)
            .await
            .expect("eos");
        data_bytes(&out.packets)
    }

    /// The rewritten block read back by this crate's own VorbisComment reader,
    /// with STREAMINFO, the padding block and the audio all intact around it.
    #[tokio::test]
    async fn rewrites_the_comment_block_only() {
        let stream = flac_stream(&[Tag::Title("Old".into())].into_iter().collect());
        let written = run(&stream, 7).await;
        let header_len = complete_header_len(&written, &mut 0)
            .expect("a FLAC header")
            .expect("the whole header");
        assert_eq!(&written[header_len..], AUDIO, "the audio is untouched");
        let blocks = metadata_blocks(&written[..header_len]).expect("the header parses");
        assert_eq!(
            blocks.iter().map(|b| b.kind).collect::<Vec<_>>(),
            [STREAMINFO_TYPE, FLAC_COMMENT_BLOCK_TYPE, PADDING_TYPE],
            "STREAMINFO stays first and the padding block keeps its place"
        );
        assert_eq!(blocks[0].body, streaminfo());
        assert_eq!(parse_comment_body(blocks[1].body).tags(), tags().tags());
        assert_eq!(
            comment_body_vendor(blocks[1].body).as_deref(),
            Some(core::str::from_utf8(UPSTREAM_VENDOR).unwrap()),
            "the encoder's vendor string survives the rewrite"
        );
        // The rewritten header is still one `flacparse` reads the geometry from.
        let info = parse_streaminfo(&written[..header_len]).expect("STREAMINFO");
        assert_eq!((info.sample_rate, info.channels), (44_100, 2));
    }

    #[tokio::test]
    async fn cover_art_is_written_as_a_picture_block_and_can_be_replaced() {
        let stream = flac_stream(&TagList::new());
        let jpeg = r#"image="data:image/jpeg;base64,/9j/""#;
        let png = r#"image="data:image/png;base64,iVBORw==""#;
        let written = run_with_tags(&stream, 7, jpeg).await;
        let preserved = run(&written, 7).await;
        let replaced = run_with_tags(&preserved, 7, png).await;
        let jpeg_tag = Tag::image("image/jpeg", alloc::vec![0xff, 0xd8, 0xff]);
        let png_tag = Tag::image("image/png", alloc::vec![0x89, 0x50, 0x4e, 0x47]);
        for (output, expected) in [
            (written, jpeg_tag.clone()),
            (preserved, jpeg_tag),
            (replaced, png_tag),
        ] {
            let header_len = complete_header_len(&output, &mut 0).unwrap().unwrap();
            let blocks = metadata_blocks(&output[..header_len]).unwrap();
            let pictures: Vec<_> = blocks
                .iter()
                .filter(|block| block.kind == FLAC_PICTURE_BLOCK_TYPE)
                .map(|block| crate::vorbiscomment::parse_flac_picture(block.body))
                .collect();
            assert_eq!(pictures, [expected]);
            assert_eq!(&output[header_len..], AUDIO);
        }
    }

    /// A header with no comment block gains one, behind STREAMINFO.
    #[tokio::test]
    async fn a_header_without_a_comment_block_gains_one() {
        let mut stream = Vec::from(*FLAC_MARKER);
        stream.extend(block(STREAMINFO_TYPE, true, &streaminfo()));
        stream.extend_from_slice(AUDIO);
        let written = run(&stream, 64).await;
        let header_len = complete_header_len(&written, &mut 0)
            .expect("a FLAC header")
            .expect("the whole header");
        let blocks = metadata_blocks(&written[..header_len]).expect("the header parses");
        assert_eq!(
            blocks.iter().map(|b| b.kind).collect::<Vec<_>>(),
            [STREAMINFO_TYPE, FLAC_COMMENT_BLOCK_TYPE]
        );
        assert_eq!(parse_comment_body(blocks[1].body).tags(), tags().tags());
        assert_eq!(&written[header_len..], AUDIO);
    }

    /// Running the writer twice leaves one comment block, not two.
    #[tokio::test]
    async fn an_existing_comment_block_is_replaced() {
        let stream = flac_stream(&TagList::new());
        let once = run(&stream, 1024).await;
        let twice = run(&once, 3).await;
        assert_eq!(twice, once);
    }
}
