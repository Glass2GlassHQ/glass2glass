// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Stream metadata tags (the GStreamer `GstTagList` analog).
//!
//! A demuxer surfaces a stream's descriptive metadata (title, artist, encoder,
//! ...) as a [`TagList`], delivered to the application out of band on the bus
//! ([`BusMessage::Tag`](crate::bus::BusMessage::Tag)) and to the elements
//! downstream in the stream
//! ([`PipelinePacket::Tags`](crate::PipelinePacket::Tags)). Common keys are typed;
//! anything else keeps its container-native name in [`Tag::Other`], so a tag a
//! given container defines but this enum doesn't still round-trips.
//!
//! # Global and per-stream tags
//!
//! A multi-stream container tags the file as a whole *and* each of its streams,
//! and the two stay distinct. A demuxer posts the container's own tags once as
//! [`BusMessage::Tag`](crate::bus::BusMessage::Tag) and each stream's as a
//! [`BusMessage::StreamTag`](crate::bus::BusMessage::StreamTag) carrying that
//! stream's id, never folding one into the other.
//!
//! The conflict rule: when the same key is set both container-globally and on a
//! stream, **the stream's tag wins on that stream's pad**, while the global one
//! still stands for every stream that does not set the key. [`resolve_tags`]
//! applies it for a consumer that wants one list per stream.
//!
//! A muxer runs the inverse split ([`split_tags`]): a tag every input carries
//! identically is written once at the container level, a tag already set
//! globally is not repeated on a stream, and everything else is written in that
//! stream's own per-track container (a Matroska `Targets`-scoped `Tag`, an MP4
//! `trak/udta/meta/ilst`).

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::frame::PipelinePacket;
use crate::meta::Orientation;
use crate::VideoCodec;

const IMAGE_MEDIA_TYPES: [(VideoCodec, &str); 3] = [
    (VideoCodec::Mjpeg, "image/jpeg"),
    (VideoCodec::Png, "image/png"),
    (VideoCodec::WebP, "image/webp"),
];

const STEREO_MODE_NAMES: [(StereoMode, &str); 5] = [
    (StereoMode::Mono, "mono"),
    (StereoMode::TopBottom, "top-bottom"),
    (StereoMode::LeftRight, "left-right"),
    (StereoMode::Custom, "custom"),
    (StereoMode::RightLeft, "right-left"),
];

const EQUIRECTANGULAR_NAME: &str = "equirectangular";
const CUBEMAP_NAME: &str = "cubemap";
const OMAF_CUBEMAP_NAME: &str = "omaf-cubemap";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SphericalMapping {
    pub projection: SphericalProjection,
    // degrees in 16.16 fixed point, the pose the spherical video v2 prhd box stores
    pub yaw: i32,
    pub pitch: i32,
    pub roll: i32,
}

impl SphericalMapping {
    pub const fn unrotated(projection: SphericalProjection) -> Self {
        SphericalMapping {
            projection,
            yaw: 0,
            pitch: 0,
            roll: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SphericalProjection {
    // each bound is the 0.32 fixed point fraction of the full projection cropped from that edge
    Equirectangular {
        bound_top: u32,
        bound_bottom: u32,
        bound_left: u32,
        bound_right: u32,
    },
    // the spherical video v2 cbmp layout, where 0 is right, left, up over down, front, back
    Cubemap {
        layout: u32,
        padding: u32,
    },
    // the H.264 and H.265 cubemap projection SEI's fixed face layout, which no cbmp layout describes
    OmafCubemap,
}

impl SphericalProjection {
    pub const WHOLE_EQUIRECTANGULAR: SphericalProjection = SphericalProjection::Equirectangular {
        bound_top: 0,
        bound_bottom: 0,
        bound_left: 0,
        bound_right: 0,
    };

    fn name(&self) -> &'static str {
        match self {
            SphericalProjection::Equirectangular { .. } => EQUIRECTANGULAR_NAME,
            SphericalProjection::Cubemap { .. } => CUBEMAP_NAME,
            SphericalProjection::OmafCubemap => OMAF_CUBEMAP_NAME,
        }
    }

    fn from_name(name: &str) -> Option<SphericalProjection> {
        // a name alone gives the whole equirectangular picture or the unpadded layout 0 cubemap
        if name.eq_ignore_ascii_case(EQUIRECTANGULAR_NAME) {
            Some(SphericalProjection::WHOLE_EQUIRECTANGULAR)
        } else if name.eq_ignore_ascii_case(CUBEMAP_NAME) {
            Some(SphericalProjection::Cubemap {
                layout: 0,
                padding: 0,
            })
        } else if name.eq_ignore_ascii_case(OMAF_CUBEMAP_NAME) {
            Some(SphericalProjection::OmafCubemap)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StereoMode {
    Mono,
    // left eye in the top half
    TopBottom,
    // left eye in the left half
    LeftRight,
    // the views are laid out by something else, such as per-eye meshes
    Custom,
    // right eye in the left half
    RightLeft,
}

impl StereoMode {
    pub(crate) fn name(self) -> &'static str {
        STEREO_MODE_NAMES
            .iter()
            .find_map(|(mode, name)| (*mode == self).then_some(*name))
            .expect("every stereo mode has a name")
    }

    pub(crate) fn from_name(name: &str) -> Option<StereoMode> {
        STEREO_MODE_NAMES
            .iter()
            .find_map(|(mode, known)| known.eq_ignore_ascii_case(name).then_some(*mode))
    }
}

/// One stream-metadata tag. The typed variants are the cross-container common
/// keys (VorbisComment / Matroska / FLV `onMetaData` all define them under the
/// same names); [`Tag::Number`] carries an integer-valued key (an MP4 `trkn` /
/// `disk` / `tmpo` / `cpil` atom), [`Tag::Freeform`] a key namespaced by a
/// reverse-DNS owner (an MP4 `----` atom), and [`Tag::Other`] any other key
/// verbatim.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Tag {
    Title(String),
    Artist(String),
    Album(String),
    /// The encoding application or library.
    Encoder(String),
    Language(String),
    Comment(String),
    /// An integer-valued tag. The cross-container keys are the associated
    /// constants ([`Tag::TRACK_NUMBER`], ...); anything else keeps its
    /// container-native key.
    Number {
        key: String,
        value: u64,
    },
    /// A tag whose key is scoped by a reverse-DNS namespace (`com.apple.iTunes`
    /// and friends), the MP4 `----` atom's `mean` / `name` pair. A container
    /// with no namespace concept flattens it to the `namespace:key` string
    /// [`Tag::key`] reports.
    Freeform {
        namespace: String,
        key: String,
        value: String,
    },
    /// A tag whose key is not one of the typed variants.
    Other {
        key: String,
        value: String,
    },
    // an embedded picture such as cover art, still encoded, GStreamer's `image` tag
    Image {
        codec: VideoCodec,
        data: Vec<u8>,
    },
    // how a video track is turned for display, GStreamer's `image-orientation` tag
    ImageOrientation(Orientation),
    // how a 360 video track maps onto the sphere, ffmpeg's spherical mapping side data
    SphericalMapping(SphericalMapping),
    // how a stereoscopic video track packs its two views into each picture, ffmpeg's stereo 3D side data
    StereoMode(StereoMode),
}

impl Tag {
    /// Position of this track within its album (MP4 `trkn`).
    pub const TRACK_NUMBER: &'static str = "track-number";
    /// How many tracks the album holds (MP4 `trkn`'s second half).
    pub const TRACK_COUNT: &'static str = "track-count";
    pub const IMAGE_ORIENTATION: &'static str = "image-orientation";
    /// Position of this disc within its set (MP4 `disk`).
    pub const DISC_NUMBER: &'static str = "album-disc-number";
    /// How many discs the set holds (MP4 `disk`'s second half).
    pub const DISC_COUNT: &'static str = "album-disc-count";
    /// Tempo in beats per minute (MP4 `tmpo`).
    pub const BEATS_PER_MINUTE: &'static str = "beats-per-minute";
    /// Part of a compilation, `0` or `1` (MP4 `cpil`).
    pub const COMPILATION: &'static str = "compilation";
    pub const SPHERICAL_MAPPING: &'static str = "spherical-mapping";
    pub const STEREO_MODE: &'static str = "stereo-mode";

    /// The tag's key: the conventional lowercase name of a typed variant, the
    /// stored key of a [`Number`](Tag::Number) / [`Other`](Tag::Other), or the
    /// `namespace:key` of a [`Freeform`](Tag::Freeform). Two tags with the same
    /// key are the same metadata, which is what the global / per-stream conflict
    /// rule turns on.
    pub fn key(&self) -> Cow<'_, str> {
        match self {
            Tag::Title(_) => Cow::Borrowed("title"),
            Tag::Artist(_) => Cow::Borrowed("artist"),
            Tag::Album(_) => Cow::Borrowed("album"),
            Tag::Encoder(_) => Cow::Borrowed("encoder"),
            Tag::Language(_) => Cow::Borrowed("language"),
            Tag::Comment(_) => Cow::Borrowed("comment"),
            Tag::Number { key, .. } | Tag::Other { key, .. } => Cow::Borrowed(key),
            Tag::Freeform { namespace, key, .. } => Cow::Owned(format!("{namespace}:{key}")),
            Tag::Image { .. } => Cow::Borrowed("image"),
            Tag::ImageOrientation(_) => Cow::Borrowed(Tag::IMAGE_ORIENTATION),
            Tag::SphericalMapping(_) => Cow::Borrowed(Tag::SPHERICAL_MAPPING),
            Tag::StereoMode(_) => Cow::Borrowed(Tag::STEREO_MODE),
        }
    }

    /// The tag's value as text: a [`Number`](Tag::Number) renders in decimal, so
    /// a container with only string-valued metadata (Matroska `SimpleTag`, FLV
    /// `onMetaData`) can carry every variant.
    pub fn value_string(&self) -> Cow<'_, str> {
        match self {
            Tag::Title(v)
            | Tag::Artist(v)
            | Tag::Album(v)
            | Tag::Encoder(v)
            | Tag::Language(v)
            | Tag::Comment(v)
            | Tag::Freeform { value: v, .. }
            | Tag::Other { value: v, .. } => Cow::Borrowed(v),
            Tag::Number { value, .. } => Cow::Owned(format!("{value}")),
            Tag::Image { codec, data } => Cow::Owned(format!(
                "{}, {} bytes",
                crate::caps::codec_gst_media_type(*codec),
                data.len()
            )),
            Tag::ImageOrientation(orientation) => {
                Cow::Borrowed(orientation.image_orientation_name())
            }
            Tag::SphericalMapping(mapping) => Cow::Borrowed(mapping.projection.name()),
            Tag::StereoMode(mode) => Cow::Borrowed(mode.name()),
        }
    }

    // `None` for a media type that names no still-image codec
    pub fn image(media_type: &str, data: Vec<u8>) -> Option<Tag> {
        // ID3 and FLAC writers also label JPEG as image/jpg
        let media_type = if media_type.eq_ignore_ascii_case("image/jpg") {
            "image/jpeg"
        } else {
            media_type
        };
        let &(codec, _) = IMAGE_MEDIA_TYPES
            .iter()
            .find(|(_, known)| known.eq_ignore_ascii_case(media_type))?;
        Some(Tag::Image { codec, data })
    }

    /// The MIME type of an embedded image with a supported still-image codec.
    pub fn image_media_type(&self) -> Option<&'static str> {
        let Tag::Image { codec, .. } = self else {
            return None;
        };
        IMAGE_MEDIA_TYPES
            .iter()
            .find_map(|(known, media_type)| (known == codec).then_some(*media_type))
    }

    /// Map a `key`/`value` pair to a typed tag, or [`Tag::Other`] when the key
    /// is unrecognized. The key match is ASCII case-insensitive, since the
    /// container metadata formats that feed this treat keys that way.
    pub fn from_key_value(key: &str, value: &str) -> Tag {
        let v = String::from(value);
        if key.eq_ignore_ascii_case("title") {
            Tag::Title(v)
        } else if key.eq_ignore_ascii_case("artist") {
            Tag::Artist(v)
        } else if key.eq_ignore_ascii_case("album") {
            Tag::Album(v)
        } else if key.eq_ignore_ascii_case("encoder") {
            Tag::Encoder(v)
        } else if key.eq_ignore_ascii_case("language") {
            Tag::Language(v)
        } else if key.eq_ignore_ascii_case("comment") || key.eq_ignore_ascii_case("description") {
            Tag::Comment(v)
        } else if let Some(orientation) = key
            .eq_ignore_ascii_case(Tag::IMAGE_ORIENTATION)
            .then(|| Orientation::from_image_orientation_name(value))
            .flatten()
        {
            Tag::ImageOrientation(orientation)
        } else if let Some(projection) = key
            .eq_ignore_ascii_case(Tag::SPHERICAL_MAPPING)
            .then(|| SphericalProjection::from_name(value))
            .flatten()
        {
            Tag::SphericalMapping(SphericalMapping::unrotated(projection))
        } else if let Some(mode) = key
            .eq_ignore_ascii_case(Tag::STEREO_MODE)
            .then(|| StereoMode::from_name(value))
            .flatten()
        {
            Tag::StereoMode(mode)
        } else {
            Tag::Other {
                key: String::from(key),
                value: v,
            }
        }
    }
}

// what a tag list in the stream describes: the whole file, or the one stream it travels in
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagScope {
    Global,
    Stream,
}

/// An ordered, deduplication-free list of [`Tag`]s for one stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TagList {
    tags: Vec<Tag>,
}

impl TagList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, tag: Tag) {
        self.tags.push(tag);
    }

    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    pub fn len(&self) -> usize {
        self.tags.len()
    }

    /// The tags in insertion order.
    pub fn tags(&self) -> &[Tag] {
        &self.tags
    }

    // the tags a container with only text metadata fields can write
    pub fn text_tags(&self) -> impl Iterator<Item = &Tag> {
        self.tags
            .iter()
            .filter(|tag| !matches!(tag, Tag::Image { .. }))
    }
}

impl FromIterator<Tag> for TagList {
    fn from_iter<I: IntoIterator<Item = Tag>>(iter: I) -> Self {
        Self {
            tags: iter.into_iter().collect(),
        }
    }
}

/// The tags that apply to one stream: the container's `global` tags less any key
/// the stream sets itself, then the stream's own. The demux side of the merge
/// policy in this module's docs, for a consumer that wants the effective list
/// for one pad (a demuxer posts the two lists separately and never merges them).
pub fn resolve_tags(global: &TagList, stream: &TagList) -> TagList {
    let mut out = TagList::new();
    for tag in global.tags() {
        if !stream.tags().iter().any(|s| s.key() == tag.key()) {
            out.push(tag.clone());
        }
    }
    for tag in stream.tags() {
        out.push(tag.clone());
    }
    out
}

// the tags one stream carried so far, for whoever sends them again
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamTags {
    pub global: TagList,
    pub stream: TagList,
}

impl StreamTags {
    pub fn note(&mut self, tags: &TagList, scope: TagScope) {
        let known = match scope {
            TagScope::Global => &mut self.global,
            TagScope::Stream => &mut self.stream,
        };
        *known = resolve_tags(known, tags);
    }

    // the tags that apply to the stream, `set` being those set on the element itself, which win
    pub fn under(&self, set: &TagList) -> TagList {
        resolve_tags(&resolve_tags(&self.global, &self.stream), set)
    }

    pub fn packets(&self) -> impl Iterator<Item = PipelinePacket> + '_ {
        [
            (&self.global, TagScope::Global),
            (&self.stream, TagScope::Stream),
        ]
        .into_iter()
        .filter_map(|(tags, scope)| tags_packet(tags.clone(), scope))
    }
}

// `None` for an empty list, which gst sends no event for
#[doc(hidden)]
pub fn tags_packet(tags: TagList, scope: TagScope) -> Option<PipelinePacket> {
    (!tags.is_empty()).then_some(PipelinePacket::Tags { tags, scope })
}

/// Split a muxer's tags into what the container-level slot carries and what each
/// stream's own slot carries: the mux side of the merge policy in this module's
/// docs. A tag every stream repeats identically joins `global` (written once);
/// a tag already in `global` drops out of the per-stream lists; anything left
/// stays on its stream, including a tag whose key `global` also sets (the stream
/// wins on its own pad).
pub fn split_tags(global: &TagList, per_stream: &[TagList]) -> (TagList, Vec<TagList>) {
    let mut out_global = global.clone();
    if per_stream.len() > 1 {
        for tag in per_stream[0].tags() {
            let shared = per_stream[1..].iter().all(|s| s.tags().contains(tag));
            if shared && !out_global.tags().contains(tag) {
                out_global.push(tag.clone());
            }
        }
    }
    let out_streams = per_stream
        .iter()
        .map(|s| {
            s.tags()
                .iter()
                .filter(|t| !out_global.tags().contains(t))
                .cloned()
                .collect()
        })
        .collect();
    (out_global, out_streams)
}

#[cfg(test)]
mod tests {
    use super::*;

    // gst's gst_video_orientation_from_tag maps these names to its videoflip methods
    #[test]
    fn image_orientation_reads_gst_names() {
        let gst_mapping = [
            ("rotate-0", Orientation::Identity),
            ("rotate-90", Orientation::Rotate90Cw),
            ("rotate-180", Orientation::Rotate180),
            ("rotate-270", Orientation::Rotate90Ccw),
            ("flip-rotate-0", Orientation::HorizontalMirror),
            ("flip-rotate-90", Orientation::Transverse),
            ("flip-rotate-180", Orientation::VerticalMirror),
            ("flip-rotate-270", Orientation::Transpose),
        ];
        for (name, orientation) in gst_mapping {
            let tag = Tag::from_key_value(Tag::IMAGE_ORIENTATION, name);
            assert_eq!(tag, Tag::ImageOrientation(orientation));
            assert_eq!(tag.key(), Tag::IMAGE_ORIENTATION);
            assert_eq!(tag.value_string(), name);
        }
        assert_eq!(
            Tag::from_key_value(Tag::IMAGE_ORIENTATION, "rotate-45"),
            Tag::Other {
                key: Tag::IMAGE_ORIENTATION.into(),
                value: "rotate-45".into()
            }
        );
    }

    #[test]
    fn spherical_tags_read_back_their_own_names() {
        let tags = [
            Tag::SphericalMapping(SphericalMapping::unrotated(
                SphericalProjection::WHOLE_EQUIRECTANGULAR,
            )),
            Tag::SphericalMapping(SphericalMapping::unrotated(SphericalProjection::Cubemap {
                layout: 0,
                padding: 0,
            })),
            Tag::SphericalMapping(SphericalMapping::unrotated(
                SphericalProjection::OmafCubemap,
            )),
            Tag::StereoMode(StereoMode::TopBottom),
            Tag::StereoMode(StereoMode::RightLeft),
        ];
        for tag in tags {
            assert_eq!(Tag::from_key_value(&tag.key(), &tag.value_string()), tag);
        }
        assert_eq!(
            Tag::from_key_value(Tag::STEREO_MODE, "checkerboard"),
            Tag::Other {
                key: Tag::STEREO_MODE.into(),
                value: "checkerboard".into()
            }
        );
    }

    #[test]
    fn maps_known_keys_case_insensitively() {
        assert_eq!(
            Tag::from_key_value("TITLE", "Song"),
            Tag::Title("Song".into())
        );
        assert_eq!(
            Tag::from_key_value("Artist", "Band"),
            Tag::Artist("Band".into())
        );
        assert_eq!(
            Tag::from_key_value("encoder", "libopus"),
            Tag::Encoder("libopus".into())
        );
        assert_eq!(
            Tag::from_key_value("DESCRIPTION", "hi"),
            Tag::Comment("hi".into())
        );
    }

    #[test]
    fn unknown_key_falls_back_to_other() {
        assert_eq!(
            Tag::from_key_value("REPLAYGAIN_TRACK_GAIN", "-3.2 dB"),
            Tag::Other {
                key: "REPLAYGAIN_TRACK_GAIN".into(),
                value: "-3.2 dB".into()
            }
        );
    }

    #[test]
    fn number_and_freeform_report_key_and_value() {
        let n = Tag::Number {
            key: Tag::TRACK_NUMBER.into(),
            value: 3,
        };
        assert_eq!(n.key(), "track-number");
        assert_eq!(n.value_string(), "3");
        let f = Tag::Freeform {
            namespace: "com.apple.iTunes".into(),
            key: "MOOD".into(),
            value: "calm".into(),
        };
        assert_eq!(f.key(), "com.apple.iTunes:MOOD");
        assert_eq!(f.value_string(), "calm");
        assert_eq!(Tag::Title("T".into()).key(), "title");
    }

    #[test]
    fn images_carry_their_codec_and_stay_out_of_text_tags() {
        let jpeg = Tag::image("image/jpg", Vec::from([0xFF, 0xD8, 0xFF])).expect("a JPEG");
        assert_eq!(
            jpeg,
            Tag::Image {
                codec: VideoCodec::Mjpeg,
                data: Vec::from([0xFF, 0xD8, 0xFF])
            }
        );
        assert_eq!(jpeg.key(), "image");
        assert_eq!(jpeg.value_string(), "image/jpeg, 3 bytes");
        assert_eq!(Tag::image("image/bmp", Vec::new()), None);
        assert_eq!(Tag::image("-->", Vec::new()), None);
        let list: TagList = [jpeg, Tag::Title("T".into())].into_iter().collect();
        assert_eq!(
            list.text_tags().collect::<Vec<_>>(),
            [&Tag::Title("T".into())]
        );
    }

    /// The conflict rule: the stream's tag wins for a key both scopes set, and a
    /// global tag the stream leaves alone still applies.
    #[test]
    fn resolve_lets_the_stream_win_on_a_shared_key() {
        let global: TagList = [Tag::Title("File".into()), Tag::Album("Set".into())]
            .into_iter()
            .collect();
        let stream: TagList = [Tag::Title("Track".into())].into_iter().collect();
        let merged = resolve_tags(&global, &stream);
        assert_eq!(
            merged.tags(),
            &[Tag::Album("Set".into()), Tag::Title("Track".into())]
        );
    }

    #[test]
    fn split_hoists_shared_tags_and_keeps_stream_only_ones() {
        let global: TagList = [Tag::Album("Set".into())].into_iter().collect();
        let a: TagList = [
            Tag::Encoder("g2g".into()),
            Tag::Album("Set".into()),
            Tag::Title("Video".into()),
        ]
        .into_iter()
        .collect();
        let b: TagList = [Tag::Encoder("g2g".into()), Tag::Title("Audio".into())]
            .into_iter()
            .collect();
        let (out_global, streams) = split_tags(&global, &[a, b]);
        assert_eq!(
            out_global.tags(),
            &[Tag::Album("Set".into()), Tag::Encoder("g2g".into())],
            "the tag both streams repeat moves up, once"
        );
        assert_eq!(
            streams[0].tags(),
            &[Tag::Title("Video".into())],
            "the already-global album drops out, the stream-only title stays"
        );
        assert_eq!(streams[1].tags(), &[Tag::Title("Audio".into())]);
    }

    /// A per-stream tag whose key is also set globally stays on its stream: it
    /// is the override the conflict rule resolves.
    #[test]
    fn split_keeps_a_stream_override_of_a_global_key() {
        let global: TagList = [Tag::Title("File".into())].into_iter().collect();
        let a: TagList = [Tag::Title("Video".into())].into_iter().collect();
        let (out_global, streams) = split_tags(&global, &[a]);
        assert_eq!(out_global.tags(), &[Tag::Title("File".into())]);
        assert_eq!(streams[0].tags(), &[Tag::Title("Video".into())]);
        assert_eq!(
            resolve_tags(&out_global, &streams[0]).tags(),
            &[Tag::Title("Video".into())]
        );
    }

    #[test]
    fn taglist_collects_and_reports() {
        let list: TagList = [Tag::Title("T".into()), Tag::Artist("A".into())]
            .into_iter()
            .collect();
        assert_eq!(list.len(), 2);
        assert!(!list.is_empty());
        assert_eq!(list.tags()[0], Tag::Title("T".into()));
        assert!(TagList::new().is_empty());
    }
}
