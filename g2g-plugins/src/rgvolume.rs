// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    resolve_tags, AsyncElement, AudioFormat, Caps, CapsConstraint, ConfigureOutcome,
    ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, Tag, TagList,
};

use crate::audiofx::{self, PcmScratch};
use crate::ebur128::power_decibels;
use crate::mathf;
use crate::replaygain::{
    self, is_same_key, tag_number, ALBUM_GAIN, ALBUM_PEAK, DEFAULT_REFERENCE_LEVEL_DB,
    REFERENCE_LEVEL, TRACK_GAIN, TRACK_PEAK,
};
use crate::streamtags::tags_packet;
use crate::tagproperty::TagsProperty;

const GAIN_LIMIT_DB: f64 = 60.0;
const FULL_SCALE_PEAK: f64 = 1.0;

/// # Example
///
/// ```no_run
/// use g2g_plugins::rgvolume::RgVolume;
/// use g2g_plugins::tagproperty::parse_taglist;
///
/// // gst-launch equivalent: rgvolume pre-amp=3 tags="replaygain-track-gain=-6.5"
/// let tags = parse_taglist("REPLAYGAIN_TRACK_GAIN=-6.5 dB").unwrap();
/// let volume = RgVolume::new().with_pre_amp(3.0).with_tags(tags);
/// assert_eq!(volume.gains().target_db, -3.5);
/// ```
#[derive(Debug)]
pub struct RgVolume {
    album_mode: bool,
    pre_amp_db: f64,
    fallback_gain_db: f64,
    headroom_db: f64,
    tags: TagsProperty,
    stream_tags: TagList,
    format: AudioFormat,
    configured: bool,
    scratch: PcmScratch,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgGains {
    // the gain the tags and `pre-amp` ask for
    pub target_db: f64,
    // the gain applied, lower when the target would clip the track's peak
    pub result_db: f64,
}

#[derive(Debug, Clone, Copy)]
struct TaggedGain {
    gain_db: f64,
    peak: f64,
}

fn tagged_gain(tags: &TagList, gain_key: &str, peak_key: &str) -> Option<TaggedGain> {
    let gain_db = tag_number(tags, gain_key)?;
    // tags written against another reference loudness carry it, such as 83 dB
    let reference_offset_db = tag_number(tags, REFERENCE_LEVEL)
        .filter(|reference_db| *reference_db > 0.0)
        .map_or(0.0, |reference_db| {
            DEFAULT_REFERENCE_LEVEL_DB - reference_db
        });
    let gain_db = gain_db + reference_offset_db;
    if gain_db.abs() > GAIN_LIMIT_DB {
        return None;
    }
    let peak = tag_number(tags, peak_key)
        .filter(|peak| *peak > 0.0 && *peak <= FULL_SCALE_PEAK)
        .unwrap_or(FULL_SCALE_PEAK);
    Some(TaggedGain { gain_db, peak })
}

impl Default for RgVolume {
    fn default() -> Self {
        Self::new()
    }
}

impl RgVolume {
    pub fn new() -> Self {
        Self {
            album_mode: true,
            pre_amp_db: 0.0,
            fallback_gain_db: 0.0,
            headroom_db: 0.0,
            tags: TagsProperty::default(),
            stream_tags: TagList::new(),
            format: AudioFormat::PcmS16Le,
            configured: false,
            scratch: PcmScratch::default(),
        }
    }

    pub fn with_album_mode(mut self, album_mode: bool) -> Self {
        self.album_mode = album_mode;
        self
    }

    pub fn with_pre_amp(mut self, pre_amp_db: f64) -> Self {
        self.pre_amp_db = pre_amp_db.clamp(-GAIN_LIMIT_DB, GAIN_LIMIT_DB);
        self
    }

    pub fn with_fallback_gain(mut self, fallback_gain_db: f64) -> Self {
        self.fallback_gain_db = fallback_gain_db.clamp(-GAIN_LIMIT_DB, GAIN_LIMIT_DB);
        self
    }

    pub fn with_headroom(mut self, headroom_db: f64) -> Self {
        self.headroom_db = headroom_db.clamp(0.0, GAIN_LIMIT_DB);
        self
    }

    pub fn with_tags(mut self, tags: TagList) -> Self {
        self.tags.set_list(tags);
        self
    }

    pub fn gains(&self) -> RgGains {
        let tags = match self.tags.tags() {
            set if !set.is_empty() => set,
            _ => &self.stream_tags,
        };
        let track = tagged_gain(tags, TRACK_GAIN, TRACK_PEAK);
        let album = tagged_gain(tags, ALBUM_GAIN, ALBUM_PEAK);
        let chosen = if self.album_mode {
            album.or(track)
        } else {
            track.or(album)
        };
        let TaggedGain { gain_db, peak } = chosen.unwrap_or(TaggedGain {
            gain_db: self.fallback_gain_db,
            peak: FULL_SCALE_PEAK,
        });
        let target_db = gain_db + self.pre_amp_db;
        let highest_unclipped_db = self.headroom_db - power_decibels(peak * peak);
        RgGains {
            target_db,
            result_db: target_db.min(highest_unclipped_db),
        }
    }

    // takes the ReplayGain tags out, as gst does, since a gain applied here must not be applied again downstream
    fn take_replay_gain(&mut self, tags: TagList) -> TagList {
        let (gain, rest): (Vec<Tag>, Vec<Tag>) = tags
            .tags()
            .iter()
            .cloned()
            .partition(replaygain::is_replay_gain_tag);
        // gst reads a reference level from a list that has a gain or a peak next to it
        if gain
            .iter()
            .any(|tag| !is_same_key(&tag.key(), REFERENCE_LEVEL))
        {
            self.stream_tags = resolve_tags(&self.stream_tags, &gain.into_iter().collect());
            return rest.into_iter().collect();
        }
        tags
    }

    fn accept_input(&mut self, caps: &Caps) -> Result<(), G2gError> {
        let (format, _, _) = audiofx::accept_audio(caps, None)?;
        self.format = format;
        self.configured = true;
        Ok(())
    }
}

impl AsyncElement for RgVolume {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        audiofx::accept_audio(upstream_caps, None)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        audiofx::passthrough_constraint(None)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.accept_input(absolute_caps)?;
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
                PipelinePacket::DataFrame(mut frame) => {
                    let result_db = self.gains().result_db;
                    if result_db != 0.0 {
                        let scale = mathf::powf(10.0, result_db / 20.0) as f32;
                        frame = self.scratch.transform_frame(
                            frame,
                            self.format,
                            short_type_name::<Self>(),
                            |samples| samples.iter_mut().for_each(|sample| *sample *= scale),
                        )?;
                    }
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.accept_input(&caps)?;
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                PipelinePacket::Tags { tags, scope } => {
                    if let Some(tags) = tags_packet(self.take_replay_gain(tags), scope) {
                        out.push(tags).await?;
                    }
                }
                // The runner emits the final Eos after process(Eos) returns
                PipelinePacket::Eos => self.stream_tags = TagList::new(),
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        RGVOLUME_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "ReplayGain volume",
            "Filter/Effect/Audio",
            "Applies the gain of a stream's ReplayGain tags",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let gain =
            |value: PropValue| audiofx::double_in_range(value, -GAIN_LIMIT_DB, GAIN_LIMIT_DB);
        match name {
            "album-mode" => self.album_mode = value.as_bool().ok_or(PropError::Type)?,
            "pre-amp" => self.pre_amp_db = gain(value)?,
            "fallback-gain" => self.fallback_gain_db = gain(value)?,
            "headroom" => {
                self.headroom_db = audiofx::double_in_range(value, 0.0, GAIN_LIMIT_DB)?;
            }
            "tags" => self.tags.set(value.as_str().ok_or(PropError::Type)?)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "album-mode" => Some(PropValue::Bool(self.album_mode)),
            "pre-amp" => Some(PropValue::Double(self.pre_amp_db)),
            "fallback-gain" => Some(PropValue::Double(self.fallback_gain_db)),
            "headroom" => Some(PropValue::Double(self.headroom_db)),
            "tags" => self.tags.value(),
            "target-gain" => Some(PropValue::Double(self.gains().target_db)),
            "result-gain" => Some(PropValue::Double(self.gains().result_db)),
            _ => None,
        }
    }
}

static RGVOLUME_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "album-mode",
        PropKind::Bool,
        "apply the album gain when the tags have both, else the track gain",
    )
    .with_default("true"),
    PropertySpec::new(
        "pre-amp",
        PropKind::Double,
        "dB added to the gain of the tags",
    )
    .with_default("0")
    .with_range("-60", "60"),
    PropertySpec::new(
        "fallback-gain",
        PropKind::Double,
        "dB applied to a stream without ReplayGain tags",
    )
    .with_default("0")
    .with_range("-60", "60"),
    PropertySpec::new(
        "headroom",
        PropKind::Double,
        "dB the peak may exceed full scale by, 0 limits the gain so nothing clips",
    )
    .with_default("0")
    .with_range("0", "60"),
    PropertySpec::new(
        "tags",
        PropKind::Str,
        "ReplayGain tags to use instead of the stream's, gst taglist syntax: replaygain-track-gain=-6.5,replaygain-track-peak=0.9",
    ),
    PropertySpec::new(
        "target-gain",
        PropKind::Double,
        "dB the tags and pre-amp ask for",
    )
    .read_only(),
    PropertySpec::new("result-gain", PropKind::Double, "dB applied").read_only(),
];

impl PadTemplates for RgVolume {
    fn pad_templates() -> Vec<PadTemplate> {
        audiofx::pad_templates(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tagproperty::parse_taglist;

    // GStreamer 1.28 rgvolume's target-gain and result-gain for the same tags and properties
    #[test]
    fn gains_match_gst() {
        let volume = RgVolume::new;
        let cases = [
            (
                "",
                volume().with_fallback_gain(-3.0).with_pre_amp(1.0),
                -2.0,
                -2.0,
            ),
            ("", volume().with_fallback_gain(6.0), 6.0, 0.0),
            (
                "",
                volume().with_fallback_gain(6.0).with_headroom(2.0),
                6.0,
                2.0,
            ),
            ("track-gain=6.5", volume(), 6.5, 0.0),
            ("track-gain=6.5,track-peak=0.9", volume(), 6.5, 0.91515),
            (
                "track-gain=6.5,track-peak=0.9",
                volume().with_headroom(3.0),
                6.5,
                3.91515,
            ),
            ("track-gain=6.5,track-peak=0.2", volume(), 6.5, 6.5),
            ("track-gain=-1,track-peak=1.5", volume(), -1.0, -1.0),
            ("track-gain=-6,album-gain=-2", volume(), -2.0, -2.0),
            (
                "track-gain=-6,album-gain=-2",
                volume().with_album_mode(false),
                -6.0,
                -6.0,
            ),
            ("track-gain=-6", volume(), -6.0, -6.0),
            ("album-gain=-2", volume().with_album_mode(false), -2.0, -2.0),
            (
                "track-gain=-6,album-gain=2,track-peak=0.9",
                volume(),
                2.0,
                0.0,
            ),
            ("track-gain=-6,reference-level=83", volume(), 0.0, 0.0),
            ("track-gain=-6,reference-level=92", volume(), -9.0, -9.0),
            ("track-gain=-6,reference-level=0", volume(), -6.0, -6.0),
            (
                "track-gain=-6.5,track-peak=0",
                volume().with_pre_amp(20.0),
                13.5,
                0.0,
            ),
            ("track-gain=-70", volume().with_pre_amp(-60.0), -60.0, -60.0),
            (
                "track-gain=-6.5",
                volume().with_fallback_gain(5.0),
                -6.5,
                -6.5,
            ),
        ];
        const PRINTED_RESOLUTION_DB: f64 = 0.00001;
        for (text, element, target_db, result_db) in cases {
            let tags = if text.is_empty() {
                TagList::new()
            } else {
                let keyed: Vec<_> = text
                    .split(',')
                    .map(|pair| alloc::format!("replaygain-{pair}"))
                    .collect();
                parse_taglist(&keyed.join(",")).unwrap()
            };
            let gains = element.with_tags(tags).gains();
            assert!(
                (gains.target_db - target_db).abs() < PRINTED_RESOLUTION_DB,
                "{text}: {gains:?}"
            );
            assert!(
                (gains.result_db - result_db).abs() < PRINTED_RESOLUTION_DB,
                "{text}: {gains:?}"
            );
        }
    }
}
