// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::str::FromStr;
use std::sync::Mutex;

use g2g_core::log::LogSource;
use g2g_core::runtime::join_all;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_debug, g2g_warn, G2gError, PropError, PropKind, PropValue, PropertySpec, RunningProperties,
};

use crate::dashsrc::{fetch_segment, load_rep, representation_base, seg_url};
use crate::fetch::{is_origin_failure, FetchRetry};
use crate::fmp4::{moof_samples, FragmentStarts, TrackHeader};
use crate::hls::select_by_bandwidth;
use crate::mp4box::{be32, boxes, find_box};
use crate::mp4tileset::absent_track_fragment;
use crate::mpd::{
    AdaptationSet, ByteRange, LiveEdge, Period, Representation, ResolvedSegment,
    SPATIAL_RELATIONSHIP_SCHEME,
};

// in the coordinates of the MPD's SRD descriptors, luma samples for an H.265 tile set
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibleRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl VisibleRegion {
    fn overlaps(&self, other: &VisibleRegion) -> bool {
        let overlap = |start: u32, length: u32, other_start: u32, other_length: u32| {
            u64::from(start) < u64::from(other_start) + u64::from(other_length)
                && u64::from(other_start) < u64::from(start) + u64::from(length)
        };
        overlap(self.x, self.width, other.x, other.width)
            && overlap(self.y, self.height, other.y, other.height)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidVisibleRegion;

impl FromStr for VisibleRegion {
    type Err = InvalidVisibleRegion;

    fn from_str(text: &str) -> Result<Self, InvalidVisibleRegion> {
        let numbers: Vec<u32> = text
            .split(',')
            .map(|number| number.trim().parse().map_err(|_| InvalidVisibleRegion))
            .collect::<Result<_, _>>()?;
        match numbers[..] {
            [x, y, width, height] if width > 0 && height > 0 => Ok(Self {
                x,
                y,
                width,
                height,
            }),
            _ => Err(InvalidVisibleRegion),
        }
    }
}

impl core::fmt::Display for VisibleRegion {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{},{},{},{}", self.x, self.y, self.width, self.height)
    }
}

// every clone sets the region of the same DashSrc, while it plays too
#[derive(Debug, Clone, Default)]
pub struct VisibleRegionController {
    // None shows the whole picture
    region: Arc<Mutex<Option<VisibleRegion>>>,
}

impl VisibleRegionController {
    pub(crate) const PROPERTY: PropertySpec = PropertySpec::new(
        "visible-region",
        PropKind::Str,
        "x,y,width,height of the picture area to play from an H.265 tile set, in luma samples: the tiles outside it are fetched at their lowest quality, or come out grey if they have only one or under skip-hidden-tiles (empty = no tile is hidden)",
    )
    .with_default("");

    pub fn show(&self, region: Option<VisibleRegion>) {
        *self.region.lock().expect("visible region lock poisoned") = region;
    }

    pub fn visible_region(&self) -> Option<VisibleRegion> {
        *self.region.lock().expect("visible region lock poisoned")
    }
}

impl RunningProperties for VisibleRegionController {
    fn set_property(&self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name != Self::PROPERTY.name {
            return Err(PropError::Unknown);
        }
        let region = value.as_str().ok_or(PropError::Type)?;
        self.show(match region.trim() {
            "" => None,
            region => Some(region.parse().map_err(|_| PropError::Value)?),
        });
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (name == Self::PROPERTY.name).then(|| {
            PropValue::Str(
                self.visible_region()
                    .map(|region| region.to_string())
                    .unwrap_or_default(),
            )
        })
    }
}

// source_id, object_x, object_y, object_width, object_height of ISO/IEC 23009-1 Annex H
fn spatial_region(set: &AdaptationSet) -> Option<VisibleRegion> {
    let descriptor = set
        .supplemental_properties
        .iter()
        .chain(&set.essential_properties)
        .find(|property| property.scheme_id_uri == SPATIAL_RELATIONSHIP_SCHEME)?;
    let (_, rectangle) = descriptor.value.as_deref()?.split_once(',')?;
    let fields: Vec<&str> = rectangle.split(',').take(4).collect();
    fields.join(",").parse().ok()
}

// what a DashSrc shows of a tile set
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileView {
    // None hides no tile
    pub visible: Option<VisibleRegion>,
    pub skip_hidden: bool,
    pub mode: TileMode,
}

// GPAC's `dashin` tile_mode: which visible tiles get the bandwidth first
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TileMode {
    #[default]
    None,
    Rows,
    ReversedRows,
    MiddleRows,
    Columns,
    ReversedColumns,
    MiddleColumns,
    Center,
    Edges,
}

const TILE_MODES: [(TileMode, &str); 9] = [
    (TileMode::None, "none"),
    (TileMode::Rows, "rows"),
    (TileMode::ReversedRows, "rrows"),
    (TileMode::MiddleRows, "mrows"),
    (TileMode::Columns, "cols"),
    (TileMode::ReversedColumns, "rcols"),
    (TileMode::MiddleColumns, "mcols"),
    (TileMode::Center, "center"),
    (TileMode::Edges, "edges"),
];

impl TileMode {
    pub(crate) const PROPERTY: PropertySpec = PropertySpec::new(
        "tile-mode",
        PropKind::Str,
        "which tiles of an H.265 tile set get the bandwidth first: the top (rows), bottom (rrows) or middle (mrows) row, the left (cols), right (rcols) or middle (mcols) column, the center, the edges, or none in particular. With no bandwidth limit, each row or column further away plays one quality lower",
    )
    .with_enum_values("none | rows | rrows | mrows | cols | rcols | mcols | center | edges")
    .with_default("none");

    pub(crate) fn from_nick(nick: &str) -> Option<Self> {
        TILE_MODES
            .iter()
            .find(|(_, name)| *name == nick)
            .map(|(mode, _)| *mode)
    }

    pub(crate) fn nick(self) -> &'static str {
        TILE_MODES
            .iter()
            .find(|(mode, _)| *mode == self)
            .map(|(_, name)| *name)
            .expect("every mode has a nick")
    }

    // 0 gets the bandwidth first, as does a tile without SRD
    fn ranks(self, ladders: &[QualityLadder<'_>]) -> Vec<usize> {
        let sorted = |position: fn(&VisibleRegion) -> u32| {
            let mut positions: Vec<u32> = ladders
                .iter()
                .filter_map(|ladder| ladder.region.as_ref().map(position))
                .collect();
            positions.sort_unstable();
            positions.dedup();
            positions
        };
        let (row_starts, column_starts) = (sorted(|region| region.y), sorted(|region| region.x));
        let (rows, columns) = (row_starts.len(), column_starts.len());
        ladders
            .iter()
            .map(|ladder| {
                let Some(region) = ladder.region else {
                    return 0;
                };
                let row = row_starts.partition_point(|&start| start < region.y);
                let column = column_starts.partition_point(|&start| start < region.x);
                let from_middle_row = row.abs_diff(rows / 2);
                let from_middle_column = column.abs_diff(columns / 2);
                match self {
                    Self::None => 0,
                    Self::Rows => row,
                    Self::ReversedRows => rows - 1 - row,
                    Self::MiddleRows => from_middle_row,
                    Self::Columns => column,
                    Self::ReversedColumns => columns - 1 - column,
                    Self::MiddleColumns => from_middle_column,
                    Self::Center => from_middle_row.max(from_middle_column),
                    Self::Edges => row
                        .min(rows - 1 - row)
                        .min(column)
                        .min(columns - 1 - column),
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
struct Tile<'a> {
    representation: &'a Representation,
    // fetched while the tile is hidden, None for a tile with one quality
    lowest_quality: Option<&'a Representation>,
    // None in an MPD without SRD, which leaves the tile always visible
    region: Option<VisibleRegion>,
}

impl<'a> Tile<'a> {
    // None for a tile left out
    fn fetched(&self, view: TileView) -> Option<&'a Representation> {
        let is_hidden = match (&self.region, view.visible) {
            (Some(region), Some(visible)) => !region.overlaps(&visible),
            _ => false,
        };
        match is_hidden {
            true => self.lowest_quality.filter(|_| !view.skip_hidden),
            false => Some(self.representation),
        }
    }
}

// what a Period plays: one Representation, with one Representation per tile when it is an H.265 tile base
#[derive(Debug, Clone)]
pub(crate) struct Selection<'a> {
    pub representation: &'a Representation,
    tiles: Vec<Tile<'a>>,
}

impl<'a> Selection<'a> {
    // a tile set costs its base and the tiles it fetches
    pub(crate) fn of(
        period: &'a Period,
        set: &'a AdaptationSet,
        max_bandwidth: Option<u64>,
        view: TileView,
    ) -> Option<Self> {
        let selected = set.select(max_bandwidth)?;
        let tile_sets: Vec<Self> = set
            .representations
            .iter()
            .filter_map(|base| {
                let ladders = quality_ladders(period, base);
                (!ladders.is_empty()).then(|| tile_set_within(base, &ladders, max_bandwidth, view))
            })
            .collect();
        if tile_sets.is_empty() {
            return Some(Self {
                representation: selected,
                tiles: Vec::new(),
            });
        }
        select_by_bandwidth(
            &tile_sets,
            |tile_set| tile_set.bandwidth(view),
            max_bandwidth,
        )
        .cloned()
    }

    fn bandwidth(&self, view: TileView) -> u64 {
        self.tiles
            .iter()
            .filter_map(|tile| tile.fetched(view))
            .map(|representation| representation.bandwidth)
            .fold(self.representation.bandwidth, u64::saturating_add)
    }

    pub(crate) fn id(&self) -> SelectionId {
        let tiles = self.tiles.iter().map(|tile| tile.representation);
        SelectionId(
            core::iter::once(self.representation)
                .chain(tiles)
                .map(|representation| representation.id.clone())
                .collect(),
        )
    }

    pub(crate) fn tile_playback(
        self,
        period_base: &str,
        span_secs: f64,
        live: Option<LiveEdge>,
        loaded_unix: f64,
    ) -> Option<TilePlayback<'a>> {
        (!self.tiles.is_empty()).then(|| TilePlayback {
            tiles: self
                .tiles
                .into_iter()
                .map(|tile| PlayedTile {
                    tile,
                    qualities: Vec::new(),
                })
                .collect(),
            period_base: String::from(period_base),
            span_secs,
            live,
            loaded_unix,
        })
    }
}

// the ids of the base and the tiles, kept while an MPD reload replaces the Representations
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SelectionId(Vec<String>);

impl SelectionId {
    pub(crate) fn plays(&self, set: &AdaptationSet) -> bool {
        set.representations
            .iter()
            .any(|representation| self.0.contains(&representation.id))
    }
}

// one tile of the picture and its Representations, lowest bandwidth first
#[derive(Debug)]
struct QualityLadder<'a> {
    region: Option<VisibleRegion>,
    qualities: Vec<&'a Representation>,
}

impl<'a> QualityLadder<'a> {
    fn tile(&self, step: usize) -> Tile<'a> {
        Tile {
            representation: self.qualities[step],
            lowest_quality: (self.qualities.len() > 1).then(|| self.qualities[0]),
            region: self.region,
        }
    }

    fn highest_step(&self) -> usize {
        self.qualities.len() - 1
    }
}

fn quality_ladders<'a>(period: &'a Period, base: &'a Representation) -> Vec<QualityLadder<'a>> {
    let mut ladders = Vec::new();
    for set in &period.adaptation_sets {
        let mut qualities: Vec<&Representation> = set
            .representations
            .iter()
            .filter(|representation| is_tile_of(representation, base))
            .collect();
        if !qualities.is_empty() {
            qualities.sort_by_key(|representation| representation.bandwidth);
            ladders.push(QualityLadder {
                region: spatial_region(set),
                qualities,
            });
        }
    }
    ladders
}

// The tiles of the best rank go up their ladders together as far as `max_bandwidth` allows, then the next rank's.
fn tile_set_within<'a>(
    base: &'a Representation,
    ladders: &[QualityLadder<'a>],
    max_bandwidth: Option<u64>,
    view: TileView,
) -> Selection<'a> {
    let ranks = view.mode.ranks(ladders);
    let selection = |steps: &[usize]| Selection {
        representation: base,
        tiles: ladders
            .iter()
            .zip(steps)
            .map(|(ladder, &step)| ladder.tile(step))
            .collect(),
    };
    let Some(max_bandwidth) = max_bandwidth else {
        let steps: Vec<usize> = ladders
            .iter()
            .zip(&ranks)
            .map(|(ladder, &rank)| ladder.highest_step().saturating_sub(rank))
            .collect();
        return selection(&steps);
    };
    let mut steps = alloc::vec![0; ladders.len()];
    for rank in 0..=ranks.iter().copied().max().unwrap_or(0) {
        loop {
            let raised: Vec<usize> = ladders
                .iter()
                .zip(steps.iter().zip(&ranks))
                .map(|(ladder, (&step, &tile_rank))| {
                    let raise = usize::from(tile_rank == rank);
                    (step + raise).min(ladder.highest_step())
                })
                .collect();
            if raised == steps || selection(&raised).bandwidth(view) > max_bandwidth {
                break;
            }
            steps = raised;
        }
    }
    selection(&steps)
}

fn is_tile_of(representation: &Representation, base: &Representation) -> bool {
    let is_tile = representation
        .codecs
        .as_deref()
        .is_some_and(|codecs| codecs.starts_with("hvt1"));
    is_tile && representation.dependency_ids.contains(&base.id)
}

#[derive(Debug)]
struct TimedSegments<'a> {
    representation: &'a Representation,
    base_url: String,
    segments: Vec<ResolvedSegment>,
    timescale: u32,
}

impl TimedSegments<'_> {
    // the segment starting with the base's, since the tracks of a tile set are cut at the same pictures
    fn starting_at(&self, start_ns: u64) -> Option<&ResolvedSegment> {
        let distance = |segment: &ResolvedSegment| {
            ticks_to_ns(segment.time, self.timescale).abs_diff(start_ns)
        };
        self.segments
            .iter()
            .min_by_key(|segment| distance(segment))
            .filter(|segment| distance(segment) < ticks_to_ns(segment.duration, self.timescale) / 2)
    }
}

#[derive(Debug)]
struct PlayedTile<'a> {
    tile: Tile<'a>,
    // each resolved the first time it is fetched
    qualities: Vec<TimedSegments<'a>>,
}

#[derive(Debug)]
pub(crate) struct TilePlayback<'a> {
    tiles: Vec<PlayedTile<'a>>,
    period_base: String,
    span_secs: f64,
    live: Option<LiveEdge>,
    loaded_unix: f64,
}

#[derive(Debug)]
pub(crate) struct BaseSegment {
    pub url: String,
    pub byte_range: Option<ByteRange>,
    // in the Period
    pub start_ns: u64,
}

impl TilePlayback<'_> {
    // the base's segment, then each fetched tile's
    pub(crate) async fn fetch(
        &mut self,
        source: &impl LogSource,
        client: &reqwest::Client,
        base: BaseSegment,
        view: TileView,
        retry: FetchRetry,
    ) -> Result<Vec<u8>, G2gError> {
        let mut requests = Vec::from([(base.url, base.byte_range)]);
        for played in &mut self.tiles {
            let Some(representation) = played.tile.fetched(view) else {
                continue;
            };
            let resolved = played
                .qualities
                .iter()
                .position(|quality| core::ptr::eq(quality.representation, representation));
            if resolved.is_none() {
                let base_url = representation_base(&self.period_base, representation);
                let (segments, timescale, _) = load_rep(
                    client,
                    &base_url,
                    representation,
                    self.span_secs,
                    self.live.as_ref(),
                    self.loaded_unix,
                )
                .await?;
                played.qualities.push(TimedSegments {
                    representation,
                    base_url,
                    segments,
                    timescale,
                });
            }
            let quality = &played.qualities[resolved.unwrap_or(played.qualities.len() - 1)];
            match quality.starting_at(base.start_ns) {
                Some(segment) => {
                    let url = seg_url(&quality.base_url, &segment.url);
                    g2g_debug!(source, "tile segment {url}");
                    requests.push((url, segment.byte_range));
                }
                None => g2g_warn!(
                    source,
                    "tile {} has no segment at {} ns",
                    representation.id,
                    base.start_ns
                ),
            }
        }
        if requests.len() == 1 {
            g2g_warn!(source, "no tile is fetched, so there is no picture");
        }
        let downloads = requests
            .iter()
            .map(
                |(url, range)| -> core::pin::Pin<Box<dyn Future<Output = _> + '_>> {
                    Box::pin(fetch_segment(client, url, *range, retry))
                },
            )
            .collect();
        let mut segments = Vec::new();
        for (index, download) in join_all(downloads).await.into_iter().enumerate() {
            match download {
                Ok(bytes) => segments.extend(bytes),
                Err(error) if index > 0 && self.live.is_some() && is_origin_failure(&error) => {
                    g2g_warn!(
                        source,
                        "{} failed with {error:?}, its tile is missing",
                        requests[index].0
                    );
                }
                Err(error) => return Err(error),
            }
        }
        Ok(segments)
    }
}

#[derive(Debug, Clone, Copy)]
struct BaseSpan {
    earliest_pts_ns: u64,
    start_ns: u64,
    end_ns: u64,
}

fn base_span(segments: &[u8], base: &TrackHeader) -> Option<BaseSpan> {
    let samples = moof_samples(segments, 0, &mut FragmentStarts::default(), |track_id| {
        (track_id == Some(base.track_id)).then_some((base.timescale, None, base.trex_defaults))
    })
    .ok()?;
    samples
        .iter()
        .map(|sample| BaseSpan {
            earliest_pts_ns: sample.timing.pts_ns,
            start_ns: sample.timing.dts_ns,
            end_ns: sample
                .timing
                .dts_ns
                .saturating_add(sample.timing.duration_ns),
        })
        .reduce(|span, sample| BaseSpan {
            earliest_pts_ns: span.earliest_pts_ns.min(sample.earliest_pts_ns),
            start_ns: span.start_ns.min(sample.start_ns),
            end_ns: span.end_ns.max(sample.end_ns),
        })
}

fn fragment_track_ids(segments: &[u8]) -> Vec<u32> {
    boxes(segments)
        .filter(|(kind, _)| *kind == b"moof")
        .flat_map(|(_, moof)| boxes(moof).filter(|(kind, _)| *kind == b"traf"))
        .filter_map(|(_, traf)| be32(find_box(traf, b"tfhd")?, 4).ok())
        .collect()
}

// a tile track with no fragment gets one that states so, for the demuxer not to wait for it, and returns the base's first pts
pub(crate) fn state_absent_tiles(segments: &mut Vec<u8>, tracks: &[TrackHeader]) -> Option<u64> {
    let base_id = tracks.iter().find_map(|track| track.tile_base)?;
    let base = tracks.iter().find(|track| track.track_id == base_id)?;
    let span = base_span(segments, base)?;
    let present = fragment_track_ids(segments);
    for tile in tracks {
        if tile.tile_base == Some(base_id) && !present.contains(&tile.track_id) {
            segments.extend(absent_track_fragment(tile, span.start_ns..span.end_ns));
        }
    }
    Some(span.earliest_pts_ns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_is_four_numbers_with_an_area() {
        let region = VisibleRegion {
            x: 192,
            y: 0,
            width: 128,
            height: 64,
        };
        assert_eq!("192, 0, 128, 64".parse(), Ok(region));
        assert_eq!(region.to_string().parse(), Ok(region));
        for invalid in ["", "1,2,3", "0,0,0,64", "0,0,64,-1", "1,2,3,4,5"] {
            assert_eq!(
                invalid.parse::<VisibleRegion>(),
                Err(InvalidVisibleRegion),
                "{invalid}"
            );
        }
    }

    #[test]
    fn hidden_tiles_leave_their_bandwidth_to_the_visible_one() {
        // GPAC's layout of two encodes: one tile base, and both qualities of a tile in one AdaptationSet
        let tile_set = |number: u32, x: u32| {
            alloc::format!(
                r#"<AdaptationSet mimeType="video/mp4">
                <SupplementalProperty schemeIdUri="urn:mpeg:dash:srd:2014" value="1,{x},0,64,64"/>
                <SegmentTemplate media="$RepresentationID$_$Number$.m4s" duration="1"/>
                <Representation id="high{number}" codecs="hvt1" bandwidth="400" dependencyId="base"/>
                <Representation id="low{number}" codecs="hvt1" bandwidth="100" dependencyId="base"/>
                </AdaptationSet>"#
            )
        };
        let mpd = crate::mpd::parse(&alloc::format!(
            r#"<MPD type="static" mediaPresentationDuration="PT2S"><Period>
            <AdaptationSet mimeType="video/mp4">
            <SegmentTemplate media="base_$Number$.m4s" duration="1"/>
            <Representation id="base" codecs="hvc2" bandwidth="10"/></AdaptationSet>
            {}{}</Period></MPD>"#,
            tile_set(0, 0),
            tile_set(1, 64)
        ))
        .unwrap();
        let played = |max_bandwidth, visible, skip_hidden| {
            let view = TileView {
                visible,
                skip_hidden,
                mode: TileMode::None,
            };
            let period = &mpd.periods[0];
            let base = period.adaptation_set(None, "").unwrap();
            let SelectionId(ids) = Selection::of(period, base, max_bandwidth, view)
                .unwrap()
                .id();
            ids
        };
        let left_tile = Some("0,0,64,64".parse().unwrap());
        let (low, high) = (["base", "low0", "low1"], ["base", "high0", "high1"]);
        assert_eq!(played(None, None, false), high);
        assert_eq!(played(Some(510), None, false), low);
        assert_eq!(played(Some(510), left_tile, false), high);
        assert_eq!(played(Some(509), left_tile, false), low);
        assert_eq!(played(Some(509), left_tile, true), high);
    }

    #[test]
    fn the_first_ranks_take_the_bandwidth() {
        const COLUMNS: u32 = 3;
        const TILES: usize = 9;
        // two qualities a tile, 100 and 400
        let tile_sets: String = (0..TILES as u32)
            .map(|tile| {
                let (x, y) = (tile % COLUMNS * 64, tile / COLUMNS * 64);
                alloc::format!(
                    r#"<AdaptationSet mimeType="video/mp4">
                    <SupplementalProperty schemeIdUri="urn:mpeg:dash:srd:2014" value="1,{x},{y},64,64"/>
                    <SegmentTemplate media="$RepresentationID$_$Number$.m4s" duration="1"/>
                    <Representation id="high" codecs="hvt1" bandwidth="400" dependencyId="base"/>
                    <Representation id="low" codecs="hvt1" bandwidth="100" dependencyId="base"/>
                    </AdaptationSet>"#
                )
            })
            .collect();
        let mpd = crate::mpd::parse(&alloc::format!(
            r#"<MPD type="static" mediaPresentationDuration="PT2S"><Period>
            <AdaptationSet mimeType="video/mp4">
            <SegmentTemplate media="base_$Number$.m4s" duration="1"/>
            <Representation id="base" codecs="hvc2" bandwidth="100"/></AdaptationSet>
            {tile_sets}</Period></MPD>"#
        ))
        .unwrap();
        // the tiles at the high quality, a digit a tile in raster order
        let high = |mode, max_bandwidth| -> String {
            let view = TileView {
                visible: None,
                skip_hidden: false,
                mode: TileMode::from_nick(mode).unwrap(),
            };
            let period = &mpd.periods[0];
            let base = period.adaptation_set(None, "").unwrap();
            let SelectionId(ids) = Selection::of(period, base, max_bandwidth, view)
                .unwrap()
                .id();
            ids[1..]
                .iter()
                .map(|id| if id == "high" { '1' } else { '0' })
                .collect()
        };
        // room above the lowest qualities for this many higher ones
        let room_for = |tiles: u64| Some(100 + 100 * TILES as u64 + 300 * tiles);
        assert_eq!(high("none", room_for(8)), "000000000");
        assert_eq!(high("none", room_for(9)), "111111111");
        assert_eq!(high("rows", room_for(3)), "111000000");
        assert_eq!(high("rows", room_for(6)), "111111000");
        assert_eq!(high("rrows", room_for(3)), "000000111");
        assert_eq!(high("mrows", room_for(3)), "000111000");
        assert_eq!(high("cols", room_for(3)), "100100100");
        assert_eq!(high("rcols", room_for(3)), "001001001");
        assert_eq!(high("mcols", room_for(3)), "010010010");
        assert_eq!(high("center", room_for(1)), "000010000");
        assert_eq!(high("edges", room_for(8)), "111101111");
        assert_eq!(high("center", None), "000010000");
        assert_eq!(high("none", None), "111111111");
    }

    #[test]
    fn every_outer_tile_of_an_even_grid_is_an_edge() {
        let ladders: Vec<QualityLadder> = (0..16)
            .map(|tile| QualityLadder {
                region: Some(VisibleRegion {
                    x: tile % 4 * 64,
                    y: tile / 4 * 64,
                    width: 64,
                    height: 64,
                }),
                qualities: Vec::new(),
            })
            .collect();
        assert_eq!(
            TileMode::Edges.ranks(&ladders),
            [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn regions_sharing_only_an_edge_do_not_overlap() {
        let left: VisibleRegion = "0,0,192,128".parse().unwrap();
        let right: VisibleRegion = "192,0,128,128".parse().unwrap();
        assert!(!left.overlaps(&right));
        assert!(right.overlaps(&"191,100,2,100".parse().unwrap()));
    }
}
