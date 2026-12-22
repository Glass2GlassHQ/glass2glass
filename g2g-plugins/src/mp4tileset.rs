// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;
use alloc::vec::Vec;

#[cfg(feature = "dash")]
use g2g_core::time::ns_to_ticks;
use g2g_core::time::ticks_to_ns;
use g2g_core::{G2gError, VideoCodec};

use crate::annexb::au_is_keyframe;
use crate::fmp4::{tfdt_base_decode_time, tfhd_defaults, Sample, TrackHeader, TrackKind};
use crate::h265tilejoin::H265TileJoiner;
use crate::h265tilesplit::DroppedTiles;
use crate::mp4box::{be32, boxes, find_box};
#[cfg(feature = "dash")]
use crate::mp4box::{full_box, mp4_box};

// GPAC's tileagg gives up on a tile after ten seconds
const MAX_TILE_WAIT_NS: u64 = 10_000_000_000;

#[derive(Debug)]
struct TileTrack {
    track_id: u32,
    samples: VecDeque<Sample>,
    // decode time up to which the track's samples have arrived or are known to be missing
    delivered_until_ns: u64,
}

#[derive(Debug)]
struct TileSet {
    base_track_id: u32,
    base_samples: VecDeque<Sample>,
    tiles: Vec<TileTrack>,
    joiner: H265TileJoiner,
    dropped_tiles: DroppedTiles,
}

impl TileSet {
    fn next_picture_is_complete(&self) -> bool {
        let (Some(oldest), Some(newest)) = (self.base_samples.front(), self.base_samples.back())
        else {
            return false;
        };
        newest.dts_ns.saturating_sub(oldest.dts_ns) > MAX_TILE_WAIT_NS
            || self
                .tiles
                .iter()
                .all(|tile| tile.delivered_until_ns > oldest.dts_ns)
    }

    // None when no tile of the picture is left
    fn join_next(&mut self, requested_drop: &DroppedTiles) -> Result<Option<Sample>, G2gError> {
        let mut picture = self
            .base_samples
            .pop_front()
            .expect("a complete picture has a base sample");
        let mut tile_samples = Vec::with_capacity(self.tiles.len());
        for tile in &mut self.tiles {
            while tile
                .samples
                .front()
                .is_some_and(|sample| sample.dts_ns < picture.dts_ns)
            {
                tile.samples.pop_front();
            }
            tile_samples.extend(
                tile.samples
                    .pop_front_if(|sample| sample.dts_ns == picture.dts_ns),
            );
        }
        picture.keyframe |= tile_samples
            .iter()
            .any(|sample| au_is_keyframe(VideoCodec::H265, &sample.annexb));
        // a tile added back between keyframes refers to grey pictures
        if picture.keyframe {
            self.dropped_tiles = requested_drop.clone();
        }
        let joined = self.joiner.join(
            &picture.annexb,
            tile_samples.iter().map(|sample| sample.annexb.as_slice()),
            &self.dropped_tiles.0,
        )?;
        Ok(joined.map(|annexb| {
            picture.annexb = annexb;
            picture
        }))
    }
}

// a track fragment that states it has no samples up to a decode time
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AbsentSamples {
    pub track_id: u32,
    pub until_ticks: u64,
}

// the H.265 tile sets of a file, whose tile samples wait here for their picture's other tiles
#[derive(Debug, Default)]
pub(crate) struct TileSets {
    sets: Vec<TileSet>,
    pub requested_drop: DroppedTiles,
}

impl TileSets {
    pub(crate) fn read_tracks(&mut self, tracks: &[TrackHeader]) -> Result<(), G2gError> {
        self.sets.clear();
        for base in tracks {
            let tiles: Vec<TileTrack> = tracks
                .iter()
                .filter(|track| track.tile_base == Some(base.track_id))
                .map(|track| TileTrack {
                    track_id: track.track_id,
                    samples: VecDeque::new(),
                    delivered_until_ns: 0,
                })
                .collect();
            let TrackKind::Video {
                codec: VideoCodec::H265,
                param_sets,
                ..
            } = &base.kind
            else {
                continue;
            };
            if !tiles.is_empty() {
                self.sets.push(TileSet {
                    base_track_id: base.track_id,
                    base_samples: VecDeque::new(),
                    tiles,
                    joiner: H265TileJoiner::new(param_sets)?,
                    dropped_tiles: self.requested_drop.clone(),
                });
            }
        }
        Ok(())
    }

    // the samples of other tracks come back as they are, a tile base's with its tiles once they are all in
    pub(crate) fn join(
        &mut self,
        samples: Vec<(u32, Sample)>,
    ) -> Result<Vec<(u32, Sample)>, G2gError> {
        if self.sets.is_empty() {
            return Ok(samples);
        }
        let mut joined = Vec::with_capacity(samples.len());
        for (track_id, sample) in samples {
            if let Some(sample) = self.hold(track_id, sample) {
                joined.push((track_id, sample));
            }
            self.take_complete(&mut joined)?;
        }
        Ok(joined)
    }

    pub(crate) fn join_without(
        &mut self,
        absent: &[AbsentSamples],
        tracks: &[TrackHeader],
    ) -> Result<Vec<(u32, Sample)>, G2gError> {
        for absent in absent {
            let timescale = tracks
                .iter()
                .find(|track| track.track_id == absent.track_id)
                .map(|track| track.timescale);
            let tile = self
                .sets
                .iter_mut()
                .flat_map(|set| &mut set.tiles)
                .find(|tile| tile.track_id == absent.track_id);
            if let (Some(tile), Some(timescale)) = (tile, timescale) {
                let until_ns = ticks_to_ns(absent.until_ticks, timescale);
                tile.delivered_until_ns = tile.delivered_until_ns.max(until_ns);
            }
        }
        let mut joined = Vec::new();
        self.take_complete(&mut joined)?;
        Ok(joined)
    }

    // no more samples arrive, so the pictures still held go out with the tiles they have
    pub(crate) fn finish(&mut self) -> Result<Vec<(u32, Sample)>, G2gError> {
        for tile in self.sets.iter_mut().flat_map(|set| &mut set.tiles) {
            tile.delivered_until_ns = u64::MAX;
        }
        let mut joined = Vec::new();
        self.take_complete(&mut joined)?;
        self.discard();
        Ok(joined)
    }

    pub(crate) fn discard(&mut self) {
        for set in &mut self.sets {
            set.base_samples.clear();
            for tile in &mut set.tiles {
                tile.samples.clear();
                tile.delivered_until_ns = 0;
            }
        }
    }

    // gives back a sample outside every tile set
    fn hold(&mut self, track_id: u32, sample: Sample) -> Option<Sample> {
        for set in &mut self.sets {
            if set.base_track_id == track_id {
                set.base_samples.push_back(sample);
                return None;
            }
            let Some(tile) = set.tiles.iter_mut().find(|tile| tile.track_id == track_id) else {
                continue;
            };
            let end_ns = sample
                .dts_ns
                .saturating_add(sample.duration_ns)
                .max(sample.dts_ns.saturating_add(1));
            tile.delivered_until_ns = tile.delivered_until_ns.max(end_ns);
            let oldest_kept_ns = sample.dts_ns.saturating_sub(MAX_TILE_WAIT_NS);
            tile.samples.push_back(sample);
            while tile
                .samples
                .front()
                .is_some_and(|oldest| oldest.dts_ns < oldest_kept_ns)
            {
                tile.samples.pop_front();
            }
            return None;
        }
        Some(sample)
    }

    fn take_complete(&mut self, joined: &mut Vec<(u32, Sample)>) -> Result<(), G2gError> {
        for set in &mut self.sets {
            while set.next_picture_is_complete() {
                if let Some(picture) = set.join_next(&self.requested_drop)? {
                    joined.push((set.base_track_id, picture));
                }
            }
        }
        Ok(())
    }
}

// ISO/IEC 14496-12 8.8.7: the fragment covers its default sample duration and holds no sample
const DURATION_IS_EMPTY: u32 = 0x01_0000;

#[cfg(feature = "dash")]
pub(crate) fn absent_track_fragment(
    track: &TrackHeader,
    decode_span_ns: core::ops::Range<u64>,
) -> Vec<u8> {
    const DEFAULT_SAMPLE_DURATION_PRESENT: u32 = 0x08;
    let start = ns_to_ticks(decode_span_ns.start, track.timescale);
    let end = ns_to_ticks(decode_span_ns.end, track.timescale);
    let duration = u32::try_from(end.saturating_sub(start)).unwrap_or(u32::MAX);
    let tfhd = [track.track_id.to_be_bytes(), duration.to_be_bytes()].concat();
    let traf = [
        full_box(
            b"tfhd",
            0,
            DURATION_IS_EMPTY | DEFAULT_SAMPLE_DURATION_PRESENT,
            &tfhd,
        ),
        full_box(b"tfdt", 1, 0, &start.to_be_bytes()),
    ]
    .concat();
    let mfhd = full_box(b"mfhd", 0, 0, &0u32.to_be_bytes());
    mp4_box(b"moof", &[mfhd, mp4_box(b"traf", &traf)].concat())
}

// None for a moof with samples in any of its track fragments
pub(crate) fn absent_samples(moof: &[u8]) -> Option<Vec<AbsentSamples>> {
    let absent: Vec<AbsentSamples> = boxes(moof)
        .filter(|(kind, _)| *kind == b"traf")
        .map(|(_, traf)| {
            let tfhd = find_box(traf, b"tfhd")?;
            if be32(tfhd, 0).ok()? & DURATION_IS_EMPTY == 0 || find_box(traf, b"trun").is_some() {
                return None;
            }
            let start = tfdt_base_decode_time(traf).ok()??;
            let duration = tfhd_defaults(tfhd).ok()?.duration;
            Some(AbsentSamples {
                track_id: be32(tfhd, 4).ok()?,
                until_ticks: start.saturating_add(u64::from(duration)),
            })
        })
        .collect::<Option<_>>()?;
    (!absent.is_empty()).then_some(absent)
}
