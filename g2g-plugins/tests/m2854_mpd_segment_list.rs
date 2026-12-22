// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

use g2g_plugins::mpd::{
    parse, write_mpd, AdaptationSet, ByteRange, LiveEdge, Mpd, Period, Representation, SegmentList,
    SegmentSource, SegmentUrl, TimelineEntry, TimelineRepeat,
};

const TIMESCALE: u32 = 1000;
const PRESENTATION_TIME_OFFSET: u64 = 1400;

fn byte_ranges(count: u64) -> Vec<SegmentUrl> {
    const LENGTH: u64 = 500;
    (0..count)
        .map(|index| SegmentUrl {
            media: String::from("track.m4s?token=a&part=b"),
            media_range: Some(ByteRange {
                offset: 100 + index * LENGTH,
                length: LENGTH,
            }),
        })
        .collect()
}

fn list(duration: u64, timeline: Vec<TimelineEntry>, segments: Vec<SegmentUrl>) -> SegmentList {
    SegmentList {
        init_url: String::from("track.m4s?token=a&part=b"),
        init_range: Some(ByteRange {
            offset: 0,
            length: 100,
        }),
        init_present: true,
        duration,
        timescale: TIMESCALE,
        presentation_time_offset: PRESENTATION_TIME_OFFSET,
        availability_time_offset: None,
        timeline,
        segments,
    }
}

fn uneven_list() -> SegmentList {
    let timeline = vec![
        TimelineEntry {
            t: Some(PRESENTATION_TIME_OFFSET),
            d: 2020,
            r: TimelineRepeat::Times(0),
        },
        TimelineEntry {
            t: None,
            d: 1996,
            r: TimelineRepeat::Times(1),
        },
    ];
    list(0, timeline, byte_ranges(3))
}

fn mpd(list: SegmentList) -> Mpd {
    Mpd {
        base_url: None,
        duration_secs: 6.0,
        dynamic: false,
        minimum_update_period_secs: None,
        min_buffer_time_secs: Some(2.0),
        availability_start_unix: None,
        publish_time_unix: None,
        time_shift_buffer_depth_secs: None,
        suggested_presentation_delay_secs: None,
        max_segment_duration_secs: None,
        periods: vec![Period {
            id: None,
            start_secs: 0.0,
            duration_secs: Some(6.0),
            base_url: None,
            event_streams: Vec::new(),
            adaptation_sets: vec![AdaptationSet {
                id: Some(1),
                content_type: Some(String::from("video")),
                lang: None,
                segment_alignment: true,
                inband_event_streams: Vec::new(),
                producer_reference_times: Vec::new(),
                resync_points: Vec::new(),
                bitstream_switching: false,
                content_components: Vec::new(),
                content_protections: Vec::new(),
                essential_properties: Vec::new(),
                supplemental_properties: Vec::new(),
                representations: vec![Representation {
                    id: String::from("0"),
                    bandwidth: 1000,
                    width: None,
                    height: None,
                    codecs: None,
                    supplemental_codecs: None,
                    supplemental_profiles: None,
                    mime_type: Some(String::from("video/mp4")),
                    source: SegmentSource::List(list),
                    base_url: None,
                    dependency_ids: Vec::new(),
                    coding_dependency: None,
                }],
            }],
        }],
        utc_timings: Vec::new(),
        service_latency: None,
        playback_rates: None,
    }
}

fn reread(mpd: &Mpd) -> Mpd {
    parse(&write_mpd(mpd).unwrap()).unwrap()
}

fn representation(mpd: &Mpd) -> &Representation {
    &mpd.periods[0].adaptation_sets[0].representations[0]
}

#[test]
fn a_written_segment_list_reads_back_the_same() {
    for list in [
        uneven_list(),
        list(2000, Vec::new(), byte_ranges(3)),
        SegmentList {
            init_url: String::new(),
            init_range: None,
            init_present: false,
            ..list(2000, Vec::new(), byte_ranges(1))
        },
    ] {
        let mpd = mpd(list);
        assert_eq!(reread(&mpd), mpd);
    }
}

#[test]
fn listed_segments_start_at_the_period_start() {
    let times = |list: SegmentList| -> Vec<(u64, u64)> {
        representation(&reread(&mpd(list)))
            .resolved_segments(6.0)
            .iter()
            .map(|segment| (segment.time, segment.duration))
            .collect()
    };
    assert_eq!(
        times(uneven_list()),
        [(0, 2020), (2020, 1996), (4016, 1996)]
    );
    assert_eq!(
        times(list(2000, Vec::new(), byte_ranges(3))),
        [(0, 2000), (2000, 2000), (4000, 2000)]
    );
}

#[test]
fn a_timeline_longer_than_its_list_offers_only_the_listed_segments() {
    let endless = vec![TimelineEntry {
        t: Some(0),
        d: 1,
        r: TimelineRepeat::Times(u64::MAX),
    }];
    let segments = byte_ranges(3);
    let mpd = mpd(list(0, endless, segments.clone()));
    let resolved = representation(&mpd).resolved_segments(6.0);
    assert_eq!(resolved.len(), segments.len());
}

#[test]
fn a_live_timeline_entry_waits_until_it_is_complete() {
    let mpd = mpd(uneven_list());
    let edge = LiveEdge {
        anchor_unix: 1000.0,
        time_shift_secs: None,
        presentation_delay_secs: 0.0,
    };
    let offered = |elapsed: f64| {
        representation(&mpd)
            .live_segments(&edge, edge.anchor_unix + elapsed, None)
            .unwrap()
            .len()
    };
    assert_eq!([offered(2.0), offered(2.1), offered(4.1)], [0, 1, 2]);
}
