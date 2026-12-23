// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

use std::cell::RefCell;

use g2g_core::{
    Caps, FrameTiming, MultiInputElement, PipelinePacket, Rate, RawVideoFormat, St2038Alignment,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::st2038::write_st2038;
use g2g_plugins::st2038combiner::St2038Combiner;
use g2g_plugins::st291::{AncPacket, AncillaryMeta, CAPTION_DID, CEA608_SDID};

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/raw_convert.rs"]
mod raw_convert;
#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use collect_sink::CollectSink;
use registered_elements::raw_video_caps;
use stream_events::fan_in::{check_fan_in, whole, Script};
use stream_events::jobs::block_on;
use stream_events::media::{Carriage, Media, Unit};
use stream_events::run::{run_in_graph, Event, PortEvents, Subject};
use stream_events::scenario::{opening, port_frames, Compare, Scenario, SCENARIOS};

const UNITS: u8 = 9;
const FRAME_NS: u64 = 40_000_000;

fn media(name: &'static str, caps: Caps, content: impl Fn(u8) -> Vec<u8>) -> Media {
    let unit = |index: u8| {
        let pts_ns = u64::from(index) * FRAME_NS;
        Unit {
            bytes: content(index),
            timing: FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: FRAME_NS,
                keyframe: true,
                ..FrameTiming::default()
            },
        }
    };
    Media {
        name,
        carriage: Carriage::Frames,
        fixture: None,
        caps,
        units: (0..UNITS).map(unit).collect(),
        changed: None,
    }
}

fn st2038(line_number: u16) -> Media {
    let caps = Caps::St2038 {
        alignment: St2038Alignment::Packet,
        framerate: Rate::Any,
    };
    media("st2038", caps, |index| {
        let mut packet = AncPacket::from_bytes(CAPTION_DID, CEA608_SDID, &[0x80, index, index]);
        packet.line_number = line_number;
        packet.horizontal_offset = 0;
        write_st2038(&[packet]).expect("a packet that fits its fields")
    })
}

fn check_every_scenario(
    media: &[Media; 2],
    run: impl AsyncFn(&[Caps], Script) -> Result<PortEvents, String>,
) {
    let caps = [media[0].caps.clone(), media[1].caps.clone()];
    let plain = block_on(run(&caps, whole(media))).expect("the plain run");
    assert_eq!(port_frames(&plain).len() % usize::from(UNITS), 0);
    let mut checked = Vec::new();
    let mut failures = Vec::new();
    for scenario in SCENARIOS {
        for leading in [0, 1] {
            let outcome = block_on(check_fan_in(
                scenario,
                leading,
                media,
                &plain,
                false,
                Compare::Everything,
                &run,
            ));
            match outcome {
                Some(Ok(())) => checked.push(scenario),
                Some(Err(error)) => {
                    failures.push(format!("{scenario:?} led by {leading}: {error}"));
                }
                None => {}
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    for scenario in [
        Scenario::FlushingSeek,
        Scenario::SegmentBack,
        Scenario::Gap,
        Scenario::LoweredSegment,
    ] {
        assert!(checked.contains(&scenario), "{scenario:?} was not checked");
    }
}

#[test]
fn st2038ancmux_keeps_to_the_stream_events() {
    let registry = default_registry();
    check_every_scenario(&[st2038(9), st2038(10)], async |caps, script| {
        let muxer = registry
            .make_muxer("st2038ancmux", caps.len())
            .expect("a registered fan-in");
        let mut ports = run_in_graph(Subject::FanIn(muxer), caps, script).await?;
        Ok(ports.remove(0))
    });
}

// a frame with the user data attached to it behind its pixels
fn event_with_ancillary(packet: PipelinePacket) -> Event {
    let ancillary: Vec<u8> = match &packet {
        PipelinePacket::DataFrame(frame) => frame
            .meta
            .get::<AncillaryMeta>()
            .into_iter()
            .flat_map(|meta| {
                meta.packets
                    .iter()
                    .flat_map(|packet| packet.user_data_bytes())
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut event = Event::from(packet);
    if let Event::Frame(frame) = &mut event {
        frame
            .bytes
            .iter_mut()
            .for_each(|bytes| bytes.extend(&ancillary));
    }
    event
}

#[test]
fn st2038combiner_attaches_the_data_of_every_pass() {
    let video_caps = raw_video_caps(RawVideoFormat::Gray8, 2, 2);
    let video = media("video", video_caps, |index| vec![index; 4]);
    let attached = RefCell::new(0);
    check_every_scenario(&[video, st2038(9)], async |caps, script| {
        let mut combiner = St2038Combiner::new();
        for (input, caps) in caps.iter().enumerate() {
            combiner
                .configure_pipeline(input, caps)
                .map_err(|error| format!("{error:?}"))?;
        }
        let mut events = Vec::new();
        for (input, step) in [(0, opening()), (1, opening())].into_iter().chain(script) {
            let mut out = CollectSink::default();
            combiner
                .process(input, step.packet(), &mut out)
                .await
                .map_err(|error| format!("{error:?}"))?;
            events.push(out.packets.into_iter().map(event_with_ancillary).collect());
        }
        *attached.borrow_mut() += port_frames(&events)
            .iter()
            .filter(|frame| frame.bytes.as_ref().is_some_and(|bytes| bytes.len() > 4))
            .count();
        // the runner counts the steps from the first one of the script
        let opened: Vec<Event> = events.drain(..2).flatten().collect();
        events[0].splice(0..0, opened);
        Ok(events)
    });
    assert!(attached.take() > 0, "no frame had ancillary data");
}
