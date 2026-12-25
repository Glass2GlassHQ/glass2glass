// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::atomic::AtomicI64;
use std::sync::Arc;
use std::time::Duration;

use g2g_core::graph::{Graph, NodeId};
use g2g_core::runtime::{GraphMutator, GraphNode, GraphNodeRef};
use g2g_core::{AsyncElement, Caps, ChannelLayout, ElementMetadata, PropValue};
use g2g_plugins::level::Level;
use g2g_plugins::scaletempo::ScaleTempo;
use g2g_plugins::volume::Volume;

use crate::audio_delay::AudioDelay;
use crate::caps_probe::CapsProbe;
use crate::run_reports::RunReports;
use crate::AudioParams;

pub(crate) const LEVEL_METER: &str = "playerlevelmeter";
const PLAYER_VOLUME: &str = "playervolume";
const PLAYER_SUBTITLES: &str = "playersubtitles";
const SUBTITLE_DELAY_PROPERTY: &str = "subtitle-ts-offset";
const AUDIO_PARAMS_PROBE: &str = "playeraudioparams";
const AUDIO_SINK_CLASSIFICATION: &str = "Sink/Audio";
const AUDIO_CONVERTER_CLASSIFICATION: &str = "Filter/Converter/Audio";

#[derive(Debug, Clone, PartialEq)]
pub struct AudioLevels {
    pub peak_db: Vec<f64>,
    pub rms_db: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Controls {
    pub(crate) level_window: Option<Duration>,
    // linear gain, 1.0 leaves the samples unchanged
    pub(crate) volume: f64,
    pub(crate) mute: bool,
    pub(crate) subtitle_delay_ns: i64,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            level_window: None,
            volume: 1.0,
            mute: false,
            subtitle_delay_ns: 0,
        }
    }
}

fn classification(graph: &Graph<GraphNode>, node: NodeId) -> Option<&'static str> {
    match graph.element(node)? {
        GraphNodeRef::Element(element) => Some(element.metadata().classification),
        _ => None,
    }
}

fn edge_into(graph: &Graph<GraphNode>, node: NodeId) -> Option<usize> {
    graph.edges().iter().position(|edge| edge.dst.node == node)
}

fn interval_ns(window: Duration) -> u64 {
    u64::try_from(window.as_nanos()).unwrap_or(u64::MAX)
}

pub(crate) fn audio_params_of(caps: &Caps) -> Option<AudioParams> {
    let Caps::Audio {
        channels,
        sample_rate,
        channel_layout,
        ..
    } = caps
    else {
        return None;
    };
    Some(AudioParams {
        sample_rate: *sample_rate,
        channel_count: *channels,
        channel_layout: channel_layout
            .or_default_for(*channels)
            .unwrap_or(ChannelLayout::UNSPECIFIED),
    })
}

fn audio_params_probe(reports: &Arc<RunReports>) -> CapsProbe {
    let reports = reports.clone();
    CapsProbe::new(
        ElementMetadata::new(
            "Player audio params probe",
            "Filter/Audio",
            "Reports the decoded audio format to the g2g-player run",
            "Aaron Boxer <boxerab@protonmail.com>",
        ),
        move |caps, _| {
            if let Some(params) = audio_params_of(caps) {
                let caps = caps.clone();
                reports.send(move |shared| {
                    shared.set_audio_params(Some(params));
                    shared.note_playing_caps(&caps);
                });
            }
        },
    )
}

pub(crate) fn insert_audio_controls(
    graph: &mut Graph<GraphNode>,
    controls: Controls,
    delay_ns: Arc<AtomicI64>,
    reports: &Arc<RunReports>,
) -> bool {
    let Some(sink) = (0..graph.node_count() as u32)
        .map(NodeId)
        .find(|&node| classification(graph, node) == Some(AUDIO_SINK_CLASSIFICATION))
    else {
        return false;
    };
    let mut into = edge_into(graph, sink).expect("parse_launch links every sink");
    // playbin converts to the sink's channel count, and the meter reads the decoded channels
    loop {
        let producer = graph.edges()[into].src.node;
        if classification(graph, producer) != Some(AUDIO_CONVERTER_CLASSIFICATION) {
            break;
        }
        match edge_into(graph, producer) {
            Some(edge) => into = edge,
            None => break,
        }
    }
    // insert_on_edge puts each new element in front of the one inserted before it
    graph.insert_on_edge(into, GraphNodeRef::element(AudioDelay::new(delay_ns)));
    let volume = Volume::new()
        .with_volume(controls.volume)
        .with_mute(controls.mute);
    let volume = graph.insert_on_edge(into, GraphNodeRef::element(volume));
    graph.set_node_name(volume, PLAYER_VOLUME.to_string());
    graph.insert_on_edge(into, GraphNodeRef::element(ScaleTempo::new()));
    let window = controls.level_window;
    let mut level = Level::new();
    level
        .set_property("post-messages", PropValue::Bool(window.is_some()))
        .expect("level takes post-messages");
    if let Some(window) = window {
        level
            .set_property("interval", PropValue::Uint(interval_ns(window)))
            .expect("level takes a non-zero interval");
    }
    let meter = graph.insert_on_edge(into, GraphNodeRef::element(level));
    graph.set_node_name(meter, LEVEL_METER.to_string());
    let into_meter = edge_into(graph, meter).expect("the meter was inserted on an edge");
    let probe = graph.insert_on_edge(
        into_meter,
        GraphNodeRef::element(audio_params_probe(reports)),
    );
    graph.set_node_name(probe, AUDIO_PARAMS_PROBE.to_string());
    true
}

pub(crate) fn delay_embedded_subtitles(graph: &mut Graph<GraphNode>, controls: Controls) -> bool {
    let overlay = (0..graph.node_count() as u32).map(NodeId).find(|&node| {
        let Some(GraphNodeRef::Muxer(muxer)) = graph.element(node) else {
            return false;
        };
        let mut properties = muxer.properties().iter();
        properties.any(|property| property.name == SUBTITLE_DELAY_PROPERTY)
    });
    let Some(node) = overlay else {
        return false;
    };
    let Some(GraphNodeRef::Muxer(overlay)) = graph.element_mut(node) else {
        unreachable!("found as a muxer above");
    };
    overlay
        .set_property(
            SUBTITLE_DELAY_PROPERTY,
            PropValue::Int(controls.subtitle_delay_ns),
        )
        .expect("the property is an Int");
    graph.set_node_name(node, PLAYER_SUBTITLES.to_string());
    true
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ControlledNodes {
    pub(crate) sound: bool,
    pub(crate) subtitles: bool,
}

pub(crate) async fn apply_controls(
    mutator: &GraphMutator<'_>,
    nodes: ControlledNodes,
    applied: Controls,
    wanted: Controls,
) -> Controls {
    let target = g2g_core::log::Target::category("g2g-player");
    let mut settings = Vec::new();
    if nodes.sound && wanted.level_window != applied.level_window {
        let window = wanted.level_window;
        settings.push((
            LEVEL_METER,
            "post-messages",
            PropValue::Bool(window.is_some()),
        ));
        settings.extend(window.map(|window| {
            (
                LEVEL_METER,
                "interval",
                PropValue::Uint(interval_ns(window)),
            )
        }));
    }
    if nodes.sound && wanted.volume != applied.volume {
        settings.push((PLAYER_VOLUME, "volume", PropValue::Double(wanted.volume)));
    }
    if nodes.sound && wanted.mute != applied.mute {
        settings.push((PLAYER_VOLUME, "mute", PropValue::Bool(wanted.mute)));
    }
    if nodes.subtitles && wanted.subtitle_delay_ns != applied.subtitle_delay_ns {
        settings.push((
            PLAYER_SUBTITLES,
            SUBTITLE_DELAY_PROPERTY,
            PropValue::Int(wanted.subtitle_delay_ns),
        ));
    }
    for (element, name, value) in settings {
        if let Err(error) = mutator.set_property(element, name, value).await {
            g2g_core::g2g_error!(target, "cannot set {element}'s {name}: {error:?}");
        }
    }
    wanted
}
