// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::Arc;

#[cfg(feature = "std")]
use alloc::vec::Vec;

#[cfg(feature = "std")]
use crate::graph::{Graph, NodeId};
#[cfg(feature = "std")]
use crate::runtime::graph_runner::GraphNode;
#[cfg(feature = "std")]
use crate::runtime::GraphNodeRef;

/// The content keys one source fetches, as the source and the elements that
/// decrypt behind it agree on them. The runtime passes it on without reading it.
pub type ContentKeyStore = Arc<dyn core::any::Any + Send + Sync>;

// joins each source's content keys to the demuxers and decryptors after it, unless one of its branches decrypts nothing
#[cfg(feature = "std")]
pub(crate) fn share_content_keys(graph: &mut Graph<GraphNode>) {
    for source in (0..graph.node_count() as u32).map(NodeId) {
        if !matches!(graph.element(source), Some(GraphNodeRef::Source(_))) {
            continue;
        }
        let Some(decryptors) = decryptors_after(graph, source) else {
            continue;
        };
        let Some(GraphNodeRef::Source(element)) = graph.element_mut(source) else {
            continue;
        };
        let Some(store) = element.share_content_keys() else {
            continue;
        };
        for decryptor in decryptors {
            if let Some(slot) = content_key_slot(graph, decryptor) {
                *slot = Some(store.clone());
            }
        }
    }
}

#[cfg(feature = "std")]
fn content_key_slot(
    graph: &mut Graph<GraphNode>,
    node: NodeId,
) -> Option<&mut Option<ContentKeyStore>> {
    match graph.element_mut(node)? {
        GraphNodeRef::Element(element) => element.content_key_slot(),
        GraphNodeRef::Demux(demux) => demux.content_key_slot(),
        _ => None,
    }
}

// the first decryptor on every branch after `source`, `None` when a branch ends without one
#[cfg(feature = "std")]
fn decryptors_after(graph: &mut Graph<GraphNode>, source: NodeId) -> Option<Vec<NodeId>> {
    let mut decryptors = Vec::new();
    let mut visited = Vec::from([source]);
    let mut unchecked = visited.clone();
    while let Some(node) = unchecked.pop() {
        if content_key_slot(graph, node).is_some() {
            decryptors.push(node);
            continue;
        }
        let consumers: Vec<NodeId> = graph
            .edges()
            .iter()
            .filter(|edge| edge.src.node == node)
            .map(|edge| edge.dst.node)
            .collect();
        if consumers.is_empty() {
            return None;
        }
        for consumer in consumers {
            if !visited.contains(&consumer) {
                visited.push(consumer);
                unchecked.push(consumer);
            }
        }
    }
    Some(decryptors)
}
