// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::{PropError, PropKind, PropValue, PropertySpec};
use g2g_plugins::registry::default_registry;

// each of these is 1 once its high bits are cut off
fn wide_ones(kind: PropKind) -> Vec<PropValue> {
    match kind {
        PropKind::Uint => [(1 << 8) + 1, (1 << 16) + 1, (1 << 32) + 1]
            .map(PropValue::Uint)
            .to_vec(),
        PropKind::Int => [(1 << 8) + 1, (1 << 16) + 1, (1 << 32) + 1, 1 - (1 << 32)]
            .map(PropValue::Int)
            .to_vec(),
        _ => Vec::new(),
    }
}

fn wrapped(
    properties: &'static [PropertySpec],
    mut set_and_read: impl FnMut(&str, PropValue) -> Result<Option<PropValue>, PropError>,
) -> Vec<String> {
    let mut wrapped = Vec::new();
    for property in properties {
        for value in wide_ones(property.kind) {
            let read = set_and_read(property.name, value.clone());
            if matches!(read, Ok(Some(PropValue::Uint(1) | PropValue::Int(1)))) {
                wrapped.push(format!("{} {value:?}", property.name));
            }
        }
    }
    wrapped
}

#[test]
fn a_number_too_wide_for_a_property_does_not_wrap() {
    let registry = default_registry();
    let mut failures = Vec::new();
    let mut checked = 0;
    for name in registry.element_names() {
        let found = if let Some(probe) = registry.make_element(name) {
            wrapped(probe.properties(), |property, value| {
                let mut element = registry.make_element(name).unwrap();
                element.set_property(property, value)?;
                Ok(element.get_property(property))
            })
        } else if let Some(probe) = registry.make_source(name) {
            wrapped(probe.properties(), |property, value| {
                let mut source = registry.make_source(name).unwrap();
                source.set_property(property, value)?;
                Ok(source.get_property(property))
            })
        } else {
            continue;
        };
        checked += 1;
        failures.extend(found.into_iter().map(|failure| format!("{name} {failure}")));
    }
    assert!(checked > 0);
    assert!(failures.is_empty(), "{failures:#?}");
}
