// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "remote-ws", feature = "webtransport"))]

use g2g_core::{AsyncElement, PropError, PropValue};
use g2g_plugins::remotewssink::RemoteWsSink;
use g2g_plugins::remotewstransform::RemoteWsTransform;
use g2g_plugins::remotewttransform::RemoteWtTransform;

#[test]
fn transforms_refuse_settings_only_their_sinks_apply() {
    let mut websocket = RemoteWsTransform::new("ws://127.0.0.1:9602");
    let mut webtransport = RemoteWtTransform::new("https://127.0.0.1:9603");

    assert_eq!(
        websocket.set_property("listen", PropValue::Bool(true)),
        Err(PropError::Unknown)
    );
    assert_eq!(
        websocket.set_property("certificate", PropValue::Str("cert.pem".into())),
        Err(PropError::Unknown)
    );
    assert_eq!(
        webtransport.set_property("video-mode", PropValue::Str("datagrams".into())),
        Err(PropError::Unknown)
    );
    assert_eq!(
        websocket.set_property("location", PropValue::Str("ws://127.0.0.1:9604".into())),
        Ok(())
    );
}

#[test]
fn a_sink_still_takes_every_property_it_lists() {
    let mut sink = RemoteWsSink::new("ws://127.0.0.1:9601");

    for (name, value) in [
        ("listen", PropValue::Bool(true)),
        ("certificate", PropValue::Str("cert.pem".into())),
        ("private-key", PropValue::Str("key.pem".into())),
        ("server-certificate-hashes", PropValue::Str(String::new())),
        ("reconnect-attempts", PropValue::Uint(2)),
    ] {
        assert_eq!(sink.set_property(name, value), Ok(()), "{name}");
    }
}
