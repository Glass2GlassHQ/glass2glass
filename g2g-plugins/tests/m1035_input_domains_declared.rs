// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M1035: a CPU element that reads its input through `require_system_slice`
//! declares `input_domains() == {System}`, so the allocation cascade turns a GPU
//! producer upstream into a download instead of letting the pipeline fail with
//! `UnsupportedDomain` at the first frame. The domain-transparent elements must
//! keep `DomainSet::ALL`: narrowing the default globally would force a pointless
//! download through every pass-through in the graph.

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{AsyncElement, MultiInputElement};

const SYSTEM_ONLY: DomainSet = DomainSet::only(MemoryDomainKind::System);

#[test]
fn muxer_takes_system_frames() {
    assert_eq!(
        g2g_plugins::tsmuxn::TsMux::new(1).input_domains(),
        SYSTEM_ONLY
    );
}

#[cfg(feature = "std")]
#[test]
fn matroska_muxer_takes_system_frames() {
    assert_eq!(
        g2g_plugins::mkvmuxn::MkvMuxN::new(1).input_domains(),
        SYSTEM_ONLY
    );
}

#[test]
fn demuxer_takes_system_frames() {
    assert_eq!(
        g2g_plugins::tsdemux::TsDemux::new().input_domains(),
        SYSTEM_ONLY
    );
}

#[test]
fn audio_transform_takes_system_frames() {
    let convert = g2g_plugins::audioconvert::AudioConvert::new(g2g_core::AudioFormat::PcmS16Le, 2);
    assert_eq!(convert.input_domains(), SYSTEM_ONLY);
    assert_eq!(
        g2g_plugins::wavenc::WavEnc::new().input_domains(),
        SYSTEM_ONLY
    );
}

#[test]
fn video_transform_takes_system_frames() {
    assert_eq!(
        g2g_plugins::videoscale::VideoScale::new(320, 240).input_domains(),
        SYSTEM_ONLY
    );
}

#[cfg(feature = "std")]
#[test]
fn file_sink_takes_system_frames() {
    assert_eq!(
        g2g_plugins::filesink::FileSink::new("out.bin").input_domains(),
        SYSTEM_ONLY
    );
}

#[cfg(feature = "remote")]
#[test]
fn remote_sink_takes_the_domains_the_wire_encodes() {
    let sink = g2g_plugins::remotesink::RemoteSink::new(([127, 0, 0, 1], 9600).into());
    assert_eq!(sink.input_domains(), g2g_core::wire::ENCODABLE_DOMAINS);
}

#[cfg(feature = "remote-ws")]
#[test]
fn remote_transform_takes_the_domains_the_wire_encodes() {
    let transform = g2g_plugins::remotewstransform::RemoteWsTransform::new("ws://127.0.0.1:9602");
    assert_eq!(transform.input_domains(), g2g_core::wire::ENCODABLE_DOMAINS);
}

/// The guard against an accidental flip of the trait default: a pass-through
/// element imposes no domain requirement, so a GPU frame crosses it untouched.
#[test]
fn passthrough_stays_domain_transparent() {
    assert_eq!(
        g2g_plugins::identity::IdentityTransform::new().input_domains(),
        DomainSet::ALL
    );
}
