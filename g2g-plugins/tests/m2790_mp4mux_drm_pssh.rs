// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::{MultiInputElement, PropValue};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::textencoding::{base64_decode, base64_encode};

use dash_fixture::{aac_caps, audio_access_units, dash_sink, package, read_mpd, work_dir};
use drm_fixture::{
    encrypting_mux, playready_pssh, widevine_pssh, COMMON_SYSTEM_ID, KID_BYTES, PLAYREADY_URN,
    TARGET_DURATION_SECS, WIDEVINE_SYSTEM_ID, WIDEVINE_URN,
};

const OTHER_KID: [u8; 16] = [0x77; 16];
const ACCESS_UNITS: usize = 60;

// a version 1 pssh: version and flags, SystemID, the KID list, then an empty data field
fn version_1_pssh(system_id: [u8; 16], kid: [u8; 16]) -> Vec<u8> {
    let mut payload = vec![1, 0, 0, 0];
    payload.extend_from_slice(&system_id);
    payload.extend_from_slice(&1u32.to_be_bytes());
    payload.extend_from_slice(&kid);
    payload.extend_from_slice(&0u32.to_be_bytes());
    let mut pssh = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    pssh.extend_from_slice(b"pssh");
    pssh.extend_from_slice(&payload);
    pssh
}

#[tokio::test]
async fn vendor_pssh_boxes_reach_the_moov_and_the_mpd_unchanged() {
    let widevine = widevine_pssh();
    let playready = playready_pssh();
    let track = dash_fixture::mux(
        encrypting_mux("cenc", &[widevine.clone(), playready.clone()].concat()),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await;

    let dir = work_dir("m2790", "mpd");
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    package(&mut sink, &[track]).await;
    let mpd = read_mpd(&dir);
    let protections = &mpd.periods[0].adaptation_sets[0].content_protections;
    for (urn, pssh) in [(WIDEVINE_URN, &widevine), (PLAYREADY_URN, &playready)] {
        let protection = protections
            .iter()
            .find(|p| p.scheme_id_uri == urn)
            .unwrap_or_else(|| panic!("no ContentProtection for {urn}"));
        assert_eq!(
            &base64_decode(protection.pssh.as_deref().unwrap()).unwrap(),
            pssh
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encryption_pssh_refuses_bytes_that_are_not_whole_pssh_boxes() {
    let widevine = widevine_pssh();
    let mut mux = Mp4MuxN::new(1);
    let truncated = base64_encode(&widevine[..widevine.len() - 1]);
    assert!(mux
        .set_property("encryption-pssh", PropValue::Str(truncated))
        .is_err());
    let mut not_pssh = widevine.clone();
    not_pssh[4..8].copy_from_slice(b"free");
    assert!(mux
        .set_property("encryption-pssh", PropValue::Str(base64_encode(&not_pssh)))
        .is_err());
    assert!(mux
        .set_property("encryption-pssh", PropValue::Str("not base64".into()))
        .is_err());
}

#[test]
fn mp4mux_refuses_pssh_boxes_that_contradict_its_key() {
    assert!(
        encrypting_mux("cenc", &version_1_pssh(WIDEVINE_SYSTEM_ID, KID_BYTES))
            .configure_pipeline(0, &aac_caps())
            .is_ok()
    );
    for pssh in [
        version_1_pssh(WIDEVINE_SYSTEM_ID, OTHER_KID),
        version_1_pssh(COMMON_SYSTEM_ID, KID_BYTES),
    ] {
        assert!(encrypting_mux("cenc", &pssh)
            .configure_pipeline(0, &aac_caps())
            .is_err());
    }
}
