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

use g2g_core::frame::FrameTiming;
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::textencoding::base64_decode;

use dash_fixture::{aac_caps, audio_access_units, dash_sink, read_mpd, work_dir};
use drm_fixture::{
    encrypting_mux, playready_pssh, widevine_pssh, PLAYREADY_URN, TARGET_DURATION_SECS,
    WIDEVINE_URN,
};
use hls_mux_fixture::{bytestream, frame, NullSink};

const WIDEVINE_LICENSE_URL: &str = "https://widevine.example/proxy?id=1&tenant=2";
const PLAYREADY_LICENSE_URL: &str = "https://playready.example/AcquireLicense";
const PLAYREADY_VALUE: &str = "MSPR 2.0";
const DASHIF_LAURL_ELEMENT: &str = "<dashif:Laurl>";
// the PlayReady pssh v0 header: size, type, version and flags, SystemID, DataSize
const PSSH_V0_HEADER_LEN: usize = 32;
const ACCESS_UNITS: usize = 60;

async fn drm_track(pssh: &[u8]) -> Vec<(Vec<u8>, FrameTiming)> {
    dash_fixture::mux(
        encrypting_mux("cenc", pssh),
        &aac_caps(),
        &audio_access_units(ACCESS_UNITS),
    )
    .await
}

#[tokio::test]
async fn each_system_descriptor_names_its_license_server() {
    let playready = playready_pssh();
    let track = drm_track(&[widevine_pssh(), playready.clone()].concat()).await;
    let dir = work_dir("m2791", "laurl");
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    for (name, url) in [
        ("widevine-license-url", WIDEVINE_LICENSE_URL),
        ("playready-license-url", PLAYREADY_LICENSE_URL),
    ] {
        sink.set_property(name, PropValue::Str(url.into())).unwrap();
    }
    dash_fixture::package(&mut sink, &[track]).await;

    let mpd = read_mpd(&dir);
    let protections = &mpd.periods[0].adaptation_sets[0].content_protections;
    let system = |urn: &str| protections.iter().find(|p| p.scheme_id_uri == urn).unwrap();
    let widevine = system(WIDEVINE_URN);
    assert_eq!(widevine.license_url.as_deref(), Some(WIDEVINE_LICENSE_URL));
    assert_eq!(widevine.playready_object, None);
    let playready_descriptor = system(PLAYREADY_URN);
    assert_eq!(
        playready_descriptor.license_url.as_deref(),
        Some(PLAYREADY_LICENSE_URL)
    );
    assert_eq!(playready_descriptor.value.as_deref(), Some(PLAYREADY_VALUE));
    let object = base64_decode(playready_descriptor.playready_object.as_deref().unwrap()).unwrap();
    assert_eq!(object, playready[PSSH_V0_HEADER_LEN..]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn no_license_url_writes_no_laurl() {
    let track = drm_track(&widevine_pssh()).await;
    let dir = work_dir("m2791", "no-laurl");
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    dash_fixture::package(&mut sink, &[track]).await;
    let text = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
    assert!(!text.contains(DASHIF_LAURL_ELEMENT), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_license_url_for_a_system_the_track_lacks_fails_the_track() {
    let track = drm_track(&widevine_pssh()).await;
    let dir = work_dir("m2791", "missing-system");
    let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
    sink.set_property(
        "playready-license-url",
        PropValue::Str(PLAYREADY_LICENSE_URL.into()),
    )
    .unwrap();
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut refused = false;
    for (bytes, timing) in track {
        if sink
            .process(0, frame(bytes, timing), &mut NullSink)
            .await
            .is_err()
        {
            refused = true;
            break;
        }
    }
    assert!(refused);
    let _ = std::fs::remove_dir_all(&dir);
}
