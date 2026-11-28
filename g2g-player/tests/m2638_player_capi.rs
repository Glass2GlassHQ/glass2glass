// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::ptr;
use std::time::{Duration, Instant};

use g2g_player::capi::*;

struct PlayerHandle(*mut G2gPlayer);

impl Drop for PlayerHandle {
    fn drop(&mut self) {
        // SAFETY: this test wrapper owns the handle and releases it once.
        unsafe { g2g_player_free(self.0) };
    }
}

impl PlayerHandle {
    fn new() -> Self {
        Self(g2g_player_new())
    }

    fn event(&self, kind: u32) -> G2gPlayerEvent {
        let mut event = MaybeUninit::uninit();
        let deadline = Instant::now() + Duration::from_secs(5);
        while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
            // SAFETY: the player is live and `event` holds writable storage.
            let status = unsafe {
                g2g_player_wait_event(self.0, remaining.as_nanos() as u64, event.as_mut_ptr())
            };
            if status == 0 {
                break;
            }
            assert_eq!(status, 1);
            // SAFETY: a status of 1 means the full event was written.
            let event = unsafe { event.assume_init_read() };
            if event.kind == kind {
                return event;
            }
            assert_ne!(
                (event.kind, event.detail),
                (2, 3),
                "the player failed while waiting for {kind}"
            );
        }
        panic!("the player never posted event {kind}");
    }

    fn property(&self, id: u32) -> G2gPlayerValue {
        let mut value = G2gPlayerValue::default();
        assert_eq!(
            // SAFETY: the player is live and `value` is writable.
            unsafe { g2g_player_get_property(self.0, id, &mut value) },
            0
        );
        value
    }
}

#[test]
fn player_controls_and_events_cross_the_abi() {
    assert_eq!(g2g_player_abi_version(), 1);
    let handle = PlayerHandle::new();
    let options = G2gPlayerLoadOptions {
        start_ns: 0,
        has_start: 0,
        pause: 1,
    };
    assert_eq!(
        // SAFETY: the player is live, the string and options are readable and the error slot is optional.
        unsafe {
            g2g_player_load(
                handle.0,
                1,
                c"videotestsrc num-buffers=3 ! playervideosink".as_ptr(),
                &options,
                ptr::null_mut(),
            )
        },
        0
    );
    handle.event(1);
    assert_eq!(handle.property(1).value, 1);
    // SAFETY: this test owns and serializes the handle.
    assert_eq!(unsafe { g2g_player_observe(handle.0, 1) }, 0);
    let event = handle.event(5);
    assert_eq!(
        (event.detail, event.property.present, event.property.value),
        (1, 1, 1)
    );
    // SAFETY: this test owns and serializes the handle.
    assert_eq!(unsafe { g2g_player_set_paused(handle.0, 0) }, 0);
    let event = handle.event(2);
    assert_eq!(event.detail, 1);
    assert_eq!(handle.property(4).value, 1);
}

#[test]
fn seek_errors_come_back_as_owned_strings() {
    let handle = PlayerHandle::new();
    let mut error = ptr::null_mut();
    // SAFETY: the handle is live and the error slot is writable.
    assert_eq!(unsafe { g2g_player_seek(handle.0, 0, &mut error) }, -2);
    assert!(!error.is_null());
    // SAFETY: the ABI returns an owned NUL-terminated error string on this path.
    assert_eq!(unsafe { CStr::from_ptr(error) }, c"nothing is loaded");
    // SAFETY: `error` came from the ABI and is freed once.
    unsafe { g2g_player_error_free(error) };
}

#[cfg(feature = "openh264")]
#[test]
fn a_paused_uri_can_seek_through_the_abi() {
    use std::ffi::CString;

    let handle = PlayerHandle::new();
    let clip = CString::new(concat!(
        "file://",
        env!("CARGO_MANIFEST_DIR"),
        "/../g2g-plugins/tests/fixtures/h264_64x48_25fps_gop10.mp4"
    ))
    .unwrap();
    let options = G2gPlayerLoadOptions {
        start_ns: 0,
        has_start: 0,
        pause: 1,
    };
    assert_eq!(
        // SAFETY: the handle is live, `clip` and `options` are readable, and the error slot is optional.
        unsafe { g2g_player_load(handle.0, 0, clip.as_ptr(), &options, ptr::null_mut()) },
        0
    );
    handle.event(1);
    let target = 400_000_000;
    assert_eq!(
        // SAFETY: the handle is live and the error slot is optional.
        unsafe { g2g_player_seek(handle.0, target, ptr::null_mut()) },
        0
    );
    handle.event(3);
    handle.event(4);
    let position = handle.property(2);
    assert_eq!((position.present, position.value), (1, target));
    assert_eq!(handle.property(1).value, 1);
}
