// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Versioned C ABI for [`Player`], declared in `include/g2g_player.h`.

use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::{
    EndFile, Event, GlRenderContext, GlTarget, LoadOptions, Media, Player, Property,
    PropertyChange, SoundOutput,
};

const ABI_VERSION: u32 = 1;
const OK: i32 = 0;
const INVALID: i32 = -1;
const FAILED: i32 = -2;

const PAUSE: u32 = 1;
const POSITION: u32 = 2;
const DURATION: u32 = 3;
const EOF_REACHED: u32 = 4;

/// Opaque handle. One thread at a time waits for events.
#[derive(Debug)]
pub struct G2gPlayer {
    player: Player,
    event_text: Mutex<Option<CString>>,
}

// g2g_player.h lets hosts call one player handle from several threads.
const _: () = {
    const fn assert_sync<T: Sync>() {}
    assert_sync::<G2gPlayer>();
};

/// Per-load start position and pause override. `pause` is -1, 0 or 1.
#[repr(C)]
#[derive(Debug)]
pub struct G2gPlayerLoadOptions {
    pub start_ns: u64,
    pub has_start: u32,
    pub pause: i32,
}

/// Scalar property value. A value with `present == 0` is unavailable.
#[repr(C)]
#[derive(Debug, Default)]
pub struct G2gPlayerValue {
    pub value: u64,
    pub present: u32,
    pub reserved: u32,
}

/// One player event. `text` is borrowed until the next poll or player free.
#[repr(C)]
#[derive(Debug)]
pub struct G2gPlayerEvent {
    pub kind: u32,
    pub detail: u32,
    pub property: G2gPlayerValue,
    pub text: *const c_char,
}

/// Target framebuffer owned by the host.
#[repr(C)]
#[derive(Debug)]
pub struct G2gPlayerGlTarget {
    pub framebuffer: u32,
    pub width: u32,
    pub height: u32,
    pub flip_y: u32,
    pub bits_per_channel: u32,
}

/// Resolve a GL function by its NUL-terminated name, valid only for the callback.
pub type G2gPlayerGlGetProc = unsafe extern "C" fn(*mut c_void, *const c_char) -> *const c_void;

#[no_mangle]
pub extern "C" fn g2g_player_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn g2g_player_new() -> *mut G2gPlayer {
    Box::into_raw(Box::new(G2gPlayer {
        player: Player::new(),
        event_text: Mutex::new(None),
    }))
}

/// Stop playback and release the handle. A null handle is a no-op.
///
/// # Safety
/// `player` is null or live and exclusively owned by this call.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_free(player: *mut G2gPlayer) {
    if !player.is_null() {
        // SAFETY: a live, exclusively owned handle comes from `g2g_player_new`.
        drop(unsafe { Box::from_raw(player) });
    }
}

fn cstring(text: &str) -> CString {
    CString::new(text.replace('\0', " ")).expect("interior NULs replaced")
}

// A non-null error slot belongs to the caller and holds an owned string or null.
unsafe fn set_error(out: *mut *mut c_char, message: Option<&str>) {
    // SAFETY: the caller supplies writable storage for the optional error pointer.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = message.map_or(ptr::null_mut(), |text| cstring(text).into_raw());
    }
}

/// Free an owned error string. A null pointer is a no-op.
///
/// # Safety
/// Non-null `error` must come from a player ABI error output and be freed once.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_error_free(error: *mut c_char) {
    if !error.is_null() {
        // SAFETY: the pointer came from the CString allocated by `set_error`.
        drop(unsafe { CString::from_raw(error) });
    }
}

fn load_options(options: Option<&G2gPlayerLoadOptions>) -> Option<LoadOptions> {
    let Some(options) = options else {
        return Some(LoadOptions::default());
    };
    let pause = match options.pause {
        -1 => None,
        0 => Some(false),
        1 => Some(true),
        _ => return None,
    };
    let start = match options.has_start {
        0 => None,
        1 => Some(Duration::from_nanos(options.start_ns)),
        _ => return None,
    };
    Some(LoadOptions { start, pause })
}

/// Load a UTF-8 URI (`kind == 0`) or a launch line (`kind == 1`).
///
/// # Safety
/// `player` is null or a live handle, `source` is null or a C string, and
/// `options` and `error` are null or point to valid readable and writable
/// objects respectively.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_load(
    player: *const G2gPlayer,
    kind: u32,
    source: *const c_char,
    options: *const G2gPlayerLoadOptions,
    error: *mut *mut c_char,
) -> i32 {
    let source = if source.is_null() {
        None
    } else {
        // SAFETY: the non-null input is a readable C string for this call.
        unsafe { CStr::from_ptr(source) }.to_str().ok()
    };
    // SAFETY: the caller provides a live handle and readable options when non-null.
    let args = unsafe {
        player
            .as_ref()
            .zip(source)
            .zip(load_options(options.as_ref()))
    };
    let Some(((player, source), options)) = args else {
        // SAFETY: the optional error pointer is writable.
        unsafe { set_error(error, Some("invalid player, UTF-8 source or load options")) };
        return INVALID;
    };
    let media = match kind {
        0 => Media::Uri(source),
        1 => Media::LaunchLine(source),
        _ => {
            // SAFETY: the optional error pointer is writable.
            unsafe { set_error(error, Some("invalid media kind")) };
            return INVALID;
        }
    };
    let result = player.player.load(media, options);
    // SAFETY: the optional error pointer is writable.
    unsafe { operation_result(error, result) }
}

unsafe fn operation_result(
    out: *mut *mut c_char,
    result: Result<(), impl std::fmt::Display>,
) -> i32 {
    let message = result.err().map(|error| error.to_string());
    // SAFETY: the caller provides an optional writable error slot.
    unsafe { set_error(out, message.as_deref()) };
    if message.is_some() {
        FAILED
    } else {
        OK
    }
}

/// Set the pause state. `paused` is 0 to play or 1 to pause.
///
/// # Safety
/// `player` is null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_set_paused(player: *const G2gPlayer, paused: u32) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some(player) = (unsafe { player.as_ref() }) else {
        return INVALID;
    };
    match paused {
        0 => player.player.play(),
        1 => player.player.pause(),
        _ => return INVALID,
    }
    OK
}

/// Stop the current media and join its playback thread.
///
/// # Safety
/// `player` is null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_stop(player: *const G2gPlayer) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some(player) = (unsafe { player.as_ref() }) else {
        return INVALID;
    };
    player.player.stop();
    OK
}

/// Select the built-in audio route for subsequent loads. `discard` is 0 or 1.
///
/// # Safety
/// `player` is null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_set_discard_audio(
    player: *const G2gPlayer,
    discard: u32,
) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some(player) = (unsafe { player.as_ref() }) else {
        return INVALID;
    };
    let output = match discard {
        0 => SoundOutput::Device,
        1 => SoundOutput::Discard,
        _ => return INVALID,
    };
    player.player.set_sound_output(output);
    OK
}

/// Request a seek to a media position in nanoseconds.
///
/// # Safety
/// `player` is null or a live handle; `error` is null or writable.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_seek(
    player: *const G2gPlayer,
    position_ns: u64,
    error: *mut *mut c_char,
) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some(player) = (unsafe { player.as_ref() }) else {
        // SAFETY: the optional error pointer is writable.
        unsafe { set_error(error, Some("null player handle")) };
        return INVALID;
    };
    // SAFETY: the optional error pointer is writable.
    unsafe { operation_result(error, player.player.seek(Duration::from_nanos(position_ns))) }
}

fn property_kind(code: u32) -> Option<Property> {
    Some(match code {
        PAUSE => Property::Pause,
        POSITION => Property::TimePos,
        DURATION => Property::Duration,
        EOF_REACHED => Property::EofReached,
        _ => return None,
    })
}

fn scalar(change: PropertyChange) -> Option<(u32, G2gPlayerValue)> {
    let ns = |duration: Duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
    let (kind, value) = match change {
        PropertyChange::Pause(paused) => (PAUSE, Some(u64::from(paused))),
        PropertyChange::TimePos(position) => (POSITION, position.map(ns)),
        PropertyChange::Duration(duration) => (DURATION, duration.map(ns)),
        PropertyChange::EofReached(eof) => (EOF_REACHED, Some(u64::from(eof))),
        _ => return None,
    };
    Some((
        kind,
        G2gPlayerValue {
            value: value.unwrap_or_default(),
            present: u32::from(value.is_some()),
            reserved: 0,
        },
    ))
}

/// Read one scalar property.
///
/// # Safety
/// `player` is null or a live handle; `out` is null or writable.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_get_property(
    player: *const G2gPlayer,
    kind: u32,
    out: *mut G2gPlayerValue,
) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some((player, property)) = (unsafe { player.as_ref() }).zip(property_kind(kind)) else {
        return INVALID;
    };
    if out.is_null() {
        return INVALID;
    }
    let (_, value) =
        scalar(player.player.property(property)).expect("the ABI maps only scalar properties");
    // SAFETY: the caller supplies writable storage, which can be uninitialized.
    unsafe { out.write(value) };
    OK
}

/// Enqueue a property's initial value and subsequent changes.
///
/// # Safety
/// `player` is null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_observe(player: *const G2gPlayer, kind: u32) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some((player, property)) = (unsafe { player.as_ref() }).zip(property_kind(kind)) else {
        return INVALID;
    };
    player.player.observe(property);
    OK
}

/// Write the next event, returning 1 when written and 0 after a timeout.
///
/// # Safety
/// `player` is null or a live handle no other thread is waiting on; `out` is
/// null or writable.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_wait_event(
    player: *const G2gPlayer,
    timeout_ns: u64,
    out: *mut G2gPlayerEvent,
) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some(player) = (unsafe { player.as_ref() }) else {
        return INVALID;
    };
    if out.is_null() {
        return INVALID;
    }
    *player.event_text.lock().expect("event text lock") = None;
    let timeout = Duration::from_nanos(timeout_ns);
    let waiting = Instant::now();
    let mut result = G2gPlayerEvent {
        kind: 0,
        detail: 0,
        property: G2gPlayerValue::default(),
        text: ptr::null(),
    };
    result.kind = loop {
        let left = timeout.saturating_sub(waiting.elapsed());
        let Some(event) = player.player.wait_event(left) else {
            return 0;
        };
        break match event {
            Event::FileLoaded => 1,
            Event::EndFile(reason) => {
                result.detail = match reason {
                    EndFile::Eof => 1,
                    EndFile::Stop => 2,
                    EndFile::Error(message) => {
                        let mut event_text = player.event_text.lock().expect("event text lock");
                        result.text = event_text.insert(cstring(&message)).as_ptr();
                        3
                    }
                };
                2
            }
            Event::Seek => 3,
            Event::PlaybackRestart => 4,
            Event::PropertyChange(change) => {
                if let Some((kind, value)) = scalar(change) {
                    result.detail = kind;
                    result.property = value;
                }
                5
            }
            Event::VideoReconfig => 6,
            // version 1 of the ABI has no playlist
            Event::EntryStarted(_) | Event::EntryEnded { .. } => continue,
        };
    };
    // SAFETY: the caller supplies writable storage, which can be uninitialized.
    unsafe { out.write(result) };
    1
}

/// Return 1 when the renderer needs a new draw, or 0 otherwise.
///
/// # Safety
/// `player` is null or a live handle.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_wants_redraw(player: *const G2gPlayer) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    i32::from(unsafe { player.as_ref() }.is_some_and(|player| player.player.wants_redraw()))
}

/// Run on a playback thread whenever a new picture is ready to draw.
pub type G2gPlayerUpdate = unsafe extern "C" fn(*mut c_void);

#[derive(Debug)]
struct UpdateCallback {
    update: G2gPlayerUpdate,
    user: *mut c_void,
}

// SAFETY: g2g_player.h requires the callback and user data to be usable from any thread.
unsafe impl Send for UpdateCallback {}
// SAFETY: as above, the callback may run on several threads.
unsafe impl Sync for UpdateCallback {}

impl UpdateCallback {
    fn call(&self) {
        // SAFETY: the host keeps the callback and user data usable until the player is freed.
        unsafe { (self.update)(self.user) }
    }
}

/// Replace the callback that runs whenever a new picture is ready to draw.
///
/// # Safety
/// `player` is null or a live handle. `update` and `user` stay usable from any
/// thread until the player is freed, and the callback never unwinds.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_set_update_callback(
    player: *const G2gPlayer,
    update: Option<G2gPlayerUpdate>,
    user: *mut c_void,
) -> i32 {
    // SAFETY: the caller keeps the handle live for this call.
    let Some((player, update)) = (unsafe { player.as_ref() }).zip(update) else {
        return INVALID;
    };
    let callback = UpdateCallback { update, user };
    player.player.set_update_callback(move || callback.call());
    OK
}

/// Create a renderer for the host GL context.
///
/// # Safety
/// `player` is null or a live handle. `get_proc` and `user` must
/// remain usable until the renderer is freed. The callback must never unwind.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_gl_new(
    player: *const G2gPlayer,
    get_proc: Option<G2gPlayerGlGetProc>,
    user: *mut c_void,
) -> *mut GlRenderContext {
    // SAFETY: the caller keeps the handle live for this call.
    let Some((player, get_proc)) = (unsafe { player.as_ref() }).zip(get_proc) else {
        return ptr::null_mut();
    };
    let context = GlRenderContext::new(&player.player, move |name| {
        let name = CString::new(name).expect("GL function names contain no NUL");
        // SAFETY: the host keeps the callback and user pointer valid for the renderer.
        unsafe { get_proc(user, name.as_ptr()) }
    });
    Box::into_raw(Box::new(context))
}

/// Draw the last available picture into the host's framebuffer.
///
/// # Safety
/// `context` is null or a live renderer exclusive to this call. `target` is
/// null or readable, `error` is null or writable, and the renderer's original
/// GL context is current with `target.framebuffer` belonging to it.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_gl_render(
    context: *mut GlRenderContext,
    target: *const G2gPlayerGlTarget,
    error: *mut *mut c_char,
) -> i32 {
    // SAFETY: the caller keeps the renderer live and the target readable.
    let args = unsafe { context.as_mut().zip(target.as_ref()) }.filter(|(_, target)| {
        target.width > 0
            && target.height > 0
            && target.width <= i32::MAX as u32
            && target.height <= i32::MAX as u32
            && target.flip_y <= 1
            && (1..64).contains(&target.bits_per_channel)
    });
    let Some((context, target)) = args else {
        // SAFETY: the optional error pointer is writable.
        unsafe { set_error(error, Some("invalid GL renderer or framebuffer target")) };
        return INVALID;
    };
    // SAFETY: the caller holds the renderer's original GL context current.
    let result = unsafe {
        context.render(GlTarget {
            framebuffer: target.framebuffer,
            width: target.width,
            height: target.height,
            flip_y: target.flip_y != 0,
            bits_per_channel: target.bits_per_channel,
        })
    };
    // SAFETY: the optional error pointer is writable.
    unsafe {
        operation_result(
            error,
            result.map_err(|error| format!("GL draw failed: {error:?}")),
        )
    }
}

/// Release the renderer and its GL resources. Null is a no-op.
///
/// # Safety
/// `context` is null or exclusively owned, and the original GL context is current.
#[no_mangle]
pub unsafe extern "C" fn g2g_player_gl_free(context: *mut GlRenderContext) {
    if !context.is_null() {
        // SAFETY: the renderer came from `g2g_player_gl_new` and its GL context is current.
        unsafe { Box::from_raw(context).destroy() };
    }
}
