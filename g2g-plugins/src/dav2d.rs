// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::fmt;
use core::ptr::NonNull;

use alloc::vec::Vec;

#[allow(
    non_camel_case_types,
    non_upper_case_globals,
    non_snake_case,
    dead_code,
    unreachable_pub
)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/dav2d_ffi.rs"));
}

// CICP codepoint for an unspecified primary, transfer or matrix
const UNSPECIFIED: u8 = 2;

pub(crate) mod pixel {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum YUVRange {
        Limited,
        Full,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Error(i32);

impl Error {
    pub(crate) fn is_again(&self) -> bool {
        // bindgen skips the DAV2D_EOF macro, which spells EOF in three bytes
        const END_OF_STREAM: i32 = -i32::from_le_bytes(*b"EOF\0");
        self.0 == END_OF_STREAM || self.system_error().kind() == std::io::ErrorKind::WouldBlock
    }

    fn system_error(&self) -> std::io::Error {
        std::io::Error::from_raw_os_error(-self.0)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.system_error().fmt(formatter)
    }
}

fn check(status: i32) -> Result<(), Error> {
    if status < 0 {
        Err(Error(status))
    } else {
        Ok(())
    }
}

pub(crate) struct Settings(ffi::Dav2dSettings);

impl Settings {
    pub(crate) fn new() -> Self {
        // SAFETY: the settings are a C struct of integers, pointers and nullable callbacks, all valid as zero.
        let mut settings = unsafe { core::mem::zeroed() };
        // SAFETY: `settings` is writable.
        unsafe { ffi::dav2d_default_settings(&mut settings) };
        Self(settings)
    }

    pub(crate) fn set_all_layers(&mut self, all_layers: bool) {
        self.0.all_layers = i32::from(all_layers);
    }
}

pub(crate) struct Decoder {
    context: NonNull<ffi::Dav2dContext>,
    pending_data: Option<ffi::Dav2dData>,
    display_times: DisplayTimes,
}

// SAFETY: dav2d has no thread-local state for a context, and every call goes through `&mut self`.
unsafe impl Send for Decoder {}

impl Decoder {
    pub(crate) fn with_settings(settings: &Settings) -> Result<Self, Error> {
        let mut context = core::ptr::null_mut();
        // SAFETY: `context` is writable, and dav2d copies the settings.
        check(unsafe { ffi::dav2d_open(&mut context, &settings.0) })?;
        Ok(Self {
            context: NonNull::new(context).expect("dav2d_open returns a context on success"),
            pending_data: None,
            display_times: DisplayTimes::default(),
        })
    }

    pub(crate) fn send_data(
        &mut self,
        unit: Vec<u8>,
        offset: Option<i64>,
        timestamp: Option<i64>,
        duration: Option<i64>,
    ) -> Result<(), Error> {
        // SAFETY: the data is a C struct of integers and pointers, all valid as zero.
        let mut data: ffi::Dav2dData = unsafe { core::mem::zeroed() };
        // SAFETY: `data` is writable.
        let buffer = unsafe { ffi::dav2d_data_create(&mut data, unit.len()) };
        assert!(!buffer.is_null(), "dav2d is out of memory");
        // SAFETY: dav2d allocated `unit.len()` bytes at `buffer`.
        unsafe { core::ptr::copy_nonoverlapping(unit.as_ptr(), buffer, unit.len()) };
        data.m.offset = offset.unwrap_or(data.m.offset);
        data.m.timestamp = timestamp.unwrap_or(data.m.timestamp);
        data.m.duration = duration.unwrap_or(data.m.duration);
        self.send(data)
    }

    pub(crate) fn send_pending_data(&mut self) -> Result<(), Error> {
        match self.pending_data.take() {
            Some(data) => self.send(data),
            None => Ok(()),
        }
    }

    fn send(&mut self, mut data: ffi::Dav2dData) -> Result<(), Error> {
        // SAFETY: the context is open, and dav2d takes the reference in `data` only on success.
        let sent = check(unsafe { ffi::dav2d_send_data(self.context.as_ptr(), &mut data) });
        match sent {
            Err(error) if error.is_again() => self.pending_data = Some(data),
            // SAFETY: `data` still has its reference, which is released once.
            Err(_) => unsafe { ffi::dav2d_data_unref(&mut data) },
            Ok(()) => {}
        }
        sent
    }

    pub(crate) fn signal_end_of_stream(&mut self) {
        // SAFETY: the context is open, and null data is the end of the stream.
        unsafe { ffi::dav2d_send_data(self.context.as_ptr(), core::ptr::null_mut()) };
    }

    pub(crate) fn get_picture(&mut self) -> Result<Picture, Error> {
        // SAFETY: the picture is a C struct of integers and pointers, all valid as zero.
        let mut picture: ffi::Dav2dPicture = unsafe { core::mem::zeroed() };
        // SAFETY: the context is open and `picture` is writable.
        check(unsafe { ffi::dav2d_get_picture(self.context.as_ptr(), &mut picture) })?;
        // SAFETY: dav2d sets the frame header of every picture it outputs.
        let header = unsafe { &*picture.frame_hdr };
        let timestamp = self.display_times.next(CodedPicture {
            display_order: header.frame_offset.into(),
            unit_pts_ns: picture.m.timestamp,
            shown_on_decode: header.show_immediate != 0,
        });
        Ok(Picture { picture, timestamp })
    }

    pub(crate) fn flush(&mut self) {
        // SAFETY: the context is open.
        unsafe { ffi::dav2d_flush(self.context.as_ptr()) };
        self.release_pending_data();
        self.display_times = DisplayTimes::default();
    }

    fn release_pending_data(&mut self) {
        if let Some(mut data) = self.pending_data.take() {
            // SAFETY: `data` has its reference, which is released once.
            unsafe { ffi::dav2d_data_unref(&mut data) };
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.release_pending_data();
        let mut context = self.context.as_ptr();
        // SAFETY: the context came from `dav2d_open` and is closed only here.
        unsafe { ffi::dav2d_close(&mut context) };
    }
}

struct CodedPicture {
    display_order: i64,
    unit_pts_ns: i64,
    shown_on_decode: bool,
}

#[derive(Debug, Clone, Copy)]
struct TimedPicture {
    display_order: i64,
    pts_ns: i64,
}

#[derive(Debug, Default)]
struct DisplayTimes {
    last_timed: Option<TimedPicture>,
    interval_ns: i64,
    last_output_pts_ns: Option<i64>,
}

impl DisplayTimes {
    fn next(&mut self, picture: CodedPicture) -> i64 {
        // SVT-AV2 puts a picture that is shown later in the packet of one shown earlier, with the earlier pts
        let unit_pts_has_passed = self
            .last_output_pts_ns
            .is_some_and(|last| picture.unit_pts_ns <= last);
        let pts_ns = match self.last_timed {
            Some(timed) if unit_pts_has_passed && !picture.shown_on_decode => {
                timed.pts_ns + self.interval_ns * (picture.display_order - timed.display_order)
            }
            _ => self.take_unit_pts(&picture),
        };
        self.last_output_pts_ns = Some(pts_ns);
        pts_ns
    }

    fn take_unit_pts(&mut self, picture: &CodedPicture) -> i64 {
        if let Some(timed) = self.last_timed {
            let pictures = picture.display_order - timed.display_order;
            // a keyframe restarts the display order at zero
            if pictures > 0 {
                self.interval_ns = (picture.unit_pts_ns - timed.pts_ns) / pictures;
            }
        }
        self.last_timed = Some(TimedPicture {
            display_order: picture.display_order,
            pts_ns: picture.unit_pts_ns,
        });
        picture.unit_pts_ns
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixelLayout {
    I400,
    I420,
    I422,
    I444,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanarImageComponent {
    Y,
    U,
    V,
}

pub(crate) struct Picture {
    picture: ffi::Dav2dPicture,
    timestamp: i64,
}

impl Picture {
    pub(crate) fn timestamp(&self) -> Option<i64> {
        Some(self.timestamp)
    }

    pub(crate) fn width(&self) -> u32 {
        self.picture.p.w as u32
    }

    pub(crate) fn height(&self) -> u32 {
        self.picture.p.h as u32
    }

    pub(crate) fn bit_depth(&self) -> usize {
        self.picture.p.bpc as usize
    }

    pub(crate) fn pixel_layout(&self) -> PixelLayout {
        match self.picture.p.layout {
            ffi::DAV2D_PIXEL_LAYOUT_I420 => PixelLayout::I420,
            ffi::DAV2D_PIXEL_LAYOUT_I422 => PixelLayout::I422,
            ffi::DAV2D_PIXEL_LAYOUT_I444 => PixelLayout::I444,
            _ => PixelLayout::I400,
        }
    }

    pub(crate) fn plane_data_geometry(&self, component: PlanarImageComponent) -> (u32, u32) {
        let (stride, rows) = match component {
            PlanarImageComponent::Y => (self.picture.stride[0], self.height()),
            _ if self.pixel_layout() == PixelLayout::I420 => {
                (self.picture.stride[1], self.height().div_ceil(2))
            }
            _ => (self.picture.stride[1], self.height()),
        };
        let stride = u32::try_from(stride).expect("dav2d allocates planes with a positive stride");
        (stride, rows)
    }

    pub(crate) fn plane(&self, component: PlanarImageComponent) -> &[u8] {
        let (stride, rows) = self.plane_data_geometry(component);
        let data = self.picture.data[component as usize];
        // SAFETY: the plane has `rows` rows of `stride` bytes, valid until the picture is released on drop.
        unsafe { core::slice::from_raw_parts(data.cast(), stride as usize * rows as usize) }
    }

    fn content_interpretation(&self) -> Option<&ffi::Dav2dContentInterpretation> {
        // SAFETY: dav2d sets the pointer to null or to a struct the picture has a reference to.
        unsafe { self.picture.ci.as_ref() }
    }

    pub(crate) fn color_primaries(&self) -> u8 {
        self.content_interpretation()
            .map_or(UNSPECIFIED, |content| content.color.pri)
    }

    pub(crate) fn transfer_characteristic(&self) -> u8 {
        self.content_interpretation()
            .map_or(UNSPECIFIED, |content| content.color.trc)
    }

    pub(crate) fn matrix_coefficients(&self) -> u8 {
        self.content_interpretation()
            .map_or(UNSPECIFIED, |content| content.color.mtrx)
    }

    pub(crate) fn color_range(&self) -> pixel::YUVRange {
        match self.content_interpretation() {
            Some(content) if content.color.range != 0 => pixel::YUVRange::Full,
            _ => pixel::YUVRange::Limited,
        }
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: the picture came from `dav2d_get_picture` and is released only here.
        unsafe { ffi::dav2d_picture_unref(&mut self.picture) };
    }
}
