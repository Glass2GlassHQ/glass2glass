// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared `CVPixelBuffer` helpers for the macOS elements (`VtDecode`,
//! `AvfVideoSrc`, `ScreenCaptureSrc`): tight-NV12 packing out of a bi-planar
//! buffer, and the retained-buffer keep-alive behind the zero-copy `CvPixelBuffer`
//! domain.

use objc2_core_foundation::CFRetained;
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
    CVPixelBufferUnlockBaseAddress,
};

use g2g_core::CvPixelBufferKeepAlive;

use alloc::boxed::Box;
use alloc::vec::Vec;

/// The two NV12 (4:2:0 bi-planar) pixel formats CoreVideo produces:
/// video-range `'420v'` and full-range `'420f'`. We accept either and pack to
/// our NV12 byte layout; the BT.601 / range semantics ride in caps, not here.
pub(crate) const K_CV_PIXEL_FORMAT_420V: u32 = 0x3432_3076; // '420v'
#[cfg_attr(not(feature = "vtdecode"), allow(dead_code))]
pub(crate) const K_CV_PIXEL_FORMAT_420F: u32 = 0x3432_3066; // '420f'

/// Pins a `CVPixelBuffer` for a downstream frame's lifetime (the keep-alive
/// inside `OwnedCvPixelBuffer`); the last drop releases the producer's buffer.
pub(crate) struct CvBufferOwner(pub(crate) CFRetained<CVPixelBuffer>);

impl core::fmt::Debug for CvBufferOwner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "CvBufferOwner({:p})", CFRetained::as_ptr(&self.0))
    }
}

impl CvPixelBufferKeepAlive for CvBufferOwner {}

// SAFETY: CoreFoundation retain/release is thread-safe, and the pixels are
// immutable once the producer (a decoder's output callback, a capture
// delegate) hands the buffer over, so sharing read-only across threads is
// sound. Same contract as `MfDecode`'s sample owner.
unsafe impl Send for CvBufferOwner {}
// SAFETY: see the `Send` justification; the owner exposes no mutation.
unsafe impl Sync for CvBufferOwner {}

/// Copy the locked bi-planar pixel buffer into a tight NV12 byte buffer,
/// stripping per-row padding. `None` when CoreVideo's planes are smaller than
/// a `width` x `height` NV12 frame.
///
/// SAFETY: `pb` is locked for read; plane base addresses / strides are valid for
/// the plane dimensions CoreVideo reports.
pub(crate) unsafe fn pack_nv12(
    pb: &CVPixelBuffer,
    width: usize,
    height: usize,
) -> Option<Box<[u8]>> {
    let nv12 = g2g_core::RawVideoFormat::Nv12;
    let mut out = Vec::with_capacity(crate::pixel::frame_byte_size(
        nv12,
        width as u32,
        height as u32,
    ));
    for plane in 0..2usize {
        let (_, row_bytes, rows) = crate::pixel::tight_plane(nv12, plane, width, height)?;
        let base = CVPixelBufferGetBaseAddressOfPlane(pb, plane) as *const u8;
        if base.is_null() {
            return None;
        }
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, plane);
        if row_bytes > stride || rows > CVPixelBufferGetHeightOfPlane(pb, plane) {
            return None;
        }
        for row in 0..rows {
            // SAFETY: row < the plane height CoreVideo reports, row_bytes <=
            // stride, base valid for the plane; the source slice stays within
            // the locked plane.
            let src = unsafe { core::slice::from_raw_parts(base.add(row * stride), row_bytes) };
            out.extend_from_slice(src);
        }
    }
    Some(out.into_boxed_slice())
}

/// Lock `pb` for read, pack it to tight NV12, and unlock. `None` when the lock
/// or a plane pointer fails.
pub(crate) fn pack_nv12_locked(
    pb: &CVPixelBuffer,
    width: usize,
    height: usize,
) -> Option<Box<[u8]>> {
    // SAFETY: lock for read while the planes are copied out, unlock after.
    let lock = unsafe { CVPixelBufferLockBaseAddress(pb, CVPixelBufferLockFlags::ReadOnly) };
    if lock != 0 {
        return None;
    }
    // SAFETY: locked above.
    let packed = unsafe { pack_nv12(pb, width, height) };
    // SAFETY: paired with the lock above.
    unsafe {
        CVPixelBufferUnlockBaseAddress(pb, CVPixelBufferLockFlags::ReadOnly);
    }
    packed
}
