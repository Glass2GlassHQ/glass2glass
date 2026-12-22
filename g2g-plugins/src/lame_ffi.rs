// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// The C API of libmp3lame, declared from the `lame.h` of LAME 4.1. LAME 3.100 declares these functions alike.

use alloc::vec::Vec;
use core::ffi::{c_float, c_int, c_short, c_uchar, c_void};
use core::ptr::NonNull;

use g2g_core::{G2gError, HardwareError};

#[cfg(target_os = "linux")]
pub(crate) const LIBMP3LAME: &str = "libmp3lame.so.0";
#[cfg(target_os = "linux")]
const LIBMP3LAME_ALTERNATIVE: &str = "libmp3lame.so";
#[cfg(target_os = "macos")]
pub(crate) const LIBMP3LAME: &str = "libmp3lame.0.dylib";
// dlopen searches /usr/local/lib and not the Homebrew prefix of Apple silicon
#[cfg(target_os = "macos")]
const LIBMP3LAME_ALTERNATIVE: &str = "/opt/homebrew/lib/libmp3lame.0.dylib";
#[cfg(windows)]
pub(crate) const LIBMP3LAME: &str = "libmp3lame.dll";
// the name in MSYS2 and MinGW builds
#[cfg(windows)]
const LIBMP3LAME_ALTERNATIVE: &str = "libmp3lame-0.dll";

type Handle = *mut c_void;

crate::shared_library::shared_library! {
    struct LibMp3Lame = LIBMP3LAME, LIBMP3LAME_ALTERNATIVE;
    when missing return unreachable!("LameEncoder::new loads libmp3lame before any other call");
    fn lame_init = "lame_init"() -> Handle;
    fn lame_close = "lame_close"(encoder: Handle) -> c_int;
    fn lame_set_in_samplerate = "lame_set_in_samplerate"(encoder: Handle, rate: c_int) -> c_int;
    fn lame_set_out_samplerate = "lame_set_out_samplerate"(encoder: Handle, rate: c_int) -> c_int;
    fn lame_set_num_channels = "lame_set_num_channels"(encoder: Handle, channels: c_int) -> c_int;
    fn lame_set_write_vbr_tag = "lame_set_bWriteVbrTag"(encoder: Handle, enabled: c_int) -> c_int;
    fn lame_set_mode = "lame_set_mode"(encoder: Handle, mode: c_int) -> c_int;
    fn lame_set_quality = "lame_set_quality"(encoder: Handle, quality: c_int) -> c_int;
    fn lame_set_brate = "lame_set_brate"(encoder: Handle, kbps: c_int) -> c_int;
    fn lame_set_vbr = "lame_set_VBR"(encoder: Handle, mode: c_int) -> c_int;
    fn lame_set_vbr_quality = "lame_set_VBR_quality"(encoder: Handle, quality: c_float) -> c_int;
    fn lame_set_vbr_mean_bitrate_kbps = "lame_set_VBR_mean_bitrate_kbps"(encoder: Handle, kbps: c_int) -> c_int;
    fn lame_init_params = "lame_init_params"(encoder: Handle) -> c_int;
    fn lame_get_encoder_delay = "lame_get_encoder_delay"(encoder: *const c_void) -> c_int;
    fn lame_encode_buffer = "lame_encode_buffer"(
        encoder: Handle,
        left: *const c_short,
        right: *const c_short,
        samples: c_int,
        output: *mut c_uchar,
        output_size: c_int,
    ) -> c_int;
    fn lame_encode_buffer_interleaved = "lame_encode_buffer_interleaved"(
        encoder: Handle,
        pcm: *mut c_short,
        samples: c_int,
        output: *mut c_uchar,
        output_size: c_int,
    ) -> c_int;
    fn lame_encode_flush = "lame_encode_flush"(
        encoder: Handle,
        output: *mut c_uchar,
        output_size: c_int,
    ) -> c_int;
}

pub(crate) fn is_installed() -> bool {
    LibMp3Lame::get().is_some()
}

// vbr_mode in lame.h
const VBR_OFF: c_int = 0;
const VBR_ABR: c_int = 3;
const VBR_DEFAULT: c_int = 4;
// MPEG_mode in lame.h
const MODE_MONO: c_int = 3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RateControl {
    Quality(f32),
    ConstantKbps(u32),
    AverageKbps(u32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LameSettings {
    pub(crate) sample_rate: u32,
    pub(crate) channels: u8,
    pub(crate) mono: bool,
    pub(crate) rate_control: RateControl,
    // LAME's own speed and quality scale, `None` for its default
    pub(crate) algorithm_quality: Option<i32>,
}

#[derive(Debug)]
pub(crate) struct LameEncoder {
    handle: NonNull<c_void>,
    channels: usize,
}

// SAFETY: a LAME encoder has no thread affinity and is only reached through its owner.
unsafe impl Send for LameEncoder {}

fn check(status: c_int) -> Result<(), G2gError> {
    if status < 0 {
        return Err(G2gError::Hardware(HardwareError::Other));
    }
    Ok(())
}

impl LameEncoder {
    pub(crate) fn new(settings: &LameSettings) -> Result<Self, G2gError> {
        if !is_installed() {
            return Err(G2gError::Hardware(HardwareError::LibraryNotFound(
                LIBMP3LAME,
            )));
        }
        // SAFETY: lame_init takes no arguments and returns null when it fails.
        let handle =
            NonNull::new(unsafe { lame_init() }).ok_or(G2gError::Hardware(HardwareError::Other))?;
        let encoder = Self {
            handle,
            channels: usize::from(settings.channels),
        };
        encoder.apply(settings)?;
        Ok(encoder)
    }

    fn apply(&self, settings: &LameSettings) -> Result<(), G2gError> {
        let encoder = self.handle.as_ptr();
        let rate = settings.sample_rate as c_int;
        // SAFETY: `encoder` came from lame_init, its parameters are not initialised yet, and the setters take plain numbers.
        unsafe {
            check(lame_set_in_samplerate(encoder, rate))?;
            // LAME resamples low bitrates to a lower rate when none is set
            check(lame_set_out_samplerate(encoder, rate))?;
            check(lame_set_num_channels(encoder, self.channels as c_int))?;
            check(lame_set_write_vbr_tag(encoder, 0))?;
            match settings.rate_control {
                RateControl::Quality(quality) => {
                    check(lame_set_vbr(encoder, VBR_DEFAULT))?;
                    check(lame_set_vbr_quality(encoder, quality))?;
                }
                RateControl::ConstantKbps(kbps) => {
                    check(lame_set_vbr(encoder, VBR_OFF))?;
                    check(lame_set_brate(encoder, kbps as c_int))?;
                }
                RateControl::AverageKbps(kbps) => {
                    check(lame_set_vbr(encoder, VBR_ABR))?;
                    check(lame_set_vbr_mean_bitrate_kbps(encoder, kbps as c_int))?;
                }
            }
            if let Some(quality) = settings.algorithm_quality {
                check(lame_set_quality(encoder, quality))?;
            }
            if settings.mono {
                check(lame_set_mode(encoder, MODE_MONO))?;
            }
            check(lame_init_params(encoder))
        }
    }

    pub(crate) fn delay_samples(&self) -> u32 {
        // SAFETY: `handle` is a live encoder with its parameters initialised.
        let delay = unsafe { lame_get_encoder_delay(self.handle.as_ptr()) };
        delay.max(0) as u32
    }

    // the MP3 bytes that are ready after `pcm`, which can end inside a frame
    pub(crate) fn encode(&mut self, pcm: &[i16]) -> Result<Vec<u8>, G2gError> {
        const SAMPLES_PER_CALL: usize = 8192;
        let mut mp3 = Vec::new();
        for block in pcm.chunks(SAMPLES_PER_CALL * self.channels) {
            let samples = block.len() / self.channels;
            // the worst case lame.h gives, 1.25 bytes a sample and 7200 more
            let mut output = alloc::vec![0u8; samples * 5 / 4 + FLUSH_OUTPUT_LEN];
            let output_size = output.len() as c_int;
            // SAFETY: `block` has `samples` samples per channel, LAME only reads them, and `output` is `output_size` bytes.
            let written = unsafe {
                if self.channels == 1 {
                    lame_encode_buffer(
                        self.handle.as_ptr(),
                        block.as_ptr(),
                        block.as_ptr(),
                        samples as c_int,
                        output.as_mut_ptr(),
                        output_size,
                    )
                } else {
                    lame_encode_buffer_interleaved(
                        self.handle.as_ptr(),
                        block.as_ptr().cast_mut(),
                        samples as c_int,
                        output.as_mut_ptr(),
                        output_size,
                    )
                }
            };
            check(written)?;
            mp3.extend_from_slice(&output[..written as usize]);
        }
        Ok(mp3)
    }

    // the MP3 bytes still inside the encoder, which takes no more samples after this
    pub(crate) fn finish(self) -> Result<Vec<u8>, G2gError> {
        let mut output = alloc::vec![0u8; FLUSH_OUTPUT_LEN];
        // SAFETY: `handle` is a live encoder and `output` is `FLUSH_OUTPUT_LEN` bytes.
        let written = unsafe {
            lame_encode_flush(
                self.handle.as_ptr(),
                output.as_mut_ptr(),
                FLUSH_OUTPUT_LEN as c_int,
            )
        };
        check(written)?;
        output.truncate(written as usize);
        Ok(output)
    }
}

// lame.h asks for at least 7200 bytes to flush into
const FLUSH_OUTPUT_LEN: usize = 7200;

impl Drop for LameEncoder {
    fn drop(&mut self) {
        // SAFETY: the pointer came from lame_init and is closed once, here.
        unsafe { lame_close(self.handle.as_ptr()) };
    }
}
