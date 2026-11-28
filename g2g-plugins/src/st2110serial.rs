// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
// SPDX-License-Identifier: MPL-2.0

use core::mem::MaybeUninit;

use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::time::{Duration, Instant};

use g2g_core::rtpserial::Decoder;
use tokio::sync::mpsc;

use crate::st2110dup::{spawn_receiver, RECEIVE_POLL};

pub(crate) struct SerialRtpInput {
    device: File,
    original: libc::termios,
}

impl SerialRtpInput {
    pub(crate) fn open(path: &str) -> io::Result<Self> {
        let device = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOCTTY | libc::O_NONBLOCK)
            .open(path)?;
        let fd = device.as_raw_fd();
        let mut original = MaybeUninit::uninit();
        // SAFETY: `device` owns the open fd and `original` has storage for a termios.
        if unsafe { libc::tcgetattr(fd, original.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a successful tcgetattr initialized the structure.
        let original = unsafe { original.assume_init() };
        let mut raw = original;
        // SAFETY: `raw` is an initialized termios structure and the fd stays open.
        unsafe { libc::cfmakeraw(&mut raw) };
        raw.c_cflag |= libc::CLOCAL;
        // SAFETY: `raw` and `fd` are valid for the call.
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { device, original })
    }

    pub(crate) fn receive<T, D>(
        mut self,
        idle_timeout_ns: u64,
        mut depacketize: D,
    ) -> io::Result<mpsc::Receiver<io::Result<T>>>
    where
        T: Send + 'static,
        D: FnMut(&[u8]) -> Option<T> + Send + 'static,
    {
        spawn_receiver(move |units| {
            let idle = (idle_timeout_ns != 0).then(|| Duration::from_nanos(idle_timeout_ns));
            let mut last_packet = Instant::now();
            let mut fd = libc::pollfd {
                fd: self.device.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let mut decoder = Decoder::<{ u16::MAX as usize + 2 }>::default();
            let mut buf = [0; 4096];
            while !units.is_closed() {
                let wait = match idle {
                    Some(limit) => {
                        let remaining = limit.saturating_sub(last_packet.elapsed());
                        if remaining.is_zero() {
                            break;
                        }
                        remaining.min(RECEIVE_POLL)
                    }
                    None => RECEIVE_POLL,
                };
                // SAFETY: `fd` is one initialized pollfd and `self` owns its descriptor.
                let event = unsafe { libc::poll(&mut fd, 1, wait.as_millis().max(1) as _) };
                if event < 0 {
                    let error = io::Error::last_os_error();
                    if error.kind() != io::ErrorKind::Interrupted {
                        return Err(error);
                    }
                    continue;
                }
                if fd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "serial device disconnected",
                    ));
                }
                if event == 0 {
                    continue;
                }
                let n = match self.device.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                        ) =>
                    {
                        continue
                    }
                    Err(error) => return Err(error),
                };
                for &byte in &buf[..n] {
                    if let Some(packet) = decoder.push(byte) {
                        last_packet = Instant::now();
                        if let Some(unit) = depacketize(packet) {
                            if units.blocking_send(Ok(unit)).is_err() {
                                return Ok(());
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }
}

impl Drop for SerialRtpInput {
    fn drop(&mut self) {
        // SAFETY: the fd remains open until after Drop and `original` came from it.
        unsafe { libc::tcsetattr(self.device.as_raw_fd(), libc::TCSANOW, &self.original) };
    }
}
