// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
// SPDX-License-Identifier: MPL-2.0

use alloc::borrow::ToOwned;
use alloc::string::String;
use core::mem::MaybeUninit;

use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::thread;
use std::time::{Duration, Instant};

use g2g_core::log::Target;

use g2g_core::rtpserial::Decoder;
use tokio::sync::mpsc;

use crate::st2110dup::{spawn_receiver, RECEIVE_POLL};

pub(crate) const LOG_CATEGORY: &str = "St2110VideoSrc";

pub(crate) struct SerialRtpInput {
    path: String,
    device: File,
    original: libc::termios,
}

enum SerialRead {
    Bytes(usize),
    Nothing,
    Disconnected,
}

// linux reports these for an unplugged usb serial device, or before udev sets its permissions
fn is_unplugged(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::ENOENT | libc::EACCES | libc::ENODEV | libc::ENXIO | libc::EIO)
    )
}

fn idle_expired(idle: Option<Duration>, last_packet: Instant) -> bool {
    idle.is_some_and(|limit| last_packet.elapsed() >= limit)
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
        Ok(Self {
            path: path.to_owned(),
            device,
            original,
        })
    }

    fn read(&mut self, wait: Duration, buf: &mut [u8]) -> io::Result<SerialRead> {
        let mut fd = libc::pollfd {
            fd: self.device.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `fd` is one initialized pollfd and `self` owns its descriptor.
        let event = unsafe { libc::poll(&mut fd, 1, wait.as_millis().max(1) as _) };
        if event < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                return Ok(SerialRead::Nothing);
            }
            return Err(error);
        }
        if fd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
            return Ok(SerialRead::Disconnected);
        }
        if event == 0 {
            return Ok(SerialRead::Nothing);
        }
        match self.device.read(buf) {
            Ok(0) => Ok(SerialRead::Disconnected),
            Ok(n) => Ok(SerialRead::Bytes(n)),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                ) =>
            {
                Ok(SerialRead::Nothing)
            }
            Err(error) if is_unplugged(&error) => Ok(SerialRead::Disconnected),
            Err(error) => Err(error),
        }
    }

    fn reopen<T>(
        path: &str,
        units: &mpsc::Sender<io::Result<T>>,
        idle: Option<Duration>,
        last_packet: Instant,
    ) -> io::Result<Option<Self>> {
        while !units.is_closed() && !idle_expired(idle, last_packet) {
            match Self::open(path) {
                Ok(input) => return Ok(Some(input)),
                Err(error) if is_unplugged(&error) => thread::sleep(RECEIVE_POLL),
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }

    pub(crate) fn receive<T, D, R>(
        self,
        idle_timeout_ns: u64,
        depacketize: D,
        reopened: R,
    ) -> io::Result<mpsc::Receiver<io::Result<T>>>
    where
        T: Send + 'static,
        D: FnMut(&[u8]) -> Option<T> + Send + 'static,
        R: Fn() -> T + Send + 'static,
    {
        spawn_receiver(move |units| {
            let path = self.path.clone();
            self.forward(units, idle_timeout_ns, depacketize, reopened)
                .inspect_err(|error| {
                    g2g_core::g2g_error!(
                        Target::category(LOG_CATEGORY),
                        "cannot read {path}: {error}"
                    )
                })
        })
    }

    fn forward<T, D, R>(
        self,
        units: &mpsc::Sender<io::Result<T>>,
        idle_timeout_ns: u64,
        mut depacketize: D,
        reopened: R,
    ) -> io::Result<()>
    where
        D: FnMut(&[u8]) -> Option<T>,
        R: Fn() -> T,
    {
        let idle = (idle_timeout_ns != 0).then(|| Duration::from_nanos(idle_timeout_ns));
        let mut input = self;
        let mut last_packet = Instant::now();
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
            let n = match input.read(wait, &mut buf)? {
                SerialRead::Bytes(n) => n,
                SerialRead::Nothing => continue,
                SerialRead::Disconnected => {
                    g2g_core::g2g_warn!(
                        Target::category(LOG_CATEGORY),
                        "{} disconnected, waiting for it to come back",
                        input.path
                    );
                    let path = input.path.clone();
                    // linux gives a replugged board a new ttyACM number while the old one is still open
                    drop(input);
                    let Some(next) = Self::reopen(&path, units, idle, last_packet)? else {
                        break;
                    };
                    input = next;
                    decoder = Decoder::default();
                    g2g_core::g2g_warn!(
                        Target::category(LOG_CATEGORY),
                        "{} reconnected",
                        input.path
                    );
                    if units.blocking_send(Ok(reopened())).is_err() {
                        return Ok(());
                    }
                    continue;
                }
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
    }
}

impl Drop for SerialRtpInput {
    fn drop(&mut self) {
        // SAFETY: the fd remains open until after Drop and `original` came from it.
        unsafe { libc::tcsetattr(self.device.as_raw_fd(), libc::TCSANOW, &self.original) };
    }
}
