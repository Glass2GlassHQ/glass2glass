// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ffi::{c_int, c_void};
use core::ops::Range;

use alloc::vec::Vec;

use std::ffi::CString;
use std::io::{Error as IoError, ErrorKind};
use std::os::unix::net::UnixListener as StdUnixListener;
use std::path::{Path, PathBuf};

use tokio::net::{UnixListener, UnixStream};

use g2g_core::log::io_err;
use g2g_core::G2gError;

use crate::acceptclient::accept_client;

// the mode bits of the control socket and the area
pub(crate) type Access = u32;
/// gst `shmsink`'s `perms` default, 0640.
pub(crate) const DEFAULT_ACCESS: Access = 0o640;

pub(crate) type ServerStream = UnixStream;
pub(crate) type ClientStream = UnixStream;

pub(crate) const AREA_NAME_PREFIX: &str = "/";
pub(crate) const AREA_NAME_SEPARATOR: char = '/';

/// A POSIX shared-memory object, mapped and unlinked at drop by its creator. A
/// reader goes through the descriptor instead.
#[derive(Debug)]
pub(crate) struct Mapping {
    created_name: Option<CString>,
    fd: c_int,
    address: *mut c_void,
    len: usize,
}

impl Mapping {
    /// `None` when `name` is taken.
    pub(crate) fn create(name: &str, len: usize, access: Access) -> Result<Option<Self>, IoError> {
        let flags = libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_EXCL;
        let c_name = area_c_name(name)?;
        // SAFETY: c_name is a NUL-terminated C string valid for the call,
        // and the flags are the create flags shm_open documents.
        let fd = unsafe { libc::shm_open(c_name.as_ptr(), flags, access as libc::mode_t) };
        if fd < 0 {
            let error = IoError::last_os_error();
            return match error.raw_os_error() {
                Some(libc::EEXIST) => Ok(None),
                _ => Err(error),
            };
        }
        let mut mapping = Self {
            created_name: Some(c_name),
            fd,
            address: libc::MAP_FAILED,
            len,
        };
        // shm_open's mode is masked by the umask, so fchmod is what actually
        // applies `access`.
        // SAFETY: fd is the descriptor just returned by shm_open.
        if unsafe { libc::fchmod(fd, access as libc::mode_t) } < 0 {
            return Err(IoError::last_os_error());
        }
        // SAFETY: fd is a fresh shm descriptor.
        if unsafe { libc::ftruncate(fd, len as libc::off_t) } < 0 {
            return Err(IoError::last_os_error());
        }
        mapping.map()?;
        Ok(Some(mapping))
    }

    pub(crate) fn open_readonly(name: &str, len: usize) -> Result<Self, IoError> {
        let c_name = area_c_name(name)?;
        // SAFETY: c_name is a NUL-terminated C string valid for the call; a mode
        // is ignored without O_CREAT.
        let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDONLY, 0) };
        if fd < 0 {
            return Err(IoError::last_os_error());
        }
        let mapping = Self {
            created_name: None,
            fd,
            address: libc::MAP_FAILED,
            len,
        };
        if mapping.file_size()? < len as u64 {
            return Err(IoError::new(
                ErrorKind::InvalidInput,
                "shm area is smaller than the announced size",
            ));
        }
        Ok(mapping)
    }

    // a peer can cut the file short at any time, which raises SIGBUS in a mapping and only a short read here
    pub(crate) fn read(&self, range: Range<usize>) -> Result<Vec<u8>, IoError> {
        let mut bytes = alloc::vec![0u8; range.len()];
        let mut filled = 0;
        while filled < bytes.len() {
            let rest = &mut bytes[filled..];
            let offset = (range.start + filled) as libc::off_t;
            // SAFETY: fd is open, and rest is writable for the length passed.
            let read =
                unsafe { libc::pread(self.fd, rest.as_mut_ptr().cast(), rest.len(), offset) };
            match read {
                0 => {
                    return Err(IoError::new(
                        ErrorKind::UnexpectedEof,
                        "the peer cut the shm area short",
                    ))
                }
                1.. => filled += read as usize,
                _ => {
                    let error = IoError::last_os_error();
                    if error.kind() != ErrorKind::Interrupted {
                        return Err(error);
                    }
                }
            }
        }
        Ok(bytes)
    }

    pub(crate) fn address(&self) -> *mut u8 {
        self.address.cast()
    }

    fn file_size(&self) -> Result<u64, IoError> {
        // SAFETY: stat is a plain out parameter the call fills, and self.fd is
        // the open shm descriptor.
        let mut stat = unsafe { core::mem::zeroed::<libc::stat>() };
        // SAFETY: fd is open and stat is a valid, writable libc::stat.
        if unsafe { libc::fstat(self.fd, &mut stat) } < 0 {
            return Err(IoError::last_os_error());
        }
        Ok(stat.st_size.max(0) as u64)
    }

    fn map(&mut self) -> Result<(), IoError> {
        // SAFETY: a null hint lets the kernel place the mapping, and self.fd is
        // an open shm descriptor sized to self.len by create.
        let address = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                self.len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.fd,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(IoError::last_os_error());
        }
        self.address = address;
        Ok(())
    }
}

fn area_c_name(name: &str) -> Result<CString, IoError> {
    CString::new(name)
        .map_err(|_| IoError::new(ErrorKind::InvalidInput, "shm name has a NUL in it"))
}

impl Drop for Mapping {
    fn drop(&mut self) {
        if self.address != libc::MAP_FAILED {
            // SAFETY: address and len are the pair mmap returned and nothing
            // else holds a reference into the mapping at drop.
            unsafe { libc::munmap(self.address, self.len) };
        }
        // SAFETY: fd came from shm_open and is closed once.
        unsafe { libc::close(self.fd) };
        if let Some(name) = &self.created_name {
            // SAFETY: name is a NUL-terminated C string valid for the call; only
            // the creator unlinks.
            unsafe { libc::shm_unlink(name.as_ptr()) };
        }
    }
}

/// Bind `path`, taking over a socket file left behind by a process that is gone.
/// gst falls back to `path.0`, `path.1` and so on instead, which moves the
/// socket out from under the peer that was told `path`.
fn bind_control_socket(path: &Path) -> Result<StdUnixListener, G2gError> {
    match StdUnixListener::bind(path) {
        Ok(listener) => Ok(listener),
        Err(error) if error.kind() == ErrorKind::AddrInUse => {
            let stale = std::os::unix::net::UnixStream::connect(path).is_err();
            if !stale {
                return Err(io_err(error));
            }
            std::fs::remove_file(path).map_err(io_err)?;
            StdUnixListener::bind(path).map_err(io_err)
        }
        Err(error) => Err(io_err(error)),
    }
}

/// The sink's control socket. Its file is removed at drop.
#[derive(Debug)]
pub(crate) struct ControlListener {
    socket_path: PathBuf,
    bound: Option<StdUnixListener>,
    listener: Option<UnixListener>,
}

impl ControlListener {
    pub(crate) fn bind(socket_path: &Path, access: Access) -> Result<Self, G2gError> {
        let bound = bind_control_socket(socket_path)?;
        bound.set_nonblocking(true).map_err(io_err)?;
        std::fs::set_permissions(
            socket_path,
            std::os::unix::fs::PermissionsExt::from_mode(access),
        )
        .map_err(io_err)?;
        Ok(Self {
            socket_path: socket_path.to_path_buf(),
            bound: Some(bound),
            listener: None,
        })
    }

    /// Dropping the future before it is ready loses no client.
    pub(crate) async fn accept(&mut self) -> Result<ServerStream, G2gError> {
        // tokio takes a socket over only inside its runtime, and `bind` runs outside one
        if let Some(bound) = self.bound.take() {
            self.listener = Some(UnixListener::from_std(bound).map_err(io_err)?);
        }
        let listener = self.listener.as_ref().ok_or(G2gError::NotConfigured)?;
        let (stream, _) = accept_client(|| listener.accept()).await;
        Ok(stream)
    }
}

impl Drop for ControlListener {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

pub(crate) async fn connect(socket_path: &Path) -> Result<ClientStream, IoError> {
    UnixStream::connect(socket_path).await
}
