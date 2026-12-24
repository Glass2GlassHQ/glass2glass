// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ffi::c_void;
use core::ops::Range;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use std::io::{Error as IoError, ErrorKind};
use std::path::Path;

use tokio::net::windows::named_pipe::{
    ClientOptions, NamedPipeClient, NamedPipeServer, ServerOptions,
};
use windows::core::{Owned, HSTRING, PWSTR};
use windows::Win32::Foundation::{
    GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HLOCAL, INVALID_HANDLE_VALUE,
};
use windows::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
};
use windows::Win32::Security::{
    GetTokenInformation, TokenUser, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY,
    TOKEN_USER,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, VirtualQuery, FILE_MAP,
    FILE_MAP_READ, FILE_MAP_WRITE, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS,
    MEM_COMMIT, PAGE_READWRITE,
};
use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

use g2g_core::log::io_err;
use g2g_core::G2gError;

use crate::acceptclient::accept_client;

// the pipe and the area open to the user running the sink and to nobody else
#[derive(Debug, Clone, Copy)]
pub(crate) struct Access;
pub(crate) const DEFAULT_ACCESS: Access = Access;

pub(crate) type ServerStream = NamedPipeServer;
pub(crate) type ClientStream = NamedPipeClient;

// the kernel object namespace of the logon session
pub(crate) const AREA_NAME_PREFIX: &str = "Local\\";
pub(crate) const AREA_NAME_SEPARATOR: char = '\\';

const PIPE_NAME_PREFIX: &str = r"\\.\pipe\";

fn current_user_sid() -> Result<String, IoError> {
    // TOKEN_USER is followed by its SID, at most 68 bytes (SECURITY_MAX_SID_SIZE)
    let mut user = [0u64; 12];
    let mut written = 0u32;
    let mut token = HANDLE::default();
    let mut text = PWSTR::null();
    // SAFETY: every out pointer is valid for its call, `user` is aligned for TOKEN_USER and stays in place
    // while the SID inside it is read, and the token and the text are each freed once by their owner.
    unsafe {
        OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token)?;
        let token = Owned::new(token);
        GetTokenInformation(
            *token,
            TokenUser,
            Some(user.as_mut_ptr().cast()),
            size_of_val(&user) as u32,
            &mut written,
        )?;
        let user = &*user.as_ptr().cast::<TOKEN_USER>();
        ConvertSidToStringSidW(user.User.Sid, &mut text)?;
        let _text = Owned::new(HLOCAL(text.0.cast()));
        text.to_string()
            .map_err(|error| IoError::new(ErrorKind::InvalidData, error))
    }
}

/// Runs `create` with security attributes granting everything to the current
/// user and nothing to anyone else.
fn with_current_user_only<T>(
    create: impl FnOnce(*mut SECURITY_ATTRIBUTES) -> Result<T, IoError>,
) -> Result<T, IoError> {
    let sddl = HSTRING::from(format!("D:P(A;;GA;;;{})", current_user_sid()?));
    let mut descriptor = PSECURITY_DESCRIPTOR::default();
    // SAFETY: `sddl` is NUL-terminated and `descriptor` is a valid out pointer.
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            &sddl,
            SDDL_REVISION_1,
            &mut descriptor,
            None,
        )?;
    }
    // SAFETY: the conversion allocated the descriptor with LocalAlloc, and this is its only owner.
    let _descriptor = unsafe { Owned::new(HLOCAL(descriptor.0)) };
    let mut attributes = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: descriptor.0,
        bInheritHandle: false.into(),
    };
    create(&mut attributes)
}

/// A mapped view of a named, pagefile-backed file mapping.
pub(crate) struct Mapping {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    _section: Owned<HANDLE>,
}

impl core::fmt::Debug for Mapping {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Mapping")
            .field("view", &self.view.Value)
            .finish_non_exhaustive()
    }
}

impl Mapping {
    /// `None` when `name` is taken.
    pub(crate) fn create(name: &str, len: usize, _access: Access) -> Result<Option<Self>, IoError> {
        let size = len as u64;
        let (section, name_taken) = with_current_user_only(|attributes| {
            // SAFETY: the attributes outlive the call, and the returned handle has no other owner. The last
            // error is read right after the call that sets it.
            unsafe {
                let section = Owned::new(CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    Some(attributes),
                    PAGE_READWRITE,
                    (size >> 32) as u32,
                    size as u32,
                    &HSTRING::from(name),
                )?);
                Ok((section, GetLastError() == ERROR_ALREADY_EXISTS))
            }
        })?;
        if name_taken {
            return Ok(None);
        }
        Self::map(section, FILE_MAP_READ | FILE_MAP_WRITE, len).map(Some)
    }

    pub(crate) fn open_readonly(name: &str, len: usize) -> Result<Self, IoError> {
        // SAFETY: the returned handle has no other owner.
        let section = unsafe {
            Owned::new(OpenFileMappingW(
                FILE_MAP_READ.0,
                false,
                &HSTRING::from(name),
            )?)
        };
        let mapping = Self::map(section, FILE_MAP_READ, len)?;
        if !mapping.is_committed(len) {
            return Err(IoError::new(
                ErrorKind::InvalidInput,
                "shm area has pages with no memory behind them",
            ));
        }
        Ok(mapping)
    }

    // MapViewOfFile fails when `len` is past the end of the section
    fn map(section: Owned<HANDLE>, access: FILE_MAP, len: usize) -> Result<Self, IoError> {
        // SAFETY: the section handle is open, and a null view is reported as an error.
        let view = unsafe { MapViewOfFile(*section, access, 0, 0, len) };
        if view.Value.is_null() {
            return Err(IoError::last_os_error());
        }
        Ok(Self {
            view,
            _section: section,
        })
    }

    // SEC_RESERVE sections map pages that raise an access violation when they are read
    fn is_committed(&self, len: usize) -> bool {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `region` is writable for the size passed, and any address may be queried.
        let written = unsafe {
            VirtualQuery(
                Some(self.view.Value),
                &mut region,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        written != 0 && region.State == MEM_COMMIT && region.RegionSize >= len
    }

    // the caller keeps `range` inside the `len` the view was mapped with
    pub(crate) fn read(&self, range: Range<usize>) -> Result<Vec<u8>, IoError> {
        // SAFETY: the view is readable for as long as self lives, `range` is inside it, and windows never shrinks a section.
        let bytes =
            unsafe { core::slice::from_raw_parts(self.address().add(range.start), range.len()) };
        Ok(bytes.to_vec())
    }

    pub(crate) fn address(&self) -> *mut u8 {
        self.view.Value.cast()
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the view came from MapViewOfFile and nothing else holds a reference into it at drop.
        let _ = unsafe { UnmapViewOfFile(self.view) };
    }
}

/// `socket-path` as a pipe on this machine, whose prefix may be left out.
fn pipe_name(socket_path: &Path) -> Result<String, IoError> {
    let path = socket_path.to_string_lossy();
    let name = path.strip_prefix(PIPE_NAME_PREFIX).unwrap_or(&path);
    if name.is_empty() || name.contains(['\\', '/']) {
        return Err(IoError::new(
            ErrorKind::InvalidInput,
            r"socket-path is not a pipe name: use a name without slashes, or \\.\pipe\name",
        ));
    }
    Ok(format!("{PIPE_NAME_PREFIX}{name}"))
}

/// The sink's named pipe. One instance waits for the next client at any time.
#[derive(Debug)]
pub(crate) struct ControlListener {
    pipe_name: String,
    waiting: Option<NamedPipeServer>,
}

impl ControlListener {
    pub(crate) fn bind(socket_path: &Path, _access: Access) -> Result<Self, G2gError> {
        Ok(Self {
            pipe_name: pipe_name(socket_path).map_err(io_err)?,
            waiting: None,
        })
    }

    fn create_instance(&self, first: bool) -> Result<NamedPipeServer, IoError> {
        with_current_user_only(|attributes| {
            // SAFETY: `attributes` points at a valid SECURITY_ATTRIBUTES for the length of the call.
            unsafe {
                ServerOptions::new()
                    .first_pipe_instance(first)
                    .create_with_security_attributes_raw(
                        &self.pipe_name,
                        attributes.cast::<c_void>(),
                    )
            }
        })
    }

    /// Dropping the future before it is ready loses no client.
    pub(crate) async fn accept(&mut self) -> Result<ServerStream, G2gError> {
        // tokio creates a pipe only inside its runtime, and `bind` runs outside one
        if self.waiting.is_none() {
            self.waiting = Some(self.create_instance(true).map_err(io_err)?);
        }
        let waiting = self.waiting.as_ref().ok_or(G2gError::NotConfigured)?;
        accept_client(async || {
            let connected = waiting.connect().await;
            if connected.is_err() {
                // windows keeps an instance whose client already left until it is disconnected
                let _ = waiting.disconnect();
            }
            connected
        })
        .await;
        let next = accept_client(async || self.create_instance(false)).await;
        self.waiting.replace(next).ok_or(G2gError::NotConfigured)
    }
}

pub(crate) async fn connect(socket_path: &Path) -> Result<ClientStream, IoError> {
    ClientOptions::new().open(pipe_name(socket_path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    use windows::Win32::Security::Authorization::{
        ConvertSecurityDescriptorToStringSecurityDescriptorW, GetSecurityInfo, SE_KERNEL_OBJECT,
    };
    use windows::Win32::Security::DACL_SECURITY_INFORMATION;
    use windows::Win32::System::Memory::SEC_RESERVE;

    const AREA_BYTES: usize = 1 << 20;

    fn test_area_name(test: &str) -> String {
        format!("{AREA_NAME_PREFIX}g2g-test-{test}.{}", std::process::id())
    }

    #[test]
    fn a_taken_area_name_is_not_shared() {
        let name = test_area_name("taken");
        let first = Mapping::create(&name, AREA_BYTES, Access).unwrap();
        assert!(first.is_some());
        assert!(Mapping::create(&name, AREA_BYTES, Access)
            .unwrap()
            .is_none());
    }

    #[test]
    fn an_area_smaller_than_announced_does_not_open() {
        let name = test_area_name("short");
        let _area = Mapping::create(&name, AREA_BYTES, Access).unwrap();
        assert!(Mapping::open_readonly(&name, AREA_BYTES).is_ok());
        assert!(Mapping::open_readonly(&name, 2 * AREA_BYTES).is_err());
    }

    #[test]
    fn an_area_with_uncommitted_pages_does_not_open() {
        let name = test_area_name("reserved");
        // SAFETY: a null descriptor and a NUL-terminated name, and the handle has no other owner.
        let _section = unsafe {
            Owned::new(
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    None,
                    PAGE_READWRITE | SEC_RESERVE,
                    0,
                    AREA_BYTES as u32,
                    &HSTRING::from(&name),
                )
                .unwrap(),
            )
        };
        assert!(Mapping::open_readonly(&name, AREA_BYTES).is_err());
    }

    fn access_text(descriptor: PSECURITY_DESCRIPTOR) -> String {
        let mut sddl = PWSTR::null();
        // SAFETY: the descriptor is valid for the call, and the text is freed once by its owner.
        unsafe {
            ConvertSecurityDescriptorToStringSecurityDescriptorW(
                descriptor,
                SDDL_REVISION_1,
                DACL_SECURITY_INFORMATION,
                &mut sddl,
                None,
            )
            .unwrap();
            let _text = Owned::new(HLOCAL(sddl.0.cast()));
            sddl.to_string().unwrap()
        }
    }

    #[test]
    fn only_the_current_user_is_granted_the_area() {
        let area = Mapping::create(&test_area_name("dacl"), AREA_BYTES, Access)
            .unwrap()
            .unwrap();
        let mut descriptor = PSECURITY_DESCRIPTOR::default();
        // SAFETY: the section handle is open and every out pointer is valid for its call.
        unsafe {
            GetSecurityInfo(
                *area._section,
                SE_KERNEL_OBJECT,
                DACL_SECURITY_INFORMATION,
                None,
                None,
                None,
                None,
                Some(&mut descriptor),
            )
            .ok()
            .unwrap();
        }
        let granted = access_text(descriptor);
        // windows writes the built-in administrator as LA instead of its SID
        let to_current_user = with_current_user_only(|attributes| {
            // SAFETY: the attributes are valid for the length of this closure.
            Ok(access_text(PSECURITY_DESCRIPTOR(unsafe {
                (*attributes).lpSecurityDescriptor
            })))
        })
        .unwrap();
        let grantee = |sddl: &str| sddl.rsplit(';').next().map(String::from);
        assert_eq!(granted.matches("(A;").count(), 1, "{granted}");
        assert_eq!(grantee(&granted), grantee(&to_current_user), "{granted}");
        assert!(granted.starts_with("D:P"), "{granted}");
    }

    #[test]
    fn a_socket_path_names_a_local_pipe() {
        for accepted in ["g2g-video", r"\\.\pipe\g2g-video"] {
            assert_eq!(
                pipe_name(Path::new(accepted)).unwrap(),
                r"\\.\pipe\g2g-video"
            );
        }
        for refused in ["", r"\\.\pipe\", r"\\server\pipe\g2g-video", "/tmp/g2g"] {
            assert!(pipe_name(Path::new(refused)).is_err(), "{refused}");
        }
    }
}
