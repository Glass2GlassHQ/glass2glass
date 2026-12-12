// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::ffi::{c_char, c_void, CString};
use std::path::PathBuf;

use g2g_core::memory::GpuVendor;
use g2g_core::{G2gError, HardwareError};

const CATALOG_LIBRARY: &str = "Microsoft.Windows.AI.MachineLearning.dll";
pub(crate) const ONNX_RUNTIME_LIBRARY: &str = "onnxruntime.dll";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderLibrary {
    // downloaded through the execution provider catalog on first use
    Catalog,
    // a DLL the Windows ML package puts beside the executable
    Packaged(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowsMlProvider {
    pub launch_name: &'static str,
    pub ep_name: &'static str,
    pub vendor: Option<GpuVendor>,
    pub library: ProviderLibrary,
}

// the Windows ML 2.x catalog, MIGraphX left out since the catalog deprecates it for AMDGPU
pub const WINDOWS_ML_PROVIDERS: [WindowsMlProvider; 7] = [
    WindowsMlProvider {
        launch_name: "nvtensorrtrtx",
        ep_name: "NvTensorRTRTXExecutionProvider",
        vendor: Some(GpuVendor::Nvidia),
        library: ProviderLibrary::Catalog,
    },
    WindowsMlProvider {
        launch_name: "openvino",
        ep_name: "OpenVINOExecutionProvider",
        vendor: None,
        library: ProviderLibrary::Catalog,
    },
    WindowsMlProvider {
        launch_name: "amdgpu",
        ep_name: "AMDGPUExecutionProvider",
        vendor: Some(GpuVendor::Amd),
        library: ProviderLibrary::Catalog,
    },
    WindowsMlProvider {
        launch_name: "qnn",
        ep_name: "QNNExecutionProvider",
        vendor: None,
        library: ProviderLibrary::Catalog,
    },
    WindowsMlProvider {
        launch_name: "vitisai",
        ep_name: "VitisAIExecutionProvider",
        vendor: None,
        library: ProviderLibrary::Catalog,
    },
    WindowsMlProvider {
        launch_name: "webgpu",
        ep_name: "WebGpuExecutionProvider",
        vendor: None,
        library: ProviderLibrary::Catalog,
    },
    // experimental, in the Windows ML package from 2.9.42-experimental, compiles models from a file
    WindowsMlProvider {
        launch_name: "winmlcg",
        ep_name: "WinMLCGExecutionProvider",
        vendor: None,
        library: ProviderLibrary::Packaged("WinMLCGEp.dll"),
    },
];

// Windows ML's C/C++ apps are self-contained, its three DLLs sit beside the executable
pub(crate) fn runtime_dir() -> Result<PathBuf, G2gError> {
    let executable = std::env::current_exe()
        .map_err(|error| winml_error(&format!("the executable path is unknown: {error}")))?;
    executable
        .parent()
        .map(PathBuf::from)
        .ok_or_else(|| winml_error("the executable has no parent directory"))
}

fn winml_error(message: &str) -> G2gError {
    g2g_core::g2g_error!(
        g2g_core::log::Target::category("WindowsMl"),
        "Windows ML: {message}"
    );
    G2gError::Hardware(HardwareError::Other)
}

type Hresult = i32;
type CatalogHandle = *mut c_void;
type ProviderHandle = *mut c_void;

type CatalogCreate = unsafe extern "system" fn(*mut CatalogHandle) -> Hresult;
type CatalogRelease = unsafe extern "system" fn(CatalogHandle);
type CatalogFindProvider = unsafe extern "system" fn(
    CatalogHandle,
    *const c_char,
    *const c_char,
    *mut ProviderHandle,
) -> Hresult;
type ProviderEnsureReady = unsafe extern "system" fn(ProviderHandle) -> Hresult;
type ProviderLibraryPathSize = unsafe extern "system" fn(ProviderHandle, *mut usize) -> Hresult;
type ProviderLibraryPath =
    unsafe extern "system" fn(ProviderHandle, usize, *mut c_char, *mut usize) -> Hresult;

fn check(call: &str, result: Hresult) -> Result<(), G2gError> {
    if result < 0 {
        return Err(winml_error(&format!(
            "{call} failed with HRESULT {result:#010x}"
        )));
    }
    Ok(())
}

pub(crate) fn provider_library(provider: WindowsMlProvider) -> Result<PathBuf, G2gError> {
    match provider.library {
        ProviderLibrary::Catalog => catalog_library(provider),
        ProviderLibrary::Packaged(file) => Ok(runtime_dir()?.join(file)),
    }
}

// downloads the provider on first use, which needs the network and can take minutes
fn catalog_library(provider: WindowsMlProvider) -> Result<PathBuf, G2gError> {
    let library_path = runtime_dir()?.join(CATALOG_LIBRARY);
    // SAFETY: loading runs the DLL's initialisation, the same as linking it as Windows ML's C API documents
    let library = unsafe { libloading::Library::new(&library_path) }.map_err(|error| {
        winml_error(&format!("{} did not load: {error}", library_path.display()))
    })?;
    let symbol_error = |error: libloading::Error| winml_error(&format!("missing export: {error}"));
    // SAFETY: each signature matches its declaration in Windows ML 2.6's WinMLEpCatalog.h
    let (create, release, find, ensure_ready, path_size, path) = unsafe {
        (
            *library
                .get::<CatalogCreate>(b"WinMLEpCatalogCreate")
                .map_err(symbol_error)?,
            *library
                .get::<CatalogRelease>(b"WinMLEpCatalogRelease")
                .map_err(symbol_error)?,
            *library
                .get::<CatalogFindProvider>(b"WinMLEpCatalogFindProvider")
                .map_err(symbol_error)?,
            *library
                .get::<ProviderEnsureReady>(b"WinMLEpEnsureReady")
                .map_err(symbol_error)?,
            *library
                .get::<ProviderLibraryPathSize>(b"WinMLEpGetLibraryPathSize")
                .map_err(symbol_error)?,
            *library
                .get::<ProviderLibraryPath>(b"WinMLEpGetLibraryPath")
                .map_err(symbol_error)?,
        )
    };
    let mut catalog: CatalogHandle = std::ptr::null_mut();
    // SAFETY: `catalog` is a valid out pointer
    check("WinMLEpCatalogCreate", unsafe { create(&mut catalog) })?;
    let found = provider_library_path(provider, catalog, find, ensure_ready, path_size, path);
    // SAFETY: `catalog` came from WinMLEpCatalogCreate and is released once, after its last use
    unsafe { release(catalog) };
    found
}

fn provider_library_path(
    provider: WindowsMlProvider,
    catalog: CatalogHandle,
    find: CatalogFindProvider,
    ensure_ready: ProviderEnsureReady,
    path_size: ProviderLibraryPathSize,
    path: ProviderLibraryPath,
) -> Result<PathBuf, G2gError> {
    let name = CString::new(provider.ep_name).expect("provider names have no NUL");
    let mut handle: ProviderHandle = std::ptr::null_mut();
    // SAFETY: `catalog` is live, `name` is NUL-terminated, a null package family name matches any package
    check("WinMLEpCatalogFindProvider", unsafe {
        find(catalog, name.as_ptr(), std::ptr::null(), &mut handle)
    })?;
    // SAFETY: `handle` came from the live catalog
    check("WinMLEpEnsureReady", unsafe { ensure_ready(handle) })?;
    let mut size = 0usize;
    // SAFETY: `handle` is live and `size` a valid out pointer
    check("WinMLEpGetLibraryPathSize", unsafe {
        path_size(handle, &mut size)
    })?;
    let mut buffer = vec![0u8; size];
    let mut used = 0usize;
    // SAFETY: `buffer` holds `size` bytes, the size the previous call reported
    check("WinMLEpGetLibraryPath", unsafe {
        path(handle, size, buffer.as_mut_ptr().cast(), &mut used)
    })?;
    buffer.truncate(used);
    if let Some(end) = buffer.iter().position(|byte| *byte == 0) {
        buffer.truncate(end);
    }
    let text = String::from_utf8(buffer).map_err(|_| {
        winml_error(&format!(
            "{} has a non-UTF-8 library path",
            provider.ep_name
        ))
    })?;
    if text.is_empty() {
        return Err(winml_error(&format!(
            "{} is in the catalog without a library path",
            provider.ep_name
        )));
    }
    Ok(PathBuf::from(text))
}
