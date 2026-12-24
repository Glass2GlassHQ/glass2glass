// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Builds the `gstwrap` C helper (`csrc/gstwrap_host.c`) into the crate when the
//! `gstreamer` feature is on. The C file includes the real GStreamer headers (so
//! struct layouts and macros are correct), and pkg-config supplies the include
//! paths and link flags for gstreamer-1.0, -app, -allocators and -video.
//!
//! Mirrors `g2g-bridge`'s build.rs. The gate is the `CARGO_FEATURE_GSTREAMER` env
//! var Cargo sets when the feature is on. Without it this script does nothing, so
//! the default `no_std` build pulls in neither GStreamer nor a C compiler.
//!
//! With the `vpx`, `svt-av2` and `dav2d` features it also runs bindgen over the
//! installed libvpx, SVT-AV2 and dav2d headers.

fn main() {
    println!("cargo:rerun-if-changed=csrc/gstwrap_host.c");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_GSTREAMER");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_JPEGXS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_MPEGH");

    // JPEG XS (M605): link Intel SVT-JPEG-XS for `SvtJpegXsEnc` / `Dec`. pkg-config
    // emits the `-L` / `-lSvtJpegxs` lines; the struct layouts the FFI transcribes
    // are guarded by compile-time size assertions in `svtjpegxs.rs`.
    if std::env::var_os("CARGO_FEATURE_JPEGXS").is_some() {
        pkg_config::Config::new()
            .probe("SvtJpegxs")
            .expect("SvtJpegxs dev package (pkg-config) is required for the `jpegxs` feature");
    }

    // MPEG-H: link Fraunhofer's mpeghdec for `MpeghDec` and `MpeghUiManager`. 3.0.2 is the
    // release gst's mpeghdec requires, and the struct layout `mpeghdec.rs` transcribes is asserted.
    if std::env::var_os("CARGO_FEATURE_MPEGH").is_some() {
        pkg_config::Config::new()
            .atleast_version("3.0.2")
            .probe("mpeghdec")
            .expect("mpeghdec (pkg-config) is required for the `mpegh` feature");
    }

    #[cfg(feature = "vpx")]
    generate_vpx_bindings();
    #[cfg(feature = "svt-av2")]
    generate_svt_av2_bindings();
    #[cfg(feature = "dav2d")]
    generate_dav2d_bindings();

    build_decklink_shim();

    if std::env::var_os("CARGO_FEATURE_GSTREAMER").is_none() {
        return;
    }

    // pkg-config's `.probe()` emits the `cargo:rustc-link-lib` / `-L` lines that
    // link the GStreamer shared libraries the C helper calls into.
    let gst = pkg_config::Config::new()
        .probe("gstreamer-1.0")
        .expect("gstreamer-1.0 dev package (pkg-config) is required for the `gstreamer` feature");
    // gstreamer-app-1.0 for gst_app_src_push_buffer / gst_app_sink_try_pull_sample.
    let app = pkg_config::Config::new().probe("gstreamer-app-1.0").expect(
        "gstreamer-app-1.0 dev package (pkg-config) is required for the `gstreamer` feature",
    );

    // gstreamer-allocators-1.0 for the dma-buf allocator / memory API.
    let allocators = pkg_config::Config::new()
        .probe("gstreamer-allocators-1.0")
        .expect("gstreamer-allocators-1.0 dev package (pkg-config) is required");
    // gstreamer-video-1.0 for the GstVideoMeta carrying a dma-buf's plane layout.
    let video = pkg_config::Config::new()
        .probe("gstreamer-video-1.0")
        .expect(
            "gstreamer-video-1.0 dev package (pkg-config) is required for the `gstreamer` feature",
        );

    let mut build = cc::Build::new();
    build.file("csrc/gstwrap_host.c");
    for path in gst
        .include_paths
        .iter()
        .chain(app.include_paths.iter())
        .chain(allocators.include_paths.iter())
        .chain(video.include_paths.iter())
    {
        build.include(path);
    }
    build.compile("g2g_gstwrap_host");
}

// Generated against the installed libvpx headers, so the encoder ABI version and
// struct layouts always match the library that gets linked.
#[cfg(feature = "vpx")]
fn generate_vpx_bindings() {
    let vpx = pkg_config::Config::new()
        .probe("vpx")
        .expect("libvpx dev package (pkg-config `vpx`) is required for the `vpx` feature");
    let bindings = c_header_bindings(
        &vpx,
        "#include <vpx/vpx_codec.h>\n#include <vpx/vpx_encoder.h>\n#include <vpx/vp8cx.h>\n",
    )
        .allowlist_function(
            "vpx_codec_vp8_cx|vpx_codec_vp9_cx|vpx_codec_enc_config_default|vpx_codec_enc_init_ver\
             |vpx_codec_control_|vpx_img_wrap|vpx_codec_encode|vpx_codec_get_cx_data|vpx_codec_destroy",
        )
        .allowlist_type("vp8e_enc_control_id|vpx_color_space")
        .allowlist_var(
            "VPX_ENCODER_ABI_VERSION|VPX_CODEC_OK|VPX_CODEC_CX_FRAME_PKT\
             |VPX_ERROR_RESILIENT_DEFAULT|VPX_DL_REALTIME|VPX_IMG_FMT_I420",
        );
    write_bindings(bindings, "vpx_ffi.rs");
}

#[cfg(feature = "svt-av2")]
fn generate_svt_av2_bindings() {
    let svt_av2 = pkg_config::Config::new()
        .probe("svtav2")
        .expect("SVT-AV2 (pkg-config `svtav2`) is required for the `svt-av2` feature");
    let bindings = c_header_bindings(&svt_av2, "#include <svt_av2_enc.h>\n")
        .allowlist_function(
            "svt_av2_enc_(init_handle|parse_parameter|set_parameter|init|send_picture|get_packet\
             |release_out_buffer|deinit|deinit_handle)",
        )
        .allowlist_type("SvtIOFormat|SvtAv2PictureType|SvtAv2RcMode")
        .allowlist_var("SVT_BUFFERFLAG_EOS");
    write_bindings(bindings, "svtav2_ffi.rs");
}

#[cfg(feature = "dav2d")]
fn generate_dav2d_bindings() {
    let dav2d = pkg_config::Config::new()
        .probe("dav2d")
        .expect("dav2d (pkg-config `dav2d`) is required for the `dav2d` feature");
    let bindings = c_header_bindings(&dav2d, "#include <dav2d/dav2d.h>\n").allowlist_function(
        "dav2d_(default_settings|open|send_data|get_picture|flush|close|data_create|data_unref\
         |picture_unref)",
    );
    write_bindings(bindings, "dav2d_ffi.rs");
}

#[cfg(any(feature = "vpx", feature = "svt-av2", feature = "dav2d"))]
fn c_header_bindings(library: &pkg_config::Library, includes: &str) -> bindgen::Builder {
    let include_args = library
        .include_paths
        .iter()
        .map(|path| format!("-I{}", path.display()));
    bindgen::Builder::default()
        .header_contents("wrapper.h", includes)
        .clang_args(include_args)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .use_core()
        .prepend_enum_name(false)
}

#[cfg(any(feature = "vpx", feature = "svt-av2", feature = "dav2d"))]
fn write_bindings(bindings: bindgen::Builder, file_name: &str) {
    let out_dir =
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    bindings
        .generate()
        .expect("bindgen generates the bindings")
        .write_to_file(out_dir.join(file_name))
        .expect("write the bindings to OUT_DIR");
}

// Only the dispatch file is compiled from the SDK: it dlopens libDeckLinkAPI.so at
// runtime, so building needs a C++ compiler and no driver.
fn build_decklink_shim() {
    let decklink = std::env::var_os("CARGO_FEATURE_DECKLINK").is_some();
    let linux = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "linux");
    if !(decklink && linux) {
        return;
    }
    let sdk = "vendor/decklink/linux";
    println!("cargo:rerun-if-changed=csrc/decklink_shim.cpp");
    println!("cargo:rerun-if-changed={sdk}");
    cc::Build::new()
        .cpp(true)
        .include(sdk)
        .file("csrc/decklink_shim.cpp")
        .file(format!("{sdk}/DeckLinkAPIDispatch.cpp"))
        .compile("g2g_decklink_shim");
    println!("cargo:rustc-link-lib=dl");
}
