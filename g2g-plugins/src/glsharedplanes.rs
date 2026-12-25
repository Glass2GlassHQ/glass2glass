// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::sync::Weak;
use alloc::vec::Vec;
use core::ffi::c_void;
use std::os::fd::{AsFd, BorrowedFd, IntoRawFd};

use g2g_core::memory::OwnedVulkanTexture;
use g2g_core::{g2g_error, G2gError, HardwareError};
use glow::HasContext;

use crate::glnv12::has_16_bit_textures;
use crate::sharedplanes::{duplicate, GpuIdentity, SharedPlane, SharedPlanes};

const REQUIRED_EXTENSIONS: [&str; 4] = [
    "GL_EXT_memory_object",
    "GL_EXT_memory_object_fd",
    "GL_EXT_semaphore",
    "GL_EXT_semaphore_fd",
];

const DEVICE_UUID_EXT: u32 = 0x9597;
const DRIVER_UUID_EXT: u32 = 0x9598;
const DEDICATED_MEMORY_OBJECT_EXT: u32 = 0x9581;
const HANDLE_TYPE_OPAQUE_FD_EXT: u32 = 0x9586;
const LAYOUT_SHADER_READ_ONLY_EXT: u32 = 0x9591;

macro_rules! entry_points {
    ($($field:ident = $name:literal : fn($($argument:ty),*);)*) => {
        #[derive(Debug, Clone, Copy)]
        struct EntryPoints {
            $($field: unsafe extern "system" fn($($argument),*),)*
        }

        impl EntryPoints {
            /// # Safety
            /// `loader` must resolve entry points of a context with [`REQUIRED_EXTENSIONS`].
            unsafe fn load(loader: &dyn Fn(&str) -> *const c_void) -> Result<Self, String> {
                Ok(Self {
                    $($field: {
                        let entry = loader($name);
                        if entry.is_null() {
                            return Err(alloc::format!("the OpenGL driver has no {}", $name));
                        }
                        // SAFETY: the extension specifies this signature for the entry point.
                        unsafe {
                            core::mem::transmute::<
                                *const c_void,
                                unsafe extern "system" fn($($argument),*),
                            >(entry)
                        }
                    },)*
                })
            }
        }
    };
}

entry_points! {
    get_unsigned_byte = "glGetUnsignedBytevEXT": fn(u32, *mut u8);
    get_unsigned_byte_indexed = "glGetUnsignedBytei_vEXT": fn(u32, u32, *mut u8);
    create_memory_objects = "glCreateMemoryObjectsEXT": fn(i32, *mut u32);
    memory_object_parameter = "glMemoryObjectParameterivEXT": fn(u32, u32, *const i32);
    import_memory_fd = "glImportMemoryFdEXT": fn(u32, u64, u32, i32);
    texture_storage_from_memory = "glTexStorageMem2DEXT": fn(u32, i32, u32, i32, i32, u32, u64);
    delete_memory_objects = "glDeleteMemoryObjectsEXT": fn(i32, *const u32);
    generate_semaphores = "glGenSemaphoresEXT": fn(i32, *mut u32);
    import_semaphore_fd = "glImportSemaphoreFdEXT": fn(u32, u32, i32);
    wait_semaphore = "glWaitSemaphoreEXT": fn(u32, u32, *const u32, u32, *const u32, *const u32);
    delete_semaphores = "glDeleteSemaphoresEXT": fn(i32, *const u32);
}

/// # Safety
/// The GL context `loader` resolves entry points for must be current.
unsafe fn load(
    gl: &glow::Context,
    loader: &dyn Fn(&str) -> *const c_void,
) -> Result<EntryPoints, String> {
    if let Some(missing) = REQUIRED_EXTENSIONS
        .iter()
        .find(|&&extension| !gl.supported_extensions().contains(extension))
    {
        return Err(alloc::format!("the OpenGL driver has no {missing}"));
    }
    if !has_16_bit_textures(gl) {
        return Err("the OpenGL driver has no 16-bit textures for 10-bit video".into());
    }
    // SAFETY: the extensions were found above.
    unsafe { EntryPoints::load(loader) }
}

/// # Safety
/// The GL context `loader` resolves entry points for must be current.
pub(crate) unsafe fn gl_gpu_identity(
    loader: &dyn Fn(&str) -> *const c_void,
) -> Result<GpuIdentity, String> {
    let mut identity = GpuIdentity {
        device_uuid: Default::default(),
        driver_uuid: Default::default(),
    };
    // SAFETY: the caller guarantees the current context, and GL writes 16 bytes per UUID.
    unsafe {
        let gl = glow::Context::from_loader_function(loader);
        let entry_points = load(&gl, loader)?;
        (entry_points.get_unsigned_byte_indexed)(
            DEVICE_UUID_EXT,
            0,
            identity.device_uuid.as_mut_ptr(),
        );
        (entry_points.get_unsigned_byte)(DRIVER_UUID_EXT, identity.driver_uuid.as_mut_ptr());
    }
    Ok(identity)
}

fn gl_error() -> G2gError {
    G2gError::Hardware(HardwareError::Other)
}

#[derive(Debug)]
struct ImportedPlane {
    texture: glow::Texture,
    memory: u32,
}

#[derive(Debug)]
struct ImportedPlanes {
    images: Weak<()>,
    planes: [ImportedPlane; 2],
    ready: Option<ImportedSemaphore>,
}

#[derive(Debug)]
struct ImportedSemaphore {
    imported_from: Weak<()>,
    semaphore: u32,
}

#[derive(Debug)]
struct DrawnFrame {
    drawn: glow::Fence,
    _frame: OwnedVulkanTexture,
}

/// The decoded pictures one GL context has imported.
#[derive(Debug)]
pub(crate) struct GlSharedPlanes {
    entry_points: EntryPoints,
    imported: Vec<ImportedPlanes>,
    // vulkan writes a picture again once its frame is dropped, so frames stay until GL has read them
    in_flight: Vec<DrawnFrame>,
}

impl GlSharedPlanes {
    /// # Safety
    /// `gl` and `loader` must be of the current GL context.
    pub(crate) unsafe fn new(
        gl: &glow::Context,
        loader: &dyn Fn(&str) -> *const c_void,
    ) -> Result<Self, G2gError> {
        // SAFETY: forwarded from the caller.
        let entry_points = unsafe { load(gl, loader) }.map_err(|reason| {
            g2g_error!(
                g2g_core::log::Target::category("GlVideoRenderer"),
                "cannot draw decoded pictures without a copy: {reason}"
            );
            G2gError::UnsupportedDomain
        })?;
        Ok(Self {
            entry_points,
            imported: Vec::new(),
            in_flight: Vec::new(),
        })
    }

    /// # Safety
    /// The GL context of `new` must be current.
    unsafe fn import_plane(
        &self,
        gl: &glow::Context,
        plane: &SharedPlane,
        [eight_bit, sixteen_bit]: [u32; 2],
    ) -> Result<ImportedPlane, G2gError> {
        let internal_format = if plane.is_16_bit() {
            sixteen_bit
        } else {
            eight_bit
        };
        let (width, height) = plane.size();
        let fd = duplicate(plane.memory.as_fd())?;
        let is_dedicated = 1;
        let mut memory = 0;
        // SAFETY: the caller guarantees the context. The fd is the plane's memory of
        // `memory_size` bytes, exported from an image of this size and format.
        unsafe {
            (self.entry_points.create_memory_objects)(1, &mut memory);
            (self.entry_points.memory_object_parameter)(
                memory,
                DEDICATED_MEMORY_OBJECT_EXT,
                &is_dedicated,
            );
            (self.entry_points.import_memory_fd)(
                memory,
                plane.memory_size,
                HANDLE_TYPE_OPAQUE_FD_EXT,
                fd.into_raw_fd(),
            );
            let texture = gl.create_texture().map_err(|_| gl_error())?;
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
            for (parameter, value) in [
                (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, parameter, value as i32);
            }
            (self.entry_points.texture_storage_from_memory)(
                glow::TEXTURE_2D,
                1,
                internal_format,
                width as i32,
                height as i32,
                memory,
                0,
            );
            Ok(ImportedPlane { texture, memory })
        }
    }

    /// # Safety
    /// The GL context of `new` must be current.
    unsafe fn import_semaphore(&self, fd: BorrowedFd<'_>) -> Result<u32, G2gError> {
        let fd = duplicate(fd)?;
        let mut semaphore = 0;
        // SAFETY: the caller guarantees the context, and the fd is an exported Vulkan semaphore.
        unsafe {
            (self.entry_points.generate_semaphores)(1, &mut semaphore);
            (self.entry_points.import_semaphore_fd)(
                semaphore,
                HANDLE_TYPE_OPAQUE_FD_EXT,
                fd.into_raw_fd(),
            );
        }
        Ok(semaphore)
    }

    /// The luma and chroma textures of `frame`, ready to be sampled.
    ///
    /// # Safety
    /// The GL context of `new` must be current.
    pub(crate) unsafe fn textures(
        &mut self,
        gl: &glow::Context,
        frame: &SharedPlanes,
    ) -> Result<[glow::Texture; 2], G2gError> {
        // SAFETY: forwarded from the caller. The layout is the one the decoder's copy ends in.
        unsafe {
            self.release_drawn(gl);
            let images = frame.images_token();
            let index = match self
                .imported
                .iter()
                .position(|imported| imported.images.ptr_eq(&images))
            {
                Some(index) => index,
                None => {
                    // errors of the host's own calls stay queued until they are read
                    while gl.get_error() != glow::NO_ERROR {}
                    let [luma, chroma] = &frame.planes;
                    let planes = [
                        self.import_plane(gl, luma, [glow::R8, glow::R16])?,
                        self.import_plane(gl, chroma, [glow::RG8, glow::RG16])?,
                    ];
                    self.imported.push(ImportedPlanes {
                        images,
                        planes,
                        ready: None,
                    });
                    let error = gl.get_error();
                    if error != glow::NO_ERROR {
                        g2g_error!(
                            g2g_core::log::Target::category("GlVideoRenderer"),
                            "OpenGL cannot import a decoded picture, error {error:#x}"
                        );
                        let refused = self.imported.pop().expect("pushed above");
                        self.delete(gl, refused);
                        return Err(gl_error());
                    }
                    self.imported.len() - 1
                }
            };
            let textures = self.imported[index]
                .planes
                .each_ref()
                .map(|plane| plane.texture);
            if frame.take_ready_wait() {
                let token = frame.ready_token();
                let current = self.imported[index]
                    .ready
                    .take_if(|ready| ready.imported_from.ptr_eq(&token));
                let ready = match current {
                    Some(ready) => ready,
                    None => ImportedSemaphore {
                        semaphore: self.import_semaphore(frame.ready_fd())?,
                        imported_from: token,
                    },
                };
                let names = textures.map(|texture| texture.0.get());
                let layouts = [LAYOUT_SHADER_READ_ONLY_EXT; 2];
                (self.entry_points.wait_semaphore)(
                    ready.semaphore,
                    0,
                    core::ptr::null(),
                    names.len() as u32,
                    names.as_ptr(),
                    layouts.as_ptr(),
                );
                if let Some(replaced) = self.imported[index].ready.replace(ready) {
                    (self.entry_points.delete_semaphores)(1, &replaced.semaphore);
                }
            }
            Ok(textures)
        }
    }

    /// Keep `frame` until the draw calls issued so far have run.
    ///
    /// # Safety
    /// The GL context of `new` must be current.
    pub(crate) unsafe fn hold_until_drawn(
        &mut self,
        gl: &glow::Context,
        frame: &OwnedVulkanTexture,
    ) -> Result<(), G2gError> {
        // SAFETY: forwarded from the caller.
        let drawn = unsafe { gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0) }
            .map_err(|_| gl_error())?;
        self.in_flight.push(DrawnFrame {
            drawn,
            _frame: frame.clone(),
        });
        Ok(())
    }

    /// # Safety
    /// The GL context of `new` must be current.
    unsafe fn release_drawn(&mut self, gl: &glow::Context) {
        // SAFETY: forwarded from the caller.
        unsafe {
            self.in_flight.retain(|frame| {
                let state = gl.client_wait_sync(frame.drawn, glow::SYNC_FLUSH_COMMANDS_BIT, 0);
                let is_drawn =
                    state == glow::ALREADY_SIGNALED || state == glow::CONDITION_SATISFIED;
                if is_drawn {
                    gl.delete_sync(frame.drawn);
                }
                !is_drawn
            });
            while let Some(index) = self
                .imported
                .iter()
                .position(|imported| imported.images.strong_count() == 0)
            {
                let gone = self.imported.swap_remove(index);
                self.delete(gl, gone);
            }
        }
    }

    /// # Safety
    /// The GL context of `new` must be current.
    unsafe fn delete(&self, gl: &glow::Context, imported: ImportedPlanes) {
        // SAFETY: forwarded from the caller.
        unsafe {
            for plane in imported.planes {
                gl.delete_texture(plane.texture);
                (self.entry_points.delete_memory_objects)(1, &plane.memory);
            }
            if let Some(ready) = imported.ready {
                (self.entry_points.delete_semaphores)(1, &ready.semaphore);
            }
        }
    }

    /// # Safety
    /// The GL context of `new` must be current.
    pub(crate) unsafe fn destroy(mut self, gl: &glow::Context) {
        // SAFETY: forwarded from the caller.
        unsafe {
            gl.finish();
            for frame in self.in_flight.drain(..) {
                gl.delete_sync(frame.drawn);
            }
            while let Some(imported) = self.imported.pop() {
                self.delete(gl, imported);
            }
        }
    }
}

#[cfg(all(test, feature = "gl-sink"))]
mod tests {
    use alloc::vec;
    use core::num::NonZeroU32;

    use g2g_core::{Caps, Dim, Interlace, MemoryDomain, PixelAspect, Rate, RawVideoFormat};

    use super::*;
    use crate::glnv12::{GlTarget, GlVideoRenderer};
    use crate::headlessgl::{headless_context, Headless, HeadlessApi};
    use crate::videoscale::ScaleMethod;
    use crate::vulkanvideo::{
        extract_av1_sequence_header, extract_h264_parameter_sets, extract_h265_parameter_sets,
        to_std_av1_seq_header, to_std_h265_params, DecodedTexture, MultiCodecDecodeDevice,
        Nv12Frame, TextureOutput, VulkanVideoCodec, VulkanVideoDevice,
    };

    const H264: &[u8] = include_bytes!("../tests/fixtures/h264_640x480_bframes.h264");
    const H265_10_BIT: &[u8] = include_bytes!("../tests/fixtures/h265_640x480_main10.hevc");
    const AV1: &[u8] = include_bytes!("../tests/fixtures/av1_640x480.obu");
    const SIZE: (u32, u32) = (640, 480);

    struct Decoded {
        shared: Vec<DecodedTexture>,
        system: Vec<Nv12Frame>,
    }

    type Decode = fn(&VulkanVideoDevice) -> Decoded;

    fn decode_h264(device: &VulkanVideoDevice) -> Decoded {
        let sets = extract_h264_parameter_sets(H264).unwrap();
        let session = device.create_h264_session(&sets, SIZE.0, SIZE.1).unwrap();
        let mut to_shared = device.create_h264_dpb_decoder_gpu(&session, &sets).unwrap();
        to_shared.set_texture_output(TextureOutput::SharedPlanes);
        let (_, shared) = to_shared.decode_push_to_textures(H264).unwrap();
        let session = device.create_h264_session(&sets, SIZE.0, SIZE.1).unwrap();
        let mut to_system = device.create_h264_dpb_decoder(&session, &sets).unwrap();
        let (_, mut system) = to_system.decode_push_meta(H264).unwrap();
        system.extend(to_system.decode_flush().unwrap());
        Decoded { shared, system }
    }

    fn decode_h265(device: &VulkanVideoDevice) -> Decoded {
        let sets = extract_h265_parameter_sets(H265_10_BIT).unwrap();
        let std = to_std_h265_params(&sets);
        let session = device.create_h265_session(&std, SIZE.0, SIZE.1).unwrap();
        let mut to_shared = device.create_h265_dpb_decoder_gpu(&session, &sets).unwrap();
        to_shared.set_texture_output(TextureOutput::SharedPlanes);
        let (_, shared) = to_shared.decode_push_to_textures(H265_10_BIT).unwrap();
        let session = device.create_h265_session(&std, SIZE.0, SIZE.1).unwrap();
        let mut to_system = device.create_h265_dpb_decoder(&session, &sets).unwrap();
        let (_, mut system) = to_system.decode_push_meta(H265_10_BIT).unwrap();
        system.extend(to_system.decode_flush().unwrap());
        Decoded { shared, system }
    }

    fn decode_av1(device: &VulkanVideoDevice) -> Decoded {
        let header = extract_av1_sequence_header(AV1).unwrap();
        let std = to_std_av1_seq_header(&header);
        let session = device.create_av1_session(&std, SIZE.0, SIZE.1).unwrap();
        let mut to_shared = device
            .create_av1_dpb_decoder_gpu(&session, &header)
            .unwrap();
        to_shared.set_texture_output(TextureOutput::SharedPlanes);
        let shared = to_shared.decode_display_to_textures(AV1).unwrap();
        let session = device.create_av1_session(&std, SIZE.0, SIZE.1).unwrap();
        let mut to_system = device.create_av1_dpb_decoder(&session, &header).unwrap();
        let system = to_system.decode_display(AV1).unwrap();
        Decoded { shared, system }
    }

    struct Canvas {
        gl: glow::Context,
        renderer: GlVideoRenderer,
        framebuffer: NonZeroU32,
        size: (u32, u32),
    }

    impl Canvas {
        fn new(
            gl: glow::Context,
            loader: impl Fn(&str) -> *const c_void + 'static,
            size: (u32, u32),
        ) -> Self {
            // SAFETY: the test made the context current on this thread.
            let framebuffer = unsafe {
                let color = gl.create_texture().unwrap();
                gl.bind_texture(glow::TEXTURE_2D, Some(color));
                gl.tex_storage_2d(
                    glow::TEXTURE_2D,
                    1,
                    glow::RGBA8,
                    size.0 as i32,
                    size.1 as i32,
                );
                let framebuffer = gl.create_framebuffer().unwrap();
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
                gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::TEXTURE_2D,
                    Some(color),
                    0,
                );
                framebuffer.0
            };
            let mut renderer = GlVideoRenderer::new(loader);
            renderer.set_scale_method(ScaleMethod::Lanczos);
            Self {
                gl,
                renderer,
                framebuffer,
                size,
            }
        }

        fn draw(&mut self, frame: &MemoryDomain) -> Vec<u8> {
            let (width, height) = self.size;
            let target = GlTarget {
                framebuffer: self.framebuffer.get(),
                width,
                height,
                flip_y: false,
                bits_per_channel: 8,
            };
            let mut pixels = vec![0; (width * height * 4) as usize];
            // SAFETY: the context is current and `pixels` holds the whole framebuffer.
            unsafe {
                self.renderer.draw(frame, target).unwrap();
                self.gl.bind_framebuffer(
                    glow::FRAMEBUFFER,
                    Some(glow::NativeFramebuffer(self.framebuffer)),
                );
                self.gl.read_pixels(
                    0,
                    0,
                    width as i32,
                    height as i32,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(Some(&mut pixels)),
                );
                assert_eq!(self.gl.get_error(), glow::NO_ERROR);
            }
            pixels
        }
    }

    fn caps(format: RawVideoFormat) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Fixed(SIZE.0),
            height: Dim::Fixed(SIZE.1),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        }
    }

    fn loader() -> impl Fn(&str) -> *const c_void {
        let egl = crate::egl_library::load().expect("loaded once already");
        move |entry: &str| {
            egl.get_proc_address(entry)
                .map_or(core::ptr::null(), |entry| entry as *const c_void)
        }
    }

    // decodes the clip again and again, so each round writes into the images of the one before
    fn assert_draws_reused_images(name: &str, egl: &Headless, device: &VulkanVideoDevice) {
        const ROUNDS: usize = 4;
        const PICTURES_PER_DRAWN_ONE: usize = 3;
        let expected = decode_h264(device).system;
        let sets = extract_h264_parameter_sets(H264).unwrap();
        let session = device.create_h264_session(&sets, SIZE.0, SIZE.1).unwrap();
        let mut decoder = device.create_h264_dpb_decoder_gpu(&session, &sets).unwrap();
        decoder.set_texture_output(TextureOutput::SharedPlanes);
        let mut canvas = Canvas::new(egl.gl(), loader(), SIZE);
        canvas
            .renderer
            .configure(&caps(RawVideoFormat::Nv12))
            .unwrap();
        let mut images: Vec<Weak<()>> = Vec::new();
        for round in 0..ROUNDS {
            let (_, pictures) = decoder.decode_push_to_textures(H264).unwrap();
            for (index, (picture, system)) in pictures.into_iter().zip(&expected).enumerate() {
                let DecodedTexture::Shared(planes) = picture else {
                    panic!("{name} round {round} picture {index} is not shared");
                };
                let token = planes.images_token();
                if !images.iter().any(|seen| seen.ptr_eq(&token)) {
                    images.push(token);
                }
                if (index + round) % PICTURES_PER_DRAWN_ONE != 0 {
                    continue;
                }
                let shared = MemoryDomain::VulkanTexture(planes.into_frame_memory());
                let bytes = system.clone().into_data();
                let system = MemoryDomain::System(g2g_core::memory::SystemSlice::from_boxed(bytes));
                let drawn = canvas.draw(&shared);
                assert!(drawn == canvas.draw(&system), "{name} {round} {index}");
            }
        }
        // frames stay in flight until the next draw notices their fence
        assert!(
            images.len() <= expected.len() + 2,
            "{name}: {} images for {} pictures in {ROUNDS} rounds",
            images.len(),
            expected.len()
        );
        // SAFETY: the context is still current.
        unsafe { canvas.renderer.destroy() };
    }

    fn assert_draws_the_system_pictures(name: &str, egl: &Headless, decoded: Decoded) {
        let Decoded { shared, system } = decoded;
        assert!(shared.len() > 1, "{name} decoded {} pictures", shared.len());
        assert_eq!(shared.len(), system.len(), "{name}");
        let mut canvases = [SIZE, (900, 500)].map(|size| Canvas::new(egl.gl(), loader(), size));
        for (index, (shared, system)) in shared.into_iter().zip(system).enumerate() {
            let DecodedTexture::Shared(planes) = shared else {
                panic!("{name} picture {index} is not shared");
            };
            let format = planes.format();
            let bytes = system.into_data();
            assert_eq!(planes.read_back().unwrap()[..], bytes[..], "{name} {index}");
            let shared = MemoryDomain::VulkanTexture(planes.into_frame_memory());
            let system = MemoryDomain::System(g2g_core::memory::SystemSlice::from_boxed(bytes));
            for canvas in &mut canvases {
                canvas.renderer.configure(&caps(format)).unwrap();
                let drawn = canvas.draw(&shared);
                let uploaded = canvas.draw(&system);
                assert!(drawn == uploaded, "{name} {index} at {:?}", canvas.size);
                assert!(drawn == canvas.draw(&shared), "{name} {index} drawn again");
            }
        }
        for canvas in canvases {
            // SAFETY: the context is still current.
            unsafe { canvas.renderer.destroy() };
        }
    }

    #[test]
    fn decoded_pictures_draw_as_their_system_memory_copies() {
        let _gpu = crate::GPU_TEST_LOCK.blocking_lock();
        let _egl = crate::EGL_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for api in [HeadlessApi::GlEs3, HeadlessApi::DesktopCore32] {
            let Ok((egl, _)) = headless_context(api) else {
                std::eprintln!("skipping {api:?}: no context");
                continue;
            };
            // SAFETY: the headless context is current on this thread.
            let opened = unsafe { MultiCodecDecodeDevice::open_for_gl(loader()) };
            let device = match opened {
                Ok(device) => device,
                Err(error) => {
                    std::eprintln!("skipping {api:?}: {error}");
                    continue;
                }
            };
            let decode: [(VulkanVideoCodec, Decode); 3] = [
                (VulkanVideoCodec::H264, decode_h264),
                (VulkanVideoCodec::H265, decode_h265),
                (VulkanVideoCodec::Av1, decode_av1),
            ];
            for (codec, decode) in decode {
                let name = alloc::format!("{codec:?} on {api:?}");
                match device.for_codec(codec) {
                    Some(on_codec) => {
                        assert_draws_the_system_pictures(&name, &egl, decode(&on_codec));
                        if codec == VulkanVideoCodec::H264 {
                            assert_draws_reused_images(&name, &egl, &on_codec);
                        }
                        std::eprintln!("compared {name}");
                    }
                    None => std::eprintln!("skipping {name}: the GPU does not decode it"),
                }
            }
        }
    }
}
