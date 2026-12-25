// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;

use glow::HasContext;

use crate::glnv12::{
    bytemuck_cast, dither_noise, link_program, make_texture, sub_image, QuadProgram,
    DESKTOP_FRAGMENT_PRELUDE, DESKTOP_VERTEX_PRELUDE, VERTEX_SHADER,
};
use crate::videoscale::LanczosTable;

// texelFetch needs GLSL ES 3.00
const ES3_VERTEX_PRELUDE: &str = "#version 300 es
#define attribute in
#define varying out
";
// sampler2D is lowp by default in GLSL ES, too coarse for the weights
const ES3_FRAGMENT_PRELUDE: &str = "#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
#define varying in
out vec4 g2g_frag_color;
";

// GLES gained float render targets in 3.2, and has them before that with either extension
const FLOAT_TARGET_EXTENSIONS: [&str; 2] = [
    "GL_EXT_color_buffer_half_float",
    "GL_EXT_color_buffer_float",
];
const GLES_WITH_FLOAT_TARGETS: (u32, u32) = (3, 2);
// GLES 2 drivers can have the half float extension without the texelFetch the shaders call
const GLES_WITH_TEXEL_FETCH: u32 = 3;

// lanczos lobes overshoot 0..1, so the picture between two passes needs a float texture
pub(crate) fn can_draw_lanczos(gl: &glow::Context) -> bool {
    let version = gl.version();
    if !version.is_embedded {
        return true;
    }
    if version.major < GLES_WITH_TEXEL_FETCH {
        return false;
    }
    (version.major, version.minor) >= GLES_WITH_FLOAT_TARGETS
        || FLOAT_TARGET_EXTENSIONS
            .iter()
            .any(|&extension| gl.supported_extensions().contains(extension))
}

// the table layout is `LanczosTable`'s
const LANCZOS_SUM: &str = "\
uniform sampler2D picture_tex;
uniform sampler2D table_tex;
uniform float u_dither_step;
varying vec2 v_uv;

vec4 picture_value(int index, ivec2 at);

float table_value(int index) {
    int row_length = textureSize(table_tex, 0).x;
    return texelFetch(table_tex, ivec2(index % row_length, index / row_length), 0).r;
}

vec4 lanczos_sum(int scaled, int last, ivec2 at) {
    int taps = int(table_value(1));
    int entry = 2 + scaled * (taps + 1);
    int first = int(table_value(entry));
    vec4 sum = vec4(0.0);
    for (int tap = 0; tap < taps; tap++) {
        sum += table_value(entry + 1 + tap) * picture_value(clamp(first + tap, 0, last), at);
    }
    return sum;
}
";

fn fragment_lanczos_columns() -> String {
    format!(
        "{LANCZOS_SUM}
vec4 picture_value(int index, ivec2 at) {{
    return clamp(texelFetch(picture_tex, ivec2(index, at.y), 0), 0.0, 1.0);
}}

void main() {{
    ivec2 size = textureSize(picture_tex, 0);
    int length = int(table_value(0));
    ivec2 at = ivec2(v_uv * vec2(float(length), float(size.y)));
    g2g_frag_color = lanczos_sum(at.x, size.x - 1, at);
}}
"
    )
}

fn fragment_lanczos_rows() -> String {
    format!(
        "{LANCZOS_SUM}
vec4 picture_value(int index, ivec2 at) {{
    return texelFetch(picture_tex, ivec2(at.x, index), 0);
}}

void main() {{
    ivec2 size = textureSize(picture_tex, 0);
    int length = int(table_value(0));
    ivec2 at = ivec2(v_uv * vec2(float(size.x), float(length)));
    vec4 shown = clamp(lanczos_sum(at.y, size.y - 1, at), 0.0, 1.0);
{dither_noise}    g2g_frag_color = vec4(shown.rgb + (noise - 0.5) * u_dither_step, shown.a);
}}
",
        dither_noise = dither_noise(),
    )
}

#[derive(Debug)]
pub(crate) struct LanczosPass {
    program: glow::Program,
    pos_loc: u32,
    uv_loc: u32,
    flip_y_loc: Option<glow::UniformLocation>,
    picture_loc: Option<glow::UniformLocation>,
    table_loc: Option<glow::UniformLocation>,
    dither_step_loc: Option<glow::UniformLocation>,
}

impl LanczosPass {
    /// # Safety
    /// A GL context must be current.
    unsafe fn build(
        gl: &glow::Context,
        fragment: &str,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (vertex_prelude, fragment_prelude) = if gl.version().is_embedded {
            (ES3_VERTEX_PRELUDE, ES3_FRAGMENT_PRELUDE)
        } else {
            (DESKTOP_VERTEX_PRELUDE, DESKTOP_FRAGMENT_PRELUDE)
        };
        // SAFETY: the caller guarantees a current GL context.
        unsafe {
            let program = link_program(
                gl,
                &(String::from(vertex_prelude) + VERTEX_SHADER),
                &(String::from(fragment_prelude) + fragment),
            )?;
            let attribute = |name| {
                gl.get_attrib_location(program, name)
                    .ok_or_else(|| format!("the lanczos program has no {name}"))
            };
            Ok(Self {
                program,
                pos_loc: attribute("a_pos")?,
                uv_loc: attribute("a_uv")?,
                flip_y_loc: gl.get_uniform_location(program, "u_flip_y"),
                picture_loc: gl.get_uniform_location(program, "picture_tex"),
                table_loc: gl.get_uniform_location(program, "table_tex"),
                dither_step_loc: gl.get_uniform_location(program, "u_dither_step"),
            })
        }
    }

    /// Select the program and its textures for the quad it returns.
    ///
    /// # Safety
    /// The GL context the pass was built in must be current.
    pub(crate) unsafe fn bind(
        &self,
        gl: &glow::Context,
        picture: glow::Texture,
        table: glow::Texture,
        dither_step: f32,
    ) -> QuadProgram<'_> {
        // SAFETY: forwarded from the caller.
        unsafe {
            gl.use_program(Some(self.program));
            gl.uniform_1_f32(self.dither_step_loc.as_ref(), dither_step);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(picture));
            gl.uniform_1_i32(self.picture_loc.as_ref(), 0);
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(table));
            gl.uniform_1_i32(self.table_loc.as_ref(), 1);
        }
        QuadProgram {
            pos_loc: self.pos_loc,
            uv_loc: self.uv_loc,
            flip_y_loc: self.flip_y_loc.as_ref(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct FloatPicture {
    pub(crate) texture: glow::Texture,
    pub(crate) framebuffer: glow::Framebuffer,
}

impl FloatPicture {
    /// # Safety
    /// A GL context must be current. The new framebuffer stays bound.
    unsafe fn build(
        gl: &glow::Context,
        (width, height): (u32, u32),
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // SAFETY: the caller guarantees a current GL context.
        unsafe {
            let texture = make_texture(
                gl,
                glow::RGBA16F,
                glow::RGBA,
                glow::HALF_FLOAT,
                width,
                height,
            )?;
            let framebuffer = gl.create_framebuffer()?;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(texture),
                0,
            );
            let picture = Self {
                texture,
                framebuffer,
            };
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                picture.destroy(gl);
                return Err(format!("incomplete lanczos framebuffer, status {status:#x}").into());
            }
            Ok(picture)
        }
    }

    /// # Safety
    /// The GL context the picture was built in must be current.
    unsafe fn destroy(self, gl: &glow::Context) {
        // SAFETY: forwarded from the caller.
        unsafe {
            gl.delete_framebuffer(self.framebuffer);
            gl.delete_texture(self.texture);
        }
    }
}

/// # Safety
/// A GL context must be current.
unsafe fn table_texture(
    gl: &glow::Context,
    table: &LanczosTable,
) -> Result<glow::Texture, Box<dyn std::error::Error>> {
    // SAFETY: the caller guarantees the context, and the texels cover the texture.
    unsafe {
        let texture = make_texture(
            gl,
            glow::R32F,
            glow::RED,
            glow::FLOAT,
            table.width,
            table.height,
        )?;
        // GLES cannot filter R32F, and a linear filter there makes texelFetch return zeros
        for filter in [glow::TEXTURE_MIN_FILTER, glow::TEXTURE_MAG_FILTER] {
            gl.tex_parameter_i32(glow::TEXTURE_2D, filter, glow::NEAREST as i32);
        }
        sub_image(
            gl,
            texture,
            glow::RED,
            glow::FLOAT,
            table.width as usize,
            table.height as usize,
            bytemuck_cast(&table.texels),
        );
        Ok(texture)
    }
}

#[derive(Debug)]
pub(crate) struct SizedPasses {
    source_size: (u32, u32),
    scaled_size: (u32, u32),
    pub(crate) unscaled: FloatPicture,
    // scaled across, at the source's height
    pub(crate) scaled_columns: FloatPicture,
    pub(crate) across_table: glow::Texture,
    pub(crate) down_table: glow::Texture,
}

impl SizedPasses {
    /// # Safety
    /// A GL context must be current.
    unsafe fn build(
        gl: &glow::Context,
        source_size: (u32, u32),
        scaled_size: (u32, u32),
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // SAFETY: forwarded from the caller.
        unsafe {
            Ok(Self {
                source_size,
                scaled_size,
                unscaled: FloatPicture::build(gl, source_size)?,
                scaled_columns: FloatPicture::build(gl, (scaled_size.0, source_size.1))?,
                across_table: table_texture(gl, &LanczosTable::new(source_size.0, scaled_size.0))?,
                down_table: table_texture(gl, &LanczosTable::new(source_size.1, scaled_size.1))?,
            })
        }
    }

    /// # Safety
    /// The GL context the passes were built in must be current.
    unsafe fn destroy(self, gl: &glow::Context) {
        // SAFETY: forwarded from the caller.
        unsafe {
            self.unscaled.destroy(gl);
            self.scaled_columns.destroy(gl);
            gl.delete_texture(self.across_table);
            gl.delete_texture(self.down_table);
        }
    }
}

#[derive(Debug)]
pub(crate) struct LanczosPasses {
    pub(crate) columns: LanczosPass,
    pub(crate) rows: LanczosPass,
    pub(crate) sized: SizedPasses,
}

impl LanczosPasses {
    /// # Safety
    /// A GL context must be current.
    pub(crate) unsafe fn build(
        gl: &glow::Context,
        source_size: (u32, u32),
        scaled_size: (u32, u32),
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // SAFETY: forwarded from the caller.
        unsafe {
            Ok(Self {
                columns: LanczosPass::build(gl, &fragment_lanczos_columns())?,
                rows: LanczosPass::build(gl, &fragment_lanczos_rows())?,
                sized: SizedPasses::build(gl, source_size, scaled_size)?,
            })
        }
    }

    /// # Safety
    /// The GL context the passes were built in must be current.
    pub(crate) unsafe fn resize(
        &mut self,
        gl: &glow::Context,
        source_size: (u32, u32),
        scaled_size: (u32, u32),
    ) -> Result<(), Box<dyn std::error::Error>> {
        if (self.sized.source_size, self.sized.scaled_size) == (source_size, scaled_size) {
            return Ok(());
        }
        // SAFETY: forwarded from the caller.
        unsafe {
            let resized = SizedPasses::build(gl, source_size, scaled_size)?;
            core::mem::replace(&mut self.sized, resized).destroy(gl);
        }
        Ok(())
    }

    /// # Safety
    /// The GL context the passes were built in must be current.
    pub(crate) unsafe fn destroy(self, gl: &glow::Context) {
        // SAFETY: forwarded from the caller.
        unsafe {
            gl.delete_program(self.columns.program);
            gl.delete_program(self.rows.program);
            self.sized.destroy(gl);
        }
    }
}
