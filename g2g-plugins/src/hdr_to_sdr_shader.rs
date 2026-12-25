// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::String;

use g2g_core::{Colorimetry, LumaCoefficients, TransferCharacteristics};

use crate::colorspace::{
    gamut_matrix, pq_to_nits, ToneMap, BT709_CURVE, HLG_A, HLG_B, HLG_C, HLG_DISPLAY_PEAK_NITS,
    HLG_OETF_BREAK, HLG_SYSTEM_GAMMA, PQ_C1, PQ_C2, PQ_C3, PQ_M1, PQ_M2, PQ_PEAK_NITS,
    REFERENCE_WHITE_NITS,
};
use crate::hdr_to_sdr::HdrSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShaderLanguage {
    #[cfg(feature = "gl-render")]
    Glsl,
    #[cfg(feature = "wgpu-sink")]
    Wgsl,
}

// how a shading language spells what GLSL and WGSL write differently
struct Spelling {
    declare_scalar: &'static str,
    declare_vector: &'static str,
    vector: &'static str,
}

impl ShaderLanguage {
    fn spelling(self) -> Spelling {
        match self {
            #[cfg(feature = "gl-render")]
            ShaderLanguage::Glsl => Spelling {
                declare_scalar: "float",
                declare_vector: "vec3",
                vector: "vec3",
            },
            #[cfg(feature = "wgpu-sink")]
            ShaderLanguage::Wgsl => Spelling {
                declare_scalar: "let",
                declare_vector: "let",
                vector: "vec3<f32>",
            },
        }
    }

    fn vector_function(self, name: &str, parameter: &str) -> String {
        match self {
            #[cfg(feature = "gl-render")]
            ShaderLanguage::Glsl => format!("vec3 {name}(vec3 {parameter})"),
            #[cfg(feature = "wgpu-sink")]
            ShaderLanguage::Wgsl => format!("fn {name}({parameter}: vec3<f32>) -> vec3<f32>"),
        }
    }
}

// a shader's floats are 32 bits, and its literals need a decimal point or an exponent
fn literal(value: f64) -> String {
    format!("({:?})", value as f32)
}

// the shader text that turns the expression `rgb` into what the target shows
pub(crate) struct ShaderColour {
    pub(crate) functions: String,
    pub(crate) rgb: String,
}

impl ShaderColour {
    pub(crate) fn new(source: Option<HdrSource>, language: ShaderLanguage, rgb: &str) -> Self {
        match source {
            Some(source) => Self {
                functions: hdr_to_sdr_functions(source, language),
                rgb: format!("hdr_to_sdr({rgb})"),
            },
            None => Self {
                functions: String::new(),
                rgb: rgb.into(),
            },
        }
    }
}

// defines `hdr_to_sdr`, from nonlinear HDR RGB to nonlinear BT.709 RGB. light 1.0 is reference white
fn hdr_to_sdr_functions(source: HdrSource, language: ShaderLanguage) -> String {
    let Spelling {
        declare_scalar: scalar,
        declare_vector: vector,
        vector: vec3,
    } = language.spelling();
    let source_light = match source.colorimetry.transfer {
        TransferCharacteristics::Hlg => {
            let weights = LumaCoefficients::BT2020_NCL;
            format!(
                "\
    {vector} scene = mix(
        clamped * clamped / 3.0,
        (exp((clamped - {c}) / {a}) + {b}) / 12.0,
        step({vec3}({oetf_break}), clamped)
    );
    {scalar} luminance = dot(scene, {vec3}({kr:?}, {kg:?}, {kb:?}));
    {vector} light = scene * pow(luminance, {gain_exponent}) * {display_peak};
",
                a = literal(HLG_A),
                b = literal(HLG_B),
                c = literal(HLG_C),
                oetf_break = literal(HLG_OETF_BREAK),
                kr = weights.kr,
                kg = weights.kg(),
                kb = weights.kb,
                gain_exponent = literal(HLG_SYSTEM_GAMMA - 1.0),
                display_peak = literal(HLG_DISPLAY_PEAK_NITS / REFERENCE_WHITE_NITS),
            )
        }
        _ => format!("    {vector} light = pq_to_light(clamped);\n"),
    };
    let tone_mapped = match ToneMap::new(source.peak_nits) {
        Some(tone_map) => tone_map_statements(&tone_map, language),
        None => format!("    {vector} toned = light;\n"),
    };
    let [red, green, blue] =
        gamut_matrix(source.colorimetry.primaries, Colorimetry::BT709.primaries)
            .expect("the primaries of every known set invert")
            .map(|[r, g, b]| format!("dot({vec3}({r:?}, {g:?}, {b:?}), toned)"));
    format!(
        "\
{pq_to_light} {{
    {vector} encoded = pow(signal, {vec3}({inverse_m2}));
    return pow(
        max(encoded - {c1}, {vec3}(0.0)) / ({c2} - {c3} * encoded),
        {vec3}({inverse_m1})
    ) * {pq_peak};
}}
{hdr_to_sdr} {{
    {vector} clamped = clamp(signal, {vec3}(0.0), {vec3}(1.0));
{source_light}{tone_mapped}\
    {vector} shown = clamp(
        {vec3}(
            {red},
            {green},
            {blue}
        ),
        {vec3}(0.0),
        {vec3}(1.0)
    );
    return mix(
        {slope} * shown,
        {alpha} * pow(shown, {vec3}({exponent})) - {offset},
        step({vec3}({linear_break}), shown)
    );
}}
",
        pq_to_light = language.vector_function("pq_to_light", "signal"),
        hdr_to_sdr = language.vector_function("hdr_to_sdr", "signal"),
        inverse_m1 = literal(1.0 / PQ_M1),
        inverse_m2 = literal(1.0 / PQ_M2),
        c1 = literal(PQ_C1),
        c2 = literal(PQ_C2),
        c3 = literal(PQ_C3),
        pq_peak = literal(PQ_PEAK_NITS / REFERENCE_WHITE_NITS),
        slope = literal(BT709_CURVE.slope),
        alpha = literal(BT709_CURVE.alpha),
        exponent = literal(BT709_CURVE.exponent),
        offset = literal(BT709_CURVE.alpha - 1.0),
        linear_break = literal(BT709_CURVE.linear_break),
    )
}

fn tone_map_statements(tone_map: &ToneMap, language: ShaderLanguage) -> String {
    let Spelling {
        declare_scalar: scalar,
        declare_vector: vector,
        vector: vec3,
    } = language.spelling();
    // light below the knee clamps `rise` to 0, where the gain is knee light over knee light
    format!(
        "\
    {scalar} brightest = max(light.r, max(light.g, light.b));
    {scalar} powered = pow(brightest * {white}, {m1});
    {scalar} brightest_signal = pow(({c1} + {c2} * powered) / (1.0 + {c3} * powered), {m2});
    {scalar} rise = clamp((brightest_signal / {peak_signal} - {knee}) / {above_knee}, 0.0, 1.0);
    {scalar} square = rise * rise;
    {scalar} cube = square * rise;
    {scalar} rolled = (2.0 * cube - 3.0 * square + 1.0) * {knee}
        + (cube - 2.0 * square + rise) * {above_knee}
        + (3.0 * square - 2.0 * cube) * {maximum_luminance};
    {scalar} mapped = pq_to_light({vec3}(rolled * {peak_signal})).r;
    {vector} toned = light * (mapped / max(brightest, {knee_light}));
",
        white = literal(REFERENCE_WHITE_NITS / PQ_PEAK_NITS),
        m1 = literal(PQ_M1),
        m2 = literal(PQ_M2),
        c1 = literal(PQ_C1),
        c2 = literal(PQ_C2),
        c3 = literal(PQ_C3),
        peak_signal = literal(tone_map.peak_signal),
        knee = literal(tone_map.knee_start),
        above_knee = literal(1.0 - tone_map.knee_start),
        maximum_luminance = literal(tone_map.maximum_luminance),
        knee_light =
            literal(pq_to_nits(tone_map.knee_start * tone_map.peak_signal) / REFERENCE_WHITE_NITS),
    )
}
