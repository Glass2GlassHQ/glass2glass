// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use crate::annexb::BitWriter;
use crate::flacparse::{crc16, crc8};
use crate::mathf;

pub(crate) const MAX_LPC_ORDER: usize = 32;
pub(crate) const MAX_PARTITION_ORDER: u32 = 15;
pub(crate) const MAX_COEFFICIENT_PRECISION: u32 = 15;
const MAX_FIXED_ORDER: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FlacCoding {
    pub(crate) block_size: u16,
    pub(crate) mid_side_stereo: bool,
    pub(crate) max_lpc_order: usize,
    // `None` picks the precision from the block size and the sample width
    pub(crate) coefficient_precision: Option<u32>,
    pub(crate) min_partition_order: u32,
    pub(crate) max_partition_order: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FlacShape {
    pub(crate) sample_rate: u32,
    pub(crate) channels: u8,
    pub(crate) bits_per_sample: u32,
}

// Rice parameters of one partition order, whose bit count is an upper bound
#[derive(Debug)]
struct RiceCoding {
    partition_order: u32,
    parameters: Vec<u32>,
    parameter_bits: u32,
    bit_count: u64,
}

#[derive(Debug)]
struct LpcCoefficients {
    // the first coefficient multiplies the most recent sample
    values: Vec<i32>,
    precision: u32,
    shift: u32,
}

#[derive(Debug)]
struct Residual {
    values: Vec<i32>,
    rice: RiceCoding,
}

#[derive(Debug)]
enum Prediction {
    Constant,
    Verbatim,
    Fixed {
        order: usize,
        residual: Residual,
    },
    Lpc {
        coefficients: LpcCoefficients,
        residual: Residual,
    },
}

#[derive(Debug)]
struct Subframe {
    samples: Vec<i32>,
    bits_per_sample: u32,
    wasted_bits: u32,
    prediction: Prediction,
}

impl Subframe {
    fn bit_count(&self) -> u64 {
        let sample_bits = u64::from(self.bits_per_sample);
        let predicted = |order: usize, residual: &Residual| {
            order as u64 * sample_bits + residual.rice.bit_count
        };
        match &self.prediction {
            Prediction::Constant => sample_bits,
            Prediction::Verbatim => self.samples.len() as u64 * sample_bits,
            Prediction::Fixed { order, residual } => predicted(*order, residual),
            Prediction::Lpc {
                coefficients,
                residual,
            } => {
                let order = coefficients.values.len();
                predicted(order, residual)
                    + LPC_PARAMETER_BITS
                    + order as u64 * u64::from(coefficients.precision)
            }
        }
    }

    fn write(&self, writer: &mut BitWriter) {
        const FIXED_TYPE: u32 = 0b00_1000;
        const LPC_TYPE: u32 = 0b10_0000;
        let kind = match &self.prediction {
            Prediction::Constant => 0,
            Prediction::Verbatim => 1,
            Prediction::Fixed { order, .. } => FIXED_TYPE | *order as u32,
            Prediction::Lpc { coefficients, .. } => {
                LPC_TYPE | (coefficients.values.len() as u32 - 1)
            }
        };
        writer.write_bit(0);
        writer.write_bits(kind, 6);
        writer.write_bit(u32::from(self.wasted_bits > 0));
        if self.wasted_bits > 0 {
            write_unary(writer, self.wasted_bits - 1);
        }
        match &self.prediction {
            Prediction::Constant => self.write_samples(1, writer),
            Prediction::Verbatim => self.write_samples(self.samples.len(), writer),
            Prediction::Fixed { order, residual } => {
                self.write_samples(*order, writer);
                write_residual(residual, *order, writer);
            }
            Prediction::Lpc {
                coefficients,
                residual,
            } => {
                let order = coefficients.values.len();
                self.write_samples(order, writer);
                writer.write_bits(coefficients.precision - 1, 4);
                writer.write_bits(coefficients.shift, 5);
                for &value in &coefficients.values {
                    writer.write_bits(value as u32, coefficients.precision);
                }
                write_residual(residual, order, writer);
            }
        }
    }

    fn write_samples(&self, count: usize, writer: &mut BitWriter) {
        for &sample in &self.samples[..count] {
            writer.write_bits(sample as u32, self.bits_per_sample);
        }
    }
}

const LPC_PARAMETER_BITS: u64 = 4 + 5;

fn write_unary(writer: &mut BitWriter, zeros: u32) {
    for _ in 0..zeros {
        writer.write_bit(0);
    }
    writer.write_bit(1);
}

fn zigzag(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)) as u32
}

fn write_residual(residual: &Residual, order: usize, writer: &mut BitWriter) {
    let rice = &residual.rice;
    writer.write_bits(u32::from(rice.parameter_bits == WIDE_PARAMETER_BITS), 2);
    writer.write_bits(rice.partition_order, 4);
    let block_size = residual.values.len() + order;
    let partition_len = block_size >> rice.partition_order;
    let mut start = 0;
    for (index, &parameter) in rice.parameters.iter().enumerate() {
        let end = (index + 1) * partition_len - order;
        writer.write_bits(parameter, rice.parameter_bits);
        for &value in &residual.values[start..end] {
            let folded = zigzag(value);
            write_unary(writer, folded >> parameter);
            writer.write_bits(folded, parameter);
        }
        start = end;
    }
}

const NARROW_PARAMETER_BITS: u32 = 4;
const WIDE_PARAMETER_BITS: u32 = 5;

impl RiceCoding {
    fn choose(residual: &[i32], order: usize, shape: FlacShape, coding: &FlacCoding) -> Self {
        let block_size = residual.len() + order;
        let mut finest = coding.max_partition_order.min(block_size.trailing_zeros());
        while finest > 0 && block_size >> finest <= order {
            finest -= 1;
        }
        let coarsest = coding.min_partition_order.min(finest);
        // 16-bit streams keep to the parameter width every decoder reads
        let parameter_bits = if shape.bits_per_sample > 16 {
            WIDE_PARAMETER_BITS
        } else {
            NARROW_PARAMETER_BITS
        };
        // all ones is the escape code
        let largest_parameter = (1 << parameter_bits) - 2;

        let finest_len = block_size >> finest;
        let mut sums: Vec<u64> = Vec::with_capacity(1 << finest);
        let mut start = 0;
        for index in 0..1usize << finest {
            let end = (index + 1) * finest_len - order;
            sums.push(
                residual[start..end]
                    .iter()
                    .map(|&value| u64::from(zigzag(value)))
                    .sum(),
            );
            start = end;
        }

        let mut best: Option<RiceCoding> = None;
        for partition_order in (coarsest..=finest).rev() {
            if partition_order < finest {
                sums = sums.chunks(2).map(|pair| pair.iter().sum()).collect();
            }
            let partition_len = block_size >> partition_order;
            let mut bit_count = 2 + 4;
            let mut parameters = Vec::with_capacity(sums.len());
            for (index, &sum) in sums.iter().enumerate() {
                let count = partition_len - if index == 0 { order } else { 0 };
                let (parameter, bits) = rice_parameter(sum, count as u64, largest_parameter);
                parameters.push(parameter);
                bit_count += u64::from(parameter_bits) + bits;
            }
            if best.as_ref().is_none_or(|best| bit_count < best.bit_count) {
                best = Some(RiceCoding {
                    partition_order,
                    parameters,
                    parameter_bits,
                    bit_count,
                });
            }
        }
        best.expect("at least one partition order")
    }
}

// the parameter that codes `count` folded residuals adding up to `sum` in the fewest bits, with those bits
fn rice_parameter(sum: u64, count: u64, largest: u32) -> (u32, u64) {
    let mean = sum / count.max(1);
    let near = mean.checked_ilog2().unwrap_or(0);
    let bits = |parameter: u32| count * u64::from(parameter + 1) + (sum >> parameter);
    (near.saturating_sub(1)..=near + 1)
        .map(|parameter| parameter.min(largest))
        .map(|parameter| (parameter, bits(parameter)))
        .min_by_key(|&(_, bits)| bits)
        .expect("three candidate parameters")
}

fn fixed_residual(samples: &[i32], order: usize) -> Vec<i32> {
    let mut residual = samples.to_vec();
    for _ in 0..order {
        for index in (1..residual.len()).rev() {
            residual[index] -= residual[index - 1];
        }
        residual.remove(0);
    }
    residual
}

fn fixed_prediction(samples: &[i32], shape: FlacShape, coding: &FlacCoding) -> Prediction {
    let max_order = MAX_FIXED_ORDER.min(samples.len() - 1);
    let (order, values) = (0..=max_order)
        .map(|order| (order, fixed_residual(samples, order)))
        .min_by_key(|(order, residual)| {
            // every order is compared over the same samples
            residual[max_order - order..]
                .iter()
                .map(|value| u64::from(value.unsigned_abs()))
                .sum::<u64>()
        })
        .expect("order 0 is always a candidate");
    let rice = RiceCoding::choose(&values, order, shape, coding);
    Prediction::Fixed {
        order,
        residual: Residual { values, rice },
    }
}

// a Tukey window with half of its length tapered
pub(crate) fn analysis_window(len: usize) -> Vec<f64> {
    let taper = len / 4;
    (0..len)
        .map(|index| {
            let from_edge = index.min(len - 1 - index);
            if from_edge >= taper {
                return 1.0;
            }
            let angle = core::f64::consts::PI * from_edge as f64 / taper as f64;
            0.5 - 0.5 * mathf::cos(angle)
        })
        .collect()
}

// one predictor per order up to `max_order`, with the energy of its error over the windowed block
struct Predictor {
    coefficients: Vec<f64>,
    error: f64,
}

fn levinson_durbin(autocorrelation: &[f64]) -> Vec<Predictor> {
    let max_order = autocorrelation.len() - 1;
    let mut predictors: Vec<Predictor> = Vec::with_capacity(max_order);
    let mut coefficients: Vec<f64> = Vec::with_capacity(max_order);
    let mut error = autocorrelation[0];
    for order in 0..max_order {
        if error <= 0.0 {
            break;
        }
        let predicted: f64 = coefficients
            .iter()
            .enumerate()
            .map(|(lag, coefficient)| coefficient * autocorrelation[order - lag])
            .sum();
        let reflection = (autocorrelation[order + 1] - predicted) / error;
        let previous = coefficients.clone();
        for (coefficient, mirrored) in coefficients.iter_mut().zip(previous.iter().rev()) {
            *coefficient -= reflection * mirrored;
        }
        coefficients.push(reflection);
        error *= 1.0 - reflection * reflection;
        predictors.push(Predictor {
            coefficients: coefficients.clone(),
            error,
        });
    }
    predictors
}

fn autocorrelation(samples: &[i32], window: &[f64], max_order: usize) -> Vec<f64> {
    let windowed: Vec<f64> = samples
        .iter()
        .zip(window)
        .map(|(&sample, weight)| f64::from(sample) * weight)
        .collect();
    (0..=max_order)
        .map(|lag| {
            windowed[lag..]
                .iter()
                .zip(&windowed)
                .map(|(later, earlier)| later * earlier)
                .sum()
        })
        .collect()
}

fn default_precision(block_size: usize, bits_per_sample: u32) -> u32 {
    if bits_per_sample > 16 {
        return match block_size {
            0..=384 => 13,
            385..=1152 => 14,
            _ => 15,
        };
    }
    match block_size {
        0..=192 => 7,
        193..=384 => 8,
        385..=576 => 9,
        577..=1152 => 10,
        1153..=2304 => 11,
        2305..=4608 => 12,
        _ => 13,
    }
}

impl LpcCoefficients {
    fn quantize(coefficients: &[f64], precision: u32) -> Option<Self> {
        const MAX_SHIFT: i32 = 15;
        let largest = coefficients
            .iter()
            .fold(0.0f64, |largest, value| largest.max(value.abs()));
        if largest == 0.0 || !largest.is_finite() {
            return None;
        }
        const EXPONENT_BIAS: i32 = 1023;
        let exponent = ((largest.to_bits() >> 52) & 0x7FF) as i32 - EXPONENT_BIAS;
        let shift = (precision as i32 - 2 - exponent).min(MAX_SHIFT);
        // decoders treat a negative shift as an error
        let shift = u32::try_from(shift).ok()?;
        let limit = (1i64 << (precision - 1)) - 1;
        let mut error = 0.0;
        let values = coefficients
            .iter()
            .map(|coefficient| {
                error += coefficient * f64::from(1u32 << shift);
                let rounded = mathf::round_to_i64(error).clamp(-limit - 1, limit);
                error -= rounded as f64;
                rounded as i32
            })
            .collect();
        Some(Self {
            values,
            precision,
            shift,
        })
    }

    // `None` when a residual is wider than the 32 bits decoders give it
    fn residual(&self, samples: &[i32]) -> Option<Vec<i32>> {
        let order = self.values.len();
        samples
            .windows(order + 1)
            .map(|window| {
                let (history, sample) = window.split_at(order);
                let sum: i64 = self
                    .values
                    .iter()
                    .zip(history.iter().rev())
                    .map(|(&coefficient, &sample)| i64::from(coefficient) * i64::from(sample))
                    .sum();
                let residual = i64::from(sample[0]) - (sum >> self.shift);
                i32::try_from(residual)
                    .ok()
                    .filter(|&residual| residual != i32::MIN)
            })
            .collect()
    }
}

fn lpc_prediction(
    samples: &[i32],
    bits_per_sample: u32,
    window: &[f64],
    shape: FlacShape,
    coding: &FlacCoding,
) -> Option<Prediction> {
    let max_order = coding.max_lpc_order.min(samples.len() - 1);
    if max_order == 0 {
        return None;
    }
    let precision = coding
        .coefficient_precision
        .unwrap_or_else(|| default_precision(samples.len(), shape.bits_per_sample));
    let predictors = levinson_durbin(&autocorrelation(samples, window, max_order));
    let estimated_bits = |predictor: &Predictor| {
        let order = predictor.coefficients.len();
        let residual_count = (samples.len() - order) as f64;
        // the entropy of a Laplacian residual with this error energy
        let half_ln2_squared = 0.5 * core::f64::consts::LN_2 * core::f64::consts::LN_2;
        let variance = half_ln2_squared * predictor.error / samples.len() as f64;
        let bits_per_residual = (0.5 * mathf::log2(variance)).max(0.0);
        bits_per_residual * residual_count + order as f64 * f64::from(precision + bits_per_sample)
    };
    let best = predictors
        .iter()
        .min_by(|a, b| estimated_bits(a).total_cmp(&estimated_bits(b)))?;
    let order_bits = best.coefficients.len().ilog2();
    // decoders sum 16-bit predictions in 32 bits
    let precision = if shape.bits_per_sample <= 16 {
        precision.min(32 - bits_per_sample - order_bits)
    } else {
        precision
    };
    let coefficients = LpcCoefficients::quantize(&best.coefficients, precision)?;
    let values = coefficients.residual(samples)?;
    let rice = RiceCoding::choose(&values, coefficients.values.len(), shape, coding);
    Some(Prediction::Lpc {
        coefficients,
        residual: Residual { values, rice },
    })
}

fn choose_subframe(
    samples: &[i32],
    bits_per_sample: u32,
    window: &[f64],
    shape: FlacShape,
    coding: &FlacCoding,
) -> Subframe {
    let subframe = |samples: Vec<i32>, wasted_bits: u32, prediction: Prediction| Subframe {
        samples,
        bits_per_sample: bits_per_sample - wasted_bits,
        wasted_bits,
        prediction,
    };
    if samples.iter().all(|&sample| sample == samples[0]) {
        return subframe(samples.to_vec(), 0, Prediction::Constant);
    }
    let wasted_bits = samples
        .iter()
        .fold(0, |bits, &sample| bits | sample)
        .trailing_zeros();
    let samples: Vec<i32> = samples.iter().map(|sample| sample >> wasted_bits).collect();
    let predictions = [
        Some(fixed_prediction(&samples, shape, coding)),
        lpc_prediction(
            &samples,
            bits_per_sample - wasted_bits,
            window,
            shape,
            coding,
        ),
    ];
    predictions.into_iter().flatten().fold(
        subframe(samples.clone(), wasted_bits, Prediction::Verbatim),
        |best, prediction| {
            let candidate = subframe(samples.clone(), wasted_bits, prediction);
            if candidate.bit_count() < best.bit_count() {
                candidate
            } else {
                best
            }
        },
    )
}

// the channel assignment code with the subframes it stands for
fn choose_subframes(
    channels: &[Vec<i32>],
    window: &[f64],
    shape: FlacShape,
    coding: &FlacCoding,
) -> (u32, Vec<Subframe>) {
    const LEFT_SIDE: u32 = 8;
    const SIDE_RIGHT: u32 = 9;
    const MID_SIDE: u32 = 10;
    let choose = |samples: &[i32], bits: u32| choose_subframe(samples, bits, window, shape, coding);
    let bits = shape.bits_per_sample;
    let ([left, right], true) = (channels, coding.mid_side_stereo) else {
        let subframes = channels.iter().map(|samples| choose(samples, bits));
        return (u32::from(shape.channels) - 1, subframes.collect());
    };
    let combine = |combined: fn(i32, i32) -> i32| -> Vec<i32> {
        left.iter()
            .zip(right)
            .map(|(&left, &right)| combined(left, right))
            .collect()
    };
    let mid = choose(&combine(|left, right| (left + right) >> 1), bits);
    let side = choose(&combine(|left, right| left - right), bits + 1);
    let (left, right) = (choose(left, bits), choose(right, bits));
    let independent = u32::from(shape.channels) - 1;
    let candidates = [
        (independent, left.bit_count() + right.bit_count()),
        (LEFT_SIDE, left.bit_count() + side.bit_count()),
        (SIDE_RIGHT, side.bit_count() + right.bit_count()),
        (MID_SIDE, mid.bit_count() + side.bit_count()),
    ];
    let assignment = candidates
        .into_iter()
        .min_by_key(|&(_, bits)| bits)
        .map_or(independent, |(assignment, _)| assignment);
    let subframes = match assignment {
        LEFT_SIDE => [left, side],
        SIDE_RIGHT => [side, right],
        MID_SIDE => [mid, side],
        _ => [left, right],
    };
    (assignment, Vec::from(subframes))
}

// a header field whose value is either in its code or in bytes after the frame number
struct HeaderCode {
    code: u32,
    trailing: Option<(u32, u32)>,
}

fn block_size_code(block_size: u32) -> HeaderCode {
    let plain = |code| HeaderCode {
        code,
        trailing: None,
    };
    match block_size {
        192 => plain(1),
        576 | 1152 | 2304 | 4608 => plain(2 + (block_size / 576).ilog2()),
        256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 => plain(block_size.ilog2()),
        1..=256 => HeaderCode {
            code: 6,
            trailing: Some((block_size - 1, 8)),
        },
        _ => HeaderCode {
            code: 7,
            trailing: Some((block_size - 1, 16)),
        },
    }
}

const RATE_FROM_STREAMINFO: u32 = 0;

fn sample_rate_code(sample_rate: u32) -> HeaderCode {
    const NAMED_RATES: [u32; 11] = [
        88_200, 176_400, 192_000, 8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
    ];
    if let Some(index) = NAMED_RATES.iter().position(|&rate| rate == sample_rate) {
        return HeaderCode {
            code: index as u32 + 1,
            trailing: None,
        };
    }
    let (code, trailing) = if sample_rate.is_multiple_of(1000) && sample_rate / 1000 <= 0xFF {
        (12, Some((sample_rate / 1000, 8)))
    } else if sample_rate <= 0xFFFF {
        (13, Some((sample_rate, 16)))
    } else if sample_rate.is_multiple_of(10) && sample_rate / 10 <= 0xFFFF {
        (14, Some((sample_rate / 10, 16)))
    } else {
        (RATE_FROM_STREAMINFO, None)
    };
    HeaderCode { code, trailing }
}

fn sample_size_code(bits_per_sample: u32) -> u32 {
    match bits_per_sample {
        8 => 1,
        12 => 2,
        16 => 4,
        20 => 5,
        24 => 6,
        _ => 0,
    }
}

// the UTF-8 scheme carried on to seven bytes
fn write_coded_number(writer: &mut BitWriter, number: u64) {
    if number < 0x80 {
        writer.write_bits(number as u32, 8);
        return;
    }
    let bits = u64::BITS - number.leading_zeros();
    // a sequence of n bytes has 5n + 1 payload bits
    let len = (bits - 1).div_ceil(5);
    let lead_marker = (0xFF00u32 >> len) & 0xFF;
    writer.write_bits(lead_marker | (number >> (6 * (len - 1))) as u32, 8);
    for index in (0..len - 1).rev() {
        writer.write_bits(0x80 | ((number >> (6 * index)) & 0x3F) as u32, 8);
    }
}

// codes one block of `channels`, each `window.len()` samples long, as a fixed block size frame
pub(crate) fn encode_frame(
    channels: &[Vec<i32>],
    frame_number: u64,
    window: &[f64],
    shape: FlacShape,
    coding: &FlacCoding,
) -> Vec<u8> {
    const SYNC_FIXED_BLOCK_SIZE: u32 = 0xFFF8;
    let block_size = block_size_code(window.len() as u32);
    let sample_rate = sample_rate_code(shape.sample_rate);
    let (assignment, subframes) = choose_subframes(channels, window, shape, coding);

    let mut writer = BitWriter::default();
    writer.write_bits(SYNC_FIXED_BLOCK_SIZE, 16);
    writer.write_bits(block_size.code, 4);
    writer.write_bits(sample_rate.code, 4);
    writer.write_bits(assignment, 4);
    writer.write_bits(sample_size_code(shape.bits_per_sample), 3);
    writer.write_bit(0);
    write_coded_number(&mut writer, frame_number);
    for (value, bits) in [block_size.trailing, sample_rate.trailing]
        .into_iter()
        .flatten()
    {
        writer.write_bits(value, bits);
    }
    writer.write_bits(u32::from(crc8(writer.as_bytes())), 8);
    for subframe in &subframes {
        subframe.write(&mut writer);
    }
    writer.align_to_byte();
    let mut frame = writer.into_bytes();
    let footer = crc16(&frame);
    frame.extend_from_slice(&footer.to_be_bytes());
    frame
}

impl FlacCoding {
    // the RFC 9639 limits a decoder can count on when it joins a stream in the middle
    pub(crate) fn is_streamable(&self, sample_rate: u32) -> bool {
        const MAX_PARTITION_ORDER: u32 = 8;
        let (max_block_size, max_lpc_order) = if sample_rate <= 48_000 {
            (4608, 12)
        } else {
            (16384, MAX_LPC_ORDER)
        };
        self.block_size <= max_block_size
            && self.max_lpc_order <= max_lpc_order
            && self.max_partition_order <= MAX_PARTITION_ORDER
            && sample_rate_code(sample_rate).code != RATE_FROM_STREAMINFO
    }
}
