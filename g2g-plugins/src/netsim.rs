// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::ToString;

use g2g_core::log::{short_type_name, Target};
use g2g_core::metrics::monotonic_ns;
use g2g_core::{
    g2g_error, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, Frame, G2gError,
    MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::random::{next_unit, seeded_state};

const NANOS_PER_MILLI: f64 = 1_000_000.0;
const BITS_PER_KILOBIT: f64 = 1000.0;
const UNLIMITED: i64 = -1;
const MAX_SETTING: i64 = i32::MAX as i64;
// a delayed buffer goes out on the first tick past its time
const TICK_INTERVAL_NS: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DelayDistribution {
    Uniform,
    Normal,
    Gamma,
}

impl DelayDistribution {
    const ALL: [Self; 3] = [Self::Uniform, Self::Normal, Self::Gamma];

    fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Normal => "normal",
            Self::Gamma => "gamma",
        }
    }
}

fn standard_normal(state: &mut u32) -> f64 {
    // Box and Muller's transform of two uniform draws
    let radius = (-2.0 * next_unit(state).ln()).sqrt();
    let angle = core::f64::consts::TAU * next_unit(state);
    radius * angle.cos()
}

fn standard_gamma(shape: f64, state: &mut u32) -> f64 {
    // Marsaglia and Tsang's rejection method, for a shape of at least 1 and a scale of 1
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let normal = standard_normal(state);
        let cube_root = 1.0 + c * normal;
        if cube_root <= 0.0 {
            continue;
        }
        let v = cube_root.powi(3);
        let accepted = 0.5 * normal * normal + d * (1.0 - v + v.ln());
        if next_unit(state).ln() < accepted {
            return d * v;
        }
    }
}

/// Drops, duplicates, delays and rate-limits packets, gst's `netsim`.
///
/// A one-input fan-in, because the runner's tick reaches only a fan-in arm and a
/// delayed packet has to leave while no other one arrives.
///
/// # Example
///
/// ```no_run
/// use g2g_core::{MultiInputElement, PropValue};
/// use g2g_plugins::netsim::NetSim;
///
/// // gst-launch equivalent: netsim drop-probability=0.02
/// let mut network = NetSim::new();
/// network.set_property("drop-probability", PropValue::Double(0.02)).unwrap();
/// ```
#[derive(Debug)]
pub struct NetSim {
    min_delay_ms: i64,
    max_delay_ms: i64,
    delay_distribution: DelayDistribution,
    delay_probability: f64,
    drop_probability: f64,
    duplicate_probability: f64,
    drop_packets: u32,
    max_kbps: i64,
    max_bucket_kilobits: i64,
    allow_reordering: bool,
    seed: u32,
    random_state: u32,
    configured: Option<Caps>,
    // keyed by the time each packet goes out and its place in the input
    delayed: BTreeMap<(u64, u64), Frame>,
    packets_accepted: u64,
    bucket_bits: f64,
    bucket_filled_at_ns: Option<u64>,
}

impl Default for NetSim {
    fn default() -> Self {
        Self::new()
    }
}

impl NetSim {
    pub fn new() -> Self {
        Self {
            min_delay_ms: 200,
            max_delay_ms: 400,
            delay_distribution: DelayDistribution::Uniform,
            delay_probability: 0.0,
            drop_probability: 0.0,
            duplicate_probability: 0.0,
            drop_packets: 0,
            max_kbps: UNLIMITED,
            max_bucket_kilobits: UNLIMITED,
            allow_reordering: true,
            seed: 0,
            random_state: seeded_state(0),
            configured: None,
            delayed: BTreeMap::new(),
            packets_accepted: 0,
            bucket_bits: 0.0,
            bucket_filled_at_ns: None,
        }
    }

    fn happens(&mut self, probability: f64) -> bool {
        probability > 0.0 && next_unit(&mut self.random_state) <= probability
    }

    fn draw_delay_ns(&mut self) -> u64 {
        // the central 95% of a normal distribution is within this many deviations of the mean
        const NORMAL_95_PERCENT: f64 = 1.96;
        // the shape gst has for a wireless network, and the value 95% of its draws are under
        const GAMMA_SHAPE: f64 = 1.25;
        const GAMMA_95_PERCENT: f64 = 3.464_038;
        let low = self.min_delay_ms as f64;
        let span = (self.max_delay_ms - self.min_delay_ms) as f64;
        let state = &mut self.random_state;
        let delay_ms = match self.delay_distribution {
            DelayDistribution::Uniform => low + span * next_unit(state),
            DelayDistribution::Normal => {
                low + span / 2.0 + standard_normal(state) * span / (2.0 * NORMAL_95_PERCENT)
            }
            DelayDistribution::Gamma => {
                low + standard_gamma(GAMMA_SHAPE, state) * span / GAMMA_95_PERCENT
            }
        };
        (delay_ms.max(0.0) * NANOS_PER_MILLI) as u64
    }

    fn fits_the_rate(&mut self, frame: &Frame, now_ns: u64) -> Result<bool, G2gError> {
        if self.max_bucket_kilobits == UNLIMITED {
            return Ok(true);
        }
        let capacity = self.max_bucket_kilobits as f64 * BITS_PER_KILOBIT;
        let filled_at_ns = self.bucket_filled_at_ns.replace(now_ns).unwrap_or(now_ns);
        let elapsed_ms = now_ns.saturating_sub(filled_at_ns) as f64 / NANOS_PER_MILLI;
        // a kilobit per second is a bit per millisecond
        let refill = match self.max_kbps {
            UNLIMITED => capacity,
            kbps => elapsed_ms * kbps as f64,
        };
        self.bucket_bits = (self.bucket_bits + refill).min(capacity);
        let bytes = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?;
        let bits = bytes.len() as f64 * f64::from(u8::BITS);
        if bits > self.bucket_bits {
            return Ok(false);
        }
        self.bucket_bits -= bits;
        Ok(true)
    }

    async fn send(
        &mut self,
        frame: Frame,
        now_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let mut due_ns = now_ns;
        if self.happens(self.delay_probability) {
            due_ns = now_ns.saturating_add(self.draw_delay_ns());
        }
        if !self.allow_reordering {
            let last_due_ns = self.delayed.keys().next_back().map_or(0, |(due, _)| *due);
            due_ns = due_ns.max(last_due_ns);
        }
        if due_ns <= now_ns {
            out.push(PipelinePacket::DataFrame(frame)).await?;
            return Ok(());
        }
        self.delayed.insert((due_ns, self.packets_accepted), frame);
        self.packets_accepted += 1;
        Ok(())
    }

    async fn accept(
        &mut self,
        mut frame: Frame,
        now_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if !self.fits_the_rate(&frame, now_ns)? {
            return Ok(());
        }
        if self.drop_packets > 0 {
            self.drop_packets -= 1;
            return Ok(());
        }
        if self.happens(self.drop_probability) {
            return Ok(());
        }
        if self.happens(self.duplicate_probability) {
            frame.domain.make_shareable();
            self.send(frame.share(), now_ns, out).await?;
        }
        self.send(frame, now_ns, out).await
    }

    async fn release(&mut self, until_ns: u64, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(next) = self.delayed.first_entry() {
            if next.key().0 > until_ns {
                break;
            }
            out.push(PipelinePacket::DataFrame(next.remove())).await?;
        }
        Ok(())
    }

    /// [`process`](MultiInputElement::process) with "now" passed in, for a caller
    /// that times the delays off its own clock.
    pub async fn handle(
        &mut self,
        packet: PipelinePacket,
        now_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        match packet {
            PipelinePacket::Tick => self.release(now_ns, out).await,
            PipelinePacket::DataFrame(frame) => {
                self.release(now_ns, out).await?;
                self.accept(frame, now_ns, out).await
            }
            PipelinePacket::Flush => {
                self.delayed.clear();
                out.push(PipelinePacket::Flush).await.map(|_| ())
            }
            // the runner sends the merged Eos after this returns
            PipelinePacket::Eos => self.release(u64::MAX, out).await,
            PipelinePacket::CapsChanged(caps) => {
                self.release(u64::MAX, out).await?;
                self.configured = Some(caps.clone());
                out.push(PipelinePacket::CapsChanged(caps))
                    .await
                    .map(|_| ())
            }
            other => {
                self.release(u64::MAX, out).await?;
                out.push(other).await.map(|_| ())
            }
        }
    }
}

impl MultiInputElement for NetSim {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_count(&self) -> usize {
        1
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn output_follows_input(&self) -> Option<usize> {
        Some(0)
    }

    fn tick_interval_ns(&self) -> Option<u64> {
        Some(TICK_INTERVAL_NS)
    }

    fn configure_pipeline(
        &mut self,
        _input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        if self.min_delay_ms > self.max_delay_ms {
            g2g_error!(
                Target::category(short_type_name::<Self>()),
                "min-delay {} is over max-delay {}",
                self.min_delay_ms,
                self.max_delay_ms
            );
            return Err(G2gError::NotConfigured);
        }
        self.configured = Some(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        self.configured.clone().ok_or(G2gError::NotConfigured)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Network simulator",
            "Filter/Network",
            "Drops, duplicates, delays and rate-limits packets",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        NETSIM_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "min-delay" => {
                let delay_ms = integer(&value, i64::from(i32::MIN))?;
                if self.configured.is_some() && delay_ms > self.max_delay_ms {
                    return Err(PropError::Value);
                }
                self.min_delay_ms = delay_ms;
            }
            "max-delay" => {
                let delay_ms = integer(&value, i64::from(i32::MIN))?;
                if self.configured.is_some() && delay_ms < self.min_delay_ms {
                    return Err(PropError::Value);
                }
                self.max_delay_ms = delay_ms;
            }
            "delay-distribution" => {
                let wanted = value.as_str().ok_or(PropError::Type)?;
                self.delay_distribution = DelayDistribution::ALL
                    .into_iter()
                    .find(|distribution| distribution.name() == wanted)
                    .ok_or(PropError::Value)?;
            }
            "delay-probability" => self.delay_probability = probability(&value)?,
            "drop-probability" => self.drop_probability = probability(&value)?,
            "duplicate-probability" => self.duplicate_probability = probability(&value)?,
            "drop-packets" => self.drop_packets = unsigned(&value)?,
            "max-kbps" => self.max_kbps = integer(&value, UNLIMITED)?,
            "max-bucket-size" => {
                self.max_bucket_kilobits = integer(&value, UNLIMITED)?;
                self.bucket_bits = self.max_bucket_kilobits as f64 * BITS_PER_KILOBIT;
            }
            "allow-reordering" => {
                self.allow_reordering = value.as_bool().ok_or(PropError::Type)?;
            }
            "seed" => {
                self.seed = unsigned(&value)?;
                self.random_state = seeded_state(self.seed);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "min-delay" => PropValue::Int(self.min_delay_ms),
            "max-delay" => PropValue::Int(self.max_delay_ms),
            "delay-distribution" => PropValue::Str(self.delay_distribution.name().to_string()),
            "delay-probability" => PropValue::Double(self.delay_probability),
            "drop-probability" => PropValue::Double(self.drop_probability),
            "duplicate-probability" => PropValue::Double(self.duplicate_probability),
            "drop-packets" => PropValue::Uint(u64::from(self.drop_packets)),
            "max-kbps" => PropValue::Int(self.max_kbps),
            "max-bucket-size" => PropValue::Int(self.max_bucket_kilobits),
            "allow-reordering" => PropValue::Bool(self.allow_reordering),
            "seed" => PropValue::Uint(u64::from(self.seed)),
            _ => return None,
        })
    }

    fn process<'a>(
        &'a mut self,
        _input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(self.handle(packet, monotonic_ns(), out))
    }
}

fn integer(value: &PropValue, lowest: i64) -> Result<i64, PropError> {
    let number = value.as_int().ok_or(PropError::Type)?;
    (lowest..=MAX_SETTING)
        .contains(&number)
        .then_some(number)
        .ok_or(PropError::Value)
}

fn unsigned(value: &PropValue) -> Result<u32, PropError> {
    u32::try_from(value.as_uint().ok_or(PropError::Type)?).map_err(|_| PropError::Value)
}

fn probability(value: &PropValue) -> Result<f64, PropError> {
    let probability = value.as_double().ok_or(PropError::Type)?;
    (0.0..=1.0)
        .contains(&probability)
        .then_some(probability)
        .ok_or(PropError::Value)
}

static NETSIM_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "min-delay",
        PropKind::Int,
        "smallest delay of a delayed packet, in milliseconds, a negative one delays by nothing",
    )
    .with_range("-2147483648", "2147483647")
    .with_default("200"),
    PropertySpec::new(
        "max-delay",
        PropKind::Int,
        "largest delay of a delayed packet, in milliseconds. 5% of the normal and gamma delays are outside the range",
    )
    .with_range("-2147483648", "2147483647")
    .with_default("400"),
    PropertySpec::new(
        "delay-distribution",
        PropKind::Str,
        "how the delays spread between min-delay and max-delay",
    )
    .with_enum_values("uniform | normal | gamma")
    .with_default("uniform"),
    PropertySpec::new(
        "delay-probability",
        PropKind::Double,
        "chance a packet is delayed",
    )
    .with_range("0", "1")
    .with_default("0"),
    PropertySpec::new(
        "drop-probability",
        PropKind::Double,
        "chance a packet is dropped",
    )
    .with_range("0", "1")
    .with_default("0"),
    PropertySpec::new(
        "duplicate-probability",
        PropKind::Double,
        "chance a packet is sent twice",
    )
    .with_range("0", "1")
    .with_default("0"),
    PropertySpec::new(
        "drop-packets",
        PropKind::Uint,
        "drop this many of the next packets, counting down to 0",
    )
    .with_range("0", "4294967295")
    .with_default("0"),
    PropertySpec::new(
        "max-kbps",
        PropKind::Int,
        "kilobits per second let through, -1 for no limit. Read when max-bucket-size is set",
    )
    .with_range("-1", "2147483647")
    .with_default("-1"),
    PropertySpec::new(
        "max-bucket-size",
        PropKind::Int,
        "kilobits let through in one burst, -1 for no limit. A packet over what is left is dropped",
    )
    .with_range("-1", "2147483647")
    .with_default("-1"),
    PropertySpec::new(
        "allow-reordering",
        PropKind::Bool,
        "let a packet with a shorter delay overtake the ones before it",
    )
    .with_default("true"),
    PropertySpec::new(
        "seed",
        PropKind::Uint,
        "seed of the random choices, a run with the same seed and input repeats them",
    )
    .with_range("0", "4294967295")
    .with_default("0"),
];
