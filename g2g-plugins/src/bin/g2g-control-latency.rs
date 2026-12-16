// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;
use std::collections::HashSet;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use g2g_core::metrics::{LatencyHistogram, LatencySnapshot};
use g2g_core::runtime::{
    linear_graph, parse_chain, parse_source, GraphNode, GraphNodeRef, RunBuilder, SourceLoop,
};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError, OutputSink,
    PipelinePacket, PropValue, RawVideoFormat,
};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;
use g2g_plugins::remotewtcommand::{OperatorCommandReceiver, OperatorCommandSender};
use g2g_plugins::remotewtio::generate_certificate;
use g2g_plugins::remotewtsensor::{SensorReceiver, SensorSender};
use g2g_plugins::remotewtsink::RemoteWtSink;
use g2g_plugins::remotewtsrc::RemoteWtSrc;
use g2g_plugins::timestampburn::{decode, luma_samples, monotonic_ns, TimestampBurn};

const LINK_CAPACITY: usize = 2;
const STAMP_LEN: usize = 8;
const STAMP_SENSOR: u16 = 0;
const STAMP_COMMAND: u16 = 0;

fn usage() -> ! {
    eprintln!(
        "usage:\n  g2g-control-latency robot [--listen ADDR:PORT] [--passphrase TEXT] [--source ELEMENT] [--prepare CHAIN] \
         [--encode CHAIN] [--video-mode stream|stream-per-frame|datagrams] [--max-bitrate BPS] [--min-bitrate BPS] \
         [--congestion-control default|low-latency|throughput] [--sensor-interval-ms N]\n  \
         g2g-control-latency operator --connect quic://HOST:PORT --cert-hash HEX [--passphrase TEXT] [--decode CHAIN] \
         [--frames N] [--interval-ms N] [--warmup N] [--command-channel data|newest-wins]"
    );
    std::process::exit(2)
}

struct RobotArgs {
    listen: String,
    passphrase: Option<String>,
    source: String,
    prepare: String,
    encode: String,
    video_mode: String,
    max_bitrate: u64,
    min_bitrate: Option<u64>,
    congestion_control: String,
    sensor_interval: Option<Duration>,
}

struct OperatorArgs {
    connect: String,
    cert_hash: String,
    passphrase: Option<String>,
    decode: String,
    frames: u64,
    interval: Duration,
    warmup: u64,
    newest_wins_commands: bool,
}

fn flag_values(argv: impl Iterator<Item = String>) -> Vec<(String, String)> {
    let mut argv = argv;
    let mut pairs = Vec::new();
    while let Some(flag) = argv.next() {
        let Some(value) = argv.next() else { usage() };
        pairs.push((flag, value));
    }
    pairs
}

fn robot_args(argv: impl Iterator<Item = String>) -> RobotArgs {
    let mut args = RobotArgs {
        listen: String::from("0.0.0.0:4433"),
        passphrase: None,
        source: String::from("videotestsrc is-live=true"),
        prepare: String::from("video/x-raw,format=I420,width=1280,height=720,framerate=60/1"),
        encode: String::from("ffmpegenc backend=software bitrate=4000000"),
        video_mode: String::from("stream"),
        max_bitrate: 0,
        min_bitrate: None,
        congestion_control: String::from("default"),
        sensor_interval: None,
    };
    for (flag, value) in flag_values(argv) {
        match flag.as_str() {
            "--listen" => args.listen = value,
            "--passphrase" => args.passphrase = Some(value),
            "--source" => args.source = value,
            "--prepare" => args.prepare = value,
            "--encode" => args.encode = value,
            "--video-mode" => args.video_mode = value,
            "--max-bitrate" => args.max_bitrate = value.parse().unwrap_or_else(|_| usage()),
            "--min-bitrate" => args.min_bitrate = Some(value.parse().unwrap_or_else(|_| usage())),
            "--congestion-control" => args.congestion_control = value,
            "--sensor-interval-ms" => {
                args.sensor_interval = Some(Duration::from_millis(
                    value.parse().unwrap_or_else(|_| usage()),
                ))
            }
            _ => usage(),
        }
    }
    args
}

fn operator_args(argv: impl Iterator<Item = String>) -> OperatorArgs {
    let mut connect = None;
    let mut cert_hash = None;
    let mut args = OperatorArgs {
        connect: String::new(),
        cert_hash: String::new(),
        passphrase: None,
        decode: String::from("h264parse ! ffmpegdec thread-type=slice"),
        frames: 1200,
        interval: Duration::from_millis(100),
        // the first commands land while the decoder opens, which takes 100 to 300 ms on NVDEC
        warmup: 5,
        newest_wins_commands: false,
    };
    for (flag, value) in flag_values(argv) {
        match flag.as_str() {
            "--connect" => connect = Some(value),
            "--cert-hash" => cert_hash = Some(value),
            "--passphrase" => args.passphrase = Some(value),
            "--decode" => args.decode = value,
            "--frames" => args.frames = value.parse().unwrap_or_else(|_| usage()),
            "--warmup" => args.warmup = value.parse().unwrap_or_else(|_| usage()),
            "--command-channel" => {
                args.newest_wins_commands = match value.as_str() {
                    "data" => false,
                    "newest-wins" => true,
                    _ => usage(),
                }
            }
            "--interval-ms" => {
                args.interval = Duration::from_millis(value.parse().unwrap_or_else(|_| usage()))
            }
            _ => usage(),
        }
    }
    let (Some(connect), Some(cert_hash)) = (connect, cert_hash) else {
        usage()
    };
    args.connect = connect;
    args.cert_hash = cert_hash;
    args
}

async fn echo_stamps(
    mut incoming: tokio::sync::mpsc::UnboundedReceiver<Vec<u8>>,
    mut commands: OperatorCommandReceiver,
    stamp: Arc<AtomicU64>,
) -> Result<(), String> {
    loop {
        let message = tokio::select! {
            Some(message) = incoming.recv() => message,
            Some(command) = commands.recv() => command.bytes,
            else => return Ok(()),
        };
        let bytes = <[u8; STAMP_LEN]>::try_from(message.as_slice())
            .map_err(|_| format!("a stamp is {STAMP_LEN} bytes, got {}", message.len()))?;
        stamp.store(u64::from_le_bytes(bytes), Ordering::Relaxed);
    }
}

// the same stamp goes over both channels, so the operator compares them under one loss pattern
async fn send_readings(
    interval: Option<Duration>,
    sensors: SensorSender,
    data_channel: tokio::sync::mpsc::UnboundedSender<Vec<u8>>,
) -> Result<(), String> {
    let Some(interval) = interval else {
        return std::future::pending().await;
    };
    let mut ticks = tokio::time::interval(interval);
    loop {
        ticks.tick().await;
        let stamp = monotonic_ns().to_le_bytes();
        sensors
            .send(STAMP_SENSOR, Instant::now(), &stamp)
            .map_err(|error| error.to_string())?;
        data_channel
            .send(stamp.to_vec())
            .map_err(|error| error.to_string())?;
    }
}

async fn run_robot(args: RobotArgs) -> Result<(), String> {
    let registry = default_registry();
    let certificate = generate_certificate().map_err(|error| error.to_string())?;
    eprintln!(
        "g2g-control-latency robot: --cert-hash {}",
        certificate.sha256_hex
    );
    let mut sink =
        RemoteWtSink::new(format!("quic://{}", args.listen)).with_self_signed_listener(certificate);
    AsyncElement::set_property(&mut sink, "video-mode", PropValue::Str(args.video_mode))
        .map_err(|error| format!("video-mode: {error:?}"))?;
    AsyncElement::set_property(&mut sink, "max-bitrate", PropValue::Uint(args.max_bitrate))
        .map_err(|error| format!("max-bitrate: {error:?}"))?;
    if let Some(min_bitrate) = args.min_bitrate {
        AsyncElement::set_property(&mut sink, "min-bitrate", PropValue::Uint(min_bitrate))
            .map_err(|error| format!("min-bitrate: {error:?}"))?;
    }
    AsyncElement::set_property(
        &mut sink,
        "congestion-control",
        PropValue::Str(args.congestion_control),
    )
    .map_err(|error| format!("congestion-control: {error:?}"))?;
    if let Some(passphrase) = args.passphrase {
        AsyncElement::set_property(&mut sink, "passphrase", PropValue::Str(passphrase))
            .map_err(|error| format!("passphrase: {error:?}"))?;
    }
    let channel = sink.open_data_channel();
    let commands = sink.open_operator_command_channel();
    let sensors = sink.open_sensor_channel();
    let address = sink.listen().map_err(|error| format!("{error:?}"))?;
    eprintln!("g2g-control-latency robot: listening on {address}");
    sink.connect().await.map_err(|error| format!("{error:?}"))?;

    let stamp = Arc::new(AtomicU64::new(0));
    let source = parse_source(&registry, &args.source).map_err(|error| error.to_string())?;
    let prepare = parse_chain(&registry, &args.prepare).map_err(|error| error.to_string())?;
    let encode = parse_chain(&registry, &args.encode).map_err(|error| error.to_string())?;
    let transforms = prepare
        .into_iter()
        .map(GraphNodeRef::Element)
        .chain([GraphNodeRef::element(TimestampBurn::echoing(Arc::clone(
            &stamp,
        )))])
        .chain(encode.into_iter().map(GraphNodeRef::Element));
    let graph = linear_graph(
        GraphNodeRef::Source(source),
        transforms,
        GraphNodeRef::element(sink),
    );
    let clock = WallClock::new();
    let run = RunBuilder::new(graph, &clock, LINK_CAPACITY).run();
    tokio::select! {
        run = run => run.map(drop).map_err(|error| format!("{error:?}")),
        echoed = echo_stamps(channel.incoming, commands, stamp) => echoed,
        sent = send_readings(args.sensor_interval, sensors, channel.outgoing) => sent,
    }
}

#[derive(Debug)]
struct StampReader {
    histogram: Arc<LatencyHistogram>,
    sent_stamps: Arc<Mutex<HashSet<u64>>>,
    format: Option<(RawVideoFormat, u32)>,
    last_stamp: u64,
    warmup_remaining: u64,
}

impl AsyncElement for StampReader {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Echoed stamp reader",
            "Sink/Video",
            "Records the age of each new operator stamp burned into the video",
            g2g_plugins::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo { format, width, .. } = absolute_caps else {
            return Err(G2gError::CapsMismatch);
        };
        let width = width.fixed().ok_or(G2gError::CapsMismatch)?;
        self.format = Some((*format, width));
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let PipelinePacket::DataFrame(frame) = packet else {
                return Ok(());
            };
            let (format, width) = self.format.ok_or(G2gError::NotConfigured)?;
            let luma = luma_samples(format).ok_or(G2gError::CapsMismatch)?;
            let stride = format
                .plane_stride(0, width)
                .ok_or(G2gError::CapsMismatch)? as usize;
            let pixels = frame
                .domain
                .as_system_slice()
                .ok_or(G2gError::CapsMismatch)?;
            let Some(stamp) = decode(pixels, stride, luma) else {
                return Ok(());
            };
            // a heavily compressed strip can read back as a value nobody sent
            let sent = self.sent_stamps.lock().expect("stamp set").contains(&stamp);
            if !sent || stamp == self.last_stamp {
                return Ok(());
            }
            self.last_stamp = stamp;
            if self.warmup_remaining > 0 {
                self.warmup_remaining -= 1;
                return Ok(());
            }
            self.histogram.record(monotonic_ns().saturating_sub(stamp));
            Ok(())
        })
    }
}

enum StampSender {
    DataChannel(tokio::sync::mpsc::UnboundedSender<Vec<u8>>),
    NewestWins(OperatorCommandSender),
}

impl StampSender {
    fn send(&self, stamp: u64) -> Result<(), String> {
        let bytes = stamp.to_le_bytes();
        match self {
            Self::DataChannel(outgoing) => outgoing
                .send(bytes.to_vec())
                .map_err(|error| error.to_string()),
            Self::NewestWins(commands) => commands
                .send(STAMP_COMMAND, &bytes)
                .map_err(|error| error.to_string()),
        }
    }
}

async fn send_stamps(
    sender: StampSender,
    interval: Duration,
    sent_stamps: Arc<Mutex<HashSet<u64>>>,
) -> Result<core::convert::Infallible, String> {
    let mut ticks = tokio::time::interval(interval);
    loop {
        ticks.tick().await;
        let stamp = monotonic_ns();
        sent_stamps.lock().expect("stamp set").insert(stamp);
        sender.send(stamp)?;
    }
}

fn record_age(histogram: &LatencyHistogram, stamp: &[u8]) {
    if let Ok(stamp) = <[u8; STAMP_LEN]>::try_from(stamp) {
        histogram.record(monotonic_ns().saturating_sub(u64::from_le_bytes(stamp)));
    }
}

async fn record_readings(
    mut sensors: SensorReceiver,
    mut data_channel: tokio::sync::mpsc::UnboundedReceiver<Vec<u8>>,
    sensor_ages: &LatencyHistogram,
    data_channel_ages: &LatencyHistogram,
) -> ! {
    loop {
        tokio::select! {
            Some(reading) = sensors.recv() => record_age(sensor_ages, &reading.bytes),
            Some(message) = data_channel.recv() => record_age(data_channel_ages, &message),
            else => std::future::pending::<()>().await,
        }
    }
}

fn print_latency(name: &str, latency: &LatencySnapshot, counted: &str) {
    let nanos_to_ms = |ns: u64| ns as f64 / 1.0e6;
    println!(
        "{name} mean {:.1} ms, p50 {:.1} ms, p99 {:.1} ms, max {:.1} ms, over {} {counted}",
        nanos_to_ms(latency.mean_ns),
        nanos_to_ms(latency.p50_ns),
        nanos_to_ms(latency.p99_ns),
        nanos_to_ms(latency.max_ns),
        latency.count,
    );
}

async fn run_operator(args: OperatorArgs) -> Result<(), String> {
    let registry = default_registry();
    // a caller-mode source binds nothing, the address is unused
    let unbound = std::net::SocketAddr::from((std::net::Ipv4Addr::UNSPECIFIED, 0));
    let mut source = RemoteWtSrc::new(unbound)
        .with_caller(args.connect, args.cert_hash)
        .with_frame_limit(args.frames);
    if let Some(passphrase) = args.passphrase {
        SourceLoop::set_property(&mut source, "passphrase", PropValue::Str(passphrase))
            .map_err(|error| format!("passphrase: {error:?}"))?;
    }
    let channel = source.open_data_channel();
    let commands = source.open_operator_command_channel();
    let stamp_sender = if args.newest_wins_commands {
        StampSender::NewestWins(commands)
    } else {
        StampSender::DataChannel(channel.outgoing)
    };
    let sensors = source.open_sensor_channel();
    let sensor_ages = LatencyHistogram::new();
    let data_channel_ages = LatencyHistogram::new();
    let decode = parse_chain(&registry, &args.decode).map_err(|error| error.to_string())?;
    let histogram = Arc::new(LatencyHistogram::new());
    let sent_stamps = Arc::new(Mutex::new(HashSet::new()));
    let reader = StampReader {
        histogram: Arc::clone(&histogram),
        sent_stamps: Arc::clone(&sent_stamps),
        format: None,
        last_stamp: 0,
        warmup_remaining: args.warmup,
    };
    let graph: g2g_core::Graph<GraphNode> = linear_graph(
        GraphNodeRef::source(source),
        decode.into_iter().map(GraphNodeRef::Element),
        GraphNodeRef::element(reader),
    );
    let clock = WallClock::new();
    let run = RunBuilder::new(graph, &clock, LINK_CAPACITY).run();
    tokio::select! {
        run = run => run.map_err(|error| format!("{error:?}"))?,
        sent = send_stamps(stamp_sender, args.interval, sent_stamps) => return sent.map(|never| match never {}),
        never = record_readings(sensors, channel.incoming, &sensor_ages, &data_channel_ages) => never,
    };
    let latency = histogram.snapshot();
    if latency.count == 0 {
        return Err(String::from("no frame showed an echoed stamp"));
    }
    print_latency("control round trip", &latency, "commands");
    for (name, ages) in [
        ("sensor channel reading age", sensor_ages),
        ("data channel reading age", data_channel_ages),
    ] {
        let ages = ages.snapshot();
        if ages.count > 0 {
            print_latency(name, &ages, "readings");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    g2g_core::log::init_from_env();
    let mut argv = std::env::args().skip(1);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    let result = match argv.next().as_deref() {
        Some("robot") => runtime.block_on(run_robot(robot_args(argv))),
        Some("operator") => runtime.block_on(run_operator(operator_args(argv))),
        _ => usage(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("g2g-control-latency: {error}");
            ExitCode::FAILURE
        }
    }
}
