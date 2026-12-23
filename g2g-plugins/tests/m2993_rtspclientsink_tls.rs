// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "rtsp-client-sink",
    feature = "rtsp-server",
    not(target_os = "android")
))]

use std::net::TcpListener as StdTcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use g2g_core::runtime::{parse_launch, run_graph, SourceLoop};
use g2g_core::{
    Caps, Dim, G2gError, HardwareError, OutputSink, PipelineClock, PipelinePacket, PushOutcome,
    Rate, VideoCodec,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::rtspserversrc::RtspServerSrc;
use tokio_rustls::rustls::crypto::ring;
use tokio_rustls::rustls::pki_types::PrivatePkcs8KeyDer;
use tokio_rustls::rustls::ServerConfig;
use tokio_rustls::TlsAcceptor;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.mkv"
);
const DEADLINE: Duration = Duration::from_secs(20);

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[derive(Default)]
struct Capture(Vec<Vec<u8>>);

impl OutputSink for Capture {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            let data = frame.domain.as_system_slice().expect("system frame");
            self.0.push(data.to_vec());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

struct Certificates {
    authority_file: PathBuf,
    acceptor: TlsAcceptor,
}

impl Drop for Certificates {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.authority_file);
    }
}

// a certificate for 127.0.0.1 under a private authority, whose PEM is on disk
fn certificates(test_name: &str) -> Certificates {
    let authority_key = rcgen::KeyPair::generate().unwrap();
    let mut authority = rcgen::CertificateParams::default();
    authority.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
    let authority_pem = authority.self_signed(&authority_key).unwrap().pem();
    let issuer = rcgen::Issuer::new(authority, authority_key);
    let server_key = rcgen::KeyPair::generate().unwrap();
    let server = rcgen::CertificateParams::new(vec!["127.0.0.1".to_string()])
        .unwrap()
        .signed_by(&server_key, &issuer)
        .unwrap();
    let config = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![server.der().clone()],
            PrivatePkcs8KeyDer::from(server_key.serialize_der()).into(),
        )
        .unwrap();
    let authority_file =
        std::env::temp_dir().join(format!("g2g-m2993-{test_name}-{}.pem", std::process::id()));
    std::fs::write(&authority_file, authority_pem).unwrap();
    Certificates {
        authority_file,
        acceptor: TlsAcceptor::from(Arc::new(config)),
    }
}

fn one_shot_server() -> (RtspServerSrc, u16) {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind rtsp");
    let port = listener.local_addr().unwrap().port();
    let mut server = RtspServerSrc::from_listener(listener)
        .unwrap()
        .with_max_sessions(1);
    let caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Fixed(25 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    server.configure_pipeline(&caps).expect("configure");
    (server, port)
}

async fn publish(location: &str, settings: &str) -> Result<(), G2gError> {
    let line = format!(
        "filesrc location={FIXTURE} ! matroskademux ! h264parse \
         ! rtspclientsink location={location} {settings}"
    );
    let graph = parse_launch(&default_registry(), &line).expect("the publishing line builds");
    run_graph(graph, &ZeroClock, 4).await.map(|_| ())
}

// the access units RtspServerSrc records, with TLS ended in front of it when `acceptor` is given
async fn published_access_units(acceptor: Option<&TlsAcceptor>, settings: &str) -> Vec<Vec<u8>> {
    let (mut server, rtsp_port) = one_shot_server();
    let tls_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tls_port = tls_listener.local_addr().unwrap().port();
    let location = match acceptor {
        Some(_) => format!("rtsps://127.0.0.1:{tls_port}/live"),
        None => format!("rtsp://127.0.0.1:{rtsp_port}/live"),
    };
    let decrypt = async {
        let Some(acceptor) = acceptor else { return };
        let (tcp, _) = tls_listener.accept().await.unwrap();
        let mut tls = acceptor.accept(tcp).await.expect("the TLS handshake");
        let mut plain = tokio::net::TcpStream::connect(("127.0.0.1", rtsp_port))
            .await
            .unwrap();
        let _ = tokio::io::copy_bidirectional(&mut tls, &mut plain).await;
    };
    let mut capture = Capture::default();
    let (published, received, ()) = tokio::time::timeout(DEADLINE, async {
        tokio::join!(
            publish(&location, settings),
            server.run(&mut capture),
            decrypt
        )
    })
    .await
    .expect("the publish ends");
    published.expect("publish and teardown");
    received.expect("the server runs");
    capture.0
}

// publishes to a server that ends TLS and answers nothing after it
async fn publish_to_tls_server(acceptor: &TlsAcceptor, settings: &str) -> Result<(), G2gError> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let serve = async {
        let (tcp, _) = listener.accept().await.unwrap();
        let _handshake = acceptor.accept(tcp).await;
        core::future::pending::<()>().await;
    };
    let location = format!("rtsps://127.0.0.1:{port}/live");
    tokio::select! {
        published = publish(&location, settings) => published,
        () = serve => unreachable!(),
        () = tokio::time::sleep(DEADLINE) => panic!("the publish neither failed nor ended"),
    }
}

#[tokio::test]
async fn media_published_over_rtsps_arrives_as_over_rtsp() {
    let certificates = certificates("trusted");
    let trusted = format!("tls-ca-file={}", certificates.authority_file.display());
    let plain = published_access_units(None, "").await;
    assert!(!plain.is_empty(), "the plain publish is the reference");
    let encrypted = published_access_units(Some(&certificates.acceptor), &trusted).await;
    assert_eq!(encrypted, plain);
    let unchecked =
        published_access_units(Some(&certificates.acceptor), "tls-validation-flags=0").await;
    assert_eq!(unchecked, plain);
}

#[tokio::test]
async fn an_untrusted_certificate_and_unencrypted_udp_fail_the_publish() {
    let certificates = certificates("refused");
    let published = publish_to_tls_server(&certificates.acceptor, "").await;
    assert!(
        matches!(published, Err(G2gError::Hardware(HardwareError::Io(_)))),
        "no trusted authority signed it, not a timeout: {published:?}"
    );

    let trusted = format!(
        "protocols=udp+tcp tls-ca-file={}",
        certificates.authority_file.display()
    );
    let published = publish_to_tls_server(&certificates.acceptor, &trusted).await;
    assert!(published.is_err(), "RTP over UDP leaves the TLS connection");
}

#[tokio::test]
async fn a_server_that_drops_tls_on_teardown_ends_the_publish() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let certificates = certificates("teardown");
    let (mut server, rtsp_port) = one_shot_server();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    // relays until the TEARDOWN, then closes the TCP connection without a TLS close_notify
    let relay = async {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut tls = certificates.acceptor.accept(tcp).await.unwrap();
        let mut plain = tokio::net::TcpStream::connect(("127.0.0.1", rtsp_port))
            .await
            .unwrap();
        let mut request = vec![0; 1 << 16];
        let mut answer = vec![0; 1 << 16];
        loop {
            tokio::select! {
                read = tls.read(&mut request) => {
                    let bytes = &request[..read.unwrap()];
                    if bytes.windows(8).any(|window| window == b"TEARDOWN") {
                        return;
                    }
                    plain.write_all(bytes).await.unwrap();
                }
                read = plain.read(&mut answer) => {
                    tls.write_all(&answer[..read.unwrap()]).await.unwrap();
                }
            }
        }
    };
    let location = format!("rtsps://127.0.0.1:{port}/live");
    let trusted = format!("tls-ca-file={}", certificates.authority_file.display());
    let mut capture = Capture::default();
    let (published, _, ()) = tokio::time::timeout(DEADLINE, async {
        tokio::join!(
            publish(&location, &trusted),
            server.run(&mut capture),
            relay
        )
    })
    .await
    .expect("the publish ends");
    assert_eq!(published, Ok(()));
}
