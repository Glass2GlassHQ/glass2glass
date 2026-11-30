// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;

use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_rustls::rustls;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::WebSocketStream;

use g2g_core::log::Target;
use g2g_core::{g2g_error, g2g_warn};
use g2g_core::{G2gError, NetworkFailure, PropKind, PropertySpec};

use crate::remotepassphrase::{Passphrase, PASSPHRASE_ACCEPTED};
use crate::remotetls::{
    provider, AcceptedCertificates, ServerCertificates, HANDSHAKE_TIMEOUT, LOG_CATEGORY,
};
use crate::textencoding::hex_decode;

pub(crate) fn stream_err<E>(_: E) -> G2gError {
    G2gError::Network(NetworkFailure::Stream)
}

pub(crate) const CERTIFICATE_PROP: PropertySpec = PropertySpec::new(
    "certificate",
    PropKind::Str,
    "path to the TLS certificate chain (PEM) the listening side presents",
);

pub(crate) const PRIVATE_KEY_PROP: PropertySpec = PropertySpec::new(
    "private-key",
    PropKind::Str,
    "path to the TLS private key (PEM) for `certificate`",
);

pub(crate) fn client_tls(hashes: Vec<Vec<u8>>) -> Result<rustls::ClientConfig, G2gError> {
    let provider = provider();
    let builder = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(stream_err)?;
    let tls = if hashes.is_empty() {
        let mut roots = rustls::RootCertStore::empty();
        for cert in rustls_native_certs::load_native_certs().certs {
            roots.add(cert).map_err(stream_err)?;
        }
        builder.with_root_certificates(roots).with_no_client_auth()
    } else {
        builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(ServerCertificates {
                provider,
                accepted: AcceptedCertificates::Pinned(hashes),
            }))
            .with_no_client_auth()
    };
    Ok(tls)
}

/// Load a PEM certificate chain and its private key from file paths (the
/// `certificate` / `private-key` properties). QUIC is always TLS, so a
/// WebTransport server cannot start without them.
pub(crate) fn load_certificate(
    cert: &str,
    key: &str,
) -> Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>), G2gError> {
    if cert.is_empty() || key.is_empty() {
        return Err(G2gError::NotConfigured);
    }
    let cert = std::fs::read(cert).map_err(stream_err)?;
    let key = std::fs::read(key).map_err(stream_err)?;
    parse_certificate(&cert, &key)
}

pub(crate) fn parse_certificate(
    cert: &[u8],
    key: &[u8],
) -> Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>), G2gError> {
    let chain: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(cert)
        .collect::<Result<_, _>>()
        .map_err(stream_err)?;
    if chain.is_empty() {
        return Err(G2gError::NotConfigured);
    }
    let key = PrivateKeyDer::from_pem_slice(key).map_err(stream_err)?;
    Ok((chain, key))
}

/// Parse a comma-separated list of hex SHA-256 certificate digests (the browser
/// WebTransport API's `serverCertificateHashes`, for a self-signed or short-lived
/// certificate no system root covers). Empty means "use the system roots".
pub(crate) fn parse_cert_hashes(spec: &str) -> Result<Vec<Vec<u8>>, G2gError> {
    let mut out = Vec::new();
    for item in spec.split(',') {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        let bytes = hex_decode(&item.replace(':', "")).ok_or(G2gError::NotConfigured)?;
        // A SHA-256 digest and nothing else: the verifier compares raw bytes, so
        // a wrong-length entry would silently never match.
        if bytes.len() != 32 {
            return Err(G2gError::NotConfigured);
        }
        out.push(bytes);
    }
    Ok(out)
}

pub(crate) const CERT_HASHES_PROP: PropertySpec = PropertySpec::new(
    "server-certificate-hashes",
    PropKind::Str,
    "accept only server certificates with these SHA-256 digests (hex, comma-separated); empty = system roots",
);

const HTTP_1_1_ALPN: &[u8] = b"http/1.1";

pub(crate) fn server_tls(
    chain: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
) -> Result<Arc<rustls::ServerConfig>, G2gError> {
    let mut tls = rustls::ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(stream_err)?
        .with_no_client_auth()
        .with_single_cert(chain, key)
        .map_err(stream_err)?;
    tls.alpn_protocols = vec![HTTP_1_1_ALPN.to_vec()];
    Ok(Arc::new(tls))
}

pub(crate) async fn accept_tls(
    tcp: TcpStream,
    tls: &Arc<rustls::ServerConfig>,
) -> Result<TlsStream<TcpStream>, G2gError> {
    tcp.set_nodelay(true).map_err(stream_err)?;
    let stream = TlsAcceptor::from(tls.clone())
        .accept(tcp)
        .await
        .map_err(stream_err)?;
    Ok(TlsStream::Server(stream))
}

pub(crate) async fn dial_tls(
    host: &str,
    port: u16,
    mut tls: rustls::ClientConfig,
) -> Result<TlsStream<TcpStream>, G2gError> {
    let address = tokio::net::lookup_host((host, port))
        .await
        .map_err(stream_err)?
        .next()
        .ok_or(G2gError::Network(NetworkFailure::Connect))?;
    let tcp = TcpStream::connect(address).await.map_err(stream_err)?;
    tcp.set_nodelay(true).map_err(stream_err)?;
    tls.alpn_protocols = vec![HTTP_1_1_ALPN.to_vec()];
    let server_name = ServerName::try_from(host.to_string()).map_err(stream_err)?;
    let stream = TlsConnector::from(Arc::new(tls))
        .connect(server_name, tcp)
        .await
        .map_err(stream_err)?;
    Ok(TlsStream::Client(stream))
}

pub(crate) fn passphrase_refused() -> G2gError {
    G2gError::Network(NetworkFailure::Connect)
}

pub(crate) fn check_key(passphrase: &Passphrase, sent: &[u8]) -> Result<(), G2gError> {
    if bool::from(subtle::ConstantTimeEq::ct_eq(
        passphrase.key.as_slice(),
        sent,
    )) {
        return Ok(());
    }
    Err(passphrase_refused())
}

pub(crate) async fn send_key_message<S>(
    websocket: &mut WebSocketStream<S>,
    passphrase: &Passphrase,
) -> Result<(), G2gError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    websocket
        .send(Message::Binary(passphrase.key.to_vec()))
        .await
        .map_err(stream_err)?;
    match websocket.next().await {
        Some(Ok(Message::Binary(reply))) if reply == [PASSPHRASE_ACCEPTED] => Ok(()),
        _ => Err(passphrase_refused()),
    }
}

pub(crate) async fn receive_key_message<S>(
    websocket: &mut WebSocketStream<S>,
    passphrase: &Passphrase,
) -> Result<(), G2gError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let key = match websocket.next().await {
        Some(Ok(Message::Binary(key))) => key,
        _ => return Err(passphrase_refused()),
    };
    check_key(passphrase, &key)?;
    websocket
        .send(Message::Binary(vec![PASSPHRASE_ACCEPTED]))
        .await
        .map_err(stream_err)
}

// the dial already checked the server certificate, so only the right peer receives the key
pub(crate) async fn prove_passphrase(
    sent: impl Future<Output = Result<(), G2gError>>,
) -> Result<(), G2gError> {
    match tokio::time::timeout(HANDSHAKE_TIMEOUT, sent).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(_)) => {
            g2g_error!(
                Target::category(LOG_CATEGORY),
                "the listener refused the passphrase"
            );
            Err(passphrase_refused())
        }
        Err(_) => {
            g2g_error!(
                Target::category(LOG_CATEGORY),
                "the listener did not answer the passphrase"
            );
            Err(passphrase_refused())
        }
    }
}

pub(crate) async fn accept_with_passphrase<Connection>(
    passphrase: Option<&Passphrase>,
    mut accept: impl AsyncFnMut() -> Result<Connection, G2gError>,
    mut receive_key: impl AsyncFnMut(&mut Connection, &Passphrase) -> Result<(), G2gError>,
) -> Result<Connection, G2gError> {
    loop {
        let mut connection = accept().await?;
        let Some(passphrase) = passphrase else {
            return Ok(connection);
        };
        match tokio::time::timeout(HANDSHAKE_TIMEOUT, receive_key(&mut connection, passphrase))
            .await
        {
            Ok(Ok(())) => return Ok(connection),
            Ok(Err(_)) => g2g_warn!(
                Target::category(LOG_CATEGORY),
                "dropped a peer that sent the wrong passphrase"
            ),
            Err(_) => g2g_warn!(
                Target::category(LOG_CATEGORY),
                "dropped a peer that sent no passphrase"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cert_hashes_parse_and_reject_malformed() {
        let one = "aa".repeat(32);
        let parsed = parse_cert_hashes(&one).expect("one digest");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].len(), 32);
        assert_eq!(parsed[0][0], 0xaa);

        let two = alloc::format!("{one},{one}");
        assert_eq!(parse_cert_hashes(&two).expect("two digests").len(), 2);
        assert!(parse_cert_hashes("")
            .expect("empty is system roots")
            .is_empty());
        // Too short (a truncated digest would never match) and non-hex.
        assert!(parse_cert_hashes("aabb").is_err());
        assert!(parse_cert_hashes(&"zz".repeat(32)).is_err());
    }
}
