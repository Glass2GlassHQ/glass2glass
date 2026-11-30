// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::RangeInclusive;
use core::pin::Pin;
use core::task::{Context, Poll};
use core::time::Duration;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;

use hmac::{Hmac, Mac};
use sha2::Sha256;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::rustls::crypto::CryptoProvider;
use tokio_rustls::rustls::pki_types::{PrivateKeyDer, ServerName};
use tokio_rustls::rustls::{self, ClientConfig, ServerConfig};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};

use g2g_core::log::Target;
use g2g_core::{g2g_error, g2g_warn};
use g2g_core::{G2gError, NetworkFailure, PropError, PropKind, PropValue, PropertySpec};

use crate::filesink::io_err;
use crate::remotetls::{AcceptedCertificates, ServerCertificates};

const LOG_CATEGORY: &str = "remotetls";

pub(crate) const PASSPHRASE_PROP: PropertySpec = PropertySpec::new(
    "passphrase",
    PropKind::Str,
    "secret both ends prove they know over TLS, 10 to 79 characters, required to listen beyond loopback",
);

// srt's passphrase rule
const PASSPHRASE_LENGTH: RangeInclusive<usize> = 10..=79;
const PASSPHRASE_SALT: &[u8] = b"g2g remote passphrase";
const PASSPHRASE_ROUNDS: u32 = 100_000;
const EXPORTER_LABEL: &[u8] = b"EXPORTER-g2g-remote-passphrase";
const CLIENT_ROLE: &[u8] = b"client";
const SERVER_ROLE: &[u8] = b"server";
const PROOF_LEN: usize = 32;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
// rustls needs a name to send, the passphrase proof authenticates the server instead
const SERVER_NAME: &str = "g2g";

#[derive(Clone)]
pub struct Passphrase {
    text: String,
    key: [u8; PROOF_LEN],
}

impl core::fmt::Debug for Passphrase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Passphrase(..)")
    }
}

impl Passphrase {
    pub fn new(text: &str) -> Result<Self, PropError> {
        if !PASSPHRASE_LENGTH.contains(&text.chars().count()) {
            return Err(PropError::Value);
        }
        let mut key = [0u8; PROOF_LEN];
        pbkdf2::pbkdf2::<Hmac<Sha256>>(
            text.as_bytes(),
            PASSPHRASE_SALT,
            PASSPHRASE_ROUNDS,
            &mut key,
        )
        .map_err(|_| PropError::Value)?;
        Ok(Self {
            text: text.into(),
            key,
        })
    }

    fn mac(&self, role: &[u8], exporter: &[u8; PROOF_LEN]) -> Hmac<Sha256> {
        let mut mac =
            <Hmac<Sha256> as Mac>::new_from_slice(&self.key).expect("hmac takes any key length");
        mac.update(role);
        mac.update(exporter);
        mac
    }

    fn proof(&self, role: &[u8], exporter: &[u8; PROOF_LEN]) -> [u8; PROOF_LEN] {
        self.mac(role, exporter).finalize().into_bytes().into()
    }

    fn verify(&self, role: &[u8], exporter: &[u8; PROOF_LEN], proof: &[u8]) -> io::Result<()> {
        self.mac(role, exporter)
            .verify_slice(proof)
            .map_err(|_| io::Error::new(io::ErrorKind::PermissionDenied, "wrong passphrase"))
    }
}

pub(crate) fn set_passphrase(
    slot: &mut Option<Passphrase>,
    name: &str,
    value: &PropValue,
) -> Option<Result<(), PropError>> {
    if name != PASSPHRASE_PROP.name {
        return None;
    }
    let text = match value.as_str() {
        Some(text) => text,
        None => return Some(Err(PropError::Type)),
    };
    Some(Passphrase::new(text).map(|passphrase| *slot = Some(passphrase)))
}

pub(crate) fn get_passphrase(slot: &Option<Passphrase>, name: &str) -> Option<PropValue> {
    (name == PASSPHRASE_PROP.name)
        .then(|| PropValue::Str(slot.as_ref().map_or_else(String::new, |p| p.text.clone())))
}

pub(crate) fn listening_server(
    bind: SocketAddr,
    passphrase: Option<&Passphrase>,
) -> Result<Option<PassphraseServer>, G2gError> {
    if let Some(passphrase) = passphrase {
        return PassphraseServer::new(passphrase.clone()).map(Some);
    }
    if bind.ip().is_loopback() {
        return Ok(None);
    }
    g2g_error!(
        Target::category(LOG_CATEGORY),
        "refusing to listen on {bind} without a passphrase, anyone who reaches the port could send or read the stream"
    );
    Err(G2gError::NotConfigured)
}

pub(crate) async fn accept(
    listener: &TcpListener,
    server: Option<&PassphraseServer>,
) -> Result<RemoteStream, G2gError> {
    if let Some(server) = server {
        return server.accept(listener).await;
    }
    let (stream, _peer) = listener.accept().await.map_err(io_err)?;
    stream.set_nodelay(true).map_err(io_err)?;
    Ok(RemoteStream::Plain(stream))
}

fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn tls_err(error: rustls::Error) -> G2gError {
    g2g_error!(Target::category(LOG_CATEGORY), "{error}");
    G2gError::Network(NetworkFailure::Connect)
}

#[derive(Clone)]
pub(crate) struct PassphraseServer {
    acceptor: TlsAcceptor,
    passphrase: Passphrase,
}

impl core::fmt::Debug for PassphraseServer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PassphraseServer(..)")
    }
}

impl PassphraseServer {
    pub(crate) fn new(passphrase: Passphrase) -> Result<Self, G2gError> {
        let certified = rcgen::generate_simple_self_signed(Vec::from([SERVER_NAME.into()]))
            .map_err(|error| {
                g2g_error!(Target::category(LOG_CATEGORY), "{error}");
                G2gError::NotConfigured
            })?;
        let key =
            PrivateKeyDer::try_from(certified.signing_key.serialize_der()).map_err(|error| {
                g2g_error!(Target::category(LOG_CATEGORY), "{error}");
                G2gError::NotConfigured
            })?;
        let config = ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .map_err(tls_err)?
            .with_no_client_auth()
            .with_single_cert(Vec::from([certified.cert.der().clone()]), key)
            .map_err(tls_err)?;
        Ok(Self {
            acceptor: TlsAcceptor::from(Arc::new(config)),
            passphrase,
        })
    }

    async fn handshake(&self, stream: TcpStream) -> io::Result<TlsStream<TcpStream>> {
        let mut tls = self.acceptor.accept(stream).await?;
        let exporter = export(tls.get_ref().1)?;
        let mut proof = [0u8; PROOF_LEN];
        tls.read_exact(&mut proof).await?;
        // a client learns nothing from the server before it proves the passphrase
        self.passphrase.verify(CLIENT_ROLE, &exporter, &proof)?;
        tls.write_all(&self.passphrase.proof(SERVER_ROLE, &exporter))
            .await?;
        tls.flush().await?;
        Ok(TlsStream::Server(tls))
    }

    async fn accept(&self, listener: &TcpListener) -> Result<RemoteStream, G2gError> {
        loop {
            let (stream, peer) = listener.accept().await.map_err(io_err)?;
            stream.set_nodelay(true).map_err(io_err)?;
            match tokio::time::timeout(HANDSHAKE_TIMEOUT, self.handshake(stream)).await {
                Ok(Ok(tls)) => return Ok(RemoteStream::Tls(Box::new(tls))),
                Ok(Err(error)) => g2g_warn!(
                    Target::category(LOG_CATEGORY),
                    "dropped {peer}, which failed the passphrase handshake: {error}"
                ),
                Err(_) => g2g_warn!(
                    Target::category(LOG_CATEGORY),
                    "dropped {peer}, which did not finish the passphrase handshake"
                ),
            }
        }
    }
}

fn export<Data>(connection: &rustls::ConnectionCommon<Data>) -> io::Result<[u8; PROOF_LEN]> {
    connection
        .export_keying_material([0u8; PROOF_LEN], EXPORTER_LABEL, None)
        .map_err(io::Error::other)
}

pub(crate) async fn connect(
    stream: TcpStream,
    passphrase: Option<&Passphrase>,
) -> Result<RemoteStream, G2gError> {
    let Some(passphrase) = passphrase else {
        return Ok(RemoteStream::Plain(stream));
    };
    let handshake = async {
        let config = ClientConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .map_err(io::Error::other)?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(ServerCertificates {
                provider: provider(),
                accepted: AcceptedCertificates::BoundByPassphrase,
            }))
            .with_no_client_auth();
        let name = ServerName::try_from(SERVER_NAME).map_err(io::Error::other)?;
        let mut tls = TlsConnector::from(Arc::new(config))
            .connect(name, stream)
            .await?;
        let exporter = export(tls.get_ref().1)?;
        tls.write_all(&passphrase.proof(CLIENT_ROLE, &exporter))
            .await?;
        tls.flush().await?;
        let mut proof = [0u8; PROOF_LEN];
        tls.read_exact(&mut proof).await?;
        passphrase.verify(SERVER_ROLE, &exporter, &proof)?;
        io::Result::Ok(tls)
    };
    match tokio::time::timeout(HANDSHAKE_TIMEOUT, handshake).await {
        Ok(Ok(tls)) => Ok(RemoteStream::Tls(Box::new(TlsStream::Client(tls)))),
        Ok(Err(error)) => {
            g2g_error!(
                Target::category(LOG_CATEGORY),
                "the passphrase handshake failed: {error}"
            );
            Err(G2gError::Network(NetworkFailure::Connect))
        }
        Err(_) => {
            g2g_error!(
                Target::category(LOG_CATEGORY),
                "the server did not finish the passphrase handshake"
            );
            Err(G2gError::Network(NetworkFailure::Connect))
        }
    }
}

#[derive(Debug)]
pub(crate) enum RemoteStream {
    Plain(TcpStream),
    Tls(Box<TlsStream<TcpStream>>),
}

impl AsyncRead for RemoteStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            RemoteStream::Plain(stream) => Pin::new(stream).poll_read(cx, buf),
            RemoteStream::Tls(stream) => Pin::new(stream.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for RemoteStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            RemoteStream::Plain(stream) => Pin::new(stream).poll_write(cx, buf),
            RemoteStream::Tls(stream) => Pin::new(stream.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            RemoteStream::Plain(stream) => Pin::new(stream).poll_flush(cx),
            RemoteStream::Tls(stream) => Pin::new(stream.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            RemoteStream::Plain(stream) => Pin::new(stream).poll_shutdown(cx),
            RemoteStream::Tls(stream) => Pin::new(stream.as_mut()).poll_shutdown(cx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_passphrase_outside_srt_lengths_is_refused() {
        assert_eq!(Passphrase::new("short").err(), Some(PropError::Value));
        assert_eq!(
            Passphrase::new(&"x".repeat(80)).err(),
            Some(PropError::Value)
        );
    }

    #[test]
    fn a_proof_binds_the_role_and_the_session() {
        let passphrase = Passphrase::new("correct horse battery").unwrap();
        let session = [7u8; PROOF_LEN];
        let proof = passphrase.proof(CLIENT_ROLE, &session);
        assert!(passphrase.verify(CLIENT_ROLE, &session, &proof).is_ok());
        assert!(passphrase.verify(SERVER_ROLE, &session, &proof).is_err());
        assert!(passphrase
            .verify(CLIENT_ROLE, &[8u8; PROOF_LEN], &proof)
            .is_err());
        let other = Passphrase::new("wrong horse battery").unwrap();
        assert!(other.verify(CLIENT_ROLE, &session, &proof).is_err());
    }
}
