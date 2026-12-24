// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::pin::Pin;
use core::task::{Context, Poll};
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use hmac::{Hmac, Mac};
use sha2::Sha256;
use socket2::{SockRef, TcpKeepalive};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::rustls::pki_types::{PrivateKeyDer, ServerName};
use tokio_rustls::rustls::{self, ClientConfig, ServerConfig};
use tokio_rustls::{TlsAcceptor, TlsConnector, TlsStream};

use g2g_core::log::Target;
use g2g_core::{g2g_error, g2g_warn};
use g2g_core::{G2gError, NetworkFailure};

use crate::acceptclient::accept_client;
use crate::filesink::io_err;
use crate::remotepassphrase::Passphrase;
use crate::remotetls::{check_listener, HANDSHAKE_TIMEOUT, LOG_CATEGORY};
use crate::servercertificates::{provider, AcceptedCertificates, ServerCertificates};

const EXPORTER_LABEL: &[u8] = b"EXPORTER-g2g-remote-passphrase";
const CLIENT_ROLE: &[u8] = b"client";
const SERVER_ROLE: &[u8] = b"server";
const PROOF_LEN: usize = 32;
// rustls needs a name to send, the passphrase proof authenticates the server instead
const SERVER_NAME: &str = "g2g";

impl Passphrase {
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

pub(crate) fn listening_server(
    bind: SocketAddr,
    passphrase: Option<&Passphrase>,
) -> Result<Option<PassphraseServer>, G2gError> {
    check_listener(bind, passphrase)?;
    passphrase
        .map(|passphrase| PassphraseServer::new(passphrase.clone()))
        .transpose()
}

pub(crate) async fn accept_tcp(
    listener: &TcpListener,
) -> Result<(TcpStream, SocketAddr), G2gError> {
    let (stream, peer) = accept_client(|| listener.accept()).await;
    stream.set_nodelay(true).map_err(io_err)?;
    // tcp keeps the connection of a host that lost power open for ever without probes
    let probes = TcpKeepalive::new()
        .with_time(Duration::from_secs(5))
        .with_interval(Duration::from_secs(1))
        .with_retries(5);
    SockRef::from(&stream)
        .set_tcp_keepalive(&probes)
        .map_err(io_err)?;
    Ok((stream, peer))
}

pub(crate) async fn accept(
    listener: &TcpListener,
    server: Option<&PassphraseServer>,
) -> Result<RemoteStream, G2gError> {
    if let Some(server) = server {
        return server.accept(listener).await;
    }
    let (stream, _peer) = accept_tcp(listener).await?;
    Ok(RemoteStream::Plain(stream))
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
            let (stream, peer) = accept_tcp(listener).await?;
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

    #[tokio::test]
    async fn an_accepted_connection_probes_a_silent_peer() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (stream, _peer) = accept_tcp(&listener).await.unwrap();
        let socket = SockRef::from(&stream);
        assert!(socket.keepalive().unwrap());
        #[cfg(target_os = "linux")]
        assert_eq!(socket.tcp_keepalive_time().unwrap(), Duration::from_secs(5));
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
