// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::borrow::ToOwned;
use alloc::sync::Arc;
use std::io;

use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::rustls::pki_types::ServerName;
use tokio_rustls::rustls::ClientConfig;
use tokio_rustls::{client::TlsStream, TlsConnector};

pub(crate) trait DuplexStream: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> DuplexStream for T {}

pub(crate) async fn write_whole(stream: &mut dyn DuplexStream, bytes: &[u8]) -> io::Result<()> {
    stream.write_all(bytes).await?;
    // rustls keeps the records a full socket did not take until the next flush
    stream.flush().await
}

pub(crate) async fn tls_stream(
    tcp: TcpStream,
    host: &url::Host<impl AsRef<str>>,
    config: Arc<ClientConfig>,
) -> io::Result<TlsStream<TcpStream>> {
    let server_name = match host {
        url::Host::Domain(domain) => {
            ServerName::try_from(domain.as_ref().to_owned()).map_err(io::Error::other)?
        }
        url::Host::Ipv4(address) => ServerName::from(std::net::IpAddr::V4(*address)),
        url::Host::Ipv6(address) => ServerName::from(std::net::IpAddr::V6(*address)),
    };
    TlsConnector::from(config).connect(server_name, tcp).await
}
