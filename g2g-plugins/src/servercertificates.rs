// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::Arc;
use alloc::vec::Vec;

#[cfg(any(feature = "remote-ws", feature = "webtransport"))]
use sha2::{Digest, Sha256};
use tokio_rustls::rustls;
use tokio_rustls::rustls::client::danger::{
    HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier,
};
use tokio_rustls::rustls::crypto::CryptoProvider;
use tokio_rustls::rustls::pki_types::{CertificateDer, ServerName, UnixTime};

pub(crate) fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

#[derive(Debug)]
pub(crate) enum AcceptedCertificates {
    // sha-256 digests of the certificates a browser-style client pins
    #[cfg(any(feature = "remote-ws", feature = "webtransport"))]
    Pinned(Vec<Vec<u8>>),
    // any certificate, because the passphrase proof over the session's exporter authenticates the server
    #[cfg(any(feature = "remote", feature = "remote-ws"))]
    BoundByPassphrase,
    // any certificate, because validation is switched off
    #[cfg(feature = "rtsp-client-sink")]
    Unchecked,
}

#[derive(Debug)]
pub(crate) struct ServerCertificates {
    pub(crate) provider: Arc<CryptoProvider>,
    pub(crate) accepted: AcceptedCertificates,
}

impl ServerCertVerifier for ServerCertificates {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        // only pinned certificates are compared
        #[cfg(not(any(feature = "remote-ws", feature = "webtransport")))]
        let _ = end_entity;
        match &self.accepted {
            #[cfg(any(feature = "remote", feature = "remote-ws"))]
            AcceptedCertificates::BoundByPassphrase => Ok(ServerCertVerified::assertion()),
            #[cfg(feature = "rtsp-client-sink")]
            AcceptedCertificates::Unchecked => Ok(ServerCertVerified::assertion()),
            #[cfg(any(feature = "remote-ws", feature = "webtransport"))]
            AcceptedCertificates::Pinned(pinned) => {
                let digest = Sha256::digest(end_entity.as_ref());
                if pinned
                    .iter()
                    .any(|hash| hash.as_slice() == digest.as_slice())
                {
                    return Ok(ServerCertVerified::assertion());
                }
                Err(rustls::Error::InvalidCertificate(
                    rustls::CertificateError::UnknownIssuer,
                ))
            }
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            signature,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            signature,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}
