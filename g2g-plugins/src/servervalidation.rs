// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::sync::Arc;
use std::io;

use tokio_rustls::rustls::pki_types::{pem::PemObject, CertificateDer};
use tokio_rustls::rustls::{ClientConfig, RootCertStore};

use g2g_core::{PropError, PropKind, PropValue, PropertySpec};

use crate::servercertificates::{provider, AcceptedCertificates, ServerCertificates};
use crate::tlsclient;

pub(crate) const TLS_CA_FILE_PROPERTY: PropertySpec = PropertySpec::new(
    "tls-ca-file",
    PropKind::Str,
    "PEM file of the certificates that may sign the server's, unset trusts the operating system's",
);

const VALIDATE_ALL: &str = "validate-all";
const NO_FLAGS: &str = "no-flags";

pub(crate) const TLS_VALIDATION_FLAGS_PROPERTY: PropertySpec = PropertySpec::new(
    "tls-validation-flags",
    PropKind::Flags,
    "checks of the server's certificate, no-flags (or 0) accepts any certificate",
)
.with_enum_values("validate-all | no-flags | 0")
.with_default(VALIDATE_ALL);

#[derive(Debug, Clone, Default)]
pub(crate) struct ServerValidation {
    // PEM file of the certificates to trust in place of the operating system's
    pub(crate) ca_file: Option<String>,
    pub(crate) disabled: bool,
}

impl ServerValidation {
    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        Some(match name {
            "tls-ca-file" => match value.as_str() {
                Some(path) => {
                    self.ca_file = Some(path.to_owned()).filter(|path| !path.is_empty());
                    Ok(())
                }
                None => Err(PropError::Type),
            },
            "tls-validation-flags" => match value.as_flags() {
                Some([flags]) if flags == VALIDATE_ALL => {
                    self.disabled = false;
                    Ok(())
                }
                Some([flags]) if flags == NO_FLAGS || flags == "0" => {
                    self.disabled = true;
                    Ok(())
                }
                Some(_) => Err(PropError::Value),
                None => Err(PropError::Type),
            },
            _ => return None,
        })
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "tls-ca-file" => PropValue::Str(self.ca_file.clone().unwrap_or_default()),
            "tls-validation-flags" => {
                let flags = if self.disabled {
                    NO_FLAGS
                } else {
                    VALIDATE_ALL
                };
                PropValue::Flags(alloc::vec![flags.to_owned()])
            }
            _ => return None,
        })
    }

    pub(crate) fn client_config(&self) -> io::Result<Arc<ClientConfig>> {
        if self.disabled {
            let provider = provider();
            let config = ClientConfig::builder_with_provider(provider.clone())
                .with_safe_default_protocol_versions()
                .expect("ring supports the default TLS versions")
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(ServerCertificates {
                    provider,
                    accepted: AcceptedCertificates::Unchecked,
                }))
                .with_no_client_auth();
            return Ok(Arc::new(config));
        }
        let Some(ca_file) = &self.ca_file else {
            return Ok(tlsclient::client_config());
        };
        let mut roots = RootCertStore::empty();
        for certificate in CertificateDer::pem_file_iter(ca_file).map_err(io::Error::other)? {
            let certificate = certificate.map_err(io::Error::other)?;
            roots.add(certificate).map_err(io::Error::other)?;
        }
        if roots.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the CA file has no PEM certificate",
            ));
        }
        Ok(tlsclient::client_config_with_roots(roots))
    }
}
