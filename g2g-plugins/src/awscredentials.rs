// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::time::Duration;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use g2g_core::log::Target;
use g2g_core::{g2g_error, g2g_warn, G2gError, HardwareError, NetworkFailure};
use tokio::sync::Mutex;

use crate::awssigv4::Credentials;
use crate::httperror::http_err;
use crate::xmlutil::parse_xs_datetime;

const DEFAULT_PROFILE: &str = "default";
const LOG_CATEGORY: &str = "awscredentials";

fn variable(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) enum CredentialSource {
    #[default]
    Environment,
    // None for the AWS_PROFILE variable's profile, or the default one
    Profile(Option<String>),
    InstanceRole,
}

impl CredentialSource {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text {
            "environment" => Some(CredentialSource::Environment),
            "profile" => Some(CredentialSource::Profile(None)),
            "instance-role" => Some(CredentialSource::InstanceRole),
            _ => {
                let name = text.strip_prefix("profile:")?;
                (!name.is_empty()).then(|| CredentialSource::Profile(Some(name.into())))
            }
        }
    }

    pub(crate) fn text(&self) -> String {
        match self {
            CredentialSource::Environment => "environment".into(),
            CredentialSource::Profile(None) => "profile".into(),
            CredentialSource::Profile(Some(name)) => format!("profile:{name}"),
            CredentialSource::InstanceRole => "instance-role".into(),
        }
    }

    pub(crate) fn provider(&self) -> Result<CredentialProvider, &'static str> {
        match self {
            CredentialSource::Environment => Credentials::from_environment()
                .map(CredentialProvider::Fixed)
                .ok_or("key-server-aws-region needs AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or key-server-aws-credentials set to profile or instance-role"),
            CredentialSource::Profile(name) => {
                let profile = SharedProfile::new(name.clone())?;
                profile.credentials()?;
                Ok(CredentialProvider::Profile(profile))
            }
            CredentialSource::InstanceRole => Ok(CredentialProvider::InstanceRole(Arc::new(
                InstanceRole::new()?,
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum CredentialProvider {
    Fixed(Credentials),
    Profile(SharedProfile),
    InstanceRole(Arc<InstanceRole>),
}

impl CredentialProvider {
    pub(crate) async fn credentials(&self) -> Result<Credentials, G2gError> {
        match self {
            CredentialProvider::Fixed(credentials) => Ok(credentials.clone()),
            // login tools rewrite the file when a session token expires
            CredentialProvider::Profile(profile) => profile.credentials().map_err(|reason| {
                g2g_error!(Target::category(LOG_CATEGORY), "{reason}");
                G2gError::Network(NetworkFailure::Stream)
            }),
            CredentialProvider::InstanceRole(role) => role.credentials().await,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct SharedProfile {
    name: String,
    credentials_file: PathBuf,
    config_file: PathBuf,
}

impl SharedProfile {
    fn new(name: Option<String>) -> Result<Self, &'static str> {
        let file = |override_variable: &str, name: &str| match variable(override_variable) {
            Some(path) => Ok(PathBuf::from(path)),
            None => std::env::home_dir()
                .map(|home| home.join(".aws").join(name))
                .ok_or("the AWS profile files have no home directory to be read from"),
        };
        Ok(Self {
            name: name
                .or_else(|| variable("AWS_PROFILE"))
                .unwrap_or_else(|| DEFAULT_PROFILE.into()),
            credentials_file: file("AWS_SHARED_CREDENTIALS_FILE", "credentials")?,
            config_file: file("AWS_CONFIG_FILE", "config")?,
        })
    }

    // the credentials file's keys win over the config file's for the same profile
    fn credentials(&self) -> Result<Credentials, &'static str> {
        let config_section = format!("profile {}", self.name);
        let in_credentials_file = settings(&self.credentials_file, &self.name)?;
        if let Some(credentials) = static_keys(&in_credentials_file) {
            return Ok(credentials);
        }
        let mut in_config_file = settings(&self.config_file, &config_section)?;
        if in_config_file.is_empty() && self.name == DEFAULT_PROFILE {
            in_config_file = settings(&self.config_file, DEFAULT_PROFILE)?;
        }
        static_keys(&in_config_file).ok_or("the AWS profile has no aws_access_key_id and aws_secret_access_key, and role_arn, sso_session and credential_process are not supported")
    }
}

fn settings(file: &Path, section: &str) -> Result<Vec<(String, String)>, &'static str> {
    match std::fs::read_to_string(file) {
        Ok(text) => Ok(section_settings(&text, section)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(_) => Err("an AWS profile file cannot be read"),
    }
}

fn section_settings(text: &str, section: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut in_section = false;
    for line in text.lines() {
        if let Some((header, _)) = line.strip_prefix('[').and_then(|rest| rest.split_once(']')) {
            in_section = header.split_whitespace().eq(section.split_whitespace());
            continue;
        }
        // indented lines are settings nested under the one above
        let skipped = line.starts_with(['#', ';', ' ', '\t']);
        if !in_section || skipped {
            continue;
        }
        if let Some((name, value)) = line.split_once('=') {
            found.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    found
}

fn static_keys(settings: &[(String, String)]) -> Option<Credentials> {
    let value = |wanted: &str| {
        settings
            .iter()
            .rev()
            .find(|(name, _)| name == wanted)
            .map(|(_, value)| value.clone())
            .filter(|value| !value.is_empty())
    };
    Some(Credentials {
        access_key: value("aws_access_key_id")?,
        secret_key: value("aws_secret_access_key")?,
        session_token: value("aws_session_token"),
    })
}

const METADATA_ENDPOINT: &str = "http://169.254.169.254";
const METADATA_TIMEOUT: Duration = Duration::from_secs(5);
// a role document is under 2 KiB
const MAX_METADATA_BYTES: usize = 64 * 1024;
// long enough for the two requests that follow it
const TOKEN_TTL_SECONDS: &str = "60";
// EC2 has the next credentials ready at least five minutes before the old ones expire
const REFRESH_AHEAD: Duration = Duration::from_secs(5 * 60);

#[derive(Debug, Clone)]
struct RoleCredentials {
    credentials: Credentials,
    expires_unix: f64,
}

impl RoleCredentials {
    fn lasts(&self, at_least: Duration) -> bool {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        self.expires_unix > (now + at_least).as_secs_f64()
    }
}

// the role of the EC2 instance this runs on, from its metadata service (IMDSv2)
#[derive(Debug)]
pub(crate) struct InstanceRole {
    client: reqwest::Client,
    endpoint: String,
    fetched: Mutex<Option<RoleCredentials>>,
}

impl InstanceRole {
    fn new() -> Result<Self, &'static str> {
        let disabled = variable("AWS_EC2_METADATA_DISABLED")
            .is_some_and(|value| value.eq_ignore_ascii_case("true"));
        if disabled {
            return Err("key-server-aws-credentials is instance-role, and AWS_EC2_METADATA_DISABLED is true");
        }
        let client = reqwest::Client::builder()
            .timeout(METADATA_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            // proxies cannot reach a link-local address, and they would see the credentials
            .no_proxy()
            .build()
            .map_err(|_| "the HTTP client for the instance metadata service cannot be built")?;
        Ok(Self {
            client,
            endpoint: variable("AWS_EC2_METADATA_SERVICE_ENDPOINT").map_or_else(
                || METADATA_ENDPOINT.into(),
                |url| url.trim_end_matches('/').into(),
            ),
            fetched: Mutex::new(None),
        })
    }

    async fn credentials(&self) -> Result<Credentials, G2gError> {
        let mut fetched = self.fetched.lock().await;
        if let Some(current) = fetched.as_ref().filter(|role| role.lasts(REFRESH_AHEAD)) {
            return Ok(current.credentials.clone());
        }
        match self.fetch().await {
            Ok(role) => Ok(fetched.insert(role).credentials.clone()),
            Err(error) => {
                let unexpired = fetched.as_ref().filter(|role| role.lasts(Duration::ZERO));
                let Some(current) = unexpired else {
                    return Err(error);
                };
                g2g_warn!(
                    Target::category(LOG_CATEGORY),
                    "the instance role's credentials were not refreshed: {error:?}"
                );
                Ok(current.credentials.clone())
            }
        }
    }

    async fn fetch(&self) -> Result<RoleCredentials, G2gError> {
        const ROLES: &str = "/latest/meta-data/iam/security-credentials/";
        let refused = |reason: &str| {
            g2g_error!(
                Target::category(LOG_CATEGORY),
                "instance metadata service: {reason}"
            );
            G2gError::Network(NetworkFailure::Stream)
        };
        let url = |path: &str| format!("{}{path}", self.endpoint);
        let token = metadata_text(
            self.client
                .put(url("/latest/api/token"))
                .header("X-aws-ec2-metadata-token-ttl-seconds", TOKEN_TTL_SECONDS)
                // reqwest sends a PUT without a body with no Content-Length, which some servers refuse
                .header(reqwest::header::CONTENT_LENGTH, "0"),
        )
        .await?;
        let get = |path: &str| {
            self.client
                .get(url(path))
                .header("X-aws-ec2-metadata-token", token.trim())
        };
        let roles = metadata_text(get(ROLES)).await?;
        let role = roles
            .lines()
            .next()
            .map(str::trim)
            .filter(|role| !role.is_empty())
            .ok_or_else(|| refused("the instance has no role"))?;
        let document = metadata_text(get(&format!("{ROLES}{role}"))).await?;
        read_role_document(&document).map_err(refused)
    }
}

async fn metadata_text(request: reqwest::RequestBuilder) -> Result<String, G2gError> {
    let failed = |error: G2gError| {
        g2g_error!(
            Target::category(LOG_CATEGORY),
            "the instance metadata service failed: {error:?}"
        );
        error
    };
    let mut response = request.send().await.map_err(|e| failed(http_err(e)))?;
    if !response.status().is_success() {
        let status = response.status().as_u16();
        return Err(failed(G2gError::Hardware(HardwareError::Http(status))));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| failed(http_err(e)))? {
        if body.len().saturating_add(chunk.len()) > MAX_METADATA_BYTES {
            return Err(failed(G2gError::Network(NetworkFailure::Stream)));
        }
        body.extend_from_slice(&chunk);
    }
    String::from_utf8(body).map_err(|_| failed(G2gError::Network(NetworkFailure::Stream)))
}

fn read_role_document(document: &str) -> Result<RoleCredentials, &'static str> {
    let document: serde_json::Value =
        serde_json::from_str(document).map_err(|_| "the role document is not JSON")?;
    if document["Code"] != "Success" {
        return Err("the role document has no Success code");
    }
    let text = |name: &str| {
        document[name]
            .as_str()
            .filter(|value| !value.is_empty())
            .map(String::from)
            .ok_or("the role document lacks a key, a token or an expiration")
    };
    Ok(RoleCredentials {
        credentials: Credentials {
            access_key: text("AccessKeyId")?,
            secret_key: text("SecretAccessKey")?,
            session_token: Some(text("Token")?),
        },
        expires_unix: parse_xs_datetime(&text("Expiration")?)
            .ok_or("the role document's Expiration is not a date")?,
    })
}
