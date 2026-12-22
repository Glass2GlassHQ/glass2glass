// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "speke")]

#[path = "common/speke_server.rs"]
mod speke_server;

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use g2g_core::{MultiInputElement, PropValue};
use g2g_plugins::mp4muxn::Mp4MuxN;

use speke_server::{serve, Answer, CpixRequest, CONTENT_ID, WIDEVINE_SYSTEM_UUID};

const REGION: &str = "eu-west-1";
const ROLE: &str = "packager-role";
const METADATA_TOKEN: &str = "test-metadata-token";
const UNREACHABLE: &str = "http://127.0.0.1:9";
const WIDEVINE_PSSH: [u8; 32] = [
    0, 0, 0, 32, b'p', b's', b's', b'h', 0, 0, 0, 0, 0xed, 0xef, 0x8b, 0xa9, 0x79, 0xd6, 0x4a,
    0xce, 0xa3, 0xc8, 0x27, 0xdc, 0xd5, 0x1d, 0x21, 0xed, 0, 0, 0, 0,
];
const FIVE_HOURS_SECONDS: u64 = 5 * 3600;
// AWS SDKs refresh a role's credentials this close to their expiry
const TWO_MINUTES_SECONDS: u64 = 120;

fn work_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("m2926")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct Run {
    succeeded: bool,
    output: String,
    requests: Vec<CpixRequest>,
}

impl Run {
    // the access key id and session token of each signed key request
    fn signers(&self) -> Vec<(String, Option<String>)> {
        let header = |request: &CpixRequest, wanted: &str| {
            request
                .headers
                .iter()
                .find(|(name, _)| name == wanted)
                .map(|(_, value)| value.clone())
        };
        self.requests
            .iter()
            .map(|request| {
                let authorization = header(request, "authorization").unwrap();
                let (_, credential) = authorization.split_once("Credential=").unwrap();
                let (access_key, scope) = credential.split_once('/').unwrap();
                assert!(scope.contains(&format!("/{REGION}/execute-api/aws4_request")));
                (access_key.into(), header(request, "x-amz-security-token"))
            })
            .collect()
    }
}

// encrypts a clip with a key per 80 ms, in a process that has no AWS setting but `environment`
fn encrypt(home: &Path, source: &str, environment: &[(&str, &str)]) -> Run {
    let (url, requests) = serve(WIDEVINE_PSSH.to_vec(), |_| Answer::Key);
    let clip = format!(
        "{}/tests/fixtures/av_h264_aac.mp4",
        env!("CARGO_MANIFEST_DIR")
    );
    let pipeline = format!(
        "filesrc location={clip} ! qtdemux name=d d.video_0 ! h264parse ! \
         mp4mux fragment-duration=0 crypto-period-duration=80 encryption-scheme=cenc \
         key-server-url={url} content-id={CONTENT_ID} drm-system-ids={WIDEVINE_SYSTEM_UUID} \
         key-server-aws-region={REGION} key-server-aws-credentials={source} ! fakesink"
    );
    let mut command = Command::new(env!("CARGO_BIN_EXE_g2g-launch"));
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().to_uppercase().starts_with("AWS_") {
            command.env_remove(name);
        }
    }
    let output = command
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("AWS_SHARED_CREDENTIALS_FILE", home.join("credentials"))
        .env("AWS_CONFIG_FILE", home.join("config"))
        .env("AWS_EC2_METADATA_SERVICE_ENDPOINT", UNREACHABLE)
        .env("G2G_DEBUG", "*:7")
        .envs(environment.iter().copied())
        .args(pipeline.split_whitespace())
        .output()
        .unwrap();
    let requests = requests.lock().unwrap().clone();
    Run {
        succeeded: output.status.success(),
        output: String::from_utf8_lossy(&[output.stdout, output.stderr].concat()).into_owned(),
        requests,
    }
}

#[test]
fn a_profile_signs_with_its_access_keys() {
    let home = work_dir("profiles");
    std::fs::write(
        home.join("credentials"),
        "# comment\n\
         [default]\n\
         aws_access_key_id = DEFAULTKEY\n\
         aws_secret_access_key = default/secret+key=\n\
         \n\
         [studio]\n\
         aws_access_key_id=STUDIOKEY\n\
         aws_secret_access_key=studio-secret\n\
         aws_session_token=studio-token\n",
    )
    .unwrap();
    std::fs::write(
        home.join("config"),
        "[default]\n\
         region = us-east-1\n\
         [profile studio]\n\
         aws_access_key_id = SHADOWEDKEY\n\
         aws_secret_access_key = shadowed-secret\n\
         [profile only-config]\n\
         s3 =\n  aws_access_key_id = NESTEDKEY\n\
         aws_access_key_id = CONFIGKEY\n\
         aws_secret_access_key = config-secret\n\
         [profile assumed]\n\
         role_arn = arn:aws:iam::111122223333:role/packager\n\
         source_profile = default\n",
    )
    .unwrap();
    let no_variables: &[(&str, &str)] = &[];
    let cases = [
        ("profile", no_variables, "DEFAULTKEY", None),
        (
            "profile:studio",
            no_variables,
            "STUDIOKEY",
            Some("studio-token"),
        ),
        (
            "profile",
            &[("AWS_PROFILE", "studio")],
            "STUDIOKEY",
            Some("studio-token"),
        ),
        ("profile:only-config", no_variables, "CONFIGKEY", None),
    ];
    for (source, environment, access_key, token) in cases {
        let run = encrypt(&home, source, environment);
        assert!(run.succeeded, "{source}: {}", run.output);
        let signers = run.signers();
        assert!(signers.len() > 2, "{source}: a request per crypto period");
        for signer in signers {
            assert_eq!(signer, (access_key.into(), token.map(String::from)));
        }
        for secret in [
            "default/secret",
            "studio-secret",
            "studio-token",
            "config-secret",
        ] {
            assert!(!run.output.contains(secret), "{source} logs {secret}");
        }
    }
    for source in ["profile:assumed", "profile:missing"] {
        let run = encrypt(&home, source, &[]);
        assert!(!run.succeeded, "{source}");
        assert!(run.requests.is_empty(), "{source}");
    }
}

fn iso8601_in(seconds: u64) -> String {
    let expires = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + seconds;
    // 2026-01-01T00:00:00Z, and every month below has its true length
    let mut days = (expires - 1_767_225_600) / 86_400;
    let (mut year, mut month) = (2026, 0);
    let length = |year: u64, month: usize| match month {
        1 if year.is_multiple_of(4) => 29,
        1 => 28,
        3 | 5 | 8 | 10 => 30,
        _ => 31,
    };
    while days >= length(year, month) {
        days -= length(year, month);
        month += 1;
        if month == 12 {
            (year, month) = (year + 1, 0);
        }
    }
    let time = expires % 86_400;
    format!(
        "{year}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        month + 1,
        days + 1,
        time / 3600,
        time % 3600 / 60,
        time % 60
    )
}

fn role_document(access_key: &str, lifetime_seconds: u64) -> String {
    format!(
        r#"{{
  "Code" : "Success",
  "LastUpdated" : "2026-04-26T16:39:16Z",
  "Type" : "AWS-HMAC",
  "AccessKeyId" : "{access_key}",
  "SecretAccessKey" : "role-secret",
  "Token" : "role-token",
  "Expiration" : "{}"
}}"#,
        iso8601_in(lifetime_seconds)
    )
}

// a loopback IMDSv2, where `document` answers the Nth request for the role's credentials
fn metadata_service(
    document: impl Fn(usize) -> (u16, String) + Send + 'static,
) -> (String, Arc<Mutex<usize>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let fetches = Arc::new(Mutex::new(0));
    let counted = Arc::clone(&fetches);
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let lines: Vec<String> = BufReader::new(stream.try_clone().unwrap())
                .lines()
                .map(|line| line.unwrap().to_lowercase())
                .take_while(|line| !line.is_empty())
                .collect();
            let has = |header: &str| lines.iter().any(|line| line.starts_with(header));
            let authorized = has(&format!("x-aws-ec2-metadata-token: {METADATA_TOKEN}"));
            let role_path = format!("/latest/meta-data/iam/security-credentials/{ROLE}");
            let (status, body) = match lines[0].split_whitespace().collect::<Vec<_>>()[..] {
                ["put", "/latest/api/token", _]
                    if has("x-aws-ec2-metadata-token-ttl-seconds: ") =>
                {
                    (200, METADATA_TOKEN.into())
                }
                ["get", _, _] if !authorized => (401, String::new()),
                ["get", "/latest/meta-data/iam/security-credentials/", _] => {
                    (200, format!("{ROLE}\n"))
                }
                ["get", path, _] if path == role_path => {
                    let mut fetches = counted.lock().unwrap();
                    *fetches += 1;
                    document(*fetches)
                }
                _ => (404, String::new()),
            };
            let _ = write!(
                stream,
                "HTTP/1.1 {status} Answer\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (endpoint, fetches)
}

#[test]
fn an_instance_role_is_fetched_again_only_near_its_expiry() {
    let home = work_dir("role");
    let (endpoint, fetches) = metadata_service(|fetch| {
        (
            200,
            role_document(&format!("ROLEKEY{fetch}"), FIVE_HOURS_SECONDS),
        )
    });
    let run = encrypt(
        &home,
        "instance-role",
        &[("AWS_EC2_METADATA_SERVICE_ENDPOINT", &endpoint)],
    );
    assert!(run.succeeded, "{}", run.output);
    let signers = run.signers();
    assert!(signers.len() > 2);
    for signer in &signers {
        assert_eq!(*signer, ("ROLEKEY1".into(), Some("role-token".into())));
    }
    assert_eq!(*fetches.lock().unwrap(), 1);
    for secret in ["role-secret", "role-token", METADATA_TOKEN] {
        assert!(!run.output.contains(secret), "{secret} is logged");
    }

    let (endpoint, _) = metadata_service(|fetch| {
        (
            200,
            role_document(&format!("ROLEKEY{fetch}"), TWO_MINUTES_SECONDS),
        )
    });
    let run = encrypt(
        &home,
        "instance-role",
        &[("AWS_EC2_METADATA_SERVICE_ENDPOINT", &endpoint)],
    );
    assert!(run.succeeded, "{}", run.output);
    let access_keys: Vec<String> = run.signers().into_iter().map(|(key, _)| key).collect();
    let refreshed: Vec<String> = (1..=access_keys.len())
        .map(|fetch| format!("ROLEKEY{fetch}"))
        .collect();
    assert_eq!(access_keys, refreshed);
}

#[test]
fn a_failed_refresh_keeps_credentials_that_have_not_expired() {
    let home = work_dir("refresh");
    let (endpoint, fetches) = metadata_service(|fetch| match fetch {
        1 => (200, role_document("ROLEKEY", TWO_MINUTES_SECONDS)),
        _ => (503, String::new()),
    });
    let run = encrypt(
        &home,
        "instance-role",
        &[("AWS_EC2_METADATA_SERVICE_ENDPOINT", &endpoint)],
    );
    assert!(run.succeeded, "{}", run.output);
    assert!(run.signers().iter().all(|(key, _)| key == "ROLEKEY"));
    assert!(*fetches.lock().unwrap() > 1);
}

#[test]
fn an_instance_without_role_credentials_sends_no_key_request() {
    let home = work_dir("no-role");
    let failed = r#"{"Code" : "AssumeRoleUnauthorizedAccess"}"#;
    for (status, document) in [(404, ""), (200, failed), (200, "<html/>")] {
        let (endpoint, _) = metadata_service(move |_| (status, document.into()));
        let run = encrypt(
            &home,
            "instance-role",
            &[("AWS_EC2_METADATA_SERVICE_ENDPOINT", &endpoint)],
        );
        assert!(!run.succeeded, "{document}");
        assert!(run.requests.is_empty(), "{document}");
    }
    let (endpoint, fetches) =
        metadata_service(|_| (200, role_document("ROLEKEY", FIVE_HOURS_SECONDS)));
    let run = encrypt(
        &home,
        "instance-role",
        &[
            ("AWS_EC2_METADATA_SERVICE_ENDPOINT", &endpoint),
            ("AWS_EC2_METADATA_DISABLED", "true"),
        ],
    );
    assert!(!run.succeeded);
    assert_eq!(*fetches.lock().unwrap(), 0);
}

#[test]
fn the_credential_source_is_a_property() {
    const NAME: &str = "key-server-aws-credentials";
    let mut mux = Mp4MuxN::new(1);
    let text = |value: &str| PropValue::Str(value.into());
    assert_eq!(mux.get_property(NAME), Some(text("environment")));
    for source in ["profile", "profile:studio", "instance-role", "environment"] {
        mux.set_property(NAME, text(source)).unwrap();
        assert_eq!(mux.get_property(NAME), Some(text(source)));
    }
    for refused in ["", "sso", "profile:"] {
        assert!(mux.set_property(NAME, text(refused)).is_err(), "{refused}");
    }
}
