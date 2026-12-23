// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! `file://` URIs to paths and back. A path without a leading slash is relative
//! to the working directory, in both directions.

use alloc::format;
use alloc::string::String;

use g2g_core::runtime::Uri;

const SCHEME: &str = "file";
const LOCAL_HOST: &str = "localhost";

/// `/clip.mp4` for `localhost/clip.mp4`, `None` for any other start.
fn without_local_host(rest: &str) -> Option<&str> {
    let (host, path) = rest.split_at_checked(LOCAL_HOST.len())?;
    (host.eq_ignore_ascii_case(LOCAL_HOST) && path.starts_with('/')).then_some(path)
}

/// The path in what follows `file://`, `None` for a malformed escape.
pub(crate) fn rest_to_path(rest: &str) -> Option<String> {
    let rest = without_local_host(rest).unwrap_or(rest);
    // windows rejects `/C:/clip.mp4` with os error 123
    let path = match rest.strip_prefix('/') {
        Some(path)
            if cfg!(windows)
                && matches!(path.as_bytes(), [drive, b':', ..] if drive.is_ascii_alphabetic()) =>
        {
            path
        }
        _ => rest,
    };
    String::from_utf8(crate::dataurisrc::percent_decode(path)?).ok()
}

/// The path of a `file://` URI, `None` for another scheme.
pub(crate) fn uri_to_path(uri: &str) -> Option<String> {
    let parsed = Uri::parse(uri)?;
    if parsed.scheme != SCHEME || parsed.rest.is_empty() {
        return None;
    }
    rest_to_path(parsed.rest)
}

pub(crate) fn path_to_uri(path: &str) -> String {
    let relative = without_local_host(path).map_or("", |_| "./");
    format!("{SCHEME}://{relative}{}", path.replace('%', "%25"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_survives_the_trip_through_a_uri() {
        for path in ["/tmp/50%.wav", "x%20y.wav", "/tmp/a b.wav"] {
            assert_eq!(uri_to_path(&path_to_uri(path)).as_deref(), Some(path));
        }
        assert_eq!(
            uri_to_path(&path_to_uri("localhost/a.wav")).as_deref(),
            Some("./localhost/a.wav")
        );
    }

    #[test]
    fn localhost_is_a_host_and_not_a_folder() {
        for host in ["localhost", "LOCALHOST"] {
            let uri = format!("file://{host}/tmp/a.wav");
            assert_eq!(uri_to_path(&uri).as_deref(), Some("/tmp/a.wav"));
        }
        assert_eq!(
            uri_to_path("file://localhost.wav").as_deref(),
            Some("localhost.wav")
        );
    }
}
