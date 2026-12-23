// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;
use core::time::Duration;

use g2g_core::log::Target;
use g2g_core::{g2g_error, G2gError, HardwareError, HttpTransportFailure};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, CONTENT_TYPE};
use reqwest::{Response, StatusCode, Version};

use crate::httphead::{head_len, HEAD_TERMINATOR, MAX_HEAD_BYTES};
use crate::httpsrc::unless_stalled;

const SHOUTCAST_STATUS_START: &[u8] = b"ICY ";

// an answered GET, from an HTTP server or from a SHOUTcast 1 server, whose status line is `ICY 200 OK`
#[derive(Debug)]
pub(crate) struct HttpResponse {
    response: Response,
    headers: HeaderMap,
    // the start of the body, read along with a SHOUTcast head
    read_ahead: Option<Vec<u8>>,
    timeout: Option<Duration>,
}

fn malformed() -> G2gError {
    G2gError::Hardware(HardwareError::HttpTransport(HttpTransportFailure::Request))
}

// `ICY 200 OK` and the header lines under it
fn parse_shoutcast_head(head: &[u8]) -> Option<(StatusCode, HeaderMap)> {
    let mut lines = head.split(|&byte| byte == b'\n').map(<[u8]>::trim_ascii);
    let status_line = lines.next()?.strip_prefix(SHOUTCAST_STATUS_START)?;
    let status = StatusCode::from_bytes(status_line.get(..3)?).ok()?;
    let headers = lines
        .filter_map(|line| {
            let colon = line.iter().position(|&byte| byte == b':')?;
            let name = HeaderName::from_bytes(line[..colon].trim_ascii()).ok()?;
            let value = HeaderValue::from_bytes(line[colon + 1..].trim_ascii()).ok()?;
            Some((name, value))
        })
        .collect();
    Some((status, headers))
}

impl HttpResponse {
    pub(crate) async fn read_head(
        mut response: Response,
        timeout: Option<Duration>,
    ) -> Result<Self, G2gError> {
        if response.version() != Version::HTTP_09 {
            return Ok(Self {
                headers: response.headers().clone(),
                response,
                read_ahead: None,
                timeout,
            });
        }
        // hyper hands a SHOUTcast head on as the body of an HTTP/0.9 answer
        let mut received = Vec::new();
        let head_end = loop {
            if let Some(head_end) = head_len(&received) {
                break head_end;
            }
            let compared = received.len().min(SHOUTCAST_STATUS_START.len());
            let is_shoutcast = received[..compared] == SHOUTCAST_STATUS_START[..compared];
            if !is_shoutcast || received.len() > MAX_HEAD_BYTES {
                g2g_error!(
                    Target::category("httpsrc"),
                    "{} answers with neither HTTP/1 nor SHOUTcast",
                    response.url()
                );
                return Err(malformed());
            }
            let chunk = unless_stalled(timeout, response.chunk()).await?;
            received.extend_from_slice(&chunk.ok_or_else(malformed)?);
        };
        let (status, headers) =
            parse_shoutcast_head(&received[..head_end]).ok_or_else(malformed)?;
        if !status.is_success() {
            return Err(G2gError::Hardware(HardwareError::Http(status.as_u16())));
        }
        Ok(Self {
            response,
            headers,
            read_ahead: Some(received.split_off(head_end + HEAD_TERMINATOR.len())),
            timeout,
        })
    }

    pub(crate) fn headers(&self) -> &HeaderMap {
        &self.headers
    }

    pub(crate) fn content_type(&self) -> Option<&str> {
        self.headers.get(CONTENT_TYPE)?.to_str().ok()
    }

    pub(crate) fn status(&self) -> StatusCode {
        self.response.status()
    }

    pub(crate) fn content_length(&self) -> Option<u64> {
        self.response.content_length()
    }

    pub(crate) async fn chunk(&mut self) -> Result<Option<Vec<u8>>, G2gError> {
        if let Some(read_ahead) = self.read_ahead.take() {
            return Ok(Some(read_ahead));
        }
        let chunk = unless_stalled(self.timeout, self.response.chunk()).await?;
        Ok(chunk.map(|bytes| bytes.to_vec()))
    }
}
