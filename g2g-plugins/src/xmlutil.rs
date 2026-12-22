// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! XML escaping and ISO-8601 UTC formatting shared by the XML-emitting
//! elements (`cotsink`, `onvif`). Always compiled, no_std + alloc.

use alloc::format;
use alloc::string::String;

/// XML-escape a string for an attribute value or element text, and drop the C0
/// control characters XML 1.0 does not admit in either form.
pub(crate) fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

/// civil_from_days (Howard Hinnant): days since 1970-01-01 -> (year, month,
/// day), so no chrono dependency is needed. Also the calendar half of the
/// overlays' strftime rendering.
pub(crate) fn civil(secs: u64) -> (i64, i64, i64, u64, u64, u64) {
    civil_signed(secs as i64)
}

/// `civil` for a timestamp that may predate 1970, as `timeoverlay`'s
/// 1900-01-01 date epoch does. Euclidean division so a negative `secs` still
/// yields a time of day in `[0, 86400)` and the day it belongs to.
pub(crate) fn civil_signed(secs: i64) -> (i64, i64, i64, u64, u64, u64) {
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400) as u64;
    let (hh, mm, ss) = (tod / 3_600, (tod % 3_600) / 60, tod % 60);

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d, hh, mm, ss)
}

/// Inverse of the date half of `civil_signed` (Hinnant's `days_from_civil`):
/// days from 1970-01-01 to a proleptic-Gregorian date, negative before it. The
/// year is shifted to start in March so the leap day lands at the end of the
/// era.
pub(crate) fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = if month > 2 { month - 3 } else { month + 9 } as i64; // March = 0
    let doy = (153 * mp + 2) / 5 + day as i64 - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Parse an `xs:dateTime` (`2026-08-03T20:45:39.541Z`, or with a `+HH:MM` /
/// `-HH:MM` zone offset, or naive = UTC) to unix seconds. Manifest input, so
/// every field is range-checked and anything malformed yields `None` rather
/// than a bogus live-edge anchor.
#[cfg(any(feature = "dash", feature = "speke"))]
pub(crate) fn parse_xs_datetime(s: &str) -> Option<f64> {
    let (date, rest) = s.trim().split_once('T')?;
    let mut ymd = date.split('-');
    let year: i64 = ymd.next()?.parse().ok()?;
    let month: u32 = ymd.next()?.parse().ok()?;
    let day: u32 = ymd.next()?.parse().ok()?;
    if ymd.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    // Split the zone designator off the time: 'Z', or a sign that is not the
    // first character (the time itself never starts with one).
    let (time, zone_secs) = match rest.strip_suffix('Z') {
        Some(t) => (t, 0.0),
        None => match rest.rfind(['+', '-']).filter(|&i| i > 0) {
            Some(i) => (&rest[..i], parse_zone_offset(&rest[i..])?),
            None => (rest, 0.0),
        },
    };
    let mut hms = time.split(':');
    let hour: u32 = hms.next()?.parse().ok()?;
    let minute: u32 = hms.next()?.parse().ok()?;
    let second: f64 = hms.next()?.parse().ok()?;
    if hms.next().is_some() || hour > 23 || minute > 59 || !(0.0..61.0).contains(&second) {
        return None;
    }

    let days = days_from_civil(year, month, day);
    Some(days as f64 * 86_400.0 + hour as f64 * 3600.0 + minute as f64 * 60.0 + second - zone_secs)
}

/// Parse a `+HH:MM` / `-HH:MM` zone designator to seconds east of UTC.
#[cfg(any(feature = "dash", feature = "speke"))]
fn parse_zone_offset(s: &str) -> Option<f64> {
    let sign = if s.starts_with('-') { -1.0 } else { 1.0 };
    let (h, m) = s[1..].split_once(':')?;
    let h: u32 = h.parse().ok()?;
    let m: u32 = m.parse().ok()?;
    if h > 23 || m > 59 {
        return None;
    }
    Some(sign * (h as f64 * 3600.0 + m as f64 * 60.0))
}

/// Format a UNIX timestamp as an ISO-8601 UTC `xsd:dateTime` (no fractional
/// seconds, `Z` zone), the form ONVIF expects for `Created`.
#[cfg(feature = "onvif")]
pub(crate) fn iso8601_utc(secs: u64) -> String {
    let (year, m, d, hh, mm, ss) = civil(secs);
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

#[cfg(feature = "onvif")]
pub(crate) fn iso8601_utc_ns(unix_nanos: i64) -> String {
    let nanos = unix_nanos.rem_euclid(1_000_000_000);
    let (year, m, d, hh, mm, ss) = civil_signed(unix_nanos.div_euclid(1_000_000_000));
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{nanos:09}Z")
}

/// Format microseconds since the Unix epoch as
/// `CCYY-MM-DDThh:mm:ss.ssssssZ`, the W3C XML `xs:dateTime` profile pytak
/// writes for CoT `time` / `start` / `stale` (`W3C_XML_DATETIME =
/// "%Y-%m-%dT%H:%M:%S.%fZ"`, Python `%f` being 6 digits, always UTC with a
/// literal `Z`). Six digits is also the exact resolution of ST 0601 tag 2, so
/// no precision is lost.
pub(crate) fn iso8601_utc_us(unix_us: u64) -> String {
    let us = unix_us % 1_000_000;
    let (year, m, d, hh, mm, ss) = civil(unix_us / 1_000_000);
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{us:06}Z")
}
