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

#[cfg(any(feature = "dash", feature = "speke", feature = "onvif"))]
const SECS_PER_DAY: i64 = 86_400;
#[cfg(any(feature = "dash", feature = "speke", feature = "onvif"))]
const NANOS_PER_SEC: i64 = 1_000_000_000;

/// An `xs:dateTime` as nanoseconds since the Unix epoch: `CCYY-MM-DDThh:mm:ss`
/// with optional fractional seconds and an optional `Z` or `±hh:mm` zone. No
/// zone means UTC. `None` for anything malformed.
#[cfg(feature = "onvif")]
pub fn parse_utc_time(text: &str) -> Option<i64> {
    let (seconds, nanoseconds) = parse_date_time(text)?;
    seconds.checked_mul(NANOS_PER_SEC)?.checked_add(nanoseconds)
}

#[cfg(any(feature = "dash", feature = "speke"))]
pub(crate) fn parse_xs_datetime(text: &str) -> Option<f64> {
    let (seconds, nanoseconds) = parse_date_time(text)?;
    Some(seconds as f64 + nanoseconds as f64 / NANOS_PER_SEC as f64)
}

#[cfg(any(feature = "dash", feature = "speke", feature = "onvif"))]
fn parse_date_time(text: &str) -> Option<(i64, i64)> {
    let text = text.trim();
    let (date, rest) = text.split_once('T')?;
    let mut ymd = date.splitn(3, '-');
    let year = digits(ymd.next()?)?;
    let month = digits(ymd.next()?)?;
    let day = digits(ymd.next()?)?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    // The zone designator is a trailing `Z`, or a sign that is not the first
    // character (the time itself never starts with one).
    let (time, zone_secs) = match rest.strip_suffix('Z') {
        Some(t) => (t, 0),
        None => match rest.rfind(['+', '-']).filter(|&i| i > 0) {
            Some(i) => (&rest[..i], parse_zone_offset_secs(&rest[i..])?),
            None => (rest, 0),
        },
    };
    // Everything past the second colon is the seconds field, so a third colon
    // lands inside it and fails to parse rather than being ignored.
    let mut hms = time.splitn(3, ':');
    let hour = i64::from(digits(hms.next()?)?);
    let minute = i64::from(digits(hms.next()?)?);
    let seconds_field = hms.next()?;
    let (seconds_text, fraction_text) =
        seconds_field.split_once('.').unwrap_or((seconds_field, ""));
    let second = i64::from(digits(seconds_text)?);
    if !(0..24).contains(&hour) || !(0..60).contains(&minute) {
        return None;
    }
    // A leap second (`:60`) is legal in xs:dateTime and counts as the second
    // after it here, which is what a POSIX epoch can represent.
    if !(0..=60).contains(&second) {
        return None;
    }

    let days = days_from_civil(year.into(), month, day);
    let seconds = days * SECS_PER_DAY + hour * 3_600 + minute * 60 + second - zone_secs;
    Some((seconds, parse_fraction_nanos(fraction_text)?))
}

#[cfg(any(feature = "dash", feature = "speke", feature = "onvif"))]
fn digits(text: &str) -> Option<u32> {
    let all_digits = text.bytes().all(|byte| byte.is_ascii_digit());
    text.parse().ok().filter(|_| all_digits)
}

/// Fractional seconds (the digits after the decimal point) as nanoseconds,
/// padded or truncated to nine digits. An empty fraction is zero.
#[cfg(any(feature = "dash", feature = "speke", feature = "onvif"))]
fn parse_fraction_nanos(digits: &str) -> Option<i64> {
    const NANO_DIGITS: usize = 9;
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut nanos: i64 = 0;
    for i in 0..NANO_DIGITS {
        let digit = digits.as_bytes().get(i).map(|b| i64::from(b - b'0'));
        nanos = nanos * 10 + digit.unwrap_or(0);
    }
    Some(nanos)
}

/// A `+hh:mm` / `-hh:mm` zone designator as seconds east of UTC.
#[cfg(any(feature = "dash", feature = "speke", feature = "onvif"))]
fn parse_zone_offset_secs(text: &str) -> Option<i64> {
    let sign = if text.starts_with('-') { -1 } else { 1 };
    let (hours, minutes) = text.get(1..)?.split_once(':')?;
    let hours = i64::from(digits(hours)?);
    let minutes = i64::from(digits(minutes)?);
    if hours > 23 || minutes > 59 {
        return None;
    }
    Some(sign * (hours * 3_600 + minutes * 60))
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

#[cfg(all(test, any(feature = "dash", feature = "speke", feature = "onvif")))]
mod tests {
    use super::parse_date_time;

    #[test]
    fn a_number_with_a_second_sign_is_refused() {
        assert!(parse_date_time("2008-10-10T12:24:57-05:00").is_some());
        for text in [
            "2008-10-10T12:24:57+-5:00",
            "2008-10-10T12:24:57++5:00",
            "2008-10-10T12:24:57+05:-1",
            "2008-+1-10T12:24:57Z",
            "2008-10-10T+1:24:57Z",
        ] {
            assert_eq!(parse_date_time(text), None, "{text}");
        }
    }

    #[cfg(any(feature = "dash", feature = "speke"))]
    #[test]
    fn years_outside_the_range_of_i64_nanoseconds_are_read() {
        let seconds = |text| super::parse_xs_datetime(text).unwrap();
        assert_eq!(seconds("9999-12-31T23:59:59Z"), 253_402_300_799.0);
        assert_eq!(seconds("0001-01-01T00:00:00Z"), -62_135_596_800.0);
    }
}
