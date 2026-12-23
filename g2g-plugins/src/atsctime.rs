// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;

use crate::xmlutil::{civil_signed, days_from_civil};

const HOUR_SECONDS: i64 = 3600;
const DAY_SECONDS: i64 = 24 * HOUR_SECONDS;
// ANSI/SCTE 65 annex E announces a change less than one month ahead, and February has the fewest days
const ANNOUNCED_AHEAD_SECONDS: i64 = 28 * DAY_SECONDS;

pub(crate) const DEFAULT_TIME_ZONE: &str = "UTC0";

// POSIX TZ: hours and minutes west of Greenwich, and the rule of the two yearly changes
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TimeZone {
    text: String,
    offset_seconds: i64,
    daylight: Option<DaylightSaving>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DaylightSaving {
    offset_seconds: i64,
    start: YearlyDate,
    end: YearlyDate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct YearlyDate {
    month: u32,
    // 5 is the last one of the month
    week: i64,
    // from Sunday
    weekday: i64,
    seconds: i64,
}

#[derive(Debug, Clone, Copy)]
struct Change {
    unix_seconds: i64,
    // on the clock before the change
    local_seconds: i64,
    daylight_saving: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StationTime {
    pub(crate) utc_offset_minutes: i64,
    pub(crate) daylight_saving: bool,
    pub(crate) next_change: Option<LocalHour>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LocalHour {
    pub(crate) day_of_month: u8,
    pub(crate) hour: u8,
}

impl Default for TimeZone {
    fn default() -> Self {
        Self {
            text: DEFAULT_TIME_ZONE.into(),
            offset_seconds: 0,
            daylight: None,
        }
    }
}

impl TimeZone {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        let (offset_seconds, rest) = zone_offset(after_zone_name(text)?)?;
        let daylight = match rest {
            "" => None,
            _ => Some(DaylightSaving::parse(rest, offset_seconds)?),
        };
        Some(Self {
            text: text.into(),
            offset_seconds,
            daylight,
        })
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.text
    }

    pub(crate) fn station_time(&self, unix_seconds: u64) -> StationTime {
        let now = unix_seconds as i64;
        let standard = StationTime {
            utc_offset_minutes: self.offset_seconds / 60,
            daylight_saving: false,
            next_change: None,
        };
        let Some(daylight) = &self.daylight else {
            return standard;
        };
        let (this_year, ..) = civil_signed(now + self.offset_seconds);
        let mut changes: [Change; 6] = core::array::from_fn(|index| {
            let year = this_year - 1 + index as i64 / 2;
            match index % 2 {
                0 => daylight.start.change(year, self.offset_seconds, true),
                _ => daylight.end.change(year, daylight.offset_seconds, false),
            }
        });
        changes.sort_by_key(|change| change.unix_seconds);
        let passed = changes.partition_point(|change| change.unix_seconds <= now);
        let daylight_saving = changes[..passed]
            .last()
            .is_some_and(|change| change.daylight_saving);
        let offset_seconds = match daylight_saving {
            true => daylight.offset_seconds,
            false => self.offset_seconds,
        };
        StationTime {
            utc_offset_minutes: offset_seconds / 60,
            daylight_saving,
            next_change: changes
                .get(passed)
                .filter(|change| change.unix_seconds - now < ANNOUNCED_AHEAD_SECONDS)
                .map(|change| {
                    let (_, _, day, hour, ..) = civil_signed(change.local_seconds);
                    LocalHour {
                        day_of_month: day as u8,
                        hour: hour as u8,
                    }
                }),
        }
    }
}

impl DaylightSaving {
    fn parse(text: &str, standard_offset_seconds: i64) -> Option<Self> {
        let (zone, rule) = text.split_once(',')?;
        let offset_seconds = match after_zone_name(zone)? {
            "" => standard_offset_seconds + HOUR_SECONDS,
            offset => zone_offset(offset).filter(|(_, rest)| rest.is_empty())?.0,
        };
        let (start, end) = rule.split_once(',')?;
        Some(Self {
            offset_seconds,
            start: YearlyDate::parse(start)?,
            end: YearlyDate::parse(end)?,
        })
    }
}

impl YearlyDate {
    fn parse(text: &str) -> Option<Self> {
        const DEFAULT_SECONDS: i64 = 2 * HOUR_SECONDS;
        // RFC 9636 3.3.1 allows a week of hours either way
        const MAX_HOURS: i64 = 167;
        let (date, seconds) = match text.split_once('/') {
            Some((date, time)) => {
                let (seconds, rest) = clock_time(time, MAX_HOURS)?;
                (date, rest.is_empty().then_some(seconds)?)
            }
            None => (text, DEFAULT_SECONDS),
        };
        let mut fields = date.strip_prefix('M')?.split('.');
        let mut field = |valid: core::ops::RangeInclusive<i64>| {
            let (number, rest) = leading_number(fields.next()?)?;
            (rest.is_empty() && valid.contains(&number)).then_some(number)
        };
        let parsed = Self {
            month: field(1..=12)? as u32,
            week: field(1..=5)?,
            weekday: field(0..=6)?,
            seconds,
        };
        fields.next().is_none().then_some(parsed)
    }

    fn change(&self, year: i64, offset_seconds: i64, daylight_saving: bool) -> Change {
        const EPOCH_WEEKDAY: i64 = 4;
        let month_start = days_from_civil(year, self.month, 1);
        let next_month_start = match self.month {
            12 => days_from_civil(year + 1, 1, 1),
            month => days_from_civil(year, month + 1, 1),
        };
        let first_weekday = (month_start + EPOCH_WEEKDAY).rem_euclid(7);
        let first = month_start + (self.weekday - first_weekday).rem_euclid(7);
        let mut day = first + (self.week - 1) * 7;
        if day >= next_month_start {
            day -= 7;
        }
        let local_seconds = day * DAY_SECONDS + self.seconds;
        Change {
            unix_seconds: local_seconds - offset_seconds,
            local_seconds,
            daylight_saving,
        }
    }
}

// a name is letters, or anything between angle brackets
fn after_zone_name(text: &str) -> Option<&str> {
    const MIN_NAME_LEN: usize = 3;
    let (name_len, rest) = match text.strip_prefix('<') {
        Some(quoted) => {
            let (name, rest) = quoted.split_once('>')?;
            (name.len(), rest)
        }
        None => {
            let rest = text.trim_start_matches(|c: char| c.is_ascii_alphabetic());
            (text.len() - rest.len(), rest)
        }
    };
    (name_len >= MIN_NAME_LEN).then_some(rest)
}

// seconds east of Greenwich, which POSIX counts west
fn zone_offset(text: &str) -> Option<(i64, &str)> {
    const MAX_HOURS: i64 = 24;
    let (west, rest) = clock_time(text, MAX_HOURS)?;
    Some((-west, rest))
}

// [+-]hh[:mm]
fn clock_time(text: &str, max_hours: i64) -> Option<(i64, &str)> {
    let (sign, digits) = match text.strip_prefix('-') {
        Some(digits) => (-1, digits),
        None => (1, text.strip_prefix('+').unwrap_or(text)),
    };
    let (hours, rest) = leading_number(digits)?;
    let (minutes, rest) = match rest.strip_prefix(':') {
        Some(minutes) => leading_number(minutes)?,
        None => (0, rest),
    };
    (hours <= max_hours && minutes < 60)
        .then_some((sign * (hours * HOUR_SECONDS + minutes * 60), rest))
}

fn leading_number(text: &str) -> Option<(i64, &str)> {
    let rest = text.trim_start_matches(|c: char| c.is_ascii_digit());
    let number: u16 = text[..text.len() - rest.len()].parse().ok()?;
    Some((number.into(), rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(zone: &str, year: i64, month: u32, day: u32, utc_seconds: i64) -> StationTime {
        let unix_seconds = days_from_civil(year, month, day) * DAY_SECONDS + utc_seconds;
        let zone = TimeZone::parse(zone).unwrap();
        zone.station_time(unix_seconds as u64)
    }

    fn change(day_of_month: u8, hour: u8) -> Option<LocalHour> {
        Some(LocalHour { day_of_month, hour })
    }

    #[test]
    fn new_york_goes_through_the_states_of_annex_e() {
        const NEW_YORK: &str = "EST5EDT,M3.2.0,M11.1.0";
        // 2027-03-14 02:00 EST and 2027-11-07 02:00 EDT
        const SPRING: i64 = 7 * HOUR_SECONDS;
        const AUTUMN: i64 = 6 * HOUR_SECONDS;
        let state = |utc_offset_minutes, daylight_saving, next_change| StationTime {
            utc_offset_minutes,
            daylight_saving,
            next_change,
        };
        let cases = [
            ((1, 10, 0), state(-300, false, None)),
            ((2, 14, SPRING), state(-300, false, None)),
            ((2, 14, SPRING + 1), state(-300, false, change(14, 2))),
            ((3, 14, SPRING - 1), state(-300, false, change(14, 2))),
            ((3, 14, SPRING), state(-240, true, None)),
            ((7, 1, 0), state(-240, true, None)),
            ((11, 7, AUTUMN - 1), state(-240, true, change(7, 2))),
            ((11, 7, AUTUMN), state(-300, false, None)),
        ];
        for ((month, day, seconds), expected) in cases {
            let found = at(NEW_YORK, 2027, month, day, seconds);
            assert_eq!(found, expected, "{month}-{day} {seconds}");
        }
    }

    #[test]
    fn a_southern_summer_spans_the_new_year() {
        const ADELAIDE: &str = "ACST-9:30ACDT,M10.1.0,M4.1.0/3";
        let january = at(ADELAIDE, 2027, 1, 1, 0);
        assert_eq!(
            (january.utc_offset_minutes, january.daylight_saving),
            (630, true)
        );
        let july = at(ADELAIDE, 2027, 7, 1, 0);
        assert_eq!(
            (july.utc_offset_minutes, july.daylight_saving),
            (570, false)
        );
        assert_eq!(at(ADELAIDE, 2027, 4, 1, 0).next_change, change(4, 3));
    }

    #[test]
    fn a_change_before_midnight_falls_on_the_day_before() {
        // Nuuk changes on the Saturday before the last Sunday of March
        let nuuk = at("<-02>2<-01>,M3.5.0/-1,M10.5.0/0", 2027, 3, 20, 0);
        assert_eq!(nuuk.next_change, change(27, 23));
    }

    #[test]
    fn a_zone_that_leaves_something_open_is_refused() {
        for zone in [
            "",
            "America/New_York",
            "EST",
            "EST5EDT",
            "EST5EDT,M3.2.0",
            "EST25",
            "E5",
            "EST5EDT,M13.2.0,M11.1.0",
            "EST5EDT,M3.2.7,M11.1.0",
            "EST5EDT,J60,J300",
            "EST5EDT,M3.2.0.1,M11.1.0",
            "EST5EDT,M3.2.0/2x,M11.1.0",
            "EST99999999",
        ] {
            assert_eq!(TimeZone::parse(zone), None, "{zone}");
        }
        let fixed = TimeZone::parse("CST6").unwrap().station_time(0);
        assert_eq!((fixed.utc_offset_minutes, fixed.next_change), (-360, None));
    }
}
