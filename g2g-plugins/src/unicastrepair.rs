// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::ops::Range;
use core::pin::Pin;
use core::task::{Context, Poll};
use core::time::Duration;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use std::time::Instant;

use tokio::task::{AbortHandle, JoinSet};
use tokio::time::Sleep;

use g2g_core::log::Target;
use g2g_core::{g2g_debug, g2g_warn, G2gError};

use crate::fetch::{get_range_bytes_retrying, net_err, FetchRetry};
use crate::rist::random_u32;
use crate::route::child;

const MAX_BASE_URLS: usize = 16;
// a file that is neither received nor fetched by then no longer holds up the ones after it
const MAX_REPAIR_WAIT: Duration = Duration::from_secs(5);
// the default of `max_sess` in GPAC's routein
const MAX_FETCHES: usize = 1;
// two gaps this close are fetched with one request, the default of `range_merge` in GPAC's routein
const MERGED_GAP_DISTANCE: usize = 10_000;
const MAX_RANGE_REQUESTS: usize = 16;
const MAX_REDIRECTS: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq)]
struct WeightedBaseUrl {
    url: String,
    weight: u32,
}

// ETSI TS 103 769 10.2.3.12 and 10.2.3.13
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RepairParameters {
    reception_timeout: Duration,
    fixed_back_off: Duration,
    random_back_off: Duration,
    object_base_uri: String,
    base_urls: Vec<WeightedBaseUrl>,
}

pub(crate) fn repair_parameters(transport_session: roxmltree::Node) -> Option<RepairParameters> {
    let node = child(transport_session, "UnicastRepairParameters")?;
    let milliseconds = |text: &str| {
        text.parse::<u32>()
            .ok()
            .map(|ms| Duration::from_millis(ms.into()))
    };
    let back_off = |name| milliseconds(node.attribute(name).unwrap_or("0"));
    let base_urls = node
        .children()
        .filter(|node| node.tag_name().name() == "BaseURL")
        .filter_map(|base_url| {
            Some(WeightedBaseUrl {
                url: base_url.text()?.trim().into(),
                weight: base_url
                    .attribute("relativeWeight")
                    .unwrap_or("1")
                    .parse()
                    .ok()?,
            })
        })
        .filter(|base_url| base_url.weight > 0)
        .take(MAX_BASE_URLS)
        .collect();
    Some(RepairParameters {
        reception_timeout: milliseconds(node.attribute("transportObjectReceptionTimeout")?)?,
        fixed_back_off: back_off("fixedBackOffPeriod")?,
        random_back_off: back_off("randomBackOffPeriod")?,
        object_base_uri: node
            .attribute("transportObjectBaseURI")
            .unwrap_or_default()
            .into(),
        base_urls,
    })
}

impl RepairParameters {
    // the server `random` picks by weight, then the others in case it fails
    fn urls(&self, object_uri: &str, random: u32) -> Vec<String> {
        let path = object_uri
            .strip_prefix(self.object_base_uri.as_str())
            .unwrap_or(object_uri);
        if self.base_urls.is_empty() {
            return Vec::from([path.into()]);
        }
        let total: u64 = self
            .base_urls
            .iter()
            .map(|base| u64::from(base.weight))
            .sum();
        let mut pick = (u128::from(total) * u128::from(random)) >> u32::BITS;
        let mut picked = 0;
        for (index, base) in self.base_urls.iter().enumerate() {
            picked = index;
            match pick.checked_sub(base.weight.into()) {
                Some(rest) => pick = rest,
                None => break,
            }
        }
        let (before, from_picked) = self.base_urls.split_at(picked);
        from_picked
            .iter()
            .chain(before)
            .map(|base| alloc::format!("{}{path}", base.url))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UnfinishedFile {
    pub(crate) file: FileNumber,
    // the URI of the whole segment, and where in it a chunk starts
    pub(crate) uri: String,
    pub(crate) offset: usize,
    pub(crate) length: usize,
    pub(crate) missing: Vec<Range<usize>>,
    pub(crate) last_packet: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileNumber {
    pub(crate) tsi: u32,
    pub(crate) number: u32,
}

#[derive(Debug)]
struct RepairedFile {
    file: FileNumber,
    // `None` when no server had the missing bytes
    parts: Option<Vec<(usize, Vec<u8>)>>,
}

#[derive(Debug)]
struct ScheduledRepair {
    file: FileNumber,
    due: Instant,
    give_up: Instant,
    back_off: Duration,
    fetch: Option<AbortHandle>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RepairOutcome {
    Fetched(FileNumber, Vec<(usize, Vec<u8>)>),
    GivenUp(FileNumber),
}

#[derive(Debug)]
pub(crate) struct UnicastRepair {
    client: reqwest::Client,
    allowed_hosts: Vec<String>,
    scheduled: Vec<ScheduledRepair>,
    fetches: JoinSet<RepairedFile>,
    timer: Option<Pin<Box<Sleep>>>,
    // what is fetched never exceeds what the multicast brought, so a small datagram cannot cause a large download
    fetch_allowance: usize,
}

// `hosts` has host names, with a port where it is not the scheme's default
fn is_allowed(url: &reqwest::Url, hosts: &[String]) -> bool {
    let Some(host) = url
        .host_str()
        .filter(|_| matches!(url.scheme(), "http" | "https"))
    else {
        return false;
    };
    let authority = match url.port() {
        Some(port) => alloc::format!("{host}:{port}"),
        None => host.into(),
    };
    hosts
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(&authority))
}

fn merge_close_ranges(missing: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut merged: Vec<Range<usize>> = Vec::new();
    for range in missing {
        match merged.last_mut() {
            Some(last) if range.start - last.end <= MERGED_GAP_DISTANCE => last.end = range.end,
            _ => merged.push(range.clone()),
        }
    }
    match (merged.first(), merged.last()) {
        (Some(first), Some(last)) if merged.len() > MAX_RANGE_REQUESTS => {
            core::iter::once(first.start..last.end).collect()
        }
        _ => merged,
    }
}

async fn fetch_ranges(
    client: &reqwest::Client,
    url: &str,
    offset: usize,
    ranges: &[Range<usize>],
    max: usize,
) -> Option<Vec<(usize, Vec<u8>)>> {
    let mut parts = Vec::with_capacity(ranges.len());
    for range in ranges {
        let length = range.len();
        let bytes = get_range_bytes_retrying(
            client,
            url,
            (offset + range.start) as u64,
            length as u64,
            max,
            FetchRetry::BUDGETED,
        )
        .await
        .ok()
        .filter(|bytes| bytes.len() == length)?;
        parts.push((range.start, bytes));
    }
    Some(parts)
}

impl UnicastRepair {
    pub(crate) fn new(allowed_hosts: &[String]) -> Result<Self, G2gError> {
        let hosts = allowed_hosts.to_vec();
        let redirects = reqwest::redirect::Policy::custom(move |redirect| {
            if redirect.previous().len() > MAX_REDIRECTS {
                return redirect.error("too many redirects");
            }
            if !is_allowed(redirect.url(), &hosts) {
                return redirect.error("a redirect to a host that is not in unicast-repair-hosts");
            }
            redirect.follow()
        });
        Ok(Self {
            client: reqwest::Client::builder()
                .redirect(redirects)
                .build()
                .map_err(net_err)?,
            allowed_hosts: allowed_hosts.to_vec(),
            scheduled: Vec::new(),
            fetches: JoinSet::new(),
            timer: None,
            fetch_allowance: 0,
        })
    }

    pub(crate) fn datagram_received(&mut self, length: usize) {
        self.fetch_allowance = self.fetch_allowance.saturating_add(length);
    }

    fn schedule(&mut self, unfinished: &[(UnfinishedFile, RepairParameters)]) {
        self.scheduled.retain(|scheduled| {
            let still_unfinished = unfinished
                .iter()
                .any(|(file, _)| file.file == scheduled.file);
            if let Some(fetch) = scheduled.fetch.as_ref().filter(|_| !still_unfinished) {
                fetch.abort();
            }
            still_unfinished
        });
        for (file, parameters) in unfinished {
            let known = self
                .scheduled
                .iter()
                .position(|scheduled| scheduled.file == file.file);
            let index = known.unwrap_or_else(|| {
                let random_back_off =
                    parameters.random_back_off.as_nanos() * u128::from(random_u32());
                self.scheduled.push(ScheduledRepair {
                    file: file.file,
                    due: file.last_packet,
                    give_up: file.last_packet,
                    back_off: parameters.fixed_back_off
                        + Duration::from_nanos((random_back_off >> u32::BITS) as u64),
                    fetch: None,
                });
                self.scheduled.len() - 1
            });
            let scheduled = &mut self.scheduled[index];
            scheduled.due = file.last_packet + parameters.reception_timeout + scheduled.back_off;
            scheduled.give_up = file.last_packet + MAX_REPAIR_WAIT;
        }
    }

    // false when the file cannot be fetched
    fn start_fetch(&mut self, file: &UnfinishedFile, parameters: &RepairParameters) -> bool {
        let urls: Vec<String> = parameters
            .urls(&file.uri, random_u32())
            .iter()
            .filter_map(|url| reqwest::Url::parse(url).ok())
            .filter(|url| is_allowed(url, &self.allowed_hosts))
            .map(String::from)
            .collect();
        if urls.is_empty() {
            g2g_warn!(
                Target::category("routesrc"),
                "no server in unicast-repair-hosts has {}, dropping it",
                file.uri
            );
            return false;
        }
        let ranges = merge_close_ranges(&file.missing);
        let fetched_len = ranges.iter().map(ExactSizeIterator::len).sum::<usize>();
        let Some(allowance) = self.fetch_allowance.checked_sub(fetched_len) else {
            g2g_warn!(
                Target::category("routesrc"),
                "{} lacks {fetched_len} bytes, more than the multicast session has delivered, dropping it",
                file.uri
            );
            return false;
        };
        self.fetch_allowance = allowance;
        g2g_debug!(
            Target::category("routesrc"),
            "fetching {fetched_len} lost bytes of {} from {}",
            file.uri,
            urls[0]
        );
        let client = self.client.clone();
        // a server that ignores the Range header sends the whole file
        let max = file.offset + file.length;
        let (file_number, offset) = (file.file, file.offset);
        let fetch = self.fetches.spawn(async move {
            let mut parts = None;
            for url in &urls {
                parts = fetch_ranges(&client, url, offset, &ranges, max).await;
                if parts.is_some() {
                    break;
                }
            }
            RepairedFile {
                file: file_number,
                parts,
            }
        });
        if let Some(scheduled) = self
            .scheduled
            .iter_mut()
            .find(|scheduled| scheduled.file == file_number)
        {
            scheduled.fetch = Some(fetch);
        }
        true
    }

    // ready with what became of a file, `unfinished` having every one the played flows wait for
    pub(crate) fn poll(
        &mut self,
        cx: &mut Context<'_>,
        unfinished: &[(UnfinishedFile, RepairParameters)],
    ) -> Poll<RepairOutcome> {
        self.schedule(unfinished);
        loop {
            if let Poll::Ready(Some(joined)) = self.fetches.poll_join_next(cx) {
                // a fetch is aborted once its file is finished or given up
                let Ok(repaired) = joined else {
                    continue;
                };
                return Poll::Ready(match repaired.parts {
                    Some(parts) => RepairOutcome::Fetched(repaired.file, parts),
                    None => RepairOutcome::GivenUp(repaired.file),
                });
            }
            let now = Instant::now();
            let late = self
                .scheduled
                .iter()
                .find(|scheduled| scheduled.give_up <= now);
            if let Some(late) = late {
                return Poll::Ready(RepairOutcome::GivenUp(late.file));
            }
            let may_fetch = self.fetches.len() < MAX_FETCHES;
            let next_due = self
                .scheduled
                .iter()
                .filter(|scheduled| may_fetch && scheduled.fetch.is_none())
                .min_by_key(|scheduled| scheduled.due)
                .map(|scheduled| (scheduled.file, scheduled.due));
            if let Some((number, _)) = next_due.filter(|(_, due)| *due <= now) {
                let started = unfinished
                    .iter()
                    .find(|(file, _)| file.file == number)
                    .is_some_and(|(file, parameters)| self.start_fetch(file, parameters));
                if started {
                    continue;
                }
                return Poll::Ready(RepairOutcome::GivenUp(number));
            }
            let give_ups = self.scheduled.iter().map(|scheduled| scheduled.give_up);
            let Some(wake) = give_ups.chain(next_due.map(|(_, due)| due)).min() else {
                self.timer = None;
                return Poll::Pending;
            };
            let timer = self
                .timer
                .insert(Box::pin(tokio::time::sleep_until(wake.into())));
            if timer.as_mut().poll(cx).is_pending() {
                return Poll::Pending;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST_SERVER: &str = "http://one.example.com/";
    const SECOND_SERVER: &str = "http://two.example.com/";

    fn parameters(base_urls: &str) -> RepairParameters {
        let xml = alloc::format!(
            "<MulticastTransportSession><UnicastRepairParameters transportObjectReceptionTimeout=\"0\" transportObjectBaseURI=\"tag:example.com,2026:\">{base_urls}</UnicastRepairParameters></MulticastTransportSession>"
        );
        let document = roxmltree::Document::parse(&xml).unwrap();
        repair_parameters(document.root_element()).unwrap()
    }

    #[test]
    fn the_weights_pick_a_server_and_the_others_follow() {
        let parameters = parameters(&alloc::format!(
            "<BaseURL relativeWeight=\"3\">{FIRST_SERVER}</BaseURL><BaseURL relativeWeight=\"0\">http://off.example.com/</BaseURL><BaseURL>{SECOND_SERVER}</BaseURL>"
        ));
        let urls = |random| parameters.urls("tag:example.com,2026:a/1.m4s", random);
        let first = alloc::format!("{FIRST_SERVER}a/1.m4s");
        let second = alloc::format!("{SECOND_SERVER}a/1.m4s");
        assert_eq!(urls(0), [first.clone(), second.clone()]);
        assert_eq!(urls(u32::MAX / 4 * 3 - 1), [first.clone(), second.clone()]);
        assert_eq!(urls(u32::MAX), [second, first]);
    }

    #[test]
    fn only_the_hosts_listed_are_allowed() {
        let hosts = ["cdn.example.com".into(), "10.0.0.1:8080".into()];
        let allowed = |url: &str| is_allowed(&reqwest::Url::parse(url).unwrap(), &hosts);
        assert!(allowed("https://CDN.example.com/a.m4s"));
        assert!(allowed("http://10.0.0.1:8080/a.m4s"));
        assert!(!allowed("http://10.0.0.1/a.m4s"));
        assert!(!allowed("http://cdn.example.com:22/a.m4s"));
        assert!(!allowed("http://cdn.example.com@evil.example.com/a.m4s"));
        assert!(!allowed("file://cdn.example.com/etc/passwd"));
    }

    #[test]
    fn close_gaps_share_a_request() {
        let far = 10 + MERGED_GAP_DISTANCE + 1;
        assert_eq!(
            merge_close_ranges(&[0..5, 8..10, far..far + 1]),
            [0..10, far..far + 1]
        );
        let many: Vec<Range<usize>> = (0..=MAX_RANGE_REQUESTS)
            .map(|index| index * 2 * far..index * 2 * far + 1)
            .collect();
        assert_eq!(merge_close_ranges(&many).len(), 1);
    }

    #[tokio::test]
    async fn a_file_that_lacks_more_than_the_session_delivered_is_given_up() {
        let mut repair = UnicastRepair::new(&["one.example.com".into()]).unwrap();
        repair.datagram_received(1000);
        let file = FileNumber { tsi: 1, number: 7 };
        let unfinished = UnfinishedFile {
            file,
            uri: "1.m4s".into(),
            offset: 0,
            length: 5000,
            missing: core::iter::once(0..1001).collect(),
            last_packet: Instant::now(),
        };
        let base_url = alloc::format!("<BaseURL>{FIRST_SERVER}</BaseURL>");
        let unfinished = [(unfinished, parameters(&base_url))];
        let outcome = core::future::poll_fn(|cx| repair.poll(cx, &unfinished)).await;
        assert_eq!(outcome, RepairOutcome::GivenUp(file));
    }
}
