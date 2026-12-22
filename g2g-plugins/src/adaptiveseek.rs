// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::task::Poll;
use std::sync::{Arc, OnceLock};

use g2g_core::log::{ClockTime, LogSource};
use g2g_core::runtime::{SeekController, SeekRefusal};
use g2g_core::{g2g_warn, stream_time_ns, Seek, SeekFlags, SeekType, Segment};

// the presentation time at running time 0, from the first source that plays
pub(crate) type SharedOrigin = Arc<OnceLock<u64>>;

// the Segments an adaptive source sends ahead of its media, so running time follows presentation time
#[derive(Debug, Default)]
pub(crate) struct AdaptiveTimeline {
    // several sources playing one presentation open at the same presentation time
    shared_origin: Option<SharedOrigin>,
    // a flushing seek taken, its Segment goes out with the first media fetched after it
    seek_to_open: Option<Seek>,
    // set by the first media out, by a seek and by a rate change
    pace: Option<Pace>,
    // the rate the next media opens a Segment at
    next_rate: Option<f64>,
}

// running time advances 1 / `rate` as fast as presentation time from here on
#[derive(Debug, Clone, Copy)]
struct Pace {
    presentation_ns: u64,
    running_ns: u64,
    rate: f64,
}

impl Pace {
    fn from_origin(origin_ns: u64) -> Self {
        Self {
            presentation_ns: origin_ns,
            running_ns: 0,
            rate: 1.0,
        }
    }

    fn running_ns(self, presentation_ns: u64) -> u64 {
        let since_ns = presentation_ns.saturating_sub(self.presentation_ns);
        self.running_ns
            .saturating_add((since_ns as f64 / self.rate) as u64)
    }
}

// decoders send on a Segment ahead of the pictures they still have from before it
const PICTURES_IN_DECODER_NS: u64 = 1_000_000_000;

impl AdaptiveTimeline {
    pub(crate) fn new(shared_origin: Option<SharedOrigin>) -> Self {
        Self {
            shared_origin,
            ..Self::default()
        }
    }

    pub(crate) fn seek(&mut self, seek: Seek) {
        self.seek_to_open = Some(seek);
        self.next_rate = None;
    }

    #[cfg(feature = "dash")]
    pub(crate) fn set_rate(&mut self, rate: f64) {
        self.next_rate = self
            .pace
            .is_some_and(|pace| pace.rate != rate)
            .then_some(rate);
    }

    // None before the first media and after a seek, until its media is out
    #[cfg(feature = "dash")]
    pub(crate) fn running_ns(&self, presentation_ns: u64) -> Option<u64> {
        self.pace
            .filter(|_| self.seek_to_open.is_none())
            .map(|pace| pace.running_ns(presentation_ns))
    }

    // false for media that plays on in the Segment already sent
    pub(crate) fn opens_segment(&self, discontinuity: bool) -> bool {
        discontinuity
            || self.pace.is_none()
            || self.seek_to_open.is_some()
            || self.next_rate.is_some()
    }

    // `earliest_pts_ns` reads the first presented timestamp of the media, which starts at `presentation_start_ns`
    pub(crate) fn segment_ahead(
        &mut self,
        source: &impl LogSource,
        presentation_start_ns: u64,
        discontinuity: bool,
        earliest_pts_ns: impl FnOnce() -> Option<u64>,
    ) -> Option<Segment> {
        if !self.opens_segment(discontinuity) {
            return None;
        }
        if let Some(seek) = self.seek_to_open.take() {
            let media_start_ns = media_start_ns(source, presentation_start_ns, earliest_pts_ns());
            // a target before the segment the seek landed in plays from that segment's start
            let position_ns = seek.start.max(presentation_start_ns);
            // sources of one presentation can land on either side of the target, which is running time 0 in each
            let origin_ns = match &self.shared_origin {
                Some(_) => seek.start,
                None => position_ns,
            };
            self.pace = Some(Pace::from_origin(origin_ns));
            let landed = seek_segment(&seek, position_ns, presentation_start_ns, media_start_ns);
            let late_ns = (position_ns - origin_ns) as f64 / landed.rate.abs();
            return Some(Segment {
                base: late_ns as u64,
                ..landed
            });
        }
        let pace = match (self.pace, &self.shared_origin) {
            (Some(pace), _) => pace,
            (None, None) => {
                // the demuxer opens the stream
                self.pace = Some(Pace::from_origin(presentation_start_ns));
                return None;
            }
            (None, Some(shared_origin)) => *self.pace.insert(Pace::from_origin(
                *shared_origin.get_or_init(|| presentation_start_ns),
            )),
        };
        let media_start_ns = media_start_ns(source, presentation_start_ns, earliest_pts_ns());
        // media ahead of the origin is decoded and not presented
        let position_ns = presentation_start_ns.max(pace.presentation_ns);
        let start_ns = media_start_ns.saturating_add(position_ns - presentation_start_ns);
        let base_ns = pace.running_ns(position_ns);
        let rate = self.next_rate.take().unwrap_or(pace.rate);
        let rate_changes = rate != pace.rate;
        if rate_changes {
            self.pace = Some(Pace {
                presentation_ns: position_ns,
                running_ns: base_ns,
                rate,
            });
        }
        let before_ns = match rate_changes && !discontinuity {
            true => PICTURES_IN_DECODER_NS
                .min(start_ns)
                .min(position_ns)
                .min((base_ns as f64 * rate) as u64),
            false => 0,
        };
        Some(Segment {
            rate,
            base: base_ns.saturating_sub((before_ns as f64 / rate) as u64),
            start: start_ns - before_ns,
            position: start_ns,
            time: stream_time_ns(position_ns - before_ns),
            ..Segment::new()
        })
    }
}

fn media_start_ns(
    source: &impl LogSource,
    presentation_start_ns: u64,
    earliest_pts_ns: Option<u64>,
) -> u64 {
    earliest_pts_ns.unwrap_or_else(|| {
        g2g_warn!(
            source,
            "no timestamp found in the segment at {}, it plays on presentation time",
            ClockTime(presentation_start_ns)
        );
        presentation_start_ns
    })
}

// the seek target at `position_ns`, on the timestamps of the segment it landed in
fn seek_segment(
    seek: &Seek,
    position_ns: u64,
    presentation_start_ns: u64,
    media_start_ns: u64,
) -> Segment {
    let to_media = |presentation_ns: u64| {
        media_start_ns.saturating_add(presentation_ns.saturating_sub(presentation_start_ns))
    };
    let media_seek = Seek {
        start: to_media(position_ns),
        stop: to_media(seek.stop),
        ..*seek
    };
    Segment {
        time: stream_time_ns(position_ns),
        ..Segment::for_flush_seek(&media_seek, None)
    }
}

#[derive(Debug)]
pub(crate) enum FinishedOrSeek<T> {
    Finished(T),
    Seek(Seek),
}

// a served seek drops the download or reload wait in flight, a refused one lets it finish
pub(crate) async fn unless_seek<T>(
    controller: Option<&SeekController>,
    mut accept: impl FnMut(Seek) -> Result<Seek, SeekRefusal>,
    wait: impl Future<Output = T>,
) -> FinishedOrSeek<T> {
    let mut wait = core::pin::pin!(wait);
    let Some(controller) = controller else {
        return FinishedOrSeek::Finished(wait.await);
    };
    loop {
        let mut seek_pending = core::pin::pin!(controller.wait_for_seek());
        let raced = core::future::poll_fn(|cx| {
            if let Poll::Ready(finished) = wait.as_mut().poll(cx) {
                return Poll::Ready(Ok(finished));
            }
            seek_pending.as_mut().poll(cx).map(Err)
        })
        .await;
        match raced {
            Ok(finished) => return FinishedOrSeek::Finished(finished),
            // the run is shutting down
            Err(false) => return FinishedOrSeek::Finished(wait.await),
            Err(true) => {
                if let Some(seek) = controller.take_seek(&mut accept) {
                    return FinishedOrSeek::Seek(seek);
                }
            }
        }
    }
}

// the presentation times a seek on a live stream can reach
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LiveWindow {
    pub(crate) start_ns: u64,
    pub(crate) stop_ns: u64,
}

impl LiveWindow {
    // gst adaptivedemux's rules: an edge past the window moves onto it, except the start of an accurate seek
    pub(crate) fn admit(self, mut seek: Seek) -> Result<Seek, SeekRefusal> {
        let forward = seek.rate > 0.0;
        let accurate = seek.flags.contains(SeekFlags::ACCURATE);
        for (edge_type, edge) in [
            (&mut seek.start_type, &mut seek.start),
            (&mut seek.stop_type, &mut seek.stop),
        ] {
            if *edge_type == SeekType::End {
                *edge = self.stop_ns.saturating_sub(*edge);
                *edge_type = SeekType::Set;
            }
        }
        if seek.start_type == SeekType::Set && seek.start < self.start_ns && (!forward || !accurate)
        {
            seek.start = self.start_ns;
        }
        if seek.stop_type == SeekType::Set && seek.stop > self.stop_ns && (forward || !accurate) {
            seek.stop = self.stop_ns;
        }
        let outside = |edge_type: SeekType, edge: u64| {
            edge_type == SeekType::Set && (edge < self.start_ns || edge > self.stop_ns)
        };
        if outside(seek.start_type, seek.start) || outside(seek.stop_type, seek.stop) {
            return Err(SeekRefusal::OutsideLiveWindow {
                start_ns: self.start_ns,
                stop_ns: self.stop_ns,
            });
        }
        Ok(seek)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: LiveWindow = LiveWindow {
        start_ns: 10_000_000_000,
        stop_ns: 40_000_000_000,
    };
    const BEFORE_WINDOW_NS: u64 = 4_000_000_000;
    const INSIDE_WINDOW_NS: u64 = 25_000_000_000;
    const PAST_WINDOW_NS: u64 = 50_000_000_000;

    fn accurate(seek: Seek) -> Seek {
        Seek {
            flags: seek.flags | SeekFlags::ACCURATE,
            ..seek
        }
    }

    fn refused() -> Result<Seek, SeekRefusal> {
        Err(SeekRefusal::OutsideLiveWindow {
            start_ns: WINDOW.start_ns,
            stop_ns: WINDOW.stop_ns,
        })
    }

    #[test]
    fn a_target_inside_the_window_is_kept() {
        let seek = Seek::flush_to(INSIDE_WINDOW_NS);
        assert_eq!(WINDOW.admit(seek), Ok(seek));
    }

    #[test]
    fn a_target_before_the_window_moves_onto_its_start() {
        let admitted = WINDOW.admit(Seek::flush_to(BEFORE_WINDOW_NS)).unwrap();
        assert_eq!(admitted.start, WINDOW.start_ns);
    }

    #[test]
    fn an_accurate_target_before_the_window_is_refused() {
        assert_eq!(
            WINDOW.admit(accurate(Seek::flush_to(BEFORE_WINDOW_NS))),
            refused()
        );
    }

    #[test]
    fn a_target_past_the_window_is_refused() {
        assert_eq!(WINDOW.admit(Seek::flush_to(PAST_WINDOW_NS)), refused());
    }

    #[test]
    fn a_target_from_the_end_counts_back_from_the_window_stop() {
        let from_end = Seek {
            start_type: SeekType::End,
            start: WINDOW.stop_ns - INSIDE_WINDOW_NS,
            ..Seek::flush_to(0)
        };
        let admitted = WINDOW.admit(from_end).unwrap();
        assert_eq!(
            (admitted.start_type, admitted.start),
            (SeekType::Set, INSIDE_WINDOW_NS)
        );
    }

    #[test]
    fn a_stop_past_the_window_moves_onto_its_stop() {
        let admitted = WINDOW
            .admit(Seek {
                stop_type: SeekType::Set,
                stop: PAST_WINDOW_NS,
                ..Seek::flush_to(INSIDE_WINDOW_NS)
            })
            .unwrap();
        assert_eq!(admitted.stop, WINDOW.stop_ns);
    }

    #[test]
    fn a_reverse_seek_moves_its_start_onto_the_window_even_when_accurate() {
        let admitted = WINDOW
            .admit(accurate(Seek::reverse(BEFORE_WINDOW_NS, INSIDE_WINDOW_NS)))
            .unwrap();
        assert_eq!(admitted.start, WINDOW.start_ns);
    }

    struct Source;

    impl LogSource for Source {
        fn log_category(&self) -> &'static str {
            "adaptiveseek"
        }
    }

    #[test]
    fn sources_on_one_origin_seek_to_one_running_time() {
        const LATE_NS: u64 = 100_000_000;
        const MEDIA_OFFSET_NS: u64 = 10_000_000_000;
        let origin = SharedOrigin::default();
        let landed = [INSIDE_WINDOW_NS - LATE_NS, INSIDE_WINDOW_NS + LATE_NS].map(|start_ns| {
            let mut timeline = AdaptiveTimeline::new(Some(origin.clone()));
            timeline.seek(Seek::flush_to(INSIDE_WINDOW_NS));
            timeline
                .segment_ahead(&Source, start_ns, false, || {
                    Some(start_ns + MEDIA_OFFSET_NS)
                })
                .unwrap()
        });
        let after_target_ns = INSIDE_WINDOW_NS + MEDIA_OFFSET_NS + 2 * LATE_NS;
        for segment in landed {
            assert_eq!(segment.to_running_time(after_target_ns), Some(2 * LATE_NS));
        }
    }
}
