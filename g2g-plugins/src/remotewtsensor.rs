// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use tokio::sync::{broadcast, Notify};

use g2g_core::clock::ClockSync;
use g2g_core::wire::WireError;

use crate::arrivalstamp::SenderTimelineShift;

// with its headers this fits the 1200-byte packet every QUIC path carries
pub const MAX_READING_LEN: usize = 1024;
const KEPT_READINGS: usize = 256;

const SENSOR_LEN: usize = 2;
const SEQUENCE_LEN: usize = 8;
const PTS_LEN: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensorReading {
    pub sensor: u16,
    // on the receiving pipeline's timeline, like the pts of the video frames
    pub pts_ns: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadingTooLong {
    pub len: usize,
}

impl core::fmt::Display for ReadingTooLong {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "a sensor reading of {} bytes is over the {MAX_READING_LEN} byte limit",
            self.len
        )
    }
}

impl core::error::Error for ReadingTooLong {}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Debug)]
struct UnsentReading {
    sequence: u64,
    captured_at: Instant,
    bytes: Vec<u8>,
}

#[derive(Debug, Default)]
struct OutboxState {
    clock_sync: Option<ClockSync>,
    next_sequence: BTreeMap<u16, u64>,
    unsent: BTreeMap<u16, UnsentReading>,
}

#[derive(Debug, Default)]
pub(crate) struct SensorOutbox {
    state: Mutex<OutboxState>,
    changed: Notify,
}

impl SensorOutbox {
    pub(crate) fn set_clock_sync(&self, sync: ClockSync) {
        lock(&self.state).clock_sync = Some(sync);
        self.changed.notify_one();
    }

    pub(crate) async fn wait_for_reading(&self) {
        loop {
            {
                let state = lock(&self.state);
                if state.clock_sync.is_some() && !state.unsent.is_empty() {
                    return;
                }
            }
            self.changed.notified().await;
        }
    }

    pub(crate) fn take_tagged(&self, tag: u8) -> Vec<Vec<u8>> {
        let mut state = lock(&self.state);
        let Some(sync) = &state.clock_sync else {
            return Vec::new();
        };
        let running_ns = sync.now_ns().saturating_sub(sync.base_time());
        core::mem::take(&mut state.unsent)
            .into_iter()
            .filter_map(|(sensor, reading)| {
                let age_ns = u64::try_from(reading.captured_at.elapsed().as_nanos()).ok()?;
                // a reading captured before the pipeline started has no pts
                let pts_ns = running_ns.checked_sub(age_ns)?;
                let mut tagged = Vec::with_capacity(
                    1 + SENSOR_LEN + SEQUENCE_LEN + PTS_LEN + reading.bytes.len(),
                );
                tagged.push(tag);
                tagged.extend_from_slice(&sensor.to_le_bytes());
                tagged.extend_from_slice(&reading.sequence.to_le_bytes());
                tagged.extend_from_slice(&pts_ns.to_le_bytes());
                tagged.extend_from_slice(&reading.bytes);
                Some(tagged)
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct SensorSender {
    outbox: Arc<SensorOutbox>,
}

impl SensorSender {
    pub fn send(
        &self,
        sensor: u16,
        captured_at: Instant,
        bytes: &[u8],
    ) -> Result<(), ReadingTooLong> {
        if bytes.len() > MAX_READING_LEN {
            return Err(ReadingTooLong { len: bytes.len() });
        }
        {
            let mut state = lock(&self.outbox.state);
            let next_sequence = state.next_sequence.entry(sensor).or_default();
            let sequence = *next_sequence;
            *next_sequence += 1;
            state.unsent.insert(
                sensor,
                UnsentReading {
                    sequence,
                    captured_at,
                    bytes: bytes.to_vec(),
                },
            );
        }
        self.outbox.changed.notify_one();
        Ok(())
    }
}

pub(crate) fn sensor_sender() -> (SensorSender, Arc<SensorOutbox>) {
    let outbox = Arc::new(SensorOutbox::default());
    let sender = SensorSender {
        outbox: outbox.clone(),
    };
    (sender, outbox)
}

#[derive(Debug)]
pub(crate) struct SensorInbox {
    // None until the first video frame sets it
    timeline_offset_ns: Mutex<Option<i128>>,
    readings: broadcast::Sender<SensorReading>,
}

impl SensorInbox {
    pub(crate) fn set_timeline_offset(&self, offset_ns: i128) {
        *lock(&self.timeline_offset_ns) = Some(offset_ns);
    }
}

#[derive(Debug)]
pub struct SensorReceiver {
    readings: broadcast::Receiver<SensorReading>,
}

impl SensorReceiver {
    // None once the source is dropped
    pub async fn recv(&mut self) -> Option<SensorReading> {
        loop {
            match self.readings.recv().await {
                Ok(reading) => return Some(reading),
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    }
}

pub(crate) fn sensor_receiver() -> (SensorReceiver, Arc<SensorInbox>) {
    let (sender, readings) = broadcast::channel(KEPT_READINGS);
    let inbox = SensorInbox {
        timeline_offset_ns: Mutex::new(None),
        readings: sender,
    };
    (SensorReceiver { readings }, Arc::new(inbox))
}

// one per connection, a restarted sender counts from zero again
#[derive(Debug)]
pub(crate) struct SensorIntake {
    inbox: Option<Arc<SensorInbox>>,
    newest_sequence: BTreeMap<u16, u64>,
}

impl SensorIntake {
    pub(crate) fn new(inbox: Option<Arc<SensorInbox>>) -> Self {
        Self {
            inbox,
            newest_sequence: BTreeMap::new(),
        }
    }

    pub(crate) fn receive(&mut self, encoded: &[u8]) -> Result<(), WireError> {
        let (sensor, rest) = encoded
            .split_first_chunk::<SENSOR_LEN>()
            .ok_or(WireError::Truncated)?;
        let (sequence, rest) = rest
            .split_first_chunk::<SEQUENCE_LEN>()
            .ok_or(WireError::Truncated)?;
        let (sender_pts_ns, bytes) = rest
            .split_first_chunk::<PTS_LEN>()
            .ok_or(WireError::Truncated)?;
        let Some(inbox) = &self.inbox else {
            return Ok(());
        };
        let sensor = u16::from_le_bytes(*sensor);
        let sequence = u64::from_le_bytes(*sequence);
        let newest = self.newest_sequence.get(&sensor);
        if newest.is_some_and(|&newest| sequence <= newest) {
            return Ok(());
        }
        self.newest_sequence.insert(sensor, sequence);
        let Some(offset_ns) = *lock(&inbox.timeline_offset_ns) else {
            return Ok(());
        };
        let reading = SensorReading {
            sensor,
            pts_ns: SenderTimelineShift::shifted_ns(u64::from_le_bytes(*sender_pts_ns), offset_ns),
            bytes: bytes.to_vec(),
        };
        // the send fails when the application dropped its receiver
        let _ = inbox.readings.send(reading);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use core::time::Duration;
    use g2g_core::PipelineClock;

    const TAG: u8 = 9;
    const IMU: u16 = 1;
    const ENCODER: u16 = 2;

    struct FixedClock(u64);
    impl PipelineClock for FixedClock {
        fn now_ns(&self) -> u64 {
            self.0
        }
    }

    fn started(now: Duration) -> (SensorSender, Arc<SensorOutbox>) {
        let (sender, outbox) = sensor_sender();
        let clock = Arc::new(FixedClock(now.as_nanos() as u64));
        outbox.set_clock_sync(ClockSync::new(clock, 0));
        (sender, outbox)
    }

    fn received(receiver: &mut SensorReceiver) -> Vec<(u16, Vec<u8>)> {
        core::iter::from_fn(|| receiver.readings.try_recv().ok())
            .map(|reading| (reading.sensor, reading.bytes))
            .collect()
    }

    #[test]
    fn a_newer_reading_replaces_the_unsent_one_of_its_sensor() {
        let (sender, outbox) = started(Duration::from_secs(10));
        for value in [1u8, 2, 3] {
            sender.send(IMU, Instant::now(), &[value]).unwrap();
        }
        sender.send(ENCODER, Instant::now(), &[7]).unwrap();
        let (mut receiver, inbox) = sensor_receiver();
        inbox.set_timeline_offset(0);
        let mut intake = SensorIntake::new(Some(inbox));
        for tagged in outbox.take_tagged(TAG) {
            assert_eq!(tagged[0], TAG);
            intake.receive(&tagged[1..]).unwrap();
        }
        assert_eq!(
            received(&mut receiver),
            [(IMU, vec![3]), (ENCODER, vec![7])]
        );
        assert!(outbox.take_tagged(TAG).is_empty());
    }

    #[test]
    fn a_reading_that_arrives_after_a_newer_one_is_dropped() {
        let (sender, outbox) = started(Duration::from_secs(10));
        let mut sent = Vec::new();
        for value in [1u8, 2] {
            sender.send(IMU, Instant::now(), &[value]).unwrap();
            sent.extend(outbox.take_tagged(TAG));
        }
        let (mut receiver, inbox) = sensor_receiver();
        inbox.set_timeline_offset(0);
        let mut intake = SensorIntake::new(Some(inbox));
        for tagged in sent.iter().rev() {
            intake.receive(&tagged[1..]).unwrap();
        }
        assert_eq!(received(&mut receiver), [(IMU, vec![2])]);
    }

    #[test]
    fn readings_from_before_the_first_video_frame_are_dropped() {
        let (sender, outbox) = started(Duration::from_secs(10));
        let (mut receiver, inbox) = sensor_receiver();
        let mut intake = SensorIntake::new(Some(inbox.clone()));
        for value in [1u8, 2] {
            sender.send(IMU, Instant::now(), &[value]).unwrap();
            for tagged in outbox.take_tagged(TAG) {
                intake.receive(&tagged[1..]).unwrap();
            }
            inbox.set_timeline_offset(0);
        }
        assert_eq!(received(&mut receiver), [(IMU, vec![2])]);
    }

    #[test]
    fn a_reading_captured_before_the_pipeline_started_is_dropped() {
        let (sender, outbox) = started(Duration::from_secs(1));
        let captured_at = Instant::now().checked_sub(Duration::from_secs(2)).unwrap();
        sender.send(IMU, captured_at, &[1]).unwrap();
        assert!(outbox.take_tagged(TAG).is_empty());
    }

    #[test]
    fn a_slow_reader_loses_the_oldest_readings() {
        let (sender, outbox) = started(Duration::from_secs(10));
        let (mut receiver, inbox) = sensor_receiver();
        inbox.set_timeline_offset(0);
        let mut intake = SensorIntake::new(Some(inbox));
        let sent = KEPT_READINGS as u32 + 10;
        for value in 0..sent {
            sender
                .send(IMU, Instant::now(), &value.to_le_bytes())
                .unwrap();
            for tagged in outbox.take_tagged(TAG) {
                intake.receive(&tagged[1..]).unwrap();
            }
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let first = runtime.block_on(receiver.recv()).unwrap();
        assert_eq!(first.bytes, 10u32.to_le_bytes());
    }

    #[test]
    fn a_short_message_and_a_long_reading_are_rejected() {
        let mut intake = SensorIntake::new(None);
        let header_len = SENSOR_LEN + SEQUENCE_LEN + PTS_LEN;
        assert_eq!(
            intake.receive(&vec![0; header_len - 1]),
            Err(WireError::Truncated)
        );
        let (sender, _outbox) = sensor_sender();
        let len = MAX_READING_LEN + 1;
        assert_eq!(
            sender.send(IMU, Instant::now(), &vec![0; len]),
            Err(ReadingTooLong { len })
        );
    }
}
